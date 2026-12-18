"""Streaming flat Parquet writer backed by Kiwi's native CPU bridge."""

import ctypes as c
from ctypes.util import find_library
from functools import lru_cache
from pathlib import Path

from ._parquet_groups import EncodedGroup, reusable_groups
from .bridge import find_library_path

__all__ = ["PlainEncoder", "reusable_groups", "write_parquet"]

_TYPES = {"BOOLEAN": 0, "BIGINT": 2, "TIMESTAMP": 2, "DOUBLE": 5, "VARCHAR": 6}


class _Field(c.Structure):
    _fields_ = [("name", c.c_char_p), ("kind", c.c_uint32)]


class _Chunk(c.Structure):
    _fields_ = [
        ("start", c.c_uint64),
        ("length", c.c_uint64),
        ("raw", c.c_uint64),
        ("prefix", c.c_uint64),
        ("nulls", c.c_int64),
        ("low", c.c_char_p),
        ("low_len", c.c_size_t),
        ("high", c.c_char_p),
        ("high_len", c.c_size_t),
        ("encodings", c.c_uint32),
        ("codec", c.c_uint32),
    ]


@lru_cache(maxsize=4)
def _library(path):
    lib = c.CDLL(str(path))
    ptr = c.c_void_p
    lib.kiwi_parquet_create.argtypes = [c.c_int, c.POINTER(_Field), c.c_size_t, ptr]
    lib.kiwi_parquet_create.restype = ptr
    lib.kiwi_parquet_create_codec.argtypes = [
        c.c_int,
        c.POINTER(_Field),
        c.c_size_t,
        c.c_uint32,
        ptr,
    ]
    lib.kiwi_parquet_create_codec.restype = ptr
    lib.kiwi_parquet_column.argtypes = [ptr, ptr, ptr, ptr]
    lib.kiwi_parquet_copy.argtypes = [ptr, c.c_int, c.c_size_t, c.POINTER(_Chunk)]
    lib.kiwi_parquet_finish.argtypes = [ptr]
    lib.kiwi_parquet_destroy.argtypes = [ptr]
    lib.kiwi_parquet_destroy.restype = None
    return lib


@lru_cache(maxsize=1)
def _compressor():
    # An installed Zstd can compress directly into Zig-owned scratch.
    path = find_library("zstd")
    if path:
        try:
            return c.CDLL(path).ZSTD_compress
        except (OSError, AttributeError):
            pass
    try:
        from compression import zstd
    except ImportError:
        return None

    @c.CFUNCTYPE(c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_int)
    def compress(dst, capacity, src, size, level):
        try:
            data = zstd.compress((c.c_ubyte * size).from_address(src), level=level)
            if len(data) <= capacity:
                c.memmove(dst, data, len(data))
                return len(data)
        except BaseException:  # noqa: BLE001 - never unwind across the C callback
            return 0
        return 0

    return compress


@lru_cache(maxsize=2)
def _fast_compressor(name):
    """Adapt optional system codecs to the synchronous bridge callback."""
    path = find_library(name)
    if not path:
        raise RuntimeError(f"Install system lib{name} for compression={name!r}")
    callback = c.CFUNCTYPE(
        c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_int
    )
    try:
        lib = c.CDLL(path)
        if name == "snappy":
            fn = lib.snappy_compress
            fn.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p, c.POINTER(c.c_size_t)]
        else:
            fn = lib.LZ4_compress_default
            fn.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
    except (AttributeError, OSError) as exc:
        raise RuntimeError(f"Cannot load system lib{name}") from exc
    fn.restype = c.c_int

    @callback
    def compress(dst, capacity, src, size, _level):
        try:
            if name == "snappy":
                written = c.c_size_t(capacity)
                return written.value if fn(src, size, dst, c.byref(written)) == 0 else 0
            return fn(src, dst, size, capacity)
        except BaseException:  # noqa: BLE001 - never unwind across the C callback
            return 0

    return compress


def _bits(values):
    out = bytearray((len(values) + 7) // 8)
    for i, value in enumerate(values):
        if value:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


class PlainEncoder:
    """Prepare typed columns or live Kiwi tables for the native writer."""

    def __init__(self, library=None):
        self.library = library

    def batch(self, session, name):
        return _TypedBatch(self, session.to_arrow(name, compact_symbols=True))

    def columns(self, columns):
        """Encode a bounded mapping of typed sequences without a Kiwi evaluation."""
        return _ColumnBatch(self, columns)


def _column_views(kind, values):
    """Own the compact buffers until the caller finishes encoding this column."""
    from array import array
    from itertools import accumulate

    from .bridge import _CArrowArray as Arrow
    from .bridge import _CArrowSchema as Schema

    n = len(values)

    def view(length, pointers, child=None):
        # ctypes.cast on a buffer array can create a self-reference and
        # retain its payload until cyclic GC. Own it for this call only.
        out = Arrow(
            length=length,
            n_buffers=len(pointers),
            buffers=c.addressof(pointers),
            dictionary=c.addressof(child) if child is not None else None,
        )
        out._owners = pointers, child
        return out

    def vector(data, validity=None, dictionary=None):
        return view(n, (c.c_char_p * 2)(validity, data), dictionary)

    if kind == "VARCHAR":
        dictionary = dict.fromkeys(values)
        for i, key in enumerate(dictionary):
            dictionary[key] = i
        strings = [s.encode() if s is not None else b"" for s in dictionary]
        text = b"".join(strings)
        if len(text) > 0x7FFFFFFF:
            raise OverflowError("UTF-8 column exceeds Arrow offset range")
        offsets = array("i", accumulate(map(len, strings), initial=0)).tobytes()
        pointers = (c.c_char_p * 3)(None, offsets, text)
        child = view(len(strings), pointers)
        utf8 = Schema(format=b"u")
        fmt = Schema(format=b"I", dictionary=c.addressof(utf8))
        fmt._owner = utf8
        ids = array("I", map(dictionary.__getitem__, values)).tobytes()
        if len(ids) != 4 * n or len(offsets) != 4 * (len(strings) + 1):
            raise ValueError("Invalid Arrow dictionary buffer size")
        valid = _bits([v is not None for v in values]) if None in dictionary else None
        return c.pointer(fmt), c.pointer(vector(ids, valid, child)), None
    if kind == "BOOLEAN":
        validity = _bits([v is not None for v in values]) if None in values else None
        return (
            c.pointer(Schema(format=b"b")),
            c.pointer(vector(_bits(values), validity)),
            None,
        )
    if kind not in ("BIGINT", "TIMESTAMP", "DOUBLE"):
        raise TypeError("Unsupported native column")
    floating = kind == "DOUBLE"
    validity = None
    if None in values:
        validity = bytes(_bits([v is not None for v in values]))
        values = [0 if v is None else v for v in values]
    payload = array("d" if floating else "q", values).tobytes()
    if len(payload) != 8 * n or (
        validity is not None and len(validity) != (n + 7) // 8
    ):
        raise ValueError("Invalid Arrow numeric buffer size")
    return (
        c.pointer(Schema(format=b"g" if floating else b"l")),
        c.pointer(vector(payload, validity)),
        None,
    )


class _TypedBatch:
    def __init__(self, encoder, table):
        from .bridge import ArrowTable

        if not isinstance(table, ArrowTable):
            raise TypeError("Expected Kiwi table")
        self.table = table
        self.encoder = encoder
        self.rows = table._cached_pair[1].length
        if not 0 < self.rows <= 1000000:
            raise ValueError("Invalid batch size")

    def __len__(self):
        return self.rows

    def views(self, schema):

        from .bridge import _CArrowArray, _CArrowSchema

        s, a = self.table._cached_pair
        schemas = c.cast(s.children, c.POINTER(c.POINTER(_CArrowSchema)))
        arrays = c.cast(a.children, c.POINTER(c.POINTER(_CArrowArray)))
        cols = {
            schemas[i].contents.name.decode(): (schemas[i], arrays[i])
            for i in range(s.n_children)
        }
        if len(cols) != s.n_children:
            raise ValueError("Duplicate column name")
        for name, kind in schema.items():
            cs, ca = cols[name]
            mask = None
            if (
                kind == "VARCHAR"
                and name + "_is_null" in cols
                and name + "_is_null" not in schema
            ):
                ms, mask = cols[name + "_is_null"]
                if ms.contents.format != b"b":
                    raise TypeError("Expected packed string null bitmap")
            yield name, kind, cs, ca, mask


class _ColumnBatch(_TypedBatch):
    def __init__(self, encoder, columns):
        self.encoder = encoder
        self.columns = columns
        if not columns:
            raise ValueError("Expected at least one column")
        self.rows = len(next(iter(columns.values())))
        if not 0 < self.rows <= 1000000:
            raise ValueError("Invalid column size")

    def views(self, schema):
        if self.columns.keys() != schema.keys():
            raise ValueError("Column names do not match schema")
        for name, kind in schema.items():
            values = self.columns[name]
            if len(values) != self.rows:
                raise ValueError("Column length mismatch")
            yield name, kind, *_column_views(kind, values)


def _column_batches(schema, columns, limit):
    if columns.keys() != schema.keys():
        raise ValueError("Column names do not match schema")
    n = len(next(iter(columns.values())))
    if any(len(col) != n for col in columns.values()):
        raise ValueError("Column length mismatch")
    encoder = PlainEncoder()
    for start in range(0, n, limit):
        yield encoder.columns(
            columns
            if n <= limit
            else {name: col[start : start + limit] for name, col in columns.items()}
        )


def _batches(rows, limit):
    batch = []
    for row in rows:
        if isinstance(row, (EncodedGroup, _TypedBatch)):
            if batch:
                yield batch
                batch = []
            yield row
        else:
            batch.append(row)
            if len(batch) == limit:
                yield batch
                batch = []
    if batch:
        yield batch


def _check(status):
    if status == 11:
        raise MemoryError("Parquet writer allocation failed")
    if status == 4:
        raise ValueError("Invalid Parquet column or metadata")
    if status:
        raise OSError("Parquet I/O or compression failed")


def _copy(lib, writer, schema, batch):
    if batch.schema != tuple(schema.items()):
        raise ValueError("Parquet schema changed")
    with open(batch.path, "rb") as source:
        for m in batch.columns.values():
            start = m.get(11, m[9])
            stats = m.get(12, {})
            low = high = None
            if stats.get(7, True) and stats.get(8, True):
                low, high = stats.get(6), stats.get(5)
            chunk = _Chunk(
                start,
                m[7],
                m[6],
                m[9] - start,
                stats.get(3, -1),
                low,
                len(low or b""),
                high,
                len(high or b""),
                sum(1 << v for v in set(m[2])),
                m[4],
            )
            _check(
                lib.kiwi_parquet_copy(
                    writer, source.fileno(), batch.rows, c.byref(chunk)
                )
            )


def _write_batch(lib, writer, schema, batch):
    if isinstance(batch, EncodedGroup):
        _copy(lib, writer, schema, batch)
        return batch.rows
    if not isinstance(batch, _TypedBatch):
        columns = dict(zip(schema, zip(*batch, strict=True), strict=True))
        batch = _ColumnBatch(None, columns)
    for _, _, cs, ca, mask in batch.views(schema):
        if ca.contents.length != batch.rows:
            raise ValueError("Column length mismatch")
        _check(lib.kiwi_parquet_column(writer, cs, ca, mask))
    return batch.rows


def write_parquet(
    path, schema, rows, *, row_group_size=50000, check=None, compression="auto"
):
    """Create a new file from tuples, typed batches or immutable encoded groups.

    Timestamps use integer microseconds. Auto uses Zstd when available,
    otherwise uncompressed pages. Use "zstd" to require it or None to
    disable it. Snappy and raw LZ4 require their system libraries. Borrowed groups retain their original codec.
    """
    schema = dict(schema)
    if (
        not schema
        or type(row_group_size) is not int
        or not 1 <= row_group_size <= 1_000_000
    ):
        raise ValueError("Invalid schema or row group size")
    if any(
        not isinstance(name, str) or not name or "\0" in name or kind not in _TYPES
        for name, kind in schema.items()
    ):
        raise ValueError("Invalid Parquet field")
    if compression in ("snappy", "lz4", "lz4_raw"):
        codec_id = 1 if compression == "snappy" else 7
        codec = _fast_compressor("snappy" if codec_id == 1 else "lz4")
    elif compression in ("auto", "zstd", None):
        codec = _compressor() if compression else None
        codec_id = 6 if codec else 0
    else:
        raise ValueError(
            "Expected compression='auto', 'zstd', 'snappy', 'lz4', 'lz4_raw' or None"
        )
    if compression == "zstd" and codec is None:
        raise RuntimeError(
            "Zstd unavailable. Install system libzstd, use Python 3.14+ with "
            "compression.zstd, or pass compression=None for uncompressed pages."
        )
    fields = (_Field * len(schema))(
        *(
            _Field(name.encode(), 10 if kind == "TIMESTAMP" else _TYPES[kind])
            for name, kind in schema.items()
        )
    )
    batches = (
        _column_batches(schema, rows, row_group_size)
        if isinstance(rows, dict)
        else _batches(rows, row_group_size)
    )
    count = 0
    target = Path(path)
    stream = target.open("xb", buffering=0)
    try:
        with stream:
            batch = next(batches, None)
            library = batch.encoder.library if isinstance(batch, _TypedBatch) else None
            lib = _library(library or find_library_path())
            writer = lib.kiwi_parquet_create_codec(
                stream.fileno(), fields, len(fields), codec_id, codec
            )
            if not writer:
                raise OSError("Cannot start Parquet writer")
            try:
                while batch is not None:
                    if check:
                        check()
                    count += _write_batch(lib, writer, schema, batch)
                    del batch
                    batch = next(batches, None)
                _check(lib.kiwi_parquet_finish(writer))
            finally:
                lib.kiwi_parquet_destroy(writer)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return count
