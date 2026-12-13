"""Read the subset of compact Thrift needed for flat Parquet chunk reuse."""

from io import BytesIO
from struct import unpack


def _footer(path):
    with open(path, "rb") as stream:
        if stream.read(4) != b"PAR1":
            raise ValueError("Invalid Parquet header")
        tail = stream.seek(-8, 2)
        size, magic = unpack("<I4s", stream.read(8))
        if magic != b"PAR1" or not 0 < size <= min(tail - 4, 8 << 20):
            raise ValueError("Unsupported Parquet footer")
        stream.seek(tail - size)
        data = BytesIO(stream.read(size))

    def integer():
        value = 0
        for shift in range(0, 70, 7):
            byte = data.read(1)[0]
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise ValueError("Invalid compact integer")

    def read(wire, depth=0):
        if depth > 16:
            raise ValueError("Deep Parquet metadata")
        if wire in (1, 2):
            return wire == 1
        if wire in (4, 5, 6):
            raw = integer()
            return (raw >> 1) ^ -(raw & 1)
        if wire == 8:
            n = integer()
            if n > size - data.tell():
                raise ValueError("Invalid footer length")
            return data.read(n)
        if wire == 9:
            header = data.read(1)[0]
            n = header >> 4
            if n == 15:
                n = integer()
            if n > min(100000, size - data.tell()) or header & 15 in (1, 2):
                raise ValueError("Unsupported list")
            return [read(header & 15, depth + 1) for _ in range(n)]
        if wire == 12:
            result = {}
            field = 0
            while header := data.read(1)[0]:
                field = field + (header >> 4) if header >> 4 else read(4, depth + 1)
                if field in result:
                    raise ValueError("Duplicate field")
                result[field] = read(header & 15, depth + 1)
            return result
        raise ValueError("Unsupported compact type")

    footer = read(12)
    if data.tell() != size:
        raise ValueError("Trailing metadata")
    return footer, tail - size


class EncodedGroup:
    """Compressed chunks borrowed from a pinned, immutable source."""

    def __init__(self, path, schema, group, end):
        from .parquet import _TYPES

        self.path = path
        self.schema = tuple(schema.items())
        self.rows = group[3]
        self.columns = {}
        for (name, _), chunk in zip(self.schema, group[1], strict=True):
            m = chunk[3]
            start = m.get(11, m[9])
            if (
                1 in chunk
                or 8 in chunk
                or 9 in chunk
                or 10 in m
                or m[1] != _TYPES[schema[name]]
                or m[3] != [name.encode()]
                or m[4] != 6
                or m[5] != self.rows
                or not 4 <= start <= m[9] < start + m[7] <= end
                or not set(m[2]) <= {0, 2, 3, 5, 8, 9}
            ):
                raise ValueError("Unsupported chunk")
            self.columns[name] = m

    def bounds(self, name):
        stats = self.columns[name].get(12, {})
        if (
            stats.get(3) != 0
            or 5 not in stats
            or 6 not in stats
            or not stats.get(7, True)
            or not stats.get(8, True)
        ):
            return None
        return stats[6], stats[5]


def reusable_groups(path, schema):
    """Fail closed to the ordinary decoder on an unfamiliar layout."""
    from .parquet import _TYPES

    try:
        footer, end = _footer(path)
        root, *fields = footer[2]
        if root[5] != len(schema) or 8 in footer or 9 in footer:
            return []
        for field, (name, kind) in zip(fields, schema.items(), strict=True):
            expected = {1: _TYPES[kind], 3: 1, 4: name.encode()}
            if kind == "VARCHAR":
                expected[6] = 0
            elif kind == "TIMESTAMP":
                expected[10] = {8: {1: False, 2: {2: {}}}}
            if kind in ("BIGINT", "TIMESTAMP") and 6 in field:
                expected[6] = 18 if kind == "BIGINT" else 10
            if field != expected:
                return []
        groups = [EncodedGroup(path, schema, g, end) for g in footer[4]]
        if sum(g.rows for g in groups) != footer[3]:
            return []
        return groups
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, OverflowError):
        return []
