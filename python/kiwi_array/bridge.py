from __future__ import annotations

import ctypes
import json
import os
import platform
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

STATUS_NAMES: dict[int, str] = {
    0: "ok",
    1: "parse",
    2: "type",
    3: "name",
    4: "domain",
    5: "rank",
    6: "nyi",
    7: "length",
    8: "index",
    9: "device",
    10: "error",
    11: "oom",
    12: "cancelled",
}

DEVICE_VALUES: dict[str, int] = {
    "auto": 0,
    "cpu": 1,
    "gpu": 2,
}

# Maps NumPy / buffer dtype strings to kiwi.h kiwi_dtype_t enum values.
NUMPY_TO_KIWI_DTYPE: dict[str, int] = {
    "bool": 0,
    "uint8": 1,
    "int32": 2,
    "int64": 3,
    "float32": 4,
    "float64": 5,
    "int8": 6,
    "int16": 7,
    "float16": 8,
}

KIWI_TO_CTYPE: dict[int, Any] = {
    0: ctypes.c_bool,
    1: ctypes.c_uint8,
    2: ctypes.c_int32,
    3: ctypes.c_int64,
    4: ctypes.c_float,
    5: ctypes.c_double,
    6: ctypes.c_int8,
    7: ctypes.c_int16,
    8: ctypes.c_uint16,  # f16 view reinterpreted as np.float16
    9: ctypes.c_uint16,  # bf16 raw bits
}


class _CKiwiResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("echoed", ctypes.c_bool),
        ("text", ctypes.c_void_p),
        ("text_len", ctypes.c_size_t),
        ("display_mime", ctypes.c_void_p),
        ("display_mime_len", ctypes.c_size_t),
        ("display_data", ctypes.c_void_p),
        ("display_data_len", ctypes.c_size_t),
    ]


class _CKiwiArrayView(ctypes.Structure):
    _fields_ = [
        ("dtype", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("ndim", ctypes.c_size_t),
        ("dims", ctypes.c_int64 * 8),
    ]


class _CKiwiTok(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("start", ctypes.c_uint32),
        ("end", ctypes.c_uint32),
    ]


# ---------------------------------------------------------------------------
# Apache Arrow C Data / Stream Interface (zero external Python dependencies!)
# ---------------------------------------------------------------------------


class _CArrowSchema(ctypes.Structure):
    pass


_CArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_void_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.c_void_p),
    ("dictionary", ctypes.c_void_p),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


class _CArrowArray(ctypes.Structure):
    pass


_CArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.c_void_p),
    ("children", ctypes.c_void_p),
    ("dictionary", ctypes.c_void_p),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


class _CArrowArrayStream(ctypes.Structure):
    pass


_STREAM_GET_SCHEMA_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_STREAM_GET_NEXT_FN = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_STREAM_GET_ERR_FN = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)
_STREAM_RELEASE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

_CArrowArrayStream._fields_ = [
    ("get_schema", ctypes.c_void_p),
    ("get_next", ctypes.c_void_p),
    ("get_last_error", ctypes.c_void_p),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]

_RELEASE_SCHEMA_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_RELEASE_ARRAY_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

# Immortal NUL-terminated C strings (PyCapsule_New borrows `name` without copying it!)
_CAP_NAME_SCHEMA = ctypes.create_string_buffer(b"arrow_schema")
_CAP_NAME_ARRAY = ctypes.create_string_buffer(b"arrow_array")
_CAP_NAME_STREAM = ctypes.create_string_buffer(b"arrow_array_stream")
_CAP_NAME_DLTENSOR = ctypes.create_string_buffer(b"dltensor")
_CAP_NAME_USED_DLTENSOR = ctypes.create_string_buffer(b"used_dltensor")

# IMPORTANT: PyCapsule destructors run during dealloc when ob_refcnt == 0, so the
# capsule parameter MUST be `c_void_p` (never `py_object`, which would INCREF/DECREF to 0!).
_PyCapsule_Destructor = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _PyCapsule_Destructor]
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p
_PyCapsule_SetName = ctypes.pythonapi.PyCapsule_SetName
_PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_SetName.restype = ctypes.c_int
_PyCapsule_IsValidRaw = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(
    ctypes.cast(ctypes.pythonapi.PyCapsule_IsValid, ctypes.c_void_p).value
)
_PyCapsule_GetPointerRaw = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
    ctypes.cast(ctypes.pythonapi.PyCapsule_GetPointer, ctypes.c_void_p).value
)

_CAPSULE_KEEPALIVE: dict[int, Any] = {}


class _CDLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _CDLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _CDLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _CDLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _CDLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _CDLManagedTensor(ctypes.Structure):
    pass


_DLPACK_DELETER_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_CDLManagedTensor._fields_ = [
    ("dl_tensor", _CDLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", ctypes.c_void_p),
]


def _release_dlpack_managed_ptr(m_ptr: int) -> None:
    if not m_ptr:
        return
    m = _CDLManagedTensor.from_address(m_ptr)
    if m.deleter:
        _DLPACK_DELETER_FN(m.deleter)(m_ptr)


@_PyCapsule_Destructor
def _destroy_dlpack_capsule(cap_ptr: int) -> None:
    # Per DLPack spec, consumers rename consumed capsules to "used_dltensor".
    # PyCapsule_IsValid checks the name without setting a CPython exception!
    if _PyCapsule_IsValidRaw(cap_ptr, _CAP_NAME_DLTENSOR):
        m_ptr = _PyCapsule_GetPointerRaw(cap_ptr, _CAP_NAME_DLTENSOR)
        if m_ptr:
            _release_dlpack_managed_ptr(m_ptr)


@_PyCapsule_Destructor
def _destroy_schema_capsule(cap_ptr: int) -> None:
    ptr = _PyCapsule_GetPointerRaw(cap_ptr, _CAP_NAME_SCHEMA)
    if not ptr:
        return
    obj = _CAPSULE_KEEPALIVE.pop(ptr, None)
    if obj is not None and obj.release:
        _RELEASE_SCHEMA_FN(obj.release)(ctypes.addressof(obj))


@_PyCapsule_Destructor
def _destroy_array_capsule(cap_ptr: int) -> None:
    ptr = _PyCapsule_GetPointerRaw(cap_ptr, _CAP_NAME_ARRAY)
    if not ptr:
        return
    obj = _CAPSULE_KEEPALIVE.pop(ptr, None)
    if obj is not None and obj.release:
        _RELEASE_ARRAY_FN(obj.release)(ctypes.addressof(obj))


@_PyCapsule_Destructor
def _destroy_stream_capsule(cap_ptr: int) -> None:
    ptr = _PyCapsule_GetPointerRaw(cap_ptr, _CAP_NAME_STREAM)
    if not ptr:
        return
    holder = _CAPSULE_KEEPALIVE.pop(ptr, None)
    if holder is not None:
        stream = holder["stream"]
        if stream.release:
            _STREAM_RELEASE_FN(stream.release)(ctypes.addressof(stream))


def _make_schema_capsule(schema: _CArrowSchema) -> Any:
    ptr = ctypes.addressof(schema)
    _CAPSULE_KEEPALIVE[ptr] = schema
    return _PyCapsule_New(ptr, _CAP_NAME_SCHEMA, _destroy_schema_capsule)


def _make_array_capsule(array: _CArrowArray) -> Any:
    ptr = ctypes.addressof(array)
    _CAPSULE_KEEPALIVE[ptr] = array
    return _PyCapsule_New(ptr, _CAP_NAME_ARRAY, _destroy_array_capsule)


def _make_single_batch_stream_capsule(schema: _CArrowSchema, array: _CArrowArray) -> Any:
    stream = _CArrowArrayStream()
    state: dict[str, Any] = {
        "stream": stream,
        "schema": schema,
        "array": array,
        "yielded": False,
    }

    @_STREAM_GET_SCHEMA_FN
    def _get_schema(_self_ptr: int, out_ptr: int) -> int:
        sc = state["schema"]
        if not sc.release:
            return 22  # EINVAL
        ctypes.memmove(out_ptr, ctypes.addressof(sc), ctypes.sizeof(_CArrowSchema))
        sc.release = None
        return 0

    @_STREAM_GET_NEXT_FN
    def _get_next(_self_ptr: int, out_ptr: int) -> int:
        if state["yielded"]:
            ctypes.memset(out_ptr, 0, ctypes.sizeof(_CArrowArray))
            return 0
        state["yielded"] = True
        ar = state["array"]
        if not ar.release:
            ctypes.memset(out_ptr, 0, ctypes.sizeof(_CArrowArray))
            return 0
        ctypes.memmove(out_ptr, ctypes.addressof(ar), ctypes.sizeof(_CArrowArray))
        ar.release = None
        return 0

    @_STREAM_GET_ERR_FN
    def _get_last_error(_self_ptr: int) -> Optional[bytes]:
        return None

    @_STREAM_RELEASE_FN
    def _release(self_ptr: int) -> None:
        st = _CArrowArrayStream.from_address(self_ptr)
        st.release = None
        sc = state["schema"]
        if sc.release:
            _RELEASE_SCHEMA_FN(sc.release)(ctypes.addressof(sc))
        ar = state["array"]
        if ar.release:
            _RELEASE_ARRAY_FN(ar.release)(ctypes.addressof(ar))

    state["cbs"] = (_get_schema, _get_next, _get_last_error, _release)
    stream.get_schema = ctypes.cast(_get_schema, ctypes.c_void_p).value
    stream.get_next = ctypes.cast(_get_next, ctypes.c_void_p).value
    stream.get_last_error = ctypes.cast(_get_last_error, ctypes.c_void_p).value
    stream.release = ctypes.cast(_release, ctypes.c_void_p).value
    stream.private_data = None

    ptr = ctypes.addressof(stream)
    _CAPSULE_KEEPALIVE[ptr] = state
    return _PyCapsule_New(ptr, _CAP_NAME_STREAM, _destroy_stream_capsule)


# ---------------------------------------------------------------------------
# Public Result & Arrow Export Wrappers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalResult:
    status: str
    echoed: bool
    text: Optional[str]
    display_mime: Optional[str] = None
    display_data: Optional[str] = None
    # One-based coordinates in the defining input, including leading space.
    line: Optional[int] = None
    byte_column: Optional[int] = None
    source_id: Optional[int] = None

    def _repr_html_(self) -> Optional[str]:
        if self.display_mime == "text/html" and self.display_data:
            return self.display_data
        return None

    def _repr_mimebundle_(self, include=None, exclude=None) -> dict[str, Any]:
        del include, exclude
        bundle: dict[str, Any] = {"text/plain": self.text or ""}
        if self.display_mime and self.display_data:
            if self.display_mime == "text/html":
                bundle["text/html"] = self.display_data
            elif "vegalite" in self.display_mime:
                try:
                    spec = json.loads(self.display_data)
                    bundle[self.display_mime] = spec
                    from .notebook import vegalite_html

                    bundle["text/html"] = vegalite_html(spec)
                except json.JSONDecodeError:
                    pass
        return bundle

    def __str__(self) -> str:
        return self.text or ""


class ArrowExport:
    """Arrow PyCapsule view of a Kiwi global (works directly with Polars, DuckDB, PyArrow, Pandas)."""

    def __init__(
        self,
        session: "Session",
        name: str,
        cached_pair: Optional[tuple[_CArrowSchema, _CArrowArray]] = None,
        *,
        compact_symbols: bool = False,
    ) -> None:
        self._session = session
        self._name = name
        self._compact_symbols = compact_symbols
        self._cached_pair: Optional[tuple[_CArrowSchema, _CArrowArray]] = cached_pair

    def close(self) -> None:
        pair = self._cached_pair
        self._cached_pair = None
        if pair is not None:
            schema, array = pair
            if schema.release:
                _RELEASE_SCHEMA_FN(schema.release)(ctypes.addressof(schema))
            if array.release:
                _RELEASE_ARRAY_FN(array.release)(ctypes.addressof(array))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _export_pair(self) -> tuple[_CArrowSchema, _CArrowArray]:
        pair = self._cached_pair
        if pair is not None:
            self._cached_pair = None
            return pair
        schema = _CArrowSchema()
        array = _CArrowArray()
        raw_name = self._name.encode("utf-8")
        export = self._session._arrow_exporter(self._compact_symbols)
        rc = export(
            self._session._require_handle(),
            raw_name,
            len(raw_name),
            ctypes.byref(schema),
            ctypes.byref(array),
        )
        if rc != 0:
            raise BridgeError(f"export_arrow({self._name!r}) failed: {STATUS_NAMES.get(rc, rc)}")
        return schema, array

    def _repr_html_(self) -> Optional[str]:
        res = self._session.eval(self._name)
        return res._repr_html_()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._name!r})"


class ArrowTable(ArrowExport):
    """Zero-copy Arrow C Stream view of a Kiwi table (consumed as a DataFrame/Table by Polars, DuckDB, PyArrow)."""

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        del requested_schema
        schema, array = self._export_pair()
        return _make_single_batch_stream_capsule(schema, array)


class ArrowArray(ArrowExport):
    """Zero-copy Arrow C Data view of a 1D Kiwi vector/symbol/string array (consumed as a Series/Array)."""

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        del requested_schema
        schema, array = self._export_pair()
        return _make_schema_capsule(schema), _make_array_capsule(array)


class BridgeError(RuntimeError):
    pass


class _ArrowOutOfMemory(BridgeError):
    pass


# ---------------------------------------------------------------------------
# Library Discovery & Zero-Config GPU Auto-Hinting
# ---------------------------------------------------------------------------


def platform_library_name(stem: str = "kiwi_bridge") -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return f"lib{stem}.dylib"
    if sys_name == "Windows":
        return f"{stem}.dll"
    return f"lib{stem}.so"


def platform_cli_name(stem: str = "kiwi") -> str:
    if platform.system() == "Windows":
        return f"{stem}.exe"
    return stem


def find_library_path() -> Path:
    env_path = os.environ.get("KIWI_V2_BRIDGE_LIB") or os.environ.get("KIWI_BRIDGE_LIB")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p
        raise BridgeError(f"KIWI_BRIDGE_LIB points to missing file: {p}")

    fname = platform_library_name("kiwi_bridge")
    pkg_native = Path(__file__).resolve().parent / "_native" / fname
    if pkg_native.is_file():
        return pkg_native

    v2_root = Path(__file__).resolve().parents[2]
    dev_lib = v2_root / "zig-out" / "lib" / fname
    if dev_lib.is_file():
        return dev_lib

    raise BridgeError(
        f"Could not find {fname}. Checked {pkg_native} and {dev_lib}. "
        f"Build it with `zig build bridge -Doptimize=ReleaseFast` or set KIWI_BRIDGE_LIB."
    )


def find_cli_path() -> Path:
    fname = platform_cli_name("kiwi")
    pkg_dir = Path(__file__).resolve().parent
    for sub in ("_native", "_bin"):
        pkg_bin = pkg_dir / sub / fname
        if pkg_bin.is_file():
            return pkg_bin

    v2_root = Path(__file__).resolve().parents[2]
    dev_bin = v2_root / "zig-out" / "bin" / fname
    if dev_bin.is_file():
        return dev_bin

    raise BridgeError(f"Could not find Kiwi CLI binary {fname}.")


def _load_cdll(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.kiwi_create.argtypes = [ctypes.c_int]
    lib.kiwi_create.restype = ctypes.c_void_p
    if hasattr(lib, "kiwi_set_cancelled"):
        lib.kiwi_set_cancelled.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        lib.kiwi_set_cancelled.restype = None
    if hasattr(lib, "kiwi_create_cpu"):
        lib.kiwi_create_cpu.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        lib.kiwi_create_cpu.restype = ctypes.c_void_p
        lib.kiwi_worker_count.argtypes = [ctypes.c_void_p]
        lib.kiwi_worker_count.restype = ctypes.c_size_t
    if hasattr(lib, "kiwi_create_limited"):
        lib.kiwi_create_limited.argtypes = [ctypes.c_size_t]
        lib.kiwi_create_limited.restype = ctypes.c_void_p
        lib.kiwi_memory_usage.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_size_t)] * 3
        lib.kiwi_memory_usage.restype = ctypes.c_int
    lib.kiwi_destroy.argtypes = [ctypes.c_void_p]
    lib.kiwi_destroy.restype = None
    lib.kiwi_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CKiwiResult),
    ]
    lib.kiwi_eval.restype = ctypes.c_int
    if hasattr(lib, "kiwi_eval_tagged"):
        lib.kiwi_eval_tagged.argtypes = [*lib.kiwi_eval.argtypes, ctypes.c_uint32]
        lib.kiwi_eval_tagged.restype = ctypes.c_int
        lib.kiwi_error_source_id.argtypes = [ctypes.c_void_p]
        lib.kiwi_error_source_id.restype = ctypes.c_uint32
    if hasattr(lib, "kiwi_error_location"):
        coord = ctypes.POINTER(ctypes.c_uint32)
        lib.kiwi_error_location.argtypes = [ctypes.c_void_p, coord, coord]
        lib.kiwi_error_location.restype = ctypes.c_int
    lib.kiwi_set_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_size_t,
    ]
    lib.kiwi_set_array.restype = ctypes.c_int
    lib.kiwi_get_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CKiwiArrayView),
    ]
    lib.kiwi_get_array.restype = ctypes.c_int
    lib.kiwi_import_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.kiwi_import_arrow.restype = ctypes.c_int
    lib.kiwi_import_arrow_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.kiwi_import_arrow_stream.restype = ctypes.c_int
    lib.kiwi_export_arrow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CArrowSchema),
        ctypes.POINTER(_CArrowArray),
    ]
    lib.kiwi_export_arrow.restype = ctypes.c_int
    lib.kiwi_export_dlpack.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.kiwi_export_dlpack.restype = ctypes.c_int
    lib.kiwi_import_dlpack.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.kiwi_import_dlpack.restype = ctypes.c_int
    lib.kiwi_status_name.argtypes = [ctypes.c_int]
    lib.kiwi_status_name.restype = ctypes.c_char_p
    lib.kiwi_runtime_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.kiwi_runtime_info.restype = ctypes.c_char_p
    lib.kiwi_tokenize.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CKiwiTok),
        ctypes.c_size_t,
    ]
    lib.kiwi_tokenize.restype = ctypes.c_size_t
    return lib


def _maybe_hint_tpu_library() -> None:
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        return
    if os.environ.get("KIWI_TPU") in ("0", "false", "False"):
        return
    if os.environ.get("TPU_LIBRARY_PATH") or os.environ.get("PJRT_TPU_PATH"):
        return
    if not (os.path.exists("/dev/vfio/0") or os.path.exists("/dev/accel0") or os.environ.get("COLAB_TPU_ADDR") or os.environ.get("TPU_NAME")):
        return
    try:
        import importlib.util

        spec = importlib.util.find_spec("libtpu")
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                cand = Path(loc) / "libtpu.so"
                if cand.is_file():
                    os.environ["TPU_LIBRARY_PATH"] = str(cand)
                    return
    except Exception:
        pass


def _maybe_hint_rocm_library() -> None:
    """Preload AMD TheRock ROCm 7+ wheel libs when present so dlopen finds them without LD_LIBRARY_PATH."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        return
    if os.environ.get("KIWI_ROCM") in ("0", "false", "False"):
        return
    if not (os.path.exists("/dev/kfd") or os.path.exists("/dev/dri/renderD128")):
        return
    try:
        import importlib.util

        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
        for pkg, sub, groups in (
            (
                "_rocm_sdk_core",
                "lib",
                (
                    ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"),
                    ("libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"),
                ),
            ),
            (
                "_rocm_sdk_core",
                "lib/host-math/lib",
                (("librocm-openblas.so.0",),),
            ),
            (
                "_rocm_sdk_libraries",
                "lib",
                (("libhipblas.so.3", "libhipblas.so.2", "libhipblas.so"),),
            ),
        ):
            spec = importlib.util.find_spec(pkg)
            if not (spec and spec.submodule_search_locations):
                continue
            for loc in spec.submodule_search_locations:
                lib_dir = Path(loc) / sub
                if not lib_dir.is_dir():
                    continue
                for names in groups:
                    for nm in names:
                        cand = lib_dir / nm
                        if cand.is_file():
                            try:
                                ctypes.CDLL(str(cand), mode=rtld_global)
                                break
                            except OSError:
                                pass
    except Exception:
        pass


def _maybe_hint_cuda_library() -> None:
    """Preload pip-installed NVIDIA CUDA wheel libs when present so dlopen finds them without LD_LIBRARY_PATH."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64", "aarch64"):
        return
    if os.environ.get("KIWI_CUDA") in ("0", "false", "False"):
        return
    if not os.path.exists("/dev/nvidiactl"):
        return
    try:
        import importlib.util

        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
        for pkg, names in (
            ("nvidia.cublas", ("libcublasLt.so.12", "libcublas.so.12", "libcublas.so.11", "libcublas.so")),
            ("nvidia.cuda_nvrtc", ("libnvrtc.so.12", "libnvrtc.so.11", "libnvrtc.so")),
        ):
            spec = importlib.util.find_spec(pkg)
            if not (spec and spec.submodule_search_locations):
                continue
            for loc in spec.submodule_search_locations:
                lib_dir = Path(loc) / "lib"
                if not lib_dir.is_dir():
                    continue
                for nm in names:
                    cand = lib_dir / nm
                    if cand.is_file():
                        try:
                            ctypes.CDLL(str(cand), mode=rtld_global)
                            if nm.startswith("libcublas.so") or nm.startswith("libnvrtc.so"):
                                break
                        except OSError:
                            pass
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Clean-Slate Session API
# ---------------------------------------------------------------------------


class DLPackTensor:
    """Zero-copy DLPack handle (`__dlpack__` / `__dlpack_device__`) for NumPy, PyTorch, JAX, CuPy, MLX, and ONNX Runtime."""

    def __init__(self, session: "Session", name: str, allow_gpu: bool = True, cached_ptr: int = 0) -> None:
        self._session = session
        self.name = name
        self._allow_gpu = allow_gpu
        self._cached_ptr = cached_ptr

    def close(self) -> None:
        if self._cached_ptr:
            ptr = self._cached_ptr
            self._cached_ptr = 0
            _release_dlpack_managed_ptr(ptr)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _export_ptr(self, allow_gpu: bool) -> int:
        if self._cached_ptr:
            m = _CDLManagedTensor.from_address(self._cached_ptr)
            if allow_gpu or m.dl_tensor.device.device_type == 1:
                ptr = self._cached_ptr
                self._cached_ptr = 0
                return ptr
            self.close()
        out_ptr = ctypes.c_void_p(0)
        raw_name = self.name.encode("utf-8")
        rc = self._session._lib.kiwi_export_dlpack(
            self._session._require_handle(), raw_name, len(raw_name), 1 if allow_gpu else 0, ctypes.byref(out_ptr)
        )
        if rc != 0 or not out_ptr.value:
            raise BridgeError(f"to_dlpack({self.name!r}) failed: {STATUS_NAMES.get(rc, rc)}")
        return out_ptr.value

    def __dlpack_device__(self) -> tuple[int, int]:
        if not self._cached_ptr:
            self._cached_ptr = self._export_ptr(self._allow_gpu)
        m = _CDLManagedTensor.from_address(self._cached_ptr)
        return (int(m.dl_tensor.device.device_type), int(m.dl_tensor.device.device_id))

    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: Any = None,
        dl_device: Optional[tuple[int, int]] = None,
        copy: Optional[bool] = None,
    ) -> Any:
        _ = (stream, max_version, copy)
        want_gpu = self._allow_gpu
        if dl_device is not None:
            req_type, req_id = dl_device
            if req_id != 0:
                raise BufferError(f"Unsupported DLPack device_id: {dl_device}")
            if req_type == 1:
                want_gpu = False
            elif req_type not in (2, 10):
                raise BufferError(f"Unsupported DLPack target device: {dl_device}")
        ptr = self._export_ptr(want_gpu)
        if dl_device is not None:
            m = _CDLManagedTensor.from_address(ptr)
            if int(m.dl_tensor.device.device_type) != dl_device[0]:
                _release_dlpack_managed_ptr(ptr)
                raise BufferError(f"Tensor {self.name!r} is not resident on requested DLPack device {dl_device}")
        return _PyCapsule_New(ptr, _CAP_NAME_DLTENSOR, _destroy_dlpack_capsule)


class Session:
    """In-process Kiwi v2 session over `kiwi.h` with zero-copy NumPy and Arrow C Data Interface interop."""

    def __init__(self, device: str = "auto", library_path: Optional[Path | str] = None,
                 *, memory_limit_bytes: int | None = None, workers: int | None = None) -> None:
        if device not in DEVICE_VALUES:
            raise ValueError(f"Unknown device {device!r}; expected one of {tuple(DEVICE_VALUES)}")
        if workers is not None:
            if type(workers) is not int or not 0 <= workers <= 16 or device == "gpu":
                raise ValueError("workers requires CPU execution and an integer from 0 to 16")
            device = "cpu"
        if memory_limit_bytes is not None:
            if type(memory_limit_bytes) is not int or not 0 < memory_limit_bytes <= ctypes.c_size_t(-1).value:
                raise ValueError("memory_limit_bytes must be a positive size_t")
            if device == "gpu":
                raise ValueError("memory_limit_bytes requires CPU execution")
            device = "cpu"
        if device != "cpu":
            _maybe_hint_cuda_library()
            _maybe_hint_rocm_library()
            _maybe_hint_tpu_library()
        self.device = device
        self.library_path = Path(library_path) if library_path else find_library_path()
        self._lib = _load_cdll(self.library_path)
        if workers is not None:
            if not hasattr(self._lib, "kiwi_create_cpu"):
                raise BridgeError("workers requires kiwi_create_cpu support")
            handle = self._lib.kiwi_create_cpu(memory_limit_bytes or 0, workers)
        elif memory_limit_bytes is None:
            handle = self._lib.kiwi_create(DEVICE_VALUES[device])
        else:
            if not hasattr(self._lib, "kiwi_create_limited"):
                raise BridgeError("This Kiwi bridge lacks memory limit support")
            handle = self._lib.kiwi_create_limited(memory_limit_bytes)
        if not handle and memory_limit_bytes is not None:
            raise MemoryError("Cannot initialize Kiwi session within the memory budget")
        if not handle:
            raise BridgeError("kiwi_create returned NULL")
        self._cancel_lock = threading.Lock()
        self._handle: Optional[int] = handle

    def close(self) -> None:
        with self._cancel_lock:
            if self._handle:
                self._lib.kiwi_destroy(self._handle)
                self._handle = None

    def cancel(self) -> None:
        """Request cooperative cancellation. Safe from another thread, including during close."""
        with self._cancel_lock:
            if self._handle:
                self._lib.kiwi_set_cancelled(self._handle, True)

    def clear_cancel(self) -> None:
        """Clear cancellation on the owning thread after evaluation has returned."""
        with self._cancel_lock:
            self._lib.kiwi_set_cancelled(self._require_handle(), False)

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_handle(self) -> int:
        if not self._handle:
            raise BridgeError("Session is closed")
        return self._handle

    def runtime_info(self) -> str:
        length = ctypes.c_size_t(0)
        ptr = self._lib.kiwi_runtime_info(self._require_handle(), ctypes.byref(length))
        return ptr.decode("utf-8", errors="replace") if ptr else ""

    @property
    def worker_count(self) -> int:
        """CPU pool capacity including the calling thread."""
        if not hasattr(self._lib, "kiwi_worker_count"):
            raise BridgeError("worker count unavailable in this bridge")
        return self._lib.kiwi_worker_count(self._require_handle())

    def memory_usage(self) -> dict[str, int] | None:
        """Session allocator counters since creation, or None for an unmetered session."""
        handle = self._require_handle()
        if not hasattr(self._lib, "kiwi_memory_usage"):
            return None
        live, peak, rejected = ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t()
        if not self._lib.kiwi_memory_usage(handle, ctypes.byref(live), ctypes.byref(peak), ctypes.byref(rejected)):
            return None
        return {"live_bytes": live.value, "peak_bytes": peak.value, "rejected": rejected.value}

    @property
    def supports_source_ids(self) -> bool:
        return hasattr(self._lib, "kiwi_eval_tagged")

    def eval(self, source: str, *, source_id: int = 0) -> EvalResult:
        """Optionally tag this input with a nonzero uint32 for later errors."""
        if not isinstance(source_id, int) or not 0 <= source_id <= 0xFFFFFFFF:
            raise ValueError("source_id must be an unsigned 32-bit integer")
        raw = source.encode("utf-8")
        out = _CKiwiResult()
        if source_id:
            if not self.supports_source_ids:
                raise BridgeError("This Kiwi bridge lacks source ID support")
            rc = self._lib.kiwi_eval_tagged(self._require_handle(), raw, len(raw), ctypes.byref(out), source_id)
        else:
            rc = self._lib.kiwi_eval(self._require_handle(), raw, len(raw), ctypes.byref(out))
        status = STATUS_NAMES.get(rc, "error")
        text: Optional[str] = None
        if out.echoed and out.text:
            text = ctypes.string_at(out.text, out.text_len).decode("utf-8", errors="replace")
        mime: Optional[str] = None
        data: Optional[str] = None
        if out.display_mime and out.display_data:
            mime = ctypes.string_at(out.display_mime, out.display_mime_len).decode("utf-8", errors="replace")
            data = ctypes.string_at(out.display_data, out.display_data_len).decode("utf-8", errors="replace")
        line = column = origin = None
        if rc and hasattr(self._lib, "kiwi_error_location"):
            row, col = ctypes.c_uint32(), ctypes.c_uint32()
            if self._lib.kiwi_error_location(self._require_handle(), ctypes.byref(row), ctypes.byref(col)):
                line, column = row.value, col.value
                if hasattr(self._lib, "kiwi_error_source_id"):
                    origin = self._lib.kiwi_error_source_id(self._require_handle()) or None
        return EvalResult(status=status, echoed=bool(out.echoed), text=text, display_mime=mime,
                          display_data=data, line=line, byte_column=column, source_id=origin)

    def _set_scalar(self, name: str, value: Any) -> None:
        raw_name = name.encode("utf-8")
        h = self._require_handle()
        if isinstance(value, bool):
            buf = ctypes.c_bool(value)
            rc = self._lib.kiwi_set_array(h, raw_name, len(raw_name), 0, ctypes.byref(buf), None, 0)
        elif isinstance(value, int):
            buf = ctypes.c_int64(value)
            rc = self._lib.kiwi_set_array(h, raw_name, len(raw_name), 3, ctypes.byref(buf), None, 0)
        elif isinstance(value, float):
            buf = ctypes.c_double(value)
            rc = self._lib.kiwi_set_array(h, raw_name, len(raw_name), 5, ctypes.byref(buf), None, 0)
        elif isinstance(value, (str, bytes)):
            b = value.encode("utf-8") if isinstance(value, str) else value
            dims = (ctypes.c_int64 * 1)(len(b))
            rc = self._lib.kiwi_set_array(h, raw_name, len(raw_name), 1, b if len(b) else None, dims, 1)
        else:
            raise TypeError(f"Unsupported scalar type: {type(value).__name__}")
        if rc != 0:
            raise BridgeError(f"set({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")

    def _set_numpy(self, name: str, arr: Any) -> None:
        import numpy as np

        a = np.ascontiguousarray(arr)
        dt_name = str(a.dtype)
        if dt_name not in NUMPY_TO_KIWI_DTYPE:
            raise TypeError(f"Unsupported numpy dtype for Kiwi bridge: {dt_name}")
        c_dtype = NUMPY_TO_KIWI_DTYPE[dt_name]
        dims = (ctypes.c_int64 * a.ndim)(*a.shape)
        raw_name = name.encode("utf-8")
        rc = self._lib.kiwi_set_array(
            self._require_handle(),
            raw_name,
            len(raw_name),
            c_dtype,
            a.ctypes.data if a.size else None,
            dims if a.ndim else None,
            a.ndim,
        )
        if rc != 0:
            raise BridgeError(f"set({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")

    def _import_arrow_stream(self, name: str, obj: Any) -> None:
        cap = obj.__arrow_c_stream__()
        stream_ptr = _PyCapsule_GetPointer(cap, b"arrow_array_stream")
        raw_name = name.encode("utf-8")
        rc = self._lib.kiwi_import_arrow_stream(self._require_handle(), raw_name, len(raw_name), stream_ptr)
        if rc != 0:
            raise BridgeError(f"import_arrow_stream({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")

    def _import_arrow_array(self, name: str, obj: Any) -> None:
        schema_cap, array_cap = obj.__arrow_c_array__()
        schema_ptr = _PyCapsule_GetPointer(schema_cap, b"arrow_schema")
        array_ptr = _PyCapsule_GetPointer(array_cap, b"arrow_array")
        raw_name = name.encode("utf-8")
        rc = self._lib.kiwi_import_arrow(
            self._require_handle(),
            raw_name,
            len(raw_name),
            schema_ptr,
            array_ptr,
        )
        if rc != 0:
            raise BridgeError(f"import_arrow({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")

    def set(self, name: str, value: Any) -> None:
        """Bind a Python value (Arrow table/stream/array, DuckDB relation, Polars/Pandas DataFrame, NumPy tensor, or scalar) to a Kiwi global."""
        if isinstance(value, (bool, int, float, str, bytes)):
            self._set_scalar(name, value)
            return
        if hasattr(value, "__arrow_c_stream__"):
            self._import_arrow_stream(name, value)
            return
        if hasattr(value, "__arrow_c_array__"):
            self._import_arrow_array(name, value)
            return
        if hasattr(value, "__array_interface__"):
            self._set_numpy(name, value)
            return
        if hasattr(value, "__dlpack__"):
            self.from_dlpack(name, value)
            return
        if hasattr(value, "__array__"):
            self._set_numpy(name, value)
            return
        # Fallback for older Pandas DataFrames without __arrow_c_stream__
        if type(value).__module__.startswith("pandas"):
            import pyarrow as pa

            self._import_arrow_stream(name, pa.Table.from_pandas(value))
            return
        raise TypeError(
            f"Cannot bind {type(value).__name__!r} to Kiwi global {name!r}; "
            "expected Arrow object (__arrow_c_stream__/__arrow_c_array__), NumPy array, or scalar."
        )

    def to_numpy(self, name: str) -> Any:
        """Return a NumPy array copy of a dense numeric Kiwi global (supports 1D-8D tensors)."""
        import numpy as np

        view = _CKiwiArrayView()
        raw_name = name.encode("utf-8")
        rc = self._lib.kiwi_get_array(self._require_handle(), raw_name, len(raw_name), ctypes.byref(view))
        if rc != 0:
            raise BridgeError(f"to_numpy({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")
        shape = tuple(view.dims[i] for i in range(view.ndim))
        if view.dtype == 8:
            if view.len == 0:
                return np.empty(shape, dtype=np.float16)
            buf = (ctypes.c_uint16 * view.len).from_address(view.data)
            return np.ctypeslib.as_array(buf).view(np.float16).reshape(shape).copy()
        if view.dtype == 9:
            if view.len == 0:
                return np.empty(shape, dtype=np.uint16)
            buf = (ctypes.c_uint16 * view.len).from_address(view.data)
            return np.ctypeslib.as_array(buf).reshape(shape).copy()
        ctype = KIWI_TO_CTYPE[view.dtype]
        if view.len == 0:
            return np.empty(shape, dtype=np.dtype(ctype))
        buf = (ctype * view.len).from_address(view.data)
        return np.ctypeslib.as_array(buf).reshape(shape).copy()

    def to_dlpack(self, name: str, *, allow_gpu: bool = True) -> DLPackTensor:
        """Return a zero-copy DLPack handle (`np.from_dlpack(k.to_dlpack('X'))`, `torch.from_dlpack(k.to_dlpack('X'))`)."""
        out_ptr = ctypes.c_void_p(0)
        raw_name = name.encode("utf-8")
        rc = self._lib.kiwi_export_dlpack(
            self._require_handle(), raw_name, len(raw_name), 1 if allow_gpu else 0, ctypes.byref(out_ptr)
        )
        if rc != 0 or not out_ptr.value:
            raise BridgeError(f"to_dlpack({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")
        return DLPackTensor(self, name, allow_gpu=allow_gpu, cached_ptr=out_ptr.value)

    def from_dlpack(self, name: str, obj: Any) -> None:
        """Import any DLPack tensor (`__dlpack__` producer or `dltensor` PyCapsule, CPU or CUDA/ROCm VRAM) into global `name`."""
        cap = obj.__dlpack__() if hasattr(obj, "__dlpack__") else obj
        m_ptr = _PyCapsule_GetPointer(cap, b"dltensor")
        raw_name = name.encode("utf-8")
        rc = self._lib.kiwi_import_dlpack(self._require_handle(), raw_name, len(raw_name), m_ptr)
        if rc != 0:
            raise BridgeError(f"from_dlpack({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")
        # Ownership transferred and deleter already run by kiwi_import_dlpack; mark capsule consumed per DLPack spec.
        _PyCapsule_SetName(cap, _CAP_NAME_USED_DLTENSOR)

    def write_parquet(self, path, name: str, schema, *, compression="auto") -> int:
        """Write one named table (1..1,000,000 rows) to a new Parquet file."""
        from .parquet import PlainEncoder, write_parquet

        batch = PlainEncoder(self.library_path).batch(self, name)
        return write_parquet(path, schema, [batch], compression=compression)

    def _arrow_exporter(self, compact_symbols: bool):
        if not compact_symbols:
            return self._lib.kiwi_export_arrow
        export = self._lib.kiwi_export_arrow_compact
        export.argtypes = self._lib.kiwi_export_arrow.argtypes
        return export

    def to_arrow(self, name: str, *, compact_symbols: bool = False) -> ArrowExport:
        """Export a table or vector as an Arrow PyCapsule producer.

        By default symbol indices are zero-copy. For small results from large
        sessions, compact_symbols copies and remaps indices to a dictionary
        containing only the symbols used in each column.
        """
        export = self._arrow_exporter(compact_symbols)
        schema = _CArrowSchema()
        array = _CArrowArray()
        raw_name = name.encode("utf-8")
        rc = export(
            self._require_handle(), raw_name, len(raw_name), ctypes.byref(schema), ctypes.byref(array)
        )
        if rc != 0:
            if STATUS_NAMES.get(rc) == "oom":
                raise _ArrowOutOfMemory(f"to_arrow({name!r}) failed: oom")
            raise BridgeError(f"to_arrow({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")
        is_struct = schema.format == b"+s"
        cls = ArrowTable if is_struct else ArrowArray
        return cls(self, name, cached_pair=(schema, array), compact_symbols=compact_symbols)

    def get(self, name: str) -> Any:
        """Fetch a Kiwi global in its most natural Python form (NumPy array for dense numerics, ArrowExport for tables/symbols/strings, or Python scalar)."""
        view = _CKiwiArrayView()
        raw_name = name.encode("utf-8")
        rc = self._lib.kiwi_get_array(self._require_handle(), raw_name, len(raw_name), ctypes.byref(view))
        if rc == 0:
            if view.dtype == 1 and view.ndim == 1:
                return ctypes.string_at(view.data, view.len).decode("utf-8", errors="replace") if view.len else ""
            try:
                return self.to_numpy(name)
            except ImportError:
                return self.to_arrow(name)
        # Try Arrow export once (tables, symbol vectors, string lists, bool vectors)
        try:
            return self.to_arrow(name)
        except _ArrowOutOfMemory:
            # A large session dictionary may exceed the cap even for a few
            # rows. Never return rendered text for a failed array export.
            if not hasattr(self._lib, "kiwi_export_arrow_compact"):
                raise
            return self.to_arrow(name, compact_symbols=True)
        except BridgeError:
            pass
        # Fallback: scalar via eval
        res = self.eval(name)
        if res.status != "ok":
            raise BridgeError(f"get({name!r}) failed: {res.status}")
        txt = (res.text or "").strip()
        if txt == "1b":
            return True
        if txt == "0b":
            return False
        try:
            return int(txt)
        except ValueError:
            pass
        try:
            return float(txt)
        except ValueError:
            return txt

    def __setitem__(self, name: str, value: Any) -> None:
        self.set(name, value)

    def __getitem__(self, name: str) -> Any:
        return self.get(name)

    def tokenize(self, source: str) -> list[tuple[int, int, int]]:
        raw = source.encode("utf-8")
        if not raw:
            return []
        cap = max(64, len(raw) // 2 + 16)
        buf = (_CKiwiTok * cap)()
        needed = self._lib.kiwi_tokenize(raw, len(raw), buf, cap)
        if needed > cap:
            buf = (_CKiwiTok * needed)()
            self._lib.kiwi_tokenize(raw, len(raw), buf, needed)
        return [(buf[i].kind, buf[i].start, buf[i].end) for i in range(needed)]
