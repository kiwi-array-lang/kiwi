from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

DEVICE_VALUES = {"auto": 0, "cpu": 1, "gpu": 2}

STATUS_NAMES = {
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
}

DTYPE_CODES = {
    "bool": 0,
    "uint8": 1,
    "int32": 2,
    "int64": 3,
    "float32": 4,
    "float64": 5,
    "int8": 6,
    "int16": 7,
    "float16": 8,
    "bfloat16": 9,
}

CODE_TO_CTYPE = {
    1: ctypes.c_uint8,
    2: ctypes.c_int32,
    3: ctypes.c_int64,
    4: ctypes.c_float,
    5: ctypes.c_double,
    6: ctypes.c_int8,
    7: ctypes.c_int16,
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


@dataclass(frozen=True)
class KiwiEvalResult:
    status: str
    echoed: bool
    text: Optional[str]
    display_mime: Optional[str] = None
    display_data: Optional[str] = None


class KiwiBridgeError(RuntimeError):
    pass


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
        raise KiwiBridgeError(f"KIWI_BRIDGE_LIB points to missing file: {p}")

    fname = platform_library_name("kiwi_bridge")
    pkg_native = Path(__file__).resolve().parent / "_native" / fname
    if pkg_native.is_file():
        return pkg_native

    for parent in Path(__file__).resolve().parents:
        cand = parent / "zig-out" / "lib" / fname
        if cand.is_file():
            return cand

    raise KiwiBridgeError(f"Could not find {fname} in {pkg_native.parent} or zig-out/lib")


def find_cli_path() -> Path:
    env_path = os.environ.get("KIWI_CLI_BIN")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"KIWI_CLI_BIN points to missing file: {p}")

    fname = platform_cli_name("kiwi")
    pkg_native = Path(__file__).resolve().parent / "_native" / fname
    if pkg_native.is_file():
        return pkg_native

    for parent in Path(__file__).resolve().parents:
        cand = parent / "zig-out" / "bin" / fname
        if cand.is_file():
            return cand

    raise FileNotFoundError(f"Could not find {fname} in {pkg_native.parent} or zig-out/bin")


def _load_cdll(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.kiwi_create.argtypes = [ctypes.c_int]
    lib.kiwi_create.restype = ctypes.c_void_p
    lib.kiwi_destroy.argtypes = [ctypes.c_void_p]
    lib.kiwi_destroy.restype = None
    lib.kiwi_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CKiwiResult),
    ]
    lib.kiwi_eval.restype = ctypes.c_int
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
    """Preload AMD TheRock ROCm 7+ wheel libs (`_rocm_sdk_core`/`_rocm_sdk_libraries`) when present so dlopen finds them without LD_LIBRARY_PATH."""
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
    """Preload pip-installed NVIDIA CUDA wheel libs (`nvidia.cublas`, `nvidia.cuda_nvrtc`) when present so dlopen finds them without LD_LIBRARY_PATH."""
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


class KiwiSession:
    """In-process Kiwi v2 session over the unified `kiwi.h` C ABI (zero per-call FFI frees)."""

    def __init__(self, device: str = "auto", library_path: Optional[Path | str] = None) -> None:
        if device not in DEVICE_VALUES:
            raise ValueError(f"Unknown device {device!r}; expected one of {tuple(DEVICE_VALUES)}")
        if device != "cpu":
            _maybe_hint_cuda_library()
            _maybe_hint_rocm_library()
            _maybe_hint_tpu_library()
        self.device = device
        self.library_path = Path(library_path) if library_path else find_library_path()
        self._lib = _load_cdll(self.library_path)
        handle = self._lib.kiwi_create(DEVICE_VALUES[device])
        if not handle:
            raise KiwiBridgeError("kiwi_create returned NULL")
        self._handle: Optional[int] = handle

    def close(self) -> None:
        if self._handle:
            self._lib.kiwi_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "KiwiSession":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def runtime_info(self) -> str:
        if not self._handle:
            raise KiwiBridgeError("Session is closed")
        length = ctypes.c_size_t(0)
        raw = self._lib.kiwi_runtime_info(self._handle, ctypes.byref(length))
        return raw.decode("utf-8", errors="replace") if raw else "kiwi-zig-v2"

    def eval(self, source: str) -> KiwiEvalResult:
        if not self._handle:
            raise KiwiBridgeError("Session is closed")
        encoded = source.encode("utf-8")
        res = _CKiwiResult()
        self._lib.kiwi_eval(self._handle, encoded, len(encoded), ctypes.byref(res))
        status = STATUS_NAMES.get(res.status, f"status_{res.status}")
        text = (
            ctypes.string_at(res.text, res.text_len).decode("utf-8", errors="replace")
            if res.text
            else None
        )
        mime = (
            ctypes.string_at(res.display_mime, res.display_mime_len).decode("utf-8", errors="replace")
            if res.display_mime
            else None
        )
        data = (
            ctypes.string_at(res.display_data, res.display_data_len).decode("utf-8", errors="replace")
            if res.display_data
            else None
        )
        return KiwiEvalResult(
            status=status,
            echoed=bool(res.echoed),
            text=text,
            display_mime=mime,
            display_data=data,
        )

    def set_global_array(self, name: str, arr: Any) -> None:
        """Bind a NumPy ndarray (`bool`, `uint8`, `int32`, `int64`, `float32`, `float64`) into the session."""
        if not self._handle:
            raise KiwiBridgeError("Session is closed")
        import numpy as np

        a = np.ascontiguousarray(arr)
        dtype_code = DTYPE_CODES.get(a.dtype.name)
        if dtype_code is None:
            raise TypeError(f"Unsupported dtype {a.dtype}; expected one of {tuple(DTYPE_CODES)}")
        name_b = name.encode("utf-8")
        dims = (ctypes.c_int64 * a.ndim)(*[int(d) for d in a.shape])
        rc = self._lib.kiwi_set_array(
            self._handle, name_b, len(name_b), dtype_code, ctypes.c_void_p(a.ctypes.data), dims, a.ndim
        )
        if rc != 0:
            raise KiwiBridgeError(f"set_global_array({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")

    def get_global_array(self, name: str) -> Any:
        """Read a dense numeric/byte global back as a NumPy ndarray (copying out of the borrowed view)."""
        if not self._handle:
            raise KiwiBridgeError("Session is closed")
        import numpy as np

        name_b = name.encode("utf-8")
        view = _CKiwiArrayView()
        rc = self._lib.kiwi_get_array(self._handle, name_b, len(name_b), ctypes.byref(view))
        if rc != 0:
            raise KiwiBridgeError(f"get_global_array({name!r}) failed: {STATUS_NAMES.get(rc, rc)}")
        shape = tuple(int(view.dims[i]) for i in range(view.ndim))
        if view.dtype == 8:
            if view.len == 0:
                return np.empty(shape, dtype=np.float16)
            buf = (ctypes.c_uint16 * view.len).from_address(view.data)
            return np.ctypeslib.as_array(buf).view(np.float16).reshape(shape).copy()
        if view.dtype == 9:
            try:
                import ml_dtypes
                bf_dt = ml_dtypes.bfloat16
            except Exception:
                bf_dt = np.uint16
            if view.len == 0:
                return np.empty(shape, dtype=bf_dt)
            buf = (ctypes.c_uint16 * view.len).from_address(view.data)
            return np.ctypeslib.as_array(buf).view(bf_dt).reshape(shape).copy()
        ctype = CODE_TO_CTYPE.get(view.dtype)
        if ctype is None:
            raise KiwiBridgeError(f"Unsupported array view dtype code {view.dtype}")
        if view.len == 0:
            return np.empty(shape, dtype=np.dtype(ctype))
        buf = (ctype * view.len).from_address(view.data)
        return np.ctypeslib.as_array(buf).reshape(shape).copy()
