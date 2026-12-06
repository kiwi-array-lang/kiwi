from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

DEVICE_ENV_VAR = "KIWI_JUPYTER_DEVICE"
LIB_ENV_VAR = "KIWI_BRIDGE_LIB"
V2_LIB_ENV_VAR = "KIWI_V2_BRIDGE_LIB"


def jupyter_root() -> Path:
    return Path(__file__).resolve().parents[2]


def workspace_root() -> Path:
    return jupyter_root().parents[1]


def v2_root() -> Path:
    return workspace_root() / "implementations" / "kiwi-zig-v2"


def v2_python_src() -> Path:
    return v2_root() / "python"


def experiment_root() -> Path:
    return jupyter_root()


try:
    from kiwi_array.bridge import (
        STATUS_NAMES,
        KiwiBridgeError,
        KiwiEvalResult,
        KiwiSession as _BaseKiwiSession,
        find_library_path as _pkg_find_library_path,
        platform_library_name,
    )
except ImportError:
    _V2_PY = v2_python_src()
    if _V2_PY.exists() and str(_V2_PY) not in sys.path:
        sys.path.insert(0, str(_V2_PY))
    from kiwi_array.bridge import (  # noqa: E402
        STATUS_NAMES,
        KiwiBridgeError,
        KiwiEvalResult,
        KiwiSession as _BaseKiwiSession,
        find_library_path as _pkg_find_library_path,
        platform_library_name,
    )


def v2_library_path() -> Path:
    return v2_root() / "zig-out" / "lib" / platform_library_name("kiwi_bridge")


def _find_zig_binary() -> str:
    override = os.environ.get("KIWI_ZIG") or os.environ.get("ZIG")
    if override:
        return override
    ws_zig = workspace_root() / "tools" / "zig"
    if ws_zig.is_file():
        return str(ws_zig)
    return "zig"


def build_bridge(optimize: str = "ReleaseFast") -> None:
    if not (v2_root() / "build.zig").is_file():
        return
    env = dict(os.environ)
    env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(workspace_root() / ".artifacts" / "zig-cache"))
    subprocess.run(
        [_find_zig_binary(), "build", "bridge", f"-Doptimize={optimize}"],
        cwd=v2_root(),
        env=env,
        check=True,
    )


def find_library_path(path: Optional[str | Path] = None) -> Path:
    if path is not None:
        p = Path(path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Kiwi bridge library not found at {p}")
    env_path = (
        os.environ.get(V2_LIB_ENV_VAR)
        or os.environ.get(LIB_ENV_VAR)
        or os.environ.get("KIWI_JUPYTER_BRIDGE_LIB")
    )
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Kiwi bridge library not found at {p}")
    try:
        return _pkg_find_library_path()
    except KiwiBridgeError:
        pass
    candidate = v2_library_path()
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Kiwi v2 bridge library not found. Install `kiwi-array>=0.5.0` or build it with "
        f"`make build-v2-bridge` from {v2_root()}."
    )


class KiwiSession(_BaseKiwiSession):
    def __init__(
        self,
        device: str = "auto",
        library_path: Optional[str | Path] = None,
    ) -> None:
        resolved = find_library_path(library_path)
        super().__init__(device=device, library_path=resolved)


__all__ = [
    "DEVICE_ENV_VAR",
    "LIB_ENV_VAR",
    "STATUS_NAMES",
    "V2_LIB_ENV_VAR",
    "KiwiBridgeError",
    "KiwiEvalResult",
    "KiwiSession",
    "build_bridge",
    "experiment_root",
    "find_library_path",
    "jupyter_root",
    "platform_library_name",
    "v2_library_path",
    "v2_python_src",
    "v2_root",
    "workspace_root",
]
