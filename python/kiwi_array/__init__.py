from __future__ import annotations

from .bridge import (
    STATUS_NAMES,
    KiwiBridgeError,
    KiwiEvalResult,
    KiwiSession,
    find_cli_path,
    find_library_path,
    platform_library_name,
)

__version__ = "0.5.4"


def load_ipython_extension(ipython) -> None:
    from .notebook import load_ipython_extension as _load

    _load(ipython)


def unload_ipython_extension(ipython) -> None:
    from .notebook import unload_ipython_extension as _unload

    _unload(ipython)


__all__ = [
    "__version__",
    "STATUS_NAMES",
    "KiwiBridgeError",
    "KiwiEvalResult",
    "KiwiSession",
    "find_cli_path",
    "find_library_path",
    "load_ipython_extension",
    "platform_library_name",
    "unload_ipython_extension",
]
