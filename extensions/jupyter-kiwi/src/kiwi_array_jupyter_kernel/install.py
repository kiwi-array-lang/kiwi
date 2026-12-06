from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any, Optional, Sequence

from jupyter_client.kernelspec import KernelSpecManager

from .binding import (
    DEVICE_ENV_VAR,
    LIB_ENV_VAR,
    build_bridge,
    experiment_root,
    find_library_path,
    v2_python_src,
)

DEFAULT_KERNEL_NAME = "kiwi"
DEFAULT_DISPLAY_NAME = "Kiwi"


def default_logo_candidates() -> list[Path]:
    return [
        experiment_root() / "src" / "kiwi_array_jupyter_kernel" / "assets" / "kernel-logo.png",
    ]


def find_logo_path(path: Optional[str | Path] = None) -> Optional[Path]:
    if path is not None:
        candidate = Path(path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Kiwi kernel logo not found at {candidate}")

    for candidate in default_logo_candidates():
        if candidate.is_file():
            return candidate
    return None


def write_kernel_logos(dst_dir: Path, logo_path: Optional[str | Path] = None) -> None:
    resolved = find_logo_path(logo_path)
    if resolved is not None:
        for name in ("logo-32x32.png", "logo-64x64.png"):
            shutil.copy2(resolved, dst_dir / name)
        return

    resource = resources.files("kiwi_array_jupyter_kernel") / "assets" / "kernel-logo.png"
    with resources.as_file(resource) as resource_path:
        for name in ("logo-32x32.png", "logo-64x64.png"):
            shutil.copy2(resource_path, dst_dir / name)


def source_python_paths() -> list[Path]:
    candidates = [
        experiment_root() / "src",
        v2_python_src(),
    ]
    return [path for path in candidates if path.exists()]


def build_kernel_spec(
    display_name: str = DEFAULT_DISPLAY_NAME,
    device: str = "auto",
    python_executable: Optional[str] = None,
    library_path: Optional[str] = None,
    python_path: Optional[Sequence[str | Path]] = None,
) -> dict[str, Any]:
    python_cmd = python_executable or sys.executable
    env: dict[str, str] = {
        DEVICE_ENV_VAR: device,
    }
    if python_path:
        paths = [str(Path(path)) for path in python_path]
        existing_python_path = os.environ.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            os.pathsep.join([*paths, existing_python_path])
            if existing_python_path
            else os.pathsep.join(paths)
        )
    if library_path is not None:
        env[LIB_ENV_VAR] = library_path
    return {
        "argv": [python_cmd, "-m", "kiwi_array_jupyter_kernel", "-f", "{connection_file}"],
        "display_name": display_name,
        "language": "kiwi",
        "env": env,
    }


def install_kernel(
    name: str = DEFAULT_KERNEL_NAME,
    display_name: str = DEFAULT_DISPLAY_NAME,
    device: str = "auto",
    user: bool = True,
    prefix: Optional[str] = None,
    skip_build: bool = False,
    optimize: str = "ReleaseFast",
) -> str:
    if not skip_build:
        try:
            find_library_path()
        except FileNotFoundError:
            build_bridge(optimize=optimize)

    library_path = str(find_library_path())
    spec = build_kernel_spec(
        display_name=display_name,
        device=device,
        library_path=library_path,
        python_path=source_python_paths(),
    )

    with tempfile.TemporaryDirectory(prefix="kiwi-kernelspec-") as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "kernel.json").write_text(json.dumps(spec, indent=2) + "\n")
        write_kernel_logos(tmp_path)
        manager = KernelSpecManager()
        return manager.install_kernel_spec(
            str(tmp_path),
            kernel_name=name,
            user=user,
            prefix=prefix,
        )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Install the Kiwi Jupyter kernel spec (kiwi-zig-v2).")
    parser.add_argument("--name", default=DEFAULT_KERNEL_NAME)
    parser.add_argument("--display-name", default=DEFAULT_DISPLAY_NAME)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--sys-prefix", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--optimize", default="ReleaseFast")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    prefix = sys.prefix if args.sys_prefix else args.prefix
    user = prefix is None
    destination = install_kernel(
        name=args.name,
        display_name=args.display_name,
        device=args.device,
        user=user,
        prefix=prefix,
        skip_build=args.skip_build,
        optimize=args.optimize,
    )
    print(f"Installed Kiwi Jupyter kernel to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
