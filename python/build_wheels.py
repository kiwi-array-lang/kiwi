#!/usr/bin/env python3
"""Build self-contained PEP 427 wheels for `kiwi-array` (macOS arm64, Linux x86_64/aarch64)
and optionally `kiwi-array-jupyter` into `implementations/kiwi-zig-v2/dist/`."""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PKG_NAME = "kiwi_array"
DIST_NAME = "kiwi-array"

ROOT = Path(__file__).resolve().parent.parent  # implementations/kiwi-zig-v2 or public repo root
REPO_ROOT = ROOT.parent.parent
VERSION_FILE = ROOT / "src" / "version.zig"
MONOREPO_ZIG = REPO_ROOT / "tools" / "zig"
ZIG_CACHE = (REPO_ROOT / ".artifacts" / "zig-cache") if MONOREPO_ZIG.is_file() else (ROOT / ".zig-cache" / "global")
PKG_SRC = ROOT / "python" / PKG_NAME
README_PATH = ROOT / "python" / "README.md"
JUPYTER_DIR = (ROOT / "extensions" / "jupyter-kiwi") if (ROOT / "extensions" / "jupyter-kiwi").is_dir() else (REPO_ROOT / "extensions" / "jupyter-kiwi")
DIST_DIR = ROOT / "dist"


def resolve_zig() -> str:
    env_zig = os.environ.get("ZIG_BIN") or os.environ.get("ZIG")
    if env_zig:
        return env_zig
    if MONOREPO_ZIG.is_file():
        return str(MONOREPO_ZIG)
    found = shutil.which("zig")
    if found:
        return found
    raise FileNotFoundError("Could not locate zig binary (set ZIG_BIN or put zig on PATH)")


TARGETS = [
    {
        "name": "macos-arm64",
        "zig_target": "aarch64-macos.14.0",
        "zig_cpu": None,
        "lib_name": "libkiwi_bridge.dylib",
        "cli_name": "kiwi",
        "wheel_tag": "py3-none-macosx_14_0_arm64",
    },
    {
        "name": "linux-x86_64",
        "zig_target": "x86_64-linux-gnu.2.28",
        "zig_cpu": "x86_64_v3",
        "lib_name": "libkiwi_bridge.so",
        "cli_name": "kiwi",
        "wheel_tag": "py3-none-manylinux_2_28_x86_64",
    },
    {
        "name": "linux-aarch64",
        "zig_target": "aarch64-linux-gnu.2.28",
        "zig_cpu": None,
        "lib_name": "libkiwi_bridge.so",
        "cli_name": "kiwi",
        "wheel_tag": "py3-none-manylinux_2_28_aarch64",
    },
]


def read_version() -> str:
    text = VERSION_FILE.read_text(encoding="utf-8")
    match = re.search(r'pub const string = "([^"]+)";', text)
    if not match:
        raise RuntimeError(f"Could not parse version from {VERSION_FILE}")
    # Convert the SemVer release candidate suffix to PEP 440.
    return re.sub(r"-rc\.(\d+)$", r"rc\1", match.group(1))


def record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def build_native_artifacts(spec: dict[str, str | None], prefix: Path) -> tuple[Path, Path]:
    cmd = [
        resolve_zig(),
        "build",
        "cli",
        "bridge",
        f"-Dtarget={spec['zig_target']}",
        "-Doptimize=ReleaseFast",
        "--prefix",
        str(prefix),
    ]
    if spec["zig_cpu"]:
        cmd.append(f"-Dcpu={spec['zig_cpu']}")
    env = os.environ.copy()
    env["ZIG_GLOBAL_CACHE_DIR"] = str(ZIG_CACHE)
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    lib_path = prefix / "lib" / str(spec["lib_name"])
    cli_path = prefix / "bin" / str(spec["cli_name"])
    if not lib_path.is_file():
        raise FileNotFoundError(f"Expected built library at {lib_path}")
    if not cli_path.is_file():
        raise FileNotFoundError(f"Expected built CLI at {cli_path}")
    return lib_path, cli_path


def build_wheel(spec: dict[str, str | None], version: str, dist_dir: Path) -> Path:
    dist_dir.mkdir(parents=True, exist_ok=True)
    readme_text = README_PATH.read_text(encoding="utf-8") if README_PATH.is_file() else ""
    with tempfile.TemporaryDirectory(prefix=f"kiwi-array-{spec['name']}-") as td:
        lib_path, cli_path = build_native_artifacts(spec, Path(td))
        whl_path = dist_dir / f"{PKG_NAME}-{version}-{spec['wheel_tag']}.whl"
        dist_info = f"{PKG_NAME}-{version}.dist-info"

        entries: list[tuple[str, bytes, int]] = []
        for py_file in sorted(PKG_SRC.glob("*.py")):
            entries.append((f"{PKG_NAME}/{py_file.name}", py_file.read_bytes(), 0o644))
        entries.append((f"{PKG_NAME}/_native/{lib_path.name}", lib_path.read_bytes(), 0o755))
        entries.append((f"{PKG_NAME}/_native/{cli_path.name}", cli_path.read_bytes(), 0o755))

        metadata = (
            "Metadata-Version: 2.1\n"
            f"Name: {DIST_NAME}\n"
            f"Version: {version}\n"
            "Summary: Compact all-Zig K-like array language runtime, CLI, and IPython magics (SIMD, Metal, CUDA)\n"
            "Home-page: https://kiwilang.com\n"
            "Project-URL: Homepage, https://kiwilang.com\n"
            "Project-URL: Repository, https://github.com/kiwi-array-lang/kiwi\n"
            "Requires-Python: >=3.10\n"
            "Provides-Extra: notebook\n"
            'Requires-Dist: ipython>=8; extra == "notebook"\n'
            "Provides-Extra: jupyter\n"
            f'Requires-Dist: kiwi-array-jupyter>={version}; extra == "jupyter"\n'
            "Description-Content-Type: text/markdown\n"
            "\n"
            f"{readme_text}"
        ).encode("utf-8")
        wheel_meta = (
            "Wheel-Version: 1.0\n"
            "Generator: kiwi-array-build-wheels\n"
            "Root-Is-Purelib: false\n"
            f"Tag: {spec['wheel_tag']}\n"
        ).encode("utf-8")
        entry_points = (
            "[console_scripts]\n"
            "kiwi = kiwi_array.cli:main\n"
        ).encode("utf-8")

        entries.append((f"{dist_info}/METADATA", metadata, 0o644))
        entries.append((f"{dist_info}/WHEEL", wheel_meta, 0o644))
        entries.append((f"{dist_info}/entry_points.txt", entry_points, 0o644))

        record_lines = [
            f"{arcname},{record_hash(data)},{len(data)}"
            for arcname, data, _ in entries
        ]
        record_lines.append(f"{dist_info}/RECORD,,")
        record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

        with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for arcname, data, mode in entries:
                zi = zipfile.ZipInfo(arcname, date_time=(2026, 12, 5, 0, 0, 0))
                zi.create_system = 3  # UNIX (required for pip to restore +x bits on Linux/macOS)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = (0o100000 | (mode & 0o777)) << 16
                zf.writestr(zi, data)
            zi_rec = zipfile.ZipInfo(f"{dist_info}/RECORD", date_time=(2026, 12, 5, 0, 0, 0))
            zi_rec.create_system = 3
            zi_rec.compress_type = zipfile.ZIP_DEFLATED
            zi_rec.external_attr = (0o100000 | 0o644) << 16
            zf.writestr(zi_rec, record_bytes)

        # Verify bundled native CLI retains UNIX 0o100755 executable metadata inside the wheel ZIP.
        with zipfile.ZipFile(whl_path, "r") as zf:
            cli_info = zf.getinfo(f"{PKG_NAME}/_native/{cli_path.name}")
            if cli_info.create_system != 3 or (cli_info.external_attr >> 16) != 0o100755:
                raise RuntimeError(
                    f"Unexpected ZIP permissions on {cli_info.filename}: "
                    f"create_system={cli_info.create_system} mode={oct(cli_info.external_attr >> 16)}"
                )

        print(f"Built {whl_path.name} ({whl_path.stat().st_size / 1024:.1f} KB)")
        return whl_path


def build_jupyter_package(dist_dir: Path) -> None:
    dist_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["uv", "build", "--python", sys.executable, "--wheel", "--sdist", "--out-dir", str(dist_dir)]
    print("+", " ".join(cmd), f"(cwd={JUPYTER_DIR})", flush=True)
    subprocess.run(cmd, cwd=str(JUPYTER_DIR), check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build kiwi-array and kiwi-array-jupyter release wheels.")
    parser.add_argument(
        "targets",
        nargs="*",
        help="Optional target names (macos-arm64, linux-x86_64, linux-aarch64). Default: all.",
    )
    parser.add_argument("--skip-jupyter", action="store_true", help="Skip building kiwi-array-jupyter.")
    parser.add_argument("--dist-dir", type=Path, default=DIST_DIR, help="Output directory for built artifacts.")
    parser.add_argument("--version", type=str, default=None, help="Override wheel version (e.g. 0.5.7rc1).")
    args = parser.parse_args()

    version = args.version or read_version()
    known = {spec["name"] for spec in TARGETS}
    unknown = [t for t in args.targets if t not in known]
    if unknown:
        parser.error(f"Unknown targets: {unknown}. Choose from: {sorted(known)}")

    for spec in TARGETS:
        if args.targets and spec["name"] not in args.targets:
            continue
        build_wheel(spec, version, args.dist_dir)

    if not args.skip_jupyter:
        build_jupyter_package(args.dist_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
