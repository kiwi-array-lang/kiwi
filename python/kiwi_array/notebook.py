from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
import sys
import uuid
from typing import Optional

from .bridge import KiwiSession, find_library_path

_SESSION: Optional[KiwiSession] = None


def _get_session(device: str = "auto") -> KiwiSession:
    global _SESSION
    if _SESSION is None or _SESSION.device != device:
        if _SESSION is not None:
            _SESSION.close()
        _SESSION = KiwiSession(device=device)
    return _SESSION


def vegalite_embed_options() -> dict[str, object]:
    options: dict[str, object] = {"actions": False, "renderer": "canvas"}
    theme = os.environ.get("KIWI_VEGALITE_THEME", "").strip()
    if theme and theme.lower() not in {"default", "none"}:
        options["theme"] = theme
    return options


def vegalite_html(spec: object) -> str:
    elem_id = f"kiwi-vl-{uuid.uuid4().hex}"
    spec_json = json.dumps(spec, separators=(",", ":"))
    options_json = json.dumps(vegalite_embed_options(), separators=(",", ":"))
    return (
        f'<div id="{elem_id}"></div>'
        '<script src="https://cdn.jsdelivr.net/npm/vega@6"></script>'
        '<script src="https://cdn.jsdelivr.net/npm/vega-lite@6"></script>'
        '<script src="https://cdn.jsdelivr.net/npm/vega-embed@7"></script>'
        f'<script>(function(){{if(window.vegaEmbed)window.vegaEmbed("#{elem_id}",{spec_json},{options_json});}})();</script>'
    )


def _parse_device_flag(line: str, is_cell: bool) -> tuple[str, str]:
    if not is_cell:
        return "auto", line
    tokens = shlex.split(line) if line.strip() else []
    device = "auto"
    if "--gpu" in tokens:
        device = "gpu"
    elif "--cpu" in tokens:
        device = "cpu"
    return device, ""


def _run_code(code: str, device: str = "auto") -> None:
    from IPython.display import display

    sess = _get_session(device)
    for line_no, raw in enumerate(code.splitlines(), start=1):
        line = raw.rstrip("\r")
        trimmed = line.strip(" \t")
        if not trimmed or trimmed.startswith("/"):
            continue
        res = sess.eval(line)
        if res.status != "ok":
            raise RuntimeError(f"kiwi line {line_no}: !{res.status}")
        if res.echoed and res.text is not None:
            if res.display_mime and res.display_data and "vegalite" in res.display_mime:
                try:
                    spec = json.loads(res.display_data)
                    display(
                        {"text/plain": res.text, res.display_mime: spec, "text/html": vegalite_html(spec)},
                        raw=True,
                    )
                    continue
                except json.JSONDecodeError:
                    pass
            print(res.text)


def load_ipython_extension(ipython) -> None:
    from IPython.core.magic import Magics, line_cell_magic, line_magic, magics_class

    @magics_class
    class KiwiMagics(Magics):
        @line_cell_magic("k")
        def k(self, line: str, cell: Optional[str] = None) -> None:
            device, _ = _parse_device_flag(line, cell is not None)
            _run_code(cell if cell is not None else line, device=device)

        @line_cell_magic("kiwi")
        def kiwi(self, line: str, cell: Optional[str] = None) -> None:
            device, _ = _parse_device_flag(line, cell is not None)
            _run_code(cell if cell is not None else line, device=device)

        @line_magic("kinfo")
        def kinfo(self, line: str = "") -> None:
            device = "gpu" if "--gpu" in line else ("cpu" if "--cpu" in line else "auto")
            sess = _get_session(device)
            print(f"kiwi      : {sess.runtime_info()}")
            print(f"library   : {find_library_path()}")
            print(f"python    : {sys.version.split()[0]} ({platform.platform()})")
            if platform.system() == "Linux":
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                        text=True,
                        timeout=3,
                    ).strip()
                    print(f"nvidia-smi: {out}")
                except Exception:
                    print("nvidia-smi: not available")

        @line_magic("ksmoke")
        def ksmoke(self, line: str = "") -> None:
            device = "gpu" if "--gpu" in line else ("cpu" if "--cpu" in line else "auto")
            sess = _get_session(device)
            checks = [
                ("sum", "+/!100", "4950"),
                ("matmul_f32", "a:64 64#1.0e; +/+/(+/*)\\:[a;a]", "262144.0"),
                ("groupby", "k:100#!4; v:100#1; #(+/'v@=k)", "4"),
                ("fromcsv", '+/fromcsv["k,v\\na,10\\nb,20\\n"][`v]', "30"),
            ]
            for name, expr, want in checks:
                res = sess.eval(expr)
                ok = res.status == "ok" and res.text == want
                print(f"[{'PASS' if ok else 'FAIL'}] {name}: got={res.text!r} want={want!r} ({res.status})")

    ipython.register_magics(KiwiMagics)


def unload_ipython_extension(ipython) -> None:
    global _SESSION
    if _SESSION is not None:
        _SESSION.close()
        _SESSION = None
