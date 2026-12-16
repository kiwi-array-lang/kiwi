from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
import sys
import uuid
from typing import Optional

from .bridge import Session, find_library_path

_SESSION: Optional[Session] = None


def session(device: str = "auto") -> Session:
    """Return the shared interactive notebook Kiwi Session (recreated if `device` changes)."""
    global _SESSION
    if _SESSION is None or _SESSION.device != device:
        if _SESSION is not None:
            _SESSION.close()
        _SESSION = Session(device=device)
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


def _parse_magic_args(line: str) -> tuple[str, list[str], list[str]]:
    tokens = shlex.split(line) if line.strip() else []
    device = "auto"
    inputs: list[str] = []
    outputs: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--gpu":
            device = "gpu"
        elif tok == "--cpu":
            device = "cpu"
        elif tok == "--auto":
            device = "auto"
        elif tok in ("-i", "--in") and i + 1 < len(tokens):
            i += 1
            inputs.extend(n.strip() for n in tokens[i].split(",") if n.strip())
        elif tok in ("-o", "--out") and i + 1 < len(tokens):
            i += 1
            outputs.extend(n.strip() for n in tokens[i].split(",") if n.strip())
        i += 1
    return device, inputs, outputs


def _run_code(
    code: str,
    device: str = "auto",
    inputs: Optional[list[str]] = None,
    outputs: Optional[list[str]] = None,
    user_ns: Optional[dict[str, object]] = None,
    execution: int = 0,
) -> None:
    from IPython.display import display

    sess = session(device)
    if inputs and user_ns is not None:
        for name in inputs:
            if name not in user_ns:
                raise KeyError(f"%%kiwi -i: Python variable {name!r} is not defined")
            sess[name] = user_ns[name]

    for line_no, raw in enumerate(code.splitlines(), start=1):
        line = raw.rstrip("\r")
        trimmed = line.strip(" \t")
        if not trimmed or trimmed.startswith("/"):
            continue
        # Each line is a separate input. Encode its notebook position without
        # retaining source text or an ever-growing table of prior definitions.
        tag = 0
        if 0 <= execution <= 0xFFFF and line_no <= 0xFFFF and sess.supports_source_ids:
            tag = (execution << 16) | line_no
        res = sess.eval(line, source_id=tag)
        if res.status != "ok":
            if res.echoed and res.text:
                print(res.text)
            if not res.source_id or not res.byte_column:
                raise RuntimeError(f"kiwi line {line_no}: !{res.status}")
            cell, row = divmod(res.source_id, 65536)
            where = f"In [{cell}], " if cell else ""
            message = f"kiwi {where}line {row}, byte column {res.byte_column}: !{res.status}"
            if res.source_id == tag:
                message += f"\n{line}"
            raise RuntimeError(message)
        if res.echoed and res.text is not None:
            if res.display_mime == "text/html" and res.display_data:
                display({"text/plain": res.text, "text/html": res.display_data}, raw=True)
                continue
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

    if outputs and user_ns is not None:
        for name in outputs:
            user_ns[name] = sess[name]


def load_ipython_extension(ipython) -> None:
    from IPython.core.magic import Magics, line_cell_magic, line_magic, magics_class

    @magics_class
    class KiwiMagics(Magics):
        @line_cell_magic("k")
        def k(self, line: str, cell: Optional[str] = None) -> None:
            self.kiwi(line, cell)

        @line_cell_magic("kiwi")
        def kiwi(self, line: str, cell: Optional[str] = None) -> None:
            if cell is None:
                _run_code(line, device="auto", execution=self.shell.execution_count)
            else:
                device, inputs, outputs = _parse_magic_args(line)
                _run_code(cell, device=device, inputs=inputs, outputs=outputs,
                          user_ns=self.shell.user_ns, execution=self.shell.execution_count)

        @line_magic("kinfo")
        def kinfo(self, line: str = "") -> None:
            device = "gpu" if "--gpu" in line else ("cpu" if "--cpu" in line else "auto")
            sess = session(device)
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
            sess = session(device)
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
