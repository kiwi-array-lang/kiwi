from __future__ import annotations

import json
import os
import re
from typing import Any

from ipykernel.kernelbase import Kernel

from . import __version__
from .binding import DEVICE_ENV_VAR, LIB_ENV_VAR, Session
from .execution import CellExecutionError, CellOutput, execute_cell, simple_is_complete

SYMBOL_DOCS = {
    "aj": "aj[keys;left;right] performs an as-of temporal join (exact leading partition keys, prevailing right.t <= left.t).",
    "date": "date[y;m;d] returns civil days since 2000-01-01 (K2000 epoch).",
    "ema": "ema[alpha;x] or ema[alpha;g;x] computes parallel-prefix 1D/2D or per-group streaming exponential moving average.",
    "exp": "exp[x] applies the elementwise exponential.",
    "fromcsv": "fromcsv[s] parses an RFC-4180 CSV string into a typed Kiwi table.",
    "fromipc": "fromipc[bytes] decodes an Arrow IPC file (Feather v2) or stream into a Kiwi table.",
    "fromjson": "fromjson[s] parses a JSON string into Kiwi dicts, arrays, and scalars.",
    "fromparquet": "fromparquet[bytes] or fromparquet[cols;bytes;preds;syms;rgs] decodes an Apache Parquet buffer with column projection, RG pruning, .sym interning, and RG windowing.",
    "fromsafetensors": "fromsafetensors[bytes] or fromsafetensors[names;bytes] decodes a HuggingFace .safetensors buffer into a dict of tensors.",
    "gb": "gb[keys;tbl;aggs] or gb[keys;tbl;aggs;mask] runs single-pass parallel multi-aggregate group-by (sum, min, max, avg, wavg, count, first, last, argmax, argmin).",
    "ij": "ij[keys;left;right] performs an inner equi-join (1:1 and 1:N right duplicates).",
    "lj": "lj[keys;left;right] performs a left equi-join, overlaying non-null values from right onto colliding non-key columns.",
    "log": "log[x] applies the elementwise natural logarithm.",
    "matmul": "matmul[a;b] performs 2D or batched 3D/4D float GEMM (CPU/Metal/CUDA/ROCm/TPU).",
    "pqmeta": "pqmeta[path] reads Parquet footer statistics (rg, col, rows, nulls, min, max) for a file or glob without loading row data.",
    "read": "read[path] reads a file (or \"-\" for stdin) into a byte/string vector.",
    "readparquet": "readparquet[path;cols;preds;syms;rgs] reads Parquet file(s) or globs via pread with projection, predicate pushdown, .sym interning, and RG windowing.",
    "readsafetensors": "readsafetensors[path] or readsafetensors[path;names] reads .safetensors tensor(s) via parallel pread into 16-KB-aligned arrays.",
    "reshape": "reshape[dims;x] returns a zero-copy N-D tensor view with shape `dims`.",
    "sin": "sin[x] applies the elementwise sine.",
    "cos": "cos[x] applies the elementwise cosine.",
    "sqrt": "sqrt[x] applies the elementwise square root.",
    "tanh": "tanh[x] applies the elementwise hyperbolic tangent.",
    "tocsv": "tocsv[tbl] serializes a Kiwi table into an RFC-4180 CSV string.",
    "toipc": "toipc[tbl] serializes a Kiwi table into an Arrow IPC stream byte vector.",
    "tojson": "tojson[x] serializes a Kiwi value (table, dict, array, scalar) into JSON.",
    "wj": "wj[w;keys;left;(right;agg...)] performs a prevailing-plus-window join ([w0, w1] plus prevailing value at w0) with parallel native aggs and lambdas.",
    "wj1": "wj1[w;keys;left;(right;agg...)] performs a strict closed-window join [w0, w1] with parallel native aggs and K lambdas.",
    "write": "write[path;bytes] writes a byte/string vector to disk and returns bytes written.",
}
COMPLETION_WORDS = tuple(sorted(SYMBOL_DOCS))


class KiwiKernel(Kernel):
    implementation = "kiwi-array-jupyter"
    implementation_version = __version__
    language = "kiwi"
    language_version = __version__
    banner = f"Kiwi {__version__} kernel"
    language_info = {
        "name": "kiwi",
        "mimetype": "text/x-kiwi",
        "file_extension": ".k",
        "pygments_lexer": "text",
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        device = os.environ.get(DEVICE_ENV_VAR, "auto")
        library_path = os.environ.get(LIB_ENV_VAR)
        self._session = Session(device=device, library_path=library_path)

    def do_execute(
        self,
        code: str,
        silent: bool,
        store_history: bool = True,
        user_expressions: Any = None,
        allow_stdin: bool = False,
    ) -> dict[str, Any]:
        del store_history, allow_stdin
        try:
            outputs = execute_cell(self._session, code)
        except CellExecutionError as exc:
            if not silent:
                self.send_response(
                    self.iopub_socket,
                    "error",
                    {
                        "ename": "KiwiError",
                        "evalue": str(exc),
                        "traceback": [],
                    },
                )
            return {
                "status": "error",
                "ename": "KiwiError",
                "evalue": str(exc),
                "traceback": [],
            }

        if not silent:
            for output in outputs[:-1]:
                self.send_response(
                    self.iopub_socket,
                    "stream",
                    {
                        "name": "stdout",
                        "text": output.text + "\n",
                    },
                )

            if outputs:
                last = outputs[-1]
                self.send_response(
                    self.iopub_socket,
                    "execute_result",
                    {
                        "execution_count": self.execution_count,
                        "data": _display_data_for_output(last),
                        "metadata": {},
                    },
                )

        return {
            "status": "ok",
            "execution_count": self.execution_count,
            "payload": [],
            "user_expressions": {},
        }

    def do_complete(self, code: str, cursor_pos: int) -> dict[str, Any]:
        prefix = _completion_prefix(code[:cursor_pos])
        matches = [word for word in COMPLETION_WORDS if prefix and word.startswith(prefix)]
        return {
            "matches": matches,
            "cursor_start": cursor_pos - len(prefix),
            "cursor_end": cursor_pos,
            "metadata": {},
            "status": "ok",
        }

    def do_inspect(
        self,
        code: str,
        cursor_pos: int,
        detail_level: int = 0,
        omit_sections: Any = (),
    ) -> dict[str, Any]:
        del detail_level, omit_sections
        symbol = _symbol_at_cursor(code, cursor_pos)
        if symbol is None:
            return {
                "status": "ok",
                "found": False,
                "data": {},
                "metadata": {},
            }
        doc = SYMBOL_DOCS.get(symbol)
        if doc is None:
            return {
                "status": "ok",
                "found": False,
                "data": {},
                "metadata": {},
            }
        return {
            "status": "ok",
            "found": True,
            "data": {"text/plain": doc},
            "metadata": {},
        }

    def do_is_complete(self, code: str) -> dict[str, Any]:
        status = simple_is_complete(code)
        reply = {"status": status}
        if status == "incomplete":
            reply["indent"] = " "
        return reply

    def do_shutdown(self, restart: bool) -> dict[str, Any]:
        self._session.close()
        return {"status": "ok", "restart": restart}


def _completion_prefix(code: str) -> str:
    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", code)
    if match is None:
        return ""
    return match.group(0)


def _symbol_at_cursor(code: str, cursor_pos: int) -> str | None:
    for match in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", code):
        if match.start() <= cursor_pos <= match.end():
            return match.group(0)
    return None


def _display_data_for_output(output: CellOutput) -> dict[str, Any]:
    data: dict[str, Any] = {"text/plain": output.text}
    if output.display_mime is None or output.display_data is None:
        return data
    if output.display_mime == "text/html":
        data["text/html"] = output.display_data
        return data
    try:
        data[output.display_mime] = json.loads(output.display_data)
    except json.JSONDecodeError:
        pass
    return data
