# Kiwi Jupyter Kernel

`kiwi-array-jupyter` is the Jupyter kernel for **Kiwi** (`kiwi-zig-v2`).

It runs a lightweight `ipykernel` host that loads `libkiwi_bridge` from the installed `kiwi-array` wheel (or a local `kiwi-zig-v2` checkout) over the unified `kiwi.h` C ABI:

```text
Jupyter -> ipykernel -> ctypes -> libkiwi_bridge -> Kiwi v2 Session
```

## Install

```bash
pip install kiwi-array-jupyter
kiwi-array-jupyter-install --user
```

Installing `kiwi-array-jupyter` automatically pulls in `kiwi-array>=0.7.0`, which bundles the self-contained native `libkiwi_bridge` library and `kiwi` CLI (~1.0 MB). No separate backend packages are required.

## Features

- Stateful execution across cells with balanced multiline statement grouping.
- Assignments suppress output; echoed results render in the notebook.
- Rich `text/html` table previews and Vega-Lite JSON specs (`` `j@... ``) emitting `application/vnd.vegalite.v5+json` display bundles.
- Built-in Parquet (`readparquet`/`fromparquet`/`pqmeta` with pushdown & globs), table joins (`lj`/`ij`/`aj`/`wj`/`wj1`), multi-aggregate group-by (`gb`), Arrow IPC (`fromipc`/`toipc`), CSV, JSON, and file I/O.
- Built-in completion, `inspect`, and delimiter-aware `is_complete`.
- Set `KIWI_JUPYTER_DEVICE=cpu|gpu|auto` or `KIWI_BRIDGE_LIB=/path/to/libkiwi_bridge.*` to override runtime settings.

## Local Development & Tests

```bash
make build-v2-bridge
cd extensions/jupyter-kiwi && uv run --python 3.11.13 pytest -v
```
