# kiwi-array

Self-contained Python runtime, CLI, and IPython magics for **Kiwi** (`kiwi-zig-v2`) — a compact K-like array language with native SIMD, Accelerate/Metal (macOS), and dynamic CUDA/cuBLAS (Linux).

## Install

```bash
pip install kiwi-array
```

Each platform wheel bundles the native `libkiwi_bridge` shared library and `kiwi` CLI binary (~600 KB total; no separate backend packages required).

## Python API

```python
import numpy as np
from kiwi_array import KiwiSession

with KiwiSession() as k:
    print(k.eval("+/1 2 3 * 10").text)  # 60
    k.set_global_array("x", np.arange(1000, dtype=np.float64))
    print(k.eval("(+/x)%#x").text)      # 499.5
    out = k.get_global_array("x")
```

## IPython / Colab / Kaggle Magics

```python
%load_ext kiwi_array
```

```text
%%k
x:10+2*!6
(+/x)%#x
```

`%%kiwi` is an alias for `%%k`. Use `%kinfo` and `%ksmoke` (with optional `--gpu` or `--cpu`) for runtime diagnostics. Vega-Lite specs emitted with `` `j@... `` render inline automatically (set `KIWI_VEGALITE_THEME=dark` for dark mode).

## CLI & Jupyter Kernel

```bash
kiwi -e "+/!100"
pip install kiwi-array-jupyter
kiwi-array-jupyter-install --user
```
