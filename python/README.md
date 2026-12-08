# kiwi-array

Zero-dependency Python bindings, CLI (`kiwi`), IPython/Jupyter magic (`%k` / `%%kiwi`), and Apache Arrow C Data Interface bridge for the `kiwi-zig-v2` array language runtime (CPU SIMD + BLAS + Apple Metal + NVIDIA CUDA + AMD ROCm/HIP + Cloud TPU).

## Quickstart

```python
import numpy as np
import kiwi_array as kiwi

with kiwi.Session() as k:
    k["x"] = np.arange(1000, dtype=np.float64)
    print(k.eval("+/x*x").text)
    out = k.to_numpy("x")
```

## Zero-Copy Arrow Interop (DuckDB, Polars, PyArrow, Pandas)

`Session` implements the Apache Arrow PyCapsule Interface (`__arrow_c_stream__` / `__arrow_c_array__`) with zero required Python dependencies:

```python
import duckdb, polars as pl
import kiwi_array as kiwi

with kiwi.Session() as k:
    k["trades"] = duckdb.sql("SELECT sym, px, qty, dt FROM 'trades.parquet'")
    k.eval("vwap: (+/trades[`px]*trades[`qty]) % +/trades[`qty]")
    print("VWAP:", k["vwap"])

    # Export a Kiwi table zero-copy back to Polars / PyArrow / DuckDB:
    k.eval("out: +`sym`notional!(trades[`sym]; trades[`px]*trades[`qty])")
    df = pl.DataFrame(k.to_arrow("out"))
```

## Jupyter / Colab / Kaggle Magic

```python
%load_ext kiwi_array
```

```python
%%kiwi -i trades,W -o summary
summary: (+/trades[`px]*trades[`qty]) % +/trades[`qty]
```

## CLI File I/O, Parquet Pushdown, Joins & Arrow IPC Pipes

```sh
kiwi -e 't: readparquet["trades_*.parquet"; `sym`px`qty; (`qty; `gt; 100)]; gb[`sym; t; ((`n; #; `px); (`vwap; `wavg; `qty; `px))]'
kiwi -e 't: fromcsv read "trades.csv"; (+/t[`px]*t[`qty]) % +/t[`qty]'
cat batch.arrows | kiwi -e 't: fromipc read "-"; write["-"; toipc t]'
```
