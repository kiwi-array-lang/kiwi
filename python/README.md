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

## Session memory budget

```python
import kiwi_array as kiwi

with kiwi.Session(memory_limit_bytes=96 * 1024**2) as k:
    print(k.eval("+/!10000").text)
    print(k.memory_usage())  # live_bytes, peak_bytes, rejected
```

The optional positive byte limit covers live session allocations across
evaluations. A limited session uses serial CPU execution with pooling disabled.
A library without this feature cannot open a limited session. Creation can
raise MemoryError and evaluation can report oom. Discard the session after
a failed request if partial assignments matter. Counters span the session
lifetime. Ordinary sessions return None from memory_usage().

Allow additional memory for Python, stacks, external libraries and allocator
overhead. Use process isolation for an RSS limit or execution deadline.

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
kiwi -e "t:readparquet[\"trades_*.parquet\"; \`sym\`px\`qty; (\`qty; \`gt; 100)]; g:=t[\`sym]; q:t[\`qty]; v:q*t[\`px]; +\`sym\`n\`vwap!(!g;.#'g;(.+/'v@g)%.+/'q@g)"
kiwi -e 't: fromcsv read "trades.csv"; (+/t[`px]*t[`qty]) % +/t[`qty]'
cat batch.arrows | kiwi -e 't: fromipc read "-"; write["-"; toipc t]'
```

### Streaming flat Parquet output

The CPU bridge writes new files from rows, columns or live Kiwi tables.
This example writes one group of nullable columns and reads it back.

```python
from kiwi_array import Session
from kiwi_array.parquet import write_parquet

schema = {"name": "VARCHAR", "score": "DOUBLE"}
columns = {"name": ["pear", "lime", None], "score": [3.0, None, 2.5]}
count = write_parquet("fruit.parquet", schema, columns, compression=None)
with Session() as k:
    k["path"] = "fruit.parquet"
    assert k.eval("#readparquet path").text == str(count)
```

For tuples, supply an iterable in schema order. For columns, supply a
dictionary of equally sized, sliceable sequences. Both inputs use
`row_group_size=50000` by default. Flat schemas support BOOLEAN, BIGINT,
DOUBLE, VARCHAR and TIMESTAMP. Use integer microseconds since the Unix
epoch for timezone-free timestamps, and None for nulls. The row and
column writers preserve the full BIGINT range on disk. When reading
back into Kiwi, the signed 64-bit minimum (`-2**63`) represents null.

The default
`compression="auto"` uses Zstd level 3 through a discoverable system
libzstd or Python 3.14's `compression.zstd`, falling back to uncompressed
pages if neither is available. Set `compression="zstd"` to require Zstd
or `compression=None` for uncompressed pages. Use `"snappy"` with system
libsnappy or `"lz4"` (alias `"lz4_raw"`) with liblz4. Missing requested
providers fail before file creation. These settings apply to new
pages. Copied chunks retain their original compression.

To save one named table of 1 to 1,000,000 rows as a single row group,
select its columns in schema order. The writer builds a compact symbol
dictionary for each column. Ordinary `to_arrow` retains zero-copy indices.

```python
with Session() as k:
    k.eval("t:+`name`id!(`pear`lime;10 20)")
    k.write_parquet("table.parquet", "t", {"name": "VARCHAR", "id": "BIGINT"})
```

For more control, pass an iterable of explicit batches. Each batch
forms one group of 1 to 1,000,000 rows. Keep its input alive and stable
until the writer consumes it.

```python
from kiwi_array.parquet import PlainEncoder

with Session() as k:
    k.eval("t:+`name`id!(`pear`lime;10 20)")
    batch = PlainEncoder().batch(k, "t")
    write_parquet("ids.parquet", {"name": "VARCHAR", "id": "BIGINT"}, [batch])
```

The table adapter reads Kiwi's exported Arrow buffers. Select columns
by name, including symbol or UTF-8 data. For nullable text read with
Parquet mode 2, the extra boolean field named `<name>_is_null` supplies
the null mask when omitted from the output schema. Numeric columns
widen to signed 64-bit integers or doubles. `PlainEncoder().columns(d)`
makes a single explicit batch from a column dictionary.

`reusable_groups(path, schema)` returns encoded groups from a compatible
flat Zstd file or an empty list for an unfamiliar layout. Interleave
groups with batches or tuples to copy compressed data into a new file.
Kiwi rebuilds offsets and omits optional indexes and bloom filters.
Keep the source immutable. Only use trusted files since the copier
does not validate compressed payloads. The caller owns ordering and
retention decisions.

The writer refuses to overwrite a file and removes its new output on
ordinary exceptions. Use private staging and validate before publication.
Scratch buffers and metadata are outside Kiwi session memory limits.
Native applications can use the streaming `kiwi_parquet_*` API in
`include/kiwi.h` directly without Python.

### Cooperative cancellation

A second thread may call `session.cancel()`. The owning thread receives
a `cancelled` evaluation status at a VM checkpoint or during a Parquet
scan. After evaluation returns, call `session.clear_cancel()` before
reusing the session. Cancellation stays set until cleared and does not
undo previous mutations. Blocking I/O and individual kernels may delay
cancellation. Keep all other session operations on the owning thread.
