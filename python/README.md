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
evaluations. Specifying just the limit preserves serial CPU execution.
Pass `workers=0` for automatic CPU parallelism or `workers=1` through
`workers=16` for an explicit cap including the caller. A limited session
caps pool capacity at one worker per 8 MiB with a minimum of one, and
disables the large buffer cache. Individual operations can use fewer workers.
The `worker_count` property reports pool capacity.

```python
with kiwi.Session(workers=0, memory_limit_bytes=128 << 20) as k:
    print(k.worker_count)
```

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

### Reduce one numeric Parquet column

Use ordinary reductions on a projected column. Keep the projection in
the expression so the runtime can stream pages. Store the result when
you need multiple fields from the same scan.

```python
session["file"] = "trades_*.parquet"
column = "(readparquet[file;`qty])[`qty]"
valid = "{x@&~^x}[" + column + "]"
stats = "{`sum`min`max`count!(+/x;&/x;|/x;#x)}"
session.eval("g:" + stats + "[" + valid + "];g")
session.eval("g[`count]")
session.eval("+/" + column + ">100")
session.eval("+/{x@&x>100}[" + column + "]")
```

The strings above compose Kiwi source. Each evaluation that contains
`readparquet` opens the input again. Numeric scans use a 1,152 KiB read
window that grows for oversized pages. Allow additional memory for
decoded pages, dictionaries, metadata and distinct keys.

### Immediate projections and frequency counts

An immediate filtered sum can stream two projected DOUBLE columns.

```k
{+/x[`qty]@&x[`price]>12.5}[readparquet[file;`price`qty]]
```

The implicit lambda compares the first column with a finite numeric literal
using `>` and sums the second. Both names must match the projection in order.
The VM checks the reader binding after evaluating the file expression.
Stored tables, other column types and sessions with a worker pool at
131,072 rows or more retain ordinary evaluation.

The compiler recognizes immediate single-column reductions such as

```k
+/(readparquet[file;`v])[`v]
#'=(readparquet[file;`v])[`v]
```

Both column symbols must match and the original reader must be bound.
For 1 to 2³²−1 rows, INT32 and INT64 sums can stream directly from pages.
Dates and decimals keep the regular projection. On little-endian CPUs,
FLOAT and DOUBLE sums can stream plain, dictionary and byte-stream-split
pages. Dictionary IDs are decoded in batches of at most 1,024. Repetitions
enter the same SIMD lanes as a materialized column. Four accumulators and
a partial block carry across batches, pages, row groups and files. Only the final
tail adds scalars. Large parallel reductions and GPU-enabled FLOAT sessions
retain the ordinary path to preserve their addition order. Addition
propagates missing values. To skip them, select valid elements first.

~~~k
+/{x@&~^x}[(readparquet[file;`v])[`v]]
&/{x@&x>64}[(readparquet[file;`v])[`v]]
{`sum`min`max`count!(+/x;&/x;|/x;#x)}[{x@&~^x}[(readparquet[file;`v])[`v]]]
~~~

An immediate selection of valid values or values above an integer literal
can feed a scalar reduction or a list of reductions. INT32, INT64, FLOAT
and DOUBLE projections can use this path. Floating selections compact
values in input order before SIMD accumulation. A directly masked sum
can round differently because the mask preserves original row positions.
Empty selections use ordinary reduction identities. A homogeneous list
of floating statistics can promote the count to floating point.

For INT64, these immediate expressions also stream. The threshold must
be a non-null integer literal. Use an immediate implicit lambda
for selected sums and lists of reductions.

~~~k
+/(readparquet[file;`v])[`v]>64
{+/x@&x>64}[(readparquet[file;`v])[`v]]
{+/x@&~^x}[(readparquet[file;`v])[`v]]
{(+/x;&/x;|/x;#x)}[(readparquet[file;`v])[`v]]
{`n`hi`total`lo!(#x;|/x;+/x;&/x)}[(readparquet[file;`v])[`v]]
~~~

Lists can contain two to four of `+/x`, `&/x`, `|/x` and `#x` in any
order, including repeats. Literal symbol keys must match the list length.
Count includes all rows. Missing integers propagate to sums and extrema.
A sum over explicitly selected nonmissing values skips them. Lists without
a sum can skip pages when exact bounds and null counts suffice.

The same lambdas work on resident vectors. Dense INT64 vectors can combine
multiple reductions in one pass. Selected sums over ascending or descending
unit-step ranges can use arithmetic on the endpoints.

Immediate `&/` and `|/` can use exact INT32 or INT64 footer statistics
when all groups prove the absence of missing values and reserved nulls.
Such a query reads metadata only and cannot validate the data pages.
Other extrema use ordinary evaluation.

Single-column expressions accept the reader's row-group predicates and
windows. These select whole groups. Row predicates in the expression
itself still test each value. Stored tables retain ordinary evaluation.

Immediate grouping can stream compact INT32, INT64, FLOAT and DOUBLE
dictionary chunks (at most two compressed bytes per value) or INT64
ranges spanning at most 2,048 consecutive keys across noncompact chunks.
With a hard accounting limit it also streams those numeric types if the
projected vector and its largest regular input window exceed remaining
space. This estimate excludes oversized pages and map growth. Distinct
keys still consume memory.

For repeated text categories, opt into symbols when symbol keys suit the
application. This avoids copying every occurrence into a UTF-8 buffer.
Interned words live for the session, so prefer ordinary strings for
unbounded vocabularies. Use mode 2 and the extra null mask when empty
and missing strings must remain distinguishable.

```python
session.eval("t:readparquet[file;`state;();1b];#'=t[`state]")
```

Frequency dictionaries preserve first-seen order and include missing keys.
The result follows ordinary grouping rules for key and count widths.

```python
session["file"] = "events.parquet"
session.eval("g:#'=(readparquet[file;`state])[`state];#g")
session.eval("g[5]")
session.eval("+/.g")
```

Use the reader's optional predicate and window to select row groups.
For example, the following counts every row in the first surviving
group, including values at or below five.

```k
#'=(readparquet[file;`state;(`state;`gt;5);0b;0])[`state]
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
