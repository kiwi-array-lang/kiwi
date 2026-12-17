<p align="center">
  <img src="https://kiwilang.com/kiwi-icon.webp" alt="kiwi icon" width="160" height="160" />
</p>

# kiwi

`kiwi` is a tiny k dialect using simd, metal, cuda, rocm, tpu, wasm.

All-Zig runtime with zero external build dependencies: native SIMD (NEON/AVX2), Accelerate/Metal on macOS, dynamic OpenBLAS/AOCL, NVIDIA CUDA/cuBLAS, AMD ROCm/HIP, and Cloud TPU (PJRT `libtpu.so`) on Linux, native FreeBSD and OpenBSD support, Wasm (SIMD128 + baseline), zero-dep Apache Arrow C Data Interface, built-in Parquet (`readparquet`/`fromparquet`/`pqmeta` with projection, row-group predicate pushdown, and multi-file globs), table joins (`lj`/`ij`/`aj`/`wj`/`wj1`), grouping with `=` and reductions, Arrow IPC (`fromipc`/`toipc`), CSV, and JSON codecs.

## Get Kiwi

Download CLI, C bridge, and Wasm archives for macOS, Linux, FreeBSD, OpenBSD, and Wasm from
[GitHub Releases](https://github.com/kiwi-array-lang/kiwi/releases).

On Linux (including 64-bit Raspberry Pi OS, Debian, and Ubuntu), installing `libopenblas0` (`sudo apt install libopenblas0`) automatically enables OpenBLAS GEMM via `dlopen` with no rebuild. Native readers prefer system `libz` and `libzstd` and fall back to built-in Zig GZIP and Zstandard decoders when unavailable. WebAssembly uses the built-in decoders. Snappy and LZ4 decoding also requires no extra libraries. Native Zstandard writing still requires `libzstd`. On macOS, LZ4 writing can use `libcompression`.

For Python, IPython, Colab, and Kaggle:

```sh
pip install kiwi-array
pip install "kiwi-array[jupyter]"
```

Each `kiwi-array` wheel bundles the native `kiwi` CLI and `libkiwi_bridge` shared library. Prebuilt Linux x86_64 wheels and archives require an x86-64-v3 CPU. The wheel tag does not check the CPU feature level.

Apple apps for iOS, iPadOS, macOS, and watchOS are available on the
[App Store](https://apps.apple.com/app/kiwi-programming/id6761279677).

## Try Kiwi

Try Kiwi in the browser at [kiwilang.com/repl](https://kiwilang.com/repl/).

With the CLI installed:

```sh
kiwi --help
kiwi
kiwi -e "+/!100"
kiwi path/to/file.k
```

Running `kiwi` without arguments starts the local REPL. Enter `\h` on a
line by itself to display the [ASCII reference card](src/refcard.txt).
Enter `\\` to quit. The same card prints with `kiwi -h` or `kiwi --help`.

### Display a table

Enter a table name in the interactive CLI or web REPL to see aligned
columns. Use `show` to print the same preview from a script.

```k
t:+`sym`qty`price!(`AAPL`MSFT`NVDA;100 50 1200;213.45 425.1 138.725);
show t;
```

```text
sym    qty    price
----  ----  -------
AAPL   100  213.45
MSFT    50  425.1
NVDA  1200  138.725
```

Both `show t` and `show t;` print once. Large previews show the full
dimensions when rows or columns are omitted. Use `@'+t` for column types.
In scripts, `-e`, pipes and redirected output, a final `t` still prints
the usual Kiwi representation. Use `write["-";tocsv t];` for complete CSV.

### Trace a value

Prefix an expression with `\` to print its value in REPL syntax and return
it unchanged. For example, `+/ \!5` prints `0 1 2 3 4` and evaluates to `10`.

```k
2+ \1 2 3                  / prints 1 2 3, returns 3 4 5
2+\1 2 3                   / scan, returns 3 5 8
f:{a:x*x; \a;a+1}          / inspect a before adding one
\"debug message";          / prints "debug message" once
```

Leave a space before a trace that follows a verb. An attached backslash
is scan. A trailing semicolon suppresses the final echo while keeping
trace output. To write raw text without quotes in the native CLI, use
`write["-";"debug message\n"];`.

## Jupyter & VS Code

- `extensions/jupyter-kiwi`: Jupyter kernel package (`kiwi-array-jupyter`), backed by `kiwi-array` and `libkiwi_bridge`, with inline Vega-Lite display for `` `j@ `` JSON output.
- `extensions/vscode-kiwi`: VS Code syntax and language extension (`kiwi-k`).

## Build From Source

### Requirements

- Zig matching `tools/zig-version` (`0.17.1`)

No CMake, MLX, or third-party C/C++ libraries are required.

### Build & Test

```sh
zig build -Doptimize=ReleaseFast       # installs bin/kiwi, lib/libkiwi_v2.a, lib/libkiwi_bridge.*, include/kiwi.h
zig build cli -Doptimize=ReleaseFast   # CLI / REPL binary only
zig build cli bridge -Doptimize=ReleaseSmall -p zig-small  # smaller binaries, slower on some workloads
zig build bridge -Doptimize=ReleaseFast
zig build wasm                         # wasm32-freestanding modules (simd128 + baseline)
zig build test                         # unit, OOM, differential, and fuzz tests
zig build check                        # test + cli + bridge + wasm
```

Cross-compilation uses Zig directly, for example:

```sh
zig build cli bridge -Dtarget=x86_64-linux-gnu.2.28 -Dcpu=x86_64_v3 -Doptimize=ReleaseFast
zig build cli bridge -Dtarget=aarch64-linux-gnu.2.28 -Doptimize=ReleaseFast
zig build cli bridge -Dtarget=x86_64-freebsd -Doptimize=ReleaseFast
zig build cli bridge -Dtarget=aarch64-freebsd -Doptimize=ReleaseFast
zig build cli bridge -Dtarget=x86_64-openbsd -Doptimize=ReleaseFast
zig build cli bridge -Dtarget=aarch64-openbsd -Doptimize=ReleaseFast
```

### Python Wheels

```sh
uv run python python/build_wheels.py
```

## License

MIT — see [LICENSE](LICENSE).
