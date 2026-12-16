# `@kiwi-array/wasm`

Compact WebAssembly runtime for [Kiwi](https://kiwilang.com), a K-like array language with built-in joins, grouping, and in-memory Parquet, Arrow IPC, CSV, JSON, and Safetensors codecs.

- **Zero dependencies**, pure ESM + TypeScript definitions
- **Sub-1 MB** Wasm modules (SIMD128 + baseline) with no WASI requirement
- Works in **browsers**, **Node.js**, **Bun**, **Deno**, and **Cloudflare Workers**

## Quick Start

### Node.js / Bun / Deno / Browser (auto-detects SIMD128)

```ts
import { loadKiwi } from "@kiwi-array/wasm";

const kiwi = await loadKiwi();
using session = kiwi.createSession();

console.log(session.evalOrThrow("+/!100")); // "4950"

// eval() captures trace lines separately, including before an error.
const result = session.eval("+/ \\!5");
console.log(result.trace); // "0 1 2 3 4\n"
if (result.ok) console.log(result.text); // "10"

// Move TypedArrays into and out of Kiwi
session.setArray("x", new Float64Array([10, 20, 30, 40]));
session.evalOrThrow("y:2*x+1");
const y = session.getArray("y"); // { dtype: "f64", shape: [4], data: Float64Array([21, 41, 61, 81]) }
```

### In-memory Parquet / CSV / JSON / Arrow IPC

```ts
session.setBytes("raw", parquetUint8Array);
const total = session.evalOrThrow("t:fromparquet raw; +/t[`qty]@&t[`price]>12.5");

// Export a Kiwi table to Arrow IPC bytes for apache-arrow / Perspective / DuckDB-Wasm
const ipcBytes = session.toArrowIPC("+`a`b!(1 2 3; 10.0 20.0 30.0)");
```

### Cloudflare Workers (static Wasm import)

```ts
import { initKiwi } from "@kiwi-array/wasm/slim";
import simdWasm from "@kiwi-array/wasm/wasm/simd";

const kiwi = await initKiwi(simdWasm, { simd: true });

export default {
  fetch(request: Request) {
    const expr = new URL(request.url).searchParams.get("expr") ?? "+/!100";
    const result = kiwi.eval(expr, { maxBytes: 8 * 1024 * 1024 });
    return Response.json(result);
  },
};
```
