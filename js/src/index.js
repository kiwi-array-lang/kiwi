import { KiwiError, KiwiRuntime, KiwiSession, TOKEN_KIND, supportsWasmSimd } from "./core.js";
import { initKiwi } from "./slim.js";

export { KiwiError, KiwiRuntime, KiwiSession, TOKEN_KIND, initKiwi, supportsWasmSimd };

function isFileRuntime() {
  return (
    (typeof process !== "undefined" && Boolean(process.versions?.node)) ||
    typeof Deno !== "undefined"
  );
}

/**
 * Load and instantiate the Kiwi Wasm runtime automatically for the current environment
 * (Node.js, Bun, Deno, or browser / bundler).
 *
 * @param {{
 *   simd?: boolean,
 *   module?: WebAssembly.Module | ArrayBuffer | ArrayBufferView | Response | Promise<Response>,
 *   url?: string | URL,
 *   imports?: WebAssembly.Imports,
 * }} [opts]
 * @returns {Promise<KiwiRuntime>}
 */
export async function loadKiwi(opts = {}) {
  const simd = opts.simd ?? supportsWasmSimd();
  if (opts.module !== undefined) {
    return initKiwi(opts.module, { simd, imports: opts.imports });
  }

  const wasmUrl = opts.url
    ? new URL(opts.url, import.meta.url)
    : new URL(simd ? "../wasm/kiwi.simd.wasm" : "../wasm/kiwi.wasm", import.meta.url);

  if (wasmUrl.protocol === "file:" && isFileRuntime()) {
    const [{ readFile }, { fileURLToPath }] = await Promise.all([
      import("node:fs/promises"),
      import("node:url"),
    ]);
    const bytes = await readFile(fileURLToPath(wasmUrl));
    return initKiwi(bytes, { simd, imports: opts.imports });
  }

  if (typeof fetch !== "function") {
    throw new Error(
      "Missing fetch() to load Kiwi Wasm module. Pass `{ module }` or use `initKiwi` from `/slim`.",
    );
  }

  const response = await fetch(wasmUrl);
  if (!response.ok) {
    throw new Error(`Failed to fetch Kiwi Wasm module (${response.status} ${response.statusText})`);
  }
  return initKiwi(response, { simd, imports: opts.imports });
}
