import { KiwiError, KiwiRuntime, KiwiSession, TOKEN_KIND, supportsWasmSimd } from "./core.js";

export { KiwiError, KiwiRuntime, KiwiSession, TOKEN_KIND, supportsWasmSimd };

/**
 * Instantiate Kiwi from a caller-provided WebAssembly module, bytes, or Response.
 * Intended for Cloudflare Workers, edge runtimes, and custom bundlers.
 *
 * @param {WebAssembly.Module | ArrayBuffer | ArrayBufferView | Response | Promise<Response>} source
 * @param {{ simd?: boolean, imports?: WebAssembly.Imports }} [opts]
 * @returns {Promise<KiwiRuntime>}
 */
export async function initKiwi(source, opts = {}) {
  const imports = opts.imports ?? {};
  const resolved = await source;

  let instance;
  if (resolved instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(resolved, imports);
  } else if (typeof Response !== "undefined" && resolved instanceof Response) {
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        const res = await WebAssembly.instantiateStreaming(resolved.clone(), imports);
        instance = res.instance;
      } catch {
        const bytes = await resolved.arrayBuffer();
        const res = await WebAssembly.instantiate(bytes, imports);
        instance = res.instance;
      }
    } else {
      const bytes = await resolved.arrayBuffer();
      const res = await WebAssembly.instantiate(bytes, imports);
      instance = res.instance;
    }
  } else if (resolved instanceof ArrayBuffer || ArrayBuffer.isView(resolved)) {
    const res = await WebAssembly.instantiate(resolved, imports);
    instance = res.instance;
  } else {
    throw new TypeError(
      "initKiwi expects a WebAssembly.Module, ArrayBuffer, TypedArray, or Response",
    );
  }

  return new KiwiRuntime(instance, { simd: Boolean(opts.simd) });
}
