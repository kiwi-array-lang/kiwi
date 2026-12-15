import { copyFileSync, mkdirSync, existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const jsRoot = resolve(here, "..");
const v2Root = resolve(jsRoot, "..");
const binDir = resolve(v2Root, "zig-out", "bin");
const wasmDir = resolve(jsRoot, "wasm");

const simdSrc = resolve(binDir, "kiwi_v2_wasm.wasm");
const baseSrc = resolve(binDir, "kiwi_v2_wasm_baseline.wasm");

if (!existsSync(simdSrc) || !existsSync(baseSrc)) {
  console.error("Missing Wasm artifacts in", binDir);
  console.error("Run `zig build wasm` in implementations/kiwi-zig-v2 first.");
  process.exit(1);
}

mkdirSync(wasmDir, { recursive: true });
copyFileSync(simdSrc, resolve(wasmDir, "kiwi.simd.wasm"));
copyFileSync(baseSrc, resolve(wasmDir, "kiwi.wasm"));
console.log("Synced kiwi.simd.wasm and kiwi.wasm into", wasmDir);
