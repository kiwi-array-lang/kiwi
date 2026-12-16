import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { KiwiError, TOKEN_KIND, initKiwi, loadKiwi, supportsWasmSimd } from "../src/index.js";

const here = dirname(fileURLToPath(import.meta.url));
const jsRoot = resolve(here, "..");

test("loadKiwi auto-loads SIMD and baseline runtimes with identical results", async () => {
  const simdRuntime = await loadKiwi({ simd: true });
  const baseRuntime = await loadKiwi({ simd: false });

  assert.equal(simdRuntime.simd, true);
  assert.equal(baseRuntime.simd, false);
  assert.equal(typeof supportsWasmSimd(), "boolean");

  const expr = "sym:`a`b`a`b`a; px:10 20 11 19 13; qty:2 1 1 3 1; g:=sym; (+/'(px*qty)@g)%(+/'qty@g)";
  assert.deepEqual(simdRuntime.eval(expr), {
    ok: true,
    text: "`a`b!11.0 19.25",
    echoed: true,
  });
  assert.deepEqual(baseRuntime.eval(expr), simdRuntime.eval(expr));
});

test("initKiwi slim loader works from raw Uint8Array and WebAssembly.Module", async () => {
  const bytes = await readFile(resolve(jsRoot, "wasm/kiwi.wasm"));
  const mod = await WebAssembly.compile(bytes);
  const kiwi = await initKiwi(mod, { simd: false });
  assert.equal(kiwi.eval("+/!100").text, "4950");
});

test("multi-session isolation and Symbol.dispose", async () => {
  const kiwi = await loadKiwi();
  const s1 = kiwi.createSession();
  const s2 = kiwi.createSession();
  try {
    s1.evalOrThrow("x:100;");
    s2.evalOrThrow("x:200;");
    assert.equal(s1.evalOrThrow("x+1"), "101");
    assert.equal(s2.evalOrThrow("x+1"), "201");
  } finally {
    s1[Symbol.dispose]();
    s2.dispose();
  }
  assert.equal(s1.disposed, true);
  assert.throws(() => s1.eval("1+1"), /disposed/);
});

test("evalTagged reports source line, byteColumn, and sourceId on errors", async () => {
  const kiwi = await loadKiwi();
  const session = kiwi.createSession();
  try {
    const res = session.eval("a:10\nb:a+missingVar", { sourceId: 42 });
    assert.equal(res.ok, false);
    assert.equal(res.error, "Name");
    assert.equal(res.line, 2);
    assert.equal(res.byteColumn, 5);
    assert.equal(res.sourceId, 42);

    assert.throws(
      () => session.evalOrThrow("1+`bad", { sourceId: 7 }),
      (err) =>
        err instanceof KiwiError &&
        err.category === "Type" &&
        err.line === 1 &&
        err.sourceId === 7,
    );
  } finally {
    session.dispose();
  }
});

test("setArray / getArray round-trip across dtypes, 2D shapes, booleans, and zeroCopy", async () => {
  const kiwi = await loadKiwi();
  const session = kiwi.createSession();
  try {
    session.setArray("f64v", new Float64Array([1.5, 2.5, 3.5, 4.5]), [2, 2]);
    assert.equal(session.evalOrThrow("+/+/f64v"), "12.0");
    session.evalOrThrow("f64out:2*f64v;");
    const f64 = session.getArray("f64out");
    assert.equal(f64.dtype, "f64");
    assert.deepEqual(f64.shape, [2, 2]);
    assert.deepEqual(Array.from(f64.data), [3, 5, 7, 9]);

    session.setArray("i32v", new Int32Array([-5, 0, 7, 42]));
    const i32 = session.getArray("i32v");
    assert.equal(i32.dtype, "i32");
    assert.deepEqual(Array.from(i32.data), [-5, 0, 7, 42]);

    session.setArray("i64v", new BigInt64Array([1n, 1000000000000n]));
    const i64 = session.getArray("i64v");
    assert.equal(i64.dtype, "i64");
    assert.deepEqual(Array.from(i64.data), [1n, 1000000000000n]);

    // Packed boolean vector unpacks to 0/1 Uint8Array
    session.evalOrThrow("mask:i32v>0;");
    const mask = session.getArray("mask");
    assert.equal(mask.dtype, "bool");
    assert.deepEqual(Array.from(mask.data), [0, 0, 1, 1]);

    // Default getArray copies out safely; zeroCopy returns a live view
    const copy = session.getArray("f64out");
    const live = session.getArray("f64out", { zeroCopy: true });
    assert.notEqual(copy.data.buffer, kiwi.exports.memory.buffer);
    assert.equal(live.data.buffer, kiwi.exports.memory.buffer);
  } finally {
    session.dispose();
  }
});

test("setBytes ingests CSV/JSON/Arrow IPC and toArrowIPC round-trips tables", async () => {
  const kiwi = await loadKiwi();
  const session = kiwi.createSession();
  try {
    const csv = new TextEncoder().encode("sym,px,qty\na,10.5,2\nb,20.0,3\na,11.5,2\n");
    session.setBytes("rawcsv", csv);
    assert.equal(session.evalOrThrow("t:fromcsv rawcsv; +/t[`qty]"), "7");

    const ipc = session.toArrowIPC("t");
    assert.ok(ipc instanceof Uint8Array && ipc.byteLength > 0);
    session.setBytes("rawipc", ipc);
    assert.equal(session.evalOrThrow("t2:fromipc rawipc; +/t2[`px]*t2[`qty]"), "104.0");

    // In-memory Parquet write + read round-trip inside Wasm
    assert.equal(
      session.evalOrThrow("pq:toparquet[t; `codec`rowgroups!(`none; 2)]; t3:fromparquet pq; +/t3[`px]*t3[`qty]"),
      "104.0",
    );
    const badCodec = session.eval("toparquet[t; `zstd]");
    assert.equal(badCodec.ok, false);
    assert.equal(badCodec.error, "Unsupported");
  } finally {
    session.dispose();
  }
});

test("memory-limited sessions enforce maxBytes and report memoryUsage", async () => {
  const kiwi = await loadKiwi();
  const session = kiwi.createSession({ maxBytes: 512 * 1024 });
  try {
    assert.equal(session.evalOrThrow("+/!100"), "4950");
    const statsBefore = session.memoryUsage();
    assert.ok(statsBefore.peakBytes > 0);

    // Arithmetic progressions stay lazy in Kiwi; `1000000#1.5` forces an ~8 MiB allocation.
    const oom = session.eval("1000000#1.5");
    assert.equal(oom.ok, false);
    assert.equal(oom.error, "OutOfMemory");
    assert.ok(session.memoryUsage().rejectedAllocs >= 1);

    // Session remains usable after OOM
    assert.equal(session.evalOrThrow("2+2"), "4");
  } finally {
    session.dispose();
  }
});

test("tokenize returns UTF-16 token spans", async () => {
  const kiwi = await loadKiwi();
  const session = kiwi.createSession();
  try {
    const src = "x:1+2 / hi";
    const tokens = session.tokenize(src);
    assert.ok(tokens.length >= 5);
    assert.equal(tokens[0].kind, TOKEN_KIND.ident);
    assert.equal(src.slice(tokens[0].start, tokens[0].end), "x");
    const comment = tokens[tokens.length - 1];
    assert.equal(comment.kind, TOKEN_KIND.comment);
    assert.equal(src.slice(comment.start, comment.end), "/ hi");
  } finally {
    session.dispose();
  }
});

test("\\h returns the language reference card without disturbing session state", async () => {
  const kiwi = await loadKiwi();
  const session = kiwi.createSession();
  try {
    session.evalOrThrow("x:42;");
    const help = session.eval("\\h");
    assert.equal(help.ok, true);
    assert.equal(help.echoed, true);
    assert.ok(help.text.includes("builtins (28)"));
    assert.ok(help.text.includes("wj[-5 5;"));
    assert.ok(!help.text.includes("usage: kiwi"));
    assert.equal(session.evalOrThrow("x+1"), "43");
  } finally {
    session.dispose();
  }
});

test("trace output is separate from results and survives suppression and errors", async () => {
  for (const simd of [true, false]) {
    const runtime = await loadKiwi({ simd });
    const session = runtime.createSession();
    try {
      assert.deepEqual(session.eval("+/ \\!5"), { ok: true, text: "10", echoed: true, trace: "0 1 2 3 4\n" });
      assert.deepEqual(session.eval('\\"msg";'), { ok: true, text: "", echoed: false, trace: '"msg"\n' });
      const failure = session.eval("\\3;missing");
      assert.equal(failure.ok, false);
      assert.equal(failure.trace, "3\n");
      assert.equal(session.eval("").trace, undefined);
      session.evalOrThrow("t:+`a`b!(1 2;3 4);");
      assert.equal(session.eval("t").text, "+`a`b!(1 2;3 4)");
      assert.deepEqual(session.eval("show t;"), {
        ok: true, text: "", echoed: false, trace: "a  b\n-  -\n1  3\n2  4\n",
      });
      assert.deepEqual(session.eval("2+\\1 2 3"), { ok: true, text: "3 5 8", echoed: true });
    } finally {
      session.dispose();
    }
  }
});

test("nullable arithmetic and signed byte indices agree across Wasm targets", async () => {
  for (const simd of [true, false]) {
    const runtime = await loadKiwi({ simd });
    for (const [expr, expected] of [
      ["^(0N;1.0)", "10b"],
      ["v:`f32$19#3.0 0n 2.0;^|/v+1.0", "1b"],
      ["v:`f32$19#3.0 0n 2.0;+/^(v&v+1.0)", "6"],
      ["+/10001#1 2 3", "20001"],
      ["(!300)[0x007f80ff]", "0 127 172 299"],
      ["0x007f80ff?0 127 -128 -1 255", "0 1 2 3 0N"],
    ]) {
      assert.equal(runtime.eval(expr).text, expected, expr);
    }
  }
});
