const encoder = new TextEncoder();
const decoder = new TextDecoder();

// Minimal valid Wasm module containing a single v128.const SIMD128 instruction.
const WASM_SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 10, 23, 1, 21, 0,
  253, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 26, 11,
]);

export function supportsWasmSimd() {
  try {
    return (
      typeof WebAssembly === "object" &&
      typeof WebAssembly.validate === "function" &&
      WebAssembly.validate(WASM_SIMD_PROBE)
    );
  } catch {
    return false;
  }
}

export const TOKEN_KIND = Object.freeze({
  number: 1,
  string: 2,
  symbol: 3,
  ident: 4,
  verb: 5,
  adverb: 6,
  comment: 7,
  punct: 8,
  lambda: 9,
});

const DTYPE_BY_CODE = Object.freeze([
  "bool", // 0
  "u8",   // 1
  "i32",  // 2
  "i64",  // 3
  "f32",  // 4
  "f64",  // 5
  "i8",   // 6
  "i16",  // 7
  "f16",  // 8
  "bf16", // 9
]);

const STATUS_NAMES = Object.freeze({
  2: "Type",
  3: "Name",
  4: "Domain",
  5: "Rank",
  10: "Internal",
  11: "OutOfMemory",
});

export class KiwiError extends Error {
  /**
   * @param {string} category
   * @param {{ line?: number, byteColumn?: number, sourceId?: number }} [loc]
   */
  constructor(category, loc = {}) {
    const parts = [category];
    if (loc.line) {
      parts.push(loc.byteColumn ? `at ${loc.line}:${loc.byteColumn}` : `at line ${loc.line}`);
    }
    super(parts.join(" "));
    this.name = "KiwiError";
    this.category = category;
    if (loc.line) this.line = loc.line;
    if (loc.byteColumn) this.byteColumn = loc.byteColumn;
    if (loc.sourceId) this.sourceId = loc.sourceId;
  }
}

const sessionRegistry =
  typeof FinalizationRegistry === "function"
    ? new FinalizationRegistry(({ free, handle }) => {
        try {
          free(handle);
        } catch {
          // Ignore cleanup errors during engine teardown.
        }
      })
    : null;

function utf8ByteToUtf16Map(text) {
  const map = new Map();
  let byteOffset = 0;
  let codeUnitOffset = 0;
  map.set(0, 0);
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    byteOffset += cp <= 0x7f ? 1 : cp <= 0x7ff ? 2 : cp <= 0xffff ? 3 : 4;
    codeUnitOffset += ch.length;
    map.set(byteOffset, codeUnitOffset);
  }
  return map;
}

function classifyTypedArray(data) {
  if (data instanceof Float64Array) return { code: 5, elemBytes: 8 };
  if (data instanceof Float32Array) return { code: 4, elemBytes: 4 };
  if (data instanceof Int32Array) return { code: 2, elemBytes: 4 };
  if (data instanceof BigInt64Array) return { code: 3, elemBytes: 8 };
  if (data instanceof Int16Array) return { code: 7, elemBytes: 2 };
  if (data instanceof Int8Array) return { code: 6, elemBytes: 1 };
  if (data instanceof Uint8Array) return { code: 1, elemBytes: 1 };
  throw new TypeError(
    "Expected Float64Array, Float32Array, Int32Array, BigInt64Array, Int16Array, Int8Array, or Uint8Array",
  );
}

function makeTypedArrayView(buffer, byteOffset, len, code, zeroCopy) {
  if (code === 0) {
    // Kiwi stores booleans as 64-bit packed bitsets; unpack into 0/1 Uint8Array.
    const out = new Uint8Array(len);
    const words = Math.ceil(len / 64);
    const view = new DataView(buffer, byteOffset, words * 8);
    for (let i = 0; i < len; i += 1) {
      const byte = view.getUint8(i >> 3);
      out[i] = (byte >> (i & 7)) & 1;
    }
    return out;
  }

  let view;
  switch (code) {
    case 1:
      view = new Uint8Array(buffer, byteOffset, len);
      break;
    case 2:
      view = new Int32Array(buffer, byteOffset, len);
      break;
    case 3:
      view = new BigInt64Array(buffer, byteOffset, len);
      break;
    case 4:
      view = new Float32Array(buffer, byteOffset, len);
      break;
    case 5:
      view = new Float64Array(buffer, byteOffset, len);
      break;
    case 6:
      view = new Int8Array(buffer, byteOffset, len);
      break;
    case 7:
      view = new Int16Array(buffer, byteOffset, len);
      break;
    case 8:
    case 9:
      view = new Uint16Array(buffer, byteOffset, len);
      break;
    default:
      throw new KiwiError("Type");
  }
  return zeroCopy ? view : view.slice();
}

export class KiwiSession {
  #exports;
  #handle;
  #disposed = false;
  #limited = false;

  /**
   * @param {WebAssembly.Exports} exports
   * @param {number} handle
   * @param {boolean} limited
   */
  constructor(exports, handle, limited) {
    this.#exports = exports;
    this.#handle = handle;
    this.#limited = limited;
    if (sessionRegistry) {
      sessionRegistry.register(this, { free: exports.kiwi_session_free, handle }, this);
    }
  }

  get disposed() {
    return this.#disposed;
  }

  #assertOpen() {
    if (this.#disposed) {
      throw new Error("KiwiSession has been disposed");
    }
  }

  #allocBytes(bytes) {
    if (bytes.length === 0) return { ptr: 0, len: 0 };
    const ptr = this.#exports.kiwi_alloc(bytes.length);
    if (!ptr) throw new KiwiError("OutOfMemory");
    new Uint8Array(this.#exports.memory.buffer, ptr, bytes.length).set(bytes);
    return { ptr, len: bytes.length };
  }

  #freeBytes(ptr, len) {
    if (ptr && len > 0) this.#exports.kiwi_free(ptr, len);
  }

  /**
   * Evaluate a Kiwi expression or script in this session.
   * @param {string} code
   * @param {{ sourceId?: number }} [opts]
   */
  eval(code, opts = {}) {
    this.#assertOpen();
    const srcBytes = encoder.encode(code);
    const { ptr, len } = this.#allocBytes(srcBytes);
    const sourceId = opts.sourceId ? opts.sourceId >>> 0 : 0;
    try {
      const status = this.#exports.kiwi_session_eval_tagged
        ? this.#exports.kiwi_session_eval_tagged(this.#handle, ptr, len, sourceId)
        : this.#exports.kiwi_session_eval(this.#handle, ptr, len);

      const traceLen = this.#exports.kiwi_trace_len?.(this.#handle) ?? 0;
      const trace = traceLen
        ? decoder.decode(new Uint8Array(this.#exports.memory.buffer, this.#exports.kiwi_trace_ptr(this.#handle), traceLen))
        : "";
      const resPtr = this.#exports.kiwi_result_ptr(this.#handle);
      const resLen = this.#exports.kiwi_result_len(this.#handle);
      const text =
        resPtr && resLen > 0
          ? decoder.decode(new Uint8Array(this.#exports.memory.buffer, resPtr, resLen))
          : "";

      if (status < 0) {
        const line = this.#exports.kiwi_session_error_line
          ? this.#exports.kiwi_session_error_line(this.#handle)
          : 0;
        const byteColumn = this.#exports.kiwi_session_error_byte_column
          ? this.#exports.kiwi_session_error_byte_column(this.#handle)
          : 0;
        const errSourceId = this.#exports.kiwi_session_error_source_id
          ? this.#exports.kiwi_session_error_source_id(this.#handle)
          : 0;

        const out = { ok: false, error: text || "Internal" };
        if (trace) out.trace = trace;
        if (line) out.line = line;
        if (byteColumn) out.byteColumn = byteColumn;
        if (errSourceId) out.sourceId = errSourceId;
        return out;
      }

      const out = { ok: true, text, echoed: status > 0 };
      if (trace) out.trace = trace;
      return out;
    } finally {
      this.#freeBytes(ptr, len);
    }
  }

  /**
   * Evaluate a Kiwi expression and return its formatted text, throwing KiwiError on failure.
   * @param {string} code
   * @param {{ sourceId?: number }} [opts]
   */
  evalOrThrow(code, opts = {}) {
    const res = this.eval(code, opts);
    if (!res.ok) {
      throw new KiwiError(res.error, {
        line: res.line,
        byteColumn: res.byteColumn,
        sourceId: res.sourceId,
      });
    }
    return res.text;
  }

  /**
   * Copy raw bytes (Parquet, CSV, JSON, Arrow IPC, Safetensors) into a Kiwi u8 global.
   * Uses kiwi_wasm_alloc_global for a single copy into Wasm linear memory.
   * @param {string} name
   * @param {Uint8Array | ArrayBuffer | ArrayBufferView} bytes
   */
  setBytes(name, bytes) {
    const u8 =
      bytes instanceof Uint8Array
        ? bytes
        : bytes instanceof ArrayBuffer
          ? new Uint8Array(bytes)
          : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.setArray(name, u8, [u8.byteLength]);
  }

  /**
   * Bind a TypedArray (1D or n-D up to 8 dims) to a Kiwi global variable.
   * @param {string} name
   * @param {Float64Array | Float32Array | Int32Array | BigInt64Array | Int16Array | Int8Array | Uint8Array} data
   * @param {readonly number[]} [shape]
   */
  setArray(name, data, shape) {
    this.#assertOpen();
    if (!name) throw new KiwiError("Name");
    const { code, elemBytes } = classifyTypedArray(data);
    const dims = shape ? Array.from(shape, (d) => d >>> 0) : [data.length >>> 0];
    if (dims.length === 0 || dims.length > 8) {
      throw new RangeError(`Kiwi array rank must be between 1 and 8 (got ${dims.length})`);
    }
    const total = dims.reduce((acc, d) => acc * d, 1);
    if (total !== data.length) {
      throw new RangeError(`Shape product (${total}) does not match data length (${data.length})`);
    }

    const nameBytes = encoder.encode(name);
    const nameBuf = this.#allocBytes(nameBytes);
    const dimsBytes = new Uint8Array(new Uint32Array(dims).buffer);
    const dimsBuf = this.#allocBytes(dimsBytes);
    try {
      const payloadPtr = this.#exports.kiwi_wasm_alloc_global(
        this.#handle,
        nameBuf.ptr,
        nameBuf.len,
        code,
        dimsBuf.ptr,
        dims.length,
      );
      if (!payloadPtr) throw new KiwiError("OutOfMemory");
      if (data.length > 0) {
        const src = new Uint8Array(data.buffer, data.byteOffset, data.length * elemBytes);
        new Uint8Array(this.#exports.memory.buffer, payloadPtr, src.byteLength).set(src);
      }
    } finally {
      this.#freeBytes(dimsBuf.ptr, dimsBuf.len);
      this.#freeBytes(nameBuf.ptr, nameBuf.len);
    }
  }

  /**
   * Read a numeric, byte, or boolean global array out of this session.
   * Copies out of Wasm memory by default; pass `{ zeroCopy: true }` for a live view
   * valid until the next eval/mutation in this session.
   * @param {string} name
   * @param {{ zeroCopy?: boolean }} [opts]
   */
  getArray(name, opts = {}) {
    this.#assertOpen();
    if (!name) throw new KiwiError("Name");
    const nameBytes = encoder.encode(name);
    const nameBuf = this.#allocBytes(nameBytes);
    const viewPtr = this.#exports.kiwi_alloc(48);
    if (!viewPtr) {
      this.#freeBytes(nameBuf.ptr, nameBuf.len);
      throw new KiwiError("OutOfMemory");
    }
    try {
      const status = this.#exports.kiwi_wasm_get_array(
        this.#handle,
        nameBuf.ptr,
        nameBuf.len,
        viewPtr,
      );
      if (status !== 0) {
        throw new KiwiError(STATUS_NAMES[status] || "Internal");
      }
      const dv = new DataView(this.#exports.memory.buffer, viewPtr, 48);
      const dtypeCode = dv.getUint32(0, true);
      const dataPtr = dv.getUint32(4, true);
      const len = dv.getUint32(8, true);
      const ndim = dv.getUint32(12, true);
      const shape = [];
      for (let i = 0; i < ndim; i += 1) {
        shape.push(dv.getUint32(16 + i * 4, true));
      }
      const dtype = DTYPE_BY_CODE[dtypeCode];
      if (!dtype) throw new KiwiError("Type");
      const data = makeTypedArrayView(
        this.#exports.memory.buffer,
        dataPtr,
        len,
        dtypeCode,
        Boolean(opts.zeroCopy),
      );
      return { dtype, shape, data };
    } finally {
      this.#freeBytes(viewPtr, 48);
      this.#freeBytes(nameBuf.ptr, nameBuf.len);
    }
  }

  /**
   * Evaluate a Kiwi table expression and export it as Arrow IPC bytes (`toipc`).
   * @param {string} expr
   * @returns {Uint8Array}
   */
  toArrowIPC(expr) {
    this.#assertOpen();
    const tmp = "kiwiJsIpcOut";
    this.evalOrThrow(`${tmp}:toipc[(${expr})];`);
    try {
      const arr = this.getArray(tmp, { zeroCopy: false });
      return /** @type {Uint8Array} */ (arr.data);
    } finally {
      this.eval(`${tmp}:();`);
    }
  }

  /**
   * Tokenize Kiwi source using the runtime's own lexer for syntax highlighting.
   * Offsets are UTF-16 code unit indices suitable for JS string slicing / editors.
   * @param {string} code
   */
  tokenize(code) {
    this.#assertOpen();
    if (!this.#exports.kiwi_syntax_tokenize || !code) return [];
    const srcBytes = encoder.encode(code);
    const srcBuf = this.#allocBytes(srcBytes);
    const tokenBytes = 12; // 3 x u32: kind, start, end
    try {
      const count = this.#exports.kiwi_syntax_tokenize(srcBuf.ptr, srcBuf.len, 0, 0);
      if (!count) return [];
      const outPtr = this.#exports.kiwi_alloc(count * tokenBytes);
      if (!outPtr) throw new KiwiError("OutOfMemory");
      try {
        const written = this.#exports.kiwi_syntax_tokenize(srcBuf.ptr, srcBuf.len, outPtr, count);
        const dv = new DataView(this.#exports.memory.buffer, outPtr, written * tokenBytes);
        const offsetMap = utf8ByteToUtf16Map(code);
        const tokens = [];
        for (let i = 0; i < written; i += 1) {
          const base = i * tokenBytes;
          const kind = dv.getUint32(base, true);
          const start = offsetMap.get(dv.getUint32(base + 4, true));
          const end = offsetMap.get(dv.getUint32(base + 8, true));
          if (start == null || end == null || end <= start) continue;
          tokens.push({ kind, start, end });
        }
        return tokens;
      } finally {
        this.#freeBytes(outPtr, count * tokenBytes);
      }
    } finally {
      this.#freeBytes(srcBuf.ptr, srcBuf.len);
    }
  }

  /**
   * Memory usage stats for sessions created with `maxBytes`.
   * Returns zeros for unlimited sessions.
   */
  memoryUsage() {
    this.#assertOpen();
    if (!this.#limited || !this.#exports.kiwi_session_memory_live) {
      return { liveBytes: 0, peakBytes: 0, rejectedAllocs: 0 };
    }
    return {
      liveBytes: this.#exports.kiwi_session_memory_live(this.#handle) >>> 0,
      peakBytes: this.#exports.kiwi_session_memory_peak(this.#handle) >>> 0,
      rejectedAllocs: this.#exports.kiwi_session_memory_rejected(this.#handle) >>> 0,
    };
  }

  dispose() {
    if (this.#disposed) return;
    this.#disposed = true;
    if (sessionRegistry) sessionRegistry.unregister(this);
    this.#exports.kiwi_session_free(this.#handle);
    this.#handle = 0;
  }

  [Symbol.dispose]() {
    this.dispose();
  }
}

export class KiwiRuntime {
  /** @type {WebAssembly.Instance} */
  #instance;
  /** @type {boolean} */
  readonlySimd;

  /**
   * @param {WebAssembly.Instance} instance
   * @param {{ simd?: boolean }} [meta]
   */
  constructor(instance, meta = {}) {
    this.#instance = instance;
    this.readonlySimd = Boolean(meta.simd);
  }

  get simd() {
    return this.readonlySimd;
  }

  /** Raw Wasm exports for advanced integrations. */
  get exports() {
    return this.#instance.exports;
  }

  /**
   * Create an isolated Kiwi session.
   * @param {{ maxBytes?: number }} [opts]
   */
  createSession(opts = {}) {
    const exports = this.#instance.exports;
    const limited = typeof opts.maxBytes === "number" && opts.maxBytes > 0;
    const handle = limited
      ? exports.kiwi_session_new_limited(opts.maxBytes >>> 0)
      : exports.kiwi_session_new();
    if (!handle) throw new KiwiError("OutOfMemory");
    if (exports.kiwi_session_seed && globalThis.crypto?.getRandomValues) {
      exports.kiwi_session_seed(handle, globalThis.crypto.getRandomValues(new BigUint64Array(1))[0]);
    }
    return new KiwiSession(exports, handle, limited);
  }

  /**
   * One-shot evaluation in a fresh temporary session.
   * @param {string} code
   * @param {{ sourceId?: number, maxBytes?: number }} [opts]
   */
  eval(code, opts = {}) {
    const session = this.createSession({ maxBytes: opts.maxBytes });
    try {
      return session.eval(code, { sourceId: opts.sourceId });
    } finally {
      session.dispose();
    }
  }
}
