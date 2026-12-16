export type KiwiDType =
  | "bool"
  | "u8"
  | "i8"
  | "i16"
  | "i32"
  | "i64"
  | "f16"
  | "bf16"
  | "f32"
  | "f64";

export type KiwiInputTypedArray =
  | Float64Array
  | Float32Array
  | Int32Array
  | BigInt64Array
  | Int16Array
  | Int8Array
  | Uint8Array;

export type KiwiOutputTypedArray = KiwiInputTypedArray | Uint16Array;

export interface KiwiArray {
  dtype: KiwiDType;
  shape: number[];
  data: KiwiOutputTypedArray;
}

export interface EvalOptions {
  /** Caller-owned 32-bit source tag returned on located failures. */
  sourceId?: number;
}

export interface EvalSuccess {
  trace?: string;
  ok: true;
  text: string;
  echoed: boolean;
}

export interface EvalFailure {
  trace?: string;
  ok: false;
  error: string;
  line?: number;
  byteColumn?: number;
  sourceId?: number;
}

export type EvalResult = EvalSuccess | EvalFailure;

export interface SessionOptions {
  /** Hard memory limit in bytes for this session (0 or omitted = unlimited). */
  maxBytes?: number;
}

export interface MemoryUsage {
  liveBytes: number;
  peakBytes: number;
  rejectedAllocs: number;
}

export interface SyntaxToken {
  kind: number;
  start: number;
  end: number;
}

export declare const TOKEN_KIND: Readonly<{
  number: 1;
  string: 2;
  symbol: 3;
  ident: 4;
  verb: 5;
  adverb: 6;
  comment: 7;
  punct: 8;
  lambda: 9;
}>;

export declare function supportsWasmSimd(): boolean;

export declare class KiwiError extends Error {
  readonly category: string;
  readonly line?: number;
  readonly byteColumn?: number;
  readonly sourceId?: number;
  constructor(
    category: string,
    loc?: { line?: number; byteColumn?: number; sourceId?: number },
  );
}

export declare class KiwiSession implements Disposable {
  readonly disposed: boolean;
  eval(code: string, opts?: EvalOptions): EvalResult;
  evalOrThrow(code: string, opts?: EvalOptions): string;
  setBytes(name: string, bytes: Uint8Array | ArrayBuffer | ArrayBufferView): void;
  setArray(name: string, data: KiwiInputTypedArray, shape?: readonly number[]): void;
  getArray(name: string, opts?: { zeroCopy?: boolean }): KiwiArray;
  toArrowIPC(expr: string): Uint8Array;
  tokenize(code: string): SyntaxToken[];
  memoryUsage(): MemoryUsage;
  dispose(): void;
  [Symbol.dispose](): void;
}

export declare class KiwiRuntime {
  readonly simd: boolean;
  readonly exports: WebAssembly.Exports;
  createSession(opts?: SessionOptions): KiwiSession;
  eval(code: string, opts?: EvalOptions & SessionOptions): EvalResult;
}

export type WasmSource =
  | WebAssembly.Module
  | ArrayBuffer
  | ArrayBufferView
  | Response
  | Promise<Response>;

export interface InitKiwiOptions {
  simd?: boolean;
  imports?: WebAssembly.Imports;
}

export interface LoadKiwiOptions extends InitKiwiOptions {
  module?: WasmSource;
  url?: string | URL;
}

export declare function initKiwi(
  source: WasmSource,
  opts?: InitKiwiOptions,
): Promise<KiwiRuntime>;

export declare function loadKiwi(opts?: LoadKiwiOptions): Promise<KiwiRuntime>;
