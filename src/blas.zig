const std = @import("std");
const builtin = @import("builtin");
const morsel_mod = @import("morsel.zig");
const MorselPool = morsel_mod.MorselPool;

pub const is_apple_native: bool = switch (builtin.os.tag) {
    .macos, .ios, .watchos, .tvos, .visionos => builtin.cpu.arch != .wasm32,
    else => false,
};

pub const is_unix_blas_host: bool = switch (builtin.os.tag) {
    .linux, .freebsd, .openbsd => builtin.cpu.arch != .wasm32,
    else => false,
};
pub const has_cblas_host: bool = is_apple_native or is_unix_blas_host;

const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

const SdotFn = *const fn (c_int, [*]const f32, c_int, [*]const f32, c_int) callconv(.c) f32;
const DdotFn = *const fn (c_int, [*]const f64, c_int, [*]const f64, c_int) callconv(.c) f64;
const SgemmFn = *const fn (c_int, c_int, c_int, c_int, c_int, c_int, f32, [*]const f32, c_int, [*]const f32, c_int, f32, [*]f32, c_int) callconv(.c) void;
const DgemmFn = *const fn (c_int, c_int, c_int, c_int, c_int, c_int, f64, [*]const f64, c_int, [*]const f64, c_int, f64, [*]f64, c_int) callconv(.c) void;
const VForceF32Fn = *const fn ([*]f32, [*]const f32, *const c_int) callconv(.c) void;
const VForceF64Fn = *const fn ([*]f64, [*]const f64, *const c_int) callconv(.c) void;

pub const UnaryMathOp = enum(u8) {
    exp,
    log,
    sin,
    cos,
    tanh,
    sqrt,
};

const BlasSymbols = struct {
    backend_name: []const u8 = "simd",
    sdot: ?SdotFn = null,
    ddot: ?DdotFn = null,
    sgemm: ?SgemmFn = null,
    dgemm: ?DgemmFn = null,
    vvexpf: ?VForceF32Fn = null,
    vvlogf: ?VForceF32Fn = null,
    vvsinf: ?VForceF32Fn = null,
    vvcosf: ?VForceF32Fn = null,
    vvtanhf: ?VForceF32Fn = null,
    vvsqrtf: ?VForceF32Fn = null,
    vvexp: ?VForceF64Fn = null,
    vvlog: ?VForceF64Fn = null,
    vvsin: ?VForceF64Fn = null,
    vvcos: ?VForceF64Fn = null,
    vvtanh: ?VForceF64Fn = null,
    vvsqrt: ?VForceF64Fn = null,
};

var init_state: std.atomic.Value(u8) = .init(0); // 0 = uninit, 1 = loading, 2 = ready
var cached_syms: BlasSymbols = .{};

fn tryBindUnixBlas(handle: *anyopaque, name: []const u8) bool {
    const sg = lookup(SgemmFn, handle, "cblas_sgemm") orelse return false;
    const dg = lookup(DgemmFn, handle, "cblas_dgemm") orelse return false;
    cached_syms = .{
        .backend_name = name,
        .sdot = lookup(SdotFn, handle, "cblas_sdot"),
        .ddot = lookup(DdotFn, handle, "cblas_ddot"),
        .sgemm = sg,
        .dgemm = dg,
    };
    return true;
}

fn loadBlas() *const BlasSymbols {
    if (comptime !has_cblas_host) return &cached_syms;
    if (init_state.load(.acquire) == 2) return &cached_syms;

    if (init_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        if (comptime is_apple_native) {
            if (std.c.dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", .{ .LAZY = true, .LOCAL = true })) |handle| {
                cached_syms = .{
                    .backend_name = "accelerate",
                    .sdot = lookup(SdotFn, handle, "cblas_sdot"),
                    .ddot = lookup(DdotFn, handle, "cblas_ddot"),
                    .sgemm = lookup(SgemmFn, handle, "cblas_sgemm"),
                    .dgemm = lookup(DgemmFn, handle, "cblas_dgemm"),
                    .vvexpf = lookup(VForceF32Fn, handle, "vvexpf"),
                    .vvlogf = lookup(VForceF32Fn, handle, "vvlogf"),
                    .vvsinf = lookup(VForceF32Fn, handle, "vvsinf"),
                    .vvcosf = lookup(VForceF32Fn, handle, "vvcosf"),
                    .vvtanhf = lookup(VForceF32Fn, handle, "vvtanhf"),
                    .vvsqrtf = lookup(VForceF32Fn, handle, "vvsqrtf"),
                    .vvexp = lookup(VForceF64Fn, handle, "vvexp"),
                    .vvlog = lookup(VForceF64Fn, handle, "vvlog"),
                    .vvsin = lookup(VForceF64Fn, handle, "vvsin"),
                    .vvcos = lookup(VForceF64Fn, handle, "vvcos"),
                    .vvtanh = lookup(VForceF64Fn, handle, "vvtanh"),
                    .vvsqrt = lookup(VForceF64Fn, handle, "vvsqrt"),
                };
            }
        } else if (comptime is_unix_blas_host) {
            const Cand = struct { path: ?[*:0]const u8, label: []const u8 };
            const candidates: []const Cand = if (comptime builtin.os.tag == .linux) &.{
                .{ .path = "libopenblas.so.0", .label = "openblas" },
                .{ .path = "/usr/lib/x86_64-linux-gnu/libopenblas.so.0", .label = "openblas" },
                .{ .path = "/usr/lib/aarch64-linux-gnu/libopenblas.so.0", .label = "openblas" },
                .{ .path = "libopenblas.so", .label = "openblas" },
                .{ .path = "librocm-openblas.so.0", .label = "openblas" },
                .{ .path = "libmkl_rt.so.2", .label = "mkl" },
                .{ .path = "libmkl_rt.so", .label = "mkl" },
                .{ .path = "libblis-mt.so.4", .label = "blis" },
                .{ .path = "libblis-mt.so", .label = "blis" },
                .{ .path = "libblis.so.4", .label = "blis" },
                .{ .path = "libblis.so", .label = "blis" },
                .{ .path = "libblas.so.3", .label = "blas" },
                .{ .path = "/usr/lib/x86_64-linux-gnu/libblas.so.3", .label = "blas" },
                .{ .path = null, .label = "host-cblas" },
            } else &.{
                .{ .path = "libopenblas.so", .label = "openblas" },
                .{ .path = "/usr/local/lib/libopenblas.so", .label = "openblas" },
                .{ .path = "/usr/local/lib/libopenblas.so.0", .label = "openblas" },
                .{ .path = "libopenblas.so.0", .label = "openblas" },
                .{ .path = "/usr/local/lib/libblas.so", .label = "blas" },
                .{ .path = "libblas.so", .label = "blas" },
                .{ .path = null, .label = "host-cblas" },
            };
            for (candidates) |cand| {
                if (std.c.dlopen(cand.path, .{ .LAZY = true })) |h| {
                    if (tryBindUnixBlas(h, cand.label)) break;
                }
            }
        }
        init_state.store(2, .release);
    } else {
        while (init_state.load(.acquire) != 2) std.atomic.spinLoopHint();
    }
    return &cached_syms;
}

pub fn backendName() []const u8 {
    return loadBlas().backend_name;
}

pub const vforce_min_len: usize = 32;

pub const has_hw_simd: bool = !(builtin.cpu.arch == .wasm32 and !std.Target.wasm.featureSetHas(builtin.cpu.features, .simd128));

/// Vectorized transcendental math: Apple Accelerate `vForce` on Apple,
/// pure-Zig 8-wide SIMD (`@Vector(8, f32)`) for `exp`/`tanh`/`sqrt` on Linux/x86_64/Wasm+simd128.
/// Supports in-place (`dst.ptr == src.ptr`).
pub noinline fn unaryMath(comptime T: type, op: UnaryMathOp, src: []const T, dst: []T) bool {
    std.debug.assert(src.len == dst.len);
    if (comptime !has_hw_simd) return false;
    if (op == .sqrt) {
        if (comptime T == f32) {
            simdSqrtF32(src, dst);
            return true;
        } else if (comptime T == f64) {
            simdSqrtF64(src, dst);
            return true;
        }
    }
    if (comptime is_apple_native) {
        if (src.len < vforce_min_len or src.len > std.math.maxInt(c_int)) return false;

        const syms = loadBlas();
        var n: c_int = @intCast(src.len);
        if (T == f32) {
            const func: ?VForceF32Fn = switch (op) {
                .exp => syms.vvexpf,
                .log => syms.vvlogf,
                .sin => syms.vvsinf,
                .cos => syms.vvcosf,
                .tanh => syms.vvtanhf,
                .sqrt => syms.vvsqrtf,
            };
            if (func) |f| {
                f(dst.ptr, src.ptr, &n);
                return true;
            }
        } else if (T == f64) {
            const func: ?VForceF64Fn = switch (op) {
                .exp => syms.vvexp,
                .log => syms.vvlog,
                .sin => syms.vvsin,
                .cos => syms.vvcos,
                .tanh => syms.vvtanh,
                .sqrt => syms.vvsqrt,
            };
            if (func) |f| {
                f(dst.ptr, src.ptr, &n);
                return true;
            }
        }
        return false;
    }

    if (comptime T == f32) {
        if (src.len < 16) return false;
        return switch (op) {
            .exp => blk: {
                simdExpF32(src, dst);
                break :blk true;
            },
            .tanh => blk: {
                simdTanhF32(src, dst);
                break :blk true;
            },
            .sqrt => blk: {
                simdSqrtF32(src, dst);
                break :blk true;
            },
            else => false,
        };
    }
    return false;
}

const V8F32 = @Vector(8, f32);
const V8I32 = @Vector(8, i32);
const V8U32 = @Vector(8, u32);

inline fn expF32Vec(x: V8F32) V8F32 {
    const lo: V8F32 = @splat(-87.336544);
    const hi: V8F32 = @splat(88.722839);
    const xc = @min(@max(x, lo), hi);

    // Cody-Waite range reduction: xc = k * ln(2) + r, |r| <= ln(2)/2
    const inv_ln2: V8F32 = @splat(1.4426950408889634);
    const ln2_hi: V8F32 = @splat(0.693359375);
    const ln2_lo: V8F32 = @splat(-2.12194440e-4);
    const kf = @round(xc * inv_ln2);
    const r = @mulAdd(V8F32, kf, -ln2_lo, @mulAdd(V8F32, kf, -ln2_hi, xc));

    // Degree-5 minimax polynomial for exp(r) on [-ln(2)/2, ln(2)/2]
    const c5: V8F32 = @splat(1.9875691500e-4);
    const c4: V8F32 = @splat(1.3981999507e-3);
    const c3: V8F32 = @splat(8.3334519073e-3);
    const c2: V8F32 = @splat(4.1665795894e-2);
    const c1: V8F32 = @splat(1.6666665459e-1);
    const c0: V8F32 = @splat(5.0000001201e-1);
    const one: V8F32 = @splat(1.0);

    var p = @mulAdd(V8F32, c5, r, c4);
    p = @mulAdd(V8F32, p, r, c3);
    p = @mulAdd(V8F32, p, r, c2);
    p = @mulAdd(V8F32, p, r, c1);
    p = @mulAdd(V8F32, p, r, c0);
    p = @mulAdd(V8F32, p, r * r, r + one);

    // Multiply by 2^k via IEEE-754 exponent bias
    const ki: V8I32 = @intFromFloat(kf);
    const bias: V8I32 = @splat(127);
    const scale_bits: V8U32 = @as(V8U32, @bitCast(ki + bias)) << @splat(23);
    const res = p * @as(V8F32, @bitCast(scale_bits));

    // Exact overflow / underflow / NaN handling
    const zero: V8F32 = @splat(0.0);
    const inf_v: V8F32 = @splat(std.math.inf(f32));
    const after_lo = @select(f32, x < lo, zero, res);
    const after_hi = @select(f32, x > hi, inf_v, after_lo);
    return @select(f32, x == x, after_hi, x);
}

pub fn simdExpF32(src: []const f32, dst: []f32) void {
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        dst[i..][0..8].* = expF32Vec(src[i..][0..8].*);
    }
    while (i < src.len) : (i += 1) dst[i] = @exp(src[i]);
}

pub fn simdTanhF32(src: []const f32, dst: []f32) void {
    const one: V8F32 = @splat(1.0);
    const zero: V8F32 = @splat(0.0);
    const neg_two: V8F32 = @splat(-2.0);
    const cap: V8F32 = @splat(9.0);
    const tiny: V8F32 = @splat(1.0e-3);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const x: V8F32 = src[i..][0..8].*;
        const ax = @min(@abs(x), cap);
        const e = expF32Vec(neg_two * ax);
        const mag = (one - e) / (one + e);
        const signed = @select(f32, x < zero, -mag, mag);
        // For tiny |x| < 1e-3, tanh(x) = x - x^3/3 preserves sub-ULP precision near 0
        const small_v = x - x * x * x * @as(V8F32, @splat(1.0 / 3.0));
        const combined = @select(f32, @abs(x) < tiny, small_v, signed);
        dst[i..][0..8].* = @select(f32, x == x, combined, x);
    }
    while (i < src.len) : (i += 1) dst[i] = @floatCast(std.math.tanh(@as(f64, src[i])));
}

pub fn simdSqrtF32(src: []const f32, dst: []f32) void {
    const zero: V8F32 = @splat(0.0);
    const nan_v: V8F32 = @splat(std.math.nan(f32));
    var i: usize = 0;
    while (i + 16 <= src.len) : (i += 16) {
        const x0: V8F32 = src[i..][0..8].*;
        const x1: V8F32 = src[i + 8 ..][0..8].*;
        dst[i..][0..8].* = @select(f32, x0 < zero, nan_v, @sqrt(@max(x0, zero)));
        dst[i + 8 ..][0..8].* = @select(f32, x1 < zero, nan_v, @sqrt(@max(x1, zero)));
    }
    while (i < src.len) : (i += 1) {
        dst[i] = if (src[i] < 0) std.math.nan(f32) else @sqrt(src[i]);
    }
}

pub fn simdSqrtF64(src: []const f64, dst: []f64) void {
    const V4F64 = @Vector(4, f64);
    const zero: V4F64 = @splat(0.0);
    const nan_v: V4F64 = @splat(std.math.nan(f64));
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const x0: V4F64 = src[i..][0..4].*;
        const x1: V4F64 = src[i + 4 ..][0..4].*;
        dst[i..][0..4].* = @select(f64, x0 < zero, nan_v, @sqrt(@max(x0, zero)));
        dst[i + 4 ..][0..4].* = @select(f64, x1 < zero, nan_v, @sqrt(@max(x1, zero)));
    }
    while (i < src.len) : (i += 1) {
        dst[i] = if (src[i] < 0) std.math.nan(f64) else @sqrt(src[i]);
    }
}

fn lookup(comptime Fn: type, handle: *anyopaque, name: [*:0]const u8) ?Fn {
    const raw = std.c.dlsym(handle, name) orelse return null;
    return @ptrCast(@alignCast(raw));
}

pub const dot_blas_min_len: usize = 1024;
pub const matmul_blas_min_ops: usize = 4096;

/// Contiguous `f32`/`f64` dot product: Apple Accelerate BLAS when large on Apple,
/// 4-accumulator Zig `@Vector` SIMD everywhere else.
pub fn dot(comptime T: type, a: []const T, b: []const T) T {
    std.debug.assert(a.len == b.len);
    const n = a.len;
    if (n == 0) return 0;

    if (comptime has_cblas_host) {
        if (n >= dot_blas_min_len and n <= std.math.maxInt(c_int)) {
            const syms = loadBlas();
            if (T == f32) {
                if (syms.sdot) |f| return f(@intCast(n), a.ptr, 1, b.ptr, 1);
            } else if (T == f64) {
                if (syms.ddot) |f| return f(@intCast(n), a.ptr, 1, b.ptr, 1);
            }
        }
    }
    return dotSimd(T, a, b);
}

pub fn dotSimd(comptime T: type, a: []const T, b: []const T) T {
    const lanes = 32 / @sizeOf(T);
    const Vec = @Vector(lanes, T);
    var acc0: Vec = @splat(0);
    var acc1: Vec = @splat(0);
    var i: usize = 0;
    const step = lanes * 2;
    while (i + step <= a.len) : (i += step) {
        const a0: Vec = a[i..][0..lanes].*;
        const b0: Vec = b[i..][0..lanes].*;
        const a1: Vec = a[i + lanes ..][0..lanes].*;
        const b1: Vec = b[i + lanes ..][0..lanes].*;
        acc0 = @mulAdd(Vec, a0, b0, acc0);
        acc1 = @mulAdd(Vec, a1, b1, acc1);
    }
    var sum: T = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) {
        sum = @mulAdd(T, a[i], b[i], sum);
    }
    return sum;
}

/// 2D row-major `C = op(A) * op(B)` (`m x k` times `k x n` -> `m x n`).
/// Supports zero-copy transposed operands (`trans_a`, `trans_b`) via CBLAS flags.
pub fn matmul(
    comptime T: type,
    m: usize,
    n: usize,
    k: usize,
    a: []const T,
    lda: usize,
    trans_a: bool,
    b: []const T,
    ldb: usize,
    trans_b: bool,
    out: []T,
    ldc: usize,
) void {
    matmulWithPool(T, null, m, n, k, a, lda, trans_a, b, ldb, trans_b, out, ldc);
}

pub fn matmulWithPool(
    comptime T: type,
    pool: ?*MorselPool,
    m: usize,
    n: usize,
    k: usize,
    a: []const T,
    lda: usize,
    trans_a: bool,
    b: []const T,
    ldb: usize,
    trans_b: bool,
    out: []T,
    ldc: usize,
) void {
    if (m == 0 or n == 0) return;
    if (k == 0) {
        for (0..m) |row| @memset(out[row * ldc .. row * ldc + n], 0);
        return;
    }

    const ops = std.math.mul(usize, std.math.mul(usize, m, n) catch std.math.maxInt(usize), k) catch std.math.maxInt(usize);
    if (comptime has_cblas_host) {
        const max_cint: usize = std.math.maxInt(c_int);
        if (ops >= matmul_blas_min_ops and m <= max_cint and n <= max_cint and k <= max_cint and lda <= max_cint and ldb <= max_cint and ldc <= max_cint) {
            const syms = loadBlas();
            const ta = if (trans_a) CblasTrans else CblasNoTrans;
            const tb = if (trans_b) CblasTrans else CblasNoTrans;
            if (T == f32) {
                if (syms.sgemm) |f| {
                    f(CblasRowMajor, ta, tb, @intCast(m), @intCast(n), @intCast(k), 1.0, a.ptr, @intCast(lda), b.ptr, @intCast(ldb), 0.0, out.ptr, @intCast(ldc));
                    return;
                }
            } else if (T == f64) {
                if (syms.dgemm) |f| {
                    f(CblasRowMajor, ta, tb, @intCast(m), @intCast(n), @intCast(k), 1.0, a.ptr, @intCast(lda), b.ptr, @intCast(ldb), 0.0, out.ptr, @intCast(ldc));
                    return;
                }
            }
        }
    }

    if (comptime morsel_mod.supported and !is_apple_native) {
        if (pool) |p| {
            if (m >= 16 and ops >= 65_536) {
                const Ctx = struct {
                    n: usize,
                    k: usize,
                    a: []const T,
                    lda: usize,
                    trans_a: bool,
                    b: []const T,
                    ldb: usize,
                    trans_b: bool,
                    out: []T,
                    ldc: usize,
                };
                const worker = struct {
                    fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                        matmulSimdRows(T, r.start, r.end, c.n, c.k, c.a, c.lda, c.trans_a, c.b, c.ldb, c.trans_b, c.out, c.ldc);
                    }
                }.run;
                // Align morsel grain to 4-row micro-panels so every worker stays register-blocked.
                const raw_grain = @max(@as(usize, 4), (m + 15) / 16);
                const grain = ((raw_grain + 3) / 4) * 4;
                _ = p.run(m, grain, 8, Ctx{
                    .n = n,
                    .k = k,
                    .a = a,
                    .lda = lda,
                    .trans_a = trans_a,
                    .b = b,
                    .ldb = ldb,
                    .trans_b = trans_b,
                    .out = out,
                    .ldc = ldc,
                }, worker);
                return;
            }
        }
    }

    matmulSimdRows(T, 0, m, n, k, a, lda, trans_a, b, ldb, trans_b, out, ldc);
}

pub fn matmulSimd(
    comptime T: type,
    m: usize,
    n: usize,
    k: usize,
    a: []const T,
    lda: usize,
    trans_a: bool,
    b: []const T,
    ldb: usize,
    trans_b: bool,
    out: []T,
    ldc: usize,
) void {
    matmulSimdRows(T, 0, m, n, k, a, lda, trans_a, b, ldb, trans_b, out, ldc);
}

noinline fn matmulSimdRows(
    comptime T: type,
    row_start: usize,
    row_end: usize,
    n: usize,
    k: usize,
    a: []const T,
    lda: usize,
    trans_a: bool,
    b: []const T,
    ldb: usize,
    trans_b: bool,
    out: []T,
    ldc: usize,
) void {
    const simd_b: usize = if (builtin.cpu.arch == .wasm32) (if (has_hw_simd) 16 else @sizeOf(T)) else 32;
    const lanes = @max(@as(usize, 1), simd_b / @sizeOf(T));
    const Vec = @Vector(lanes, T);

    // Fast path 1: A normal, B transposed -> 4-row batched contiguous dot products on native (4x reuse of B rows).
    // Keep compact 1-row loop on wasm32 (`ReleaseSmall`) to avoid v128 local spills and binary growth.
    if (!trans_a and trans_b) {
        var i = row_start;
        if (comptime builtin.cpu.arch != .wasm32 and !is_apple_native) {
            while (i + 4 <= row_end) : (i += 4) {
                const a0 = a[(i + 0) * lda ..][0..k];
                const a1 = a[(i + 1) * lda ..][0..k];
                const a2 = a[(i + 2) * lda ..][0..k];
                const a3 = a[(i + 3) * lda ..][0..k];
                const c0 = out[(i + 0) * ldc ..][0..n];
                const c1 = out[(i + 1) * ldc ..][0..n];
                const c2 = out[(i + 2) * ldc ..][0..n];
                const c3 = out[(i + 3) * ldc ..][0..n];
                for (0..n) |j| {
                    const br = b[j * ldb ..][0..k];
                    var v0: Vec = @splat(0);
                    var v1: Vec = @splat(0);
                    var v2: Vec = @splat(0);
                    var v3: Vec = @splat(0);
                    var p: usize = 0;
                    while (p + lanes <= k) : (p += lanes) {
                        const bv: Vec = br[p..][0..lanes].*;
                        v0 = @mulAdd(Vec, a0[p..][0..lanes].*, bv, v0);
                        v1 = @mulAdd(Vec, a1[p..][0..lanes].*, bv, v1);
                        v2 = @mulAdd(Vec, a2[p..][0..lanes].*, bv, v2);
                        v3 = @mulAdd(Vec, a3[p..][0..lanes].*, bv, v3);
                    }
                    var s0: T = @reduce(.Add, v0);
                    var s1: T = @reduce(.Add, v1);
                    var s2: T = @reduce(.Add, v2);
                    var s3: T = @reduce(.Add, v3);
                    while (p < k) : (p += 1) {
                        const bv = br[p];
                        s0 = @mulAdd(T, a0[p], bv, s0);
                        s1 = @mulAdd(T, a1[p], bv, s1);
                        s2 = @mulAdd(T, a2[p], bv, s2);
                        s3 = @mulAdd(T, a3[p], bv, s3);
                    }
                    c0[j] = s0;
                    c1[j] = s1;
                    c2[j] = s2;
                    c3[j] = s3;
                }
            }
        }
        while (i < row_end) : (i += 1) {
            const a_row = a[i * lda .. i * lda + k];
            const c_row = out[i * ldc .. i * ldc + n];
            for (0..n) |j| {
                const b_row = b[j * ldb .. j * ldb + k];
                c_row[j] = dotSimd(T, a_row, b_row);
            }
        }
        return;
    }

    // Fast path 2: A normal, B normal -> L1-tiled (bk=32, bn=64) + 4-row register-blocked FMA on native;
    // compact 1-row saxpy/daxpy on wasm32 (`ReleaseSmall`).
    if (!trans_a and !trans_b) {
        if (comptime builtin.cpu.arch == .wasm32 or is_apple_native) {
            for (row_start..row_end) |i| {
                const c_row = out[i * ldc .. i * ldc + n];
                @memset(c_row, 0);
                const a_row = a[i * lda .. i * lda + k];
                for (0..k) |p| {
                    const a_val = a_row[p];
                    const a_vec: Vec = @splat(a_val);
                    const b_row = b[p * ldb .. p * ldb + n];
                    var j: usize = 0;
                    while (j + lanes <= n) : (j += lanes) {
                        const bv: Vec = b_row[j..][0..lanes].*;
                        const cv: Vec = c_row[j..][0..lanes].*;
                        c_row[j..][0..lanes].* = @mulAdd(Vec, a_vec, bv, cv);
                    }
                    while (j < n) : (j += 1) {
                        c_row[j] = @mulAdd(T, a_val, b_row[j], c_row[j]);
                    }
                }
            }
            return;
        }
        for (row_start..row_end) |r| @memset(out[r * ldc .. r * ldc + n], 0);
        const bk: usize = 32;
        const bn: usize = 64;
        var p0: usize = 0;
        while (p0 < k) : (p0 += bk) {
            const p1 = @min(k, p0 + bk);
            var j0: usize = 0;
            while (j0 < n) : (j0 += bn) {
                const j1 = @min(n, j0 + bn);
                var i = row_start;
                while (i + 4 <= row_end) : (i += 4) {
                    const c0 = out[(i + 0) * ldc ..];
                    const c1 = out[(i + 1) * ldc ..];
                    const c2 = out[(i + 2) * ldc ..];
                    const c3 = out[(i + 3) * ldc ..];
                    for (p0..p1) |p| {
                        const a0: Vec = @splat(a[(i + 0) * lda + p]);
                        const a1: Vec = @splat(a[(i + 1) * lda + p]);
                        const a2: Vec = @splat(a[(i + 2) * lda + p]);
                        const a3: Vec = @splat(a[(i + 3) * lda + p]);
                        const b_row = b[p * ldb ..];
                        var j = j0;
                        while (j + lanes <= j1) : (j += lanes) {
                            const bv: Vec = b_row[j..][0..lanes].*;
                            c0[j..][0..lanes].* = @mulAdd(Vec, a0, bv, c0[j..][0..lanes].*);
                            c1[j..][0..lanes].* = @mulAdd(Vec, a1, bv, c1[j..][0..lanes].*);
                            c2[j..][0..lanes].* = @mulAdd(Vec, a2, bv, c2[j..][0..lanes].*);
                            c3[j..][0..lanes].* = @mulAdd(Vec, a3, bv, c3[j..][0..lanes].*);
                        }
                        if (j < j1) {
                            const s0 = a[(i + 0) * lda + p];
                            const s1 = a[(i + 1) * lda + p];
                            const s2 = a[(i + 2) * lda + p];
                            const s3 = a[(i + 3) * lda + p];
                            while (j < j1) : (j += 1) {
                                const bv = b_row[j];
                                c0[j] = @mulAdd(T, s0, bv, c0[j]);
                                c1[j] = @mulAdd(T, s1, bv, c1[j]);
                                c2[j] = @mulAdd(T, s2, bv, c2[j]);
                                c3[j] = @mulAdd(T, s3, bv, c3[j]);
                            }
                        }
                    }
                }
                while (i < row_end) : (i += 1) {
                    const c_row = out[i * ldc ..];
                    for (p0..p1) |p| {
                        const a_val = a[i * lda + p];
                        const a_vec: Vec = @splat(a_val);
                        const b_row = b[p * ldb ..];
                        var j = j0;
                        while (j + lanes <= j1) : (j += lanes) {
                            const bv: Vec = b_row[j..][0..lanes].*;
                            c_row[j..][0..lanes].* = @mulAdd(Vec, a_vec, bv, c_row[j..][0..lanes].*);
                        }
                        while (j < j1) : (j += 1) {
                            c_row[j] = @mulAdd(T, a_val, b_row[j], c_row[j]);
                        }
                    }
                }
            }
        }
        return;
    }

    // General transposed-A path.
    for (row_start..row_end) |i| {
        const c_row = out[i * ldc .. i * ldc + n];
        for (0..n) |j| {
            var sum: T = 0;
            for (0..k) |p| {
                const av = if (trans_a) a[p * lda + i] else a[i * lda + p];
                const bv = if (trans_b) b[j * ldb + p] else b[p * ldb + j];
                sum = @mulAdd(T, av, bv, sum);
            }
            c_row[j] = sum;
        }
    }
}

test "pure-Zig dlopen Accelerate BLAS matches SIMD dot and matmul for f32 and f64" {
    inline for (.{ f32, f64 }) |T| {
        const n = 2048;
        const a = try std.testing.allocator.alloc(T, n);
        defer std.testing.allocator.free(a);
        const b = try std.testing.allocator.alloc(T, n);
        defer std.testing.allocator.free(b);
        for (0..n) |i| {
            a[i] = @floatFromInt(@as(i32, @intCast(i % 13)) - 6);
            b[i] = @floatFromInt(@as(i32, @intCast((i * 3) % 11)) - 5);
        }
        const got_dot = dot(T, a, b);
        const ref_dot = dotSimd(T, a, b);
        try std.testing.expectApproxEqAbs(ref_dot, got_dot, 1e-3);

        // 24 x 32 * 32 x 20 (above matmul_blas_min_ops = 4096) with both normal and transposed B
        const m: usize = 24;
        const k: usize = 32;
        const cols: usize = 20;
        const mat_a = a[0 .. m * k];
        const mat_b = b[0 .. k * cols];
        const c_blas = try std.testing.allocator.alloc(T, m * cols);
        defer std.testing.allocator.free(c_blas);
        const c_simd = try std.testing.allocator.alloc(T, m * cols);
        defer std.testing.allocator.free(c_simd);

        matmul(T, m, cols, k, mat_a, k, false, mat_b, cols, false, c_blas, cols);
        matmulSimd(T, m, cols, k, mat_a, k, false, mat_b, cols, false, c_simd, cols);
        for (c_blas, c_simd) |x, y| try std.testing.expectApproxEqAbs(y, x, 1e-2);

        // Transposed B (stored as cols x k)
        matmul(T, m, cols, k, mat_a, k, false, mat_b, k, true, c_blas, cols);
        matmulSimd(T, m, cols, k, mat_a, k, false, mat_b, k, true, c_simd, cols);
        for (c_blas, c_simd) |x, y| try std.testing.expectApproxEqAbs(y, x, 1e-2);
    }
}

test "tiled and parallel matmulSimd matches naive oracle on odd shapes (normal and transposed B)" {
    const pool: ?*MorselPool = if (comptime morsel_mod.supported) try MorselPool.init(std.testing.allocator, 4) else null;
    defer if (pool) |p| p.deinit(std.testing.allocator);

    inline for (.{ f32, f64 }) |T| {
        const m: usize = 37;
        const k: usize = 71;
        const n: usize = 53;
        const a = try std.testing.allocator.alloc(T, m * k);
        defer std.testing.allocator.free(a);
        const b = try std.testing.allocator.alloc(T, k * n);
        defer std.testing.allocator.free(b);
        const c_ref = try std.testing.allocator.alloc(T, m * n);
        defer std.testing.allocator.free(c_ref);
        const c_par = try std.testing.allocator.alloc(T, m * n);
        defer std.testing.allocator.free(c_par);

        for (0..a.len) |i| a[i] = @as(T, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.25;
        for (0..b.len) |i| b[i] = @as(T, @floatFromInt(@as(i32, @intCast((i * 7) % 17)) - 8)) * 0.25;

        // Normal B
        for (0..m) |i| {
            for (0..n) |j| {
                var sum: T = 0;
                for (0..k) |p| sum += a[i * k + p] * b[p * n + j];
                c_ref[i * n + j] = sum;
            }
        }
        matmulSimd(T, m, n, k, a, k, false, b, n, false, c_par, n);
        for (c_ref, c_par) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-2);

        if (pool) |p| {
            const Ctx = struct { a: []const T, b: []const T, out: []T };
            const worker = struct {
                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                    matmulSimdRows(T, r.start, r.end, n, k, c.a, k, false, c.b, n, false, c.out, n);
                }
            }.run;
            _ = p.run(m, 8, 4, Ctx{ .a = a, .b = b, .out = c_par }, worker);
            for (c_ref, c_par) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-2);
        }

        // Transposed B (n x k)
        for (0..m) |i| {
            for (0..n) |j| {
                var sum: T = 0;
                for (0..k) |p| sum += a[i * k + p] * b[j * k + p];
                c_ref[i * n + j] = sum;
            }
        }
        matmulSimd(T, m, n, k, a, k, false, b, k, true, c_par, n);
        for (c_ref, c_par) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-2);
    }
}

test "Accelerate vForce unaryMath matches scalar oracle (out-of-place and in-place)" {
    if (comptime !is_apple_native) return;
    inline for (.{ f32, f64 }) |T| {
        var src: [128]T = undefined;
        var dst: [128]T = undefined;
        for (0..src.len) |i| src[i] = @as(T, @floatFromInt(i)) * 0.05 + 0.1;

        try std.testing.expect(unaryMath(T, .exp, &src, &dst));
        for (src, dst) |x, y| try std.testing.expectApproxEqRel(@exp(x), y, 1e-5);

        try std.testing.expect(unaryMath(T, .tanh, &src, &dst));
        for (src, dst) |x, y| try std.testing.expectApproxEqAbs(@as(T, @floatCast(std.math.tanh(@as(f64, x)))), y, 1e-5);

        // In-place reuse (`dst == src`)
        var inplace = src;
        try std.testing.expect(unaryMath(T, .log, &inplace, &inplace));
        for (src, inplace) |x, y| try std.testing.expectApproxEqAbs(@log(x), y, 1e-5);
    }
}

test "portable SIMD f32 exp/tanh/sqrt matches scalar oracle across range and edge cases" {
    const inputs = [_]f32{
        -100.0,            -88.0,              -10.0,             -3.5, -1.0, -0.25, -1e-4, 0.0,
        1e-4,              0.25,               1.0,               3.5,  10.0, 40.0,  88.0,  100.0,
        std.math.nan(f32), -std.math.inf(f32), std.math.inf(f32), -0.5,
    };
    var out_exp: [inputs.len]f32 = undefined;
    var out_tanh: [inputs.len]f32 = undefined;
    var out_sqrt: [inputs.len]f32 = undefined;

    simdExpF32(&inputs, &out_exp);
    simdTanhF32(&inputs, &out_tanh);
    simdSqrtF32(&inputs, &out_sqrt);

    for (inputs, out_exp, out_tanh, out_sqrt) |x, ye, yt, ys| {
        if (std.math.isNan(x)) {
            try std.testing.expect(std.math.isNan(ye));
            try std.testing.expect(std.math.isNan(yt));
            try std.testing.expect(std.math.isNan(ys));
            continue;
        }
        const ref_e = @exp(x);
        if (std.math.isInf(ref_e)) {
            try std.testing.expect(std.math.isInf(ye) and ye > 0);
        } else if (ref_e < std.math.floatMin(f32)) {
            try std.testing.expect(ye == 0.0 or @abs(ref_e - ye) <= std.math.floatMin(f32));
        } else {
            try std.testing.expectApproxEqRel(ref_e, ye, 2e-6);
        }

        const ref_t: f32 = @floatCast(std.math.tanh(@as(f64, x)));
        try std.testing.expectApproxEqAbs(ref_t, yt, 2e-6);

        if (x < 0) {
            try std.testing.expect(std.math.isNan(ys));
        } else {
            const ref_s = @sqrt(x);
            if (std.math.isInf(ref_s)) {
                try std.testing.expect(std.math.isInf(ys));
            } else {
                try std.testing.expectApproxEqRel(ref_s, ys, 1e-6);
            }
        }
    }
}
