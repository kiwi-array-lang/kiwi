const std = @import("std");
const builtin = @import("builtin");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const morsel_mod = @import("morsel.zig");
const blas_mod = @import("blas.zig");
const gpu_mod = @import("gpu.zig");
const accounting = @import("accounting_allocator.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const DType = heap_mod.DType;
const Heap = heap_mod.Heap;
const ObjHeader = heap_mod.ObjHeader;
const DenseHeader = heap_mod.DenseHeader;
const StridedView = heap_mod.StridedView;
const RangeArray = heap_mod.RangeArray;
const MorselPool = morsel_mod.MorselPool;

pub const chunk_len: usize = 256;
pub const simd_bytes: usize = if (builtin.cpu.arch == .wasm32)
    (if (std.Target.wasm.featureSetHas(builtin.cpu.features, .simd128)) 16 else 1)
else
    32;
pub const parallel_min_len: usize = 131_072;

pub const BinaryOp = enum(u8) {
    add,
    sub,
    mul,
    div,
    min,
    max,
};

pub const CompareOp = enum(u8) {
    less,
    more,
    equal,
};

pub const ReduceOp = enum(u8) {
    sum,
    min,
    max,
};

pub const ScanOp = enum(u8) {
    add,
    min,
    max,
};

fn scalarNumericDType(v: Value) KError!DType {
    if (v.isBool()) return .bit;
    if (v.tag() == .float32) return .f32;
    if (v.isFloat()) return .f64;
    if (v.isInt()) {
        const x = v.asInt();
        if (x >= std.math.minInt(i8) and x <= std.math.maxInt(i8)) return .i8;
        if (x >= std.math.minInt(i16) and x <= std.math.maxInt(i16)) return .i16;
        if (x >= std.math.minInt(i32) and x <= std.math.maxInt(i32)) return .i32;
        return .i64;
    }
    return error.Type;
}

fn scalarAs(comptime T: type, v: Value) T {
    return switch (@typeInfo(T)) {
        .int => if (v.isBool()) @intFromBool(v.asBool()) else @intCast(v.asInt()),
        .float => if (v.isFloat())
            @floatCast(v.asFloat())
        else if (v.isBool())
            (if (v.asBool()) @as(T, 1.0) else @as(T, 0.0))
        else if (v.asInt() == value_mod.int_null) std.math.nan(T) else @floatFromInt(v.asInt()),
        else => @compileError("unsupported scalar target type"),
    };
}

pub inline fn simdLanes(comptime T: type) usize {
    return @max(@as(usize, 1), simd_bytes / @sizeOf(T));
}

fn commonNumericDType(a: DType, b: DType, op: BinaryOp) KError!DType {
    if (!a.isNumeric() or !b.isNumeric()) return error.Type;
    if (op == .div) {
        return if ((a == .f32 or a.isHalfFloat()) and (b == .f32 or b.isHalfFloat())) .f32 else .f64;
    }
    if (a == .f64 or b == .f64) return .f64;
    if (a == .f32 or b == .f32 or a.isHalfFloat() or b.isHalfFloat()) return if (a == .i64 or b == .i64) .f64 else .f32;
    if (a == .bit and b == .bit and (op == .min or op == .max)) return .bit;
    const rank = struct {
        fn r(dt: DType) u8 {
            return switch (dt) {
                .bit => 0,
                .i8 => 1,
                .i16 => 2,
                .i32 => 3,
                .i64 => 4,
                else => unreachable,
            };
        }
    }.r;
    const widest = @max(rank(a), rank(b));
    return switch (widest) {
        0 => .i8, // bit + bit, bit - bit, bit * bit -> i8 (avoids boolean overflow)
        1 => .i8,
        2 => .i16,
        3 => .i32,
        4 => .i64,
        else => unreachable,
    };
}

fn commonCompareDType(a: DType, b: DType) KError!DType {
    if (!a.isNumeric() or !b.isNumeric()) return error.Type;
    if (a == .bit and b == .bit) return .bit;
    if (a == .f64 or b == .f64) return .f64;
    if (a == .f32 or b == .f32 or a.isHalfFloat() or b.isHalfFloat()) return if (a == .i64 or b == .i64) .f64 else .f32;
    const rank = struct {
        fn r(dt: DType) u8 {
            return switch (dt) {
                .bit => 0,
                .i8 => 1,
                .i16 => 2,
                .i32 => 3,
                .i64 => 4,
                else => unreachable,
            };
        }
    }.r;
    return switch (@max(rank(a), rank(b))) {
        1 => .i8,
        2 => .i16,
        3 => .i32,
        4 => .i64,
        else => unreachable,
    };
}

fn nextWiderIntDType(dt: DType) ?DType {
    return switch (dt) {
        .i8 => .i16,
        .i16 => .i32,
        .i32 => .i64,
        else => null,
    };
}

// ---------------------------------------------------------------------------
// L1 Stack Chunk Loader: Unifies mixed-width, strided, reversed, and range inputs
// ---------------------------------------------------------------------------

inline fn convertElem(comptime WorkT: type, x: anytype) WorkT {
    const InT = @TypeOf(x);
    if (InT == WorkT) return x;
    if (InT == bool) {
        return switch (@typeInfo(WorkT)) {
            .int => @intFromBool(x),
            .float => if (x) 1.0 else 0.0,
            else => @compileError("unsupported WorkT"),
        };
    }
    return switch (@typeInfo(WorkT)) {
        .int => switch (@typeInfo(InT)) {
            .int => @intCast(x),
            .float => unreachable, // loadChunk never narrows float inputs into an integer WorkT
            else => @compileError("unsupported InT"),
        },
        .float => switch (@typeInfo(InT)) {
            .int => if (InT == i64 and x == value_mod.int_null) std.math.nan(WorkT) else @floatFromInt(x),
            .float => @floatCast(x),
            else => @compileError("unsupported InT"),
        },
        else => @compileError("unsupported WorkT"),
    };
}

/// Loads `out.len` elements starting at logical index `start` from `hdr` into L1 buffer `out`.
/// Narrow signed integer buffers (`i8`/`i16`/`i32`) share `loadChunkCore(i64)` (bit-exact, halves code size).
pub fn loadChunk(comptime WorkT: type, hdr: *const ObjHeader, start: usize, out: []WorkT) void {
    if (out.len == 0) return;
    if (comptime (WorkT == u8 or WorkT == i8 or WorkT == i16 or WorkT == i32)) {
        const dt: DType = switch (WorkT) {
            u8 => .u8,
            i8 => .i8,
            i16 => .i16,
            i32 => .i32,
            else => unreachable,
        };
        if (array_mod.contiguousSlice(dt, hdr)) |s| {
            @memcpy(out, s[start .. start + out.len]);
            return;
        }
        var tmp: [64]i64 = undefined;
        var off: usize = 0;
        while (off < out.len) : (off += 64) {
            const step = @min(@as(usize, 64), out.len - off);
            loadChunkCore(i64, hdr, start + off, tmp[0..step]);
            for (out[off .. off + step], tmp[0..step]) |*d, v| d.* = @intCast(v);
        }
        return;
    }
    loadChunkCore(WorkT, hdr, start, out);
}

noinline fn loadChunkCore(comptime WorkT: type, hdr: *const ObjHeader, start: usize, out: []WorkT) void {
    const count = out.len;
    if (count == 0) return;

    switch (hdr.kind) {
        .range_array => {
            const r: *const RangeArray = @fieldParentPtr("header", hdr);
            var cur = r.start +% @as(i64, @intCast(start)) *% r.step;
            for (out) |*dst| {
                dst.* = convertElem(WorkT, cur);
                cur +%= r.step;
            }
        },
        .dense_array => {
            const dense: *const DenseHeader = @fieldParentPtr("header", hdr);
            loadDenseSlice(WorkT, dense, start, out);
        },
        .strided_view => {
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            if (view.isContiguous()) {
                loadDenseSlice(WorkT, view.base, view.elem_offset + start, out);
            } else if (view.header.rank == 1) {
                loadStrided1D(WorkT, view.base, @as(isize, @intCast(view.elem_offset)) + @as(isize, @intCast(start)) * view.strides[0], view.strides[0], out);
            } else {
                loadStridedND(WorkT, view, start, out);
            }
        },
        else => unreachable,
    }
}

fn loadDenseSlice(comptime WorkT: type, dense: *const DenseHeader, start: usize, out: []WorkT) void {
    switch (dense.header.dtype) {
        .bit => {
            const words = dense.payloadConst(.bit);
            for (out, 0..) |*dst, i| dst.* = convertElem(WorkT, array_mod.bitGet(words, start + i));
        },
        .f16 => {
            const src = dense.payloadConst(.f16)[start .. start + out.len];
            for (out, src) |*d, s| d.* = convertElem(WorkT, @as(f32, @floatCast(s)));
        },
        .bf16 => {
            const src = dense.payloadConst(.bf16)[start .. start + out.len];
            for (out, src) |*d, s| d.* = convertElem(WorkT, heap_mod.bf16ToF32(s));
        },
        .u8, .i8, .i16, .i32, .i64, .f32, .f64 => |dt_tag| switch (dt_tag) {
            inline .u8, .i8, .i16, .i32, .i64, .f32, .f64 => |dt| {
                const InT = dt.ElemType();
                const src = dense.payloadConst(dt)[start .. start + out.len];
                if (InT == WorkT) {
                    @memcpy(out, src);
                } else {
                    for (out, src) |*d, s| d.* = convertElem(WorkT, s);
                }
            },
            else => unreachable,
        },
        else => unreachable,
    }
}

fn loadStrided1D(comptime WorkT: type, base: *const DenseHeader, start_pos: isize, stride: isize, out: []WorkT) void {
    switch (base.header.dtype) {
        .bit => {
            const words = base.payloadConst(.bit);
            var pos = start_pos;
            for (out) |*dst| {
                dst.* = convertElem(WorkT, array_mod.bitGet(words, @intCast(pos)));
                pos += stride;
            }
        },
        .f16 => {
            const src = base.payloadConst(.f16);
            var pos = start_pos;
            for (out) |*dst| {
                dst.* = convertElem(WorkT, @as(f32, @floatCast(src[@intCast(pos)])));
                pos += stride;
            }
        },
        .bf16 => {
            const src = base.payloadConst(.bf16);
            var pos = start_pos;
            for (out) |*dst| {
                dst.* = convertElem(WorkT, heap_mod.bf16ToF32(src[@intCast(pos)]));
                pos += stride;
            }
        },
        .u8, .i8, .i16, .i32, .i64, .f32, .f64 => |dt_tag| switch (dt_tag) {
            inline .u8, .i8, .i16, .i32, .i64, .f32, .f64 => |dt| {
                const src = base.payloadConst(dt);
                var pos = start_pos;
                for (out) |*dst| {
                    dst.* = convertElem(WorkT, src[@intCast(pos)]);
                    pos += stride;
                }
            },
            else => unreachable,
        },
        else => unreachable,
    }
}

fn loadStridedND(comptime WorkT: type, view: *const StridedView, start: usize, out: []WorkT) void {
    switch (view.base.header.dtype) {
        .bit => {
            const words = view.base.payloadConst(.bit);
            for (out, 0..) |*dst, i| {
                dst.* = convertElem(WorkT, array_mod.bitGet(words, array_mod.stridedPhysicalIndex(view, start + i)));
            }
        },
        .f16 => {
            const src = view.base.payloadConst(.f16);
            for (out, 0..) |*dst, i| {
                dst.* = convertElem(WorkT, @as(f32, @floatCast(src[array_mod.stridedPhysicalIndex(view, start + i)])));
            }
        },
        .bf16 => {
            const src = view.base.payloadConst(.bf16);
            for (out, 0..) |*dst, i| {
                dst.* = convertElem(WorkT, heap_mod.bf16ToF32(src[array_mod.stridedPhysicalIndex(view, start + i)]));
            }
        },
        .u8, .i8, .i16, .i32, .i64, .f32, .f64 => |dt_tag| switch (dt_tag) {
            inline .u8, .i8, .i16, .i32, .i64, .f32, .f64 => |dt| {
                const src = view.base.payloadConst(dt);
                for (out, 0..) |*dst, i| {
                    dst.* = convertElem(WorkT, src[array_mod.stridedPhysicalIndex(view, start + i)]);
                }
            },
            else => unreachable,
        },
        else => unreachable,
    }
}

// ---------------------------------------------------------------------------
// Homogeneous SIMD Chunk Compute Kernels (with inline SIMD overflow checks)
// ---------------------------------------------------------------------------

// The i64 minimum is reserved for 0N. Never feed a null lane into an
// overflow check: 0N * 2, for example, is missing rather than overflow.
pub fn checkedInt(op: BinaryOp, a: i64, b: i64) KError!i64 {
    if (a == value_mod.int_null or b == value_mod.int_null) return value_mod.int_null;
    const r = switch (op) {
        .add => @addWithOverflow(a, b),
        .sub => @subWithOverflow(a, b),
        .mul => @mulWithOverflow(a, b),
        .min => return @min(a, b),
        .max => return @max(a, b),
        .div => unreachable,
    };
    if (r[1] != 0) return error.Domain;
    return r[0];
}

noinline fn hasNull(data: []const i64) bool {
    return std.mem.indexOfScalar(i64, data, value_mod.int_null) != null;
}

fn hasIntNull(h: *const ObjHeader) bool {
    if (h.dtype != .i64) return false;
    if (h.kind == .range_array) return @as(*const RangeArray, @fieldParentPtr("header", h)).hasIntNull();
    if (integerSpan(.i64, h)) |s| return hasNull(s);
    var buf: [chunk_len]i64 = undefined;
    const len = array_mod.arrayLen(h);
    var i: usize = 0;
    while (i < len) : (i += chunk_len) {
        const part = buf[0..@min(len - i, chunk_len)];
        loadChunk(i64, h, i, part);
        if (hasNull(part)) return true;
    }
    return false;
}

noinline fn nullableChunk(op: BinaryOp, a: []const i64, b: []const i64, dst: []i64) bool {
    for (dst, 0..) |*x, i| x.* = checkedInt(op, a[if (a.len == 1) 0 else i], b[if (b.len == 1) 0 else i]) catch return false;
    return true;
}

/// Runs `dst = a op b` for signed integer `T`. Returns `false` if any element overflows.
fn simdIntBinaryChecked(comptime T: type, comptime op: BinaryOp, a: []const T, b: []const T, dst: []T) bool {
    const n = dst.len;
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    var i: usize = 0;

    if (comptime op == .min or op == .max) {
        while (i + lanes <= n) : (i += lanes) {
            const va: Vec = a[i..][0..lanes].*;
            const vb: Vec = b[i..][0..lanes].*;
            dst[i..][0..lanes].* = if (op == .min) @min(va, vb) else @max(va, vb);
        }
        while (i < n) : (i += 1) {
            dst[i] = if (op == .min) @min(a[i], b[i]) else @max(a[i], b[i]);
        }
        return true;
    }

    // Two's-complement branchless SIMD overflow check for add/sub (1 horizontal reduce per chunk!)
    if (comptime op == .add or op == .sub) {
        var ov_acc: Vec = @splat(0);
        while (i + lanes <= n) : (i += lanes) {
            const va: Vec = a[i..][0..lanes].*;
            const vb: Vec = b[i..][0..lanes].*;
            const out_v = if (op == .add) va +% vb else va -% vb;
            const ov = if (op == .add)
                (out_v ^ va) & (out_v ^ vb)
            else
                (va ^ vb) & (out_v ^ va);
            ov_acc |= ov;
            dst[i..][0..lanes].* = out_v;
        }
        if (@reduce(.Min, ov_acc) < 0) return false;
        while (i < n) : (i += 1) {
            const res = if (op == .add) @addWithOverflow(a[i], b[i]) else @subWithOverflow(a[i], b[i]);
            if (res[1] != 0) return false;
            dst[i] = res[0];
        }
        return true;
    }

    // Widened SIMD multiply for i32 (exact in i64, zero LLVM u1-vector bugs)
    if (comptime op == .mul and T == i32) {
        const WVec = @Vector(lanes, i64);
        const lo: WVec = @splat(std.math.minInt(i32));
        const hi: WVec = @splat(std.math.maxInt(i32));
        while (i + lanes <= n) : (i += lanes) {
            const va: WVec = @intCast(@as(Vec, a[i..][0..lanes].*));
            const vb: WVec = @intCast(@as(Vec, b[i..][0..lanes].*));
            const prod = va * vb;
            if (@reduce(.Or, (prod < lo) | (prod > hi))) return false;
            const narrow: Vec = @intCast(prod);
            dst[i..][0..lanes].* = narrow;
        }
        while (i < n) : (i += 1) {
            const r = @mulWithOverflow(a[i], b[i]);
            if (r[1] != 0) return false;
            dst[i] = r[0];
        }
        return true;
    }

    // i64 * i64 scalar checked multiply
    while (i < n) : (i += 1) {
        const res = @mulWithOverflow(a[i], b[i]);
        if (res[1] != 0) return false;
        dst[i] = res[0];
    }
    return true;
}

// Zig min/max select the non-NaN operand. Kiwi treats NaN as missing.
pub fn floatExtreme(comptime minimum: bool, a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    const T = @TypeOf(a);
    const v = if (minimum) @min(a, b) else @max(a, b);
    if (@typeInfo(T) == .vector) {
        const F = @typeInfo(T).vector.child;
        return @select(F, a != a, a, @select(F, b != b, b, v));
    }
    return if (a != a or b != b) std.math.nan(T) else v;
}

pub fn reduceFloatExtreme(comptime minimum: bool, v: anytype) @typeInfo(@TypeOf(v)).vector.child {
    if (@reduce(.Or, v != v)) return std.math.nan(@typeInfo(@TypeOf(v)).vector.child);
    return @reduce(if (minimum) .Min else .Max, v);
}

fn simdFloatBinary(comptime T: type, comptime op: BinaryOp, a: []const T, b: []const T, dst: []T) void {
    const n = dst.len;
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    var i: usize = 0;
    while (i + lanes <= n) : (i += lanes) {
        const va: Vec = a[i..][0..lanes].*;
        const vb: Vec = b[i..][0..lanes].*;
        dst[i..][0..lanes].* = switch (op) {
            .add => va + vb,
            .sub => va - vb,
            .mul => va * vb,
            .div => va / vb,
            .min => floatExtreme(true, va, vb),
            .max => floatExtreme(false, va, vb),
        };
    }
    while (i < n) : (i += 1) {
        dst[i] = switch (op) {
            .add => a[i] + b[i],
            .sub => a[i] - b[i],
            .mul => a[i] * b[i],
            .div => a[i] / b[i],
            .min => floatExtreme(true, a[i], b[i]),
            .max => floatExtreme(false, a[i], b[i]),
        };
    }
}

// Use full-width masks on AVX-512 without changing reduction order.
inline fn compareLanes(comptime T: type) usize {
    if (comptime builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx512f) and
        std.Target.x86.featureSetHas(builtin.cpu.features, .avx512bw)) return 64 / @sizeOf(T);
    return simdLanes(T);
}

/// Packs `count <= 64` comparison results into a single `u64` bitmask word using Zig `@Vector`.
pub fn simdCompareWord(comptime T: type, comptime op: CompareOp, a: []const T, b: []const T) u64 {
    std.debug.assert(a.len == b.len and a.len <= 64);
    const n = a.len;
    const lanes = compareLanes(T);
    const Vec = @Vector(lanes, T);
    const MaskInt = @Int(.unsigned, lanes);

    var word: u64 = 0;
    var i: usize = 0;
    while (i + lanes <= n) : (i += lanes) {
        const va: Vec = a[i..][0..lanes].*;
        const vb: Vec = b[i..][0..lanes].*;
        const cmp = switch (op) {
            .less => va < vb,
            .more => va > vb,
            .equal => va == vb,
        };
        const bits: MaskInt = @bitCast(cmp);
        word |= @as(u64, bits) << @intCast(i);
    }
    while (i < n) : (i += 1) {
        const hit = switch (op) {
            .less => a[i] < b[i],
            .more => a[i] > b[i],
            .equal => a[i] == b[i],
        };
        if (hit) word |= @as(u64, 1) << @intCast(i);
    }
    return word;
}

// ---------------------------------------------------------------------------
// Public Binary Array Operations
// ---------------------------------------------------------------------------

/// Elementwise binary numeric operation `left op right`.
/// Preserves shape (must match), uses zero-copy SIMD when homogeneous contiguous,
/// chunked L1 loader otherwise, and inline SIMD overflow promotion for narrow ints.
pub fn binaryArrays(heap: *Heap, op: BinaryOp, left_hdr: *const ObjHeader, right_hdr: *const ObjHeader) KError!Value {
    return binaryArraysReuse(heap, null, op, left_hdr, right_hdr, null);
}

pub fn binaryArraysReuse(
    heap: *Heap,
    pool: ?*MorselPool,
    op: BinaryOp,
    left_hdr: *const ObjHeader,
    right_hdr: *const ObjHeader,
    reuse: ?*DenseHeader,
) KError!Value {
    var l_scratch: [1]usize = undefined;
    var r_scratch: [1]usize = undefined;
    const l_dims = array_mod.arrayDims(left_hdr, &l_scratch);
    const r_dims = array_mod.arrayDims(right_hdr, &r_scratch);
    if (!std.mem.eql(usize, l_dims, r_dims)) return error.Length;

    const len = array_mod.arrayLen(left_hdr);
    const target_dt = try commonNumericDType(left_hdr.dtype, right_hdr.dtype, op);

    // Packed 64-bit word fast path for bit & bit / bit | bit
    if (target_dt == .bit) {
        const out = if (reuse != null and reuse.?.header.dtype == .bit and reuse.?.len == len) blk: {
            heap.retainHeader(&reuse.?.header);
            break :blk reuse.?;
        } else try heap.allocDense(.bit, len, if (l_dims.len >= 2) l_dims else null);
        errdefer heap.releaseHeader(&out.header);
        const dst_words = out.payloadMut(.bit);
        if (array_mod.contiguousSlice(.bit, left_hdr)) |lw| {
            if (array_mod.contiguousSlice(.bit, right_hdr)) |rw| {
                if ((comptime morsel_mod.supported) and pool != null and dst_words.len >= 16_384) {
                    const Ctx = struct { op: BinaryOp, lw: []const u64, rw: []const u64, dw: []u64 };
                    const worker = struct {
                        fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                            if (c.op == .min) {
                                for (c.dw[r.start..r.end], c.lw[r.start..r.end], c.rw[r.start..r.end]) |*d, a, b| d.* = a & b;
                            } else {
                                for (c.dw[r.start..r.end], c.lw[r.start..r.end], c.rw[r.start..r.end]) |*d, a, b| d.* = a | b;
                            }
                        }
                    }.run;
                    _ = pool.?.run(dst_words.len, 8192, 8, Ctx{ .op = op, .lw = lw, .rw = rw, .dw = dst_words }, worker);
                } else {
                    for (dst_words, lw, rw) |*d, a, b| {
                        d.* = if (op == .min) (a & b) else (a | b);
                    }
                }
                array_mod.clearUnusedBitTail(dst_words, len);
                return Value.obj(&out.header);
            }
        }
        var a_buf: [64]i8 = undefined;
        var b_buf: [64]i8 = undefined;
        var base: usize = 0;
        var w_idx: usize = 0;
        while (base < len) : ({
            base += 64;
            w_idx += 1;
        }) {
            const count = @min(@as(usize, 64), len - base);
            loadChunk(i8, left_hdr, base, a_buf[0..count]);
            loadChunk(i8, right_hdr, base, b_buf[0..count]);
            var w: u64 = 0;
            for (0..count) |k| {
                const hit = if (op == .min) (a_buf[k] != 0 and b_buf[k] != 0) else (a_buf[k] != 0 or b_buf[k] != 0);
                if (hit) w |= @as(u64, 1) << @intCast(k);
            }
            dst_words[w_idx] = w;
        }
        return Value.obj(&out.header);
    }

    if (target_dt.isFloat()) {
        return switch (target_dt) {
            inline .f32, .f64 => |dt| binaryFloatImpl(heap, pool, dt, op, left_hdr, right_hdr, len, l_dims, reuse),
            else => unreachable,
        };
    }

    return binaryIntWithPromotion(heap, target_dt, op, left_hdr, right_hdr, len, l_dims, null, 0, reuse);
}

pub noinline fn simdFloatBinaryDispatch(comptime T: type, op: BinaryOp, a: []const T, b: []const T, dst: []T) void {
    switch (op) {
        inline else => |cop| simdFloatBinary(T, cop, a, b, dst),
    }
}

fn binaryFloatImpl(
    heap: *Heap,
    pool: ?*MorselPool,
    comptime dt: DType,
    op: BinaryOp,
    left_hdr: *const ObjHeader,
    right_hdr: *const ObjHeader,
    len: usize,
    dims: []const usize,
    reuse: ?*DenseHeader,
) KError!Value {
    const T = dt.ElemType();
    const out = if (reuse != null and reuse.?.header.dtype == dt and reuse.?.len == len) blk: {
        heap.retainHeader(&reuse.?.header);
        break :blk reuse.?;
    } else try heap.allocDense(dt, len, if (dims.len >= 2) dims else null);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(dt);

    // Direct zero-copy contiguous SIMD fast path (+ MorselPool fan-out for >= 128k elements)
    if (array_mod.contiguousSlice(dt, left_hdr)) |ls| {
        if (array_mod.contiguousSlice(dt, right_hdr)) |rs| {
            if (if (comptime morsel_mod.supported) pool else null) |p| {
                if (len >= parallel_min_len) {
                    const Ctx = struct { op: BinaryOp, a: []const T, b: []const T, d: []T };
                    const worker = struct {
                        fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                            simdFloatBinaryDispatch(T, ctx.op, ctx.a[r.start..r.end], ctx.b[r.start..r.end], ctx.d[r.start..r.end]);
                        }
                    }.run;
                    _ = p.run(len, morsel_mod.default_grain, 8, Ctx{ .op = op, .a = ls, .b = rs, .d = dst }, worker);
                    return Value.obj(&out.header);
                }
            }
            simdFloatBinaryDispatch(T, op, ls, rs, dst);
            return Value.obj(&out.header);
        }
    }

    // Unified chunked L1 path for mixed-width / strided / reversed / range
    var a_buf: [chunk_len]T = undefined;
    var b_buf: [chunk_len]T = undefined;
    var i: usize = 0;
    while (i < len) : (i += chunk_len) {
        const count = @min(chunk_len, len - i);
        loadChunk(T, left_hdr, i, a_buf[0..count]);
        loadChunk(T, right_hdr, i, b_buf[0..count]);
        simdFloatBinaryDispatch(T, op, a_buf[0..count], b_buf[0..count], dst[i .. i + count]);
    }
    return Value.obj(&out.header);
}

/// Computes `left op right` starting in `dt`. If any SIMD chunk overflows, promotes
/// the already-computed prefix `0..i` once into the next wider signed integer `DType`
/// and resumes from `i` — zero pre-scans and zero wasted prefix work.
noinline fn binaryIntWithPromotion(
    heap: *Heap,
    dt: DType,
    op: BinaryOp,
    left_hdr: *const ObjHeader,
    right_hdr: *const ObjHeader,
    len: usize,
    dims: []const usize,
    prefix_dense: ?*DenseHeader,
    resume_at: usize,
    reuse: ?*DenseHeader,
) KError!Value {
    return switch (dt) {
        inline .i8, .i16, .i32, .i64 => |comptime_dt| blk: {
            const T = comptime_dt.ElemType();
            const is_in_place = prefix_dense == null and reuse != null and reuse.?.header.dtype == comptime_dt and reuse.?.len == len;
            const out = if (is_in_place) b: {
                heap.retainHeader(&reuse.?.header);
                break :b reuse.?;
            } else try heap.allocDense(comptime_dt, len, if (dims.len >= 2) dims else null);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(comptime_dt);

            // Widen previously computed prefix if promoted from a narrower type.
            if (prefix_dense) |prev| {
                widenPrefixInto(T, prev, dst[0..resume_at]);
            }

            // Direct zero-copy contiguous SIMD fast path
            const fast_left = array_mod.contiguousSlice(comptime_dt, left_hdr);
            const fast_right = array_mod.contiguousSlice(comptime_dt, right_hdr);
            var a_buf: [chunk_len]T = undefined;
            var b_buf: [chunk_len]T = undefined;
            var tmp_out: [chunk_len]T = undefined;
            const stage_chunk = is_in_place and comptime_dt != .i64 and (op == .add or op == .sub or op == .mul);

            var i: usize = resume_at;
            while (i < len) : (i += chunk_len) {
                const count = @min(chunk_len, len - i);
                const a_slice = if (fast_left) |ls| ls[i .. i + count] else b: {
                    loadChunk(T, left_hdr, i, a_buf[0..count]);
                    break :b a_buf[0..count];
                };
                const b_slice = if (fast_right) |rs| rs[i .. i + count] else b: {
                    loadChunk(T, right_hdr, i, b_buf[0..count]);
                    break :b b_buf[0..count];
                };
                const target_slice = if (stage_chunk) tmp_out[0..count] else dst[i .. i + count];
                const ok_chunk = if (T == i64 and (hasNull(a_slice) or hasNull(b_slice)))
                    nullableChunk(op, a_slice, b_slice, target_slice)
                else switch (op) {
                    .div => unreachable,
                    inline .add, .sub, .mul, .min, .max => |cop| simdIntBinaryChecked(T, cop, a_slice, b_slice, target_slice),
                };
                if (!ok_chunk) {
                    const wider = nextWiderIntDType(comptime_dt) orelse return error.Domain;
                    // Promote `out[0..i]` into `wider` and continue from `i` (untouched source at `i..`).
                    const promoted = try binaryIntWithPromotion(heap, wider, op, left_hdr, right_hdr, len, dims, out, i, null);
                    heap.releaseHeader(&out.header);
                    break :blk promoted;
                }
                if (stage_chunk) @memcpy(dst[i .. i + count], tmp_out[0..count]);
            }
            break :blk Value.obj(&out.header);
        },
        else => unreachable,
    };
}

fn widenPrefixInto(comptime OutT: type, prev: *const DenseHeader, dst: []OutT) void {
    switch (prev.header.dtype) {
        .i8 => for (dst, prev.payloadConst(.i8)[0..dst.len]) |*d, s| {
            d.* = @intCast(s);
        },
        .i16 => for (dst, prev.payloadConst(.i16)[0..dst.len]) |*d, s| {
            d.* = @intCast(s);
        },
        .i32 => for (dst, prev.payloadConst(.i32)[0..dst.len]) |*d, s| {
            d.* = @intCast(s);
        },
        else => unreachable,
    }
}

// ---------------------------------------------------------------------------
// Public Comparisons (`<`, `>`, `=` -> packed `.bit`)
// ---------------------------------------------------------------------------

pub fn compareArrays(heap: *Heap, op: CompareOp, left_hdr: *const ObjHeader, right_hdr: *const ObjHeader) KError!Value {
    return compareArraysWithPool(heap, null, op, left_hdr, right_hdr);
}

pub fn compareArraysWithPool(heap: *Heap, pool: ?*MorselPool, op: CompareOp, left_hdr: *const ObjHeader, right_hdr: *const ObjHeader) KError!Value {
    var l_scratch: [1]usize = undefined;
    var r_scratch: [1]usize = undefined;
    const l_dims = array_mod.arrayDims(left_hdr, &l_scratch);
    const r_dims = array_mod.arrayDims(right_hdr, &r_scratch);
    if (!std.mem.eql(usize, l_dims, r_dims)) return error.Length;

    const len = array_mod.arrayLen(left_hdr);
    const cmp_dt = try commonCompareDType(left_hdr.dtype, right_hdr.dtype);
    const out = try heap.allocDense(.bit, len, if (l_dims.len >= 2) l_dims else null);
    errdefer heap.releaseHeader(&out.header);
    const dst_words = out.payloadMut(.bit);

    if (cmp_dt == .bit) {
        if (array_mod.contiguousSlice(.bit, left_hdr)) |lw| {
            if (array_mod.contiguousSlice(.bit, right_hdr)) |rw| {
                for (dst_words, lw, rw) |*d, a, b| {
                    d.* = switch (op) {
                        .less => (~a) & b,
                        .more => a & (~b),
                        .equal => ~(a ^ b),
                    };
                }
                array_mod.clearUnusedBitTail(dst_words, len);
                return Value.obj(&out.header);
            }
        }
    }

    // Parallel contiguous fast path for `.f64`, `.f32`, `.i64`, `.i32`
    switch (cmp_dt) {
        inline .f64, .f32, .i64, .i32 => |dt| {
            const T = dt.ElemType();
            if (array_mod.contiguousSlice(dt, left_hdr)) |ls| {
                if (array_mod.contiguousSlice(dt, right_hdr)) |rs| {
                    if (comptime (morsel_mod.supported and (dt == .i32 or dt == .i64 or dt == .f32 or dt == .f64))) {
                        if (pool != null and len >= parallel_min_len) {
                            const Ctx = struct { op: CompareOp, a: []const T, b: []const T, dw: []u64, n: usize };
                            const worker = struct {
                                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                    compareWordRange(T, c.op, c.a, c.b, c.dw, r.start, r.end, c.n);
                                }
                            }.run;
                            _ = pool.?.run(dst_words.len, 2048, 8, Ctx{ .op = op, .a = ls, .b = rs, .dw = dst_words, .n = len }, worker);
                            return Value.obj(&out.header);
                        }
                    }
                    compareWordRange(T, op, ls, rs, dst_words, 0, dst_words.len, len);
                    return Value.obj(&out.header);
                }
            }
        },
        else => {},
    }

    // Compact mixed-width / strided fallback (only 2 chunked types `f64` and `i64` instead of 6!)
    if (cmp_dt.isFloat()) {
        var a_buf: [64]f64 = undefined;
        var b_buf: [64]f64 = undefined;
        for (0..dst_words.len) |wi| {
            const base = wi << 6;
            const cnt = @min(@as(usize, 64), len - base);
            loadChunk(f64, left_hdr, base, a_buf[0..cnt]);
            loadChunk(f64, right_hdr, base, b_buf[0..cnt]);
            dst_words[wi] = switch (op) {
                inline else => |cop| simdCompareWord(f64, cop, a_buf[0..cnt], b_buf[0..cnt]),
            };
        }
    } else {
        var a_buf: [64]i64 = undefined;
        var b_buf: [64]i64 = undefined;
        for (0..dst_words.len) |wi| {
            const base = wi << 6;
            const cnt = @min(@as(usize, 64), len - base);
            loadChunk(i64, left_hdr, base, a_buf[0..cnt]);
            loadChunk(i64, right_hdr, base, b_buf[0..cnt]);
            dst_words[wi] = switch (op) {
                inline else => |cop| simdCompareWord(i64, cop, a_buf[0..cnt], b_buf[0..cnt]),
            };
        }
    }
    return Value.obj(&out.header);
}

// ---------------------------------------------------------------------------
// Scalar-Array & Array-Scalar Binary Arithmetic and Comparisons
// ---------------------------------------------------------------------------

fn simdIntBinaryScalarChecked(
    comptime T: type,
    comptime op: BinaryOp,
    a: []const T,
    sc: T,
    scalar_on_left: bool,
    dst: []T,
) bool {
    const n = dst.len;
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    const vsc: Vec = @splat(sc);
    var i: usize = 0;

    if (comptime op == .min or op == .max) {
        while (i + lanes <= n) : (i += lanes) {
            const va: Vec = a[i..][0..lanes].*;
            dst[i..][0..lanes].* = if (op == .min) @min(va, vsc) else @max(va, vsc);
        }
        while (i < n) : (i += 1) {
            dst[i] = if (op == .min) @min(a[i], sc) else @max(a[i], sc);
        }
        return true;
    }

    if (comptime op == .add or op == .sub) {
        var ov_acc: Vec = @splat(0);
        while (i + lanes <= n) : (i += lanes) {
            const va: Vec = a[i..][0..lanes].*;
            const lhs = if (scalar_on_left) vsc else va;
            const rhs = if (scalar_on_left) va else vsc;
            const out_v = if (op == .add) lhs +% rhs else lhs -% rhs;
            const ov = if (op == .add)
                (out_v ^ lhs) & (out_v ^ rhs)
            else
                (lhs ^ rhs) & (out_v ^ lhs);
            ov_acc |= ov;
            dst[i..][0..lanes].* = out_v;
        }
        if (@reduce(.Min, ov_acc) < 0) return false;
        while (i < n) : (i += 1) {
            const lhs = if (scalar_on_left) sc else a[i];
            const rhs = if (scalar_on_left) a[i] else sc;
            const res = if (op == .add) @addWithOverflow(lhs, rhs) else @subWithOverflow(lhs, rhs);
            if (res[1] != 0) return false;
            dst[i] = res[0];
        }
        return true;
    }

    if (comptime op == .mul and T == i32) {
        // A fixed multiplier is monotone in either direction. Testing both
        // endpoints proves the whole chunk fits, including negative scales.
        // The caller discards failed chunks and stages aliased writes.
        var low: Vec = @splat(0);
        var high: Vec = @splat(0);
        while (i + lanes <= n) : (i += lanes) {
            const va: Vec = a[i..][0..lanes].*;
            low = @min(low, va);
            high = @max(high, va);
            dst[i..][0..lanes].* = va *% vsc;
        }
        if (@mulWithOverflow(@reduce(.Min, low), sc)[1] != 0 or
            @mulWithOverflow(@reduce(.Max, high), sc)[1] != 0) return false;
        while (i < n) : (i += 1) {
            const r = @mulWithOverflow(a[i], sc);
            if (r[1] != 0) return false;
            dst[i] = r[0];
        }
        return true;
    }

    while (i < n) : (i += 1) {
        const res = @mulWithOverflow(a[i], sc);
        if (res[1] != 0) return false;
        dst[i] = res[0];
    }
    return true;
}

pub noinline fn simdFloatBinaryScalarDispatch(
    comptime T: type,
    op: BinaryOp,
    a: []const T,
    sc: T,
    scalar_on_left: bool,
    dst: []T,
) void {
    switch (op) {
        inline else => |cop| simdFloatBinaryScalar(T, cop, a, sc, scalar_on_left, dst),
    }
}

fn simdFloatBinaryScalar(
    comptime T: type,
    comptime op: BinaryOp,
    a: []const T,
    sc: T,
    scalar_on_left: bool,
    dst: []T,
) void {
    const n = dst.len;
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    const vsc: Vec = @splat(sc);
    var i: usize = 0;
    while (i + lanes <= n) : (i += lanes) {
        const va: Vec = a[i..][0..lanes].*;
        const lhs = if (scalar_on_left) vsc else va;
        const rhs = if (scalar_on_left) va else vsc;
        dst[i..][0..lanes].* = switch (op) {
            .add => lhs + rhs,
            .sub => lhs - rhs,
            .mul => lhs * rhs,
            .div => lhs / rhs,
            .min => floatExtreme(true, lhs, rhs),
            .max => floatExtreme(false, lhs, rhs),
        };
    }
    while (i < n) : (i += 1) {
        const lhs = if (scalar_on_left) sc else a[i];
        const rhs = if (scalar_on_left) a[i] else sc;
        dst[i] = switch (op) {
            .add => lhs + rhs,
            .sub => lhs - rhs,
            .mul => lhs * rhs,
            .div => lhs / rhs,
            .min => floatExtreme(true, lhs, rhs),
            .max => floatExtreme(false, lhs, rhs),
        };
    }
}

pub fn simdCompareScalarWord(comptime T: type, comptime op: CompareOp, a: []const T, sc: T) u64 {
    std.debug.assert(a.len <= 64);
    const n = a.len;
    // Pack a full 16 comparison bits per iteration on ARM64.
    const lanes = if (builtin.cpu.arch == .aarch64) @max(16, simdLanes(T)) else compareLanes(T);
    const Vec = @Vector(lanes, T);
    const vsc: Vec = @splat(sc);
    const MaskInt = @Int(.unsigned, lanes);

    var word: u64 = 0;
    var i: usize = 0;
    while (i + lanes <= n) : (i += lanes) {
        const va: Vec = a[i..][0..lanes].*;
        const cmp = switch (op) {
            .less => va < vsc,
            .more => va > vsc,
            .equal => va == vsc,
        };
        const bits: MaskInt = @bitCast(cmp);
        word |= @as(u64, bits) << @intCast(i);
    }
    while (i < n) : (i += 1) {
        const hit = switch (op) {
            .less => a[i] < sc,
            .more => a[i] > sc,
            .equal => a[i] == sc,
        };
        if (hit) word |= @as(u64, 1) << @intCast(i);
    }
    return word;
}

pub fn binaryArrayScalar(
    heap: *Heap,
    op: BinaryOp,
    arr_hdr: *const ObjHeader,
    scalar: Value,
    scalar_on_left: bool,
) KError!Value {
    return binaryArrayScalarReuse(heap, op, arr_hdr, scalar, scalar_on_left, null);
}

pub inline fn binaryArrayScalarReuse(
    heap: *Heap,
    op: BinaryOp,
    arr_hdr: *const ObjHeader,
    scalar: Value,
    scalar_on_left: bool,
    reuse: ?*DenseHeader,
) KError!Value {
    return binaryArrayScalarWithPool(heap, null, op, arr_hdr, scalar, scalar_on_left, reuse);
}

pub noinline fn binaryArrayScalarWithPool(
    heap: *Heap,
    _: ?*MorselPool,
    op: BinaryOp,
    arr_hdr: *const ObjHeader,
    scalar: Value,
    scalar_on_left: bool,
    reuse: ?*DenseHeader,
) KError!Value {
    const sc_dt = try scalarNumericDType(scalar);
    const keep_f32_scalar = (arr_hdr.dtype == .f32 or arr_hdr.dtype.isHalfFloat()) and scalar.isFloat() and blk: {
        const f = scalar.asFloat();
        break :blk !std.math.isFinite(f) or @abs(f) <= std.math.floatMax(f32);
    };
    const work_dt = if (keep_f32_scalar) .f32 else try commonNumericDType(arr_hdr.dtype, sc_dt, op);

    var scratch: [1]usize = undefined;
    const dims = array_mod.arrayDims(arr_hdr, &scratch);
    const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;
    const len = array_mod.arrayLen(arr_hdr);

    if (work_dt == .bit) {
        const out = try heap.allocDense(.bit, len, out_dims);
        errdefer heap.releaseHeader(&out.header);
        const dst_words = out.payloadMut(.bit);
        const sbit = scalar.asBool();
        if ((op == .min and !sbit) or (op == .max and sbit)) {
            @memset(dst_words, if (sbit) std.math.maxInt(u64) else 0);
            array_mod.clearUnusedBitTail(dst_words, len);
            return Value.obj(&out.header);
        }
        if (array_mod.contiguousSlice(.bit, arr_hdr)) |src_words| {
            @memcpy(dst_words, src_words);
            array_mod.clearUnusedBitTail(dst_words, len);
            return Value.obj(&out.header);
        }
        var buf: [chunk_len]i8 = undefined;
        @memset(dst_words, 0);
        var i: usize = 0;
        while (i < len) : (i += chunk_len) {
            const count = @min(chunk_len, len - i);
            loadChunk(i8, arr_hdr, i, buf[0..count]);
            for (0..count) |j| {
                const a_b = buf[j] != 0;
                const r = if (op == .min) (a_b and sbit) else (a_b or sbit);
                if (r) array_mod.bitSet(dst_words, i + j, true);
            }
        }
        return Value.obj(&out.header);
    }

    if (work_dt.isFloat()) {
        return switch (work_dt) {
            inline .f32, .f64 => |dt| blk: {
                const T = dt.ElemType();
                const sc = scalarAs(T, scalar);
                const out = if (reuse != null and reuse.?.header.dtype == dt and reuse.?.len == len) b: {
                    heap.retainHeader(&reuse.?.header);
                    break :b reuse.?;
                } else try heap.allocDense(dt, len, out_dims);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(dt);
                if (array_mod.contiguousSlice(dt, arr_hdr)) |src| {
                    simdFloatBinaryScalarDispatch(T, op, src, sc, scalar_on_left, dst);
                } else {
                    var buf: [chunk_len]T = undefined;
                    var i: usize = 0;
                    while (i < len) : (i += chunk_len) {
                        const count = @min(chunk_len, len - i);
                        loadChunk(T, arr_hdr, i, buf[0..count]);
                        simdFloatBinaryScalarDispatch(T, op, buf[0..count], sc, scalar_on_left, dst[i .. i + count]);
                    }
                }
                break :blk Value.obj(&out.header);
            },
            else => unreachable,
        };
    }

    return binaryIntScalarWithPromotion(heap, work_dt, op, arr_hdr, scalar, scalar_on_left, len, out_dims, null, 0, reuse);
}

noinline fn binaryIntScalarWithPromotion(
    heap: *Heap,
    dt: DType,
    op: BinaryOp,
    arr_hdr: *const ObjHeader,
    scalar: Value,
    scalar_on_left: bool,
    len: usize,
    dims: ?[]const usize,
    prev: ?*const DenseHeader,
    resume_at: usize,
    reuse: ?*DenseHeader,
) KError!Value {
    return switch (dt) {
        inline .i8, .i16, .i32, .i64 => |comptime_dt| blk: {
            const T = comptime_dt.ElemType();
            const sc = scalarAs(T, scalar);
            const is_in_place = prev == null and reuse != null and reuse.?.header.dtype == comptime_dt and reuse.?.len == len;
            const out = if (is_in_place) b: {
                heap.retainHeader(&reuse.?.header);
                break :b reuse.?;
            } else try heap.allocDense(comptime_dt, len, dims);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(comptime_dt);

            if (prev) |p| {
                widenPrefixInto(T, p, dst[0..resume_at]);
            }

            const fast_arr = array_mod.contiguousSlice(comptime_dt, arr_hdr);
            var a_buf: [chunk_len]T = undefined;
            var tmp_out: [chunk_len]T = undefined;
            const stage_chunk = is_in_place and comptime_dt != .i64 and (op == .add or op == .sub or op == .mul);

            var i: usize = resume_at;
            while (i < len) : (i += chunk_len) {
                const count = @min(chunk_len, len - i);
                const a_slice = if (fast_arr) |s| s[i .. i + count] else b: {
                    loadChunk(T, arr_hdr, i, a_buf[0..count]);
                    break :b a_buf[0..count];
                };
                const target_slice = if (stage_chunk) tmp_out[0..count] else dst[i .. i + count];
                const ok_chunk = if (T == i64 and (sc == value_mod.int_null or hasNull(a_slice))) blk_null: {
                    break :blk_null if (scalar_on_left) nullableChunk(op, &.{sc}, a_slice, target_slice) else nullableChunk(op, a_slice, &.{sc}, target_slice);
                } else switch (op) {
                    .div => unreachable,
                    inline .add, .sub, .mul, .min, .max => |cop| simdIntBinaryScalarChecked(T, cop, a_slice, sc, scalar_on_left, target_slice),
                };
                if (!ok_chunk) {
                    const wider = nextWiderIntDType(comptime_dt) orelse return error.Domain;
                    const promoted = try binaryIntScalarWithPromotion(heap, wider, op, arr_hdr, scalar, scalar_on_left, len, dims, out, i, null);
                    heap.releaseHeader(&out.header);
                    break :blk promoted;
                }
                if (stage_chunk) @memcpy(dst[i .. i + count], tmp_out[0..count]);
            }
            break :blk Value.obj(&out.header);
        },
        else => unreachable,
    };
}

noinline fn compareWordRange(
    comptime T: type,
    op: CompareOp,
    a: []const T,
    b: []const T,
    dst_words: []u64,
    w_start: usize,
    w_end: usize,
    total_len: usize,
) void {
    var wi = w_start;
    while (wi < w_end) : (wi += 1) {
        const base = wi << 6;
        const cnt = @min(@as(usize, 64), total_len - base);
        dst_words[wi] = switch (op) {
            inline else => |cop| simdCompareWord(T, cop, a[base .. base + cnt], b[base .. base + cnt]),
        };
    }
}

noinline fn compareScalarWordRange(
    comptime T: type,
    op: CompareOp,
    src: []const T,
    sc: T,
    dst_words: []u64,
    w_start: usize,
    w_end: usize,
    total_len: usize,
) void {
    var wi = w_start;
    while (wi < w_end) : (wi += 1) {
        const b = wi << 6;
        const cnt = @min(@as(usize, 64), total_len - b);
        dst_words[wi] = switch (op) {
            inline else => |cop| simdCompareScalarWord(T, cop, src[b .. b + cnt], sc),
        };
    }
}

pub noinline fn compareArrayScalar(
    heap: *Heap,
    pool: ?*MorselPool,
    in_op: CompareOp,
    arr_hdr: *const ObjHeader,
    scalar: Value,
    scalar_on_left: bool,
) KError!Value {
    const op: CompareOp = if (scalar_on_left) switch (in_op) {
        .less => .more,
        .more => .less,
        .equal => .equal,
    } else in_op;

    var scratch: [1]usize = undefined;
    const dims = array_mod.arrayDims(arr_hdr, &scratch);
    const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;
    const len = array_mod.arrayLen(arr_hdr);

    // Character / u8 string comparison fast path
    if (arr_hdr.dtype == .u8 and scalar.isChar()) {
        const out = try heap.allocDense(.bit, len, out_dims);
        errdefer heap.releaseHeader(&out.header);
        const dst_words = out.payloadMut(.bit);
        const sc: u8 = scalar.asChar();
        const fast_arr = array_mod.contiguousSlice(.u8, arr_hdr);
        var buf: [64]u8 = undefined;
        var base: usize = 0;
        var w_idx: usize = 0;
        while (base < len) : ({
            base += 64;
            w_idx += 1;
        }) {
            const count = @min(@as(usize, 64), len - base);
            const slice = if (fast_arr) |s| s[base .. base + count] else b: {
                loadChunk(u8, arr_hdr, base, buf[0..count]);
                break :b buf[0..count];
            };
            dst_words[w_idx] = switch (op) {
                inline else => |cop| simdCompareScalarWord(u8, cop, slice, sc),
            };
        }
        return Value.obj(&out.header);
    }

    const sc_dt = try scalarNumericDType(scalar);
    const cmp_dt = try commonCompareDType(arr_hdr.dtype, sc_dt);
    const out = try heap.allocDense(.bit, len, out_dims);
    errdefer heap.releaseHeader(&out.header);
    const dst_words = out.payloadMut(.bit);

    if (cmp_dt == .bit) {
        if (array_mod.contiguousSlice(.bit, arr_hdr)) |src_words| {
            const sbit = scalar.asBool();
            for (dst_words, src_words) |*d, a| {
                d.* = switch (op) {
                    .less => if (sbit) ~a else 0,
                    .more => if (sbit) 0 else a,
                    .equal => if (sbit) a else ~a,
                };
            }
            array_mod.clearUnusedBitTail(dst_words, len);
            return Value.obj(&out.header);
        }
    }

    const work_dt: DType = if (cmp_dt == .bit) .i8 else cmp_dt;
    switch (work_dt) {
        inline .i8, .i16, .i32, .i64, .f32, .f64 => |dt| {
            const T = dt.ElemType();
            const sc = scalarAs(T, scalar);
            if (array_mod.contiguousSlice(dt, arr_hdr)) |s| {
                if (comptime (morsel_mod.supported and (dt == .i32 or dt == .i64 or dt == .f32 or dt == .f64))) {
                    if (pool) |p| {
                        // Scalar comparisons do little work per byte. Amortize
                        // dispatch over at least 1.5 MiB of contiguous input.
                        if (len >= (1536 * 1024) / @sizeOf(T)) {
                            const Ctx = struct { op: CompareOp, src: []const T, sc: T, dst: []u64, total_len: usize };
                            const worker = struct {
                                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                                    compareScalarWordRange(T, ctx.op, ctx.src, ctx.sc, ctx.dst, r.start, r.end, ctx.total_len);
                                }
                            }.run;
                            _ = p.run(dst_words.len, 1024, 8, Ctx{ .op = op, .src = s, .sc = sc, .dst = dst_words, .total_len = len }, worker);
                            return Value.obj(&out.header);
                        }
                    }
                }
                compareScalarWordRange(T, op, s, sc, dst_words, 0, dst_words.len, len);
                return Value.obj(&out.header);
            }
        },
        else => unreachable,
    }
    if (work_dt.isFloat()) {
        const sc = scalarAs(f64, scalar);
        var buf: [64]f64 = undefined;
        for (0..dst_words.len) |wi| {
            const base = wi << 6;
            const cnt = @min(@as(usize, 64), len - base);
            loadChunk(f64, arr_hdr, base, buf[0..cnt]);
            compareScalarWordRange(f64, op, buf[0..cnt], sc, dst_words[wi .. wi + 1], 0, 1, cnt);
        }
    } else {
        const sc = scalarAs(i64, scalar);
        var buf: [64]i64 = undefined;
        for (0..dst_words.len) |wi| {
            const base = wi << 6;
            const cnt = @min(@as(usize, 64), len - base);
            loadChunk(i64, arr_hdr, base, buf[0..cnt]);
            compareScalarWordRange(i64, op, buf[0..cnt], sc, dst_words[wi .. wi + 1], 0, 1, cnt);
        }
    }
    return Value.obj(&out.header);
}

// ---------------------------------------------------------------------------
// Prefix Scans (`+\`, `&\`, `|\`) — word-level bit & inline overflow promotion
// ---------------------------------------------------------------------------

pub fn scanFlat(heap: *Heap, comptime op: ScanOp, hdr: *const ObjHeader) KError!Value {
    return scanFlatWithPool(heap, null, op, hdr);
}

pub noinline fn scanFlatWithPool(heap: *Heap, pool: ?*MorselPool, comptime op: ScanOp, hdr: *const ObjHeader) KError!Value {
    if (!hdr.dtype.isNumeric()) return error.Type;
    var scratch: [1]usize = undefined;
    const dims = array_mod.arrayDims(hdr, &scratch);
    const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;
    const len = array_mod.arrayLen(hdr);

    // Scan opcodes and derived scans must agree. Once a null enters an
    // integer prefix, subsequent prefixes remain null, including across chunks.
    if (hasIntNull(hdr)) {
        const d = try heap.allocDense(.i64, len, out_dims);
        errdefer heap.releaseHeader(&d.header);
        const dst = d.payloadMut(.i64);
        loadChunk(i64, hdr, 0, dst);
        const bin: BinaryOp = switch (op) {
            .add => .add,
            .min => .min,
            .max => .max,
        };
        for (1..len) |i| dst[i] = try checkedInt(bin, dst[i - 1], dst[i]);
        return Value.obj(&d.header);
    }

    // Packed `.bit` word-level prefix-AND (`.min`) and prefix-OR (`.max`)
    if (hdr.dtype == .bit and (op == .min or op == .max)) {
        const out = try heap.allocDense(.bit, len, out_dims);
        errdefer heap.releaseHeader(&out.header);
        const dst_words = out.payloadMut(.bit);
        if (len == 0) return Value.obj(&out.header);

        if (array_mod.contiguousSlice(.bit, hdr)) |src_words| {
            if (op == .min) {
                var seen_zero = false;
                for (dst_words, src_words) |*d, w| {
                    if (seen_zero) {
                        d.* = 0;
                    } else if (w == std.math.maxInt(u64)) {
                        d.* = std.math.maxInt(u64);
                    } else {
                        const first_zero: u6 = @intCast(@ctz(~w));
                        d.* = (@as(u64, 1) << first_zero) - 1;
                        seen_zero = true;
                    }
                }
            } else {
                var seen_one = false;
                for (dst_words, src_words) |*d, w| {
                    if (seen_one) {
                        d.* = std.math.maxInt(u64);
                    } else if (w == 0) {
                        d.* = 0;
                    } else {
                        const first_one: u6 = @intCast(@ctz(w));
                        d.* = ~((@as(u64, 1) << first_one) - 1);
                        seen_one = true;
                    }
                }
            }
            array_mod.clearUnusedBitTail(dst_words, len);
            return Value.obj(&out.header);
        }

        // Non-contiguous strided `.bit` view fallback
        @memset(dst_words, 0);
        var buf: [chunk_len]i8 = undefined;
        var acc: bool = (op == .min);
        var i: usize = 0;
        while (i < len) : (i += chunk_len) {
            const count = @min(chunk_len, len - i);
            loadChunk(i8, hdr, i, buf[0..count]);
            for (0..count) |j| {
                const b = buf[j] != 0;
                acc = if (op == .min) (acc and b) else (acc or b);
                if (acc) array_mod.bitSet(dst_words, i + j, true);
            }
        }
        return Value.obj(&out.header);
    }

    if (hdr.dtype.isFloat()) {
        const work_dt: DType = if (hdr.dtype == .f64) .f64 else .f32;
        return switch (work_dt) {
            inline .f32, .f64 => |dt| blk: {
                const T = dt.ElemType();
                const out = try heap.allocDense(dt, len, out_dims);
                errdefer heap.releaseHeader(&out.header);
                if (len == 0) break :blk Value.obj(&out.header);
                const dst = out.payloadMut(dt);
                const fast = array_mod.contiguousSlice(dt, hdr);
                if (comptime (morsel_mod.supported and (op == .min or op == .max))) {
                    if (fast != null and pool != null and len >= parallel_min_len) {
                        const s = fast.?;
                        const nchunks: usize = 16;
                        const csz = (len + nchunks - 1) / nchunks;
                        const actual_chunks = (len + csz - 1) / csz;
                        var ends: [16]T = undefined;
                        const Pass1 = struct { s: []const T, d: []T, ends: *[16]T, csz: usize };
                        const w1 = struct {
                            fn run(c: Pass1, _: usize, r: morsel_mod.Range) void {
                                for (r.start..r.end) |ci| {
                                    const lo = ci * c.csz;
                                    const hi = @min(c.s.len, lo + c.csz);
                                    var a = c.s[lo];
                                    c.d[lo] = a;
                                    for (lo + 1..hi) |k| {
                                        a = if (op == .min) floatExtreme(true, a, c.s[k]) else floatExtreme(false, a, c.s[k]);
                                        c.d[k] = a;
                                    }
                                    c.ends[ci] = a;
                                }
                            }
                        }.run;
                        _ = pool.?.run(actual_chunks, 1, 8, Pass1{ .s = s, .d = dst, .ends = &ends, .csz = csz }, w1);
                        for (1..actual_chunks) |ci| {
                            ends[ci] = if (op == .min) floatExtreme(true, ends[ci - 1], ends[ci]) else floatExtreme(false, ends[ci - 1], ends[ci]);
                        }
                        if (actual_chunks > 1) {
                            const Pass2 = struct { d: []T, ends: *const [16]T, csz: usize };
                            const w2 = struct {
                                fn run(c: Pass2, _: usize, r: morsel_mod.Range) void {
                                    const lanes = simdLanes(T);
                                    const Vec = @Vector(lanes, T);
                                    for (r.start..r.end) |idx0| {
                                        const ci = idx0 + 1;
                                        const pref = c.ends[ci - 1];
                                        const lo = ci * c.csz;
                                        const hi = @min(c.d.len, lo + c.csz);
                                        const vp: Vec = @splat(pref);
                                        var k = lo;
                                        while (k + lanes <= hi) : (k += lanes) {
                                            const dv: Vec = c.d[k..][0..lanes].*;
                                            c.d[k..][0..lanes].* = if (op == .min) floatExtreme(true, dv, vp) else floatExtreme(false, dv, vp);
                                            const last = c.d[k + lanes - 1];
                                            if (last == last and pref == pref and (if (op == .min) last < pref else last > pref)) {
                                                k = hi;
                                                break; // Monotonic running scan already surpassed `pref` for this chunk!
                                            }
                                        }
                                        while (k < hi) : (k += 1) {
                                            const cur = c.d[k];
                                            if (cur == cur and pref == pref and (if (op == .min) cur <= pref else cur >= pref)) break;
                                            c.d[k] = if (op == .min) floatExtreme(true, cur, pref) else floatExtreme(false, cur, pref);
                                        }
                                    }
                                }
                            }.run;
                            _ = pool.?.run(actual_chunks - 1, 1, 8, Pass2{ .d = dst, .ends = &ends, .csz = csz }, w2);
                        }
                        break :blk Value.obj(&out.header);
                    }
                }
                // Seed once, preserving signed zero and strict left-to-right
                // order. Only non-contiguous inputs need chunking.
                var buf: [chunk_len]T = undefined;
                var acc: T = undefined;
                var i: usize = 0;
                while (i < len) {
                    const slice = fast orelse blk_slice: {
                        const count = @min(chunk_len, len - i);
                        loadChunk(T, hdr, i, buf[0..count]);
                        break :blk_slice buf[0..count];
                    };
                    const skip: usize = @intFromBool(i == 0);
                    if (i == 0) {
                        acc = slice[0];
                        dst[0] = acc;
                    }
                    for (slice[skip..], dst[i + skip .. i + slice.len]) |x, *slot| {
                        acc = switch (op) {
                            .add => acc + x,
                            .min => floatExtreme(true, acc, x),
                            .max => floatExtreme(false, acc, x),
                        };
                        slot.* = acc;
                    }
                    i += slice.len;
                }
                break :blk Value.obj(&out.header);
            },
            else => unreachable,
        };
    }

    var start_dt: DType = if (hdr.dtype == .bit) .i8 else hdr.dtype;
    // The final prefix alone can prove that a narrow allocation would be
    // discarded. Keep overflow checks for interior extrema and i64 overflow.
    if (op == .add and hdr.kind == .range_array and start_dt == .i32 and len > 1) {
        const r: *const RangeArray = @fieldParentPtr("header", hdr);
        if (std.math.cast(i32, rangeSum(r)) == null) start_dt = .i64;
    }
    if (comptime (morsel_mod.supported and op == .add)) {
        if (start_dt == .i64 and pool != null and len >= parallel_min_len) {
            if (array_mod.contiguousSlice(.i64, hdr)) |src64| {
                const out = try heap.allocDense(.i64, len, out_dims);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(.i64);
                const nchunks: usize = 16;
                const csz = (len + nchunks - 1) / nchunks;
                const actual_chunks = (len + csz - 1) / csz;
                var lo_arr: [16]i64 = undefined;
                var hi_arr: [16]i64 = undefined;
                var tot_arr: [16]i64 = undefined;
                var ov = std.atomic.Value(bool).init(false);

                const Pass1 = struct { s: []const i64, d: []i64, lo: *[16]i64, hi: *[16]i64, tot: *[16]i64, csz: usize, ov: *std.atomic.Value(bool) };
                const w1 = struct {
                    fn run(c: Pass1, _: usize, r: morsel_mod.Range) void {
                        for (r.start..r.end) |ci| {
                            if (c.ov.load(.monotonic)) return;
                            const s0 = ci * c.csz;
                            const s1 = @min(c.s.len, s0 + c.csz);
                            var acc: i64 = 0;
                            var mn: i64 = std.math.maxInt(i64);
                            var mx: i64 = std.math.minInt(i64);
                            for (s0..s1) |k| {
                                const add_r = @addWithOverflow(acc, c.s[k]);
                                if (add_r[1] != 0) {
                                    c.ov.store(true, .monotonic);
                                    return;
                                }
                                acc = add_r[0];
                                c.d[k] = acc;
                                if (acc < mn) mn = acc;
                                if (acc > mx) mx = acc;
                            }
                            c.lo[ci] = mn;
                            c.hi[ci] = mx;
                            c.tot[ci] = acc;
                        }
                    }
                }.run;
                _ = pool.?.run(actual_chunks, 1, 8, Pass1{ .s = src64, .d = dst, .lo = &lo_arr, .hi = &hi_arr, .tot = &tot_arr, .csz = csz, .ov = &ov }, w1);
                if (ov.load(.monotonic)) return error.Domain;

                var offs: [16]i64 = @splat(0);
                var running: i64 = tot_arr[0];
                for (1..actual_chunks) |ci| {
                    offs[ci] = running;
                    if (@addWithOverflow(running, lo_arr[ci])[1] != 0 or @addWithOverflow(running, hi_arr[ci])[1] != 0) {
                        return error.Domain;
                    }
                    const nr = @addWithOverflow(running, tot_arr[ci]);
                    if (nr[1] != 0) return error.Domain;
                    running = nr[0];
                }
                if (actual_chunks > 1) {
                    const Pass2 = struct { d: []i64, offs: *const [16]i64, csz: usize };
                    const w2 = struct {
                        fn run(c: Pass2, _: usize, r: morsel_mod.Range) void {
                            const V4 = @Vector(4, i64);
                            for (r.start..r.end) |idx0| {
                                const ci = idx0 + 1;
                                const off = c.offs[ci];
                                if (off == 0) continue;
                                const s0 = ci * c.csz;
                                const s1 = @min(c.d.len, s0 + c.csz);
                                const vo: V4 = @splat(off);
                                var k = s0;
                                while (k + 4 <= s1) : (k += 4) {
                                    c.d[k..][0..4].* = @as(V4, c.d[k..][0..4].*) + vo;
                                }
                                while (k < s1) : (k += 1) c.d[k] += off;
                            }
                        }
                    }.run;
                    _ = pool.?.run(actual_chunks - 1, 1, 8, Pass2{ .d = dst, .offs = &offs, .csz = csz }, w2);
                }
                return Value.obj(&out.header);
            }
        }
    }
    return scanIntWithPromotion(heap, start_dt, op, hdr, len, out_dims, null, 0);
}

fn scanIntWithPromotion(
    heap: *Heap,
    dt: DType,
    comptime op: ScanOp,
    hdr: *const ObjHeader,
    len: usize,
    dims: ?[]const usize,
    prev: ?*const DenseHeader,
    resume_at: usize,
) KError!Value {
    return switch (dt) {
        inline .i8, .i16, .i32, .i64 => |comptime_dt| blk: {
            const T = comptime_dt.ElemType();
            const out = try heap.allocDense(comptime_dt, len, dims);
            errdefer heap.releaseHeader(&out.header);
            if (len == 0) break :blk Value.obj(&out.header);
            const dst = out.payloadMut(comptime_dt);

            if (prev) |p| {
                widenPrefixInto(T, p, dst[0..resume_at]);
            }

            const fast = array_mod.contiguousSlice(comptime_dt, hdr);
            var buf: [chunk_len]T = undefined;
            var acc: T = if (resume_at > 0) dst[resume_at - 1] else switch (op) {
                .add => 0,
                .min => std.math.maxInt(T),
                .max => std.math.minInt(T),
            };

            var i: usize = resume_at;
            while (i < len) : (i += chunk_len) {
                const count = @min(chunk_len, len - i);
                const slice = if (fast) |s| s[i .. i + count] else b: {
                    loadChunk(T, hdr, i, buf[0..count]);
                    break :b buf[0..count];
                };
                for (slice, i..) |x, idx| {
                    acc = switch (op) {
                        .add => sum: {
                            const r = @addWithOverflow(acc, x);
                            if (r[1] != 0) {
                                const wider = nextWiderIntDType(comptime_dt) orelse return error.Domain;
                                const promoted = try scanIntWithPromotion(heap, wider, op, hdr, len, dims, out, idx);
                                heap.releaseHeader(&out.header);
                                break :blk promoted;
                            }
                            break :sum r[0];
                        },
                        .min => @min(acc, x),
                        .max => @max(acc, x),
                    };
                    dst[idx] = acc;
                }
            }
            break :blk Value.obj(&out.header);
        },
        else => unreachable,
    };
}

// ---------------------------------------------------------------------------
// Reductions (`+/`, `&/`, `|/`) — O(1) range, @popCount bit, SIMD + MorselPool
// ---------------------------------------------------------------------------

pub const IntStats = struct {
    sum: i64 = 0,
    min: i64 = std.math.maxInt(i64),
    max: i64 = std.math.minInt(i64),
    valid: i64 = 0,

    pub noinline fn scan(values: []align(1) const i64) IntStats {
        var out = IntStats{};
        for (values) |x| {
            if (x == value_mod.int_null) continue;
            out.sum +%= x;
            out.min = @min(out.min, x);
            out.max = @max(out.max, x);
            out.valid += 1;
        }
        return out;
    }

    // A missing value poisons all ordinary reductions except count.
    // Check once per block so the inner loop can reduce several lanes.
    pub noinline fn dense(values: []const i64) IntStats {
        var out = IntStats{};
        var at: usize = 0;
        while (at < values.len) {
            const end = @min(values.len, at + 1024);
            for (values[at..end]) |x| {
                out.sum +%= x;
                out.min = @min(out.min, x);
                out.max = @max(out.max, x);
            }
            if (out.min == value_mod.int_null) return out;
            at = end;
        }
        out.valid = @intCast(values.len);
        return out;
    }

    fn merge(self: *IntStats, other: IntStats) void {
        self.sum +%= other.sum;
        self.min = @min(self.min, other.min);
        self.max = @max(self.max, other.max);
        self.valid += other.valid;
    }

    pub fn reduce(values: []const i64, pool: ?*MorselPool) IntStats {
        if (!morsel_mod.supported or pool == null or values.len < parallel_min_len) return dense(values);
        // Keep the early exit for common nulls before waking workers.
        var out = dense(values[0..1024]);
        if (out.valid == 0) return out;
        var partials: [morsel_mod.max_workers]IntStats = @splat(.{});
        const Ctx = struct {
            src: []const i64,
            parts: []IntStats,
            fn run(ctx: @This(), w: usize, r: morsel_mod.Range) void {
                const part = &ctx.parts[w];
                if (part.min != value_mod.int_null) part.merge(dense(ctx.src[r.start..r.end]));
            }
        };
        const rest = values[1024..];
        const used = pool.?.run(rest.len, morsel_mod.default_grain, 8, Ctx{ .src = rest, .parts = &partials }, Ctx.run);
        for (partials[0..used]) |part| out.merge(part);
        return out;
    }

    pub fn fromRange(r: *const RangeArray) ?IntStats {
        if (r.len == 0 or r.hasIntNull()) return null;
        const last = std.math.cast(i64, @as(i128, r.start) + @as(i128, @intCast(r.len - 1)) * r.step) orelse return null;
        return .{ .min = @min(r.start, last), .max = @max(r.start, last), .sum = std.math.cast(i64, rangeSum(r)) orelse return null, .valid = @intCast(r.len) };
    }
};

// Trim a unit-stride range to its values above the literal threshold.
pub fn rangeAbove(r: *const RangeArray, limit: i64) ?i64 {
    if (r.len > std.math.maxInt(u32) or r.hasIntNull() or (r.step != 1 and r.step != -1)) return null;
    const last = @as(i128, r.start) + (@as(i128, r.len) - 1) * r.step;
    const hi = @max(r.start, last);
    const lo = @max(@min(r.start, last), @as(i128, limit) + 1);
    if (lo > hi) return 0;
    return std.math.cast(i64, @divExact((lo + hi) * (hi - lo + 1), 2));
}

pub noinline fn sumAbove(values: []align(1) const i64, limit: i64) i64 {
    var total: i64 = 0;
    for (values) |x| total +%= if (x > limit) x else 0;
    return total;
}

fn rangeSum(r: *const RangeArray) i128 {
    const n: i128 = r.len;
    const ends = 2 * @as(i128, r.start) + (n - 1) * r.step;
    return if (r.len & 1 == 0) @divExact(n, 2) * ends else n * @divExact(ends, 2);
}

pub fn reduceFlat(heap: *Heap, pool: ?*MorselPool, op: ReduceOp, hdr: *const ObjHeader) KError!Value {
    const len = array_mod.arrayLen(hdr);
    if (!hdr.dtype.isNumeric()) return error.Type;

    if (hasIntNull(hdr)) return heap.intValue(value_mod.int_null);
    // Empty identities (K convention)
    if (len == 0) {
        return switch (op) {
            .sum => if (hdr.dtype.isFloat()) Value.float(0.0) else Value.inlineInt(0),
            .min => if (hdr.dtype.isFloat()) Value.float(std.math.inf(f64)) else try heap.intValue(std.math.maxInt(i64)),
            .max => if (hdr.dtype.isFloat()) Value.float(-std.math.inf(f64)) else try heap.intValue(std.math.minInt(i64)),
        };
    }

    // O(1) closed-form for RangeArray
    if (hdr.kind == .range_array) {
        const r: *const RangeArray = @fieldParentPtr("header", hdr);
        const last_i128 = @as(i128, r.start) + @as(i128, @intCast(len - 1)) * @as(i128, r.step);
        return switch (op) {
            .sum => blk: {
                const sum_i128 = rangeSum(r);
                const sum_i64 = std.math.cast(i64, sum_i128) orelse return error.Domain;
                break :blk try heap.intValue(sum_i64);
            },
            .min => try heap.intValue(@intCast(@min(@as(i128, r.start), last_i128))),
            .max => try heap.intValue(@intCast(@max(@as(i128, r.start), last_i128))),
        };
    }

    // Packed `.bit` fast path: @popCount / non-zero check
    if (hdr.dtype == .bit) {
        if (array_mod.contiguousSlice(.bit, hdr)) |words| {
            return switch (op) {
                .sum => blk: {
                    var total: i64 = 0;
                    if ((comptime morsel_mod.supported) and pool != null and words.len >= 16_384) {
                        var partials: [morsel_mod.max_workers]i64 = @splat(0);
                        const Ctx = struct { words: []const u64, partials: *[morsel_mod.max_workers]i64 };
                        const worker = struct {
                            fn run(c: Ctx, w: usize, r: morsel_mod.Range) void {
                                var sub: i64 = 0;
                                for (c.words[r.start..r.end]) |wd| sub += @intCast(@popCount(wd));
                                c.partials[w] += sub;
                            }
                        }.run;
                        const used = pool.?.run(words.len, 8192, 8, Ctx{ .words = words, .partials = &partials }, worker);
                        for (partials[0..used]) |pv| total += pv;
                    } else {
                        for (words) |w| total += @intCast(@popCount(w));
                    }
                    break :blk try heap.intValue(total);
                },
                .min => blk: {
                    const full_words = len >> 6;
                    for (words[0..full_words]) |w| {
                        if (w != std.math.maxInt(u64)) break :blk Value.fromBool(false);
                    }
                    const rem = len & 63;
                    if (rem != 0) {
                        const mask = (@as(u64, 1) << @intCast(rem)) - 1;
                        if ((words[full_words] & mask) != mask) break :blk Value.fromBool(false);
                    }
                    break :blk Value.fromBool(true);
                },
                .max => blk: {
                    for (words) |w| {
                        if (w != 0) break :blk Value.fromBool(true);
                    }
                    break :blk Value.fromBool(false);
                },
            };
        }
    }

    if (hdr.dtype.isFloat()) {
        const work_dt: DType = if (hdr.dtype == .f64) .f64 else .f32;
        return switch (work_dt) {
            inline .f32, .f64 => |dt| blk: {
                const T = dt.ElemType();
                const res = reduceFloatImpl(T, dt, pool, op, hdr, len);
                break :blk if (dt == .f32) Value.float32(res) else Value.float(res);
            },
            else => unreachable,
        };
    }

    // Integer reductions (accumulate sum in i64)
    const res = switch (hdr.dtype) {
        inline .i8, .i16, .i32, .i64 => |dt| try reduceIntImpl(dt.ElemType(), dt, pool, op, hdr, len),
        .bit => try reduceIntImpl(i8, .i8, null, op, hdr, len),
        else => unreachable,
    };
    return try heap.intValue(res);
}

// Keep the same four accumulators and tail order as summing a materialized
// product. A reversed operand needs only one lane shuffle per vector.
fn sumSlice(comptime T: type, slice: []const T, reverse: anytype) T {
    const product = @TypeOf(reverse) != @TypeOf(null);
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    var acc: [4]Vec = @splat(@splat(0));
    var i: usize = 0;
    while (i + lanes * 4 <= slice.len) : (i += lanes * 4) {
        inline for (0..4) |j| {
            const k = i + j * lanes;
            const x: Vec = slice[k..][0..lanes].*;
            if (product) {
                const y: Vec = reverse[slice.len - k - lanes ..][0..lanes].*;
                acc[j] += x * std.simd.reverseOrder(y);
            } else acc[j] += x;
        }
    }
    var sum: T = @reduce(.Add, (acc[0] + acc[1]) + (acc[2] + acc[3]));
    while (i < slice.len) : (i += 1) sum += if (product) slice[i] * reverse[slice.len - 1 - i] else slice[i];
    return sum;
}

pub fn reversedDot(comptime dt: DType, lhs: *const ObjHeader, rhs: *const ObjHeader) ?Value {
    const left = array_mod.contiguousSlice(dt, lhs);
    const a = left orelse array_mod.contiguousSlice(dt, rhs) orelse return null;
    const b = reversedSpan(dt, if (left != null) rhs else lhs) orelse return null;
    std.debug.assert(a.len == b.len);
    const sum = sumSlice(dt.ElemType(), a, b);
    return if (dt == .f32) Value.float32(sum) else Value.float(sum);
}

fn reduceFloatSlice(comptime T: type, comptime op: ReduceOp, slice: []const T) T {
    if (comptime op == .sum) return sumSlice(T, slice, null);
    const lanes = simdLanes(T);
    if (lanes == 1) {
        var res = slice[0];
        for (slice[1..]) |x| res = floatExtreme(op == .min, res, x);
        return res;
    }
    const Vec = @Vector(lanes, T);
    var i: usize = 0;
    var acc0: Vec = @splat(slice[0]);
    var acc1: Vec = @splat(slice[0]);
    while (i + lanes * 2 <= slice.len) : (i += lanes * 2) {
        const v0: Vec = slice[i..][0..lanes].*;
        const v1: Vec = slice[i + lanes ..][0..lanes].*;
        acc0 = if (op == .min) floatExtreme(true, acc0, v0) else floatExtreme(false, acc0, v0);
        acc1 = if (op == .min) floatExtreme(true, acc1, v1) else floatExtreme(false, acc1, v1);
    }
    const merged = if (op == .min) floatExtreme(true, acc0, acc1) else floatExtreme(false, acc0, acc1);
    var res: T = reduceFloatExtreme(op == .min, merged);
    while (i < slice.len) : (i += 1) {
        res = if (op == .min) floatExtreme(true, res, slice[i]) else floatExtreme(false, res, slice[i]);
    }
    return res;
}

noinline fn reduceFloatSliceDispatch(comptime T: type, op: ReduceOp, slice: []const T) T {
    return switch (op) {
        inline else => |cop| reduceFloatSlice(T, cop, slice),
    };
}

fn reduceFloatImpl(comptime T: type, comptime dt: DType, pool: ?*MorselPool, op: ReduceOp, hdr: *const ObjHeader, len: usize) T {
    if (array_mod.contiguousSlice(dt, hdr)) |slice| {
        if (if (comptime morsel_mod.supported) pool else null) |p| {
            if (len >= parallel_min_len) {
                var partials: [morsel_mod.max_workers]T = @splat(switch (op) {
                    .sum => 0,
                    .min => std.math.inf(T),
                    .max => -std.math.inf(T),
                });
                const Ctx = struct { op: ReduceOp, src: []const T, partials: *[morsel_mod.max_workers]T };
                const worker = struct {
                    fn run(ctx: Ctx, w: usize, r: morsel_mod.Range) void {
                        const sub = reduceFloatSliceDispatch(T, ctx.op, ctx.src[r.start..r.end]);
                        ctx.partials[w] = switch (ctx.op) {
                            .sum => ctx.partials[w] + sub,
                            .min => floatExtreme(true, ctx.partials[w], sub),
                            .max => floatExtreme(false, ctx.partials[w], sub),
                        };
                    }
                }.run;
                const used = p.run(len, morsel_mod.default_grain, 8, Ctx{ .op = op, .src = slice, .partials = &partials }, worker);
                var total = partials[0];
                for (partials[1..used]) |v| {
                    total = switch (op) {
                        .sum => total + v,
                        .min => floatExtreme(true, total, v),
                        .max => floatExtreme(false, total, v),
                    };
                }
                return total;
            }
        }
        return reduceFloatSliceDispatch(T, op, slice);
    }

    var buf: [chunk_len]T = undefined;
    const first_count = @min(chunk_len, len);
    loadChunk(T, hdr, 0, buf[0..first_count]);
    var acc = reduceFloatSliceDispatch(T, op, buf[0..first_count]);
    var i: usize = first_count;
    while (i < len) : (i += chunk_len) {
        const count = @min(chunk_len, len - i);
        loadChunk(T, hdr, i, buf[0..count]);
        const sub = reduceFloatSliceDispatch(T, op, buf[0..count]);
        acc = switch (op) {
            .sum => acc + sub,
            .min => floatExtreme(true, acc, sub),
            .max => floatExtreme(false, acc, sub),
        };
    }
    return acc;
}

fn reduceIntSlice(comptime T: type, comptime op: ReduceOp, slice: []const T) i64 {
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    var i: usize = 0;

    if (comptime op == .sum) {
        // Avoid unrolling emulated SIMD on the scalar Wasm target.
        if (lanes == 1) {
            var total: i64 = 0;
            for (slice) |x| total +%= x;
            return total;
        }
        // 4x-unrolled multi-accumulator SIMD sum (saturates NEON/AVX load pipes without overflow)
        if (comptime T == i32) {
            const V4_32 = @Vector(4, i32);
            const V4_64 = @Vector(4, i64);
            var acc0: V4_64 = @splat(0);
            var acc1: V4_64 = @splat(0);
            var acc2: V4_64 = @splat(0);
            var acc3: V4_64 = @splat(0);
            while (i + 16 <= slice.len) : (i += 16) {
                acc0 += @as(V4_64, @intCast(@as(V4_32, slice[i..][0..4].*)));
                acc1 += @as(V4_64, @intCast(@as(V4_32, slice[i + 4 ..][0..4].*)));
                acc2 += @as(V4_64, @intCast(@as(V4_32, slice[i + 8 ..][0..4].*)));
                acc3 += @as(V4_64, @intCast(@as(V4_32, slice[i + 12 ..][0..4].*)));
            }
            var total: i64 = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
            while (i < slice.len) : (i += 1) total += @as(i64, slice[i]);
            return total;
        }
        if (comptime T == i8 or T == i16) {
            // Accumulate in i32 vectors in blocks of <= 4096 elements (guaranteed overflow-free), then flush to i64
            const V8_T = @Vector(8, T);
            const V8_32 = @Vector(8, i32);
            var total: i64 = 0;
            while (i < slice.len) {
                const block_end = @min(slice.len, i + 4096);
                var b0: V8_32 = @splat(0);
                var b1: V8_32 = @splat(0);
                var b2: V8_32 = @splat(0);
                var b3: V8_32 = @splat(0);
                while (i + 32 <= block_end) : (i += 32) {
                    b0 += @as(V8_32, @intCast(@as(V8_T, slice[i..][0..8].*)));
                    b1 += @as(V8_32, @intCast(@as(V8_T, slice[i + 8 ..][0..8].*)));
                    b2 += @as(V8_32, @intCast(@as(V8_T, slice[i + 16 ..][0..8].*)));
                    b3 += @as(V8_32, @intCast(@as(V8_T, slice[i + 24 ..][0..8].*)));
                }
                const sum_v: @Vector(8, i64) = @intCast((b0 + b1) + (b2 + b3));
                total += @reduce(.Add, sum_v);
                while (i < block_end) : (i += 1) total += @as(i64, slice[i]);
            }
            return total;
        }
        // i64 wrapping sum with 4x vector accumulators
        const V2_64 = @Vector(2, i64);
        var acc0: V2_64 = @splat(0);
        var acc1: V2_64 = @splat(0);
        var acc2: V2_64 = @splat(0);
        var acc3: V2_64 = @splat(0);
        while (i + 8 <= slice.len) : (i += 8) {
            acc0 +%= slice[i..][0..2].*;
            acc1 +%= slice[i + 2 ..][0..2].*;
            acc2 +%= slice[i + 4 ..][0..2].*;
            acc3 +%= slice[i + 6 ..][0..2].*;
        }
        const combined = (acc0 +% acc1) +% (acc2 +% acc3);
        var total: i64 = combined[0] +% combined[1];
        while (i < slice.len) : (i += 1) total +%= slice[i];
        return total;
    }

    var acc: Vec = @splat(slice[0]);
    while (i + lanes <= slice.len) : (i += lanes) {
        const v: Vec = slice[i..][0..lanes].*;
        acc = if (op == .min) @min(acc, v) else @max(acc, v);
    }
    var res: T = @reduce(if (op == .min) .Min else .Max, acc);
    while (i < slice.len) : (i += 1) {
        res = if (op == .min) @min(res, slice[i]) else @max(res, slice[i]);
    }
    return @as(i64, res);
}

noinline fn reduceIntSliceDispatch(comptime T: type, op: ReduceOp, slice: []const T) i64 {
    return switch (op) {
        inline else => |cop| reduceIntSlice(T, cop, slice),
    };
}

fn reversedSpan(comptime dt: DType, hdr: *const ObjHeader) ?[]const dt.ElemType() {
    if (hdr.kind == .strided_view and hdr.rank == 1 and hdr.dtype == dt) {
        const v: *const StridedView = @fieldParentPtr("header", hdr);
        if (v.strides[0] == -1 and v.len != 0) {
            const end = v.elem_offset + 1;
            return v.base.payloadConst(dt)[end - v.len .. end];
        }
    }
    return null;
}

// Integer addition (modulo 2^64), min and max are order-independent.
// A reversed contiguous vector can use the same SIMD loop as its base.
fn integerSpan(comptime dt: DType, hdr: *const ObjHeader) ?[]const dt.ElemType() {
    if (reversedSpan(dt, hdr)) |span| return span;
    return array_mod.contiguousSlice(dt, hdr);
}

fn reduceIntImpl(comptime T: type, comptime dt: DType, pool: ?*MorselPool, op: ReduceOp, hdr: *const ObjHeader, len: usize) KError!i64 {
    if (integerSpan(dt, hdr)) |slice| {
        if (if (comptime morsel_mod.supported) pool else null) |p| {
            if (len >= parallel_min_len) {
                var partials: [morsel_mod.max_workers]i64 = @splat(switch (op) {
                    .sum => 0,
                    .min => std.math.maxInt(i64),
                    .max => std.math.minInt(i64),
                });
                const Ctx = struct { op: ReduceOp, src: []const T, partials: *[morsel_mod.max_workers]i64 };
                const worker = struct {
                    fn run(ctx: Ctx, w: usize, r: morsel_mod.Range) void {
                        const sub = reduceIntSliceDispatch(T, ctx.op, ctx.src[r.start..r.end]);
                        ctx.partials[w] = switch (ctx.op) {
                            .sum => ctx.partials[w] +% sub,
                            .min => @min(ctx.partials[w], sub),
                            .max => @max(ctx.partials[w], sub),
                        };
                    }
                }.run;
                const used = p.run(len, morsel_mod.default_grain, 8, Ctx{ .op = op, .src = slice, .partials = &partials }, worker);
                var total = partials[0];
                for (partials[1..used]) |v| {
                    total = switch (op) {
                        .sum => total +% v,
                        .min => @min(total, v),
                        .max => @max(total, v),
                    };
                }
                return total;
            }
        }
        return reduceIntSliceDispatch(T, op, slice);
    }

    var buf: [chunk_len]T = undefined;
    const first_count = @min(chunk_len, len);
    loadChunk(T, hdr, 0, buf[0..first_count]);
    var acc = reduceIntSliceDispatch(T, op, buf[0..first_count]);
    var i: usize = first_count;
    while (i < len) : (i += chunk_len) {
        const count = @min(chunk_len, len - i);
        loadChunk(T, hdr, i, buf[0..count]);
        const sub = reduceIntSliceDispatch(T, op, buf[0..count]);
        acc = switch (op) {
            .sum => acc +% sub,
            .min => @min(acc, sub),
            .max => @max(acc, sub),
        };
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Index-Producing Kernels (Rule 1: i32 output up to 2^31-1, i64 above)
// + 256-entry L1 LUT fast paths for i8 / u8
// ---------------------------------------------------------------------------

const where_byte_lut: [256]@Vector(8, u8) = blk: {
    @setEvalBranchQuota(10_000);
    var tbl: [256]@Vector(8, u8) = undefined;
    for (0..256) |mask| {
        var row: [8]u8 = @splat(0);
        var out_i: usize = 0;
        for (0..8) |lane| {
            if (((mask >> @intCast(lane)) & 1) != 0) {
                row[out_i] = @intCast(lane);
                out_i += 1;
            }
        }
        tbl[mask] = row;
    }
    break :blk tbl;
};

noinline fn expandWhereBitWords(words: []const u64, w_base: usize, dst: []i32) void {
    const V8 = @Vector(8, i32);
    const iota8: V8 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };

    var pos: usize = 0;
    for (words, 0..) |raw_word, w_rel| {
        if (raw_word == 0) continue;
        const word_base: i32 = @intCast((w_base + w_rel) << 6);

        if (raw_word == std.math.maxInt(u64) and pos + 64 <= dst.len) {
            inline for (0..8) |bi| {
                dst[pos + bi * 8 ..][0..8].* = @as(V8, @splat(word_base + @as(i32, bi * 8))) + iota8;
            }
            pos += 64;
            continue;
        }

        const w_pop = @popCount(raw_word);
        if (w_pop <= 2 or pos + 64 > dst.len) {
            var w = raw_word;
            while (w != 0) {
                dst[pos] = word_base + @as(i32, @intCast(@ctz(w)));
                pos += 1;
                w &= w - 1;
            }
            continue;
        }

        // A complete store for every byte avoids an unpredictable empty-byte
        // branch. Keep speculative lanes inside this worker's output slice.
        for (0..8) |bi| {
            const b: u8 = @truncate(raw_word >> @intCast(bi * 8));
            const byte_base = word_base + @as(i32, @intCast(bi * 8));
            const offs: V8 = @intCast(where_byte_lut[b]);
            dst[pos..][0..8].* = @as(V8, @splat(byte_base)) + offs;
            pos += @popCount(b);
        }
    }
}

pub fn whereBitMask(heap: *Heap, hdr: *const ObjHeader) KError!Value {
    return whereBitMaskWithPool(heap, null, hdr);
}

/// `&b` on a packed `.bit` vector -> `i32` indices of set bits.
/// Uses 64-bit all-zero / all-one fast paths, a 2 KB L1-resident byte->8-lane SIMD LUT,
/// and 2-pass parallel `MorselPool` block expansion for `>= 1M` bit vectors.
pub fn whereBitMaskWithPool(heap: *Heap, pool: ?*MorselPool, hdr: *const ObjHeader) KError!Value {
    if (hdr.dtype != .bit) return error.Type;
    if (hdr.rank != 1) return error.Rank;
    const len = array_mod.arrayLen(hdr);
    if (len > std.math.maxInt(i32)) return error.Unsupported;

    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);
    const words = dense.payloadConst(.bit);

    if ((comptime morsel_mod.supported) and pool != null and words.len >= 16_384) {
        const blk_words: usize = 2048;
        const nblocks = (words.len + blk_words - 1) / blk_words;
        const offs = try heap.backing.alloc(usize, nblocks + 1);
        defer heap.backing.free(offs);

        const CntCtx = struct { words: []const u64, offs: []usize, bw: usize };
        const cnt_w = struct {
            fn run(c: CntCtx, _: usize, r: morsel_mod.Range) void {
                for (r.start..r.end) |b| {
                    const s = b * c.bw;
                    const e = @min(c.words.len, s + c.bw);
                    var sub: usize = 0;
                    for (c.words[s..e]) |w| sub += @popCount(w);
                    c.offs[b] = sub;
                }
            }
        }.run;
        _ = pool.?.run(nblocks, 1, 8, CntCtx{ .words = words, .offs = offs, .bw = blk_words }, cnt_w);

        var total: usize = 0;
        for (0..nblocks) |b| {
            const c = offs[b];
            offs[b] = total;
            total += c;
        }
        offs[nblocks] = total;

        const out = try heap.allocDense(.i32, total, null);
        errdefer heap.releaseHeader(&out.header);
        if (total == 0) return Value.obj(&out.header);
        const dst = out.payloadMut(.i32);

        const ExpCtx = struct { words: []const u64, offs: []const usize, dst: []i32, bw: usize };
        const exp_w = struct {
            fn run(c: ExpCtx, _: usize, r: morsel_mod.Range) void {
                for (r.start..r.end) |b| {
                    const out_s = c.offs[b];
                    const out_e = c.offs[b + 1];
                    if (out_s == out_e) continue;
                    const s = b * c.bw;
                    const e = @min(c.words.len, s + c.bw);
                    expandWhereBitWords(c.words[s..e], s, c.dst[out_s..out_e]);
                }
            }
        }.run;
        _ = pool.?.run(nblocks, 1, 8, ExpCtx{ .words = words, .offs = offs, .dst = dst, .bw = blk_words }, exp_w);
        return Value.obj(&out.header);
    }

    var count: usize = 0;
    for (words) |w| count += @popCount(w);

    const out = try heap.allocDense(.i32, count, null);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.i32);
    if (count == 0) return Value.obj(&out.header);

    expandWhereBitWords(words, 0, dst);
    return Value.obj(&out.header);
}

/// `&x` on a signed integer vector (`i8`/`i16`/`i32`/`i64`) -> `i32` indices repeated `x[i]` times.
/// Includes a branchless fast path for `{0, 1}` indicator arrays (e.g. `1000000#1 0`).
pub fn whereIntCounts(heap: *Heap, hdr: *const ObjHeader) KError!Value {
    if (!hdr.dtype.isSignedInt()) return error.Type;
    if (hdr.rank != 1) return error.Rank;
    const len = array_mod.arrayLen(hdr);
    if (len > std.math.maxInt(i32)) return error.Unsupported;

    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);

    return switch (dense.header.dtype) {
        inline .i8, .i16, .i32, .i64 => |dt| blk: {
            const items = dense.payloadConst(dt);
            var total: usize = 0;
            var all_bool = true;
            for (items) |x| {
                if (x < 0) return error.Domain;
                if (x > 1) all_bool = false;
                total = std.math.add(usize, total, @intCast(x)) catch return error.OutOfMemory;
            }
            const out = try heap.allocDense(.i32, total, null);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(.i32);
            if (total == 0) break :blk Value.obj(&out.header);

            var pos: usize = 0;
            if (all_bool) {
                // Branchless 0/1 compaction (note: last element guarded so we never write past dst[total-1])
                var i: usize = 0;
                while (i < items.len and pos < total) : (i += 1) {
                    const x: usize = @intCast(items[i]);
                    dst[pos] = @intCast(i);
                    pos += x;
                }
            } else {
                for (items, 0..) |x, i| {
                    const c: usize = @intCast(x);
                    if (c == 0) continue;
                    const idx: i32 = @intCast(i);
                    if (c == 1) {
                        dst[pos] = idx;
                        pos += 1;
                    } else {
                        @memset(dst[pos .. pos + c], idx);
                        pos += c;
                    }
                }
            }
            break :blk Value.obj(&out.header);
        },
        else => unreachable,
    };
}

/// `<x` (ascending) / `>x` (descending) on rank-1 numeric/byte vector -> `i32` indices.
/// Uses O(N) 256-entry L1 counting sort for `u8`/`i8`, 2-pass bit sort for `bit`,
/// and stable 8-bit LSD radix sort for `i16`/`i32`/`i64`/`f32`/`f64`.
pub fn gradeVector(heap: *Heap, hdr: *const ObjHeader, ascending: bool) KError!Value {
    return gradeVectorWithPool(heap, null, hdr, ascending);
}

pub fn gradeVectorWithPool(heap: *Heap, pool: ?*MorselPool, hdr: *const ObjHeader, ascending: bool) KError!Value {
    if (hdr.rank != 1) return error.Rank;
    const len = array_mod.arrayLen(hdr);
    if (len > std.math.maxInt(i32)) return error.Unsupported;

    const out = try heap.allocDense(.i32, len, null);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.i32);
    if (len == 0) return Value.obj(&out.header);

    if (hdr.kind == .range_array) {
        const r: *const RangeArray = @fieldParentPtr("header", hdr);
        const reverse = if (ascending) r.step < 0 else r.step > 0;
        for (dst, 0..) |*d, i| d.* = @intCast(if (reverse) len - 1 - i else i);
        return Value.obj(&out.header);
    }

    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);

    switch (dense.header.dtype) {
        .bit => {
            const words = dense.payloadConst(.bit);
            var ones: usize = 0;
            for (words) |w| ones += @popCount(w);
            const zeros = len - ones;
            var zero_pos: usize = if (ascending) 0 else ones;
            var one_pos: usize = if (ascending) zeros else 0;
            for (0..len) |i| {
                if (array_mod.bitGet(words, i)) {
                    dst[one_pos] = @intCast(i);
                    one_pos += 1;
                } else {
                    dst[zero_pos] = @intCast(i);
                    zero_pos += 1;
                }
            }
        },
        .u8, .i8 => |dt_tag| switch (dt_tag) {
            inline .u8, .i8 => |dt| {
                const items = dense.payloadConst(dt);
                var counts: [256]usize = undefined;
                @memset(&counts, 0);
                for (items) |x| {
                    const bucket: u8 = if (dt == .i8) @as(u8, @bitCast(x)) ^ 0x80 else x;
                    counts[bucket] += 1;
                }
                var offsets: [256]usize = undefined;
                var acc: usize = 0;
                if (ascending) {
                    for (0..256) |b| {
                        offsets[b] = acc;
                        acc += counts[b];
                    }
                } else {
                    var b: usize = 256;
                    while (b > 0) {
                        b -= 1;
                        offsets[b] = acc;
                        acc += counts[b];
                    }
                }
                for (items, 0..) |x, i| {
                    const bucket: u8 = if (dt == .i8) @as(u8, @bitCast(x)) ^ 0x80 else x;
                    dst[offsets[bucket]] = @intCast(i);
                    offsets[bucket] += 1;
                }
            },
            else => unreachable,
        },
        .i16 => try gradeCompactOrRadix(i16, u32, heap, pool, dense.payloadConst(.i16), dst, ascending),
        .i32 => try gradeCompactOrRadix(i32, u32, heap, pool, dense.payloadConst(.i32), dst, ascending),
        .f16, .bf16 => {
            const tmp = try heap.backing.alloc(f32, len);
            defer heap.backing.free(tmp);
            loadChunk(f32, &dense.header, 0, tmp);
            try radixGradeU32Direct(heap.backing, pool, @ptrCast(tmp.ptr), .f32_t, len, dst, ascending);
        },
        .f32 => try radixGradeU32Direct(heap.backing, pool, @ptrCast(dense.payloadConst(.f32).ptr), .f32_t, len, dst, ascending),
        .i64 => try gradeCompactOrRadix(i64, u64, heap, pool, dense.payloadConst(.i64), dst, ascending),
        .f64 => try gradeCompactOrRadix(f64, u64, heap, pool, dense.payloadConst(.f64), dst, ascending),
        else => return error.Type,
    }
    return Value.obj(&out.header);
}

const TopEntry = struct {
    key: u64,
    idx: i32,
};

inline fn entryWorse(a: TopEntry, b: TopEntry) bool {
    return a.key > b.key or (a.key == b.key and a.idx > b.idx);
}

noinline fn siftDownMaxHeap(buf: []TopEntry, start_pos: usize) void {
    var pos = start_pos;
    const n = buf.len;
    const item = buf[pos];
    while (true) {
        const left = pos * 2 + 1;
        if (left >= n) break;
        const right = left + 1;
        var largest = left;
        if (right < n and entryWorse(buf[right], buf[left])) largest = right;
        if (!entryWorse(buf[largest], item)) break;
        buf[pos] = buf[largest];
        pos = largest;
    }
    buf[pos] = item;
}

noinline fn buildMaxHeap(buf: []TopEntry) void {
    var i = buf.len / 2;
    while (i > 0) {
        i -= 1;
        siftDownMaxHeap(buf, i);
    }
}

noinline fn pushTopK(buf: []TopEntry, count: *usize, k: usize, e: TopEntry) void {
    if (count.* < k) {
        buf[count.*] = e;
        count.* += 1;
        if (count.* == k) buildMaxHeap(buf[0..k]);
    } else if (entryWorse(buf[0], e)) {
        buf[0] = e;
        siftDownMaxHeap(buf[0..k], 0);
    }
}

noinline fn sortTopKHeap(buf: []TopEntry) void {
    var end = buf.len;
    while (end > 1) {
        end -= 1;
        const tmp = buf[0];
        buf[0] = buf[end];
        buf[end] = tmp;
        siftDownMaxHeap(buf[0..end], 0);
    }
}

inline fn topRadixKey(x: anytype, ascending: bool) u64 {
    const T = @TypeOf(x);
    return switch (T) {
        i32, f32 => @as(u64, toRadixKey(u32, x, ascending)),
        i64, f64 => toRadixKey(u64, x, ascending),
        else => @compileError("unsupported topK type"),
    };
}

noinline fn scanTopKRange(
    comptime T: type,
    all_items: []const T,
    start: usize,
    end: usize,
    k: usize,
    ascending: bool,
    buf: []TopEntry,
    count: *usize,
) void {
    const is_float = (@typeInfo(T) == .float);
    var i = start;
    while (i < end and count.* < k) : (i += 1) {
        pushTopK(buf, count, k, .{ .key = topRadixKey(all_items[i], ascending), .idx = @intCast(i) });
    }
    if (i >= end) return;

    var worst_val: T = all_items[@intCast(buf[0].idx)];
    var worst_valid: bool = if (is_float) !std.math.isNan(worst_val) else true;
    const V4 = @Vector(4, T);

    while (i + 4 <= end) : (i += 4) {
        if (worst_valid) {
            const v: V4 = all_items[i..][0..4].*;
            const thr: V4 = @splat(worst_val);
            const hit = if (!ascending)
                @reduce(.Or, v >= thr)
            else if (is_float)
                !@reduce(.And, v > thr)
            else
                @reduce(.Or, v <= thr);
            if (!hit) continue;
        }
        var lane: usize = 0;
        while (lane < 4) : (lane += 1) {
            const pos = i + lane;
            const e = TopEntry{ .key = topRadixKey(all_items[pos], ascending), .idx = @intCast(pos) };
            if (entryWorse(buf[0], e)) {
                buf[0] = e;
                siftDownMaxHeap(buf[0..k], 0);
                worst_val = all_items[@intCast(buf[0].idx)];
                worst_valid = if (is_float) !std.math.isNan(worst_val) else true;
            }
        }
    }
    while (i < end) : (i += 1) {
        const e = TopEntry{ .key = topRadixKey(all_items[i], ascending), .idx = @intCast(i) };
        if (entryWorse(buf[0], e)) {
            buf[0] = e;
            siftDownMaxHeap(buf[0..k], 0);
        }
    }
}

/// O(N) exact top-k grade indices for `k#>x` / `k#<x` on contiguous 1D numeric vectors.
/// Returns `null` when ineligible (falls back cleanly to `gradeVector` + `take`).
/// Preserves exact K stability (tie-break by smaller index) and NaN/null ordering.
pub noinline fn topKIndices(
    heap: *Heap,
    pool: ?*MorselPool,
    hdr: *const ObjHeader,
    k: usize,
    ascending: bool,
) KError!?Value {
    if (hdr.rank != 1) return null;
    const len = array_mod.arrayLen(hdr);
    if (k == 0 or k > 4096 or k * 8 > len or len > std.math.maxInt(i32)) return null;

    switch (hdr.dtype) {
        inline .i32, .i64, .f32, .f64 => |dt| {
            const T = dt.ElemType();
            const items = array_mod.contiguousSlice(dt, hdr) orelse return null;

            const final_buf = heap.backing.alloc(TopEntry, k) catch return error.OutOfMemory;
            defer heap.backing.free(final_buf);
            var final_count: usize = 0;

            if ((comptime morsel_mod.supported) and pool != null and len >= parallel_min_len and k <= 256) {
                const p = pool.?;
                const worker_bufs = heap.backing.alloc(TopEntry, morsel_mod.max_workers * k) catch return error.OutOfMemory;
                defer heap.backing.free(worker_bufs);
                var worker_counts: [morsel_mod.max_workers]usize = @splat(0);
                const Ctx = struct {
                    items: []const T,
                    k: usize,
                    asc: bool,
                    bufs: []TopEntry,
                    counts: *[morsel_mod.max_workers]usize,
                };
                const worker = struct {
                    fn run(ctx: Ctx, w: usize, r: morsel_mod.Range) void {
                        const wb = ctx.bufs[w * ctx.k .. (w + 1) * ctx.k];
                        scanTopKRange(T, ctx.items, r.start, r.end, ctx.k, ctx.asc, wb, &ctx.counts[w]);
                    }
                }.run;
                const used = p.run(len, morsel_mod.default_grain, 8, Ctx{
                    .items = items,
                    .k = k,
                    .asc = ascending,
                    .bufs = worker_bufs,
                    .counts = &worker_counts,
                }, worker);
                for (0..used) |w| {
                    const cnt = worker_counts[w];
                    const wb = worker_bufs[w * k .. w * k + cnt];
                    for (wb) |e| pushTopK(final_buf, &final_count, k, e);
                }
            } else {
                scanTopKRange(T, items, 0, len, k, ascending, final_buf, &final_count);
            }

            sortTopKHeap(final_buf[0..final_count]);
            const out = try heap.allocDense(.i32, final_count, null);
            const dst = out.payloadMut(.i32);
            for (final_buf[0..final_count], dst) |e, *d| d.* = e.idx;
            return Value.obj(&out.header);
        },
        else => return null,
    }
}

// A page boundary must not change the sparse-word decision or the
// addition order. Both in-memory and streaming masks use this reducer.
pub fn MaskedSumState(comptime T: type) type {
    const V4 = @Vector(4, T);
    return struct {
        lanes: V4 = @splat(0),
        scalar: T = 0,

        pub inline fn word(self: *@This(), src: []const T, mask: u64) void {
            var w = mask;
            if (w == 0) return;
            if (T == f64 and src.len >= 64 and @popCount(w) >= 16) {
                var k: usize = 0;
                while (k < 64) : (k += 4) {
                    const bits: @Vector(4, bool) = @bitCast(@as(u4, @truncate(w)));
                    const v: V4 = src[k..][0..4].*;
                    self.lanes += @select(T, bits, v, @as(V4, @splat(0)));
                    w >>= 4;
                }
            } else while (w != 0) : (w &= w - 1) self.scalar += src[@ctz(w)];
        }
        pub fn finish(self: *const @This()) T {
            return self.scalar + @reduce(.Add, self.lanes);
        }
    };
}

noinline fn maskedFloatSumRange(comptime T: type, src: []const T, words: []const u64, w_start: usize, w_end: usize, total_len: usize) T {
    var state = MaskedSumState(T){};
    const last_word = (total_len - 1) >> 6;
    const rem = total_len & 63;
    const tail_mask: u64 = if (rem == 0) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rem)) - 1;

    var wi = w_start;
    while (wi < w_end) : (wi += 1) {
        var w = words[wi];
        if (wi == last_word) w &= tail_mask;
        state.word(src[wi << 6 ..], w);
    }
    return state.finish();
}

noinline fn maskedFloatDotRange(comptime T: type, a: []const T, b: []const T, words: []const u64, w_start: usize, w_end: usize, total_len: usize) T {
    const V4 = @Vector(4, T);
    const zero_v: V4 = @splat(0);
    var acc_v: V4 = @splat(0);
    var acc_s: T = 0;
    const last_word = (total_len - 1) >> 6;
    const rem = total_len & 63;
    const tail_mask: u64 = if (rem == 0) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rem)) - 1;

    var wi = w_start;
    while (wi < w_end) : (wi += 1) {
        var w = words[wi];
        if (wi == last_word) w &= tail_mask;
        if (w == 0) continue;
        const base = wi << 6;
        if (comptime T == f64) {
            if (@popCount(w) < 16 or base + 64 > total_len) {
                while (w != 0) {
                    const bit: usize = @ctz(w);
                    acc_s += a[base + bit] * b[base + bit];
                    w &= w - 1;
                }
            } else {
                var k: usize = 0;
                while (k < 64) : (k += 4) {
                    const bits: @Vector(4, bool) = @bitCast(@as(u4, @truncate(w >> @intCast(k))));
                    const va: V4 = a[base + k ..][0..4].*;
                    const vb: V4 = b[base + k ..][0..4].*;
                    acc_v += @select(T, bits, va * vb, zero_v);
                }
            }
        } else {
            while (w != 0) {
                const bit: usize = @ctz(w);
                acc_s += a[base + bit] * b[base + bit];
                w &= w - 1;
            }
        }
    }
    return acc_s + @reduce(.Add, acc_v);
}

fn filterBitWordsSpan(
    elem_bytes: u8,
    src_bytes: [*]const u8,
    words: []const u64,
    w_start: usize,
    w_end: usize,
    active_len: usize,
    dst_bytes: [*]u8,
    out_offset: usize,
) void {
    if (w_start >= w_end or active_len == 0) return;
    const last_wi = (active_len - 1) >> 6;
    const rem = active_len & 63;
    const tail_mask: u64 = if (rem == 0) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rem)) - 1;
    var k = out_offset;

    switch (elem_bytes) {
        1 => {
            var wi = w_start;
            while (wi < w_end and wi <= last_wi) : (wi += 1) {
                var w = if (wi == last_wi) (words[wi] & tail_mask) else words[wi];
                const base = wi << 6;
                while (w != 0) {
                    dst_bytes[k] = src_bytes[base + @ctz(w)];
                    k += 1;
                    w &= w - 1;
                }
            }
        },
        2 => {
            const s16: [*]const u16 = @ptrCast(@alignCast(src_bytes));
            const d16: [*]u16 = @ptrCast(@alignCast(dst_bytes));
            var wi = w_start;
            while (wi < w_end and wi <= last_wi) : (wi += 1) {
                var w = if (wi == last_wi) (words[wi] & tail_mask) else words[wi];
                const base = wi << 6;
                while (w != 0) {
                    d16[k] = s16[base + @ctz(w)];
                    k += 1;
                    w &= w - 1;
                }
            }
        },
        4 => {
            const s32: [*]const u32 = @ptrCast(@alignCast(src_bytes));
            const d32: [*]u32 = @ptrCast(@alignCast(dst_bytes));
            var wi = w_start;
            while (wi < w_end and wi <= last_wi) : (wi += 1) {
                var w = if (wi == last_wi) (words[wi] & tail_mask) else words[wi];
                const base = wi << 6;
                while (w != 0) {
                    d32[k] = s32[base + @ctz(w)];
                    k += 1;
                    w &= w - 1;
                }
            }
        },
        else => {
            const s64: [*]const u64 = @ptrCast(@alignCast(src_bytes));
            const d64: [*]u64 = @ptrCast(@alignCast(dst_bytes));
            var wi = w_start;
            while (wi < w_end and wi <= last_wi) : (wi += 1) {
                var w = if (wi == last_wi) (words[wi] & tail_mask) else words[wi];
                const base = wi << 6;
                while (w != 0) {
                    d64[k] = s64[base + @ctz(w)];
                    k += 1;
                    w &= w - 1;
                }
            }
        },
    }
}

pub fn hasBitSetFrom(words: []const u64, from_idx: usize, bit_len: usize) bool {
    if (from_idx >= bit_len) return false;
    var wi = from_idx >> 6;
    const last_wi = (bit_len - 1) >> 6;
    const rem = bit_len & 63;
    const tail_mask: u64 = if (rem == 0) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rem)) - 1;
    while (wi <= last_wi) : (wi += 1) {
        var w = words[wi];
        if (wi == (from_idx >> 6)) w &= (~@as(u64, 0)) << @intCast(from_idx & 63);
        if (wi == last_wi) w &= tail_mask;
        if (w != 0) return true;
    }
    return false;
}

pub noinline fn popcountBits(words: []const u64, active_len: usize) usize {
    if (active_len == 0) return 0;
    const active_words = ((active_len - 1) >> 6) + 1;
    const rem = active_len & 63;
    const tail_mask: u64 = if (rem == 0) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rem)) - 1;
    var total: usize = 0;
    for (0..active_words) |wi| {
        const w = if (wi + 1 == active_words) (words[wi] & tail_mask) else words[wi];
        total += @popCount(w);
    }
    return total;
}

/// Zero-`idx_vec` direct 1D bitmask filter `x[&m]` for contiguous dense/strided vectors and `StringArray`.
/// Returns `null` when non-contiguous or `.val`/`.bit` so caller can fall back cleanly.
pub noinline fn filter1DBitMask(
    heap: *Heap,
    pool: ?*MorselPool,
    x_hdr: *const ObjHeader,
    m_hdr: *const ObjHeader,
) KError!?Value {
    if (x_hdr.rank != 1 or m_hdr.rank != 1 or m_hdr.dtype != .bit) return null;
    const words = array_mod.contiguousSlice(.bit, m_hdr) orelse return null;
    const x_len = array_mod.arrayLen(x_hdr);
    const m_len = array_mod.arrayLen(m_hdr);
    if (m_len > x_len and hasBitSetFrom(words, x_len, m_len)) return error.Index;
    const active_len = @min(x_len, m_len);

    if (x_hdr.kind == .string_array) {
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", x_hdr);
        if (active_len == 0) {
            const empty = try heap.allocStringArray(0, 0);
            return Value.obj(&empty.header);
        }
        const last_wi = (active_len - 1) >> 6;
        const rem = active_len & 63;
        const tail_mask: u64 = if (rem == 0) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rem)) - 1;
        var out_len: usize = 0;
        var total_bytes: usize = 0;
        var wi: usize = 0;
        while (wi <= last_wi) : (wi += 1) {
            var w = if (wi == last_wi) (words[wi] & tail_mask) else words[wi];
            const base = wi << 6;
            while (w != 0) {
                const idx = base + @ctz(w);
                out_len += 1;
                total_bytes += sa.offsets[idx + 1] - sa.offsets[idx];
                w &= w - 1;
            }
        }
        const out_sa = try heap.allocStringArray(out_len, total_bytes);
        var k: usize = 0;
        var bpos: usize = 0;
        out_sa.offsets[0] = 0;
        wi = 0;
        while (wi <= last_wi) : (wi += 1) {
            var w = if (wi == last_wi) (words[wi] & tail_mask) else words[wi];
            const base = wi << 6;
            while (w != 0) {
                const s = sa.sliceAt(base + @ctz(w));
                if (s.len > 0) {
                    @memcpy(out_sa.bytes[bpos .. bpos + s.len], s);
                    bpos += s.len;
                }
                k += 1;
                out_sa.offsets[k] = @intCast(bpos);
                w &= w - 1;
            }
        }
        return Value.obj(&out_sa.header);
    }

    const dt = x_hdr.dtype;
    if (dt == .val or dt == .bit) return null;
    const eb: u8 = @intCast(dt.elemBytes());
    const src_bytes = array_mod.contiguousBytes(x_hdr) orelse return null;

    if (active_len == 0) {
        const empty = try heap.allocDense(dt, 0, null);
        return Value.obj(&empty.header);
    }

    const active_words = ((active_len - 1) >> 6) + 1;
    const rem = active_len & 63;
    const tail_mask: u64 = if (rem == 0) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rem)) - 1;

    if ((comptime morsel_mod.supported) and pool != null and active_words >= 4096) {
        const blk_words: usize = 1024;
        const nblocks = (active_words + blk_words - 1) / blk_words;
        const offs = try heap.backing.alloc(usize, nblocks + 1);
        defer heap.backing.free(offs);

        const CntCtx = struct { words: []const u64, aw: usize, tm: u64, offs: []usize, bw: usize };
        const cnt_w = struct {
            fn run(c: CntCtx, _: usize, r: morsel_mod.Range) void {
                for (r.start..r.end) |b| {
                    const s = b * c.bw;
                    const e = @min(c.aw, s + c.bw);
                    var sub: usize = 0;
                    for (s..e) |wi| {
                        const w = if (wi + 1 == c.aw) (c.words[wi] & c.tm) else c.words[wi];
                        sub += @popCount(w);
                    }
                    c.offs[b] = sub;
                }
            }
        }.run;
        _ = pool.?.run(nblocks, 1, 8, CntCtx{ .words = words, .aw = active_words, .tm = tail_mask, .offs = offs, .bw = blk_words }, cnt_w);

        var total: usize = 0;
        for (0..nblocks) |b| {
            const cnt = offs[b];
            offs[b] = total;
            total += cnt;
        }
        offs[nblocks] = total;

        const out = try heap.allocDense(dt, total, null);
        if (total == 0) return Value.obj(&out.header);
        const dst_bytes = out.rawBytes() + heap_mod.dense_payload_offset;

        const GatCtx = struct { eb: u8, src: [*]const u8, words: []const u64, al: usize, aw: usize, offs: []const usize, dst: [*]u8, bw: usize };
        const gat_w = struct {
            fn run(c: GatCtx, _: usize, r: morsel_mod.Range) void {
                for (r.start..r.end) |b| {
                    if (c.offs[b] == c.offs[b + 1]) continue;
                    const s = b * c.bw;
                    const e = @min(c.aw, s + c.bw);
                    filterBitWordsSpan(c.eb, c.src, c.words, s, e, c.al, c.dst, c.offs[b]);
                }
            }
        }.run;
        _ = pool.?.run(nblocks, 1, 8, GatCtx{ .eb = eb, .src = src_bytes, .words = words, .al = active_len, .aw = active_words, .offs = offs, .dst = dst_bytes, .bw = blk_words }, gat_w);
        return Value.obj(&out.header);
    }

    var total: usize = 0;
    for (0..active_words) |wi| {
        const w = if (wi + 1 == active_words) (words[wi] & tail_mask) else words[wi];
        total += @popCount(w);
    }
    const out = try heap.allocDense(dt, total, null);
    if (total > 0) {
        filterBitWordsSpan(eb, src_bytes, words, 0, active_words, active_len, out.rawBytes() + heap_mod.dense_payload_offset, 0);
    }
    return Value.obj(&out.header);
}

/// Zero-allocation fused `+/x[&m]` over packed `.bit` mask `m`. Returns `null` to fall back.
pub noinline fn maskedSum(
    heap: *Heap,
    pool: ?*MorselPool,
    x_hdr: *const ObjHeader,
    m_hdr: *const ObjHeader,
) KError!?Value {
    if (x_hdr.rank != 1 or m_hdr.rank != 1 or m_hdr.dtype != .bit) return null;
    const len = array_mod.arrayLen(x_hdr);
    if (len != array_mod.arrayLen(m_hdr)) return null;
    const words = array_mod.contiguousSlice(.bit, m_hdr) orelse return null;
    if (len == 0) {
        return switch (x_hdr.dtype) {
            .f32 => Value.float32(0.0),
            .f64 => Value.float(0.0),
            .i32, .i64 => try heap.intValue(0),
            else => null,
        };
    }

    switch (x_hdr.dtype) {
        inline .f32, .f64 => |dt| {
            const T = dt.ElemType();
            const src = array_mod.contiguousSlice(dt, x_hdr) orelse return null;
            if (if (comptime morsel_mod.supported) pool else null) |p| {
                if (len >= parallel_min_len) {
                    var partials: [morsel_mod.max_workers]T = @splat(0);
                    const Ctx = struct { src: []const T, words: []const u64, len: usize, partials: *[morsel_mod.max_workers]T };
                    const worker = struct {
                        fn run(ctx: Ctx, w: usize, r: morsel_mod.Range) void {
                            ctx.partials[w] += maskedFloatSumRange(T, ctx.src, ctx.words, r.start, r.end, ctx.len);
                        }
                    }.run;
                    const used = p.run(words.len, 1024, 8, Ctx{ .src = src, .words = words, .len = len, .partials = &partials }, worker);
                    var total: T = 0;
                    for (partials[0..used]) |v| total += v;
                    return if (dt == .f32) Value.float32(total) else Value.float(total);
                }
            }
            const total = maskedFloatSumRange(T, src, words, 0, words.len, len);
            return if (dt == .f32) Value.float32(total) else Value.float(total);
        },
        .i32 => {
            const src = array_mod.contiguousSlice(.i32, x_hdr) orelse return null;
            var total: i64 = 0;
            const last_word = (len - 1) >> 6;
            const rem = len & 63;
            const tail_mask: u64 = if (rem == 0) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(rem)) - 1;
            for (words, 0..) |raw_w, wi| {
                var w = if (wi == last_word) (raw_w & tail_mask) else raw_w;
                const base = wi << 6;
                while (w != 0) {
                    const bit: usize = @ctz(w);
                    total += src[base + bit];
                    w &= w - 1;
                }
            }
            return try heap.intValue(total);
        },
        else => return null,
    }
}

/// Zero-allocation fused `+/(x[&m])*y[&m]` over packed `.bit` mask `m`. Returns `null` to fall back.
pub noinline fn maskedDot(
    pool: ?*MorselPool,
    x_hdr: *const ObjHeader,
    y_hdr: *const ObjHeader,
    m_hdr: *const ObjHeader,
) ?Value {
    if (x_hdr.rank != 1 or y_hdr.rank != 1 or m_hdr.rank != 1 or m_hdr.dtype != .bit) return null;
    if (x_hdr.dtype != y_hdr.dtype) return null;
    const len = array_mod.arrayLen(x_hdr);
    if (len != array_mod.arrayLen(y_hdr) or len != array_mod.arrayLen(m_hdr)) return null;
    const words = array_mod.contiguousSlice(.bit, m_hdr) orelse return null;
    if (len == 0) {
        return switch (x_hdr.dtype) {
            .f32 => Value.float32(0.0),
            .f64 => Value.float(0.0),
            else => null,
        };
    }

    switch (x_hdr.dtype) {
        inline .f32, .f64 => |dt| {
            const T = dt.ElemType();
            const a = array_mod.contiguousSlice(dt, x_hdr) orelse return null;
            const b = array_mod.contiguousSlice(dt, y_hdr) orelse return null;
            if (if (comptime morsel_mod.supported) pool else null) |p| {
                if (len >= parallel_min_len) {
                    var partials: [morsel_mod.max_workers]T = @splat(0);
                    const Ctx = struct { a: []const T, b: []const T, words: []const u64, len: usize, partials: *[morsel_mod.max_workers]T };
                    const worker = struct {
                        fn run(ctx: Ctx, w: usize, r: morsel_mod.Range) void {
                            ctx.partials[w] += maskedFloatDotRange(T, ctx.a, ctx.b, ctx.words, r.start, r.end, ctx.len);
                        }
                    }.run;
                    const used = p.run(words.len, 1024, 8, Ctx{ .a = a, .b = b, .words = words, .len = len, .partials = &partials }, worker);
                    var total: T = 0;
                    for (partials[0..used]) |v| total += v;
                    return if (dt == .f32) Value.float32(total) else Value.float(total);
                }
            }
            const total = maskedFloatDotRange(T, a, b, words, 0, words.len, len);
            return if (dt == .f32) Value.float32(total) else Value.float(total);
        },
        else => return null,
    }
}

const Radix32Kind = enum(u8) { i16_t, i32_t, f32_t };

inline fn readRadixKey32(raw_ptr: [*]const u8, kind: Radix32Kind, idx: usize, ascending: bool) u32 {
    return switch (kind) {
        .i32_t => toRadixKey(u32, @as([*]const i32, @ptrCast(@alignCast(raw_ptr)))[idx], ascending),
        .i16_t => toRadixKey(u32, @as([*]const i16, @ptrCast(@alignCast(raw_ptr)))[idx], ascending),
        .f32_t => toRadixKey(u32, @as([*]const f32, @ptrCast(@alignCast(raw_ptr)))[idx], ascending),
    };
}

/// Zero-`keys`-buffer, parallel striped stable 8-bit LSD radix grade for `i16`/`i32`/`f32`/`f16`/`bf16`.
/// Saves `4 * N` bytes of scratch RAM and parallelizes histogram + scatter passes across `MorselPool`!
noinline fn radixGradeU32Direct(
    alloc: std.mem.Allocator,
    pool: ?*MorselPool,
    raw_ptr: [*]const u8,
    kind: Radix32Kind,
    len: usize,
    dst: []i32,
    ascending: bool,
) KError!void {
    if (len <= 32) {
        var keys_buf: [32]u32 = undefined;
        for (0..len) |i| {
            keys_buf[i] = readRadixKey32(raw_ptr, kind, i, ascending);
            dst[i] = @intCast(i);
        }
        stableGradeSmall(&keys_buf, dst);
        return;
    }

    const use_par = (comptime morsel_mod.supported) and pool != null and len >= parallel_min_len;
    const nstripes: usize = if (use_par) 8 else 1;
    const stripe_sz = (len + nstripes - 1) / nstripes;
    const P = (len + stripe_sz - 1) / stripe_sz;

    // 4-byte histograms per stripe (`8 * 4 * 256 * 8 = 64 KiB` max, allocate on heap only if `use_par` to keep stack tiny)
    var single_hist: [1][4][256]usize = undefined;
    const stripe_hists: [][4][256]usize = if (use_par)
        (alloc.alloc([4][256]usize, P) catch return error.OutOfMemory)
    else
        single_hist[0..1];
    defer if (use_par) alloc.free(stripe_hists);

    if ((comptime morsel_mod.supported) and use_par) {
        const HCtx = struct { raw: [*]const u8, kind: Radix32Kind, asc: bool, len: usize, ssz: usize, h: [][4][256]usize };
        const hw = struct {
            fn run(c: HCtx, _: usize, r: morsel_mod.Range) void {
                for (r.start..r.end) |s| {
                    @memset(std.mem.asBytes(&c.h[s]), 0);
                    const lo = s * c.ssz;
                    const hi = @min(c.len, lo + c.ssz);
                    if (c.kind == .i32_t) {
                        const arr = @as([*]const i32, @ptrCast(@alignCast(c.raw)))[lo..hi];
                        for (arr) |v| {
                            const k = toRadixKey(u32, v, c.asc);
                            inline for (0..4) |p| c.h[s][p][@as(u8, @truncate(k >> @intCast(p * 8)))] += 1;
                        }
                    } else {
                        for (lo..hi) |idx| {
                            const k = readRadixKey32(c.raw, c.kind, idx, c.asc);
                            inline for (0..4) |p| c.h[s][p][@as(u8, @truncate(k >> @intCast(p * 8)))] += 1;
                        }
                    }
                }
            }
        }.run;
        _ = pool.?.run(P, 1, 8, HCtx{ .raw = raw_ptr, .kind = kind, .asc = ascending, .len = len, .ssz = stripe_sz, .h = stripe_hists }, hw);
    } else {
        @memset(std.mem.asBytes(&stripe_hists[0]), 0);
        for (0..len) |idx| {
            const k = readRadixKey32(raw_ptr, kind, idx, ascending);
            inline for (0..4) |p| stripe_hists[0][p][@as(u8, @truncate(k >> @intCast(p * 8)))] += 1;
        }
    }

    var total_hist: [4][256]usize = undefined;
    @memset(std.mem.asBytes(&total_hist), 0);
    for (0..P) |s| {
        inline for (0..4) |p| {
            for (0..256) |b| total_hist[p][b] += stripe_hists[s][p][b];
        }
    }

    var active_passes: [4]u8 = undefined;
    var active_count: usize = 0;
    const first_key = readRadixKey32(raw_ptr, kind, 0, ascending);
    inline for (0..4) |p| {
        const b0: u8 = @truncate(first_key >> @intCast(p * 8));
        if (total_hist[p][b0] != len) {
            active_passes[active_count] = @intCast(p);
            active_count += 1;
        }
    }

    if (active_count == 0) {
        for (dst, 0..) |*slot, i| slot.* = @intCast(i);
        return;
    }

    // Convert stripe_hists[0..P][p0] into stable prefix offsets for Pass 0
    const p0 = active_passes[0];
    {
        var acc: usize = 0;
        for (0..256) |b| {
            for (0..P) |s| {
                const cnt = stripe_hists[s][p0][b];
                stripe_hists[s][p0][b] = acc;
                acc += cnt;
            }
        }
    }

    if (active_count == 1) {
        const shift0: u5 = @intCast(@as(usize, p0) * 8);
        if ((comptime morsel_mod.supported) and use_par) {
            const S1Ctx = struct { raw: [*]const u8, kind: Radix32Kind, asc: bool, len: usize, ssz: usize, p0: u8, shift: u5, h: [][4][256]usize, dst: []i32 };
            const sw = struct {
                fn run(c: S1Ctx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |s| {
                        var offs = &c.h[s][c.p0];
                        const lo = s * c.ssz;
                        const hi = @min(c.len, lo + c.ssz);
                        for (lo..hi) |idx| {
                            const k = readRadixKey32(c.raw, c.kind, idx, c.asc);
                            const b: u8 = @truncate(k >> c.shift);
                            c.dst[offs[b]] = @intCast(idx);
                            offs[b] += 1;
                        }
                    }
                }
            }.run;
            _ = pool.?.run(P, 1, 8, S1Ctx{ .raw = raw_ptr, .kind = kind, .asc = ascending, .len = len, .ssz = stripe_sz, .p0 = p0, .shift = shift0, .h = stripe_hists, .dst = dst }, sw);
        } else {
            var offs = &stripe_hists[0][p0];
            for (0..len) |idx| {
                const k = readRadixKey32(raw_ptr, kind, idx, ascending);
                const b: u8 = @truncate(k >> shift0);
                dst[offs[b]] = @intCast(idx);
                offs[b] += 1;
            }
        }
        return;
    }

    // Multi-pass `(key32 << 32) | idx32` ping-pong (`a_buf`, `b_buf`) — ZERO separate `keys` allocation!
    const a_buf = alloc.alloc(u64, len) catch return error.OutOfMemory;
    defer alloc.free(a_buf);
    const b_buf = alloc.alloc(u64, if (active_count > 2) len else 0) catch return error.OutOfMemory;
    defer alloc.free(b_buf);

    var cur_out: []u64 = a_buf;
    {
        const shift0: u5 = @intCast(@as(usize, p0) * 8);
        if ((comptime morsel_mod.supported) and use_par) {
            const P0Ctx = struct { raw: [*]const u8, kind: Radix32Kind, asc: bool, len: usize, ssz: usize, p0: u8, shift: u5, h: [][4][256]usize, out: []u64 };
            const p0w = struct {
                fn run(c: P0Ctx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |s| {
                        var offs = &c.h[s][c.p0];
                        const lo = s * c.ssz;
                        const hi = @min(c.len, lo + c.ssz);
                        if (c.kind == .i32_t) {
                            const arr = @as([*]const i32, @ptrCast(@alignCast(c.raw)))[lo..hi];
                            for (arr, lo..) |v, idx| {
                                const k = toRadixKey(u32, v, c.asc);
                                const b: u8 = @truncate(k >> c.shift);
                                c.out[offs[b]] = (@as(u64, k) << 32) | @as(u64, @as(u32, @intCast(idx)));
                                offs[b] += 1;
                            }
                        } else {
                            for (lo..hi) |idx| {
                                const k = readRadixKey32(c.raw, c.kind, idx, c.asc);
                                const b: u8 = @truncate(k >> c.shift);
                                c.out[offs[b]] = (@as(u64, k) << 32) | @as(u64, @as(u32, @intCast(idx)));
                                offs[b] += 1;
                            }
                        }
                    }
                }
            }.run;
            _ = pool.?.run(P, 1, 8, P0Ctx{ .raw = raw_ptr, .kind = kind, .asc = ascending, .len = len, .ssz = stripe_sz, .p0 = p0, .shift = shift0, .h = stripe_hists, .out = cur_out }, p0w);
        } else {
            var offs = &stripe_hists[0][p0];
            for (0..len) |idx| {
                const k = readRadixKey32(raw_ptr, kind, idx, ascending);
                const b: u8 = @truncate(k >> shift0);
                cur_out[offs[b]] = (@as(u64, k) << 32) | @as(u64, @as(u32, @intCast(idx)));
                offs[b] += 1;
            }
        }
    }

    // Subsequent passes (`1 .. active_count`): parallel striped count + scatter when `use_par`, else direct prefix scatter
    var pass_hists: [8][256]usize = undefined;
    for (active_passes[1..active_count], 1..) |p, step_i| {
        const is_final = (step_i + 1 == active_count);
        const cur_in = cur_out;
        const next_out: []u64 = if (is_final) &[_]u64{} else (if (cur_in.ptr == a_buf.ptr) b_buf else a_buf);
        const shift64: u6 = @intCast(32 + @as(usize, p) * 8);

        if ((comptime morsel_mod.supported) and use_par) {
            const CntCtx = struct { src: []const u64, ssz: usize, shift: u6, ph: *[8][256]usize };
            const cw = struct {
                fn run(c: CntCtx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |s| {
                        c.ph[s] = @splat(0);
                        const lo = s * c.ssz;
                        const hi = @min(c.src.len, lo + c.ssz);
                        for (c.src[lo..hi]) |pair| {
                            c.ph[s][@as(u8, @truncate(pair >> c.shift))] += 1;
                        }
                    }
                }
            }.run;
            _ = pool.?.run(P, 1, 8, CntCtx{ .src = cur_in, .ssz = stripe_sz, .shift = shift64, .ph = &pass_hists }, cw);

            var acc: usize = 0;
            for (0..256) |b| {
                for (0..P) |s| {
                    const cnt = pass_hists[s][b];
                    pass_hists[s][b] = acc;
                    acc += cnt;
                }
            }

            const ScatCtx = struct { src: []const u64, ssz: usize, shift: u6, ph: *[8][256]usize, out64: []u64, dst32: []i32, final: bool };
            const scw = struct {
                fn run(c: ScatCtx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |s| {
                        var offs = &c.ph[s];
                        const lo = s * c.ssz;
                        const hi = @min(c.src.len, lo + c.ssz);
                        if (c.final) {
                            for (c.src[lo..hi]) |pair| {
                                const b: u8 = @truncate(pair >> c.shift);
                                c.dst32[offs[b]] = @bitCast(@as(u32, @truncate(pair)));
                                offs[b] += 1;
                            }
                        } else {
                            for (c.src[lo..hi]) |pair| {
                                const b: u8 = @truncate(pair >> c.shift);
                                c.out64[offs[b]] = pair;
                                offs[b] += 1;
                            }
                        }
                    }
                }
            }.run;
            _ = pool.?.run(P, 1, 8, ScatCtx{ .src = cur_in, .ssz = stripe_sz, .shift = shift64, .ph = &pass_hists, .out64 = next_out, .dst32 = dst, .final = is_final }, scw);
        } else {
            var acc: usize = 0;
            for (&total_hist[p]) |*c| {
                const n = c.*;
                c.* = acc;
                acc += n;
            }
            var offs = &total_hist[p];
            if (is_final) {
                for (cur_in) |pair| {
                    const b: u8 = @truncate(pair >> shift64);
                    dst[offs[b]] = @bitCast(@as(u32, @truncate(pair)));
                    offs[b] += 1;
                }
            } else {
                for (cur_in) |pair| {
                    const b: u8 = @truncate(pair >> shift64);
                    next_out[offs[b]] = pair;
                    offs[b] += 1;
                }
            }
        }
        cur_out = next_out;
    }
}

// A compact ordered key interval can serve both stable grade and first
// occurrence. Only remove bits proven identical across the entire input.
pub const CompactKeys = struct {
    low: u64,
    shift: u6,
    count: usize,

    inline fn key(x: anytype) u64 {
        return switch (@typeInfo(@TypeOf(x))) {
            .float => toRadixKey(u64, x, true),
            .int => @as(u64, @bitCast(@as(i64, x))) ^ (@as(u64, 1) << 63),
            else => unreachable,
        };
    }

    pub inline fn index(self: CompactKeys, x: anytype) usize {
        return @intCast((key(x) - self.low) >> self.shift);
    }

    pub fn from(items: anytype, max_span: usize) ?CompactKeys {
        // More keys can only widen the interval or reduce the common shift.
        // Reject wide float data early, but never accept from a sample.
        if (@TypeOf(items[0]) == f64 and items.len > 32)
            _ = measure(items[0..32], max_span) orelse return null;
        return measure(items, max_span);
    }

    fn measure(items: anytype, max_span: usize) ?CompactKeys {
        const first = key(items[0]);
        var low = first;
        var high = first;
        var varying: u64 = 0;
        for (items[1..]) |x| {
            const k = key(x);
            low = @min(low, k);
            high = @max(high, k);
            if (comptime @TypeOf(x) == f64) varying |= k ^ first;
        }
        const shift: u6 = if (varying == 0) 0 else @intCast(@ctz(varying));
        const span = (high - low) >> shift;
        if (span > max_span) return null;
        return .{ .low = low, .shift = shift, .count = @intCast(span + 1) };
    }
};

fn gradeCompactOrRadix(comptime T: type, comptime K: type, heap: *Heap, pool: ?*MorselPool, items: []const T, dst: []i32, ascending: bool) KError!void {
    const len = items.len;
    if (len >= 64) {
        if (CompactKeys.from(items, @min(131072, len * 2))) |bins| {
            if (bins.count == 1) {
                for (dst, 0..) |*slot, i| slot.* = @intCast(i);
                return;
            }
            const counts = try heap.backing.alloc(u32, bins.count);
            defer heap.backing.free(counts);
            @memset(counts, 0);
            for (items) |x| counts[bins.index(x)] += 1;
            var acc: u32 = 0;
            for (0..counts.len) |i| {
                const slot = &counts[if (ascending) i else counts.len - 1 - i];
                const n = slot.*;
                slot.* = acc;
                acc += n;
            }
            for (items, 0..) |x, i| {
                const slot = &counts[bins.index(x)];
                dst[slot.*] = @intCast(i);
                slot.* += 1;
            }
            return;
        }
    }
    if (comptime K == u32) {
        const rk: Radix32Kind = if (T == i16) .i16_t else .i32_t;
        return radixGradeU32Direct(heap.backing, pool, @ptrCast(items.ptr), rk, len, dst, ascending);
    }
    try radixGradeNumeric(K, heap, items, dst, ascending);
}

inline fn toRadixKey(comptime K: type, x: anytype, ascending: bool) K {
    const T = @TypeOf(x);
    const ord: K = switch (@typeInfo(T)) {
        .int => blk: {
            const S = if (K == u32) i32 else i64;
            const sign_bit: K = @as(K, 1) << (@bitSizeOf(K) - 1);
            break :blk @as(K, @bitCast(@as(S, x))) ^ sign_bit;
        },
        .float => blk: {
            if (std.math.isNan(x)) break :blk 0; // K convention: NaN sorts smallest (first asc, last desc)
            if (x == 0.0) break :blk @as(K, 1) << (@bitSizeOf(K) - 1); // canonicalize -0.0 and +0.0 identically
            const bits: K = @bitCast(x);
            const sign_bit: K = @as(K, 1) << (@bitSizeOf(K) - 1);
            break :blk if ((bits & sign_bit) != 0) ~bits else (bits ^ sign_bit);
        },
        else => @compileError("unsupported radix grade type"),
    };
    return if (ascending) ord else ~ord;
}

// Equal keys stay in input order. Both radix paths use this for <= 32 rows.
fn stableGradeSmall(keys: anytype, dst: []i32) void {
    var i: usize = 1;
    while (i < dst.len) : (i += 1) {
        const idx = dst[i];
        const key = keys[@intCast(idx)];
        var j = i;
        while (j > 0 and keys[@intCast(dst[j - 1])] > key) : (j -= 1) {
            dst[j] = dst[j - 1];
        }
        dst[j] = idx;
    }
}

fn radixGradeNumeric(comptime K: type, heap: *Heap, items: anytype, dst: []i32, ascending: bool) KError!void {
    const len = items.len;
    if (len <= 32) {
        var keys_buf: [32]K = undefined;
        for (0..len) |i| {
            keys_buf[i] = toRadixKey(K, items[i], ascending);
            dst[i] = @intCast(i);
        }
        stableGradeSmall(&keys_buf, dst);
        return;
    }

    const keys = heap.backing.alloc(K, len) catch return error.OutOfMemory;
    defer heap.backing.free(keys);
    for (items, 0..) |x, i| keys[i] = toRadixKey(K, x, ascending);

    try radixSortIndices(K, heap.backing, keys, dst);
}

/// Shared O(N) stable 8-bit LSD radix sort over precomputed unsigned keys (`u32` or `u64`).
/// Computes all byte histograms in a single pass and skips passes where all keys share one byte.
fn radixSortIndices(comptime K: type, alloc: std.mem.Allocator, keys: []const K, dst: []i32) KError!void {
    const len = keys.len;
    const n_passes = @sizeOf(K);
    var hist: [n_passes][256]usize = undefined;
    @memset(std.mem.asBytes(&hist), 0);

    for (keys) |k| {
        inline for (0..n_passes) |p| {
            const b: u8 = @truncate(k >> @intCast(p * 8));
            hist[p][b] += 1;
        }
    }

    // Count active passes (skip bytes where every element has the identical byte value)
    var active_passes: [n_passes]u8 = undefined;
    var active_count: usize = 0;
    const first_key = keys[0];
    inline for (0..n_passes) |p| {
        const b0: u8 = @truncate(first_key >> @intCast(p * 8));
        if (hist[p][b0] != len) {
            active_passes[active_count] = @intCast(p);
            active_count += 1;
        }
    }

    if (active_count == 0) {
        for (dst, 0..) |*slot, i| slot.* = @intCast(i);
        return;
    }

    // Convert active histograms to prefix sums
    for (active_passes[0..active_count]) |p| {
        var acc: usize = 0;
        for (&hist[p]) |*c| {
            const n = c.*;
            c.* = acc;
            acc += n;
        }
    }

    if (active_count == 1) {
        const p = active_passes[0];
        const shift: std.math.Log2Int(K) = @intCast(@as(usize, p) * 8);
        var offs = &hist[p];
        for (keys, 0..) |k, i| {
            const b: u8 = @truncate(k >> shift);
            dst[offs[b]] = @intCast(i);
            offs[b] += 1;
        }
        return;
    }

    const tmp = alloc.alloc(i32, len) catch return error.OutOfMemory;
    defer alloc.free(tmp);

    // Choose initial target so the final pass lands directly in `dst`
    var cur_in: []i32 = undefined;
    var cur_out: []i32 = if ((active_count & 1) == 1) dst else tmp;

    // Pass 0 reads implicit 0..len indices directly (saves an init pass over `dst`)
    {
        const p0 = active_passes[0];
        const shift: std.math.Log2Int(K) = @intCast(@as(usize, p0) * 8);
        var offs = &hist[p0];
        for (keys, 0..) |k, i| {
            const b: u8 = @truncate(k >> shift);
            cur_out[offs[b]] = @intCast(i);
            offs[b] += 1;
        }
    }

    for (active_passes[1..active_count]) |p| {
        cur_in = cur_out;
        cur_out = if (cur_in.ptr == dst.ptr) tmp else dst;
        const shift: std.math.Log2Int(K) = @intCast(@as(usize, p) * 8);
        var offs = &hist[p];
        for (cur_in) |idx| {
            const b: u8 = @truncate(keys[@intCast(idx)] >> shift);
            cur_out[offs[b]] = idx;
            offs[b] += 1;
        }
    }
    std.debug.assert(cur_out.ptr == dst.ptr);
}

/// Portable 2x-unrolled `@Vector` scalar search (`hay ? needle`) across numeric, byte, and sym slices.
pub fn findScalarSimd(comptime T: type, hay: []const T, needle: T) ?usize {
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    const tv: Vec = @splat(needle);
    var i: usize = 0;
    while (i + lanes * 2 <= hay.len) : (i += lanes * 2) {
        const v0: Vec = hay[i..][0..lanes].*;
        const v1: Vec = hay[i + lanes ..][0..lanes].*;
        const m0 = v0 == tv;
        const m1 = v1 == tv;
        if (@reduce(.Or, m0 | m1)) {
            if (@reduce(.Or, m0)) {
                for (0..lanes) |lane| {
                    if (hay[i + lane] == needle) return i + lane;
                }
            }
            for (0..lanes) |lane| {
                if (hay[i + lanes + lane] == needle) return i + lanes + lane;
            }
        }
    }
    while (i < hay.len) : (i += 1) {
        if (hay[i] == needle) return i;
    }
    return null;
}

/// Open addressing over the source itself. Each slot holds only a row
/// (find, unique) or a group id (resolved via the first row of each group).
pub const KeyIndex = struct {
    const empty = std.math.maxInt(u32);
    slots: []u32,
    shift: u6,
    data: [*]const u8,
    dtype: DType,

    pub fn init(alloc: std.mem.Allocator, dense: *const DenseHeader, mode: enum { rows, groups }) KError!KeyIndex {
        if (dense.len > std.math.maxInt(u32)) return error.Unsupported;
        const expected = if (mode == .groups) @min(dense.len, 1024) else dense.len;
        const needed = std.math.add(usize, expected, expected / 4 + 1) catch return error.OutOfMemory;
        const cap = std.math.ceilPowerOfTwo(usize, @max(2, needed)) catch return error.OutOfMemory;
        dense.syncToHost();
        return allocate(alloc, cap, dense.rawBytesConst() + heap_mod.dense_payload_offset, dense.header.dtype);
    }

    fn allocate(alloc: std.mem.Allocator, cap: usize, data: [*]const u8, dtype: DType) KError!KeyIndex {
        const slots = try alloc.alloc(u32, cap);
        @memset(slots, empty);
        return .{ .slots = slots, .shift = @intCast(@clz(@as(u64, cap - 1))), .data = data, .dtype = dtype };
    }

    pub fn deinit(self: KeyIndex, alloc: std.mem.Allocator) void {
        alloc.free(self.slots);
    }

    // Hash the high product bits so integral floats with identical low
    // words distribute across the table too.
    inline fn home(self: KeyIndex, key: u64) usize {
        return @intCast((key *% 0x9E3779B97F4A7C15) >> self.shift);
    }

    // Only for a fresh direct table. On collision the caller must switch
    // to the full index and retry this row.
    pub inline fn directRow(self: KeyIndex, i: usize) ?u32 {
        const key = readKey(self.data, self.dtype, i);
        const slot = &self.slots[self.home(key)];
        if (slot.* == empty) {
            slot.* = @intCast(i);
        } else if (readKey(self.data, self.dtype, slot.*) != key) return null;
        return slot.*;
    }

    inline fn probe(self: KeyIndex, key: u64, first: ?[]const u32) *u32 {
        const mask = self.slots.len - 1;
        var slot = self.home(key);
        while (true) : (slot = (slot + 1) & mask) {
            const id = self.slots[slot];
            if (id == empty or readKey(self.data, self.dtype, if (first) |rows| rows[id] else id) == key)
                return &self.slots[slot];
        }
    }

    pub inline fn firstRow(self: KeyIndex, i: usize) u32 {
        const slot = self.probe(readKey(self.data, self.dtype, i), null);
        if (slot.* == empty) slot.* = @intCast(i);
        return slot.*;
    }

    // Aggregates may consume millions of rows for just a handful of groups.
    // Rehash only first occurrences, keeping scratch proportional to group count.
    fn grow(self: *KeyIndex, alloc: std.mem.Allocator, first: []const u32) KError!void {
        const next = try allocate(alloc, self.slots.len * 2, self.data, self.dtype);
        for (first, 0..) |row, id|
            next.probe(readKey(self.data, self.dtype, row), first).* = @intCast(id);
        self.deinit(alloc);
        self.* = next;
    }

    pub inline fn groupId(self: *KeyIndex, alloc: std.mem.Allocator, i: usize, first: []const u32) KError!u32 {
        const key = readKey(self.data, self.dtype, i);
        var slot = self.probe(key, first);
        if (slot.* != empty) return slot.*;
        if (first.len >= self.slots.len - self.slots.len / 4) {
            try self.grow(alloc, first);
            slot = self.probe(key, first);
        }
        slot.* = @intCast(first.len);
        return slot.*;
    }
};

fn readKey(data: [*]const u8, dtype: DType, i: usize) u64 {
    return switch (dtype) {
        .i16 => @as([*]const u16, @ptrCast(@alignCast(data)))[i],
        .i32, .sym => @as([*]const u32, @ptrCast(@alignCast(data)))[i],
        .i64 => @as([*]const u64, @ptrCast(@alignCast(data)))[i],
        .f16 => canonicalFloatKey(f32, u32, @floatCast(@as([*]const f16, @ptrCast(@alignCast(data)))[i])),
        .bf16 => canonicalFloatKey(f32, u32, heap_mod.bf16ToF32(@as([*]const u16, @ptrCast(@alignCast(data)))[i])),
        .f32 => canonicalFloatKey(f32, u32, @as([*]const f32, @ptrCast(@alignCast(data)))[i]),
        .f64 => canonicalFloatKey(f64, u64, @as([*]const f64, @ptrCast(@alignCast(data)))[i]),
        else => unreachable,
    };
}

/// `haystack ? queries` on rank-1 numeric/byte vectors -> `i32` indices (`len` on miss).
/// Byte types use a 256-entry table. Wider types index the first matching row.
pub fn findVector(heap: *Heap, haystack_hdr: *const ObjHeader, queries_hdr: *const ObjHeader) KError!Value {
    if (haystack_hdr.rank != 1 or queries_hdr.rank != 1) return error.Rank;
    if (haystack_hdr.dtype != queries_hdr.dtype) return error.Type;
    const hlen = array_mod.arrayLen(haystack_hdr);
    const qlen = array_mod.arrayLen(queries_hdr);
    if (hlen > std.math.maxInt(i32)) return error.Unsupported;

    const out = try heap.allocDense(.i32, qlen, null);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.i32);
    const not_found: i32 = @intCast(hlen);

    if (haystack_hdr.kind == .range_array) {
        const r: *const RangeArray = @fieldParentPtr("header", haystack_hdr);
        var buf: [chunk_len]i64 = undefined;
        var base: usize = 0;
        while (base < qlen) : (base += chunk_len) {
            const chunk = buf[0..@min(chunk_len, qlen - base)];
            loadChunk(i64, queries_hdr, base, chunk);
            for (chunk, dst[base..][0..chunk.len]) |q, *d| {
                // Unsigned distance in the direction of the progression.
                const delta: u64 = @bitCast(if (r.step < 0) r.start -% q else q -% r.start);
                const step = @abs(r.step);
                d.* = if (hlen == 0) not_found else if (step == 0)
                    (if (delta == 0) @as(i32, 0) else not_found)
                else if (delta / step < hlen and delta % step == 0)
                    @intCast(delta / step)
                else
                    not_found;
            }
        }
        return Value.obj(&out.header);
    }

    const hay_dense = try array_mod.ensureDense(heap, @constCast(haystack_hdr));
    defer heap.releaseHeader(&hay_dense.header);
    const qry_dense = try array_mod.ensureDense(heap, @constCast(queries_hdr));
    defer heap.releaseHeader(&qry_dense.header);

    switch (hay_dense.header.dtype) {
        .u8, .i8 => {
            hay_dense.syncToHost();
            qry_dense.syncToHost();
            const hay = (hay_dense.rawBytesConst() + heap_mod.dense_payload_offset)[0..hlen];
            const qry = (qry_dense.rawBytesConst() + heap_mod.dense_payload_offset)[0..qlen];
            var lut: [256]i32 = undefined;
            @memset(&lut, not_found);
            for (hay, 0..) |b, i| {
                if (lut[b] == not_found) lut[b] = @intCast(i);
            }
            for (qry, dst) |q, *d| d.* = lut[q];
        },
        .i16, .i32, .sym, .i64, .f16, .bf16, .f32, .f64 => {
            try findFirstRows(heap.backing, hay_dense, qry_dense, dst, not_found);
        },
        else => return error.Type,
    }
    return Value.obj(&out.header);
}

// Merge ordered probes without a hash table. Leave the cursor at the first
// equal key so duplicates on either side retain first-match semantics.
fn orderedFind(comptime T: type, hay: []const T, queries: []const T, dst: []i32, missing: i32) bool {
    if (hay.len < 1024 or queries.len == 0 or hay[0] > hay[hay.len - 1]) return false;
    const span = hay[hay.len - 1] -% hay[0];
    // A sample can rule out a merge but never proves ordering.
    const few = queries.len < hay.len / 64;
    var consecutive = span == hay.len - 1;
    if (!consecutive and !few) {
        for (1..@min(queries.len, 16)) |i| if (queries[i] < queries[i - 1]) return false;
    }
    if (hay[hay.len - 2] > hay[hay.len - 1]) return false;
    for (hay[1..], hay[0 .. hay.len - 1]) |key, prev| {
        if (key < prev) return false;
        if (key == prev) consecutive = false;
    }
    if (consecutive) {
        for (queries, dst) |q, *d| {
            const i = q -% hay[0];
            d.* = if (i >= 0 and i <= span) @intCast(i) else missing;
        }
        return true;
    }
    if (few) {
        for (queries, dst) |q, *d| {
            var lo: usize = 0;
            var hi: usize = hay.len;
            while (lo < hi) {
                const m = lo + (hi - lo) / 2;
                if (hay[m] < q) lo = m + 1 else hi = m;
            }
            d.* = if (lo < hay.len and hay[lo] == q) @intCast(lo) else missing;
        }
        return true;
    }
    var i: usize = 0;
    var last = queries[0];
    for (queries, dst) |q, *d| {
        if (q < last) return false;
        last = q;
        while (i < hay.len and hay[i] < q) i += 1;
        d.* = if (i < hay.len and hay[i] == q) @intCast(i) else missing;
    }
    return true;
}

/// Homogeneous vector find and single-key left joins share first-match
/// semantics. The caller chooses its own sentinel for unmatched rows.
pub noinline fn findFirstRows(alloc: std.mem.Allocator, hay_dense: *const DenseHeader, qry_dense: *const DenseHeader, dst: []i32, not_found: i32) KError!void {
    std.debug.assert(hay_dense.header.dtype == qry_dense.header.dtype);
    std.debug.assert(dst.len == qry_dense.len and hay_dense.len <= std.math.maxInt(i32));
    switch (hay_dense.header.dtype) {
        inline .i32, .i64 => |dt| if (orderedFind(dt.ElemType(), hay_dense.payloadConst(dt), qry_dense.payloadConst(dt), dst, not_found)) return,
        else => {},
    }
    const map = try KeyIndex.init(alloc, hay_dense, .rows);
    defer map.deinit(alloc);
    for (0..hay_dense.len) |i| _ = map.firstRow(i);
    qry_dense.syncToHost();
    const qry = qry_dense.rawBytesConst() + heap_mod.dense_payload_offset;
    for (dst, 0..) |*d, i| {
        const row = map.probe(readKey(qry, map.dtype, i), null).*;
        d.* = if (row == KeyIndex.empty) not_found else @intCast(row);
    }
}

inline fn canonicalFloatKey(comptime T: type, comptime Bits: type, x: T) Bits {
    if (std.math.isNan(x)) return if (T == f32) value_mod.float32_null_bits else value_mod.float_null_bits;
    if (x == 0) return 0; // canonicalize -0.0 == +0.0
    return @bitCast(x);
}

// ---------------------------------------------------------------------------
// 2D Float Matmul (Zero-Copy Transpose Detection -> Accelerate BLAS / SIMD)
// ---------------------------------------------------------------------------

const Matrix2DSource = struct {
    data_offset: usize,
    base: *const DenseHeader,
    batch: usize = 1,
    batch_stride: usize = 0,
    rows: usize,
    cols: usize,
    ld: usize,
    trans: bool,
};

fn inspectMatrix2D(comptime dt: DType, hdr: *const ObjHeader) ?Matrix2DSource {
    if (hdr.dtype != dt or hdr.rank < 2) return null;
    const r: usize = hdr.rank;
    switch (hdr.kind) {
        .dense_array => {
            const dense: *const DenseHeader = @fieldParentPtr("header", hdr);
            const dims = dense.shape.?.dims[0..r];
            const rows = dims[r - 2];
            const cols = dims[r - 1];
            var batch: usize = 1;
            for (dims[0 .. r - 2]) |d| batch *= d;
            return .{
                .data_offset = 0,
                .base = dense,
                .batch = batch,
                .batch_stride = rows * cols,
                .rows = rows,
                .cols = cols,
                .ld = cols,
                .trans = false,
            };
        },
        .strided_view => {
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            const rows = view.shape[r - 2];
            const cols = view.shape[r - 1];
            const s_r = view.strides[r - 2];
            const s_c = view.strides[r - 1];
            var ld: usize = 0;
            var trans = false;
            if (s_c == 1 and s_r >= @as(isize, @intCast(cols))) {
                ld = @intCast(s_r);
                trans = false;
            } else if (s_r == 1 and s_c >= @as(isize, @intCast(rows))) {
                ld = @intCast(s_c);
                trans = true;
            } else {
                return null;
            }
            const mat_elems = rows * cols;
            var batch: usize = 1;
            if (r > 2) {
                var expected_stride: isize = @intCast(mat_elems);
                var di: usize = r - 2;
                while (di > 0) {
                    di -= 1;
                    const dim = view.shape[di];
                    if (dim > 1 and view.strides[di] != expected_stride) return null;
                    batch *= dim;
                    expected_stride *= @intCast(dim);
                }
            }
            return .{
                .data_offset = view.elem_offset,
                .base = view.base,
                .batch = batch,
                .batch_stride = mat_elems,
                .rows = rows,
                .cols = cols,
                .ld = ld,
                .trans = trans,
            };
        },
        else => return null,
    }
}

pub fn matmul2D(heap: *Heap, left_hdr: *const ObjHeader, right_hdr: *const ObjHeader) KError!Value {
    return matmul2DWithGpu(heap, null, null, left_hdr, right_hdr);
}

pub fn matmul2DWithGpu(heap: *Heap, gpu: ?*gpu_mod.GpuContext, pool: ?*MorselPool, left_hdr: *const ObjHeader, right_hdr: *const ObjHeader) KError!Value {
    if (left_hdr.rank < 2 or right_hdr.rank < 2) return error.Rank;
    if (!left_hdr.dtype.isFloat() or left_hdr.dtype != right_hdr.dtype) return error.Type;

    // Weight-broadcast batched matmul: `[...batch..., M, K] @ [K, N] -> [...batch..., M, N]`
    // Flattens into ONE contiguous 2D GEMM `[batch*M, K] @ [K, N]` (CPU/Metal/CUDA/ROCm/TPU).
    const is_weight_bcast = left_hdr.rank >= 3 and right_hdr.rank == 2;
    if (!is_weight_bcast and left_hdr.rank != right_hdr.rank) return error.Rank;

    var l_buf: [1]usize = undefined;
    var r_buf: [1]usize = undefined;
    const l_dims = array_mod.arrayDims(left_hdr, &l_buf);
    const r_dims = array_mod.arrayDims(right_hdr, &r_buf);
    const out_rank: usize = l_dims.len;
    var batch: usize = 1;
    var out_dims_buf: [heap_mod.max_rank]usize = undefined;
    for (0..out_rank - 2) |i| {
        if (!is_weight_bcast and l_dims[i] != r_dims[i]) return error.Length;
        out_dims_buf[i] = l_dims[i];
        batch = std.math.mul(usize, batch, l_dims[i]) catch return error.OutOfMemory;
    }
    const m_dim = l_dims[out_rank - 2];
    const k_dim = l_dims[out_rank - 1];
    const rk_dim = r_dims[r_dims.len - 2];
    const n_dim = r_dims[r_dims.len - 1];
    if (k_dim != rk_dim) return error.Length;
    out_dims_buf[out_rank - 2] = m_dim;
    out_dims_buf[out_rank - 1] = n_dim;
    const out_dims = out_dims_buf[0..out_rank];
    const out_total = std.math.mul(usize, batch, std.math.mul(usize, m_dim, n_dim) catch return error.OutOfMemory) catch return error.OutOfMemory;

    return switch (left_hdr.dtype) {
        inline .f32, .f64 => |dt| blk: {
            const T = dt.ElemType();
            var l_owned: ?*DenseHeader = null;
            defer if (l_owned) |d| heap.releaseHeader(&d.header);
            var r_owned: ?*DenseHeader = null;
            defer if (r_owned) |d| heap.releaseHeader(&d.header);

            const la = if (is_weight_bcast) mat: {
                const d = try array_mod.ensureDense(heap, @constCast(left_hdr));
                l_owned = d;
                break :mat Matrix2DSource{
                    .data_offset = 0,
                    .base = d,
                    .batch = 1,
                    .batch_stride = 0,
                    .rows = batch * m_dim,
                    .cols = k_dim,
                    .ld = k_dim,
                    .trans = false,
                };
            } else (inspectMatrix2D(dt, left_hdr) orelse mat: {
                const d = try array_mod.ensureDense(heap, @constCast(left_hdr));
                l_owned = d;
                break :mat inspectMatrix2D(dt, &d.header).?;
            });
            const rb = inspectMatrix2D(dt, right_hdr) orelse mat: {
                const d = try array_mod.ensureDense(heap, @constCast(right_hdr));
                r_owned = d;
                break :mat inspectMatrix2D(dt, &d.header).?;
            };

            const eff_batch: usize = if (is_weight_bcast) 1 else batch;
            const eff_m: usize = if (is_weight_bcast) batch * m_dim else m_dim;

            const out = try heap.allocDense(dt, out_total, out_dims);
            errdefer heap.releaseHeader(&out.header);

            // Resident async GEMM (CUDA/ROCm/TPU/Metal): dispatch BEFORE touching host slices so chained ops stay in one stream / command buffer!
            if (comptime gpu_mod.is_gpu_host) {
                if (gpu) |g| {
                    const a_cols = if (la.trans) eff_m else k_dim;
                    const b_cols = if (rb.trans) k_dim else n_dim;
                    const mn = std.math.mul(usize, eff_m, n_dim) catch std.math.maxInt(usize);
                    const mnk = std.math.mul(usize, mn, k_dim) catch std.math.maxInt(usize);
                    const ops = std.math.mul(usize, eff_batch, mnk) catch std.math.maxInt(usize);
                    const any_resident = la.base.header.flags.gpu_cached or rb.base.header.flags.gpu_cached;
                    if ((any_resident or ops >= g.matmulMinOps(T)) and la.data_offset == 0 and la.ld == a_cols and rb.data_offset == 0 and rb.ld == b_cols) {
                        if (g.matmulBatchedResident(T, la.base, rb.base, out, eff_batch, eff_m, n_dim, k_dim, la.trans, rb.trans)) {
                            break :blk Value.obj(&out.header);
                        }
                    }
                }
            }

            const a_slice = la.base.payloadConst(dt)[la.data_offset..];
            const b_slice = rb.base.payloadConst(dt)[rb.data_offset..];
            const c_slice = out.payloadMut(dt);

            if (eff_batch == 1) {
                if (gpu) |g| {
                    const ops = std.math.mul(usize, std.math.mul(usize, eff_m, n_dim) catch std.math.maxInt(usize), k_dim) catch std.math.maxInt(usize);
                    if (ops >= g.matmulMinOps(T)) {
                        if (comptime dt == .f32) {
                            if (g.matmulF32NoCopy(
                                eff_m,
                                n_dim,
                                k_dim,
                                a_slice,
                                la.ld,
                                la.trans,
                                b_slice,
                                rb.ld,
                                rb.trans,
                                c_slice,
                                n_dim,
                                denseNoCopySpan(la.base, la.data_offset, 4),
                                denseNoCopySpan(rb.base, rb.data_offset, 4),
                                denseNoCopySpan(out, 0, 4),
                            )) {
                                break :blk Value.obj(&out.header);
                            }
                        } else if (comptime dt == .f64 and gpu_mod.is_cuda) {
                            if (g.matmulF64(
                                eff_m,
                                n_dim,
                                k_dim,
                                a_slice,
                                la.ld,
                                la.trans,
                                b_slice,
                                rb.ld,
                                rb.trans,
                                c_slice,
                                n_dim,
                            )) {
                                break :blk Value.obj(&out.header);
                            }
                        }
                    }
                }
                blas_mod.matmulWithPool(T, pool, eff_m, n_dim, k_dim, a_slice, la.ld, la.trans, b_slice, rb.ld, rb.trans, c_slice, n_dim);
            } else if ((comptime morsel_mod.supported) and pool != null and eff_batch >= 2 and eff_batch * eff_m * n_dim * k_dim >= 262_144) {
                const Ctx = struct {
                    a: []const T,
                    b: []const T,
                    c: []T,
                    sa: usize,
                    sb: usize,
                    sc: usize,
                    m: usize,
                    n: usize,
                    k: usize,
                    lda: usize,
                    ldb: usize,
                    ta: bool,
                    tb: bool,
                };
                const worker = struct {
                    fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                        for (r.start..r.end) |bi| {
                            blas_mod.matmulWithPool(T, null, ctx.m, ctx.n, ctx.k, ctx.a[bi * ctx.sa ..], ctx.lda, ctx.ta, ctx.b[bi * ctx.sb ..], ctx.ldb, ctx.tb, ctx.c[bi * ctx.sc ..], ctx.n);
                        }
                    }
                }.run;
                _ = pool.?.run(eff_batch, 1, 2, Ctx{
                    .a = a_slice,
                    .b = b_slice,
                    .c = c_slice,
                    .sa = la.batch_stride,
                    .sb = rb.batch_stride,
                    .sc = m_dim * n_dim,
                    .m = m_dim,
                    .n = n_dim,
                    .k = k_dim,
                    .lda = la.ld,
                    .ldb = rb.ld,
                    .ta = la.trans,
                    .tb = rb.trans,
                }, worker);
            } else {
                const sc = m_dim * n_dim;
                for (0..eff_batch) |bi| {
                    blas_mod.matmulWithPool(T, null, m_dim, n_dim, k_dim, a_slice[bi * la.batch_stride ..], la.ld, la.trans, b_slice[bi * rb.batch_stride ..], rb.ld, rb.trans, c_slice[bi * sc ..], n_dim);
                }
            }
            break :blk Value.obj(&out.header);
        },
        inline .f16, .bf16 => |dt| blk: {
            const T = dt.ElemType();
            var l_owned: ?*DenseHeader = null;
            defer if (l_owned) |d| heap.releaseHeader(&d.header);
            var r_owned: ?*DenseHeader = null;
            defer if (r_owned) |d| heap.releaseHeader(&d.header);

            const la = if (is_weight_bcast) mat: {
                const d = try array_mod.ensureDense(heap, @constCast(left_hdr));
                l_owned = d;
                break :mat Matrix2DSource{
                    .data_offset = 0,
                    .base = d,
                    .batch = 1,
                    .batch_stride = 0,
                    .rows = batch * m_dim,
                    .cols = k_dim,
                    .ld = k_dim,
                    .trans = false,
                };
            } else (inspectMatrix2D(dt, left_hdr) orelse mat: {
                const d = try array_mod.ensureDense(heap, @constCast(left_hdr));
                l_owned = d;
                break :mat inspectMatrix2D(dt, &d.header).?;
            });
            const rb = inspectMatrix2D(dt, right_hdr) orelse mat: {
                const d = try array_mod.ensureDense(heap, @constCast(right_hdr));
                r_owned = d;
                break :mat inspectMatrix2D(dt, &d.header).?;
            };

            const eff_batch: usize = if (is_weight_bcast) 1 else batch;
            const eff_m: usize = if (is_weight_bcast) batch * m_dim else m_dim;

            const out = try heap.allocDense(dt, out_total, out_dims);
            errdefer heap.releaseHeader(&out.header);

            // Native half-precision Tensor Core / MPS / TPU MXU (batched or 2D) GEMM:
            // `T == f16` -> FP16, `T == u16` -> BF16 (accumulated in FP32, stored as `dt`).
            if (comptime gpu_mod.is_gpu_host) {
                if (gpu) |g| {
                    const a_cols = if (la.trans) eff_m else k_dim;
                    const b_cols = if (rb.trans) k_dim else n_dim;
                    const mn = std.math.mul(usize, eff_m, n_dim) catch std.math.maxInt(usize);
                    const mnk = std.math.mul(usize, mn, k_dim) catch std.math.maxInt(usize);
                    const ops = std.math.mul(usize, eff_batch, mnk) catch std.math.maxInt(usize);
                    const any_resident = la.base.header.flags.gpu_cached or rb.base.header.flags.gpu_cached;
                    if ((any_resident or ops >= g.matmulMinOps(T)) and la.data_offset == 0 and la.ld == a_cols and rb.data_offset == 0 and rb.ld == b_cols) {
                        if (g.matmulBatchedResident(T, la.base, rb.base, out, eff_batch, eff_m, n_dim, k_dim, la.trans, rb.trans)) {
                            break :blk Value.obj(&out.header);
                        }
                    }
                }
            }

            // CPU fallback: unpack per-batch A & B into reusable temporary f32 buffers, run BLAS sgemm, pack back to `dt`.
            const a_rows_phys = if (la.trans) k_dim else eff_m;
            const a_cols_phys = if (la.trans) eff_m else k_dim;
            const b_rows_phys = if (rb.trans) n_dim else k_dim;
            const b_cols_phys = if (rb.trans) k_dim else n_dim;
            const a_src_all = la.base.payloadConst(dt)[la.data_offset..];
            const b_src_all = rb.base.payloadConst(dt)[rb.data_offset..];
            const a_f32 = try heap.backing.alloc(f32, a_rows_phys * a_cols_phys);
            defer heap.backing.free(a_f32);
            const b_f32 = try heap.backing.alloc(f32, b_rows_phys * b_cols_phys);
            defer heap.backing.free(b_f32);
            const c_f32 = try heap.backing.alloc(f32, eff_m * n_dim);
            defer heap.backing.free(c_f32);
            const c_dst_all = out.payloadMut(dt);

            for (0..eff_batch) |bi| {
                const a_src = a_src_all[bi * la.batch_stride ..];
                const b_src = b_src_all[bi * rb.batch_stride ..];
                for (0..a_rows_phys) |r| {
                    for (0..a_cols_phys) |c| {
                        const v = a_src[r * la.ld + c];
                        a_f32[r * a_cols_phys + c] = if (comptime dt == .f16) @floatCast(v) else heap_mod.bf16ToF32(v);
                    }
                }
                for (0..b_rows_phys) |r| {
                    for (0..b_cols_phys) |c| {
                        const v = b_src[r * rb.ld + c];
                        b_f32[r * b_cols_phys + c] = if (comptime dt == .f16) @floatCast(v) else heap_mod.bf16ToF32(v);
                    }
                }
                blas_mod.matmulWithPool(f32, if (eff_batch == 1) pool else null, eff_m, n_dim, k_dim, a_f32, a_cols_phys, la.trans, b_f32, b_cols_phys, rb.trans, c_f32, n_dim);
                const c_dst = c_dst_all[bi * (eff_m * n_dim) .. (bi + 1) * (eff_m * n_dim)];
                for (c_f32, c_dst) |v, *d| {
                    d.* = if (comptime dt == .f16) @floatCast(v) else heap_mod.f32ToBf16(v);
                }
            }
            break :blk Value.obj(&out.header);
        },
        else => unreachable,
    };
}

fn denseNoCopySpan(dense: *const DenseHeader, elem_offset: usize, elem_size: usize) gpu_mod.NoCopySpan {
    return .{
        .base = @constCast(dense.rawBytesConst()),
        .total_bytes = DenseHeader.allocTotalBytes(dense.cap_bytes),
        .offset = heap_mod.dense_payload_offset + elem_offset * elem_size,
    };
}

fn inspectRowListDType(hdr: *const ObjHeader) ?struct { dt: DType, rows: usize, cols: usize } {
    if (hdr.kind != .dense_array or hdr.dtype != .val or hdr.rank != 1) return null;
    const d: *const DenseHeader = @fieldParentPtr("header", hdr);
    const rows = d.len;
    if (rows == 0) return null;
    const slots = d.payloadConst(.val);
    if (!slots[0].isObj()) return null;
    const h0 = slots[0].asObj();
    if ((h0.kind != .dense_array and h0.kind != .strided_view) or h0.rank != 1 or !h0.dtype.isFloat()) return null;
    const dt = h0.dtype;
    const cols = array_mod.arrayLen(h0);
    if (cols == 0) return null;
    for (slots[1..]) |sv| {
        if (!sv.isObj()) return null;
        const rh = sv.asObj();
        if ((rh.kind != .dense_array and rh.kind != .strided_view) or rh.rank != 1 or rh.dtype != dt) return null;
        if (array_mod.arrayLen(rh) != cols) return null;
    }
    return .{ .dt = dt, .rows = rows, .cols = cols };
}

fn packRowListToDense2D(heap: *Heap, dt: DType, hdr: *const ObjHeader, rows: usize, cols: usize) KError!*DenseHeader {
    const dims = [_]usize{ rows, cols };
    const packed_mat = try heap.allocDense(dt, rows * cols, &dims);
    errdefer heap.releaseHeader(&packed_mat.header);
    const d: *const DenseHeader = @fieldParentPtr("header", hdr);
    const slots = d.payloadConst(.val);
    const eb = dt.elemBytes();
    const row_bytes = cols * eb;
    const dst_base = packed_mat.rawBytes() + heap_mod.dense_payload_offset;
    for (slots, 0..) |sv, r| {
        const rh = sv.asObj();
        const row_dense = try array_mod.ensureDense(heap, @constCast(rh));
        defer heap.releaseHeader(&row_dense.header);
        row_dense.syncToHost();
        const src_bytes = (row_dense.rawBytesConst() + heap_mod.dense_payload_offset)[0..row_bytes];
        @memcpy(dst_base[r * row_bytes .. (r + 1) * row_bytes], src_bytes);
    }
    return packed_mat;
}

/// Fused matrix multiplication on K's explicit `.val` list-of-rows representation (`(+/*)\:[A; B]`).
/// Packs rows into temporary rank-2 `DenseHeader`s and delegates to `matmul2DWithGpu`.
pub fn tryMatmulRowLists(
    heap: *Heap,
    gpu: ?*gpu_mod.GpuContext,
    pool: ?*MorselPool,
    left_hdr: *const ObjHeader,
    right_hdr: *const ObjHeader,
) KError!?Value {
    const la_meta = inspectRowListDType(left_hdr) orelse return null;
    const rb_meta = inspectRowListDType(right_hdr) orelse return null;
    if (la_meta.dt != rb_meta.dt or la_meta.cols != rb_meta.rows) return null;

    const m = la_meta.rows;
    const k = la_meta.cols;
    const n = rb_meta.cols;

    const a_mat = try packRowListToDense2D(heap, la_meta.dt, left_hdr, m, k);
    defer heap.releaseHeader(&a_mat.header);
    const b_mat = try packRowListToDense2D(heap, rb_meta.dt, right_hdr, k, n);
    defer heap.releaseHeader(&b_mat.header);

    const c_val = try matmul2DWithGpu(heap, gpu, pool, &a_mat.header, &b_mat.header);
    defer heap.release(c_val);

    const out_list = try array_mod.initDense(heap, .val, m);
    errdefer heap.release(out_list);
    const out_slots = @as(*DenseHeader, @fieldParentPtr("header", out_list.asObj())).payloadMut(.val);
    @memset(out_slots, Value.nil());
    for (0..m) |r| {
        out_slots[r] = try array_mod.getAxis0Item(heap, c_val.asObj(), r);
    }
    return out_list;
}

// ---------------------------------------------------------------------------
// 2D Row Reductions, Argmax/Argmin & Row/Column Broadcasting
// ---------------------------------------------------------------------------

fn argmaxContiguousSlice(comptime T: type, slice: []const T, descending: bool) i32 {
    if (slice.len == 0) return 0;
    const is_float = @typeInfo(T) == .float;
    var best_idx: usize = 0;
    var best: T = slice[0];
    var i: usize = 1;

    if (comptime is_float) {
        // Match K `grade_down`/`grade_up` NaN ordering: NaN is smallest (first in asc, last in desc).
        if (!descending) {
            if (best != best) return 0;
            while (i < slice.len) : (i += 1) {
                const v = slice[i];
                if (v != v) return @intCast(i);
                if (v < best) {
                    best = v;
                    best_idx = i;
                }
            }
            return @intCast(best_idx);
        }
        // Descending: skip leading NaNs unless entire row is NaN
        while (best != best and i < slice.len) : (i += 1) {
            if (slice[i] == slice[i]) {
                best = slice[i];
                best_idx = i;
            }
        }
        if (best != best) return 0;
        const lanes = simdLanes(T);
        const Vec = @Vector(lanes, T);
        while (i + lanes <= slice.len) : (i += lanes) {
            const v: Vec = slice[i..][0..lanes].*;
            const vbest: Vec = @splat(best);
            if (@reduce(.Or, v > vbest)) {
                for (0..lanes) |k| {
                    const x = slice[i + k];
                    if (x > best) {
                        best = x;
                        best_idx = i + k;
                    }
                }
            }
        }
        while (i < slice.len) : (i += 1) {
            const v = slice[i];
            if (v > best) {
                best = v;
                best_idx = i;
            }
        }
        return @intCast(best_idx);
    }

    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    while (i + lanes <= slice.len) : (i += lanes) {
        const v: Vec = slice[i..][0..lanes].*;
        const vbest: Vec = @splat(best);
        const hit = if (descending) @reduce(.Or, v > vbest) else @reduce(.Or, v < vbest);
        if (hit) {
            for (0..lanes) |k| {
                const x = slice[i + k];
                if (if (descending) x > best else x < best) {
                    best = x;
                    best_idx = i + k;
                }
            }
        }
    }
    while (i < slice.len) : (i += 1) {
        const v = slice[i];
        if (if (descending) v > best else v < best) {
            best = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

fn reduceContiguousIntSlice(comptime T: type, comptime op: ReduceOp, slice: []const T) i64 {
    if (comptime op == .sum) {
        var acc: i64 = 0;
        for (slice) |v| acc +%= @as(i64, v);
        return acc;
    }
    var acc: T = slice[0];
    for (slice[1..]) |v| {
        acc = if (op == .min) @min(acc, v) else @max(acc, v);
    }
    return @as(i64, acc);
}

/// Contiguous/strided 2D axis-1 row reduction: `(M, N) -> (M,)`.
/// Powers idiomatic `+/ 'z`, `|/ 'z`, `&/ 'z` without boxing row views.
pub noinline fn reduceRows2D(
    heap: *Heap,
    pool: ?*MorselPool,
    op: ReduceOp,
    hdr: *const ObjHeader,
) KError!Value {
    if (hdr.rank < 2) return error.Rank;
    var s_buf: [1]usize = undefined;
    const dims = array_mod.arrayDims(hdr, &s_buf);
    const cols = dims[dims.len - 1];
    if (cols == 0) return error.Domain;
    var rows: usize = 1;
    for (dims[0 .. dims.len - 1]) |d| rows *= d;
    const out_dims: ?[]const usize = if (dims.len > 2) dims[0 .. dims.len - 1] else null;

    if (hdr.dtype.isFloat()) {
        const work_dt: DType = if (hdr.dtype == .f64) .f64 else .f32;
        return switch (work_dt) {
            inline .f32, .f64 => |dt| blk: {
                const T = dt.ElemType();
                const out = try heap.allocDense(dt, rows, out_dims);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(dt);

                if (array_mod.contiguousSlice(dt, hdr)) |src| {
                    if ((comptime morsel_mod.supported) and pool != null and rows * cols >= parallel_min_len and rows >= 8) {
                        const Ctx = struct { src: []const T, dst: []T, cols: usize, op: ReduceOp };
                        const worker = struct {
                            fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                                for (r.start..r.end) |row| {
                                    ctx.dst[row] = reduceFloatSliceDispatch(T, ctx.op, ctx.src[row * ctx.cols .. (row + 1) * ctx.cols]);
                                }
                            }
                        }.run;
                        const grain = @max(@as(usize, 1), 65536 / @max(cols, 1));
                        _ = pool.?.run(rows, grain, 8, Ctx{ .src = src, .dst = dst, .cols = cols, .op = op }, worker);
                    } else {
                        for (0..rows) |row| {
                            dst[row] = reduceFloatSliceDispatch(T, op, src[row * cols .. (row + 1) * cols]);
                        }
                    }
                    break :blk Value.obj(&out.header);
                }

                var buf: [chunk_len]T = undefined;
                for (0..rows) |row| {
                    var acc: T = if (op == .sum) 0 else if (op == .min) std.math.inf(T) else -std.math.inf(T);
                    var c: usize = 0;
                    while (c < cols) : (c += chunk_len) {
                        const cnt = @min(chunk_len, cols - c);
                        loadChunk(T, hdr, row * cols + c, buf[0..cnt]);
                        const rval = reduceFloatSliceDispatch(T, op, buf[0..cnt]);
                        acc = switch (op) {
                            .sum => acc + rval,
                            .min => floatExtreme(true, acc, rval),
                            .max => floatExtreme(false, acc, rval),
                        };
                    }
                    dst[row] = acc;
                }
                break :blk Value.obj(&out.header);
            },
            else => unreachable,
        };
    }

    if (hdr.dtype.isSignedInt()) {
        const out_dt: DType = if (op == .sum) .i64 else hdr.dtype;
        const out = try heap.allocDense(out_dt, rows, out_dims);
        errdefer heap.releaseHeader(&out.header);
        var buf: [chunk_len]i64 = undefined;
        for (0..rows) |row| {
            var acc: i64 = if (op == .sum) 0 else if (op == .min) std.math.maxInt(i64) else std.math.minInt(i64);
            var c: usize = 0;
            while (c < cols) : (c += chunk_len) {
                const cnt = @min(chunk_len, cols - c);
                loadChunk(i64, hdr, row * cols + c, buf[0..cnt]);
                if (hdr.dtype == .i64 and hasNull(buf[0..cnt])) {
                    acc = value_mod.int_null;
                    break;
                }
                for (buf[0..cnt]) |v| {
                    acc = switch (op) {
                        .sum => acc +% v,
                        .min => @min(acc, v),
                        .max => @max(acc, v),
                    };
                }
            }
            switch (out_dt) {
                .i8 => out.payloadMut(.i8)[row] = @intCast(acc),
                .i16 => out.payloadMut(.i16)[row] = @intCast(acc),
                .i32 => out.payloadMut(.i32)[row] = @intCast(acc),
                .i64 => out.payloadMut(.i64)[row] = acc,
                else => unreachable,
            }
        }
        return Value.obj(&out.header);
    }
    return error.Type;
}

/// Contiguous/strided 2D axis-1 row argmax (`descending = true`) / argmin (`descending = false`).
/// Powers idiomatic `(*>)'z`, `{*>x}'z`, `(*<)'z`, `{*<x}'z` in O(M*N) without sorting!
pub fn argmaxRows2D(
    heap: *Heap,
    pool: ?*MorselPool,
    descending: bool,
    hdr: *const ObjHeader,
) KError!Value {
    if (hdr.rank < 2) return error.Rank;
    var s_buf: [1]usize = undefined;
    const dims = array_mod.arrayDims(hdr, &s_buf);
    const cols = dims[dims.len - 1];
    if (cols == 0 or cols > std.math.maxInt(i32)) return error.Domain;
    var rows: usize = 1;
    for (dims[0 .. dims.len - 1]) |d| rows *= d;
    const out_dims: ?[]const usize = if (dims.len > 2) dims[0 .. dims.len - 1] else null;

    const out = try heap.allocDense(.i32, rows, out_dims);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.i32);

    if (hdr.dtype.isFloat()) {
        switch (hdr.dtype) {
            inline .f32, .f64 => |dt| {
                const T = dt.ElemType();
                if (array_mod.contiguousSlice(dt, hdr)) |src| {
                    if ((comptime morsel_mod.supported) and pool != null and rows * cols >= parallel_min_len and rows >= 8) {
                        const Ctx = struct { src: []const T, dst: []i32, cols: usize, desc: bool };
                        const worker = struct {
                            fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                                for (r.start..r.end) |row| {
                                    ctx.dst[row] = argmaxContiguousSlice(T, ctx.src[row * ctx.cols .. (row + 1) * ctx.cols], ctx.desc);
                                }
                            }
                        }.run;
                        const grain = @max(@as(usize, 1), 65536 / @max(cols, 1));
                        _ = pool.?.run(rows, grain, 8, Ctx{ .src = src, .dst = dst, .cols = cols, .desc = descending }, worker);
                    } else {
                        for (0..rows) |row| {
                            dst[row] = argmaxContiguousSlice(T, src[row * cols .. (row + 1) * cols], descending);
                        }
                    }
                    return Value.obj(&out.header);
                }
            },
            else => {},
        }
        var buf: [chunk_len]f64 = undefined;
        for (0..rows) |row| {
            var best_idx: usize = 0;
            var best: f64 = 0;
            var have_best = false;
            var c: usize = 0;
            while (c < cols) : (c += chunk_len) {
                const cnt = @min(chunk_len, cols - c);
                loadChunk(f64, hdr, row * cols + c, buf[0..cnt]);
                for (0..cnt) |k| {
                    const v = buf[k];
                    if (!have_best) {
                        best = v;
                        best_idx = c + k;
                        have_best = true;
                        if (!descending and best != best) break;
                    } else if (!descending) {
                        if (best != best) break;
                        if (v != v or v < best) {
                            best = v;
                            best_idx = c + k;
                            if (v != v) break;
                        }
                    } else if ((best != best and v == v) or (v == v and v > best)) {
                        best = v;
                        best_idx = c + k;
                    }
                }
                if (!descending and have_best and best != best) break;
            }
            dst[row] = @intCast(best_idx);
        }
        return Value.obj(&out.header);
    }

    if (hdr.dtype.isSignedInt() or hdr.dtype == .u8) {
        var buf: [chunk_len]i64 = undefined;
        for (0..rows) |row| {
            var best_idx: usize = 0;
            var best: i64 = 0;
            var have_best = false;
            var c: usize = 0;
            while (c < cols) : (c += chunk_len) {
                const cnt = @min(chunk_len, cols - c);
                loadChunk(i64, hdr, row * cols + c, buf[0..cnt]);
                for (0..cnt) |k| {
                    const v = buf[k];
                    if (!have_best or (if (descending) v > best else v < best)) {
                        best = v;
                        best_idx = c + k;
                        have_best = true;
                    }
                }
            }
            dst[row] = @intCast(best_idx);
        }
        return Value.obj(&out.header);
    }
    return error.Type;
}

noinline fn broadcast2DFloatSlice(
    comptime T: type,
    op: BinaryOp,
    m: []const T,
    v: []const T,
    d: []T,
    row_start: usize,
    row_end: usize,
    cols: usize,
    by_row: bool,
    swap: bool,
) void {
    for (row_start..row_end) |row| {
        const mr = m[row * cols .. (row + 1) * cols];
        const dr = d[row * cols .. (row + 1) * cols];
        if (by_row) {
            if (swap) simdFloatBinaryDispatch(T, op, v, mr, dr) else simdFloatBinaryDispatch(T, op, mr, v, dr);
        } else {
            simdFloatBinaryScalarDispatch(T, op, mr, v[row], swap, dr);
        }
    }
}

/// 2D broadcast `(M, N) op (M,)` (leading-axis / column broadcast, `by_row = false`)
/// or `(M, N) op\: (N,)` (trailing-axis / row bias broadcast, `by_row = true`).
pub noinline fn broadcast2DReuse(
    heap: *Heap,
    pool: ?*MorselPool,
    op: BinaryOp,
    mat_hdr: *const ObjHeader,
    vec_hdr: *const ObjHeader,
    by_row: bool,
    swap: bool,
    reuse: ?*DenseHeader,
) KError!Value {
    if (mat_hdr.rank < 2) return error.Rank;
    if (by_row and vec_hdr.rank != 1) return error.Rank;
    if (!by_row and vec_hdr.rank != mat_hdr.rank - 1) return error.Rank;
    var m_buf: [1]usize = undefined;
    const m_dims = array_mod.arrayDims(mat_hdr, &m_buf);
    const cols = m_dims[m_dims.len - 1];
    var rows: usize = 1;
    for (m_dims[0 .. m_dims.len - 1]) |d| rows *= d;
    const vlen = array_mod.arrayLen(vec_hdr);
    const expected = if (by_row) cols else rows;
    if (vlen != expected) return error.Length;

    const total = rows * cols;
    const target_dt = try commonNumericDType(mat_hdr.dtype, vec_hdr.dtype, op);
    const can_reuse = blk_r: {
        const r = reuse orelse break :blk_r false;
        if (r.header.dtype != target_dt or r.header.rank != mat_hdr.rank or r.len != total) break :blk_r false;
        var r_buf: [1]usize = undefined;
        break :blk_r std.mem.eql(usize, r.dimsSlice(&r_buf), m_dims);
    };
    const out = if (can_reuse) blk: {
        heap.retainHeader(&reuse.?.header);
        break :blk reuse.?;
    } else try heap.allocDense(target_dt, total, m_dims);
    errdefer heap.releaseHeader(&out.header);

    if (target_dt.isFloat()) {
        switch (target_dt) {
            inline .f32, .f64 => |dt| {
                const T = dt.ElemType();
                const dst = out.payloadMut(dt);
                if (array_mod.contiguousSlice(dt, mat_hdr)) |ms| {
                    if (array_mod.contiguousSlice(dt, vec_hdr)) |vs| {
                        if ((comptime morsel_mod.supported) and pool != null and total >= parallel_min_len and rows >= 8) {
                            const Ctx = struct { op: BinaryOp, m: []const T, v: []const T, d: []T, cols: usize, by_row: bool, swap: bool };
                            const worker = struct {
                                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                                    broadcast2DFloatSlice(T, ctx.op, ctx.m, ctx.v, ctx.d, r.start, r.end, ctx.cols, ctx.by_row, ctx.swap);
                                }
                            }.run;
                            const grain = @max(@as(usize, 1), 65536 / @max(cols, 1));
                            _ = pool.?.run(rows, grain, 8, Ctx{ .op = op, .m = ms, .v = vs, .d = dst, .cols = cols, .by_row = by_row, .swap = swap }, worker);
                        } else {
                            broadcast2DFloatSlice(T, op, ms, vs, dst, 0, rows, cols, by_row, swap);
                        }
                        return Value.obj(&out.header);
                    }
                }
                // Mixed-width or strided float fallback
                var m_chunk: [chunk_len]T = undefined;
                var v_chunk: [chunk_len]T = undefined;
                for (0..rows) |row| {
                    const row_off = row * cols;
                    if (!by_row) {
                        var sc_buf: [1]T = undefined;
                        loadChunk(T, vec_hdr, row, sc_buf[0..1]);
                        var c: usize = 0;
                        while (c < cols) : (c += chunk_len) {
                            const cnt = @min(chunk_len, cols - c);
                            loadChunk(T, mat_hdr, row_off + c, m_chunk[0..cnt]);
                            broadcast2DFloatSlice(T, op, m_chunk[0..cnt], sc_buf[0..1], dst[row_off + c .. row_off + c + cnt], 0, 1, cnt, false, swap);
                        }
                    } else {
                        var c: usize = 0;
                        while (c < cols) : (c += chunk_len) {
                            const cnt = @min(chunk_len, cols - c);
                            loadChunk(T, mat_hdr, row_off + c, m_chunk[0..cnt]);
                            loadChunk(T, vec_hdr, c, v_chunk[0..cnt]);
                            broadcast2DFloatSlice(T, op, m_chunk[0..cnt], v_chunk[0..cnt], dst[row_off + c .. row_off + c + cnt], 0, 1, cnt, true, swap);
                        }
                    }
                }
                return Value.obj(&out.header);
            },
            else => unreachable,
        }
    }

    // Integer 2D broadcast (widens to i64 on overflow cleanly)
    const dst_i64_holder = if (target_dt == .i64) out else try heap.allocDense(.i64, total, m_dims);
    const using_temp = dst_i64_holder != out;
    errdefer if (using_temp) heap.releaseHeader(&dst_i64_holder.header);
    const dst64 = dst_i64_holder.payloadMut(.i64);
    var m_chunk: [chunk_len]i64 = undefined;
    var v_chunk: [chunk_len]i64 = undefined;
    for (0..rows) |row| {
        const row_off = row * cols;
        var sc: i64 = 0;
        if (!by_row) {
            loadChunk(i64, vec_hdr, row, v_chunk[0..1]);
            sc = v_chunk[0];
        }
        var c: usize = 0;
        while (c < cols) : (c += chunk_len) {
            const cnt = @min(chunk_len, cols - c);
            loadChunk(i64, mat_hdr, row_off + c, m_chunk[0..cnt]);
            if (by_row) loadChunk(i64, vec_hdr, c, v_chunk[0..cnt]);
            for (0..cnt) |k| {
                const a = if (swap) (if (by_row) v_chunk[k] else sc) else m_chunk[k];
                const b = if (swap) m_chunk[k] else (if (by_row) v_chunk[k] else sc);
                dst64[row_off + c + k] = try checkedInt(op, a, b);
            }
        }
    }
    if (using_temp) {
        heap.releaseHeader(&out.header);
    }
    return Value.obj(&dst_i64_holder.header);
}

// ---------------------------------------------------------------------------
// Differential Oracle, Overflow Promotion, Parallelism & OOM Tests
// ---------------------------------------------------------------------------

test "binaryArrays matches scalar oracle across edge lengths, mixed widths, views, and inline overflow promotion" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        // Non-overflowing i8 + i8 must STAY .i8 (zero promotion!)
        {
            const n_small: usize = 512;
            const x = try array_mod.initDense(&heap, .i8, n_small);
            defer heap.release(x);
            const y = try array_mod.initDense(&heap, .i8, n_small);
            defer heap.release(y);
            @memset(@as(*DenseHeader, @fieldParentPtr("header", x.asObj())).payloadMut(.i8), 3);
            @memset(@as(*DenseHeader, @fieldParentPtr("header", y.asObj())).payloadMut(.i8), 4);
            const s = try binaryArrays(&heap, .add, x.asObj(), y.asObj());
            defer heap.release(s);
            try std.testing.expectEqual(DType.i8, s.asObj().dtype);
            try std.testing.expectEqual(@as(i8, 7), array_mod.contiguousSlice(.i8, s.asObj()).?[0]);
        }

        const lengths = [_]usize{ 0, 1, 2, 7, 8, 15, 16, 31, 32, 63, 64, 65, 255, 256, 257 };
        for (lengths) |n| {
            // i8 + i8 overflowing mid-array -> automatically promotes to i16!
            const a = try array_mod.initDense(&heap, .i8, n);
            defer heap.release(a);
            const b = try array_mod.initDense(&heap, .i8, n);
            defer heap.release(b);
            const da: *DenseHeader = @fieldParentPtr("header", a.asObj());
            const db: *DenseHeader = @fieldParentPtr("header", b.asObj());
            for (0..n) |i| {
                da.payloadMut(.i8)[i] = if (i + 1 == n) 100 else @intCast(@as(i32, @intCast(i % 40)) - 20);
                db.payloadMut(.i8)[i] = if (i + 1 == n) 80 else @intCast(@as(i32, @intCast((i * 3) % 40)) - 20);
            }

            const sum = try binaryArrays(&heap, .add, a.asObj(), b.asObj());
            defer heap.release(sum);
            if (n > 0) try std.testing.expectEqual(DType.i16, sum.asObj().dtype);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, sum.asObj(), i);
                defer heap.release(got);
                const expected: i64 = @as(i64, da.payloadConst(.i8)[i]) + @as(i64, db.payloadConst(.i8)[i]);
                try std.testing.expectEqual(expected, got.asInt());
            }

            // i8 * i8 overflowing i8 -> promotes to i16
            const prod = try binaryArrays(&heap, .mul, a.asObj(), b.asObj());
            defer heap.release(prod);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, prod.asObj(), i);
                defer heap.release(got);
                const expected: i64 = @as(i64, da.payloadConst(.i8)[i]) * @as(i64, db.payloadConst(.i8)[i]);
                try std.testing.expectEqual(expected, got.asInt());
            }

            // Reversed i8 + RangeArray (mixed width + reversed view + range)
            const rev_a = try array_mod.reverseAxis0(&heap, a.asObj());
            defer heap.release(rev_a);
            const iota_r = try array_mod.initIota(&heap, n);
            defer heap.release(iota_r);
            const mixed = try binaryArrays(&heap, .add, rev_a.asObj(), iota_r.asObj());
            defer heap.release(mixed);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, mixed.asObj(), i);
                defer heap.release(got);
                const expected: i64 = @as(i64, da.payloadConst(.i8)[n - 1 - i]) + @as(i64, @intCast(i));
                try std.testing.expectEqual(expected, got.asInt());
            }

            // Compare reversed i8 < iota -> packed `.bit`
            const cmp = try compareArrays(&heap, .less, rev_a.asObj(), iota_r.asObj());
            defer heap.release(cmp);
            try std.testing.expectEqual(DType.bit, cmp.asObj().dtype);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, cmp.asObj(), i);
                const expected = @as(i64, da.payloadConst(.i8)[n - 1 - i]) < @as(i64, @intCast(i));
                try std.testing.expectEqual(expected, got.asBool());
            }
        }
    }
    try acct.expectZeroLeaks();
}

test "reduceFlat, whereBitMask, gradeVector, findVector, and matmul2D match oracle" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        // RangeArray O(1) sum/min/max
        const r = try array_mod.initRange(&heap, 10, -2, 6); // 10, 8, 6, 4, 2, 0
        defer heap.release(r);
        try std.testing.expectEqual(@as(i64, 30), (try reduceFlat(&heap, null, .sum, r.asObj())).asInt());
        try std.testing.expectEqual(@as(i64, 0), (try reduceFlat(&heap, null, .min, r.asObj())).asInt());
        try std.testing.expectEqual(@as(i64, 10), (try reduceFlat(&heap, null, .max, r.asObj())).asInt());

        // i8 256-LUT grade & find
        const bytes = try array_mod.fromSlice(&heap, .i8, &.{ 5, -10, 5, 127, -128, 0 });
        defer heap.release(bytes);
        const g_asc = try gradeVector(&heap, bytes.asObj(), true);
        defer heap.release(g_asc);
        try std.testing.expectEqualSlices(i32, &.{ 4, 1, 5, 0, 2, 3 }, array_mod.contiguousSlice(.i32, g_asc.asObj()).?);

        const g_dsc = try gradeVector(&heap, bytes.asObj(), false);
        defer heap.release(g_dsc);
        try std.testing.expectEqualSlices(i32, &.{ 3, 0, 2, 5, 1, 4 }, array_mod.contiguousSlice(.i32, g_dsc.asObj()).?);

        const q = try array_mod.fromSlice(&heap, .i8, &.{ 5, -128, 99, -10 });
        defer heap.release(q);
        const found = try findVector(&heap, bytes.asObj(), q.asObj());
        defer heap.release(found);
        try std.testing.expectEqualSlices(i32, &.{ 0, 4, 6, 1 }, array_mod.contiguousSlice(.i32, found.asObj()).?);

        // Packed bit where + sum/min/max
        const mask = try array_mod.fromBoolSlice(&heap, &.{ false, true, false, true, true, false });
        defer heap.release(mask);
        const w = try whereBitMask(&heap, mask.asObj());
        defer heap.release(w);
        try std.testing.expectEqualSlices(i32, &.{ 1, 3, 4 }, array_mod.contiguousSlice(.i32, w.asObj()).?);
        try std.testing.expectEqual(@as(i64, 3), (try reduceFlat(&heap, null, .sum, mask.asObj())).asInt());
        try std.testing.expectEqual(false, (try reduceFlat(&heap, null, .min, mask.asObj())).asBool());
        try std.testing.expectEqual(true, (try reduceFlat(&heap, null, .max, mask.asObj())).asBool());

        // Zero-copy transposed 2D matmul
        const a_flat = try array_mod.fromSlice(&heap, .f64, &.{ 1, 2, 3, 4, 5, 6 });
        defer heap.release(a_flat);
        const a_mat = try array_mod.reshape(&heap, a_flat.asObj(), &.{ 2, 3 });
        defer heap.release(a_mat);
        const b_t = try array_mod.transpose2D(&heap, a_mat.asObj()); // 3 x 2 transposed view!
        defer heap.release(b_t);
        const prod = try matmul2D(&heap, a_mat.asObj(), b_t.asObj()); // (2x3) * (3x2) = [[14,32],[32,77]]
        defer heap.release(prod);
        try std.testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, array_mod.contiguousSlice(.f64, prod.asObj()).?);
    }
    try acct.expectZeroLeaks();
}

test "parallel MorselPool reduceFlat matches serial on large i32 and f64 arrays" {
    if (comptime !morsel_mod.supported) return;

    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();
        const pool = try MorselPool.init(std.testing.allocator, 4);
        defer pool.deinit(std.testing.allocator);

        const n: usize = parallel_min_len + 137;
        const v = try array_mod.initDense(&heap, .i32, n);
        defer heap.release(v);
        const dv: *DenseHeader = @fieldParentPtr("header", v.asObj());
        for (dv.payloadMut(.i32), 0..) |*slot, i| {
            slot.* = @as(i32, @intCast(i % 97)) - 48;
        }
        const s_sum = try reduceFlat(&heap, null, .sum, v.asObj());
        const p_sum = try reduceFlat(&heap, pool, .sum, v.asObj());
        try std.testing.expectEqual(s_sum.asInt(), p_sum.asInt());
        try std.testing.expectEqual(
            (try reduceFlat(&heap, null, .min, v.asObj())).asInt(),
            (try reduceFlat(&heap, pool, .min, v.asObj())).asInt(),
        );
        try std.testing.expectEqual(
            (try reduceFlat(&heap, null, .max, v.asObj())).asInt(),
            (try reduceFlat(&heap, pool, .max, v.asObj())).asInt(),
        );
    }
    try acct.expectZeroLeaks();
}

test "binaryArrayScalar, compareArrayScalar, and scanFlat match oracle across edge lengths and overflow" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        const lengths = [_]usize{ 0, 1, 2, 7, 16, 63, 64, 65, 130, 260 };
        for (lengths) |n| {
            const v = try array_mod.initDense(&heap, .i8, n);
            defer heap.release(v);
            const dv: *DenseHeader = @fieldParentPtr("header", v.asObj());
            for (0..n) |i| {
                dv.payloadMut(.i8)[i] = if (i + 1 == n) 100 else @intCast(@as(i32, @intCast(i % 25)) - 10);
            }

            // Scalar-array add with overflow promotion i8 -> i16
            const added = try binaryArrayScalar(&heap, .add, v.asObj(), Value.inlineInt(50), false);
            defer heap.release(added);
            if (n > 0) try std.testing.expectEqual(DType.i16, added.asObj().dtype);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, added.asObj(), i);
                defer heap.release(got);
                try std.testing.expectEqual(@as(i64, dv.payloadConst(.i8)[i]) + 50, got.asInt());
            }

            // Non-commutative scalar - array
            const subbed = try binaryArrayScalar(&heap, .sub, v.asObj(), Value.inlineInt(10), true);
            defer heap.release(subbed);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, subbed.asObj(), i);
                defer heap.release(got);
                try std.testing.expectEqual(10 - @as(i64, dv.payloadConst(.i8)[i]), got.asInt());
            }

            // Compare scalar < array (swapped to array > scalar)
            const cmp = try compareArrayScalar(&heap, null, .less, v.asObj(), Value.inlineInt(5), true);
            defer heap.release(cmp);
            try std.testing.expectEqual(DType.bit, cmp.asObj().dtype);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, cmp.asObj(), i);
                try std.testing.expectEqual(@as(i64, 5) < @as(i64, dv.payloadConst(.i8)[i]), got.asBool());
            }

            // Prefix sum scan with mid-array overflow i8 -> i16
            const sc_add = try scanFlat(&heap, .add, v.asObj());
            defer heap.release(sc_add);
            var run_sum: i64 = 0;
            for (0..n) |i| {
                run_sum += dv.payloadConst(.i8)[i];
                const got = try array_mod.getElement(&heap, sc_add.asObj(), i);
                defer heap.release(got);
                try std.testing.expectEqual(run_sum, got.asInt());
            }

            // Prefix min & max
            const sc_min = try scanFlat(&heap, .min, v.asObj());
            defer heap.release(sc_min);
            const sc_max = try scanFlat(&heap, .max, v.asObj());
            defer heap.release(sc_max);
            var run_min: i64 = 0;
            var run_max: i64 = 0;
            for (0..n) |i| {
                const x: i64 = dv.payloadConst(.i8)[i];
                if (i == 0) {
                    run_min = x;
                    run_max = x;
                } else {
                    run_min = @min(run_min, x);
                    run_max = @max(run_max, x);
                }
                try std.testing.expectEqual(run_min, (try array_mod.getElement(&heap, sc_min.asObj(), i)).asInt());
                try std.testing.expectEqual(run_max, (try array_mod.getElement(&heap, sc_max.asObj(), i)).asInt());
            }
        }

        // Packed `.bit` prefix-AND (`.min`) and prefix-OR (`.max`) across 64-bit word boundary
        var bits_src: [130]bool = undefined;
        for (&bits_src, 0..) |*b, i| b.* = (i < 67);
        const bit_and_in = try array_mod.fromBoolSlice(&heap, &bits_src);
        defer heap.release(bit_and_in);
        const bit_and_out = try scanFlat(&heap, .min, bit_and_in.asObj());
        defer heap.release(bit_and_out);
        for (0..130) |i| {
            try std.testing.expectEqual(i < 67, (try array_mod.getElement(&heap, bit_and_out.asObj(), i)).asBool());
        }

        for (&bits_src, 0..) |*b, i| b.* = (i == 66 or i == 100);
        const bit_or_in = try array_mod.fromBoolSlice(&heap, &bits_src);
        defer heap.release(bit_or_in);
        const bit_or_out = try scanFlat(&heap, .max, bit_or_in.asObj());
        defer heap.release(bit_or_out);
        for (0..130) |i| {
            try std.testing.expectEqual(i >= 66, (try array_mod.getElement(&heap, bit_or_out.asObj(), i)).asBool());
        }

        // u8 string char compare
        const s = try array_mod.fromSlice(&heap, .u8, "banana");
        defer heap.release(s);
        const eq_a = try compareArrayScalar(&heap, null, .equal, s.asObj(), Value.char('a'), false);
        defer heap.release(eq_a);
        const w_a = try whereBitMask(&heap, eq_a.asObj());
        defer heap.release(w_a);
        try std.testing.expectEqualSlices(i32, &.{ 1, 3, 5 }, array_mod.contiguousSlice(.i32, w_a.asObj()).?);
    }
    try acct.expectZeroLeaks();
}

fn kernelOomScenario(allocator: std.mem.Allocator) !void {
    var heap = Heap.init(allocator, 0);
    defer heap.deinit();

    const a = try array_mod.fromSlice(&heap, .i8, &.{ 10, 100, -50, 120 });
    defer heap.release(a);
    const b = try array_mod.fromSlice(&heap, .i8, &.{ 20, 80, -90, 50 });
    defer heap.release(b);
    const sum = try binaryArrays(&heap, .add, a.asObj(), b.asObj());
    defer heap.release(sum);
    const sc_sum = try binaryArrayScalar(&heap, .add, a.asObj(), Value.inlineInt(50), false);
    defer heap.release(sc_sum);
    const cmp = try compareArrays(&heap, .less, a.asObj(), b.asObj());
    defer heap.release(cmp);
    const sc_cmp = try compareArrayScalar(&heap, null, .less, a.asObj(), Value.inlineInt(50), false);
    defer heap.release(sc_cmp);
    const scan = try scanFlat(&heap, .add, a.asObj());
    defer heap.release(scan);
    const w = try whereBitMask(&heap, cmp.asObj());
    defer heap.release(w);
    const g = try gradeVector(&heap, sum.asObj(), true);
    defer heap.release(g);
    const f = try findVector(&heap, sum.asObj(), sum.asObj());
    defer heap.release(f);
}

test "OOM fault injection across M2 kernels leaks zero bytes" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, kernelOomScenario, .{});
}

test "radix grade handles i32/f64 edge cases (NaN, -0.0, ties, >32 len) and whereIntCounts" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        // Float NaN / -inf / -0.0 / +0.0 / +inf / stability (len > 32 to hit radix path)
        var fvals: [40]f64 = undefined;
        for (0..40) |i| fvals[i] = @as(f64, @floatFromInt(20 - @as(i32, @intCast(i))));
        fvals[0] = std.math.nan(f64);
        fvals[5] = std.math.inf(f64);
        fvals[10] = -std.math.inf(f64);
        fvals[15] = -0.0;
        fvals[25] = 0.0;
        fvals[30] = std.math.nan(f64);
        const fv = try array_mod.fromSlice(&heap, .f64, &fvals);
        defer heap.release(fv);

        const g_asc = try gradeVector(&heap, fv.asObj(), true);
        defer heap.release(g_asc);
        const ia = array_mod.contiguousSlice(.i32, g_asc.asObj()).?;
        // NaNs first in original index order (0, 30), then -inf (10), ..., +inf (5) last
        try std.testing.expectEqual(@as(i32, 0), ia[0]);
        try std.testing.expectEqual(@as(i32, 30), ia[1]);
        try std.testing.expectEqual(@as(i32, 10), ia[2]);
        try std.testing.expectEqual(@as(i32, 5), ia[39]);
        // -0.0 (15), 0.0 (20 from 20-20), +0.0 (25) must appear in stable index order 15 < 20 < 25
        var pos15: usize = 0;
        var pos20: usize = 0;
        var pos25: usize = 0;
        for (ia, 0..) |idx, p| {
            if (idx == 15) pos15 = p;
            if (idx == 20) pos20 = p;
            if (idx == 25) pos25 = p;
        }
        try std.testing.expect(pos15 < pos20 and pos20 < pos25);

        const g_desc = try gradeVector(&heap, fv.asObj(), false);
        defer heap.release(g_desc);
        const id = array_mod.contiguousSlice(.i32, g_desc.asObj()).?;
        // +inf (5) first, -inf (10) third-to-last, NaNs last in original index order (0, 30)
        try std.testing.expectEqual(@as(i32, 5), id[0]);
        try std.testing.expectEqual(@as(i32, 10), id[37]);
        try std.testing.expectEqual(@as(i32, 0), id[38]);
        try std.testing.expectEqual(@as(i32, 30), id[39]);

        // i32 min/max + constant-byte skip
        var ivals: [40]i32 = undefined;
        for (0..40) |i| ivals[i] = @intCast(100 - @as(i32, @intCast(i)) * 3);
        ivals[3] = std.math.minInt(i32);
        ivals[7] = std.math.maxInt(i32);
        const iv = try array_mod.fromSlice(&heap, .i32, &ivals);
        defer heap.release(iv);
        const ig = try gradeVector(&heap, iv.asObj(), true);
        defer heap.release(ig);
        const igs = array_mod.contiguousSlice(.i32, ig.asObj()).?;
        try std.testing.expectEqual(@as(i32, 3), igs[0]);
        try std.testing.expectEqual(@as(i32, 7), igs[39]);

        // whereIntCounts: {0,1} fast path (with trailing zero) + general counts + negative Domain error
        const b_arr = try array_mod.fromSlice(&heap, .i8, &.{ 0, 1, 0, 1, 1, 0 });
        defer heap.release(b_arr);
        const wb = try whereIntCounts(&heap, b_arr.asObj());
        defer heap.release(wb);
        try std.testing.expectEqualSlices(i32, &.{ 1, 3, 4 }, array_mod.contiguousSlice(.i32, wb.asObj()).?);

        const c_arr = try array_mod.fromSlice(&heap, .i8, &.{ 0, 2, 0, 1, 3 });
        defer heap.release(c_arr);
        const wc = try whereIntCounts(&heap, c_arr.asObj());
        defer heap.release(wc);
        try std.testing.expectEqualSlices(i32, &.{ 1, 1, 3, 4, 4, 4 }, array_mod.contiguousSlice(.i32, wc.asObj()).?);

        const neg_arr = try array_mod.fromSlice(&heap, .i8, &.{ 1, -1, 0 });
        defer heap.release(neg_arr);
        try std.testing.expectError(error.Domain, whereIntCounts(&heap, neg_arr.asObj()));
    }
    try acct.expectZeroLeaks();
}

test "numeric promotion matrix for arithmetic, masks and division" {
    const types = [_]DType{ .bit, .i8, .i16, .i32, .i64, .f16, .bf16, .f32, .f64 };
    // Each character denotes the result width in the same column order.
    // 1/2/4/8 are signed integer byte widths, s/d are single/double.
    const expected = [_][]const u8{
        "11248sssd", "11248sssd", "22248sssd", "44448sssd", "88888dddd",
        "ssssdsssd", "ssssdsssd", "ssssdsssd", "ddddddddd",
    };
    for (types, expected) |a, row| {
        for (types, row) |b, ch| {
            const dt: DType = switch (ch) {
                '1' => .i8,
                '2' => .i16,
                '4' => .i32,
                '8' => .i64,
                's' => .f32,
                'd' => .f64,
                else => unreachable,
            };
            for ([_]BinaryOp{ .add, .sub, .mul, .min, .max }) |op| {
                const bitwise = a == .bit and b == .bit and (op == .min or op == .max);
                try std.testing.expectEqual(if (bitwise) DType.bit else dt, try commonNumericDType(a, b, op));
            }
            const both_single = a.isFloat() and b.isFloat() and a != .f64 and b != .f64;
            try std.testing.expectEqual(if (both_single) DType.f32 else DType.f64, try commonNumericDType(a, b, .div));
        }
    }
}

test "integer null lanes agree with scalar arithmetic across chunk boundaries and views" {
    var heap = Heap.init(std.testing.allocator, 0);
    defer heap.deinit();
    const n = 2 * chunk_len + 1;
    var data: [n]i64 = @splat(3);
    for ([_]usize{ 0, chunk_len - 1, chunk_len, n - 1 }) |i| data[i] = value_mod.int_null;
    const a = try array_mod.fromSlice(&heap, .i64, &data);
    defer heap.release(a);
    const b = try array_mod.reverseAxis0(&heap, a.asObj());
    defer heap.release(b);
    for ([_]BinaryOp{ .add, .sub, .mul, .min, .max }) |op| {
        const pair = try binaryArrays(&heap, op, a.asObj(), b.asObj());
        defer heap.release(pair);
        const scalar = try binaryArrayScalar(&heap, op, b.asObj(), Value.inlineInt(7), true);
        defer heap.release(scalar);
        const p = array_mod.contiguousSlice(.i64, pair.asObj()).?;
        const s = array_mod.contiguousSlice(.i64, scalar.asObj()).?;
        for (data, 0..) |v, i| {
            const w = data[n - 1 - i];
            try std.testing.expectEqual(try checkedInt(op, v, w), p[i]);
            try std.testing.expectEqual(try checkedInt(op, 7, w), s[i]);
        }
    }
}

test "vector find canonicalizes zeros and NaN payloads, retaining first rows" {
    var heap = Heap.init(std.testing.allocator, 0);
    defer heap.deinit();
    inline for (.{ DType.f16, DType.bf16, DType.f32, DType.f64 }) |dt| {
        const T = dt.ElemType();
        const nan: T = if (dt == .bf16) 0x7fc0 else std.math.nan(T);
        const other: T = if (dt == .bf16) 0xffc1 else -nan;
        const neg_zero: T = if (dt == .bf16) 0x8000 else -0.0;
        const one: T = if (dt == .bf16) 0x3f80 else 1.0;
        const h = try array_mod.fromSlice(&heap, dt, &.{ neg_zero, nan, 0, other });
        defer heap.release(h);
        const q = try array_mod.fromSlice(&heap, dt, &.{ other, 0, one, neg_zero });
        defer heap.release(q);
        const hits = try findVector(&heap, h.asObj(), q.asObj());
        defer heap.release(hits);
        try std.testing.expectEqualSlices(i32, &.{ 1, 0, 4, 0 }, array_mod.contiguousSlice(.i32, hits.asObj()).?);
    }
}

fn checkGroupGrowth(alloc: std.mem.Allocator) !void {
    var heap = Heap.init(alloc, 0);
    defer heap.deinit();
    const dense = try heap.allocDense(.i64, 4096, null);
    defer heap.releaseHeader(&dense.header);
    for (dense.payloadMut(.i64), 0..) |*x, i| x.* = @as(i64, @intCast(i % 2048)) << 32;
    var index = try KeyIndex.init(alloc, dense, .groups);
    defer index.deinit(alloc);
    var first: [2048]u32 = undefined;
    for (0..4096) |i| {
        const id = try index.groupId(alloc, i, first[0..@min(i, first.len)]);
        try std.testing.expectEqual(i % first.len, id);
        if (i < first.len) first[i] = @intCast(i);
    }
}

test "group index retains first rows across growth and frees scratch on failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkGroupGrowth, .{});
}

test "range lookup respects direction, divisibility, empty and constant ranges" {
    var heap = Heap.init(std.testing.allocator, 0);
    defer heap.deinit();
    const q = try array_mod.fromSlice(&heap, .i32, &.{ -4, -3, 0, 3, 4, 6, 9 });
    defer heap.release(q);
    for ([_]i64{ -3, 0, 3 }) |step| {
        for ([_]usize{ 0, 1, 4 }) |n| {
            const h = try array_mod.initRange(&heap, if (step < 0) 6 else -3, step, n);
            defer heap.release(h);
            const d = try array_mod.ensureDense(&heap, h.asObj());
            defer heap.releaseHeader(&d.header);
            const a = try findVector(&heap, h.asObj(), q.asObj());
            defer heap.release(a);
            const b = try findVector(&heap, &d.header, q.asObj());
            defer heap.release(b);
            try std.testing.expectEqualSlices(i32, array_mod.contiguousSlice(.i32, b.asObj()).?, array_mod.contiguousSlice(.i32, a.asObj()).?);
        }
    }
}

test "range scan widens once when the last prefix exceeds i32" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    var heap = Heap.init(acct.allocator(), 0);
    defer heap.deinit();
    for ([_]usize{ 65536, 65537 }) |n| {
        const r = try array_mod.initIota(&heap, n);
        defer heap.release(r);
        const before = acct.stats.alloc_count;
        const scan = try scanFlat(&heap, .add, r.asObj());
        defer heap.release(scan);
        try std.testing.expectEqual(before + 1, acct.stats.alloc_count);
        try std.testing.expectEqual(if (n == 65536) DType.i32 else DType.i64, scan.asObj().dtype);
        const last = try array_mod.getElement(&heap, scan.asObj(), n - 1);
        defer heap.release(last);
        try std.testing.expectEqual(if (n == 65536) @as(i64, 2147450880) else @as(i64, 2147516416), last.asInt());
    }
}

test "scalar i32 products fit exactly when both extrema fit" {
    const lo = std.math.minInt(i32);
    const hi = std.math.maxInt(i32);
    var src: [257]i32 = undefined;
    var dst: [257]i32 = undefined;
    for ([_]i32{ lo, -2, -1, 0, 1, 2, hi }) |scale| {
        for ([_]i32{ lo, lo + 1, lo / 2 - 1, lo / 2, -1, 0, 1, hi >> 1, (hi >> 1) + 1, hi }) |edge| {
            for ([_]usize{ 0, 127, 255, 256 }) |index| {
                @memset(&src, 1);
                src[index] = edge;
                const product = @as(i64, edge) * scale;
                const ok = simdIntBinaryScalarChecked(i32, .mul, &src, scale, false, &dst);
                try std.testing.expectEqual(product >= lo and product <= hi, ok);
                if (ok) for (src, dst) |x, y| {
                    try std.testing.expectEqual(@as(i64, x) * scale, @as(i64, y));
                };
            }
        }
    }
}

test "where expands byte masks without touching the next worker's slice" {
    for (0..256) |mask| {
        const words = [_]u64{ 0, 1, @as(u64, mask) * 0x0101010101010101, ~@as(u64, 0), @as(u64, mask) << 56 };
        var dst: [words.len * 64 + 1]i32 = @splat(-1);
        var n: usize = 0;
        for (words) |w| n += @popCount(w);
        expandWhereBitWords(&words, 3, dst[0..n]);
        var at: usize = 0;
        for (words, 3..) |word, wi| {
            var w = word;
            while (w != 0) : (w &= w - 1) {
                try std.testing.expectEqual(@as(i32, @intCast(wi * 64 + @ctz(w))), dst[at]);
                at += 1;
            }
        }
        try std.testing.expectEqual(@as(i32, -1), dst[n]);
    }
}

test "ordered first match covers gaps, duplicate queries, misses and late inversions" {
    var hay: [2048]i64 = undefined;
    for (&hay, 0..) |*x, i| x.* = @as(i64, @intCast(i / 2)) * 2 - 512;
    var few: [4]i32 = undefined;
    try std.testing.expect(orderedFind(i64, &hay, &.{ -512, 1534, -511, 0 }, &few, -1));
    try std.testing.expectEqualSlices(i32, &.{ 0, 2046, -1, 512 }, &few);
    var queries: [128]i64 = undefined;
    var out: [128]i32 = undefined;
    for (&queries, 0..) |*q, i| q.* = @as(i64, @intCast(i / 2)) - 20;
    try std.testing.expect(orderedFind(i64, &hay, &queries, &out, -1));
    for (out, queries) |row, q| try std.testing.expectEqual(if (@mod(q, 2) == 0) q + 512 else -1, @as(i64, row));
    queries[127] = -512;
    try std.testing.expect(!orderedFind(i64, &hay, &queries, &out, -1));
    hay[2044] = 4000;
    try std.testing.expect(!orderedFind(i64, &hay, &.{0}, few[0..1], -1));
    for (&hay, 0..) |*x, i| x.* = std.math.minInt(i64) + @as(i64, @intCast(i));
    try std.testing.expect(orderedFind(i64, &hay, &.{ std.math.maxInt(i64), hay[3], hay[3], hay[0] }, &few, 2048));
    try std.testing.expectEqualSlices(i32, &.{ 2048, 3, 3, 0 }, &few);
}
