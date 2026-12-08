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
pub const simd_bytes: usize = if (builtin.cpu.arch == .wasm32 and !std.Target.wasm.featureSetHas(builtin.cpu.features, .simd128)) 8 else 32;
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
        else
            @floatFromInt(v.asInt()),
        else => @compileError("unsupported scalar target type"),
    };
}

inline fn simdLanes(comptime T: type) usize {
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
            .int => @floatFromInt(x),
            .float => @floatCast(x),
            else => @compileError("unsupported InT"),
        },
        else => @compileError("unsupported WorkT"),
    };
}

/// Loads `out.len` elements starting at logical index `start` from `hdr` into L1 buffer `out`.
pub fn loadChunk(comptime WorkT: type, hdr: *const ObjHeader, start: usize, out: []WorkT) void {
    const count = out.len;
    if (count == 0) return;

    switch (hdr.kind) {
        .range_array => {
            const r: *const RangeArray = @fieldParentPtr("header", hdr);
            var cur = r.start + @as(i64, @intCast(start)) * r.step;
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

    // Widened SIMD multiply for i8/i16/i32 (exact in 2x width, zero LLVM u1-vector bugs)
    if (comptime op == .mul and (T == i8 or T == i16 or T == i32)) {
        const WideT = switch (T) {
            i8 => i16,
            i16 => i32,
            i32 => i64,
            else => unreachable,
        };
        const WVec = @Vector(lanes, WideT);
        const lo: WVec = @splat(std.math.minInt(T));
        const hi: WVec = @splat(std.math.maxInt(T));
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

pub fn simdFloatBinary(comptime T: type, comptime op: BinaryOp, a: []const T, b: []const T, dst: []T) void {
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
            .min => @min(va, vb),
            .max => @max(va, vb),
        };
    }
    while (i < n) : (i += 1) {
        dst[i] = switch (op) {
            .add => a[i] + b[i],
            .sub => a[i] - b[i],
            .mul => a[i] * b[i],
            .div => a[i] / b[i],
            .min => @min(a[i], b[i]),
            .max => @max(a[i], b[i]),
        };
    }
}

/// Packs `count <= 64` comparison results into a single `u64` bitmask word using Zig `@Vector`.
fn simdCompareWord(comptime T: type, comptime op: CompareOp, a: []const T, b: []const T) u64 {
    std.debug.assert(a.len == b.len and a.len <= 64);
    const n = a.len;
    const lanes = simdLanes(T);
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
                for (dst_words, lw, rw) |*d, a, b| {
                    d.* = if (op == .min) (a & b) else (a | b);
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
                            switch (ctx.op) {
                                inline else => |cop| simdFloatBinary(T, cop, ctx.a[r.start..r.end], ctx.b[r.start..r.end], ctx.d[r.start..r.end]),
                            }
                        }
                    }.run;
                    _ = p.run(len, morsel_mod.default_grain, 8, Ctx{ .op = op, .a = ls, .b = rs, .d = dst }, worker);
                    return Value.obj(&out.header);
                }
            }
            switch (op) {
                inline else => |cop| simdFloatBinary(T, cop, ls, rs, dst),
            }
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
        switch (op) {
            inline else => |cop| simdFloatBinary(T, cop, a_buf[0..count], b_buf[0..count], dst[i .. i + count]),
        }
    }
    return Value.obj(&out.header);
}

/// Computes `left op right` starting in `dt`. If any SIMD chunk overflows, promotes
/// the already-computed prefix `0..i` once into the next wider signed integer `DType`
/// and resumes from `i` — zero pre-scans and zero wasted prefix work.
fn binaryIntWithPromotion(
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
                const ok_chunk = switch (op) {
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

    const work_dt: DType = if (cmp_dt == .bit) .i8 else cmp_dt;
    switch (work_dt) {
        inline .i8, .i16, .i32, .i64, .f32, .f64 => |dt| {
            const T = dt.ElemType();
            const fast_left = array_mod.contiguousSlice(dt, left_hdr);
            const fast_right = array_mod.contiguousSlice(dt, right_hdr);
            var a_buf: [64]T = undefined;
            var b_buf: [64]T = undefined;

            var base: usize = 0;
            var w_idx: usize = 0;
            while (base < len) : ({
                base += 64;
                w_idx += 1;
            }) {
                const count = @min(@as(usize, 64), len - base);
                const a_slice = if (fast_left) |ls| ls[base .. base + count] else b: {
                    loadChunk(T, left_hdr, base, a_buf[0..count]);
                    break :b a_buf[0..count];
                };
                const b_slice = if (fast_right) |rs| rs[base .. base + count] else b: {
                    loadChunk(T, right_hdr, base, b_buf[0..count]);
                    break :b b_buf[0..count];
                };
                dst_words[w_idx] = switch (op) {
                    inline else => |cop| simdCompareWord(T, cop, a_slice, b_slice),
                };
            }
        },
        else => unreachable,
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

    if (comptime op == .mul and (T == i8 or T == i16 or T == i32)) {
        const WideT = switch (T) {
            i8 => i16,
            i16 => i32,
            i32 => i64,
            else => unreachable,
        };
        const WVec = @Vector(lanes, WideT);
        const wsc: WVec = @splat(@as(WideT, sc));
        const lo: WVec = @splat(std.math.minInt(T));
        const hi: WVec = @splat(std.math.maxInt(T));
        while (i + lanes <= n) : (i += lanes) {
            const va: WVec = @intCast(@as(Vec, a[i..][0..lanes].*));
            const prod = va * wsc;
            if (@reduce(.Or, (prod < lo) | (prod > hi))) return false;
            const narrow: Vec = @intCast(prod);
            dst[i..][0..lanes].* = narrow;
        }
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

pub fn simdFloatBinaryScalar(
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
            .min => @min(lhs, rhs),
            .max => @max(lhs, rhs),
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
            .min => @min(lhs, rhs),
            .max => @max(lhs, rhs),
        };
    }
}

fn simdCompareScalarWord(comptime T: type, comptime op: CompareOp, a: []const T, sc: T) u64 {
    std.debug.assert(a.len <= 64);
    const n = a.len;
    const lanes = simdLanes(T);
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

pub fn binaryArrayScalarReuse(
    heap: *Heap,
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
                    switch (op) {
                        inline else => |cop| simdFloatBinaryScalar(T, cop, src, sc, scalar_on_left, dst),
                    }
                } else {
                    var buf: [chunk_len]T = undefined;
                    var i: usize = 0;
                    while (i < len) : (i += chunk_len) {
                        const count = @min(chunk_len, len - i);
                        loadChunk(T, arr_hdr, i, buf[0..count]);
                        switch (op) {
                            inline else => |cop| simdFloatBinaryScalar(T, cop, buf[0..count], sc, scalar_on_left, dst[i .. i + count]),
                        }
                    }
                }
                break :blk Value.obj(&out.header);
            },
            else => unreachable,
        };
    }

    return binaryIntScalarWithPromotion(heap, work_dt, op, arr_hdr, scalar, scalar_on_left, len, out_dims, null, 0, reuse);
}

fn binaryIntScalarWithPromotion(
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
                const ok_chunk = switch (op) {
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

pub fn compareArrayScalar(
    heap: *Heap,
    pool: ?*MorselPool,
    op: CompareOp,
    arr_hdr: *const ObjHeader,
    scalar: Value,
    scalar_on_left: bool,
) KError!Value {
    if (scalar_on_left) {
        return switch (op) {
            .less => compareArrayScalar(heap, pool, .more, arr_hdr, scalar, false),
            .more => compareArrayScalar(heap, pool, .less, arr_hdr, scalar, false),
            .equal => compareArrayScalar(heap, pool, .equal, arr_hdr, scalar, false),
        };
    }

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
                        if (len >= parallel_min_len) {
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
            } else {
                var buf: [64]T = undefined;
                var base: usize = 0;
                var w_idx: usize = 0;
                while (base < len) : ({
                    base += 64;
                    w_idx += 1;
                }) {
                    const count = @min(@as(usize, 64), len - base);
                    loadChunk(T, arr_hdr, base, buf[0..count]);
                    compareScalarWordRange(T, op, buf[0..count], sc, dst_words[w_idx .. w_idx + 1], 0, 1, count);
                }
            }
        },
        else => unreachable,
    }
    return Value.obj(&out.header);
}

// ---------------------------------------------------------------------------
// Prefix Scans (`+\`, `&\`, `|\`) — word-level bit & inline overflow promotion
// ---------------------------------------------------------------------------

pub fn scanFlat(heap: *Heap, comptime op: ScanOp, hdr: *const ObjHeader) KError!Value {
    if (!hdr.dtype.isNumeric()) return error.Type;
    var scratch: [1]usize = undefined;
    const dims = array_mod.arrayDims(hdr, &scratch);
    const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;
    const len = array_mod.arrayLen(hdr);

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
                var buf: [chunk_len]T = undefined;
                var acc: T = 0;
                var i: usize = 0;
                while (i < len) : (i += chunk_len) {
                    const count = @min(chunk_len, len - i);
                    const slice = if (fast) |s| s[i .. i + count] else b: {
                        loadChunk(T, hdr, i, buf[0..count]);
                        break :b buf[0..count];
                    };
                    for (slice, 0..) |x, j| {
                        const idx = i + j;
                        if (idx == 0) {
                            acc = x;
                        } else {
                            acc = switch (op) {
                                .add => acc + x,
                                .min => @min(acc, x),
                                .max => @max(acc, x),
                            };
                        }
                        dst[idx] = acc;
                    }
                }
                break :blk Value.obj(&out.header);
            },
            else => unreachable,
        };
    }

    const start_dt: DType = if (hdr.dtype == .bit) .i8 else hdr.dtype;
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
            var acc: T = if (resume_at > 0) dst[resume_at - 1] else 0;

            var i: usize = resume_at;
            while (i < len) : (i += chunk_len) {
                const count = @min(chunk_len, len - i);
                const slice = if (fast) |s| s[i .. i + count] else b: {
                    loadChunk(T, hdr, i, buf[0..count]);
                    break :b buf[0..count];
                };
                for (slice, 0..) |x, j| {
                    const idx = i + j;
                    if (idx == 0) {
                        acc = x;
                        dst[0] = acc;
                    } else switch (op) {
                        .add => {
                            const r = @addWithOverflow(acc, x);
                            if (r[1] != 0) {
                                const wider = nextWiderIntDType(comptime_dt) orelse return error.Domain;
                                const promoted = try scanIntWithPromotion(heap, wider, op, hdr, len, dims, out, idx);
                                heap.releaseHeader(&out.header);
                                break :blk promoted;
                            }
                            acc = r[0];
                            dst[idx] = acc;
                        },
                        .min => {
                            acc = @min(acc, x);
                            dst[idx] = acc;
                        },
                        .max => {
                            acc = @max(acc, x);
                            dst[idx] = acc;
                        },
                    }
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

pub fn reduceFlat(heap: *Heap, pool: ?*MorselPool, op: ReduceOp, hdr: *const ObjHeader) KError!Value {
    const len = array_mod.arrayLen(hdr);
    if (!hdr.dtype.isNumeric()) return error.Type;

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
                const sum_i128 = @divExact(@as(i128, @intCast(len)) * (@as(i128, r.start) + last_i128), 2);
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
                    for (words) |w| total += @intCast(@popCount(w));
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

fn reduceFloatSlice(comptime T: type, comptime op: ReduceOp, slice: []const T) T {
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    var i: usize = 0;
    if (comptime op == .sum) {
        var acc0: Vec = @splat(0);
        var acc1: Vec = @splat(0);
        var acc2: Vec = @splat(0);
        var acc3: Vec = @splat(0);
        while (i + lanes * 4 <= slice.len) : (i += lanes * 4) {
            acc0 += slice[i..][0..lanes].*;
            acc1 += slice[i + lanes ..][0..lanes].*;
            acc2 += slice[i + lanes * 2 ..][0..lanes].*;
            acc3 += slice[i + lanes * 3 ..][0..lanes].*;
        }
        var sum: T = @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
        while (i < slice.len) : (i += 1) sum += slice[i];
        return sum;
    }
    var acc0: Vec = @splat(slice[0]);
    var acc1: Vec = @splat(slice[0]);
    while (i + lanes * 2 <= slice.len) : (i += lanes * 2) {
        const v0: Vec = slice[i..][0..lanes].*;
        const v1: Vec = slice[i + lanes ..][0..lanes].*;
        acc0 = if (op == .min) @min(acc0, v0) else @max(acc0, v0);
        acc1 = if (op == .min) @min(acc1, v1) else @max(acc1, v1);
    }
    const merged = if (op == .min) @min(acc0, acc1) else @max(acc0, acc1);
    var res: T = @reduce(if (op == .min) .Min else .Max, merged);
    while (i < slice.len) : (i += 1) {
        res = if (op == .min) @min(res, slice[i]) else @max(res, slice[i]);
    }
    return res;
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
                        const sub = switch (ctx.op) {
                            inline else => |cop| reduceFloatSlice(T, cop, ctx.src[r.start..r.end]),
                        };
                        ctx.partials[w] = switch (ctx.op) {
                            .sum => ctx.partials[w] + sub,
                            .min => @min(ctx.partials[w], sub),
                            .max => @max(ctx.partials[w], sub),
                        };
                    }
                }.run;
                const used = p.run(len, morsel_mod.default_grain, 8, Ctx{ .op = op, .src = slice, .partials = &partials }, worker);
                var total = partials[0];
                for (partials[1..used]) |v| {
                    total = switch (op) {
                        .sum => total + v,
                        .min => @min(total, v),
                        .max => @max(total, v),
                    };
                }
                return total;
            }
        }
        return switch (op) {
            inline else => |cop| reduceFloatSlice(T, cop, slice),
        };
    }

    var buf: [chunk_len]T = undefined;
    const first_count = @min(chunk_len, len);
    loadChunk(T, hdr, 0, buf[0..first_count]);
    var acc = switch (op) {
        inline else => |cop| reduceFloatSlice(T, cop, buf[0..first_count]),
    };
    var i: usize = first_count;
    while (i < len) : (i += chunk_len) {
        const count = @min(chunk_len, len - i);
        loadChunk(T, hdr, i, buf[0..count]);
        const sub = switch (op) {
            inline else => |cop| reduceFloatSlice(T, cop, buf[0..count]),
        };
        acc = switch (op) {
            .sum => acc + sub,
            .min => @min(acc, sub),
            .max => @max(acc, sub),
        };
    }
    return acc;
}

fn reduceIntSlice(comptime T: type, comptime op: ReduceOp, slice: []const T) i64 {
    const lanes = simdLanes(T);
    const Vec = @Vector(lanes, T);
    var i: usize = 0;

    if (comptime op == .sum) {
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

fn reduceIntImpl(comptime T: type, comptime dt: DType, pool: ?*MorselPool, op: ReduceOp, hdr: *const ObjHeader, len: usize) KError!i64 {
    if (array_mod.contiguousSlice(dt, hdr)) |slice| {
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
                        const sub = switch (ctx.op) {
                            inline else => |cop| reduceIntSlice(T, cop, ctx.src[r.start..r.end]),
                        };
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
        return switch (op) {
            inline else => |cop| reduceIntSlice(T, cop, slice),
        };
    }

    var buf: [chunk_len]T = undefined;
    const first_count = @min(chunk_len, len);
    loadChunk(T, hdr, 0, buf[0..first_count]);
    var acc = switch (op) {
        inline else => |cop| reduceIntSlice(T, cop, buf[0..first_count]),
    };
    var i: usize = first_count;
    while (i < len) : (i += chunk_len) {
        const count = @min(chunk_len, len - i);
        loadChunk(T, hdr, i, buf[0..count]);
        const sub = switch (op) {
            inline else => |cop| reduceIntSlice(T, cop, buf[0..count]),
        };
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

/// `&b` on a packed `.bit` vector -> `i32` indices of set bits.
/// Uses 64-bit all-zero / all-one fast paths and a 2 KB L1-resident byte->8-lane SIMD LUT
/// (compiles to AVX2 `vpmovzxbd`+`vpaddd`+`vmovdqu` on x86_64, NEON on ARM64, SIMD128 on Wasm).
pub fn whereBitMask(heap: *Heap, hdr: *const ObjHeader) KError!Value {
    if (hdr.dtype != .bit) return error.Type;
    if (hdr.rank != 1) return error.Rank;
    const len = array_mod.arrayLen(hdr);
    if (len > std.math.maxInt(i32)) return error.Unsupported;

    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);
    const words = dense.payloadConst(.bit);

    var count: usize = 0;
    for (words) |w| count += @popCount(w);

    const out = try heap.allocDense(.i32, count, null);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.i32);
    if (count == 0) return Value.obj(&out.header);

    const V8 = @Vector(8, i32);
    const iota8: V8 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };

    var pos: usize = 0;
    for (words, 0..) |raw_word, w_idx| {
        if (raw_word == 0) continue;
        const word_base: i32 = @intCast(w_idx << 6);

        // All-ones 64-bit word: emit 8 consecutive 8-wide vectors without LUT lookups
        if (raw_word == std.math.maxInt(u64) and pos + 64 <= dst.len) {
            inline for (0..8) |bi| {
                dst[pos + bi * 8 ..][0..8].* = @as(V8, @splat(word_base + @as(i32, bi * 8))) + iota8;
            }
            pos += 64;
            continue;
        }

        // Ultra-sparse word (1-2 bits set): avoid scanning 8 bytes
        const w_pop = @popCount(raw_word);
        if (w_pop <= 2) {
            var w = raw_word;
            while (w != 0) {
                dst[pos] = word_base + @as(i32, @intCast(@ctz(w)));
                pos += 1;
                w &= w - 1;
            }
            continue;
        }

        // General case: 8-bit byte -> 8-lane SIMD LUT expansion (branchless inner store)
        inline for (0..8) |bi| {
            const b: u8 = @truncate(raw_word >> (bi * 8));
            if (b != 0) {
                const byte_base: i32 = word_base + @as(i32, bi * 8);
                const pop: usize = @popCount(b);
                if (pos + 8 <= dst.len) {
                    const offs: V8 = @intCast(where_byte_lut[b]);
                    dst[pos..][0..8].* = @as(V8, @splat(byte_base)) + offs;
                    pos += pop;
                } else {
                    const lut_row: [8]u8 = where_byte_lut[b];
                    for (0..pop) |k| {
                        dst[pos] = byte_base + @as(i32, lut_row[k]);
                        pos += 1;
                    }
                }
            }
        }
    }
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
    if (hdr.rank != 1) return error.Rank;
    const len = array_mod.arrayLen(hdr);
    if (len > std.math.maxInt(i32)) return error.Unsupported;

    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);

    const out = try heap.allocDense(.i32, len, null);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.i32);
    if (len == 0) return Value.obj(&out.header);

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
        // O(N) 256-entry L1 counting sort (~25 lines!)
        .u8, .i8 => |dt_tag| switch (dt_tag) {
            inline .u8, .i8 => |dt| {
                const items = dense.payloadConst(dt);
                var counts: [256]usize = @splat(0);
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
        // Small-range O(N) counting sort (span <= 131072), else stable 8-bit LSD radix sort
        .i16 => try gradeSignedIntFast(i16, u32, heap, dense.payloadConst(.i16), dst, ascending),
        .i32 => try gradeSignedIntFast(i32, u32, heap, dense.payloadConst(.i32), dst, ascending),
        .f16, .bf16 => {
            const tmp = try heap.backing.alloc(f32, len);
            defer heap.backing.free(tmp);
            loadChunk(f32, &dense.header, 0, tmp);
            try radixGradeNumeric(u32, heap, tmp, dst, ascending);
        },
        .f32 => try radixGradeNumeric(u32, heap, dense.payloadConst(.f32), dst, ascending),
        .i64 => try gradeSignedIntFast(i64, u64, heap, dense.payloadConst(.i64), dst, ascending),
        .f64 => try radixGradeNumeric(u64, heap, dense.payloadConst(.f64), dst, ascending),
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

noinline fn maskedFloatSumRange(comptime T: type, src: []const T, words: []const u64, w_start: usize, w_end: usize, total_len: usize) T {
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
                    acc_s += src[base + bit];
                    w &= w - 1;
                }
            } else {
                var k: usize = 0;
                while (k < 64) : (k += 4) {
                    const bits: @Vector(4, bool) = @bitCast(@as(u4, @truncate(w >> @intCast(k))));
                    const v: V4 = src[base + k ..][0..4].*;
                    acc_v += @select(T, bits, v, zero_v);
                }
            }
        } else {
            while (w != 0) {
                const bit: usize = @ctz(w);
                acc_s += src[base + bit];
                w &= w - 1;
            }
        }
    }
    return acc_s + @reduce(.Add, acc_v);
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

fn gradeSignedIntFast(comptime T: type, comptime K: type, heap: *Heap, items: []const T, dst: []i32, ascending: bool) KError!void {
    const len = items.len;
    if (len >= 64) {
        var lo: i64 = items[0];
        var hi: i64 = items[0];
        for (items[1..]) |x| {
            const v: i64 = x;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (lo == hi) {
            for (dst, 0..) |*slot, i| slot.* = @intCast(i);
            return;
        }
        const diff_opt = std.math.sub(i64, hi, lo) catch null;
        if (diff_opt) |diff_i64| {
            const span_u64: u64 = @intCast(diff_i64);
            if (span_u64 <= 131072 and span_u64 <= len * 2) {
                const nbuckets: usize = @intCast(span_u64 + 1);
                const counts = heap.backing.alloc(u32, nbuckets) catch return error.OutOfMemory;
                defer heap.backing.free(counts);
                @memset(counts, 0);
                for (items) |x| {
                    counts[@intCast(@as(i64, x) - lo)] += 1;
                }
                var acc: u32 = 0;
                if (ascending) {
                    for (counts) |*c| {
                        const n = c.*;
                        c.* = acc;
                        acc += n;
                    }
                } else {
                    var b = nbuckets;
                    while (b > 0) {
                        b -= 1;
                        const n = counts[b];
                        counts[b] = acc;
                        acc += n;
                    }
                }
                for (items, 0..) |x, i| {
                    const slot = &counts[@intCast(@as(i64, x) - lo)];
                    dst[slot.*] = @intCast(i);
                    slot.* += 1;
                }
                return;
            }
        }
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

fn radixGradeNumeric(comptime K: type, heap: *Heap, items: anytype, dst: []i32, ascending: bool) KError!void {
    const len = items.len;
    if (len <= 32) {
        var keys_buf: [32]K = undefined;
        for (0..len) |i| {
            keys_buf[i] = toRadixKey(K, items[i], ascending);
            dst[i] = @intCast(i);
        }
        // Stable insertion sort on small vectors (zero heap scratch)
        var i: usize = 1;
        while (i < len) : (i += 1) {
            const idx = dst[i];
            const key = keys_buf[@intCast(idx)];
            var j = i;
            while (j > 0 and keys_buf[@intCast(dst[j - 1])] > key) : (j -= 1) {
                dst[j] = dst[j - 1];
            }
            dst[j] = idx;
        }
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
    var hist: [n_passes][256]usize = @splat(@splat(0));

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

    if (comptime K == u32) {
        // Pack (key: u32, idx: u32) into u64 so multi-pass radix reads sequentially with zero random gathers.
        const a_buf = alloc.alloc(u64, len) catch return error.OutOfMemory;
        defer alloc.free(a_buf);
        const b_buf = alloc.alloc(u64, len) catch return error.OutOfMemory;
        defer alloc.free(b_buf);

        var cur_in: []u64 = a_buf;
        var cur_out: []u64 = a_buf;
        {
            const p0 = active_passes[0];
            const shift: std.math.Log2Int(u32) = @intCast(@as(usize, p0) * 8);
            var offs = &hist[p0];
            for (keys, 0..) |k, i| {
                const b: u8 = @truncate(k >> shift);
                cur_out[offs[b]] = (@as(u64, k) << 32) | @as(u64, @as(u32, @intCast(i)));
                offs[b] += 1;
            }
        }
        for (active_passes[1 .. active_count - 1]) |p| {
            cur_in = cur_out;
            cur_out = if (cur_in.ptr == a_buf.ptr) b_buf else a_buf;
            const shift: u6 = @intCast(32 + @as(usize, p) * 8);
            var offs = &hist[p];
            for (cur_in) |pair| {
                const b: u8 = @truncate(pair >> shift);
                cur_out[offs[b]] = pair;
                offs[b] += 1;
            }
        }
        // Final pass unpacks indices directly into `dst` (saves an extra unpack pass)
        {
            const pf = active_passes[active_count - 1];
            const shift: u6 = @intCast(32 + @as(usize, pf) * 8);
            var offs = &hist[pf];
            for (cur_out) |pair| {
                const b: u8 = @truncate(pair >> shift);
                dst[offs[b]] = @bitCast(@as(u32, @truncate(pair)));
                offs[b] += 1;
            }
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

/// `haystack ? queries` on rank-1 numeric/byte vectors -> `i32` indices (`len` on miss).
/// Uses O(N+M) 256-entry L1 LUT for `u8`/`i8`, and O(N+M) hash lookup for wider types.
pub fn findVector(heap: *Heap, haystack_hdr: *const ObjHeader, queries_hdr: *const ObjHeader) KError!Value {
    if (haystack_hdr.rank != 1 or queries_hdr.rank != 1) return error.Rank;
    if (haystack_hdr.dtype != queries_hdr.dtype) return error.Type;
    const hlen = array_mod.arrayLen(haystack_hdr);
    const qlen = array_mod.arrayLen(queries_hdr);
    if (hlen > std.math.maxInt(i32)) return error.Unsupported;

    const hay_dense = try array_mod.ensureDense(heap, @constCast(haystack_hdr));
    defer heap.releaseHeader(&hay_dense.header);
    const qry_dense = try array_mod.ensureDense(heap, @constCast(queries_hdr));
    defer heap.releaseHeader(&qry_dense.header);

    const out = try heap.allocDense(.i32, qlen, null);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.i32);
    const not_found: i32 = @intCast(hlen);

    switch (hay_dense.header.dtype) {
        // O(N+M) 256-entry L1 LUT for u8 / i8 (~18 lines!)
        .u8, .i8 => |dt_tag| switch (dt_tag) {
            inline .u8, .i8 => |dt| {
                const hay = hay_dense.payloadConst(dt);
                const qry = qry_dense.payloadConst(dt);
                var lut: [256]i32 = @splat(not_found);
                for (hay, 0..) |x, i| {
                    const b: u8 = @bitCast(x);
                    if (lut[b] == not_found) lut[b] = @intCast(i);
                }
                for (qry, dst) |q, *d| d.* = lut[@as(u8, @bitCast(q))];
            },
            else => unreachable,
        },
        .i16, .i32, .i64, .sym => |dt_tag| switch (dt_tag) {
            inline .i16, .i32, .i64, .sym => |dt| {
                const T = dt.ElemType();
                const hay = hay_dense.payloadConst(dt);
                const qry = qry_dense.payloadConst(dt);
                var map: std.AutoHashMapUnmanaged(T, i32) = .empty;
                defer map.deinit(heap.backing);
                try map.ensureTotalCapacity(heap.backing, @intCast(hlen));
                for (hay, 0..) |x, i| {
                    const gop = map.getOrPutAssumeCapacity(x);
                    if (!gop.found_existing) gop.value_ptr.* = @intCast(i);
                }
                for (qry, dst) |q, *d| d.* = map.get(q) orelse not_found;
            },
            else => unreachable,
        },
        .f16, .bf16 => {
            const hay_tmp = try heap.backing.alloc(f32, hlen);
            defer heap.backing.free(hay_tmp);
            loadChunk(f32, &hay_dense.header, 0, hay_tmp);
            const qry_tmp = try heap.backing.alloc(f32, qlen);
            defer heap.backing.free(qry_tmp);
            loadChunk(f32, &qry_dense.header, 0, qry_tmp);
            var map: std.AutoHashMapUnmanaged(u32, i32) = .empty;
            defer map.deinit(heap.backing);
            try map.ensureTotalCapacity(heap.backing, @intCast(hlen));
            for (hay_tmp, 0..) |x, i| {
                const key = canonicalFloatKey(f32, u32, x);
                const gop = map.getOrPutAssumeCapacity(key);
                if (!gop.found_existing) gop.value_ptr.* = @intCast(i);
            }
            for (qry_tmp, dst) |q, *d| d.* = map.get(canonicalFloatKey(f32, u32, q)) orelse not_found;
        },
        .f32, .f64 => |dt_tag| switch (dt_tag) {
            inline .f32, .f64 => |dt| {
                const T = dt.ElemType();
                const Bits = @Int(.unsigned, @bitSizeOf(T));
                const hay = hay_dense.payloadConst(dt);
                const qry = qry_dense.payloadConst(dt);
                var map: std.AutoHashMapUnmanaged(Bits, i32) = .empty;
                defer map.deinit(heap.backing);
                try map.ensureTotalCapacity(heap.backing, @intCast(hlen));
                for (hay, 0..) |x, i| {
                    const key = canonicalFloatKey(T, Bits, x);
                    const gop = map.getOrPutAssumeCapacity(key);
                    if (!gop.found_existing) gop.value_ptr.* = @intCast(i);
                }
                for (qry, dst) |q, *d| d.* = map.get(canonicalFloatKey(T, Bits, q)) orelse not_found;
            },
            else => unreachable,
        },
        else => return error.Type,
    }
    return Value.obj(&out.header);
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

fn RowMatrixSlice(comptime T: type) type {
    return struct {
        rows: usize,
        cols: usize,
        ld: usize,
        trans: bool = false,
        data: []const T,
        base_dense: *const DenseHeader,
        elem_offset: usize = 0,
        owned: ?*DenseHeader = null,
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

fn extractRowMatrix(comptime dt: DType, heap: *Heap, hdr: *const ObjHeader, rows: usize, cols: usize) KError!RowMatrixSlice(dt.ElemType()) {
    const T = dt.ElemType();
    const d: *const DenseHeader = @fieldParentPtr("header", hdr);
    const slots = d.payloadConst(.val);

    // Zero-copy fast paths: all rows are contiguous or transposed StridedView slices of one DenseHeader
    if (slots[0].asObj().kind == .strided_view) {
        const v0: *const StridedView = @fieldParentPtr("header", slots[0].asObj());
        const base = v0.base;
        const start = v0.elem_offset;
        if (v0.strides[0] == 1) {
            var contiguous = true;
            for (slots[1..], 1..) |sv, r| {
                const rh = sv.asObj();
                if (rh.kind != .strided_view) {
                    contiguous = false;
                    break;
                }
                const vr: *const StridedView = @fieldParentPtr("header", rh);
                if (vr.base != base or vr.strides[0] != 1 or vr.elem_offset != start + r * cols) {
                    contiguous = false;
                    break;
                }
            }
            if (contiguous) {
                return .{
                    .rows = rows,
                    .cols = cols,
                    .ld = cols,
                    .trans = false,
                    .data = base.payloadConst(dt)[start .. start + rows * cols],
                    .base_dense = base,
                    .elem_offset = start,
                    .owned = null,
                };
            }
        } else if (v0.strides[0] == @as(isize, @intCast(rows))) {
            // Zero-copy transposed matrix (e.g. from `+a` where `a` is `cols x rows` row-major)
            var transposed = true;
            for (slots[1..], 1..) |sv, r| {
                const rh = sv.asObj();
                if (rh.kind != .strided_view) {
                    transposed = false;
                    break;
                }
                const vr: *const StridedView = @fieldParentPtr("header", rh);
                if (vr.base != base or vr.strides[0] != v0.strides[0] or vr.elem_offset != start + r) {
                    transposed = false;
                    break;
                }
            }
            if (transposed) {
                return .{
                    .rows = rows,
                    .cols = cols,
                    .ld = rows,
                    .trans = true,
                    .data = base.payloadConst(dt)[start .. start + rows * cols],
                    .base_dense = base,
                    .elem_offset = start,
                    .owned = null,
                };
            }
        }
    }

    // General pack path: copy each row into one contiguous temporary DenseHeader
    const packed_mat = try heap.allocDense(dt, rows * cols, null);
    errdefer heap.releaseHeader(&packed_mat.header);
    const dst = packed_mat.payloadMut(dt);
    for (slots, 0..) |sv, r| {
        const rh = sv.asObj();
        const row_dst = dst[r * cols .. (r + 1) * cols];
        if (array_mod.contiguousSlice(dt, rh)) |src| {
            @memcpy(row_dst, src);
        } else {
            loadChunk(T, rh, 0, row_dst);
        }
    }
    return .{
        .rows = rows,
        .cols = cols,
        .ld = cols,
        .trans = false,
        .data = packed_mat.payloadConst(dt),
        .base_dense = packed_mat,
        .elem_offset = 0,
        .owned = packed_mat,
    };
}

/// Fused matrix multiplication on K's list-of-rows representation (`M N#vec`, `(+/*)\:[A; B]`).
/// Returns `null` if either operand is not a rectangular float list-of-rows of matching inner dim.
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

    return switch (la_meta.dt) {
        inline .f32, .f64 => |dt| blk: {
            const T = dt.ElemType();
            const a_mat = try extractRowMatrix(dt, heap, left_hdr, m, k);
            defer if (a_mat.owned) |o| heap.releaseHeader(&o.header);
            const b_mat = try extractRowMatrix(dt, heap, right_hdr, k, n);
            defer if (b_mat.owned) |o| heap.releaseHeader(&o.header);

            const flat_c = try heap.allocDense(dt, m * n, null);
            defer heap.releaseHeader(&flat_c.header);

            var did_gpu = false;
            if (comptime gpu_mod.is_gpu_host) {
                if (gpu) |g| {
                    const a_cols = if (a_mat.trans) m else k;
                    const b_cols = if (b_mat.trans) k else n;
                    const ops = std.math.mul(usize, std.math.mul(usize, m, n) catch std.math.maxInt(usize), k) catch std.math.maxInt(usize);
                    const any_resident = a_mat.base_dense.header.flags.gpu_cached or b_mat.base_dense.header.flags.gpu_cached;
                    if ((any_resident or ops >= g.matmulMinOps(T)) and a_mat.elem_offset == 0 and a_mat.ld == a_cols and b_mat.elem_offset == 0 and b_mat.ld == b_cols) {
                        did_gpu = g.matmulResident(T, a_mat.base_dense, b_mat.base_dense, flat_c, m, n, k, a_mat.trans, b_mat.trans);
                    }
                }
            }
            if (!did_gpu) {
                const c_slice = flat_c.payloadMut(dt);
                if (gpu) |g| {
                    const ops = std.math.mul(usize, std.math.mul(usize, m, n) catch std.math.maxInt(usize), k) catch std.math.maxInt(usize);
                    if (ops >= g.matmulMinOps(T)) {
                        if (comptime dt == .f32) {
                            did_gpu = g.matmulF32NoCopy(
                                m,
                                n,
                                k,
                                a_mat.data,
                                a_mat.ld,
                                a_mat.trans,
                                b_mat.data,
                                b_mat.ld,
                                b_mat.trans,
                                c_slice,
                                n,
                                denseNoCopySpan(a_mat.base_dense, a_mat.elem_offset, 4),
                                denseNoCopySpan(b_mat.base_dense, b_mat.elem_offset, 4),
                                denseNoCopySpan(flat_c, 0, 4),
                            );
                        } else if (comptime dt == .f64 and gpu_mod.is_cuda) {
                            did_gpu = g.matmulF64(m, n, k, a_mat.data, a_mat.ld, a_mat.trans, b_mat.data, b_mat.ld, b_mat.trans, c_slice, n);
                        }
                    }
                }
                if (!did_gpu) {
                    blas_mod.matmulWithPool(T, pool, m, n, k, a_mat.data, a_mat.ld, a_mat.trans, b_mat.data, b_mat.ld, b_mat.trans, c_slice, n);
                }
            }

            // Wrap contiguous flat_c into K list-of-rows via zero-copy StridedView row slices
            const out_list = try array_mod.initDense(heap, .val, m);
            errdefer heap.release(out_list);
            const out_slots = @as(*DenseHeader, @fieldParentPtr("header", out_list.asObj())).payloadMut(.val);
            @memset(out_slots, Value.nil());
            for (0..m) |r| {
                out_slots[r] = try array_mod.sliceAxis0(heap, &flat_c.header, r * n, n, 1);
            }
            break :blk out_list;
        },
        else => null,
    };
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
pub fn reduceRows2D(
    heap: *Heap,
    pool: ?*MorselPool,
    comptime op: ReduceOp,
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

    // Fast path for contiguous row-major floats (`f16`/`bf16` stream via L1 `f32`, `f32`/`f64` direct)
    if (hdr.dtype.isFloat()) {
        if (hdr.dtype.isHalfFloat()) {
            const out = try heap.allocDense(.f32, rows, out_dims);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(.f32);
            var buf: [chunk_len]f32 = undefined;
            for (0..rows) |row| {
                var acc: f32 = if (op == .sum) 0.0 else if (op == .min) std.math.inf(f32) else -std.math.inf(f32);
                var c: usize = 0;
                while (c < cols) : (c += chunk_len) {
                    const cnt = @min(chunk_len, cols - c);
                    loadChunk(f32, hdr, row * cols + c, buf[0..cnt]);
                    const rval = reduceFloatSlice(f32, op, buf[0..cnt]);
                    acc = switch (op) {
                        .sum => acc + rval,
                        .min => @min(acc, rval),
                        .max => @max(acc, rval),
                    };
                }
                dst[row] = acc;
            }
            return Value.obj(&out.header);
        }
        return switch (hdr.dtype) {
            inline .f32, .f64 => |dt| blk: {
                const T = dt.ElemType();
                const out = try heap.allocDense(dt, rows, out_dims);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(dt);

                if (array_mod.contiguousSlice(dt, hdr)) |src| {
                    if ((comptime morsel_mod.supported) and pool != null and rows * cols >= parallel_min_len and rows >= 8) {
                        const Ctx = struct { src: []const T, dst: []T, cols: usize };
                        const worker = struct {
                            fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                                for (r.start..r.end) |row| {
                                    ctx.dst[row] = reduceFloatSlice(T, op, ctx.src[row * ctx.cols .. (row + 1) * ctx.cols]);
                                }
                            }
                        }.run;
                        const grain = @max(@as(usize, 1), 65536 / @max(cols, 1));
                        _ = pool.?.run(rows, grain, 8, Ctx{ .src = src, .dst = dst, .cols = cols }, worker);
                    } else {
                        for (0..rows) |row| {
                            dst[row] = reduceFloatSlice(T, op, src[row * cols .. (row + 1) * cols]);
                        }
                    }
                    break :blk Value.obj(&out.header);
                }

                // Strided 2D (e.g. transposed matrix `+z`)
                if (hdr.rank == 2) {
                    const view: *const StridedView = @fieldParentPtr("header", hdr);
                    const base_src = view.base.payloadConst(dt);
                    const s0 = view.strides[0];
                    const s1 = view.strides[1];
                    for (0..rows) |r| {
                        const row_base: isize = @as(isize, @intCast(view.elem_offset)) + @as(isize, @intCast(r)) * s0;
                        var acc: T = if (op == .sum) 0 else base_src[@intCast(row_base)];
                        const start_c: usize = if (op == .sum) 0 else 1;
                        for (start_c..cols) |c| {
                            const v = base_src[@intCast(row_base + @as(isize, @intCast(c)) * s1)];
                            acc = switch (op) {
                                .sum => acc + v,
                                .min => @min(acc, v),
                                .max => @max(acc, v),
                            };
                        }
                        dst[r] = acc;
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
                        const rval = reduceFloatSlice(T, op, buf[0..cnt]);
                        acc = switch (op) {
                            .sum => acc + rval,
                            .min => @min(acc, rval),
                            .max => @max(acc, rval),
                        };
                    }
                    dst[row] = acc;
                }
                break :blk Value.obj(&out.header);
            },
            else => unreachable,
        };
    }

    // Signed integer 2D matrices (`i8`/`i16`/`i32`/`i64`)
    if (hdr.dtype.isSignedInt()) {
        const out_dt: DType = if (op == .sum) .i64 else hdr.dtype;
        const out = try heap.allocDense(out_dt, rows, out_dims);
        errdefer heap.releaseHeader(&out.header);
        switch (hdr.dtype) {
            inline .i8, .i16, .i32, .i64 => |dt| {
                const T = dt.ElemType();
                if (array_mod.contiguousSlice(dt, hdr)) |src| {
                    if (comptime op == .sum) {
                        const dst = out.payloadMut(.i64);
                        for (0..rows) |r| dst[r] = reduceContiguousIntSlice(T, .sum, src[r * cols .. (r + 1) * cols]);
                    } else {
                        const dst = out.payloadMut(dt);
                        for (0..rows) |r| dst[r] = @intCast(reduceContiguousIntSlice(T, op, src[r * cols .. (r + 1) * cols]));
                    }
                    return Value.obj(&out.header);
                }
                const view: *const StridedView = @fieldParentPtr("header", hdr);
                const base_src = view.base.payloadConst(dt);
                const s0 = view.strides[0];
                const s1 = view.strides[1];
                for (0..rows) |r| {
                    const row_base: isize = @as(isize, @intCast(view.elem_offset)) + @as(isize, @intCast(r)) * s0;
                    if (comptime op == .sum) {
                        var acc: i64 = 0;
                        for (0..cols) |c| acc +%= @as(i64, base_src[@intCast(row_base + @as(isize, @intCast(c)) * s1)]);
                        out.payloadMut(.i64)[r] = acc;
                    } else {
                        var acc: T = base_src[@intCast(row_base)];
                        for (1..cols) |c| {
                            const v = base_src[@intCast(row_base + @as(isize, @intCast(c)) * s1)];
                            acc = if (op == .min) @min(acc, v) else @max(acc, v);
                        }
                        out.payloadMut(dt)[r] = acc;
                    }
                }
                return Value.obj(&out.header);
            },
            else => unreachable,
        }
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

    if (hdr.dtype.isHalfFloat()) {
        var buf: [chunk_len]f32 = undefined;
        for (0..rows) |row| {
            var best_idx: usize = 0;
            var best: f32 = if (descending) -std.math.inf(f32) else std.math.inf(f32);
            var have_best = false;
            var c: usize = 0;
            while (c < cols) : (c += chunk_len) {
                const cnt = @min(chunk_len, cols - c);
                loadChunk(f32, hdr, row * cols + c, buf[0..cnt]);
                for (0..cnt) |k| {
                    const v = buf[k];
                    const better = !have_best or (if (descending) ((best != best and v == v) or (v == v and v > best)) else ((best == best and v != v) or (v < best)));
                    if (better) {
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

    switch (hdr.dtype) {
        inline .f32, .f64, .i8, .i16, .i32, .i64, .u8 => |dt| {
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
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            const base_src = view.base.payloadConst(dt);
            const s0 = view.strides[0];
            const s1 = view.strides[1];
            const is_float = @typeInfo(T) == .float;
            for (0..rows) |r| {
                const row_base: isize = @as(isize, @intCast(view.elem_offset)) + @as(isize, @intCast(r)) * s0;
                var best_idx: usize = 0;
                var best: T = base_src[@intCast(row_base)];
                for (1..cols) |c| {
                    const v = base_src[@intCast(row_base + @as(isize, @intCast(c)) * s1)];
                    if (comptime is_float) {
                        if (!descending) {
                            if (best != best) break;
                            if (v != v or v < best) {
                                best = v;
                                best_idx = c;
                            }
                        } else {
                            if ((best != best and v == v) or (v == v and v > best)) {
                                best = v;
                                best_idx = c;
                            }
                        }
                    } else {
                        if (if (descending) v > best else v < best) {
                            best = v;
                            best_idx = c;
                        }
                    }
                }
                dst[r] = @intCast(best_idx);
            }
            return Value.obj(&out.header);
        },
        else => return error.Type,
    }
}

fn broadcast2DFloatSlice(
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
    switch (op) {
        inline else => |cop| {
            for (row_start..row_end) |row| {
                const mr = m[row * cols .. (row + 1) * cols];
                const dr = d[row * cols .. (row + 1) * cols];
                if (by_row) {
                    if (swap) simdFloatBinary(T, cop, v, mr, dr) else simdFloatBinary(T, cop, mr, v, dr);
                } else {
                    simdFloatBinaryScalar(T, cop, mr, v[row], swap, dr);
                }
            }
        },
    }
}

/// 2D broadcast `(M, N) op (M,)` (leading-axis / column broadcast, `by_row = false`)
/// or `(M, N) op\: (N,)` (trailing-axis / row bias broadcast, `by_row = true`).
pub fn broadcast2DReuse(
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
                            switch (op) {
                                inline else => |cop| simdFloatBinaryScalar(T, cop, m_chunk[0..cnt], sc_buf[0], swap, dst[row_off + c .. row_off + c + cnt]),
                            }
                        }
                    } else {
                        var c: usize = 0;
                        while (c < cols) : (c += chunk_len) {
                            const cnt = @min(chunk_len, cols - c);
                            loadChunk(T, mat_hdr, row_off + c, m_chunk[0..cnt]);
                            loadChunk(T, vec_hdr, c, v_chunk[0..cnt]);
                            switch (op) {
                                inline else => |cop| if (swap) {
                                    simdFloatBinary(T, cop, v_chunk[0..cnt], m_chunk[0..cnt], dst[row_off + c .. row_off + c + cnt]);
                                } else {
                                    simdFloatBinary(T, cop, m_chunk[0..cnt], v_chunk[0..cnt], dst[row_off + c .. row_off + c + cnt]);
                                },
                            }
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
                dst64[row_off + c + k] = switch (op) {
                    .add => a +% b,
                    .sub => a -% b,
                    .mul => a *% b,
                    .min => @min(a, b),
                    .max => @max(a, b),
                    .div => unreachable,
                };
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
