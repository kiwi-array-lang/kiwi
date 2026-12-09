const std = @import("std");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const accounting = @import("accounting_allocator.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const DType = heap_mod.DType;
const Heap = heap_mod.Heap;
const ObjHeader = heap_mod.ObjHeader;
const DenseHeader = heap_mod.DenseHeader;
const StridedView = heap_mod.StridedView;
const RangeArray = heap_mod.RangeArray;
const StringArray = heap_mod.StringArray;
const max_rank = heap_mod.max_rank;

pub inline fn bitGet(words: []const u64, idx: usize) bool {
    return ((words[idx >> 6] >> @intCast(idx & 63)) & 1) != 0;
}

pub inline fn bitSet(words: []u64, idx: usize, v: bool) void {
    const mask = @as(u64, 1) << @intCast(idx & 63);
    if (v) {
        words[idx >> 6] |= mask;
    } else {
        words[idx >> 6] &= ~mask;
    }
}

pub inline fn clearUnusedBitTail(words: []u64, bit_len: usize) void {
    const rem = bit_len & 63;
    if (rem != 0 and words.len > 0) {
        words[words.len - 1] &= (@as(u64, 1) << @intCast(rem)) - 1;
    }
}

pub inline fn asArrayHeader(v: Value) ?*ObjHeader {
    if (v.tag() != .obj) return null;
    const hdr = v.asObj();
    return switch (hdr.kind) {
        .dense_array, .strided_view, .range_array, .string_array => hdr,
        else => null,
    };
}

pub inline fn arrayLen(hdr: *const ObjHeader) usize {
    return switch (hdr.kind) {
        .dense_array => @as(*const DenseHeader, @fieldParentPtr("header", hdr)).len,
        .strided_view => @as(*const StridedView, @fieldParentPtr("header", hdr)).len,
        .range_array => @as(*const RangeArray, @fieldParentPtr("header", hdr)).len,
        .string_array => @as(*const StringArray, @fieldParentPtr("header", hdr)).len,
        else => unreachable,
    };
}

pub inline fn arrayRank(hdr: *const ObjHeader) u8 {
    return hdr.rank;
}

pub inline fn arrayDims(hdr: *const ObjHeader, scratch: *[1]usize) []const usize {
    return switch (hdr.kind) {
        .dense_array => @as(*const DenseHeader, @fieldParentPtr("header", hdr)).dimsSlice(scratch),
        .strided_view => @as(*const StridedView, @fieldParentPtr("header", hdr)).dims(),
        .range_array => blk: {
            scratch[0] = @as(*const RangeArray, @fieldParentPtr("header", hdr)).len;
            break :blk scratch[0..1];
        },
        .string_array => blk: {
            scratch[0] = @as(*const StringArray, @fieldParentPtr("header", hdr)).len;
            break :blk scratch[0..1];
        },
        else => unreachable,
    };
}

noinline fn axis0LenRankN(hdr: *const ObjHeader) usize {
    var scratch: [1]usize = undefined;
    return arrayDims(hdr, &scratch)[0];
}

/// Length along axis 0 (element count for 1D arrays, row count `dims[0]` for rank >= 2 arrays).
pub inline fn axis0Len(hdr: *const ObjHeader) usize {
    if (hdr.rank == 1) return arrayLen(hdr);
    return axis0LenRankN(hdr);
}

noinline fn getAxis0ItemRankN(heap: *Heap, hdr: *const ObjHeader, idx: usize) KError!Value {
    const p = extractStridedParams(@constCast(hdr));
    if (idx >= p.shape[0]) return error.Index;
    const new_off_i128 = @as(i128, @intCast(p.elem_offset)) + @as(i128, @intCast(idx)) * @as(i128, p.strides[0]);
    const new_off = std.math.cast(usize, new_off_i128) orelse return error.Domain;
    const sub_len = if (p.shape[0] == 0) 0 else p.len / p.shape[0];
    const view = try heap.allocStrided(p.base, new_off, sub_len, p.shape[1..p.rank], p.strides[1..p.rank]);
    return Value.obj(&view.header);
}

/// O(1) axis-0 item access: returns scalar element for rank-1 arrays, or a zero-copy
/// flat `StridedView` of row/slice `idx` (rank - 1) for rank >= 2 arrays.
pub inline fn getAxis0Item(heap: *Heap, hdr: *const ObjHeader, idx: usize) KError!Value {
    if (hdr.rank == 1) return getElement(heap, hdr, idx);
    return getAxis0ItemRankN(heap, hdr, idx);
}

pub fn rowMajorStrides(dims: []const usize, out: *[max_rank]isize) void {
    out.* = @splat(0);
    if (dims.len == 0) return;
    var stride: isize = 1;
    var axis: usize = dims.len;
    while (axis > 0) {
        axis -= 1;
        out[axis] = stride;
        stride *= @intCast(dims[axis]);
    }
}

pub fn stridedPhysicalIndex(view: *const StridedView, flat_idx: usize) usize {
    std.debug.assert(flat_idx < view.len);
    if (view.header.rank == 1) {
        const offset = @as(isize, @intCast(view.elem_offset)) + @as(isize, @intCast(flat_idx)) * view.strides[0];
        return @intCast(offset);
    }
    var rem = flat_idx;
    var offset: isize = @intCast(view.elem_offset);
    var axis: usize = view.header.rank;
    while (axis > 0) {
        axis -= 1;
        const dim = view.shape[axis];
        const coord = rem % dim;
        rem /= dim;
        offset += @as(isize, @intCast(coord)) * view.strides[axis];
    }
    return @intCast(offset);
}

/// Zero-copy contiguous typed slice when `hdr` is a dense array or contiguous strided view
/// (for `.bit`, requires byte/word-aligned `elem_offset == 0`).
pub fn contiguousSlice(comptime dt: DType, hdr: *const ObjHeader) ?[]const dt.ElemType() {
    if (hdr.dtype != dt) return null;
    switch (hdr.kind) {
        .dense_array => {
            const dense: *const DenseHeader = @fieldParentPtr("header", hdr);
            return dense.payloadConst(dt);
        },
        .strided_view => {
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            if (!view.isContiguous()) return null;
            if (dt == .bit) {
                if ((view.elem_offset & 63) != 0) return null;
                const word_start = view.elem_offset >> 6;
                const word_count = DType.bitWordCount(view.len);
                return view.base.payloadConst(.bit)[word_start .. word_start + word_count];
            }
            return view.base.payloadConst(dt)[view.elem_offset .. view.elem_offset + view.len];
        },
        .range_array, .string_array => return null,
        else => unreachable,
    }
}

pub fn initDense(heap: *Heap, dt: DType, elem_len: usize) KError!Value {
    const dense = try heap.allocDense(dt, elem_len, null);
    return Value.obj(&dense.header);
}

pub fn initDenseWithShape(heap: *Heap, dt: DType, dims: []const usize) KError!Value {
    var total: usize = 1;
    for (dims) |d| total = std.math.mul(usize, total, d) catch return error.OutOfMemory;
    const dense = try heap.allocDense(dt, total, dims);
    return Value.obj(&dense.header);
}

pub fn fromSlice(heap: *Heap, comptime dt: DType, items: []const dt.ElemType()) KError!Value {
    if (comptime dt == .bit) @compileError("use fromBoolSlice for .bit arrays");
    const dense = try heap.allocDense(dt, items.len, null);
    const dst = dense.payloadMut(dt);
    if (comptime dt == .val) {
        for (items, 0..) |v, i| dst[i] = heap.retain(v);
    } else {
        @memcpy(dst, items);
    }
    return Value.obj(&dense.header);
}

pub fn fromBoolSlice(heap: *Heap, items: []const bool) KError!Value {
    const dense = try heap.allocDense(.bit, items.len, null);
    const words = dense.payloadMut(.bit);
    for (items, 0..) |b, i| {
        if (b) bitSet(words, i, true);
    }
    return Value.obj(&dense.header);
}

pub fn fromString(heap: *Heap, bytes: []const u8) KError!Value {
    return fromSlice(heap, .u8, bytes);
}

pub fn initRange(heap: *Heap, start: i64, step: i64, len: usize) KError!Value {
    const r = try heap.allocRange(start, step, len);
    return Value.obj(&r.header);
}

pub fn initIota(heap: *Heap, n: usize) KError!Value {
    return initRange(heap, 0, 1, n);
}

pub fn getDenseElement(heap: *Heap, dense: *const DenseHeader, idx: usize) KError!Value {
    std.debug.assert(idx < dense.len);
    if (comptime heap_mod.is_gpu_host) {
        if (dense.header.flags.gpu_dirty) {
            if (heap_mod.gpu_peek_fn) |peek| {
                const dt = dense.header.dtype;
                if (dt != .bit and dt != .val) {
                    const eb = dt.elemBytes();
                    var raw: [8]u8 align(8) = undefined;
                    if (peek(dense, idx * eb, raw[0..eb])) {
                        return switch (dt) {
                            .u8 => Value.char(raw[0]),
                            .i8 => Value.inlineInt(@as(i64, @as(i8, @bitCast(raw[0])))),
                            .i16 => Value.inlineInt(@as(i64, std.mem.bytesToValue(i16, raw[0..2]))),
                            .i32 => Value.inlineInt(@as(i64, std.mem.bytesToValue(i32, raw[0..4]))),
                            .i64 => heap.intValue(std.mem.bytesToValue(i64, raw[0..8])),
                            .f16 => Value.float32(@floatCast(std.mem.bytesToValue(f16, raw[0..2]))),
                            .bf16 => Value.float32(heap_mod.bf16ToF32(std.mem.bytesToValue(u16, raw[0..2]))),
                            .f32 => Value.float32(std.mem.bytesToValue(f32, raw[0..4])),
                            .f64 => Value.float(std.mem.bytesToValue(f64, raw[0..8])),
                            .sym => Value.sym(std.mem.bytesToValue(u32, raw[0..4])),
                            .bit, .val => unreachable,
                        };
                    }
                }
            }
        }
    }
    return switch (dense.header.dtype) {
        .bit => Value.fromBool(bitGet(dense.payloadConst(.bit), idx)),
        .u8 => Value.char(dense.payloadConst(.u8)[idx]),
        .i8 => Value.inlineInt(@as(i64, dense.payloadConst(.i8)[idx])),
        .i16 => Value.inlineInt(@as(i64, dense.payloadConst(.i16)[idx])),
        .i32 => Value.inlineInt(@as(i64, dense.payloadConst(.i32)[idx])),
        .i64 => heap.intValue(dense.payloadConst(.i64)[idx]),
        .f16 => Value.float32(@floatCast(dense.payloadConst(.f16)[idx])),
        .bf16 => Value.float32(heap_mod.bf16ToF32(dense.payloadConst(.bf16)[idx])),
        .f32 => Value.float32(dense.payloadConst(.f32)[idx]),
        .f64 => Value.float(dense.payloadConst(.f64)[idx]),
        .sym => Value.sym(dense.payloadConst(.sym)[idx]),
        .val => heap.retain(dense.payloadConst(.val)[idx]),
    };
}

pub fn getElement(heap: *Heap, hdr: *const ObjHeader, flat_idx: usize) KError!Value {
    if (flat_idx >= arrayLen(hdr)) return error.Index;
    return switch (hdr.kind) {
        .dense_array => getDenseElement(heap, @fieldParentPtr("header", hdr), flat_idx),
        .strided_view => blk: {
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            const phys = stridedPhysicalIndex(view, flat_idx);
            break :blk getDenseElement(heap, view.base, phys);
        },
        .range_array => blk: {
            const r: *const RangeArray = @fieldParentPtr("header", hdr);
            const val_i128 = @as(i128, r.start) + @as(i128, @intCast(flat_idx)) * @as(i128, r.step);
            const val_i64 = std.math.cast(i64, val_i128) orelse return error.Domain;
            break :blk heap.intValue(val_i64);
        },
        .string_array => blk: {
            const sa: *const StringArray = @fieldParentPtr("header", hdr);
            break :blk fromSlice(heap, .u8, sa.sliceAt(flat_idx));
        },
        else => unreachable,
    };
}

fn writeDenseElement(heap: *Heap, dense: *DenseHeader, idx: usize, elem: Value, replace_existing: bool) KError!void {
    switch (dense.header.dtype) {
        .bit => {
            const b = switch (elem.tag()) {
                .bool => elem.asBool(),
                .int => switch (elem.asInt()) {
                    0 => false,
                    1 => true,
                    else => return error.Type,
                },
                else => return error.Type,
            };
            bitSet(dense.payloadCapacityMut(.bit), idx, b);
        },
        .u8 => {
            const v: u8 = switch (elem.tag()) {
                .char => elem.asChar(),
                .int => std.math.cast(u8, elem.asInt()) orelse return error.Type,
                else => return error.Type,
            };
            dense.payloadCapacityMut(.u8)[idx] = v;
        },
        .i8 => {
            if (elem.tag() != .int) return error.Type;
            const v = std.math.cast(i8, elem.asInt()) orelse return error.Type;
            dense.payloadCapacityMut(.i8)[idx] = v;
        },
        .i16 => {
            if (elem.tag() != .int) return error.Type;
            const v = std.math.cast(i16, elem.asInt()) orelse return error.Type;
            dense.payloadCapacityMut(.i16)[idx] = v;
        },
        .i32 => {
            if (elem.tag() != .int) return error.Type;
            const v = std.math.cast(i32, elem.asInt()) orelse return error.Type;
            dense.payloadCapacityMut(.i32)[idx] = v;
        },
        .i64 => {
            if (elem.tag() != .int) return error.Type;
            dense.payloadCapacityMut(.i64)[idx] = elem.asInt();
        },
        .f16 => {
            const v: f32 = switch (elem.tag()) {
                .float32 => elem.asFloat32(),
                .float => @floatCast(elem.asFloat()),
                .int => @floatFromInt(elem.asInt()),
                else => return error.Type,
            };
            dense.payloadCapacityMut(.f16)[idx] = @floatCast(v);
        },
        .bf16 => {
            const v: f32 = switch (elem.tag()) {
                .float32 => elem.asFloat32(),
                .float => @floatCast(elem.asFloat()),
                .int => @floatFromInt(elem.asInt()),
                else => return error.Type,
            };
            dense.payloadCapacityMut(.bf16)[idx] = heap_mod.f32ToBf16(v);
        },
        .f32 => {
            const v: f32 = switch (elem.tag()) {
                .float32 => elem.asFloat32(),
                .float => @floatCast(elem.asFloat()),
                .int => @floatFromInt(elem.asInt()),
                else => return error.Type,
            };
            dense.payloadCapacityMut(.f32)[idx] = v;
        },
        .f64 => {
            const v: f64 = switch (elem.tag()) {
                .float, .float32 => elem.asFloat(),
                .int => @floatFromInt(elem.asInt()),
                else => return error.Type,
            };
            dense.payloadCapacityMut(.f64)[idx] = v;
        },
        .sym => {
            if (elem.tag() != .sym) return error.Type;
            dense.payloadCapacityMut(.sym)[idx] = elem.asSym();
        },
        .val => {
            const slot = &dense.payloadCapacityMut(.val)[idx];
            if (replace_existing) heap.release(slot.*);
            slot.* = heap.retain(elem);
        },
    }
}

const StridedParams = struct {
    base: *DenseHeader,
    elem_offset: usize,
    rank: u8,
    len: usize,
    shape: [max_rank]usize,
    strides: [max_rank]isize,
};

fn extractStridedParams(hdr: *ObjHeader) StridedParams {
    return switch (hdr.kind) {
        .dense_array => blk: {
            const dense: *DenseHeader = @fieldParentPtr("header", hdr);
            var scratch: [1]usize = undefined;
            const dims = dense.dimsSlice(&scratch);
            var shape: [max_rank]usize = @splat(0);
            @memcpy(shape[0..dims.len], dims);
            var strides: [max_rank]isize = @splat(0);
            rowMajorStrides(dims, &strides);
            break :blk .{
                .base = dense,
                .elem_offset = 0,
                .rank = dense.header.rank,
                .len = dense.len,
                .shape = shape,
                .strides = strides,
            };
        },
        .strided_view => blk: {
            const view: *StridedView = @fieldParentPtr("header", hdr);
            break :blk .{
                .base = view.base,
                .elem_offset = view.elem_offset,
                .rank = view.header.rank,
                .len = view.len,
                .shape = view.shape,
                .strides = view.strides,
            };
        },
        else => unreachable,
    };
}

/// O(rank) axis-0 slice with signed step. Composes directly onto flat `StridedView`
/// (never nesting views) or into a new `RangeArray` for ranges.
pub fn sliceAxis0(heap: *Heap, hdr: *ObjHeader, start: usize, count: usize, step: isize) KError!Value {
    if (hdr.kind == .string_array) {
        const sa: *const StringArray = @fieldParentPtr("header", hdr);
        if (count == 0) {
            const empty = try heap.allocStringArray(0, 0);
            return Value.obj(&empty.header);
        }
        if (start >= sa.len) return error.Index;
        const last_i128 = @as(i128, @intCast(start)) + @as(i128, @intCast(count - 1)) * @as(i128, step);
        if (last_i128 < 0 or last_i128 >= @as(i128, @intCast(sa.len))) return error.Index;
        if (step == 1) {
            const o0: usize = sa.offsets[start];
            const o1: usize = sa.offsets[start + count];
            const nbytes = o1 - o0;
            const out_sa = try heap.allocStringArray(count, nbytes);
            const base32: u32 = @intCast(o0);
            for (0..count + 1) |i| out_sa.offsets[i] = sa.offsets[start + i] - base32;
            if (nbytes > 0) @memcpy(out_sa.bytes, sa.bytes[o0..o1]);
            return Value.obj(&out_sa.header);
        }
        var total_bytes: usize = 0;
        var cur: isize = @intCast(start);
        for (0..count) |_| {
            const idx: usize = @intCast(cur);
            total_bytes += sa.offsets[idx + 1] - sa.offsets[idx];
            cur += step;
        }
        const out_sa = try heap.allocStringArray(count, total_bytes);
        var bpos: usize = 0;
        cur = @intCast(start);
        out_sa.offsets[0] = 0;
        for (0..count) |i| {
            const s = sa.sliceAt(@intCast(cur));
            if (s.len > 0) {
                @memcpy(out_sa.bytes[bpos .. bpos + s.len], s);
                bpos += s.len;
            }
            out_sa.offsets[i + 1] = @intCast(bpos);
            cur += step;
        }
        return Value.obj(&out_sa.header);
    }

    if (hdr.kind == .range_array) {
        const r: *RangeArray = @fieldParentPtr("header", hdr);
        if (count == 0) return initRange(heap, 0, 1, 0);
        if (start >= r.len) return error.Index;
        const last_idx_i128 = @as(i128, @intCast(start)) + @as(i128, @intCast(count - 1)) * @as(i128, step);
        if (last_idx_i128 < 0 or last_idx_i128 >= @as(i128, @intCast(r.len))) return error.Index;
        const new_start_i128 = @as(i128, r.start) + @as(i128, @intCast(start)) * @as(i128, r.step);
        const new_step_i128 = @as(i128, r.step) * @as(i128, step);
        const new_start = std.math.cast(i64, new_start_i128) orelse return error.Domain;
        const new_step = std.math.cast(i64, new_step_i128) orelse return error.Domain;
        return initRange(heap, new_start, new_step, count);
    }

    var p = extractStridedParams(hdr);
    const axis0 = p.shape[0];
    if (count == 0) {
        p.shape[0] = 0;
        const view = try heap.allocStrided(p.base, 0, 0, p.shape[0..p.rank], p.strides[0..p.rank]);
        return Value.obj(&view.header);
    }
    if (start >= axis0) return error.Index;
    const last_row = @as(i128, @intCast(start)) + @as(i128, @intCast(count - 1)) * @as(i128, step);
    if (last_row < 0 or last_row >= @as(i128, @intCast(axis0))) return error.Index;

    const new_offset_i128 = @as(i128, @intCast(p.elem_offset)) + @as(i128, @intCast(start)) * @as(i128, p.strides[0]);
    const new_stride_i128 = @as(i128, p.strides[0]) * @as(i128, step);
    const new_offset = std.math.cast(usize, new_offset_i128) orelse return error.Domain;
    const new_stride = std.math.cast(isize, new_stride_i128) orelse return error.Domain;

    const row_elems = if (axis0 == 0) 0 else p.len / axis0;
    const new_len = std.math.mul(usize, row_elems, count) catch return error.OutOfMemory;
    p.shape[0] = count;
    p.strides[0] = new_stride;
    const view = try heap.allocStrided(p.base, new_offset, new_len, p.shape[0..p.rank], p.strides[0..p.rank]);
    return Value.obj(&view.header);
}

/// O(1) reversal along axis 0 (works uniformly on strings, numeric vectors, matrices, ranges, and boxed lists).
pub fn reverseAxis0(heap: *Heap, hdr: *ObjHeader) KError!Value {
    var scratch: [1]usize = undefined;
    const axis0 = arrayDims(hdr, &scratch)[0];
    if (axis0 <= 1) {
        heap.retainHeader(hdr);
        return Value.obj(hdr);
    }
    return sliceAxis0(heap, hdr, axis0 - 1, axis0, -1);
}

/// O(1) last-2-dims transpose via flat strided view (works for rank >= 2, e.g. 2D `[M,N]->[N,M]` and 3D/4D batched `[...,T,D]->[...,D,T]`).
pub fn transposeLast2D(heap: *Heap, hdr: *ObjHeader) KError!Value {
    if (hdr.rank < 2) return error.Rank;
    const r: usize = hdr.rank;
    var p = extractStridedParams(hdr);
    std.mem.swap(usize, &p.shape[r - 2], &p.shape[r - 1]);
    std.mem.swap(isize, &p.strides[r - 2], &p.strides[r - 1]);
    const view = try heap.allocStrided(p.base, p.elem_offset, p.len, p.shape[0..r], p.strides[0..r]);
    return Value.obj(&view.header);
}

/// O(1) 2D transpose via flat strided view.
pub fn transpose2D(heap: *Heap, hdr: *ObjHeader) KError!Value {
    if (hdr.rank != 2) return error.Rank;
    return transposeLast2D(heap, hdr);
}

/// O(1) view reshape when contiguous; materializes once into `new_dims` when non-contiguous or range.
pub fn reshape(heap: *Heap, hdr: *ObjHeader, new_dims: []const usize) KError!Value {
    if (new_dims.len == 0 or new_dims.len > max_rank) return error.Rank;
    var expected: usize = 1;
    for (new_dims) |d| expected = std.math.mul(usize, expected, d) catch return error.OutOfMemory;
    if (expected != arrayLen(hdr)) return error.Length;

    switch (hdr.kind) {
        .dense_array => {
            const dense: *DenseHeader = @fieldParentPtr("header", hdr);
            var strides: [max_rank]isize = @splat(0);
            rowMajorStrides(new_dims, &strides);
            const view = try heap.allocStrided(dense, 0, dense.len, new_dims, strides[0..new_dims.len]);
            return Value.obj(&view.header);
        },
        .strided_view => {
            const view: *StridedView = @fieldParentPtr("header", hdr);
            if (view.isContiguous()) {
                var strides: [max_rank]isize = @splat(0);
                rowMajorStrides(new_dims, &strides);
                const reshaped = try heap.allocStrided(view.base, view.elem_offset, view.len, new_dims, strides[0..new_dims.len]);
                return Value.obj(&reshaped.header);
            }
            const materialized = try materializeFreshWithShape(heap, hdr, new_dims);
            return Value.obj(&materialized.header);
        },
        .range_array, .string_array => {
            const materialized = try materializeFreshWithShape(heap, hdr, new_dims);
            return Value.obj(&materialized.header);
        },
        else => unreachable,
    }
}

/// Returns a retained `DenseHeader` (zero-copy if already `.dense_array`).
pub fn ensureDense(heap: *Heap, hdr: *ObjHeader) KError!*DenseHeader {
    if (hdr.kind == .dense_array) {
        heap.retainHeader(hdr);
        return @fieldParentPtr("header", hdr);
    }
    var scratch: [1]usize = undefined;
    const dims = arrayDims(hdr, &scratch);
    return materializeFreshWithShape(heap, hdr, dims);
}

/// Always produces a fresh unique (`ref_count == 1`) `DenseHeader` with `dims`.
pub fn materializeFreshWithShape(heap: *Heap, hdr: *ObjHeader, dims: []const usize) KError!*DenseHeader {
    const len = arrayLen(hdr);
    const out = try heap.allocDense(hdr.dtype, len, dims);
    errdefer heap.releaseHeader(&out.header);

    switch (hdr.kind) {
        .range_array => {
            const r: *const RangeArray = @fieldParentPtr("header", hdr);
            switch (out.header.dtype) {
                .i32 => {
                    const dst = out.payloadMut(.i32);
                    for (dst, 0..) |*slot, i| {
                        const v = @as(i128, r.start) + @as(i128, @intCast(i)) * @as(i128, r.step);
                        slot.* = @intCast(v);
                    }
                },
                .i64 => {
                    const dst = out.payloadMut(.i64);
                    for (dst, 0..) |*slot, i| {
                        const v = @as(i128, r.start) + @as(i128, @intCast(i)) * @as(i128, r.step);
                        slot.* = std.math.cast(i64, v) orelse return error.Domain;
                    }
                },
                else => unreachable,
            }
        },
        .dense_array => {
            const src: *const DenseHeader = @fieldParentPtr("header", hdr);
            copyDenseElements(heap, out, src, 0, len);
        },
        .strided_view => {
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            if (view.isContiguous()) {
                copyDenseSlice(heap, out, view.base, view.elem_offset, len);
            } else {
                copyStridedElements(heap, out, view);
            }
        },
        .string_array => {
            const sa: *const StringArray = @fieldParentPtr("header", hdr);
            const dst = out.payloadMut(.val);
            @memset(dst, Value.nil());
            for (0..len) |i| dst[i] = try fromSlice(heap, .u8, sa.sliceAt(i));
        },
        else => unreachable,
    }
    return out;
}

fn copyDenseElements(heap: *Heap, dst: *DenseHeader, src: *const DenseHeader, src_offset: usize, count: usize) void {
    copyDenseSlice(heap, dst, src, src_offset, count);
}

fn copyDenseSlice(heap: *Heap, dst: *DenseHeader, src: *const DenseHeader, src_offset: usize, count: usize) void {
    switch (dst.header.dtype) {
        .bit => {
            const dst_words = dst.payloadMut(.bit);
            const src_words = src.payloadConst(.bit);
            if ((src_offset & 63) == 0) {
                const word_start = src_offset >> 6;
                const word_count = DType.bitWordCount(count);
                @memcpy(dst_words[0..word_count], src_words[word_start .. word_start + word_count]);
                clearUnusedBitTail(dst_words, count);
            } else {
                for (0..count) |i| {
                    if (bitGet(src_words, src_offset + i)) bitSet(dst_words, i, true);
                }
            }
        },
        .val => {
            const dst_items = dst.payloadMut(.val);
            const src_items = src.payloadConst(.val)[src_offset .. src_offset + count];
            for (dst_items, src_items) |*d, s| d.* = heap.retain(s);
        },
        inline else => |dt| {
            const dst_items = dst.payloadMut(dt);
            const src_items = src.payloadConst(dt)[src_offset .. src_offset + count];
            @memcpy(dst_items, src_items);
        },
    }
}

fn copyStridedElements(heap: *Heap, dst: *DenseHeader, view: *const StridedView) void {
    const count = view.len;
    switch (dst.header.dtype) {
        .bit => {
            const dst_words = dst.payloadMut(.bit);
            const src_words = view.base.payloadConst(.bit);
            for (0..count) |i| {
                if (bitGet(src_words, stridedPhysicalIndex(view, i))) bitSet(dst_words, i, true);
            }
        },
        .val => {
            const dst_items = dst.payloadMut(.val);
            const src_items = view.base.payloadConst(.val);
            for (0..count) |i| {
                dst_items[i] = heap.retain(src_items[stridedPhysicalIndex(view, i)]);
            }
        },
        inline else => |dt| {
            const dst_items = dst.payloadMut(dt);
            const src_items = view.base.payloadConst(dt);
            for (0..count) |i| {
                dst_items[i] = src_items[stridedPhysicalIndex(view, i)];
            }
        },
    }
}

/// COW in-place append of a scalar element onto a rank-1 array `target.*`.
/// On OOM or type error, `target.*` is untouched and no memory leaks.
pub fn appendScalar(heap: *Heap, target: *Value, elem: Value) KError!void {
    const hdr = asArrayHeader(target.*) orelse return error.Type;
    if (hdr.rank != 1) return error.Rank;
    const dt = hdr.dtype;
    const old_len = arrayLen(hdr);
    const new_len = std.math.add(usize, old_len, 1) catch return error.OutOfMemory;
    const needed_bytes = try dt.payloadBytes(new_len);

    // Fast path: unique dense vector with spare capacity -> true O(1) in-place write.
    if (hdr.kind == .dense_array and hdr.isUnique()) {
        const dense: *DenseHeader = @fieldParentPtr("header", hdr);
        if (needed_bytes <= dense.cap_bytes) {
            if (dt == .bit and DType.bitWordCount(new_len) > DType.bitWordCount(old_len)) {
                dense.payloadCapacityMut(.bit)[DType.bitWordCount(old_len)] = 0;
            }
            try writeDenseElement(heap, dense, old_len, elem, false);
            dense.len = new_len;
            dense.header.flags = .{};
            return;
        }
    }

    // Grow or COW-clone into a fresh power-of-two DenseHeader, then swap atomically.
    const next_dense = try heap.allocDense(dt, new_len, null);
    next_dense.len = 0; // Safe for errdefer before prefix elements are populated.
    errdefer heap.releaseHeader(&next_dense.header);

    try appendArrayIntoDense(heap, next_dense, 0, hdr);
    next_dense.len = old_len;
    try writeDenseElement(heap, next_dense, old_len, elem, false);
    next_dense.len = new_len;
    if (dt == .bit) clearUnusedBitTail(next_dense.payloadMut(.bit), new_len);

    const old = target.*;
    target.* = Value.obj(&next_dense.header);
    heap.release(old);
}

/// Eager rank-1 concatenation of matching-dtype arrays with COW in-place append on `left.*`.
pub fn concatSameDType(heap: *Heap, left: *Value, right: Value) KError!void {
    const lhdr = asArrayHeader(left.*) orelse return error.Type;
    const rhdr = asArrayHeader(right) orelse return error.Type;
    if (lhdr.rank != 1 or rhdr.rank != 1) return error.Rank;
    if (lhdr.dtype != rhdr.dtype) return error.Type;

    const dt = lhdr.dtype;
    const llen = arrayLen(lhdr);
    const rlen = arrayLen(rhdr);
    if (rlen == 0) return;

    const new_len = std.math.add(usize, llen, rlen) catch return error.OutOfMemory;
    if (lhdr.kind == .string_array and rhdr.kind == .string_array) {
        const lsa: *const StringArray = @fieldParentPtr("header", lhdr);
        const rsa: *const StringArray = @fieldParentPtr("header", rhdr);
        const total_bytes = std.math.add(usize, lsa.bytes.len, rsa.bytes.len) catch return error.OutOfMemory;
        if (total_bytes <= std.math.maxInt(u32)) {
            const out_sa = try heap.allocStringArray(new_len, total_bytes);
            @memcpy(out_sa.offsets[0 .. llen + 1], lsa.offsets[0 .. llen + 1]);
            const base_off: u32 = @intCast(lsa.bytes.len);
            for (0..rlen) |i| out_sa.offsets[llen + 1 + i] = base_off + rsa.offsets[1 + i];
            if (lsa.bytes.len > 0) @memcpy(out_sa.bytes[0..lsa.bytes.len], lsa.bytes);
            if (rsa.bytes.len > 0) @memcpy(out_sa.bytes[lsa.bytes.len..total_bytes], rsa.bytes);
            const old = left.*;
            left.* = Value.obj(&out_sa.header);
            heap.release(old);
            return;
        }
    }
    const needed_bytes = try dt.payloadBytes(new_len);

    // Self-concat (`x,x`) must not alias during memcpy.
    const same_obj = lhdr == rhdr;
    if (!same_obj and lhdr.kind == .dense_array and lhdr.isUnique()) {
        const dense: *DenseHeader = @fieldParentPtr("header", lhdr);
        if (needed_bytes <= dense.cap_bytes) {
            if (dt == .bit) {
                const old_words = DType.bitWordCount(llen);
                const new_words = DType.bitWordCount(new_len);
                if (new_words > old_words) {
                    @memset(dense.payloadCapacityMut(.bit)[old_words..new_words], 0);
                }
            }
            try appendArrayIntoDense(heap, dense, llen, rhdr);
            dense.len = new_len;
            if (dt == .bit) clearUnusedBitTail(dense.payloadMut(.bit), new_len);
            dense.header.flags = .{};
            return;
        }
    }

    const next_dense = try heap.allocDense(dt, new_len, null);
    next_dense.len = 0;
    errdefer heap.releaseHeader(&next_dense.header);

    try appendArrayIntoDense(heap, next_dense, 0, lhdr);
    next_dense.len = llen;
    try appendArrayIntoDense(heap, next_dense, llen, rhdr);
    next_dense.len = new_len;
    if (dt == .bit) clearUnusedBitTail(next_dense.payloadMut(.bit), new_len);

    const old = left.*;
    left.* = Value.obj(&next_dense.header);
    heap.release(old);
}

fn appendArrayIntoDense(heap: *Heap, dst: *DenseHeader, dst_offset: usize, src_hdr: *const ObjHeader) KError!void {
    const count = arrayLen(src_hdr);
    if (count == 0) return;
    const dt = dst.header.dtype;
    std.debug.assert(src_hdr.dtype == dt);

    switch (src_hdr.kind) {
        .range_array => {
            const r: *const RangeArray = @fieldParentPtr("header", src_hdr);
            switch (dt) {
                .i32 => {
                    const out = dst.payloadCapacityMut(.i32)[dst_offset .. dst_offset + count];
                    for (out, 0..) |*slot, i| {
                        slot.* = @intCast(@as(i128, r.start) + @as(i128, @intCast(i)) * @as(i128, r.step));
                    }
                },
                .i64 => {
                    const out = dst.payloadCapacityMut(.i64)[dst_offset .. dst_offset + count];
                    for (out, 0..) |*slot, i| {
                        const v = @as(i128, r.start) + @as(i128, @intCast(i)) * @as(i128, r.step);
                        slot.* = std.math.cast(i64, v) orelse return error.Domain;
                    }
                },
                else => unreachable,
            }
        },
        .dense_array => {
            const src: *const DenseHeader = @fieldParentPtr("header", src_hdr);
            copyIntoDenseAt(heap, dst, dst_offset, src, 0, count);
        },
        .strided_view => {
            const view: *const StridedView = @fieldParentPtr("header", src_hdr);
            if (view.isContiguous()) {
                copyIntoDenseAt(heap, dst, dst_offset, view.base, view.elem_offset, count);
            } else {
                copyStridedIntoDenseAt(heap, dst, dst_offset, view);
            }
        },
        .string_array => {
            const sa: *const StringArray = @fieldParentPtr("header", src_hdr);
            const out_slots = dst.payloadCapacityMut(.val)[dst_offset .. dst_offset + count];
            @memset(out_slots, Value.nil());
            for (0..count) |i| {
                out_slots[i] = try fromSlice(heap, .u8, sa.sliceAt(i));
                dst.len = dst_offset + i + 1;
            }
        },
        else => unreachable,
    }
}

fn copyIntoDenseAt(heap: *Heap, dst: *DenseHeader, dst_offset: usize, src: *const DenseHeader, src_offset: usize, count: usize) void {
    switch (dst.header.dtype) {
        .bit => {
            const dst_words = dst.payloadCapacityMut(.bit);
            const src_words = src.payloadConst(.bit);
            for (0..count) |i| {
                bitSet(dst_words, dst_offset + i, bitGet(src_words, src_offset + i));
            }
        },
        .val => {
            const dst_items = dst.payloadCapacityMut(.val)[dst_offset .. dst_offset + count];
            const src_items = src.payloadConst(.val)[src_offset .. src_offset + count];
            for (dst_items, src_items) |*d, s| d.* = heap.retain(s);
        },
        inline else => |dt| {
            const dst_items = dst.payloadCapacityMut(dt)[dst_offset .. dst_offset + count];
            const src_items = src.payloadConst(dt)[src_offset .. src_offset + count];
            @memcpy(dst_items, src_items);
        },
    }
}

fn copyStridedIntoDenseAt(heap: *Heap, dst: *DenseHeader, dst_offset: usize, view: *const StridedView) void {
    const count = view.len;
    switch (dst.header.dtype) {
        .bit => {
            const dst_words = dst.payloadCapacityMut(.bit);
            const src_words = view.base.payloadConst(.bit);
            for (0..count) |i| {
                bitSet(dst_words, dst_offset + i, bitGet(src_words, stridedPhysicalIndex(view, i)));
            }
        },
        .val => {
            const dst_items = dst.payloadCapacityMut(.val)[dst_offset .. dst_offset + count];
            const src_items = view.base.payloadConst(.val);
            for (0..count) |i| dst_items[i] = heap.retain(src_items[stridedPhysicalIndex(view, i)]);
        },
        inline else => |dt| {
            const dst_items = dst.payloadCapacityMut(dt)[dst_offset .. dst_offset + count];
            const src_items = view.base.payloadConst(dt);
            for (0..count) |i| dst_items[i] = src_items[stridedPhysicalIndex(view, i)];
        },
    }
}

// ---------------------------------------------------------------------------
// Naive Reference Oracle & Exhaustive Verification Tests
// ---------------------------------------------------------------------------

const OracleArray = struct {
    items: std.ArrayList(i64) = .empty,
    shape: [max_rank]usize = @splat(0),
    rank: u8 = 1,

    fn deinit(self: *OracleArray, allocator: std.mem.Allocator) void {
        self.items.deinit(allocator);
    }

    fn initIota(allocator: std.mem.Allocator, n: usize) !OracleArray {
        var o = OracleArray{};
        try o.items.ensureTotalCapacity(allocator, n);
        for (0..n) |i| o.items.appendAssumeCapacity(@intCast(i));
        o.shape[0] = n;
        o.rank = 1;
        return o;
    }

    fn sliceAxis0(self: *const OracleArray, allocator: std.mem.Allocator, start: usize, count: usize, step: isize) !OracleArray {
        var out = OracleArray{
            .shape = self.shape,
            .rank = self.rank,
        };
        out.shape[0] = count;
        if (count == 0) return out;
        const row_elems = self.items.items.len / self.shape[0];
        try out.items.ensureTotalCapacity(allocator, count * row_elems);
        for (0..count) |r| {
            const src_row: usize = @intCast(@as(isize, @intCast(start)) + @as(isize, @intCast(r)) * step);
            const base = src_row * row_elems;
            out.items.appendSliceAssumeCapacity(self.items.items[base .. base + row_elems]);
        }
        return out;
    }

    fn reverseAxis0(self: *const OracleArray, allocator: std.mem.Allocator) !OracleArray {
        if (self.shape[0] <= 1) {
            var copy = OracleArray{ .shape = self.shape, .rank = self.rank };
            try copy.items.appendSlice(allocator, self.items.items);
            return copy;
        }
        return self.sliceAxis0(allocator, self.shape[0] - 1, self.shape[0], -1);
    }

    fn transpose2D(self: *const OracleArray, allocator: std.mem.Allocator) !OracleArray {
        std.debug.assert(self.rank == 2);
        const rows = self.shape[0];
        const cols = self.shape[1];
        var out = OracleArray{ .rank = 2 };
        out.shape[0] = cols;
        out.shape[1] = rows;
        try out.items.ensureTotalCapacity(allocator, rows * cols);
        for (0..cols) |c| {
            for (0..rows) |r| {
                out.items.appendAssumeCapacity(self.items.items[r * cols + c]);
            }
        }
        return out;
    }

    fn reshape(self: *const OracleArray, allocator: std.mem.Allocator, new_dims: []const usize) !OracleArray {
        var out = OracleArray{ .rank = @intCast(new_dims.len) };
        @memcpy(out.shape[0..new_dims.len], new_dims);
        try out.items.appendSlice(allocator, self.items.items);
        return out;
    }
};

fn expectArrayMatchesOracle(heap: *Heap, v: Value, oracle: *const OracleArray) !void {
    const hdr = asArrayHeader(v) orelse return error.TestUnexpectedResult;
    var scratch: [1]usize = undefined;
    const dims = arrayDims(hdr, &scratch);
    try std.testing.expectEqualSlices(usize, oracle.shape[0..oracle.rank], dims);
    try std.testing.expectEqual(oracle.items.items.len, arrayLen(hdr));

    // Verify views NEVER nest (strided view always points directly to a dense_array).
    if (hdr.kind == .strided_view) {
        const view: *const StridedView = @fieldParentPtr("header", hdr);
        try std.testing.expectEqual(heap_mod.HeapKind.dense_array, view.base.header.kind);
    }

    for (oracle.items.items, 0..) |expected, i| {
        const elem = try getElement(heap, hdr, i);
        defer heap.release(elem);
        switch (hdr.dtype) {
            .bit => try std.testing.expectEqual(expected != 0, elem.asBool()),
            .u8 => try std.testing.expectEqual(@as(u8, @intCast(expected)), elem.asChar()),
            .f32 => try std.testing.expectEqual(@as(f32, @floatFromInt(expected)), elem.asFloat32()),
            .f64 => try std.testing.expectEqual(@as(f64, @floatFromInt(expected)), elem.asFloat()),
            .sym => try std.testing.expectEqual(@as(u32, @intCast(expected)), elem.asSym()),
            else => try std.testing.expectEqual(expected, elem.asInt()),
        }
    }

    // Materialized dense copy must match element-for-element too.
    const dense = try ensureDense(heap, hdr);
    defer heap.releaseHeader(&dense.header);
    try std.testing.expectEqual(oracle.items.items.len, dense.len);
    for (oracle.items.items, 0..) |expected, i| {
        const elem = try getDenseElement(heap, dense, i);
        defer heap.release(elem);
        switch (hdr.dtype) {
            .bit => try std.testing.expectEqual(expected != 0, elem.asBool()),
            .u8 => try std.testing.expectEqual(@as(u8, @intCast(expected)), elem.asChar()),
            .f32 => try std.testing.expectEqual(@as(f32, @floatFromInt(expected)), elem.asFloat32()),
            .f64 => try std.testing.expectEqual(@as(f64, @floatFromInt(expected)), elem.asFloat()),
            .sym => try std.testing.expectEqual(@as(u32, @intCast(expected)), elem.asSym()),
            else => try std.testing.expectEqual(expected, elem.asInt()),
        }
    }
}

test "unified Array view composition matches naive oracle across all 10 DTypes" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    var heap = Heap.init(acct.allocator(), 0);

    const all_dtypes = [_]DType{ .bit, .u8, .i8, .i16, .i32, .i64, .f32, .f64, .sym, .val };
    const n: usize = 24;

    for (all_dtypes) |dt| {
        var oracle = try OracleArray.initIota(std.testing.allocator, n);
        defer oracle.deinit(std.testing.allocator);
        if (dt == .bit) {
            for (oracle.items.items, 0..) |*slot, i| slot.* = @intCast(i & 1);
        }

        const base = try initDense(&heap, dt, n);
        defer heap.release(base);
        const dense: *DenseHeader = @fieldParentPtr("header", base.asObj());
        for (oracle.items.items, 0..) |v, i| {
            const elem = switch (dt) {
                .bit => Value.fromBool(v != 0),
                .f32 => Value.float32(@floatFromInt(v)),
                .f64 => Value.float(@floatFromInt(v)),
                .sym => Value.sym(@intCast(v)),
                else => try heap.intValue(v),
            };
            defer heap.release(elem);
            try writeDenseElement(&heap, dense, i, elem, false);
        }

        // Chain: reshape(4, 6) -> transpose(6, 4) -> reverseAxis0 -> sliceAxis0(1, 3, 2) -> reshape(12)
        const r1 = try reshape(&heap, base.asObj(), &.{ 4, 6 });
        defer heap.release(r1);
        var o1 = try oracle.reshape(std.testing.allocator, &.{ 4, 6 });
        defer o1.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, r1, &o1);

        const t1 = try transpose2D(&heap, r1.asObj());
        defer heap.release(t1);
        var o2 = try o1.transpose2D(std.testing.allocator);
        defer o2.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, t1, &o2);

        const rev = try reverseAxis0(&heap, t1.asObj());
        defer heap.release(rev);
        var o3 = try o2.reverseAxis0(std.testing.allocator);
        defer o3.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, rev, &o3);

        const sl = try sliceAxis0(&heap, rev.asObj(), 1, 3, 2);
        defer heap.release(sl);
        var o4 = try o3.sliceAxis0(std.testing.allocator, 1, 3, 2);
        defer o4.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, sl, &o4);

        // Non-contiguous reshape materializes cleanly
        const flat = try reshape(&heap, sl.asObj(), &.{12});
        defer heap.release(flat);
        var o5 = try o4.reshape(std.testing.allocator, &.{12});
        defer o5.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, flat, &o5);
    }

    heap.deinit();
    try acct.expectZeroLeaks();
}

test "range array O(1) slice, reverse, reshape, and COW append" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        var oracle = try OracleArray.initIota(std.testing.allocator, 10);
        defer oracle.deinit(std.testing.allocator);

        const r = try initIota(&heap, 10);
        defer heap.release(r);
        try expectArrayMatchesOracle(&heap, r, &oracle);

        const rev = try reverseAxis0(&heap, r.asObj());
        defer heap.release(rev);
        try std.testing.expectEqual(heap_mod.HeapKind.range_array, rev.asObj().kind);
        var o_rev = try oracle.reverseAxis0(std.testing.allocator);
        defer o_rev.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, rev, &o_rev);

        const sl = try sliceAxis0(&heap, rev.asObj(), 2, 4, 2);
        defer heap.release(sl);
        try std.testing.expectEqual(heap_mod.HeapKind.range_array, sl.asObj().kind);
        var o_sl = try o_rev.sliceAxis0(std.testing.allocator, 2, 4, 2);
        defer o_sl.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, sl, &o_sl);

        // COW in-place append on unique dense vector stays at same address within size class
        var vec = try fromSlice(&heap, .i32, &.{ 10, 20 });
        defer heap.release(vec);
        const addr_before = @intFromPtr(vec.asObj());
        try appendScalar(&heap, &vec, Value.inlineInt(30));
        try std.testing.expectEqual(addr_before, @intFromPtr(vec.asObj()));

        // Shared reference forces COW clone on append without mutating original
        const shared = heap.retain(vec);
        defer heap.release(shared);
        try appendScalar(&heap, &vec, Value.inlineInt(40));
        try std.testing.expect(addr_before != @intFromPtr(vec.asObj()));
        try std.testing.expectEqual(@as(usize, 3), arrayLen(shared.asObj()));
        try std.testing.expectEqual(@as(usize, 4), arrayLen(vec.asObj()));

        // Self-concat `vec,vec` works safely without overlapping memcpy UB
        try concatSameDType(&heap, &vec, vec);
        try std.testing.expectEqual(@as(usize, 8), arrayLen(vec.asObj()));

        // Packed `.bit` append + concat across 64-bit word boundaries (0 -> 65 -> 130)
        var bits = try fromBoolSlice(&heap, &.{ true, false, true, true, false });
        defer heap.release(bits);
        for (5..65) |i| {
            try appendScalar(&heap, &bits, Value.fromBool((i % 3) == 0));
        }
        try concatSameDType(&heap, &bits, bits);
        try std.testing.expectEqual(@as(usize, 130), arrayLen(bits.asObj()));
        const first_half_64 = try getElement(&heap, bits.asObj(), 64);
        const second_half_64 = try getElement(&heap, bits.asObj(), 129);
        try std.testing.expectEqual(first_half_64.asBool(), second_half_64.asBool());
    }
    try acct.expectZeroLeaks();
}

fn oomStressScenario(allocator: std.mem.Allocator) !void {
    var heap = Heap.init(allocator, 0);
    defer heap.deinit();

    // Test dense + shape + strided + transpose + non-contiguous reshape + range + COW append + concat + val RC children
    var v = try fromSlice(&heap, .i32, &.{ 1, 2, 3, 4, 5, 6 });
    defer heap.release(v);

    const m = try reshape(&heap, v.asObj(), &.{ 2, 3 });
    defer heap.release(m);
    const mt = try transpose2D(&heap, m.asObj());
    defer heap.release(mt);
    const mrev = try reverseAxis0(&heap, mt.asObj());
    defer heap.release(mrev);
    const flat = try reshape(&heap, mrev.asObj(), &.{6});
    defer heap.release(flat);

    // Grow across size-class boundary
    for (0..20) |i| {
        try appendScalar(&heap, &v, Value.inlineInt(@intCast(i)));
    }
    const r = try initIota(&heap, 5);
    defer heap.release(r);
    try concatSameDType(&heap, &v, r);

    // Boxed `.val` array holding RC-managed child arrays + boxed i64
    const child = try fromString(&heap, "kiwi");
    defer heap.release(child);
    const big = try heap.intValue(value_mod.int_null);
    defer heap.release(big);
    var boxed = try fromSlice(&heap, .val, &.{ child, big });
    defer heap.release(boxed);
    try appendScalar(&heap, &boxed, child);
    try concatSameDType(&heap, &boxed, boxed);
}

test "OOM fault injection across all array and RC paths leaks zero bytes" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomStressScenario, .{});
}

fn fuzzViewSequence(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [32]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    var heap = Heap.init(acct.allocator(), 0);
    defer {
        heap.deinit();
        acct.expectZeroLeaks() catch unreachable;
    }

    const base_len: usize = 12;
    var cur = try initIota(&heap, base_len);
    defer heap.release(cur);
    var oracle = try OracleArray.initIota(std.testing.allocator, base_len);
    defer oracle.deinit(std.testing.allocator);

    for (input) |byte| {
        const op = byte % 5;
        var scratch: [1]usize = undefined;
        const dims = arrayDims(cur.asObj(), &scratch);
        switch (op) {
            0 => {
                const next = try reverseAxis0(&heap, cur.asObj());
                const next_o = try oracle.reverseAxis0(std.testing.allocator);
                heap.release(cur);
                oracle.deinit(std.testing.allocator);
                cur = next;
                oracle = next_o;
            },
            1 => {
                if (dims[0] >= 2) {
                    const start = (byte >> 3) % dims[0];
                    const rem = dims[0] - start;
                    const count = 1 + ((byte >> 5) % rem);
                    const next = try sliceAxis0(&heap, cur.asObj(), start, count, 1);
                    const next_o = try oracle.sliceAxis0(std.testing.allocator, start, count, 1);
                    heap.release(cur);
                    oracle.deinit(std.testing.allocator);
                    cur = next;
                    oracle = next_o;
                }
            },
            2 => {
                if (dims.len == 2) {
                    const next = try transpose2D(&heap, cur.asObj());
                    const next_o = try oracle.transpose2D(std.testing.allocator);
                    heap.release(cur);
                    oracle.deinit(std.testing.allocator);
                    cur = next;
                    oracle = next_o;
                }
            },
            3 => {
                const total = arrayLen(cur.asObj());
                if (total > 0 and (total % 2) == 0 and dims.len == 1) {
                    const new_dims = [_]usize{ 2, total / 2 };
                    const next = try reshape(&heap, cur.asObj(), &new_dims);
                    const next_o = try oracle.reshape(std.testing.allocator, &new_dims);
                    heap.release(cur);
                    oracle.deinit(std.testing.allocator);
                    cur = next;
                    oracle = next_o;
                }
            },
            4 => {
                const total = arrayLen(cur.asObj());
                if (dims.len != 1) {
                    const new_dims = [_]usize{total};
                    const next = try reshape(&heap, cur.asObj(), &new_dims);
                    const next_o = try oracle.reshape(std.testing.allocator, &new_dims);
                    heap.release(cur);
                    oracle.deinit(std.testing.allocator);
                    cur = next;
                    oracle = next_o;
                }
            },
            else => unreachable,
        }
        try expectArrayMatchesOracle(&heap, cur, &oracle);
    }
}

test "fuzz view algebra against naive reference oracle" {
    try std.testing.fuzz({}, fuzzViewSequence, .{
        .corpus = &.{
            &.{ 3, 2, 0, 1, 4, 0 },
            &.{ 0, 1, 0, 3, 2, 0, 1, 4 },
        },
    });
}
