const std = @import("std");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");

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
    if (!v.isObj()) return null;
    const hdr = v.asObj();
    return switch (hdr.kind) {
        .dense_array, .strided_view, .range_array, .string_array => hdr,
        else => null,
    };
}

pub noinline fn arrayLen(hdr: *const ObjHeader) usize {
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
pub fn axis0Len(hdr: *const ObjHeader) usize {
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

pub noinline fn rowMajorStrides(dims: []const usize, out: *[max_rank]isize) void {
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

pub noinline fn stridedPhysicalIndex(view: *const StridedView, flat_idx: usize) usize {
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

/// Borrow host-readable storage. Packed views need a bit offset, so
/// callers that handle those use contiguousSlice(.bit, ...) instead.
pub noinline fn contiguousBytes(hdr: *const ObjHeader) ?[*]const u8 {
    var offset: usize = 0;
    const dense: *const DenseHeader = switch (hdr.kind) {
        .dense_array => @fieldParentPtr("header", hdr),
        .strided_view => blk: {
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            if (hdr.dtype == .bit or !view.isContiguous()) return null;
            offset = view.elem_offset * hdr.dtype.elemBytes();
            break :blk view.base;
        },
        else => return null,
    };
    dense.syncToHost();
    return dense.rawBytesConst() + heap_mod.dense_payload_offset + offset;
}

noinline fn contiguousTypedBytes(hdr: *const ObjHeader, dt: DType, out_len: *usize) ?[*]const u8 {
    if (hdr.dtype != dt) return null;
    switch (hdr.kind) {
        .dense_array => {
            const dense: *const DenseHeader = @fieldParentPtr("header", hdr);
            dense.syncToHost();
            out_len.* = dense.len;
            return dense.rawBytesConst() + heap_mod.dense_payload_offset;
        },
        .strided_view => {
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            if (!view.isContiguous()) return null;
            view.base.syncToHost();
            out_len.* = view.len;
            return view.base.rawBytesConst() + heap_mod.dense_payload_offset + view.elem_offset * dt.elemBytes();
        },
        .range_array, .string_array => return null,
        else => unreachable,
    }
}

/// Zero-copy contiguous typed slice when `hdr` is a dense array or contiguous strided view
/// (for `.bit`, requires byte/word-aligned `elem_offset == 0`).
pub fn contiguousSlice(comptime dt: DType, hdr: *const ObjHeader) ?[]const dt.ElemType() {
    if (comptime dt != .bit) {
        var n: usize = 0;
        const ptr = contiguousTypedBytes(hdr, dt, &n) orelse return null;
        return @as([*]const dt.ElemType(), @ptrCast(@alignCast(ptr)))[0..n];
    }
    if (hdr.dtype != .bit) return null;
    switch (hdr.kind) {
        .dense_array => {
            const dense: *const DenseHeader = @fieldParentPtr("header", hdr);
            return dense.payloadConst(.bit);
        },
        .strided_view => {
            const view: *const StridedView = @fieldParentPtr("header", hdr);
            if (!view.isContiguous() or (view.elem_offset & 63) != 0) return null;
            const word_start = view.elem_offset >> 6;
            const word_count = DType.bitWordCount(view.len);
            return view.base.payloadConst(.bit)[word_start .. word_start + word_count];
        },
        .range_array, .string_array => return null,
        else => unreachable,
    }
}

pub noinline fn initDense(heap: *Heap, dt: DType, elem_len: usize) KError!Value {
    const dense = try heap.allocDense(dt, elem_len, null);
    return Value.obj(&dense.header);
}

/// Takes ownership of item even if allocation fails. The reserved slot never
/// counts as an item and must not be overwritten by in-place append.
pub noinline fn emptyWithPrototype(heap: *Heap, item: Value) KError!Value {
    errdefer heap.release(item);
    // The default fill for () is the empty string.
    if (asArrayHeader(item)) |h| {
        if (h.dtype == .u8 and h.rank == 1 and arrayLen(h) == 0) {
            const list = try initDense(heap, .val, 0);
            heap.release(item);
            return list;
        }
    }
    const d = try heap.allocDense(.val, 1, null);
    d.payloadMut(.val)[0] = item;
    d.len = 0;
    d.header.flags.has_prototype = true;
    return Value.obj(&d.header);
}

pub noinline fn initDenseWithShape(heap: *Heap, dt: DType, dims: []const usize) KError!Value {
    var total: usize = 1;
    for (dims) |d| total = std.math.mul(usize, total, d) catch return error.OutOfMemory;
    const dense = try heap.allocDense(dt, total, dims);
    return Value.obj(&dense.header);
}

pub noinline fn fromRawSlice(heap: *Heap, dt: DType, ptr: [*]const u8, elem_len: usize) KError!Value {
    const dense = try heap.allocDense(dt, elem_len, null);
    const nbytes = elem_len * dt.elemBytes();
    if (nbytes > 0) @memcpy((dense.rawBytes() + heap_mod.dense_payload_offset)[0..nbytes], ptr[0..nbytes]);
    return Value.obj(&dense.header);
}

noinline fn fromValSlice(heap: *Heap, items: []const Value) KError!Value {
    const dense = try heap.allocDense(.val, items.len, null);
    const dst = dense.payloadMut(.val);
    for (items, 0..) |v, i| dst[i] = heap.retain(v);
    return Value.obj(&dense.header);
}

pub fn fromSlice(heap: *Heap, comptime dt: DType, items: []const dt.ElemType()) KError!Value {
    if (comptime dt == .bit) @compileError("use fromBoolSlice for .bit arrays");
    if (comptime dt == .val) return fromValSlice(heap, items);
    return fromRawSlice(heap, dt, @ptrCast(items.ptr), items.len);
}

pub noinline fn fromBoolSlice(heap: *Heap, items: []const bool) KError!Value {
    const dense = try heap.allocDense(.bit, items.len, null);
    const words = dense.payloadMut(.bit);
    for (items, 0..) |b, i| {
        if (b) bitSet(words, i, true);
    }
    return Value.obj(&dense.header);
}

pub fn fromString(heap: *Heap, bytes: []const u8) KError!Value {
    return fromRawSlice(heap, .u8, bytes.ptr, bytes.len);
}

pub noinline fn initRange(heap: *Heap, start: i64, step: i64, len: usize) KError!Value {
    const r = try heap.allocRange(start, step, len);
    return Value.obj(&r.header);
}

pub fn initIota(heap: *Heap, n: usize) KError!Value {
    return initRange(heap, 0, 1, n);
}

noinline fn peekGpuDenseElement(heap: *Heap, dense: *const DenseHeader, idx: usize) KError!?Value {
    @branchHint(.cold);
    const peek = heap_mod.gpu_peek_fn orelse return null;
    const dt = dense.header.dtype;
    if (dt == .bit or dt == .val) return null;
    const eb = dt.elemBytes();
    var raw: [8]u8 align(8) = undefined;
    if (!peek(dense, idx * eb, raw[0..eb])) return null;
    return switch (dt) {
        .u8 => Value.char(raw[0]),
        .i8 => Value.inlineInt(@as(i64, @as(i8, @bitCast(raw[0])))),
        .i16 => Value.inlineInt(@as(i64, std.mem.bytesToValue(i16, raw[0..2]))),
        .i32 => Value.inlineInt(@as(i64, std.mem.bytesToValue(i32, raw[0..4]))),
        .i64 => try heap.intValue(std.mem.bytesToValue(i64, raw[0..8])),
        .f16 => Value.float32(@floatCast(std.mem.bytesToValue(f16, raw[0..2]))),
        .bf16 => Value.float32(heap_mod.bf16ToF32(std.mem.bytesToValue(u16, raw[0..2]))),
        .f32 => Value.float32(std.mem.bytesToValue(f32, raw[0..4])),
        .f64 => Value.float(std.mem.bytesToValue(f64, raw[0..8])),
        .sym => Value.sym(std.mem.bytesToValue(u32, raw[0..4])),
        .bit, .val => unreachable,
    };
}

pub noinline fn getDenseElement(heap: *Heap, dense: *const DenseHeader, idx: usize) KError!Value {
    std.debug.assert(idx < dense.len);
    if (comptime heap_mod.is_gpu_host) {
        if (dense.header.flags.gpu_dirty) {
            if (try peekGpuDenseElement(heap, dense, idx)) |v| return v;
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

pub noinline fn getElement(heap: *Heap, hdr: *const ObjHeader, flat_idx: usize) KError!Value {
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

noinline fn writeDenseElement(heap: *Heap, dense: *DenseHeader, idx: usize, elem: Value, replace_existing: bool) KError!void {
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
                .int => value_mod.intToFloat(f32, elem.asInt()),
                else => return error.Type,
            };
            dense.payloadCapacityMut(.f16)[idx] = @floatCast(v);
        },
        .bf16 => {
            const v: f32 = switch (elem.tag()) {
                .float32 => elem.asFloat32(),
                .float => @floatCast(elem.asFloat()),
                .int => value_mod.intToFloat(f32, elem.asInt()),
                else => return error.Type,
            };
            dense.payloadCapacityMut(.bf16)[idx] = heap_mod.f32ToBf16(v);
        },
        .f32 => {
            const v: f32 = switch (elem.tag()) {
                .float32 => elem.asFloat32(),
                .float => @floatCast(elem.asFloat()),
                .int => value_mod.intToFloat(f32, elem.asInt()),
                else => return error.Type,
            };
            dense.payloadCapacityMut(.f32)[idx] = v;
        },
        .f64 => {
            const v: f64 = switch (elem.tag()) {
                .float, .float32 => elem.asFloat(),
                .int => value_mod.intToFloat(f64, elem.asInt()),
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

noinline fn extractStridedParams(hdr: *ObjHeader) StridedParams {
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
pub noinline fn sliceAxis0(heap: *Heap, hdr: *ObjHeader, start: usize, count: usize, step: isize) KError!Value {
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
pub noinline fn reverseAxis0(heap: *Heap, hdr: *ObjHeader) KError!Value {
    var scratch: [1]usize = undefined;
    const axis0 = arrayDims(hdr, &scratch)[0];
    if (axis0 <= 1) {
        heap.retainHeader(hdr);
        return Value.obj(hdr);
    }
    return sliceAxis0(heap, hdr, axis0 - 1, axis0, -1);
}

/// O(1) last-2-dims transpose via flat strided view (works for rank >= 2, e.g. 2D `[M,N]->[N,M]` and 3D/4D batched `[...,T,D]->[...,D,T]`).
pub noinline fn transposeLast2D(heap: *Heap, hdr: *ObjHeader) KError!Value {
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
pub noinline fn reshape(heap: *Heap, hdr: *ObjHeader, new_dims: []const usize) KError!Value {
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
pub noinline fn ensureDense(heap: *Heap, hdr: *ObjHeader) KError!*DenseHeader {
    if (hdr.kind == .dense_array) {
        heap.retainHeader(hdr);
        return @fieldParentPtr("header", hdr);
    }
    var scratch: [1]usize = undefined;
    const dims = arrayDims(hdr, &scratch);
    return materializeFreshWithShape(heap, hdr, dims);
}

/// Always produces a fresh unique (`ref_count == 1`) `DenseHeader` with `dims`.
pub noinline fn materializeFreshWithShape(heap: *Heap, hdr: *ObjHeader, dims: []const usize) KError!*DenseHeader {
    const len = arrayLen(hdr);
    const out = try heap.allocDense(hdr.dtype, len, dims);
    errdefer heap.releaseHeader(&out.header);

    try appendArrayIntoDense(heap, out, 0, hdr);
    return out;
}

/// COW in-place append of a scalar element onto a rank-1 array `target.*`.
/// On OOM or type error, `target.*` is untouched and no memory leaks.
pub noinline fn appendScalar(heap: *Heap, target: *Value, elem: Value) KError!void {
    const hdr = asArrayHeader(target.*) orelse return error.Type;
    if (hdr.rank != 1) return error.Rank;
    const dt = hdr.dtype;
    const old_len = arrayLen(hdr);
    const new_len = std.math.add(usize, old_len, 1) catch return error.OutOfMemory;
    const needed_bytes = try dt.payloadBytes(new_len);

    // Fast path: unique dense vector with spare capacity -> true O(1) in-place write.
    if (hdr.kind == .dense_array and hdr.isUnique() and !hdr.flags.has_prototype) {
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
pub noinline fn concatSameDType(heap: *Heap, left: *Value, right: Value) KError!void {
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
    if (!same_obj and lhdr.kind == .dense_array and lhdr.isUnique() and !lhdr.flags.has_prototype) {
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

noinline fn appendArrayIntoDense(heap: *Heap, dst: *DenseHeader, dst_offset: usize, src_hdr: *const ObjHeader) KError!void {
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

noinline fn copyIntoDenseAt(heap: *Heap, dst: *DenseHeader, dst_offset: usize, src: *const DenseHeader, src_offset: usize, count: usize) void {
    switch (dst.header.dtype) {
        .bit => {
            const dst_words = dst.payloadCapacityMut(.bit);
            const src_words = src.payloadConst(.bit);
            // Copy complete words when both ends are aligned. Mask the
            // final partial word only when writing a fresh destination.
            if (dst_offset == 0 and src_offset & 63 == 0) {
                const start = src_offset >> 6;
                const words = DType.bitWordCount(count);
                @memcpy(dst_words[0..words], src_words[start..][0..words]);
                clearUnusedBitTail(dst_words[0..words], count);
            } else {
                for (0..count) |i| bitSet(dst_words, dst_offset + i, bitGet(src_words, src_offset + i));
            }
        },
        .val => {
            const dst_items = dst.payloadCapacityMut(.val)[dst_offset .. dst_offset + count];
            const src_items = src.payloadConst(.val)[src_offset .. src_offset + count];
            for (dst_items, src_items) |*d, s| d.* = heap.retain(s);
        },
        else => {
            const eb = dst.header.dtype.elemBytes();
            dst.prepareHostWrite();
            src.syncToHost();
            const dst_b = (dst.rawBytes() + heap_mod.dense_payload_offset)[dst_offset * eb ..][0 .. count * eb];
            const src_b = (src.rawBytesConst() + heap_mod.dense_payload_offset)[src_offset * eb ..][0 .. count * eb];
            @memcpy(dst_b, src_b);
        },
    }
}

noinline fn copyStridedIntoDenseAt(heap: *Heap, dst: *DenseHeader, dst_offset: usize, view: *const StridedView) void {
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
        else => {
            dst.prepareHostWrite();
            view.base.syncToHost();
            switch (dst.header.dtype.elemBytes()) {
                inline 1, 2, 4, 8 => |eb| {
                    const U = @Int(.unsigned, eb * 8);
                    const dst_u: [*]U = @ptrCast(@alignCast(dst.rawBytes() + heap_mod.dense_payload_offset));
                    const src_u: [*]const U = @ptrCast(@alignCast(view.base.rawBytesConst() + heap_mod.dense_payload_offset));
                    const out_s = dst_u[dst_offset .. dst_offset + count];
                    if (view.header.rank == 1 and view.strides[0] == -1) {
                        for (out_s, 0..) |*item, i| item.* = src_u[view.elem_offset - i];
                    } else {
                        for (out_s, 0..) |*item, i| item.* = src_u[stridedPhysicalIndex(view, i)];
                    }
                },
                else => unreachable,
            }
        },
    }
}

/// Search from a valid offset. For short delimiters test both ends of
/// 16 candidate spans in parallel and verify candidates in byte order.
/// Bound verification work on repetitive data by keeping long keys on
/// the standard search path.
pub noinline fn findBytes(text: []const u8, start: usize, key: []const u8) ?usize {
    if (key.len == 1) return std.mem.indexOfScalarPos(u8, text, start, key[0]);
    if (key.len == 0 or key.len > 16) return std.mem.indexOfPos(u8, text, start, key);
    if (text.len - start < key.len) return null;
    const count = text.len - key.len + 1;
    var i: usize = start;
    if (comptime @import("builtin").cpu.arch == .aarch64) {
        // ARM64 NEON lacks pmovmskb; pack 16 lane matches into 16 4-bit nibbles via shrn (#4).
        const V = @Vector(16, u8);
        const first: V = @splat(key[0]);
        const last: V = @splat(key[key.len - 1]);
        const ff: V = @splat(0xff);
        const zero: V = @splat(0);
        while (count - i >= 16) : (i += 16) {
            const a: V = text[i..][0..16].*;
            const b: V = text[i + key.len - 1 ..][0..16].*;
            const m: @Vector(8, u16) = @bitCast(@select(u8, a == first, ff, zero) & @select(u8, b == last, ff, zero));
            var nibbles: u64 = @bitCast(@as(@Vector(8, u8), @truncate(m >> @splat(4))));
            while (nibbles != 0) {
                const bit = @ctz(nibbles);
                const j = i + (bit >> 2);
                if (key.len == 2 or std.mem.eql(u8, text[j + 1 ..][0 .. key.len - 2], key[1 .. key.len - 1])) return j;
                nibbles &= ~(@as(u64, 0xf) << @intCast(bit));
            }
        }
    } else if (comptime @import("builtin").cpu.arch == .x86_64) {
        const V = @Vector(32, u8);
        const first: V = @splat(key[0]);
        const last: V = @splat(key[key.len - 1]);
        while (count - i >= 32) : (i += 32) {
            const a: V = text[i..][0..32].*;
            const b: V = text[i + key.len - 1 ..][0..32].*;
            var bits = @as(u32, @bitCast(a == first)) & @as(u32, @bitCast(b == last));
            while (bits != 0) : (bits &= bits - 1) {
                const j = i + @ctz(bits);
                if (key.len == 2 or std.mem.eql(u8, text[j + 1 ..][0 .. key.len - 2], key[1 .. key.len - 1])) return j;
            }
        }
    } else {
        const V = @Vector(16, u8);
        const first: V = @splat(key[0]);
        const last: V = @splat(key[key.len - 1]);
        while (count - i >= 16) : (i += 16) {
            const a: V = text[i..][0..16].*;
            const b: V = text[i + key.len - 1 ..][0..16].*;
            var bits = @as(u16, @bitCast(a == first)) & @as(u16, @bitCast(b == last));
            while (bits != 0) : (bits &= bits - 1) {
                const j = i + @ctz(bits);
                if (key.len == 2 or std.mem.eql(u8, text[j + 1 ..][0 .. key.len - 2], key[1 .. key.len - 1])) return j;
            }
        }
    }
    while (i < count) : (i += 1) {
        if (text[i] == key[0] and text[i + key.len - 1] == key[key.len - 1] and
            (key.len == 2 or std.mem.eql(u8, text[i + 1 ..][0 .. key.len - 2], key[1 .. key.len - 1]))) return i;
    }
    return null;
}
