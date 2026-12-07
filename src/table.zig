const std = @import("std");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const Heap = heap_mod.Heap;
const ObjHeader = heap_mod.ObjHeader;
const DenseHeader = heap_mod.DenseHeader;
const DictObj = heap_mod.DictObj;
const TableObj = heap_mod.TableObj;

pub inline fn isArray(v: Value) bool {
    if (!v.isObj()) return false;
    return switch (v.asObj().kind) {
        .dense_array, .strided_view, .range_array => true,
        else => false,
    };
}

pub inline fn isDict(v: Value) bool {
    return v.isObj() and v.asObj().kind == .dict;
}

pub inline fn isTable(v: Value) bool {
    return v.isObj() and v.asObj().kind == .table;
}

/// Constructs a K dictionary `keys!values`.
/// Both `keys` and `values` must be 1D arrays of equal length (or scalar promoted if 1-element key).
pub fn makeDict(heap: *Heap, keys: Value, values: Value) KError!Value {
    var k_owned = false;
    var v_owned = false;
    const k_arr = if (isArray(keys)) keys else blk: {
        k_owned = true;
        break :blk try enlistScalar(heap, keys);
    };
    defer if (k_owned) heap.release(k_arr);

    const v_arr = if (isArray(values)) values else blk: {
        v_owned = true;
        break :blk try enlistScalar(heap, values);
    };
    defer if (v_owned) heap.release(v_arr);

    const klen = array_mod.arrayLen(k_arr.asObj());
    const vlen = array_mod.arrayLen(v_arr.asObj());
    if (klen != vlen) return error.Length;

    const d = try heap.allocDict(k_arr, v_arr);
    return Value.obj(&d.header);
}

/// Flips a symbol-keyed dictionary of equal-length column arrays into a `TableObj` (`+dict`).
pub fn dictToTable(heap: *Heap, d: *const DictObj) KError!Value {
    if (!isArray(d.keys) or d.keys.asObj().dtype != .sym) return error.Type;
    const ncols = array_mod.arrayLen(d.keys.asObj());
    if (ncols == 0) return error.Domain;

    // Validate all column values are arrays of identical row count (or broadcast scalar columns)
    var row_count: ?usize = null;
    const cols_val = try array_mod.initDense(heap, .val, ncols);
    errdefer heap.release(cols_val);
    const cols_dense: *DenseHeader = @fieldParentPtr("header", cols_val.asObj());
    const cols_slots = cols_dense.payloadMut(.val);
    @memset(cols_slots, Value.nil());

    for (0..ncols) |c| {
        const elem = try array_mod.getElement(heap, d.values.asObj(), c);
        cols_slots[c] = elem;
        if (isArray(elem)) {
            const rlen = array_mod.arrayLen(elem.asObj());
            if (row_count) |rc| {
                if (rc != rlen) return error.Length;
            } else {
                row_count = rlen;
            }
        }
    }

    const nrows = row_count orelse 1;
    // Broadcast any scalar column to `nrows`
    for (0..ncols) |c| {
        if (!isArray(cols_slots[c])) {
            const rep = try repeatScalar(heap, cols_slots[c], nrows);
            heap.release(cols_slots[c]);
            cols_slots[c] = rep;
        }
    }

    const tbl = try heap.allocTable(d.keys, cols_val);
    heap.release(cols_val); // allocTable retained it
    return Value.obj(&tbl.header);
}

/// Flips a `TableObj` back into a `DictObj` (`+table`).
pub fn tableToDict(heap: *Heap, t: *const TableObj) KError!Value {
    const d = try heap.allocDict(t.columns, t.values);
    return Value.obj(&d.header);
}

pub fn tableRowCount(t: *const TableObj) usize {
    const ncols = array_mod.arrayLen(t.columns.asObj());
    if (ncols == 0) return 0;
    const vals_dense: *const DenseHeader = @fieldParentPtr("header", t.values.asObj());
    const first_col = vals_dense.payloadConst(.val)[0];
    return array_mod.arrayLen(first_col.asObj());
}

pub fn dictFindKey(heap: *Heap, d: *const DictObj, key: Value) KError!?usize {
    const khdr = d.keys.asObj();
    const len = array_mod.arrayLen(khdr);
    if (khdr.dtype == .sym and key.isSym()) {
        const target = key.asSym();
        if (array_mod.contiguousSlice(.sym, khdr)) |syms| {
            for (syms, 0..) |s, i| {
                if (s == target) return i;
            }
            return null;
        }
    }
    for (0..len) |i| {
        const k = try array_mod.getElement(heap, khdr, i);
        defer heap.release(k);
        if (scalarMatch(k, key)) return i;
    }
    return null;
}

pub fn dictLookup(heap: *Heap, d: *const DictObj, key: Value) KError!Value {
    if (isArray(key)) {
        const klen = array_mod.arrayLen(key.asObj());
        const out = try array_mod.initDense(heap, .val, klen);
        errdefer heap.release(out);
        const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
        const slots = dense.payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..klen) |i| {
            const k = try array_mod.getElement(heap, key.asObj(), i);
            defer heap.release(k);
            slots[i] = try dictLookup(heap, d, k);
        }
        return tightenList(heap, out);
    }
    if (try dictFindKey(heap, d, key)) |idx| {
        return array_mod.getElement(heap, d.values.asObj(), idx);
    }
    return nullForDType(heap, d.values.asObj().dtype);
}

pub fn tableLookup(heap: *Heap, t: *const TableObj, idx: Value) KError!Value {
    // Column lookup by symbol: `t[`a]` -> column array
    if (idx.isSym()) {
        const col_syms = array_mod.contiguousSlice(.sym, t.columns.asObj()) orelse return error.Internal;
        const target = idx.asSym();
        for (col_syms, 0..) |s, c| {
            if (s == target) {
                return array_mod.getElement(heap, t.values.asObj(), c);
            }
        }
        return error.Index;
    }

    // Multiple column projection: `t[`a`b]` -> sub-table
    if (isArray(idx) and idx.asObj().dtype == .sym) {
        const n = array_mod.arrayLen(idx.asObj());
        const new_vals = try array_mod.initDense(heap, .val, n);
        errdefer heap.release(new_vals);
        const dense: *DenseHeader = @fieldParentPtr("header", new_vals.asObj());
        const slots = dense.payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..n) |i| {
            const sym_val = try array_mod.getElement(heap, idx.asObj(), i);
            slots[i] = try tableLookup(heap, t, sym_val);
        }
        const sub = try heap.allocTable(idx, new_vals);
        heap.release(new_vals);
        return Value.obj(&sub.header);
    }

    // Single row lookup: `t[i]` -> Dict of row `i`
    if (idx.isInt()) {
        const r = idx.asInt();
        const nrows = tableRowCount(t);
        if (r < 0 or @as(usize, @intCast(r)) >= nrows) return error.Index;
        const ru: usize = @intCast(r);
        const ncols = array_mod.arrayLen(t.columns.asObj());
        const row_vals = try array_mod.initDense(heap, .val, ncols);
        errdefer heap.release(row_vals);
        const dense: *DenseHeader = @fieldParentPtr("header", row_vals.asObj());
        const slots = dense.payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..ncols) |c| {
            const col = try array_mod.getElement(heap, t.values.asObj(), c);
            defer heap.release(col);
            slots[c] = try array_mod.getElement(heap, col.asObj(), ru);
        }
        const tight = try tightenList(heap, row_vals);
        errdefer heap.release(tight);
        const d = try heap.allocDict(t.columns, tight);
        heap.release(tight);
        return Value.obj(&d.header);
    }

    // Row slice by integer array: `t[0 2]` -> filtered Table
    if (isArray(idx) and idx.asObj().dtype.isSignedInt()) {
        const n = array_mod.arrayLen(idx.asObj());
        const nrows = tableRowCount(t);
        const ncols = array_mod.arrayLen(t.columns.asObj());
        const new_cols = try array_mod.initDense(heap, .val, ncols);
        errdefer heap.release(new_cols);
        const cols_dense: *DenseHeader = @fieldParentPtr("header", new_cols.asObj());
        const col_slots = cols_dense.payloadMut(.val);
        @memset(col_slots, Value.nil());

        for (0..ncols) |c| {
            const col = try array_mod.getElement(heap, t.values.asObj(), c);
            defer heap.release(col);
            const gathered = try array_mod.initDense(heap, .val, n);
            errdefer heap.release(gathered);
            const gd: *DenseHeader = @fieldParentPtr("header", gathered.asObj());
            const gs = gd.payloadMut(.val);
            @memset(gs, Value.nil());
            for (0..n) |i| {
                const ri_val = try array_mod.getElement(heap, idx.asObj(), i);
                defer heap.release(ri_val);
                const ri = ri_val.asInt();
                if (ri < 0 or @as(usize, @intCast(ri)) >= nrows) return error.Index;
                gs[i] = try array_mod.getElement(heap, col.asObj(), @intCast(ri));
            }
            col_slots[c] = try tightenList(heap, gathered);
        }
        const sub = try heap.allocTable(t.columns, new_cols);
        heap.release(new_cols);
        return Value.obj(&sub.header);
    }

    return error.Type;
}

/// Inserts or updates `key -> val` in a dict, returning a new DictObj (preserving COW).
pub fn dictSetEntry(heap: *Heap, d: *const DictObj, key: Value, val: Value) KError!Value {
    const klen = array_mod.arrayLen(d.keys.asObj());
    const found = try dictFindKey(heap, d, key);

    if (found) |idx| {
        const new_vals = try setArrayIndex(heap, d.values, idx, val);
        errdefer heap.release(new_vals);
        const out = try heap.allocDict(d.keys, new_vals);
        heap.release(new_vals);
        return Value.obj(&out.header);
    }

    // Append new key & new value
    const new_keys = try appendAny(heap, d.keys, key);
    errdefer heap.release(new_keys);
    const new_vals = try appendAny(heap, d.values, val);
    errdefer heap.release(new_vals);
    _ = klen;
    const out = try heap.allocDict(new_keys, new_vals);
    heap.release(new_keys);
    heap.release(new_vals);
    return Value.obj(&out.header);
}

pub fn enlistScalar(heap: *Heap, v: Value) KError!Value {
    switch (v.tag()) {
        .bool => {
            const arr = try array_mod.initDense(heap, .bit, 1);
            const d: *DenseHeader = @fieldParentPtr("header", arr.asObj());
            array_mod.bitSet(d.payloadMut(.bit), 0, v.asBool());
            return arr;
        },
        .char => return array_mod.fromSlice(heap, .u8, &.{v.asChar()}),
        .int => {
            const x = v.asInt();
            if (x >= std.math.minInt(i8) and x <= std.math.maxInt(i8)) return array_mod.fromSlice(heap, .i8, &.{@intCast(x)});
            if (x >= std.math.minInt(i16) and x <= std.math.maxInt(i16)) return array_mod.fromSlice(heap, .i16, &.{@intCast(x)});
            if (x >= std.math.minInt(i32) and x <= std.math.maxInt(i32)) return array_mod.fromSlice(heap, .i32, &.{@intCast(x)});
            return array_mod.fromSlice(heap, .i64, &.{x});
        },
        .float => return array_mod.fromSlice(heap, .f64, &.{v.asFloat()}),
        .float32 => return array_mod.fromSlice(heap, .f32, &.{v.asFloat32()}),
        .sym => return array_mod.fromSlice(heap, .sym, &.{v.asSym()}),
        else => {
            const arr = try array_mod.initDense(heap, .val, 1);
            const d: *DenseHeader = @fieldParentPtr("header", arr.asObj());
            d.payloadMut(.val)[0] = heap.retain(v);
            return arr;
        },
    }
}

pub fn repeatScalar(heap: *Heap, v: Value, n: usize) KError!Value {
    switch (v.tag()) {
        .bool => {
            const arr = try array_mod.initDense(heap, .bit, n);
            const d: *DenseHeader = @fieldParentPtr("header", arr.asObj());
            if (v.asBool()) {
                @memset(d.payloadMut(.bit), std.math.maxInt(u64));
                array_mod.clearUnusedBitTail(d.payloadMut(.bit), n);
            }
            return arr;
        },
        .char => {
            const arr = try array_mod.initDense(heap, .u8, n);
            const d: *DenseHeader = @fieldParentPtr("header", arr.asObj());
            @memset(d.payloadMut(.u8), v.asChar());
            return arr;
        },
        .int => {
            const x = v.asInt();
            if (x >= std.math.minInt(i8) and x <= std.math.maxInt(i8)) {
                const arr = try array_mod.initDense(heap, .i8, n);
                @memset(@as(*DenseHeader, @fieldParentPtr("header", arr.asObj())).payloadMut(.i8), @intCast(x));
                return arr;
            }
            if (x >= std.math.minInt(i16) and x <= std.math.maxInt(i16)) {
                const arr = try array_mod.initDense(heap, .i16, n);
                @memset(@as(*DenseHeader, @fieldParentPtr("header", arr.asObj())).payloadMut(.i16), @intCast(x));
                return arr;
            }
            if (x >= std.math.minInt(i32) and x <= std.math.maxInt(i32)) {
                const arr = try array_mod.initDense(heap, .i32, n);
                @memset(@as(*DenseHeader, @fieldParentPtr("header", arr.asObj())).payloadMut(.i32), @intCast(x));
                return arr;
            }
            const arr = try array_mod.initDense(heap, .i64, n);
            @memset(@as(*DenseHeader, @fieldParentPtr("header", arr.asObj())).payloadMut(.i64), x);
            return arr;
        },
        .float => {
            const arr = try array_mod.initDense(heap, .f64, n);
            @memset(@as(*DenseHeader, @fieldParentPtr("header", arr.asObj())).payloadMut(.f64), v.asFloat());
            return arr;
        },
        .float32 => {
            const arr = try array_mod.initDense(heap, .f32, n);
            @memset(@as(*DenseHeader, @fieldParentPtr("header", arr.asObj())).payloadMut(.f32), v.asFloat32());
            return arr;
        },
        .sym => {
            const arr = try array_mod.initDense(heap, .sym, n);
            @memset(@as(*DenseHeader, @fieldParentPtr("header", arr.asObj())).payloadMut(.sym), v.asSym());
            return arr;
        },
        else => {
            const arr = try array_mod.initDense(heap, .val, n);
            const slots = @as(*DenseHeader, @fieldParentPtr("header", arr.asObj())).payloadMut(.val);
            for (slots) |*s| s.* = heap.retain(v);
            return arr;
        },
    }
}

/// Auto-tightens a `.val` dense array into a typed dense array if all elements share a scalar type.
/// Consumes ownership of `list_val` (returns either the tightened array or `list_val` unchanged).
pub fn tightenList(heap: *Heap, list_val: Value) KError!Value {
    const hdr = list_val.asObj();
    if (hdr.kind != .dense_array or hdr.dtype != .val) return list_val;
    const dense: *DenseHeader = @fieldParentPtr("header", hdr);
    const items = dense.payloadConst(.val);
    if (items.len == 0) return list_val;

    const first_tag = items[0].tag();
    switch (first_tag) {
        .bool => {
            for (items[1..]) |it| {
                if (it.tag() != .bool) return list_val;
            }
            const out = try array_mod.initDense(heap, .bit, items.len);
            const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
            const words = od.payloadMut(.bit);
            for (items, 0..) |it, i| {
                if (it.asBool()) array_mod.bitSet(words, i, true);
            }
            heap.release(list_val);
            return out;
        },
        .char => {
            for (items[1..]) |it| {
                if (it.tag() != .char) return list_val;
            }
            const out = try array_mod.initDense(heap, .u8, items.len);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.u8);
            for (items, dst) |it, *d| d.* = it.asChar();
            heap.release(list_val);
            return out;
        },
        .sym => {
            for (items[1..]) |it| {
                if (it.tag() != .sym) return list_val;
            }
            const out = try array_mod.initDense(heap, .sym, items.len);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.sym);
            for (items, dst) |it, *d| d.* = it.asSym();
            heap.release(list_val);
            return out;
        },
        .int, .float, .float32 => {
            var any_f64 = (first_tag == .float);
            var any_f32 = (first_tag == .float32);
            var min_v: i64 = if (!any_f64 and !any_f32) items[0].asInt() else 0;
            var max_v: i64 = min_v;
            for (items[1..]) |it| {
                switch (it.tag()) {
                    .int => {
                        if (!any_f64 and !any_f32) {
                            const x = it.asInt();
                            min_v = @min(min_v, x);
                            max_v = @max(max_v, x);
                        }
                    },
                    .float => any_f64 = true,
                    .float32 => any_f32 = true,
                    else => return list_val,
                }
            }
            if (any_f64) {
                const out = try array_mod.initDense(heap, .f64, items.len);
                const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f64);
                for (items, dst) |it, *d| {
                    d.* = if (it.isInt()) @floatFromInt(it.asInt()) else it.asFloat();
                }
                heap.release(list_val);
                return out;
            }
            if (any_f32) {
                const out = try array_mod.initDense(heap, .f32, items.len);
                const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f32);
                for (items, dst) |it, *d| {
                    d.* = if (it.isInt()) @floatFromInt(it.asInt()) else it.asFloat32();
                }
                heap.release(list_val);
                return out;
            }
            const dt: heap_mod.DType = if (min_v >= std.math.minInt(i8) and max_v <= std.math.maxInt(i8))
                .i8
            else if (min_v >= std.math.minInt(i16) and max_v <= std.math.maxInt(i16))
                .i16
            else if (min_v >= std.math.minInt(i32) and max_v <= std.math.maxInt(i32))
                .i32
            else
                .i64;
            const out = switch (dt) {
                inline .i8, .i16, .i32, .i64 => |cdt| blk: {
                    const a = try array_mod.initDense(heap, cdt, items.len);
                    const dst = @as(*DenseHeader, @fieldParentPtr("header", a.asObj())).payloadMut(cdt);
                    for (items, dst) |it, *d| d.* = @intCast(it.asInt());
                    break :blk a;
                },
                else => unreachable,
            };
            heap.release(list_val);
            return out;
        },
        else => return list_val,
    }
}

pub fn setArrayIndex(heap: *Heap, arr_val: Value, idx: usize, new_elem: Value) KError!Value {
    const hdr = arr_val.asObj();
    const len = array_mod.arrayLen(hdr);
    if (idx >= len) return error.Index;

    const out = try array_mod.initDense(heap, .val, len);
    errdefer heap.release(out);
    const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const slots = dense.payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..len) |i| {
        if (i == idx) {
            slots[i] = heap.retain(new_elem);
        } else {
            slots[i] = try array_mod.getElement(heap, hdr, i);
        }
    }
    return tightenList(heap, out);
}

pub fn appendAny(heap: *Heap, arr_val: Value, elem: Value) KError!Value {
    const hdr = arr_val.asObj();
    const len = array_mod.arrayLen(hdr);
    const out = try array_mod.initDense(heap, .val, len + 1);
    errdefer heap.release(out);
    const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const slots = dense.payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..len) |i| {
        slots[i] = try array_mod.getElement(heap, hdr, i);
    }
    slots[len] = heap.retain(elem);
    return tightenList(heap, out);
}

/// Safe helper for building a `.val` list with automatic nil-init, OOM cleanup, and tightening.
pub const ValListBuilder = struct {
    heap: *Heap,
    val: Value,
    slots: []Value,

    pub fn init(heap: *Heap, len: usize) KError!ValListBuilder {
        const val = try array_mod.initDense(heap, .val, len);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", val.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        return .{ .heap = heap, .val = val, .slots = slots };
    }

    pub fn deinit(self: ValListBuilder) void {
        self.heap.release(self.val);
    }

    pub fn finishTighten(self: ValListBuilder) KError!Value {
        return tightenList(self.heap, self.val);
    }
};

pub fn nullForDType(heap: *Heap, dt: heap_mod.DType) KError!Value {
    return switch (dt) {
        .bit => Value.fromBool(false),
        .u8 => Value.char(' '),
        .i8, .i16, .i32, .i64 => heap.intValue(value_mod.int_null),
        .f16, .bf16, .f32, .f64 => Value.float(value_mod.floatNull()),
        .sym => Value.sym(0),
        .val => array_mod.initDense(heap, .val, 0),
    };
}

fn scalarMatch(a: Value, b: Value) bool {
    if (a.raw == b.raw) return true;
    if (a.isInt() and b.isInt()) return a.asInt() == b.asInt();
    if (a.isFloat() and b.isFloat()) {
        const fa = a.asFloat();
        const fb = b.asFloat();
        if (std.math.isNan(fa) and std.math.isNan(fb)) return true;
        return fa == fb;
    }
    return false;
}
