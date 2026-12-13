const std = @import("std");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const table_mod = @import("table.zig");
const session_mod = @import("session.zig");
const accounting = @import("accounting_allocator.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const DType = heap_mod.DType;
const Heap = heap_mod.Heap;
const ObjHeader = heap_mod.ObjHeader;
const DenseHeader = heap_mod.DenseHeader;
const TableObj = heap_mod.TableObj;
const DictObj = heap_mod.DictObj;
const Session = session_mod.Session;

/// Days between Unix epoch (1970-01-01) and K2000 epoch (2000-01-01).
pub const unix_to_k2000_days: i64 = 10957;

// ---------------------------------------------------------------------------
// Official Apache Arrow C Data Interface & C Stream Interface ABI
// ---------------------------------------------------------------------------

pub const ArrowSchema = extern struct {
    format: ?[*:0]const u8 = null,
    name: ?[*:0]const u8 = null,
    metadata: ?[*]const u8 = null,
    flags: i64 = 0,
    n_children: i64 = 0,
    children: ?[*]?*ArrowSchema = null,
    dictionary: ?*ArrowSchema = null,
    release: ?*const fn (*ArrowSchema) callconv(.c) void = null,
    private_data: ?*anyopaque = null,
};

pub const ArrowArray = extern struct {
    length: i64 = 0,
    null_count: i64 = 0,
    offset: i64 = 0,
    n_buffers: i64 = 0,
    n_children: i64 = 0,
    buffers: ?[*]?*const anyopaque = null,
    children: ?[*]?*ArrowArray = null,
    dictionary: ?*ArrowArray = null,
    release: ?*const fn (*ArrowArray) callconv(.c) void = null,
    private_data: ?*anyopaque = null,
};

pub const ArrowArrayStream = extern struct {
    get_schema: ?*const fn (*ArrowArrayStream, *ArrowSchema) callconv(.c) c_int = null,
    get_next: ?*const fn (*ArrowArrayStream, *ArrowArray) callconv(.c) c_int = null,
    get_last_error: ?*const fn (*ArrowArrayStream) callconv(.c) ?[*:0]const u8 = null,
    release: ?*const fn (*ArrowArrayStream) callconv(.c) void = null,
    private_data: ?*anyopaque = null,
};

/// Optional host refcount hooks so exported zero-copy Arrow buffers remain valid even if the
/// host calls `kiwi_destroy` before Arrow consumers release their buffers.
pub const OwnerHooks = struct {
    compact_symbols: bool = false,
    ctx: ?*anyopaque = null,
    retain: ?*const fn (*anyopaque) void = null,
    release: ?*const fn (*anyopaque) void = null,
};

pub fn releaseSchema(s: *ArrowSchema) void {
    if (s.release) |rel| rel(s);
}

pub fn releaseArray(a: *ArrowArray) void {
    if (a.release) |rel| rel(a);
}

pub fn releaseStream(st: *ArrowArrayStream) void {
    if (st.release) |rel| rel(st);
}

// ---------------------------------------------------------------------------
// Import: ArrowSchema + ArrowArray (+ ArrowArrayStream) -> Kiwi Value
// ---------------------------------------------------------------------------

inline fn bitIsValid(validity_opt: ?*const anyopaque, index: usize) bool {
    const raw = validity_opt orelse return true;
    const bytes: [*]const u8 = @ptrCast(raw);
    return ((bytes[index >> 3] >> @intCast(index & 7)) & 1) != 0;
}

fn hasAnyNulls(array: *const ArrowArray, validity_opt: ?*const anyopaque, offset: usize, len: usize) bool {
    if (validity_opt == null or len == 0) return false;
    if (array.null_count == 0) return false;
    if (array.null_count > 0) return true;
    // null_count == -1 (unknown): scan bitmap
    for (0..len) |i| {
        if (!bitIsValid(validity_opt, offset + i)) return true;
    }
    return false;
}

const Utf8ViewItem = extern struct {
    len: u32,
    prefix: [4]u8,
    buf_idx: u32,
    offset: u32,
};

fn readUtf8Slice(
    fmt: []const u8,
    array: *const ArrowArray,
    offset: usize,
    idx: usize,
) KError![]const u8 {
    const bufs = array.buffers orelse return error.Domain;
    const pos = offset + idx;
    if (std.mem.eql(u8, fmt, "u") or std.mem.eql(u8, fmt, "z")) {
        if (array.n_buffers < 3) return error.Domain;
        const offsets: [*]const i32 = @ptrCast(@alignCast(bufs[1] orelse return error.Domain));
        const s0 = offsets[pos];
        const s1 = offsets[pos + 1];
        if (s0 < 0 or s1 < s0) return error.Domain;
        if (s0 == s1) return &.{};
        const data: [*]const u8 = @ptrCast(bufs[2] orelse return error.Domain);
        return data[@intCast(s0)..@intCast(s1)];
    }
    if (std.mem.eql(u8, fmt, "U") or std.mem.eql(u8, fmt, "Z")) {
        if (array.n_buffers < 3) return error.Domain;
        const offsets: [*]const i64 = @ptrCast(@alignCast(bufs[1] orelse return error.Domain));
        const s0 = offsets[pos];
        const s1 = offsets[pos + 1];
        if (s0 < 0 or s1 < s0) return error.Domain;
        if (s0 == s1) return &.{};
        const data: [*]const u8 = @ptrCast(bufs[2] orelse return error.Domain);
        return data[@intCast(s0)..@intCast(s1)];
    }
    if (std.mem.eql(u8, fmt, "vu") or std.mem.eql(u8, fmt, "vz")) {
        if (array.n_buffers < 2) return error.Domain;
        const views: [*]const Utf8ViewItem = @ptrCast(@alignCast(bufs[1] orelse return error.Domain));
        const item = views[pos];
        if (item.len == 0) return &.{};
        if (item.len <= 12) {
            const raw: [*]const u8 = @ptrCast(&views[pos]);
            return raw[4 .. 4 + item.len];
        }
        const bi: usize = 2 + @as(usize, item.buf_idx);
        if (bi >= @as(usize, @intCast(array.n_buffers))) return error.Domain;
        const data: [*]const u8 = @ptrCast(bufs[bi] orelse return error.Domain);
        return data[item.offset .. item.offset + item.len];
    }
    return error.Unsupported;
}

fn readIntScalar(fmt: []const u8, data_ptr: *const anyopaque, pos: usize) KError!i64 {
    return if (std.mem.eql(u8, fmt, "c"))
        @as([*]const i8, @ptrCast(data_ptr))[pos]
    else if (std.mem.eql(u8, fmt, "C"))
        @as([*]const u8, @ptrCast(data_ptr))[pos]
    else if (std.mem.eql(u8, fmt, "s"))
        @as([*]const i16, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "S"))
        @as([*]const u16, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "i"))
        @as([*]const i32, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "I"))
        @as([*]const u32, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "l"))
        @as([*]const i64, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "L"))
        @bitCast(@as([*]const u64, @ptrCast(@alignCast(data_ptr)))[pos])
    else
        error.Unsupported;
}

fn readIntIndex(fmt: []const u8, data_ptr: *const anyopaque, pos: usize) KError!usize {
    const v = try @call(.never_inline, readIntScalar, .{ fmt, data_ptr, pos });
    if (v < 0) return error.Domain;
    return @intCast(v);
}

fn importIntGeneric(
    heap: *Heap,
    fmt: []const u8,
    validity: ?*const anyopaque,
    data_opt: ?*const anyopaque,
    offset: usize,
    len: usize,
    any_nulls: bool,
) KError!Value {
    // Fast direct @memcpy path when there are no nulls and Arrow width matches Kiwi DType directly
    if (!any_nulls) {
        const direct_dt: ?DType = if (std.mem.eql(u8, fmt, "c"))
            .i8
        else if (std.mem.eql(u8, fmt, "s"))
            .i16
        else if (std.mem.eql(u8, fmt, "i"))
            .i32
        else if (std.mem.eql(u8, fmt, "l"))
            .i64
        else if (std.mem.eql(u8, fmt, "C"))
            .u8
        else
            null;
        if (direct_dt) |dt| {
            const out = try array_mod.initDense(heap, dt, len);
            if (len > 0) {
                const elem_bytes = dt.elemBytes();
                const src: [*]const u8 = @ptrCast(data_opt orelse return error.Domain);
                const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
                const dst = dense.rawBytes() + heap_mod.dense_payload_offset;
                @memcpy(dst[0 .. len * elem_bytes], src[offset * elem_bytes .. (offset + len) * elem_bytes]);
            }
            return out;
        }
    }

    // General widening / null-converting path (single non-duplicated loop -> i64)
    const out = try array_mod.initDense(heap, .i64, len);
    if (len == 0) return out;
    const data_ptr = data_opt orelse return error.Domain;
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
    for (0..len) |i| {
        const pos = offset + i;
        dst[i] = if (any_nulls and !bitIsValid(validity, pos))
            value_mod.int_null
        else
            try @call(.never_inline, readIntScalar, .{ fmt, data_ptr, pos });
    }
    return out;
}

fn importFloatGeneric(
    heap: *Heap,
    dt: DType,
    validity: ?*const anyopaque,
    data_opt: ?*const anyopaque,
    offset: usize,
    len: usize,
    any_nulls: bool,
) KError!Value {
    const out = try array_mod.initDense(heap, dt, len);
    if (len == 0) return out;
    const elem_bytes = dt.elemBytes();
    const src: [*]const u8 = @ptrCast(data_opt orelse return error.Domain);
    const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const dst_raw = dense.rawBytes() + heap_mod.dense_payload_offset;
    @memcpy(dst_raw[0 .. len * elem_bytes], src[offset * elem_bytes .. (offset + len) * elem_bytes]);
    if (!any_nulls) return out;
    for (0..len) |i| {
        if (!bitIsValid(validity, offset + i)) {
            switch (dt) {
                .f16 => dense.payloadMut(.f16)[i] = std.math.nan(f16),
                .f32 => dense.payloadMut(.f32)[i] = std.math.nan(f32),
                .f64 => dense.payloadMut(.f64)[i] = std.math.nan(f64),
                else => unreachable,
            }
        }
    }
    return out;
}

/// Imports an `ArrowSchema` + `ArrowArray` into a Kiwi `Value` (vector or `TableObj`).
/// Does NOT call `release` on the input structs (caller retains ownership per C ABI convention).
pub fn importArray(session: *Session, schema: *const ArrowSchema, array: *const ArrowArray) KError!Value {
    @branchHint(.cold);
    const heap = &session.heap;
    const fmt_z = schema.format orelse return error.Domain;
    const fmt = std.mem.span(fmt_z);
    if (array.length < 0 or array.offset < 0 or array.n_buffers < 0 or array.n_children < 0) return error.Domain;
    const len: usize = @intCast(array.length);
    const offset: usize = @intCast(array.offset);

    // 1. Struct (`+s`) -> Kiwi TableObj
    if (std.mem.eql(u8, fmt, "+s")) {
        if (schema.n_children < 0 or schema.n_children != array.n_children) return error.Domain;
        const ncols: usize = @intCast(schema.n_children);
        const s_children = schema.children;
        const a_children = array.children;
        if (ncols > 0 and (s_children == null or a_children == null)) return error.Domain;

        const keys = try array_mod.initDense(heap, .sym, ncols);
        defer heap.release(keys);
        const vals = try array_mod.initDense(heap, .val, ncols);
        defer heap.release(vals);
        const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
        const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
        @memset(vslots, Value.nil());

        for (0..ncols) |c| {
            const cs = s_children.?[c] orelse return error.Domain;
            const ca = a_children.?[c] orelse return error.Domain;
            const col_name = if (cs.name) |nz| std.mem.span(nz) else "";
            kslots[c] = try session.symbols.intern(col_name);
            // Note: struct array offset applies to child slices if child doesn't already carry it
            if (offset == 0) {
                vslots[c] = try importArray(session, cs, ca);
            } else {
                var sliced = ca.*;
                sliced.offset += array.offset;
                sliced.length = array.length;
                vslots[c] = try importArray(session, cs, &sliced);
            }
        }
        const tbl = try heap.allocTable(keys, vals);
        return Value.obj(&tbl.header);
    }

    // 2. Dictionary-encoded strings -> Kiwi `.sym` vector!
    if (schema.dictionary) |dict_schema| {
        const dict_arr = array.dictionary orelse return error.Domain;
        const dict_fmt = std.mem.span(dict_schema.format orelse return error.Domain);
        if (!std.mem.eql(u8, dict_fmt, "u") and !std.mem.eql(u8, dict_fmt, "U") and !std.mem.eql(u8, dict_fmt, "vu")) {
            return error.Unsupported;
        }
        if (dict_arr.length < 0 or dict_arr.offset < 0) return error.Domain;
        const dict_len: usize = @intCast(dict_arr.length);
        const dict_off: usize = @intCast(dict_arr.offset);

        const sym_lut = try session.allocator.alloc(u32, dict_len);
        defer session.allocator.free(sym_lut);
        for (0..dict_len) |di| {
            const s = try readUtf8Slice(dict_fmt, dict_arr, dict_off, di);
            sym_lut[di] = try session.symbols.intern(s);
        }
        const empty_sym = try session.symbols.intern("");

        const out = try array_mod.initDense(heap, .sym, len);
        errdefer heap.release(out);
        if (len == 0) return out;
        const bufs = array.buffers orelse return error.Domain;
        if (array.n_buffers < 2) return error.Domain;
        const validity = bufs[0];
        const idx_data = bufs[1] orelse return error.Domain;
        const any_nulls = hasAnyNulls(array, validity, offset, len);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.sym);
        for (0..len) |i| {
            if (any_nulls and !bitIsValid(validity, offset + i)) {
                dst[i] = empty_sym;
            } else {
                const di = try readIntIndex(fmt, idx_data, offset + i);
                if (di >= dict_len) return error.Index;
                dst[i] = sym_lut[di];
            }
        }
        return out;
    }

    // 3. Null type (`n`)
    if (std.mem.eql(u8, fmt, "n")) {
        const out = try array_mod.initDense(heap, .i64, len);
        @memset(@as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64), value_mod.int_null);
        return out;
    }

    // 4. Variable-length strings / binary (`u`, `U`, `vu`, `z`, `Z`, `vz`) -> Arrow-layout `StringArray`
    if (std.mem.eql(u8, fmt, "u") or std.mem.eql(u8, fmt, "U") or std.mem.eql(u8, fmt, "vu") or
        std.mem.eql(u8, fmt, "z") or std.mem.eql(u8, fmt, "Z") or std.mem.eql(u8, fmt, "vz"))
    {
        if (len == 0) {
            const empty_sa = try heap.allocStringArray(0, 0);
            return Value.obj(&empty_sa.header);
        }
        const validity = if (array.n_buffers >= 1 and array.buffers != null) array.buffers.?[0] else null;
        const any_nulls = hasAnyNulls(array, validity, offset, len);

        // Fast 2-memcpy path for standard 32-bit-offset Arrow UTF-8 / binary (`u` / `z`) with zero nulls
        if (!any_nulls and (std.mem.eql(u8, fmt, "u") or std.mem.eql(u8, fmt, "z"))) {
            if (array.n_buffers < 3 or array.buffers == null) return error.Domain;
            const offs: [*]const i32 = @ptrCast(@alignCast(array.buffers.?[1] orelse return error.Domain));
            const base_off = offs[offset];
            const end_off = offs[offset + len];
            if (base_off >= 0 and end_off >= base_off) {
                const total_bytes: usize = @intCast(end_off - base_off);
                const sa = try heap.allocStringArray(len, total_bytes);
                errdefer heap.releaseHeader(&sa.header);
                var prev = base_off;
                for (0..len + 1) |i| {
                    const cur = offs[offset + i];
                    if (cur < prev) return error.Domain;
                    prev = cur;
                    sa.offsets[i] = @intCast(cur - base_off);
                }
                if (total_bytes > 0) {
                    const data: [*]const u8 = @ptrCast(array.buffers.?[2] orelse return error.Domain);
                    @memcpy(sa.bytes, data[@intCast(base_off)..@intCast(end_off)]);
                }
                return Value.obj(&sa.header);
            }
        }

        // General 2-pass path (`U`, `vu`, `Z`, `vz`, or nullable strings) -> single `StringArray`
        var total_bytes: usize = 0;
        for (0..len) |i| {
            if (!any_nulls or bitIsValid(validity, offset + i)) {
                const s = try readUtf8Slice(fmt, array, offset, i);
                total_bytes = std.math.add(usize, total_bytes, s.len) catch return error.OutOfMemory;
            }
        }
        const sa = try heap.allocStringArray(len, total_bytes);
        errdefer heap.releaseHeader(&sa.header);
        var bpos: usize = 0;
        sa.offsets[0] = 0;
        for (0..len) |i| {
            if (!any_nulls or bitIsValid(validity, offset + i)) {
                const s = try readUtf8Slice(fmt, array, offset, i);
                if (s.len > 0) {
                    @memcpy(sa.bytes[bpos .. bpos + s.len], s);
                    bpos += s.len;
                }
            }
            sa.offsets[i + 1] = @intCast(bpos);
        }
        return Value.obj(&sa.header);
    }

    // 5. Fixed-width primitives (2 buffers: [validity, data])
    if (array.n_buffers < 2 or array.buffers == null) return error.Domain;
    const validity = array.buffers.?[0];
    const data_opt = array.buffers.?[1];
    const any_nulls = hasAnyNulls(array, validity, offset, len);

    // Boolean bit-packed (`b`)
    if (std.mem.eql(u8, fmt, "b")) {
        const out = try array_mod.initDense(heap, .bit, len);
        if (len == 0) return out;
        const src: [*]const u8 = @ptrCast(data_opt orelse return error.Domain);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.bit);
        @memset(dst, 0);
        for (0..len) |i| {
            const p = offset + i;
            if (!any_nulls or bitIsValid(validity, p)) {
                if (((src[p >> 3] >> @intCast(p & 7)) & 1) != 0) {
                    dst[i >> 6] |= (@as(u64, 1) << @intCast(i & 63));
                }
            }
        }
        return out;
    }

    // Signed & unsigned integers
    if (std.mem.eql(u8, fmt, "c") or std.mem.eql(u8, fmt, "s") or std.mem.eql(u8, fmt, "i") or
        std.mem.eql(u8, fmt, "l") or std.mem.eql(u8, fmt, "C") or std.mem.eql(u8, fmt, "S") or
        std.mem.eql(u8, fmt, "I") or std.mem.eql(u8, fmt, "L"))
    {
        return @call(.never_inline, importIntGeneric, .{ heap, fmt, validity, data_opt, offset, len, any_nulls });
    }

    // Floats (`e`=f16, `f`=f32, `g`=f64)
    if (std.mem.eql(u8, fmt, "e")) return @call(.never_inline, importFloatGeneric, .{ heap, .f16, validity, data_opt, offset, len, any_nulls });
    if (std.mem.eql(u8, fmt, "f")) return @call(.never_inline, importFloatGeneric, .{ heap, .f32, validity, data_opt, offset, len, any_nulls });
    if (std.mem.eql(u8, fmt, "g")) return @call(.never_inline, importFloatGeneric, .{ heap, .f64, validity, data_opt, offset, len, any_nulls });

    // Civil dates: `tdD` (date32: days since 1970-01-01 -> K2000 days `d - 10957`)
    if (std.mem.eql(u8, fmt, "tdD")) {
        if (len == 0) return array_mod.initDense(heap, if (any_nulls) .i64 else .i32, 0);
        const src: [*]const i32 = @ptrCast(@alignCast(data_opt orelse return error.Domain));
        if (!any_nulls) {
            const out = try array_mod.initDense(heap, .i32, len);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i32);
            const shift: i32 = @intCast(unix_to_k2000_days);
            for (0..len) |i| dst[i] = src[offset + i] -% shift;
            return out;
        }
        const out = try array_mod.initDense(heap, .i64, len);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
        for (0..len) |i| {
            dst[i] = if (bitIsValid(validity, offset + i))
                @as(i64, src[offset + i]) - unix_to_k2000_days
            else
                value_mod.int_null;
        }
        return out;
    }

    // `tdm` (date64: ms since 1970-01-01 -> K2000 days)
    if (std.mem.eql(u8, fmt, "tdm")) {
        const out = try array_mod.initDense(heap, .i64, len);
        if (len == 0) return out;
        const src: [*]const i64 = @ptrCast(@alignCast(data_opt orelse return error.Domain));
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
        for (0..len) |i| {
            dst[i] = if (any_nulls and !bitIsValid(validity, offset + i))
                value_mod.int_null
            else
                @divFloor(src[offset + i], 86_400_000) - unix_to_k2000_days;
        }
        return out;
    }

    // Timestamps (`ts*`) & durations (`tD*`) & time64 (`tt*` 64-bit) -> `.i64`
    if (std.mem.startsWith(u8, fmt, "ts") or std.mem.startsWith(u8, fmt, "tD") or
        std.mem.eql(u8, fmt, "ttu") or std.mem.eql(u8, fmt, "ttn"))
    {
        return @call(.never_inline, importIntGeneric, .{ heap, "l", validity, data_opt, offset, len, any_nulls });
    }
    if (std.mem.eql(u8, fmt, "tts") or std.mem.eql(u8, fmt, "ttm")) {
        return @call(.never_inline, importIntGeneric, .{ heap, "i", validity, data_opt, offset, len, any_nulls });
    }

    return error.Unsupported;
}

fn concatValues(heap: *Heap, items: []const Value) KError!Value {
    if (items.len == 0) return array_mod.initDense(heap, .val, 0);
    if (items.len == 1) return heap.retain(items[0]);

    // Check if all chunks are TableObjs -> concatenate column-by-column
    if (items[0].isObj() and items[0].asObj().kind == .table) {
        const t0: *const TableObj = @fieldParentPtr("header", items[0].asObj());
        const ncols = array_mod.arrayLen(t0.columns.asObj());
        const vals = try array_mod.initDense(heap, .val, ncols);
        defer heap.release(vals);
        const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
        @memset(vslots, Value.nil());

        for (0..ncols) |c| {
            var col_acc = try array_mod.getElement(heap, t0.values.asObj(), c);
            errdefer heap.release(col_acc);
            for (items[1..]) |chunk_val| {
                if (!chunk_val.isObj() or chunk_val.asObj().kind != .table) return error.Type;
                const tc: *const TableObj = @fieldParentPtr("header", chunk_val.asObj());
                const next_col = try array_mod.getElement(heap, tc.values.asObj(), c);
                defer heap.release(next_col);
                const merged = try concatTwoArrays(heap, col_acc, next_col);
                heap.release(col_acc);
                col_acc = merged;
            }
            vslots[c] = col_acc;
        }
        const tbl = try heap.allocTable(t0.columns, vals);
        return Value.obj(&tbl.header);
    }

    var acc = heap.retain(items[0]);
    errdefer heap.release(acc);
    for (items[1..]) |chunk_val| {
        const merged = try concatTwoArrays(heap, acc, chunk_val);
        heap.release(acc);
        acc = merged;
    }
    return acc;
}

fn concatTwoArrays(heap: *Heap, lhs: Value, rhs: Value) KError!Value {
    if (!table_mod.isArray(lhs) or !table_mod.isArray(rhs)) return error.Type;
    const lh = lhs.asObj();
    const rh = rhs.asObj();
    if (lh.dtype == rh.dtype) {
        var acc = heap.retain(lhs);
        errdefer heap.release(acc);
        try array_mod.concatSameDType(heap, &acc, rhs);
        return acc;
    }
    // Widen mixed int widths (e.g. batch 0 has no nulls -> i32, batch 1 has nulls -> i64)
    if (lh.dtype.isSignedInt() and rh.dtype.isSignedInt()) {
        const l_len = array_mod.arrayLen(lh);
        const r_len = array_mod.arrayLen(rh);
        const out = try array_mod.initDense(heap, .i64, l_len + r_len);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
        for (0..l_len) |i| {
            const e = try array_mod.getElement(heap, lh, i);
            defer heap.release(e);
            dst[i] = e.asInt();
        }
        for (0..r_len) |i| {
            const e = try array_mod.getElement(heap, rh, i);
            defer heap.release(e);
            dst[l_len + i] = e.asInt();
        }
        return out;
    }
    // General fallback: boxed .val list
    const l_len = array_mod.arrayLen(lh);
    const r_len = array_mod.arrayLen(rh);
    const out = try array_mod.initDense(heap, .val, l_len + r_len);
    errdefer heap.release(out);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(dst, Value.nil());
    for (0..l_len) |i| dst[i] = try array_mod.getElement(heap, lh, i);
    for (0..r_len) |i| dst[l_len + i] = try array_mod.getElement(heap, rh, i);
    return out;
}

/// Consumes an `ArrowArrayStream` (e.g. DuckDB query result or Polars/PyArrow Table) into one Kiwi `Value`.
/// Releases the stream before returning per Arrow C Stream Interface ownership semantics.
pub fn importStream(session: *Session, stream: *ArrowArrayStream) KError!Value {
    defer releaseStream(stream);
    const get_schema = stream.get_schema orelse return error.Domain;
    const get_next = stream.get_next orelse return error.Domain;

    var schema: ArrowSchema = .{};
    if (get_schema(stream, &schema) != 0) return error.Internal;
    defer releaseSchema(&schema);

    var chunks: std.ArrayListUnmanaged(Value) = .empty;
    defer {
        for (chunks.items) |v| session.heap.release(v);
        chunks.deinit(session.allocator);
    }

    while (true) {
        var batch: ArrowArray = .{};
        if (get_next(stream, &batch) != 0) return error.Internal;
        if (batch.release == null) break;
        defer releaseArray(&batch);
        const val = try importArray(session, &schema, &batch);
        errdefer session.heap.release(val);
        try chunks.append(session.allocator, val);
    }

    if (chunks.items.len == 0) {
        // Produce an empty array/table matching the stream's schema
        var empty_arr: ArrowArray = .{ .length = 0, .null_count = 0, .offset = 0 };
        const fmt = std.mem.span(schema.format orelse return error.Domain);
        if (std.mem.eql(u8, fmt, "+s") and schema.n_children >= 0) {
            const ncols: usize = @intCast(schema.n_children);
            const keys = try array_mod.initDense(&session.heap, .sym, ncols);
            defer session.heap.release(keys);
            const vals = try array_mod.initDense(&session.heap, .val, ncols);
            defer session.heap.release(vals);
            const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
            const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
            @memset(vslots, Value.nil());
            for (0..ncols) |c| {
                const cs = schema.children.?[c] orelse return error.Domain;
                kslots[c] = try session.symbols.intern(if (cs.name) |nz| std.mem.span(nz) else "");
                vslots[c] = try array_mod.initDense(&session.heap, .f64, 0);
            }
            const tbl = try session.heap.allocTable(keys, vals);
            return Value.obj(&tbl.header);
        }
        empty_arr.n_buffers = 2;
        var dummy_bufs = [_]?*const anyopaque{ null, null };
        empty_arr.buffers = &dummy_bufs;
        return importArray(session, &schema, &empty_arr);
    }

    return concatValues(&session.heap, chunks.items);
}

// ---------------------------------------------------------------------------
// Zero-Copy Export: Kiwi Value -> ArrowSchema + ArrowArray
// ---------------------------------------------------------------------------

// Schemas can outlive their arrays and the allocator can belong to the owner.
const ExportSchemaPriv = struct {
    owner: OwnerHooks,
    allocator: std.mem.Allocator,
    name_z: ?[:0]u8 = null,
    children_ptrs: []?*ArrowSchema = &.{},
    children_vals: []ArrowSchema = &.{},
    dict_schema: ?*ArrowSchema = null,
};

fn releaseExportSchema(schema: *ArrowSchema) callconv(.c) void {
    if (schema.release == null) return;
    schema.release = null;
    const raw = schema.private_data orelse return;
    schema.private_data = null;
    const priv: *ExportSchemaPriv = @ptrCast(@alignCast(raw));
    const alloc = priv.allocator;
    if (priv.dict_schema) |ds| {
        releaseSchema(ds);
        alloc.destroy(ds);
    }
    for (priv.children_vals) |*cs| releaseSchema(cs);
    if (priv.children_vals.len > 0) alloc.free(priv.children_vals);
    if (priv.children_ptrs.len > 0) alloc.free(priv.children_ptrs);
    if (priv.name_z) |nz| alloc.free(nz);
    const owner = priv.owner;
    alloc.destroy(priv);
    if (owner.ctx) |ctx| if (owner.release) |rel| rel(ctx);
}

const ExportArrayPriv = struct {
    allocator: std.mem.Allocator,
    heap: *Heap,
    owner: OwnerHooks = .{},
    retained_hdr: ?*ObjHeader = null,
    buffers: [3]?*const anyopaque = .{ null, null, null },
    owned_validity: []u8 = &.{},
    owned_offsets: []i32 = &.{},
    owned_data: []u8 = &.{},
    children_ptrs: []?*ArrowArray = &.{},
    children_vals: []ArrowArray = &.{},
    dict_array: ?*ArrowArray = null,
};

fn releaseExportArray(array: *ArrowArray) callconv(.c) void {
    if (array.release == null) return;
    array.release = null;
    const raw = array.private_data orelse return;
    array.private_data = null;
    const priv: *ExportArrayPriv = @ptrCast(@alignCast(raw));
    const alloc = priv.allocator;
    const owner = priv.owner;

    if (priv.dict_array) |da| {
        releaseArray(da);
        alloc.destroy(da);
    }
    for (priv.children_vals) |*ca| releaseArray(ca);
    if (priv.children_vals.len > 0) alloc.free(priv.children_vals);
    if (priv.children_ptrs.len > 0) alloc.free(priv.children_ptrs);
    if (priv.owned_validity.len > 0) alloc.free(priv.owned_validity);
    if (priv.owned_offsets.len > 0) alloc.free(priv.owned_offsets);
    if (priv.owned_data.len > 0) alloc.free(priv.owned_data);
    if (priv.retained_hdr) |hdr| priv.heap.releaseHeader(hdr);
    alloc.destroy(priv);

    if (owner.ctx) |ctx| {
        if (owner.release) |rel| rel(ctx);
    }
}

fn retainOwner(owner: OwnerHooks) void {
    if (owner.ctx) |ctx| {
        if (owner.retain) |ret| ret(ctx);
    }
}

fn initExportSchema(
    owner: OwnerHooks,
    alloc: std.mem.Allocator,
    fmt: [*:0]const u8,
    name_opt: ?[]const u8,
    out_schema: *ArrowSchema,
) KError!*ExportSchemaPriv {
    const priv = alloc.create(ExportSchemaPriv) catch return error.OutOfMemory;
    priv.* = .{ .allocator = alloc, .owner = owner };
    errdefer {
        if (priv.name_z) |nz| alloc.free(nz);
        alloc.destroy(priv);
    }
    if (name_opt) |nm| {
        const z = alloc.allocSentinel(u8, nm.len, 0) catch return error.OutOfMemory;
        @memcpy(z, nm);
        priv.name_z = z;
    }
    retainOwner(owner);
    out_schema.* = .{
        .format = fmt,
        .name = if (priv.name_z) |nz| nz.ptr else "",
        .flags = 2, // ARROW_FLAG_NULLABLE
        .release = releaseExportSchema,
        .private_data = priv,
    };
    return priv;
}

fn exportUtf8List(
    alloc: std.mem.Allocator,
    heap: *Heap,
    owner: OwnerHooks,
    dense_val: *const DenseHeader,
    name_opt: ?[]const u8,
    out_schema: *ArrowSchema,
    out_array: *ArrowArray,
) KError!void {
    @branchHint(.cold);
    const slots = dense_val.payloadConst(.val);
    const len = slots.len;

    // Verify all items are u8 strings, scalar chars (1-char K strings like "a"), or nil
    var total_bytes: usize = 0;
    for (slots) |v| {
        if (v.isNil()) continue;
        if (v.isChar()) {
            total_bytes += 1;
            continue;
        }
        if (!table_mod.isArray(v) or v.asObj().dtype != .u8) return error.Type;
        total_bytes += array_mod.arrayLen(v.asObj());
    }
    if (total_bytes > std.math.maxInt(i32)) return error.OutOfMemory;

    _ = try initExportSchema(owner, alloc, "u", name_opt, out_schema);
    errdefer releaseSchema(out_schema);

    const priv = alloc.create(ExportArrayPriv) catch return error.OutOfMemory;
    priv.* = .{ .allocator = alloc, .heap = heap, .owner = owner };
    retainOwner(owner);
    errdefer {
        if (priv.owned_offsets.len > 0) alloc.free(priv.owned_offsets);
        if (priv.owned_data.len > 0) alloc.free(priv.owned_data);
        alloc.destroy(priv);
        if (owner.ctx) |ctx| if (owner.release) |rel| rel(ctx);
    }

    priv.owned_offsets = alloc.alloc(i32, len + 1) catch return error.OutOfMemory;
    priv.owned_data = alloc.alloc(u8, @max(total_bytes, 1)) catch return error.OutOfMemory;

    var cur: usize = 0;
    priv.owned_offsets[0] = 0;
    for (slots, 0..) |v, i| {
        if (v.isChar()) {
            priv.owned_data[cur] = v.asChar();
            cur += 1;
        } else if (!v.isNil()) {
            const sd = try array_mod.ensureDense(heap, @constCast(v.asObj()));
            defer heap.releaseHeader(&sd.header);
            const bytes = sd.payloadConst(.u8);
            if (bytes.len > 0) {
                @memcpy(priv.owned_data[cur .. cur + bytes.len], bytes);
                cur += bytes.len;
            }
        }
        priv.owned_offsets[i + 1] = @intCast(cur);
    }

    priv.buffers = .{ null, priv.owned_offsets.ptr, priv.owned_data.ptr };
    out_array.* = .{
        .length = @intCast(len),
        .null_count = 0,
        .offset = 0,
        .n_buffers = 3,
        .n_children = 0,
        .buffers = &priv.buffers,
        .release = releaseExportArray,
        .private_data = priv,
    };
}

fn exportSymDict(
    alloc: std.mem.Allocator,
    session: *Session,
    owner: OwnerHooks,
    dense_sym: *DenseHeader,
    name_opt: ?[]const u8,
    out_schema: *ArrowSchema,
    out_array: *ArrowArray,
) KError!void {
    @branchHint(.cold);
    const syms = dense_sym.payloadConst(.sym);
    const len = syms.len;
    const names = session.symbols.names.items;
    var dict_count = names.len;
    // Keep the normal Arrow export zero-copy. For the writer build a local
    // dictionary bounded by column length even in a long-lived session.
    const compact = owner.compact_symbols;
    const unique = try alloc.alloc(u32, if (compact) @min(len, names.len) else 0);
    defer alloc.free(unique);
    const indices = try alloc.alloc(i32, if (compact) len else 0);
    errdefer alloc.free(indices);
    if (compact) {
        const slots = try alloc.alloc(u32, std.math.ceilPowerOfTwoAssert(usize, @max(2, unique.len * 2)));
        defer alloc.free(slots);
        @memset(slots, 0);
        dict_count = 0;
        for (syms, indices) |id, *index| {
            var slot = (id *% @as(u32, 2654435761)) & (slots.len - 1);
            while (slots[slot] != 0 and unique[slots[slot] - 1] != id) slot = (slot + 1) & (slots.len - 1);
            if (slots[slot] == 0) {
                unique[dict_count] = id;
                dict_count += 1;
                slots[slot] = @intCast(dict_count);
            }
            index.* = @intCast(slots[slot] - 1);
        }
    }

    // Schema: index type `I` (u32), dictionary type `u` (utf8)
    const s_priv = try initExportSchema(owner, alloc, "I", name_opt, out_schema);
    errdefer releaseSchema(out_schema);

    const ds = alloc.create(ArrowSchema) catch return error.OutOfMemory;
    ds.* = .{};
    s_priv.dict_schema = ds;
    _ = try initExportSchema(owner, alloc, "u", null, ds);
    out_schema.dictionary = ds;

    // Build dictionary UTF-8 ArrowArray
    var total_bytes: usize = 0;
    for (0..dict_count) |i| total_bytes += names[if (compact) unique[i] else i].len;
    if (total_bytes > std.math.maxInt(i32)) return error.OutOfMemory;

    const priv = alloc.create(ExportArrayPriv) catch return error.OutOfMemory;
    priv.* = .{ .allocator = alloc, .heap = &session.heap, .owner = owner };
    retainOwner(owner);
    errdefer {
        if (priv.dict_array) |da| {
            releaseArray(da);
            alloc.destroy(da);
        }
        if (priv.retained_hdr) |hdr| session.heap.releaseHeader(hdr);
        alloc.destroy(priv);
        if (owner.ctx) |ctx| if (owner.release) |rel| rel(ctx);
    }

    const da = alloc.create(ArrowArray) catch return error.OutOfMemory;
    da.* = .{};
    const d_priv = alloc.create(ExportArrayPriv) catch {
        alloc.destroy(da);
        return error.OutOfMemory;
    };
    d_priv.* = .{ .allocator = alloc, .heap = &session.heap };
    d_priv.owned_offsets = alloc.alloc(i32, dict_count + 1) catch {
        alloc.destroy(d_priv);
        alloc.destroy(da);
        return error.OutOfMemory;
    };
    d_priv.owned_data = alloc.alloc(u8, @max(total_bytes, 1)) catch {
        alloc.free(d_priv.owned_offsets);
        alloc.destroy(d_priv);
        alloc.destroy(da);
        return error.OutOfMemory;
    };
    var cur: usize = 0;
    d_priv.owned_offsets[0] = 0;
    for (0..dict_count) |i| {
        const nm = names[if (compact) unique[i] else i];
        if (nm.len > 0) {
            @memcpy(d_priv.owned_data[cur .. cur + nm.len], nm);
            cur += nm.len;
        }
        d_priv.owned_offsets[i + 1] = @intCast(cur);
    }
    d_priv.owner = owner;
    retainOwner(owner);
    d_priv.buffers = .{ null, d_priv.owned_offsets.ptr, d_priv.owned_data.ptr };
    da.* = .{
        .length = @intCast(dict_count),
        .null_count = 0,
        .offset = 0,
        .n_buffers = 3,
        .n_children = 0,
        .buffers = &d_priv.buffers,
        .release = releaseExportArray,
        .private_data = d_priv,
    };
    priv.dict_array = da;

    if (compact) {
        priv.owned_offsets = indices;
        priv.buffers = .{ null, indices.ptr, null };
    } else {
        session.heap.retainHeader(&dense_sym.header);
        priv.retained_hdr = &dense_sym.header;
        priv.buffers = .{ null, syms.ptr, null };
    }

    out_array.* = .{
        .length = @intCast(len),
        .null_count = 0,
        .offset = 0,
        .n_buffers = 2,
        .n_children = 0,
        .buffers = &priv.buffers,
        .dictionary = da,
        .release = releaseExportArray,
        .private_data = priv,
    };
}

/// Exports any Kiwi array or `TableObj` as an `ArrowSchema` + `ArrowArray` (zero-copy for numeric/bool/sym buffers).
pub fn exportValue(
    alloc: std.mem.Allocator,
    session: *Session,
    owner: OwnerHooks,
    val: Value,
    name_opt: ?[]const u8,
    out_schema: *ArrowSchema,
    out_array: *ArrowArray,
) KError!void {
    @branchHint(.cold);
    out_schema.* = .{};
    out_array.* = .{};
    if (!val.isObj()) return error.Type;
    const heap = &session.heap;
    const hdr = val.asObj();

    // 1. TableObj (or DictObj convertible to TableObj) -> Arrow Struct (`+s`)
    if (hdr.kind == .table or hdr.kind == .dict) {
        var owned_tbl: ?Value = null;
        defer if (owned_tbl) |v| heap.release(v);
        const tbl: *const TableObj = if (hdr.kind == .table)
            @fieldParentPtr("header", hdr)
        else blk: {
            const tv = try table_mod.dictToTable(heap, @fieldParentPtr("header", hdr));
            owned_tbl = tv;
            break :blk @fieldParentPtr("header", tv.asObj());
        };
        const kh = tbl.columns.asObj();
        const vh = tbl.values.asObj();
        const ncols = array_mod.arrayLen(kh);
        const nrows = table_mod.tableRowCount(tbl);

        const s_priv = try initExportSchema(owner, alloc, "+s", name_opt, out_schema);
        errdefer releaseSchema(out_schema);

        const a_priv = alloc.create(ExportArrayPriv) catch return error.OutOfMemory;
        a_priv.* = .{ .allocator = alloc, .heap = heap, .owner = owner };
        retainOwner(owner);
        errdefer {
            for (a_priv.children_vals) |*ca| releaseArray(ca);
            if (a_priv.children_vals.len > 0) alloc.free(a_priv.children_vals);
            if (a_priv.children_ptrs.len > 0) alloc.free(a_priv.children_ptrs);
            alloc.destroy(a_priv);
            if (owner.ctx) |ctx| if (owner.release) |rel| rel(ctx);
        }

        if (ncols > 0) {
            s_priv.children_vals = alloc.alloc(ArrowSchema, ncols) catch return error.OutOfMemory;
            @memset(s_priv.children_vals, .{});
            s_priv.children_ptrs = alloc.alloc(?*ArrowSchema, ncols) catch return error.OutOfMemory;
            a_priv.children_vals = alloc.alloc(ArrowArray, ncols) catch return error.OutOfMemory;
            @memset(a_priv.children_vals, .{});
            a_priv.children_ptrs = alloc.alloc(?*ArrowArray, ncols) catch return error.OutOfMemory;
            for (0..ncols) |c| {
                s_priv.children_ptrs[c] = &s_priv.children_vals[c];
                a_priv.children_ptrs[c] = &a_priv.children_vals[c];
            }
            for (0..ncols) |c| {
                const k = try array_mod.getElement(heap, kh, c);
                defer heap.release(k);
                const cname = if (k.isSym()) session.symbols.nameOf(k.asSym()) else "";
                const col_val = try array_mod.getElement(heap, vh, c);
                defer heap.release(col_val);
                try exportValue(alloc, session, owner, col_val, cname, &s_priv.children_vals[c], &a_priv.children_vals[c]);
            }
        }

        out_schema.flags = 0; // Top-level RecordBatch struct is non-nullable per Arrow C Data Interface spec
        out_schema.n_children = @intCast(ncols);
        out_schema.children = if (ncols > 0) s_priv.children_ptrs.ptr else null;

        a_priv.buffers = .{ null, null, null };
        out_array.* = .{
            .length = @intCast(nrows),
            .null_count = 0,
            .offset = 0,
            .n_buffers = 1,
            .n_children = @intCast(ncols),
            .buffers = &a_priv.buffers,
            .children = if (ncols > 0) a_priv.children_ptrs.ptr else null,
            .release = releaseExportArray,
            .private_data = a_priv,
        };
        return;
    }

    // 2. Zero-copy Arrow `"u"` (`utf8`) export for `StringArray`
    if (hdr.kind == .string_array) {
        const sa: *heap_mod.StringArray = @fieldParentPtr("header", @constCast(hdr));
        if (sa.bytes.len > std.math.maxInt(i32)) return error.OutOfMemory;
        _ = try initExportSchema(owner, alloc, "u", name_opt, out_schema);
        errdefer releaseSchema(out_schema);

        const priv = alloc.create(ExportArrayPriv) catch return error.OutOfMemory;
        priv.* = .{ .allocator = alloc, .heap = heap, .owner = owner };
        retainOwner(owner);
        heap.retainHeader(&sa.header);
        priv.retained_hdr = &sa.header;
        const empty_data = struct {
            const b: [1]u8 = .{0};
        };
        priv.buffers = .{
            null,
            sa.offsets.ptr,
            if (sa.bytes.len > 0) sa.bytes.ptr else &empty_data.b,
        };
        out_array.* = .{
            .length = @intCast(sa.len),
            .null_count = 0,
            .offset = 0,
            .n_buffers = 3,
            .n_children = 0,
            .buffers = &priv.buffers,
            .release = releaseExportArray,
            .private_data = priv,
        };
        return;
    }

    // 3. Dense / Strided / Range arrays
    if (hdr.kind != .dense_array and hdr.kind != .strided_view and hdr.kind != .range_array) return error.Type;
    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);

    if (dense.header.dtype == .val) {
        return exportUtf8List(alloc, heap, owner, dense, name_opt, out_schema, out_array);
    }
    if (dense.header.dtype == .sym) {
        return exportSymDict(alloc, session, owner, dense, name_opt, out_schema, out_array);
    }

    const fmt: [*:0]const u8 = switch (dense.header.dtype) {
        .bit => "b",
        .u8 => "C",
        .i8 => "c",
        .i16 => "s",
        .i32 => "i",
        .i64 => "l",
        .f16 => "e",
        .f32 => "f",
        .f64 => "g",
        else => return error.Unsupported,
    };

    _ = try initExportSchema(owner, alloc, fmt, name_opt, out_schema);
    errdefer releaseSchema(out_schema);

    const priv = alloc.create(ExportArrayPriv) catch return error.OutOfMemory;
    priv.* = .{ .allocator = alloc, .heap = heap, .owner = owner };
    retainOwner(owner);
    errdefer {
        if (priv.owned_validity.len > 0) alloc.free(priv.owned_validity);
        if (priv.retained_hdr) |rh| heap.releaseHeader(rh);
        alloc.destroy(priv);
        if (owner.ctx) |ctx| if (owner.release) |rel| rel(ctx);
    }

    // Sync GPU-dirty buffer if needed and check for K sentinel nulls (`0N` for i64, `NaN` for f16/f32/f64)
    const len = dense.len;
    dense.syncToHost();
    const payload_ptr: *const anyopaque = @ptrCast(dense.rawBytesConst() + heap_mod.dense_payload_offset);
    var null_count: usize = 0;
    const dt = dense.header.dtype;
    if (dt == .i64 or dt == .f16 or dt == .f32 or dt == .f64) {
        for (0..len) |i| {
            const is_null = switch (dt) {
                .i64 => dense.payloadConst(.i64)[i] == value_mod.int_null,
                .f16 => std.math.isNan(dense.payloadConst(.f16)[i]),
                .f32 => std.math.isNan(dense.payloadConst(.f32)[i]),
                .f64 => std.math.isNan(dense.payloadConst(.f64)[i]),
                else => false,
            };
            if (is_null) null_count += 1;
        }
        if (null_count > 0) {
            const nbytes = (len + 7) / 8;
            priv.owned_validity = alloc.alloc(u8, nbytes) catch return error.OutOfMemory;
            @memset(priv.owned_validity, 0);
            for (0..len) |i| {
                const is_null = switch (dt) {
                    .i64 => dense.payloadConst(.i64)[i] == value_mod.int_null,
                    .f16 => std.math.isNan(dense.payloadConst(.f16)[i]),
                    .f32 => std.math.isNan(dense.payloadConst(.f32)[i]),
                    .f64 => std.math.isNan(dense.payloadConst(.f64)[i]),
                    else => false,
                };
                if (!is_null) priv.owned_validity[i >> 3] |= (@as(u8, 1) << @intCast(i & 7));
            }
        }
    }

    // Zero-copy retain!
    heap.retainHeader(&dense.header);
    priv.retained_hdr = &dense.header;
    priv.buffers = .{
        if (priv.owned_validity.len > 0) priv.owned_validity.ptr else null,
        payload_ptr,
        null,
    };

    out_array.* = .{
        .length = @intCast(len),
        .null_count = @intCast(null_count),
        .offset = 0,
        .n_buffers = 2,
        .n_children = 0,
        .buffers = &priv.buffers,
        .release = releaseExportArray,
        .private_data = priv,
    };
}

// ---------------------------------------------------------------------------
// Zero-Leak Unit Tests (Round-Trip Vectors, Tables, Nulls, Dates, Dicts, Utf8View)
// ---------------------------------------------------------------------------

test "Arrow C Data Interface round-trips numeric vectors, tables, symbols, strings, nulls, and dates with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0 });
        defer s.destroy();

        // 1. Export a Kiwi TableObj (symbols, floats with null, ints with null, strings) -> re-import into Kiwi
        const tbl = try s.eval("+`sym`px`qty`tag!(`AAPL`MSFT`AAPL;10.5 0n 20.0;2 0N 3;(\"a\";\"bb\";\"ccc\"))");
        defer s.heap.release(tbl);

        var sc: ArrowSchema = .{};
        var ar: ArrowArray = .{};
        try exportValue(acct.allocator(), s, .{}, tbl, null, &sc, &ar);
        defer releaseSchema(&sc);
        defer releaseArray(&ar);

        try std.testing.expectEqual(@as(i64, 3), ar.length);
        try std.testing.expectEqual(@as(i64, 4), ar.n_children);
        try std.testing.expectEqualStrings("+s", std.mem.span(sc.format.?));

        const reimp = try importArray(s, &sc, &ar);
        defer s.heap.release(reimp);
        try s.vm.setGlobal(try s.symbols.intern("t2"), reimp);

        const check = try s.evalRender(
            acct.allocator(),
            "(3=#t2)&(t2[`sym]~`AAPL`MSFT`AAPL)&(010b~^t2[`px])&(010b~^t2[`qty])&(t2[`tag][2]~\"ccc\")&(81.0=+/0^t2[`px]*0^t2[`qty])",
        );
        defer acct.allocator().free(check);
        try std.testing.expectEqualStrings("1b", check);

        // 2. Import Arrow date32 (`tdD`) -> K2000 date offset (-10957)
        const unix_days = [_]i32{ 10957, 10958, 10956 }; // 2000-01-01, 2000-01-02, 1999-12-31
        var d_bufs = [_]?*const anyopaque{ null, @ptrCast(&unix_days) };
        const d_schema = ArrowSchema{ .format = "tdD", .name = "dt" };
        const d_arr = ArrowArray{ .length = 3, .null_count = 0, .n_buffers = 2, .buffers = &d_bufs };
        const d_val = try importArray(s, &d_schema, &d_arr);
        defer s.heap.release(d_val);
        try s.vm.setGlobal(try s.symbols.intern("dts"), d_val);
        const d_check = try s.evalRender(acct.allocator(), "dts~(date[2000;1;1];date[2000;1;2];date[1999;12;31])");
        defer acct.allocator().free(d_check);
        try std.testing.expectEqualStrings("1b", d_check);

        // 3. Import Arrow utf8_view (`vu`: inline <=12B and out-of-line >12B)
        const long_str = "hello_from_polars_utf8_view";
        const v0: Utf8ViewItem = .{ .len = 4, .prefix = .{ 'k', 'i', 'w', 'i' }, .buf_idx = 0, .offset = 0 };
        const v1: Utf8ViewItem = .{
            .len = long_str.len,
            .prefix = .{ 'h', 'e', 'l', 'l' },
            .buf_idx = 0,
            .offset = 0,
        };
        const views = [_]Utf8ViewItem{ v0, v1 };
        var vu_bufs = [_]?*const anyopaque{ null, @ptrCast(&views), @ptrCast(long_str.ptr) };
        const vu_schema = ArrowSchema{ .format = "vu", .name = "s" };
        const vu_arr = ArrowArray{ .length = 2, .null_count = 0, .n_buffers = 3, .buffers = &vu_bufs };
        const vu_val = try importArray(s, &vu_schema, &vu_arr);
        defer s.heap.release(vu_val);
        try s.vm.setGlobal(try s.symbols.intern("vs"), vu_val);
        const vu_check = try s.evalRender(acct.allocator(), "(vs[0]~\"kiwi\")&(vs[1]~\"hello_from_polars_utf8_view\")");
        defer acct.allocator().free(vu_check);
        try std.testing.expectEqualStrings("1b", vu_check);
    }
    try acct.expectZeroLeaks();
}

fn exportOom(alloc: std.mem.Allocator, session: *Session, table: Value) !void {
    var schema: ArrowSchema = .{};
    var array: ArrowArray = .{};
    const Owner = struct {
        fn retain(ctx: *anyopaque) void {
            const count: *usize = @ptrCast(@alignCast(ctx));
            count.* += 1;
        }
        fn release(ctx: *anyopaque) void {
            const count: *usize = @ptrCast(@alignCast(ctx));
            count.* -= 1;
        }
    };
    var refs: usize = 0;
    defer std.testing.expectEqual(0, refs) catch @panic("unbalanced Arrow owner hooks");
    const hooks = OwnerHooks{ .ctx = &refs, .retain = Owner.retain, .release = Owner.release };
    try exportValue(alloc, session, hooks, table, null, &schema, &array);
    defer releaseSchema(&schema);
    defer releaseArray(&array);
    try std.testing.expectEqual(3, schema.n_children);
    try std.testing.expectEqual(3, array.length);
}

test "partial Arrow exports release numeric, UTF-8 and dictionary children on OOM" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    const table = try s.eval("+`n`s`k!(1.0 0n 3.0;(\"one\";\"two\";\"three\");`a`b`a)");
    defer s.heap.release(table);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, exportOom, .{ s, table });
}
