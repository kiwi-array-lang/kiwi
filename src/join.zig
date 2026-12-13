const std = @import("std");
const heap_mod = @import("heap.zig");
const value_mod = @import("value.zig");
const array_mod = @import("array.zig");
const table_mod = @import("table.zig");
const kernels = @import("kernels.zig");
const morsel_mod = @import("morsel.zig");
const session_mod = @import("session.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const DType = heap_mod.DType;
const Heap = heap_mod.Heap;
const ObjHeader = heap_mod.ObjHeader;
const DenseHeader = heap_mod.DenseHeader;
const StringArray = heap_mod.StringArray;
const TableObj = heap_mod.TableObj;
const MorselPool = morsel_mod.MorselPool;
const Session = session_mod.Session;

pub const JoinKind = enum(u8) { left, inner };

inline fn canParallel(pool: ?*MorselPool, n: usize) bool {
    if (comptime !morsel_mod.supported) return false;
    return pool != null and n >= kernels.parallel_min_len;
}

// ---------------------------------------------------------------------------
// Table Column Extraction & Key Classification
// ---------------------------------------------------------------------------

inline fn asDense(col: *const ObjHeader) *const DenseHeader {
    std.debug.assert(col.kind == .dense_array);
    return @fieldParentPtr("header", col);
}

inline fn asStringArray(col: *const ObjHeader) *const StringArray {
    std.debug.assert(col.kind == .string_array);
    return @fieldParentPtr("header", col);
}

const TableView = struct {
    syms: []const u32,
    cols: []*ObjHeader,
    nrows: usize,

    // A view owns one reference per slot. Only consumers that need random
    // access pay for a flat column. Identity outputs can retain the original.
    fn column(self: *const TableView, heap: *Heap, i: usize) KError!*ObjHeader {
        const col = self.cols[i];
        if (col.kind == .strided_view or col.kind == .range_array) {
            const dense = try array_mod.ensureDense(heap, col);
            heap.releaseHeader(col);
            self.cols[i] = &dense.header;
        }
        return self.cols[i];
    }

    fn findCol(self: *const TableView, sym_id: u32) ?usize {
        for (self.syms, 0..) |s, i| {
            if (s == sym_id) return i;
        }
        return null;
    }
};

noinline fn releaseTableCols(heap: *Heap, cols: []*ObjHeader) void {
    for (cols) |c| heap.releaseHeader(c);
}

noinline fn openTable(arena: std.mem.Allocator, heap: *Heap, val: Value) KError!TableView {
    if (!table_mod.isTable(val)) return error.Type;
    const tbl: *const TableObj = @fieldParentPtr("header", val.asObj());
    const syms = array_mod.contiguousSlice(.sym, tbl.columns.asObj()) orelse return error.Internal;
    const ncols = syms.len;
    const vals_d: *const DenseHeader = @fieldParentPtr("header", tbl.values.asObj());
    const vslots = vals_d.payloadConst(.val);
    const nrows = table_mod.tableRowCount(tbl);

    const cols = try arena.alloc(*ObjHeader, ncols);
    var filled: usize = 0;
    errdefer releaseTableCols(heap, cols[0..filled]);
    for (0..ncols) |c| {
        if (!table_mod.isArray(vslots[c])) return error.Type;
        const ch = @constCast(vslots[c].asObj());
        heap.retainHeader(ch);
        cols[c] = ch;
        filled += 1;
    }
    return .{ .syms = syms, .cols = cols, .nrows = nrows };
}

const KeyClass = enum(u8) { int_like, float_like, sym, str_val };

fn classifyKeyDType(dt: DType) KError!KeyClass {
    return switch (dt) {
        .bit, .i8, .i16, .i32, .i64 => .int_like,
        .f16, .bf16, .f32, .f64 => .float_like,
        .sym => .sym,
        .val => .str_val,
        else => error.Type,
    };
}

noinline fn readKeyInt(col: *const DenseHeader, row: usize) i64 {
    return switch (col.header.dtype) {
        .bit => @intFromBool(array_mod.bitGet(col.payloadConst(.bit), row)),
        .i8 => col.payloadConst(.i8)[row],
        .i16 => col.payloadConst(.i16)[row],
        .i32 => col.payloadConst(.i32)[row],
        .i64 => col.payloadConst(.i64)[row],
        .sym => col.payloadConst(.sym)[row],
        else => 0,
    };
}

noinline fn readKeyFloatBits(col: *const DenseHeader, row: usize) u64 {
    const f: f64 = switch (col.header.dtype) {
        .f16 => @floatCast(col.payloadConst(.f16)[row]),
        .bf16 => @floatCast(@as(f32, @bitCast(@as(u32, col.payloadConst(.bf16)[row]) << 16))),
        .f32 => @floatCast(col.payloadConst(.f32)[row]),
        .f64 => col.payloadConst(.f64)[row],
        else => 0.0,
    };
    if (std.math.isNan(f)) return 0x7ff8_0000_0000_0000;
    if (f == 0.0) return 0;
    return @bitCast(f);
}

inline fn readKeyStr(col: *const ObjHeader, row: usize) ?[]const u8 {
    if (col.kind == .string_array) return asStringArray(col).sliceAt(row);
    const v = asDense(col).payloadConst(.val)[row];
    if (v.isObj() and v.asObj().kind == .dense_array and v.asObj().dtype == .u8) {
        const d: *const DenseHeader = @fieldParentPtr("header", v.asObj());
        return d.payloadConst(.u8);
    }
    return null;
}

inline fn hashU64(x: u64) u64 {
    var h = x;
    h ^= h >> 33;
    h *%= 0xff51afd7ed558ccd;
    h ^= h >> 33;
    h *%= 0xc4ceb9fe1a85ec53;
    h ^= h >> 33;
    return h;
}

inline fn hashBytes(bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(0, bytes);
}

fn hashRowKeys(cols: []const *ObjHeader, classes: []const KeyClass, row: usize) u64 {
    var h: u64 = 0x9e3779b97f4a7c15;
    for (cols, classes) |col, cls| {
        const part: u64 = switch (cls) {
            .int_like, .sym => hashU64(@bitCast(readKeyInt(asDense(col), row))),
            .float_like => hashU64(readKeyFloatBits(asDense(col), row)),
            .str_val => if (readKeyStr(col, row)) |s| hashBytes(s) else 0x517cc1b727220a95,
        };
        h = hashU64(h ^ (part +% 0x9e3779b97f4a7c15));
    }
    return h;
}

fn rowKeysEqual(
    a_cols: []const *ObjHeader,
    b_cols: []const *ObjHeader,
    classes: []const KeyClass,
    a_row: usize,
    b_row: usize,
) bool {
    for (a_cols, b_cols, classes) |ac, bc, cls| {
        const eq = switch (cls) {
            .int_like, .sym => readKeyInt(asDense(ac), a_row) == readKeyInt(asDense(bc), b_row),
            .float_like => readKeyFloatBits(asDense(ac), a_row) == readKeyFloatBits(asDense(bc), b_row),
            .str_val => blk: {
                const sa = readKeyStr(ac, a_row);
                const sb = readKeyStr(bc, b_row);
                if (sa == null and sb == null) break :blk asDense(ac).payloadConst(.val)[a_row].raw == asDense(bc).payloadConst(.val)[b_row].raw;
                if (sa == null or sb == null) break :blk false;
                break :blk std.mem.eql(u8, sa.?, sb.?);
            },
        };
        if (!eq) return false;
    }
    return true;
}

const BitRowIter = struct {
    mw: []const u64,
    wi: usize,
    last_wi: usize,
    end: usize,
    cur_w: u64,

    inline fn init(mw: []const u64, start: usize, end: usize) BitRowIter {
        if (start >= end) return .{ .mw = mw, .wi = 1, .last_wi = 0, .end = end, .cur_w = 0 };
        const wi = start >> 6;
        const last_wi = (end - 1) >> 6;
        var w = mw[wi] & ((~@as(u64, 0)) << @intCast(start & 63));
        if (wi == last_wi and (end & 63) != 0) w &= (@as(u64, 1) << @intCast(end & 63)) - 1;
        return .{ .mw = mw, .wi = wi, .last_wi = last_wi, .end = end, .cur_w = w };
    }

    inline fn next(self: *BitRowIter) ?usize {
        while (self.cur_w == 0) {
            if (self.wi >= self.last_wi) return null;
            self.wi += 1;
            var w = self.mw[self.wi];
            if (self.wi == self.last_wi and (self.end & 63) != 0) {
                w &= (@as(u64, 1) << @intCast(self.end & 63)) - 1;
            }
            self.cur_w = w;
        }
        const w = self.cur_w;
        self.cur_w = w & (w - 1);
        return (self.wi << 6) + @ctz(w);
    }
};

inline fn forEachActiveRow(
    mask_words: ?[]const u64,
    start: usize,
    end: usize,
    ctx: anytype,
    comptime body: anytype,
) void {
    if (mask_words) |mw| {
        if (start >= end) return;
        var wi = start >> 6;
        const last_wi = (end - 1) >> 6;
        while (wi <= last_wi) : (wi += 1) {
            var w = mw[wi];
            if (wi == (start >> 6)) w &= (~@as(u64, 0)) << @intCast(start & 63);
            if (wi == last_wi and (end & 63) != 0) w &= (@as(u64, 1) << @intCast(end & 63)) - 1;
            const base = wi << 6;
            while (w != 0) {
                const r = base + @ctz(w);
                w &= w - 1;
                body(ctx, r);
            }
        }
    } else {
        for (start..end) |r| body(ctx, r);
    }
}

const IntKeySpan = struct { min_v: i64, span: usize };

/// Computes `(min_v, span)` if a single integer/sym key column fits in a direct LUT (`span <= max_span`).
noinline fn singleIntKeySpanMasked(col: *const DenseHeader, nrows: usize, max_span: usize, mask_words: ?[]const u64) ?IntKeySpan {
    if (nrows == 0) return null;
    const dt = col.header.dtype;
    if (dt != .i8 and dt != .i16 and dt != .i32 and dt != .i64 and dt != .sym) return null;
    if (mask_words) |mw| {
        const SpanAcc = struct { col: *const DenseHeader, lo: i64 = std.math.maxInt(i64), hi: i64 = std.math.minInt(i64), any: bool = false };
        var acc = SpanAcc{ .col = col };
        forEachActiveRow(mw, 0, nrows, &acc, struct {
            inline fn step(a: *SpanAcc, r: usize) void {
                const xi = readKeyInt(a.col, r);
                if (xi < a.lo) a.lo = xi;
                if (xi > a.hi) a.hi = xi;
                a.any = true;
            }
        }.step);
        if (!acc.any) return null;
        const diff_ov = @subWithOverflow(acc.hi, acc.lo);
        if (diff_ov[1] != 0 or diff_ov[0] < 0 or @as(u64, @intCast(diff_ov[0])) >= max_span) return null;
        return .{ .min_v = acc.lo, .span = @intCast(diff_ov[0] + 1) };
    }
    var lo: i64 = readKeyInt(col, 0);
    var hi: i64 = lo;
    switch (dt) {
        inline .i8, .i16, .i32, .i64, .sym => |cdt| {
            const s = col.payloadConst(cdt);
            for (s[1..nrows]) |x| {
                const xi: i64 = @intCast(x);
                if (xi < lo) lo = xi;
                if (xi > hi) hi = xi;
            }
        },
        else => return null,
    }
    const diff_ov = @subWithOverflow(hi, lo);
    if (diff_ov[1] != 0 or diff_ov[0] < 0 or @as(u64, @intCast(diff_ov[0])) >= max_span) return null;
    return .{ .min_v = lo, .span = @intCast(diff_ov[0] + 1) };
}

noinline fn singleIntKeySpan(col: *const DenseHeader, nrows: usize, max_span: usize) ?IntKeySpan {
    return singleIntKeySpanMasked(col, nrows, max_span, null);
}

inline fn canPack32Key(col: *const DenseHeader) bool {
    return switch (col.header.dtype) {
        .bit, .i8, .i16, .i32, .sym => true,
        else => false,
    };
}

// Read through the actual dtype before sharing the packed key bit pattern.
inline fn keyBits32(col: *const DenseHeader) []const u32 {
    return switch (col.header.dtype) {
        .i32 => @ptrCast(col.payloadConst(.i32)),
        .sym => col.payloadConst(.sym),
        else => unreachable,
    };
}

inline fn pack32KeyAt(col: *const DenseHeader, row: usize) u32 {
    return switch (col.header.dtype) {
        .i32 => @bitCast(col.payloadConst(.i32)[row]),
        .sym => col.payloadConst(.sym)[row],
        .i16 => @bitCast(@as(i32, col.payloadConst(.i16)[row])),
        .i8 => @bitCast(@as(i32, col.payloadConst(.i8)[row])),
        .bit => @intFromBool(array_mod.bitGet(col.payloadConst(.bit), row)),
        else => unreachable,
    };
}

inline fn pack2KeysAt(c0: *const DenseHeader, c1: *const DenseHeader, row: usize) u64 {
    return (@as(u64, pack32KeyAt(c0, row)) << 32) | @as(u64, pack32KeyAt(c1, row));
}

const PackedKeyEntry = struct {
    key: u64,
    val: i32, // -1 = empty
};

noinline fn probe2KeyLutRange(
    c0: *const DenseHeader,
    c1: *const DenseHeader,
    lut: []const i32,
    min0: i64,
    span0: usize,
    min1: i64,
    span1: usize,
    start: usize,
    end: usize,
    match: []i32,
) void {
    const fast0 = (c0.header.dtype == .i32);
    const fast1 = (c1.header.dtype == .i32);
    const s0 = if (fast0) c0.payloadConst(.i32) else &[_]i32{};
    const s1 = if (fast1) c1.payloadConst(.i32) else &[_]i32{};
    var i = start;
    while (i < end) : (i += 1) {
        const k0: i64 = if (fast0) s0[i] else readKeyInt(c0, i);
        const k1: i64 = if (fast1) s1[i] else readKeyInt(c1, i);
        const d0 = @subWithOverflow(k0, min0);
        const d1 = @subWithOverflow(k1, min1);
        if (d0[1] == 0 and d1[1] == 0 and d0[0] >= 0 and d1[0] >= 0 and @as(u64, @intCast(d0[0])) < span0 and @as(u64, @intCast(d1[0])) < span1) {
            match[i] = lut[@as(usize, @intCast(d0[0])) * span1 + @as(usize, @intCast(d1[0]))];
        } else {
            match[i] = -1;
        }
    }
}

noinline fn probe2KeyPackedHashRange(
    c0: *const DenseHeader,
    c1: *const DenseHeader,
    tbl: []const PackedKeyEntry,
    mask: usize,
    start: usize,
    end: usize,
    match: []i32,
) void {
    const both_32 = (c0.header.dtype == .i32 or c0.header.dtype == .sym) and (c1.header.dtype == .i32 or c1.header.dtype == .sym);
    const s0: []const u32 = if (both_32) keyBits32(c0) else &[_]u32{};
    const s1: []const u32 = if (both_32) keyBits32(c1) else &[_]u32{};
    var i = start;
    while (i < end) : (i += 1) {
        const pk: u64 = if (both_32) ((@as(u64, s0[i]) << 32) | @as(u64, s1[i])) else pack2KeysAt(c0, c1, i);
        var slot = @as(usize, @truncate(hashU64(pk))) & mask;
        var found: i32 = -1;
        while (true) {
            const e = tbl[slot];
            if (e.val < 0) break;
            if (e.key == pk) {
                found = e.val;
                break;
            }
            slot = (slot + 1) & mask;
        }
        match[i] = found;
    }
}

// ---------------------------------------------------------------------------
// Shared Parallel Column Gather & Overlay Engine (`lj`, `ij`, `aj`)
// ---------------------------------------------------------------------------

noinline fn gatherFixedWidth(
    comptime U: type,
    pool: ?*MorselPool,
    src_raw: [*]const u8,
    dst_raw: [*]u8,
    indices: []const i32,
    null_bits: U,
) void {
    const n = indices.len;
    const src: [*]const U = @ptrCast(@alignCast(src_raw));
    const dst: []U = @as([*]U, @ptrCast(@alignCast(dst_raw)))[0..n];
    if (comptime (U == u32 or U == u64)) {
        if (canParallel(pool, n)) {
            const Ctx = struct { s: [*]const U, idx: []const i32, d: []U, nv: U };
            const w = struct {
                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                    for (ctx.idx[r.start..r.end], ctx.d[r.start..r.end]) |ri, *out_slot| {
                        out_slot.* = if (ri >= 0) ctx.s[@intCast(ri)] else ctx.nv;
                    }
                }
            }.run;
            _ = pool.?.run(n, 65_536, 8, Ctx{ .s = src, .idx = indices, .d = dst, .nv = null_bits }, w);
            return;
        }
    }
    for (indices, dst) |ri, *out_slot| {
        out_slot.* = if (ri >= 0) src[@intCast(ri)] else null_bits;
    }
}

fn gatherI32ToI64Range(src: []const i32, idx: []const i32, dst: []i64) void {
    for (idx, dst) |ri, *d| {
        d.* = if (ri >= 0) src[@intCast(ri)] else value_mod.int_null;
    }
}

fn hasAnySentinel(indices: []const i32) bool {
    for (indices) |ri| {
        if (ri < 0) return true;
    }
    return false;
}

/// Gathers `src` at `indices` (where `-1` produces the typed K null for `src.dtype`).
/// Uses 4 byte-width kernels (`u8`/`u16`/`u32`/`u64`) + `MorselPool` + 2-pass `StringArray` gather.
noinline fn gatherColumn(heap: *Heap, pool: ?*MorselPool, src_hdr: *const ObjHeader, indices: []const i32) KError!Value {
    const n = indices.len;
    if (src_hdr.kind == .string_array) {
        const sa = asStringArray(src_hdr);
        var total_bytes: usize = 0;
        for (indices) |ri| {
            if (ri >= 0) {
                const u: usize = @intCast(ri);
                total_bytes = std.math.add(usize, total_bytes, sa.offsets[u + 1] - sa.offsets[u]) catch return error.OutOfMemory;
            }
        }
        const out_sa = try heap.allocStringArray(n, total_bytes);
        var bpos: usize = 0;
        out_sa.offsets[0] = 0;
        for (indices, 0..) |ri, i| {
            if (ri >= 0) {
                const s = sa.sliceAt(@intCast(ri));
                if (s.len > 0) {
                    @memcpy(out_sa.bytes[bpos .. bpos + s.len], s);
                    bpos += s.len;
                }
            }
            out_sa.offsets[i + 1] = @intCast(bpos);
        }
        return Value.obj(&out_sa.header);
    }

    const src = asDense(src_hdr);
    const dt = src.header.dtype;
    src.syncToHost();

    // For narrow signed ints (`i8`/`i16`/`i32`), only widen to `i64` if an unmatched `-1` sentinel exists!
    if ((dt == .i8 or dt == .i16 or dt == .i32) and hasAnySentinel(indices)) {
        const out = try heap.allocDense(.i64, n, null);
        errdefer heap.releaseHeader(&out.header);
        const dst = out.payloadMut(.i64);
        if (dt == .i32 and canParallel(pool, n)) {
            const Ctx = struct { s: []const i32, idx: []const i32, dst: []i64 };
            const w = struct {
                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                    gatherI32ToI64Range(ctx.s, ctx.idx[r.start..r.end], ctx.dst[r.start..r.end]);
                }
            }.run;
            _ = pool.?.run(n, 65_536, 8, Ctx{ .s = src.payloadConst(.i32), .idx = indices, .dst = dst }, w);
        } else {
            for (indices, dst) |ri, *d| {
                d.* = if (ri >= 0) readKeyInt(src, @intCast(ri)) else value_mod.int_null;
            }
        }
        return Value.obj(&out.header);
    }

    if (dt == .bit) {
        const out = try heap.allocDense(.bit, n, null);
        errdefer heap.releaseHeader(&out.header);
        const dst_w = out.payloadMut(.bit);
        @memset(dst_w, 0);
        const src_w = src.payloadConst(.bit);
        for (indices, 0..) |ri, i| {
            if (ri >= 0 and array_mod.bitGet(src_w, @intCast(ri))) {
                array_mod.bitSet(dst_w, i, true);
            }
        }
        return Value.obj(&out.header);
    }

    if (dt == .val) {
        const out = try heap.allocDense(.val, n, null);
        errdefer heap.releaseHeader(&out.header);
        const dst = out.payloadMut(.val);
        const s = src.payloadConst(.val);
        var empty_str: ?Value = null;
        defer if (empty_str) |es| heap.release(es);
        if (s.len <= 65_536 and n >= 4096) {
            const hits = heap.backing.alloc(u32, s.len) catch null;
            if (hits) |hbuf| {
                defer heap.backing.free(hbuf);
                @memset(hbuf, 0);
                var empty_hits: u32 = 0;
                for (indices, dst) |ri, *d| {
                    if (ri >= 0) {
                        const u: usize = @intCast(ri);
                        d.* = s[u];
                        hbuf[u] += 1;
                    } else {
                        if (empty_str == null) empty_str = try array_mod.initDense(heap, .u8, 0);
                        d.* = empty_str.?;
                        empty_hits += 1;
                    }
                }
                for (s, hbuf) |v, cnt| {
                    if (cnt > 0 and v.isHeap()) {
                        const hdr = v.asHeapHeader();
                        if (hdr.ref_count != std.math.maxInt(u32)) hdr.ref_count += cnt;
                    }
                }
                if (empty_hits > 0) {
                    const hdr = empty_str.?.asHeapHeader();
                    if (hdr.ref_count != std.math.maxInt(u32)) hdr.ref_count += empty_hits;
                }
                return Value.obj(&out.header);
            }
        }
        @memset(dst, Value.nil());
        for (indices, dst) |ri, *d| {
            if (ri >= 0) {
                d.* = heap.retain(s[@intCast(ri)]);
            } else {
                if (empty_str == null) empty_str = try array_mod.initDense(heap, .u8, 0);
                d.* = heap.retain(empty_str.?);
            }
        }
        return Value.obj(&out.header);
    }

    const out = try heap.allocDense(dt, n, null);
    errdefer heap.releaseHeader(&out.header);
    const src_p = src.rawBytesConst() + heap_mod.dense_payload_offset;
    const dst_p = out.rawBytes() + heap_mod.dense_payload_offset;
    switch (dt) {
        .i8 => gatherFixedWidth(u8, null, src_p, dst_p, indices, 0),
        .u8 => gatherFixedWidth(u8, null, src_p, dst_p, indices, ' '),
        .i16 => gatherFixedWidth(u16, null, src_p, dst_p, indices, 0),
        .f16 => gatherFixedWidth(u16, null, src_p, dst_p, indices, @bitCast(std.math.nan(f16))),
        .bf16 => gatherFixedWidth(u16, null, src_p, dst_p, indices, 0x7fc0),
        .i32, .sym => gatherFixedWidth(u32, pool, src_p, dst_p, indices, 0),
        .f32 => gatherFixedWidth(u32, pool, src_p, dst_p, indices, @bitCast(std.math.nan(f32))),
        .i64 => gatherFixedWidth(u64, pool, src_p, dst_p, indices, @bitCast(value_mod.int_null)),
        .f64 => gatherFixedWidth(u64, pool, src_p, dst_p, indices, @bitCast(std.math.nan(f64))),
        .bit, .val => unreachable,
    }
    return Value.obj(&out.header);
}

/// Overlay gather for colliding non-key columns in `lj` / `aj`:
/// takes `right[match[i]]` when matched (and non-null per kdb `^` overlay), else keeps `left[i]`.
noinline fn gatherOverlayColumn(heap: *Heap, left_hdr: *const ObjHeader, right_hdr: *const ObjHeader, match: []const i32) KError!Value {
    const n = match.len;
    if (left_hdr.kind == .string_array and right_hdr.kind == .string_array) {
        const lsa = asStringArray(left_hdr);
        const rsa = asStringArray(right_hdr);
        var total_bytes: usize = 0;
        for (match, 0..) |ri, i| {
            const s = if (ri >= 0) rsa.sliceAt(@intCast(ri)) else lsa.sliceAt(i);
            total_bytes = std.math.add(usize, total_bytes, s.len) catch return error.OutOfMemory;
        }
        const out_sa = try heap.allocStringArray(n, total_bytes);
        var bpos: usize = 0;
        out_sa.offsets[0] = 0;
        for (match, 0..) |ri, i| {
            const s = if (ri >= 0) rsa.sliceAt(@intCast(ri)) else lsa.sliceAt(i);
            if (s.len > 0) {
                @memcpy(out_sa.bytes[bpos .. bpos + s.len], s);
                bpos += s.len;
            }
            out_sa.offsets[i + 1] = @intCast(bpos);
        }
        return Value.obj(&out_sa.header);
    }
    if (left_hdr.kind == .dense_array and right_hdr.kind == .dense_array and left_hdr.dtype == right_hdr.dtype) {
        const left = asDense(left_hdr);
        const right = asDense(right_hdr);
        switch (left.header.dtype) {
            inline .i32, .sym, .i64, .f32, .f64 => |cdt| {
                const out = try heap.allocDense(cdt, n, null);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(cdt);
                const ls = left.payloadConst(cdt);
                const rs = right.payloadConst(cdt);
                for (match, 0..) |ri, i| {
                    if (ri >= 0) {
                        const rv = rs[@intCast(ri)];
                        const is_null = switch (cdt) {
                            .i64 => rv == value_mod.int_null,
                            .f32, .f64 => std.math.isNan(rv),
                            else => false,
                        };
                        dst[i] = if (is_null) ls[i] else rv;
                    } else {
                        dst[i] = ls[i];
                    }
                }
                return Value.obj(&out.header);
            },
            else => {},
        }
    }
    // Generic fallback for mixed dtypes or `.val`/`.bit`
    const out = try heap.allocDense(.val, n, null);
    errdefer heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.val);
    @memset(dst, Value.nil());
    for (match, 0..) |ri, i| {
        if (ri >= 0) {
            const rv = try array_mod.getElement(heap, right_hdr, @intCast(ri));
            const is_n = (rv.isInt() and rv.asInt() == value_mod.int_null) or (rv.isFloat() and std.math.isNan(rv.asFloat()));
            if (is_n) {
                heap.release(rv);
                dst[i] = try array_mod.getElement(heap, left_hdr, i);
            } else {
                dst[i] = rv;
            }
        } else {
            dst[i] = try array_mod.getElement(heap, left_hdr, i);
        }
    }
    return table_mod.tightenList(heap, Value.obj(&out.header));
}

// ---------------------------------------------------------------------------
// Output Schema Builder (shared by `lj`, `ij`, `aj`)
// ---------------------------------------------------------------------------

const JoinSchema = struct {
    out_syms: []u32,
    left_src: []?usize, // index in left.cols, or null if new right col
    right_src: []?usize, // index in right.cols, or null if left-only col
    is_key: []bool,
};

noinline fn buildJoinSchema(
    arena: std.mem.Allocator,
    left: *const TableView,
    right: *const TableView,
    key_syms: []const u32,
) KError!JoinSchema {
    const max_cols = left.syms.len + right.syms.len;
    const out_syms = try arena.alloc(u32, max_cols);
    const left_src = try arena.alloc(?usize, max_cols);
    const right_src = try arena.alloc(?usize, max_cols);
    const is_key = try arena.alloc(bool, max_cols);
    var n: usize = 0;

    for (left.syms, 0..) |s, li| {
        var k = false;
        for (key_syms) |ks| {
            if (ks == s) {
                k = true;
                break;
            }
        }
        out_syms[n] = s;
        left_src[n] = li;
        right_src[n] = if (k) null else right.findCol(s);
        is_key[n] = k;
        n += 1;
    }
    for (right.syms, 0..) |s, ri| {
        if (left.findCol(s) != null) continue;
        out_syms[n] = s;
        left_src[n] = null;
        right_src[n] = ri;
        is_key[n] = false;
        n += 1;
    }
    return .{
        .out_syms = out_syms[0..n],
        .left_src = left_src[0..n],
        .right_src = right_src[0..n],
        .is_key = is_key[0..n],
    };
}

noinline fn buildLeftPreservingOutput(
    heap: *Heap,
    pool: ?*MorselPool,
    schema: *const JoinSchema,
    left: *const TableView,
    right: *const TableView,
    match: []const i32,
) KError!Value {
    const ncols = schema.out_syms.len;
    const keys = try array_mod.initDense(heap, .sym, ncols);
    defer heap.release(keys);
    @memcpy(@as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym), schema.out_syms);

    const vals = try array_mod.initDense(heap, .val, ncols);
    defer heap.release(vals);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    for (0..ncols) |c| {
        if (schema.left_src[c]) |li| {
            if (schema.right_src[c]) |ri| {
                // Colliding non-key column: overlay right onto left
                vslots[c] = try gatherOverlayColumn(heap, try left.column(heap, li), try right.column(heap, ri), match);
            } else {
                // Untouched left column: zero-copy retain!
                vslots[c] = heap.retain(Value.obj(left.cols[li]));
            }
        } else {
            const ri = schema.right_src[c].?;
            vslots[c] = try gatherColumn(heap, pool, try right.column(heap, ri), match);
        }
    }

    const tbl = try heap.allocTable(keys, vals);
    return Value.obj(&tbl.header);
}

// ---------------------------------------------------------------------------
// Equi-Join (`lj` and `ij`) — Direct LUT + Flat Open-Addressing Hash Table
// ---------------------------------------------------------------------------

const HashEntry = struct {
    hash: u64,
    first_row: i32, // -1 = empty slot
};

fn buildRightHash(
    alloc: std.mem.Allocator,
    r_keys: []const *ObjHeader,
    classes: []const KeyClass,
    r_rows: usize,
    track_dups: bool,
) KError!struct {
    table: []HashEntry,
    mask: usize,
    next_row: []i32,
    has_dups: bool,
} {
    var cap: usize = 16;
    while (cap < r_rows * 2) cap <<= 1;
    const mask = cap - 1;

    const tbl = try alloc.alloc(HashEntry, cap);
    for (tbl) |*e| e.* = .{ .hash = 0, .first_row = -1 };

    var next_row: []i32 = &.{};
    var tail_row: []i32 = &.{};
    var has_dups = false;

    for (0..r_rows) |r| {
        const h = hashRowKeys(r_keys, classes, r);
        var slot = @as(usize, @truncate(h)) & mask;
        while (true) {
            const cur = tbl[slot].first_row;
            if (cur < 0) {
                tbl[slot] = .{ .hash = h, .first_row = @intCast(r) };
                if (has_dups) tail_row[slot] = @intCast(r);
                break;
            }
            if (tbl[slot].hash == h and rowKeysEqual(r_keys, r_keys, classes, @intCast(cur), r)) {
                if (track_dups) {
                    if (!has_dups) {
                        next_row = try alloc.alloc(i32, r_rows);
                        @memset(next_row, -1);
                        tail_row = try alloc.alloc(i32, cap);
                        for (tbl, 0..) |e, s| tail_row[s] = e.first_row;
                    }
                    next_row[@intCast(tail_row[slot])] = @intCast(r);
                    tail_row[slot] = @intCast(r);
                }
                has_dups = true;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    return .{ .table = tbl, .mask = mask, .next_row = next_row, .has_dups = has_dups };
}

noinline fn probeHashRange(
    l_keys: []const *ObjHeader,
    r_keys: []const *ObjHeader,
    classes: []const KeyClass,
    tbl: []const HashEntry,
    mask: usize,
    start: usize,
    end: usize,
    match: []i32,
) void {
    // Fast direct loop for single i32/sym join key (avoids per-row slice loop & readKeyInt calls)
    if (l_keys.len == 1 and l_keys[0].dtype == r_keys[0].dtype) {
        const dt = l_keys[0].dtype;
        if (dt == .i32 or dt == .sym) {
            const ls = keyBits32(asDense(l_keys[0]));
            const rs = keyBits32(asDense(r_keys[0]));
            var i = start;
            while (i < end) : (i += 1) {
                const lv = ls[i];
                const key64: u64 = if (dt == .i32) @bitCast(@as(i64, @as(i32, @bitCast(lv)))) else lv;
                const h = hashU64(0x9e3779b97f4a7c15 ^ (hashU64(key64) +% 0x9e3779b97f4a7c15));
                var slot = @as(usize, @truncate(h)) & mask;
                var found: i32 = -1;
                while (true) {
                    const cur = tbl[slot].first_row;
                    if (cur < 0) break;
                    if (tbl[slot].hash == h and rs[@intCast(cur)] == lv) {
                        found = cur;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
                match[i] = found;
            }
            return;
        }
        if (comptime morsel_mod.supported) {
            if (dt == .val and l_keys[0].kind == .string_array) {
                const lsa = asStringArray(l_keys[0]);
                var prev_s: []const u8 = &.{};
                var have_prev = false;
                var prev_res: i32 = -1;
                var i = start;
                while (i < end) : (i += 1) {
                    const s = lsa.sliceAt(i);
                    if (have_prev and std.mem.eql(u8, s, prev_s)) {
                        match[i] = prev_res;
                        continue;
                    }
                    const h = hashU64(0x9e3779b97f4a7c15 ^ (hashBytes(s) +% 0x9e3779b97f4a7c15));
                    var slot = @as(usize, @truncate(h)) & mask;
                    var found: i32 = -1;
                    while (true) {
                        const cur = tbl[slot].first_row;
                        if (cur < 0) break;
                        if (tbl[slot].hash == h and rowKeysEqual(l_keys, r_keys, classes, i, @intCast(cur))) {
                            found = cur;
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                    match[i] = found;
                    prev_s = s;
                    prev_res = found;
                    have_prev = true;
                }
                return;
            }
            if (dt == .val and l_keys[0].kind == .dense_array) {
                const ls = asDense(l_keys[0]).payloadConst(.val);
                var cache_raw: [512]u64 = undefined;
                @memset(&cache_raw, 0);
                var cache_res: [512]i32 = undefined;
                var prev_raw: u64 = 0;
                var prev_res: i32 = -1;
                var i = start;
                while (i < end) : (i += 1) {
                    const raw = ls[i].raw;
                    if (raw == prev_raw) {
                        match[i] = prev_res;
                        continue;
                    }
                    const cs = @as(usize, @truncate((raw >> 5) ^ (raw >> 14))) & 511;
                    if (cache_raw[cs] == raw) {
                        const res = cache_res[cs];
                        match[i] = res;
                        prev_raw = raw;
                        prev_res = res;
                        continue;
                    }
                    const h = hashRowKeys(l_keys, classes, i);
                    var slot = @as(usize, @truncate(h)) & mask;
                    var found: i32 = -1;
                    while (true) {
                        const cur = tbl[slot].first_row;
                        if (cur < 0) break;
                        if (tbl[slot].hash == h and rowKeysEqual(l_keys, r_keys, classes, i, @intCast(cur))) {
                            found = cur;
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                    match[i] = found;
                    cache_raw[cs] = raw;
                    cache_res[cs] = found;
                    prev_raw = raw;
                    prev_res = found;
                }
                return;
            }
        }
    }
    var i = start;
    while (i < end) : (i += 1) {
        const h = hashRowKeys(l_keys, classes, i);
        var slot = @as(usize, @truncate(h)) & mask;
        var found: i32 = -1;
        while (true) {
            const cur = tbl[slot].first_row;
            if (cur < 0) break;
            if (tbl[slot].hash == h and rowKeysEqual(l_keys, r_keys, classes, i, @intCast(cur))) {
                found = cur;
                break;
            }
            slot = (slot + 1) & mask;
        }
        match[i] = found;
    }
}

noinline fn probeLutRange(
    l_col: *const DenseHeader,
    lut: []const i32,
    min_v: i64,
    span: usize,
    start: usize,
    end: usize,
    match: []i32,
) void {
    const is_i32 = (comptime morsel_mod.supported) and (l_col.header.dtype == .i32);
    const is_sym = (comptime morsel_mod.supported) and (l_col.header.dtype == .sym);
    const raw32 = if (is_i32 or is_sym) keyBits32(l_col) else &[_]u32{};
    var i = start;
    while (i < end) : (i += 1) {
        const kv: i64 = if (is_i32) @as(i32, @bitCast(raw32[i])) else if (is_sym) raw32[i] else readKeyInt(l_col, i);
        const diff_ov = @subWithOverflow(kv, min_v);
        if (diff_ov[1] == 0 and diff_ov[0] >= 0 and @as(u64, @intCast(diff_ov[0])) < span) {
            match[i] = lut[@intCast(diff_ov[0])];
        } else {
            match[i] = -1;
        }
    }
}

/// Equi-join (`lj` / `ij`): `lj[keys; left; right]` and `ij[keys; left; right]`.
pub noinline fn evalEquiJoin(
    session: *Session,
    kind: JoinKind,
    key_names: []const []const u8,
    left_val: Value,
    right_val: Value,
) KError!Value {
    if (key_names.len == 0) return error.Domain;
    const heap = &session.heap;
    var arena_state = std.heap.ArenaAllocator.init(session.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const left = try openTable(arena, heap, left_val);
    defer releaseTableCols(heap, left.cols);
    const right = try openTable(arena, heap, right_val);
    defer releaseTableCols(heap, right.cols);
    return evalEquiJoinInner(session, arena, kind, key_names, &left, &right);
}

noinline fn evalEquiJoinInner(
    session: *Session,
    arena: std.mem.Allocator,
    kind: JoinKind,
    key_names: []const []const u8,
    left: *const TableView,
    right: *const TableView,
) KError!Value {
    const heap = &session.heap;
    const pool = session.vm.pool;
    if (left.nrows > std.math.maxInt(i32) or right.nrows > std.math.maxInt(i32)) return error.Unsupported;

    const klen = key_names.len;
    const key_syms = try arena.alloc(u32, klen);
    const l_keys = try arena.alloc(*ObjHeader, klen);
    const r_keys = try arena.alloc(*ObjHeader, klen);
    const classes = try arena.alloc(KeyClass, klen);

    for (key_names, 0..) |kn, ki| {
        const sid = session.symbols.lookup(kn) orelse return error.Domain;
        const li = left.findCol(sid) orelse return error.Domain;
        const ri = right.findCol(sid) orelse return error.Domain;
        const lc = try classifyKeyDType(left.cols[li].dtype);
        const rc = try classifyKeyDType(right.cols[ri].dtype);
        if (lc != rc) return error.Type;
        key_syms[ki] = sid;
        l_keys[ki] = try left.column(heap, li);
        r_keys[ki] = try right.column(heap, ri);
        classes[ki] = lc;
    }

    const schema = try buildJoinSchema(arena, left, right, key_syms);

    if (kind == .left) {
        const match = try arena.alloc(i32, left.nrows);
        if (right.nrows == 0) {
            @memset(match, -1);
            return buildLeftPreservingOutput(heap, pool, &schema, left, right, match);
        }

        if (klen == 1 and (classes[0] == .int_like or classes[0] == .sym)) {
            const lut_cap: usize = if (comptime morsel_mod.supported)
                @min(@max(@as(usize, 65_536), right.nrows *| 4), 262_144)
            else
                65_536;
            const rk0 = asDense(r_keys[0]);
            const lk0 = asDense(l_keys[0]);
            if (singleIntKeySpan(rk0, right.nrows, lut_cap)) |sp| {
                const lut = try arena.alloc(i32, sp.span);
                @memset(lut, -1);
                for (0..right.nrows) |r| {
                    const off: usize = @intCast(readKeyInt(rk0, r) - sp.min_v);
                    if (lut[off] < 0) lut[off] = @intCast(r);
                }
                if (canParallel(pool, left.nrows)) {
                    const Ctx = struct { lc: *const DenseHeader, lut: []const i32, mv: i64, sp: usize, m: []i32 };
                    const w = struct {
                        fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                            probeLutRange(ctx.lc, ctx.lut, ctx.mv, ctx.sp, r.start, r.end, ctx.m);
                        }
                    }.run;
                    _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lc = lk0, .lut = lut, .mv = sp.min_v, .sp = sp.span, .m = match }, w);
                } else {
                    probeLutRange(lk0, lut, sp.min_v, sp.span, 0, left.nrows, match);
                }
                return buildLeftPreservingOutput(heap, pool, &schema, left, right, match);
            }
        }

        // Fast 2-key direct 2D LUT or 64-bit inline packed-key hash table (`<= 32-bit` int/sym pairs)
        if (klen == 2 and (classes[0] == .int_like or classes[0] == .sym) and (classes[1] == .int_like or classes[1] == .sym)) {
            const lut_cap: usize = if (comptime morsel_mod.supported)
                @min(@max(@as(usize, 65_536), right.nrows *| 4), 262_144)
            else
                65_536;
            const rk0 = asDense(r_keys[0]);
            const rk1 = asDense(r_keys[1]);
            const lk0 = asDense(l_keys[0]);
            const lk1 = asDense(l_keys[1]);
            if (singleIntKeySpan(rk0, right.nrows, lut_cap)) |sp0| {
                if (singleIntKeySpan(rk1, right.nrows, lut_cap / @max(sp0.span, 1))) |sp1| {
                    const prod = sp0.span *| sp1.span;
                    if (prod > 0 and prod <= lut_cap) {
                        const lut = try arena.alloc(i32, prod);
                        @memset(lut, -1);
                        for (0..right.nrows) |r| {
                            const off0: usize = @intCast(readKeyInt(rk0, r) - sp0.min_v);
                            const off1: usize = @intCast(readKeyInt(rk1, r) - sp1.min_v);
                            const off = off0 * sp1.span + off1;
                            if (lut[off] < 0) lut[off] = @intCast(r);
                        }
                        if (canParallel(pool, left.nrows)) {
                            const Ctx = struct { c0: *const DenseHeader, c1: *const DenseHeader, lut: []const i32, m0: i64, s0: usize, m1: i64, s1: usize, m: []i32 };
                            const w = struct {
                                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                                    probe2KeyLutRange(ctx.c0, ctx.c1, ctx.lut, ctx.m0, ctx.s0, ctx.m1, ctx.s1, r.start, r.end, ctx.m);
                                }
                            }.run;
                            _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .c0 = lk0, .c1 = lk1, .lut = lut, .m0 = sp0.min_v, .s0 = sp0.span, .m1 = sp1.min_v, .s1 = sp1.span, .m = match }, w);
                        } else {
                            probe2KeyLutRange(lk0, lk1, lut, sp0.min_v, sp0.span, sp1.min_v, sp1.span, 0, left.nrows, match);
                        }
                        return buildLeftPreservingOutput(heap, pool, &schema, left, right, match);
                    }
                }
            }
            if (canPack32Key(lk0) and canPack32Key(lk1) and canPack32Key(rk0) and canPack32Key(rk1)) {
                var cap: usize = 16;
                while (cap < right.nrows * 2) cap <<= 1;
                const mask = cap - 1;
                const ptbl = try arena.alloc(PackedKeyEntry, cap);
                for (ptbl) |*e| e.* = .{ .key = 0, .val = -1 };
                for (0..right.nrows) |r| {
                    const pk = pack2KeysAt(rk0, rk1, r);
                    var slot = @as(usize, @truncate(hashU64(pk))) & mask;
                    while (true) {
                        if (ptbl[slot].val < 0) {
                            ptbl[slot] = .{ .key = pk, .val = @intCast(r) };
                            break;
                        }
                        if (ptbl[slot].key == pk) break;
                        slot = (slot + 1) & mask;
                    }
                }
                if (canParallel(pool, left.nrows)) {
                    const Ctx = struct { c0: *const DenseHeader, c1: *const DenseHeader, tbl: []const PackedKeyEntry, mask: usize, m: []i32 };
                    const w = struct {
                        fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                            probe2KeyPackedHashRange(ctx.c0, ctx.c1, ctx.tbl, ctx.mask, r.start, r.end, ctx.m);
                        }
                    }.run;
                    _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .c0 = lk0, .c1 = lk1, .tbl = ptbl, .mask = mask, .m = match }, w);
                } else {
                    probe2KeyPackedHashRange(lk0, lk1, ptbl, mask, 0, left.nrows, match);
                }
                return buildLeftPreservingOutput(heap, pool, &schema, left, right, match);
            }
        }

        // An inner join has to keep duplicate chains. A left join only
        // needs the first row, just like vector find. Preserve mixed-width
        // comparison and multi-key semantics in the general hash path.
        if (klen == 1 and l_keys[0].dtype == r_keys[0].dtype) {
            switch (l_keys[0].dtype) {
                .i16, .i32, .i64, .sym, .f16, .bf16, .f32, .f64 => {
                    try kernels.findFirstRows(heap.backing, asDense(r_keys[0]), asDense(l_keys[0]), match, -1);
                    return buildLeftPreservingOutput(heap, pool, &schema, left, right, match);
                },
                else => {},
            }
        }
        const ht = try buildRightHash(arena, r_keys, classes, right.nrows, false);
        if (canParallel(pool, left.nrows)) {
            const Ctx = struct { lk: []const *ObjHeader, rk: []const *ObjHeader, cl: []const KeyClass, tbl: []const HashEntry, mask: usize, m: []i32 };
            const w = struct {
                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                    probeHashRange(ctx.lk, ctx.rk, ctx.cl, ctx.tbl, ctx.mask, r.start, r.end, ctx.m);
                }
            }.run;
            _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lk = l_keys, .rk = r_keys, .cl = classes, .tbl = ht.table, .mask = ht.mask, .m = match }, w);
        } else {
            probeHashRange(l_keys, r_keys, classes, ht.table, ht.mask, 0, left.nrows, match);
        }
        return buildLeftPreservingOutput(heap, pool, &schema, left, right, match);
    }

    var l_idx: []i32 = &.{};
    var r_idx: []i32 = &.{};
    var all_left_identity = false;

    if (left.nrows > 0 and right.nrows > 0) {
        const first_match = try arena.alloc(i32, left.nrows);
        var has_dups = false;
        var next_row: []i32 = &.{};
        var used_lut = false;

        if (klen == 1 and (classes[0] == .int_like or classes[0] == .sym)) {
            const lut_cap: usize = if (comptime morsel_mod.supported)
                @min(@max(@as(usize, 65_536), right.nrows *| 4), 262_144)
            else
                65_536;
            const rk0 = asDense(r_keys[0]);
            const lk0 = asDense(l_keys[0]);
            if (singleIntKeySpan(rk0, right.nrows, lut_cap)) |sp| {
                const lut = try arena.alloc(i32, sp.span);
                @memset(lut, -1);
                var lut_dups = false;
                for (0..right.nrows) |r| {
                    const off: usize = @intCast(readKeyInt(rk0, r) - sp.min_v);
                    if (lut[off] >= 0) {
                        lut_dups = true;
                        break;
                    }
                    lut[off] = @intCast(r);
                }
                if (!lut_dups) {
                    used_lut = true;
                    if (canParallel(pool, left.nrows)) {
                        const Ctx = struct { lc: *const DenseHeader, lut: []const i32, mv: i64, sp: usize, m: []i32 };
                        const w = struct {
                            fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                                probeLutRange(ctx.lc, ctx.lut, ctx.mv, ctx.sp, r.start, r.end, ctx.m);
                            }
                        }.run;
                        _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lc = lk0, .lut = lut, .mv = sp.min_v, .sp = sp.span, .m = first_match }, w);
                    } else {
                        probeLutRange(lk0, lut, sp.min_v, sp.span, 0, left.nrows, first_match);
                    }
                }
            }
        }

        if (!used_lut) {
            const ht = try buildRightHash(arena, r_keys, classes, right.nrows, true);
            has_dups = ht.has_dups;
            next_row = ht.next_row;
            if (canParallel(pool, left.nrows)) {
                const Ctx = struct { lk: []const *ObjHeader, rk: []const *ObjHeader, cl: []const KeyClass, tbl: []const HashEntry, mask: usize, m: []i32 };
                const w = struct {
                    fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                        probeHashRange(ctx.lk, ctx.rk, ctx.cl, ctx.tbl, ctx.mask, r.start, r.end, ctx.m);
                    }
                }.run;
                _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lk = l_keys, .rk = r_keys, .cl = classes, .tbl = ht.table, .mask = ht.mask, .m = first_match }, w);
            } else {
                probeHashRange(l_keys, r_keys, classes, ht.table, ht.mask, 0, left.nrows, first_match);
            }
        }

        if (!has_dups) {
            const chunk_sz: usize = 65_536;
            const nchunks = (left.nrows + chunk_sz - 1) / chunk_sz;
            if (canParallel(pool, left.nrows) and nchunks > 1) {
                const chunk_cnt = try arena.alloc(usize, nchunks);
                const chunk_off = try arena.alloc(usize, nchunks);
                const CntCtx = struct { fm: []const i32, csz: usize, out: []usize };
                const cnt_w = struct {
                    fn run(ctx: CntCtx, _: usize, r: morsel_mod.Range) void {
                        for (r.start..r.end) |b| {
                            const s = b * ctx.csz;
                            const e = @min(ctx.fm.len, s + ctx.csz);
                            var c: usize = 0;
                            for (ctx.fm[s..e]) |rm| {
                                if (rm >= 0) c += 1;
                            }
                            ctx.out[b] = c;
                        }
                    }
                }.run;
                _ = pool.?.run(nchunks, 1, 8, CntCtx{ .fm = first_match, .csz = chunk_sz, .out = chunk_cnt }, cnt_w);
                var total: usize = 0;
                for (0..nchunks) |b| {
                    chunk_off[b] = total;
                    total += chunk_cnt[b];
                }
                if (total == left.nrows) {
                    all_left_identity = true;
                    r_idx = first_match;
                } else {
                    l_idx = try arena.alloc(i32, total);
                    r_idx = try arena.alloc(i32, total);
                    const ScatCtx = struct { fm: []const i32, csz: usize, offs: []const usize, li: []i32, ri: []i32 };
                    const scat_w = struct {
                        fn run(ctx: ScatCtx, _: usize, r: morsel_mod.Range) void {
                            for (r.start..r.end) |b| {
                                const s = b * ctx.csz;
                                const e = @min(ctx.fm.len, s + ctx.csz);
                                var dst = ctx.offs[b];
                                for (s..e) |i| {
                                    const rm = ctx.fm[i];
                                    if (rm >= 0) {
                                        ctx.li[dst] = @intCast(i);
                                        ctx.ri[dst] = rm;
                                        dst += 1;
                                    }
                                }
                            }
                        }
                    }.run;
                    _ = pool.?.run(nchunks, 1, 8, ScatCtx{ .fm = first_match, .csz = chunk_sz, .offs = chunk_off, .li = l_idx, .ri = r_idx }, scat_w);
                }
            } else {
                var count: usize = 0;
                for (first_match) |rm| {
                    if (rm >= 0) count += 1;
                }
                if (count == left.nrows) {
                    all_left_identity = true;
                    r_idx = first_match;
                } else {
                    l_idx = try arena.alloc(i32, count);
                    r_idx = try arena.alloc(i32, count);
                    var k: usize = 0;
                    for (first_match, 0..) |rm, li| {
                        if (rm >= 0) {
                            l_idx[k] = @intCast(li);
                            r_idx[k] = rm;
                            k += 1;
                        }
                    }
                }
            }
        } else {
            var l_list: std.ArrayListUnmanaged(i32) = .empty;
            var r_list: std.ArrayListUnmanaged(i32) = .empty;
            for (first_match, 0..) |first_r, li| {
                var cur = first_r;
                while (cur >= 0) {
                    try l_list.append(arena, @intCast(li));
                    try r_list.append(arena, cur);
                    cur = next_row[@intCast(cur)];
                }
            }
            l_idx = l_list.items;
            r_idx = r_list.items;
        }
    }

    const ncols = schema.out_syms.len;
    const keys_out = try array_mod.initDense(heap, .sym, ncols);
    defer heap.release(keys_out);
    @memcpy(@as(*DenseHeader, @fieldParentPtr("header", keys_out.asObj())).payloadMut(.sym), schema.out_syms);

    const vals_out = try array_mod.initDense(heap, .val, ncols);
    defer heap.release(vals_out);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals_out.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    for (0..ncols) |c| {
        if (schema.right_src[c]) |ri| {
            vslots[c] = try gatherColumn(heap, pool, try right.column(heap, ri), r_idx);
        } else {
            const li = schema.left_src[c].?;
            if (all_left_identity) {
                vslots[c] = heap.retain(Value.obj(left.cols[li]));
            } else {
                vslots[c] = try gatherColumn(heap, pool, try left.column(heap, li), l_idx);
            }
        }
    }

    const tbl = try heap.allocTable(keys_out, vals_out);
    return Value.obj(&tbl.header);
}

// ---------------------------------------------------------------------------
// As-Of Join (`aj[keys; left; right]`) — Sorted Fast Path + Partition Scatter
// ---------------------------------------------------------------------------

/// Maps a numeric time value (integer or float) into an order-preserving `i64` key
/// (exact for all `i8`/`i16`/`i32`/`i64` timestamps/dates; exact IEEE-754 total order for `f32`/`f64`).
/// Returns `null` for `int_null` or `NaN` (which never match in `aj`).
inline fn floatToOrderedI64(f: f64) ?i64 {
    if (std.math.isNan(f)) return null;
    const bits: u64 = if (f == 0.0) 0 else @bitCast(f);
    const ord_u: u64 = if ((bits >> 63) != 0) ~bits else (bits ^ (@as(u64, 1) << 63));
    return @bitCast(ord_u ^ (@as(u64, 1) << 63));
}

noinline fn extractOrderedTimes(alloc: std.mem.Allocator, col: *const DenseHeader, nrows: usize, use_float: bool) KError!struct {
    times: []i64,
    valid: []bool, // empty if all valid!
    borrowed: bool,
} {
    const dt = col.header.dtype;
    if (!use_float and dt == .i64) {
        const s = col.payloadConst(.i64)[0..nrows];
        var any_null = false;
        for (s) |x| {
            if (x == value_mod.int_null) {
                any_null = true;
                break;
            }
        }
        if (!any_null) return .{ .times = @constCast(s), .valid = &.{}, .borrowed = true };
    }

    const times = try alloc.alloc(i64, nrows);
    errdefer alloc.free(times);
    var any_null = false;

    if (!use_float) {
        switch (dt) {
            inline .i8, .i16, .i32 => |cdt| {
                for (col.payloadConst(cdt)[0..nrows], times) |x, *d| d.* = @intCast(x);
            },
            .i64 => {
                for (col.payloadConst(.i64)[0..nrows], times) |x, *d| {
                    d.* = x;
                    if (x == value_mod.int_null) any_null = true;
                }
            },
            else => return error.Type,
        }
        if (!any_null) return .{ .times = times, .valid = &.{}, .borrowed = false };
        const valid = try alloc.alloc(bool, nrows);
        for (times, valid) |x, *v| v.* = (x != value_mod.int_null);
        return .{ .times = times, .valid = valid, .borrowed = false };
    }

    const valid = try alloc.alloc(bool, nrows);
    errdefer alloc.free(valid);
    for (0..nrows) |i| {
        const f: f64 = switch (dt) {
            .f32 => @floatCast(col.payloadConst(.f32)[i]),
            .f64 => col.payloadConst(.f64)[i],
            .i8 => @floatFromInt(col.payloadConst(.i8)[i]),
            .i16 => @floatFromInt(col.payloadConst(.i16)[i]),
            .i32 => @floatFromInt(col.payloadConst(.i32)[i]),
            .i64 => blk: {
                const iv = col.payloadConst(.i64)[i];
                if (iv == value_mod.int_null) break :blk std.math.nan(f64);
                break :blk @floatFromInt(iv);
            },
            else => return error.Type,
        };
        if (floatToOrderedI64(f)) |ord| {
            times[i] = ord;
            valid[i] = true;
        } else {
            times[i] = std.math.minInt(i64);
            valid[i] = false;
            any_null = true;
        }
    }
    if (!any_null) {
        alloc.free(valid);
        return .{ .times = times, .valid = &.{}, .borrowed = false };
    }
    return .{ .times = times, .valid = valid, .borrowed = false };
}

/// Branchless upper bound: returns count of elements in `arr` with `elem <= target`.
inline fn upperBoundI64(arr: []const i64, target: i64) usize {
    var base: usize = 0;
    var n = arr.len;
    while (n > 1) {
        const half = n >> 1;
        if (arr[base + half] <= target) base += half;
        n -= half;
    }
    return if (arr.len > 0 and arr[base] <= target) base + 1 else base;
}

/// Branchless lower bound: returns count of elements in `arr` with `elem < target`.
inline fn lowerBoundI64(arr: []const i64, target: i64) usize {
    var base: usize = 0;
    var n = arr.len;
    while (n > 1) {
        const half = n >> 1;
        if (arr[base + half] < target) base += half;
        n -= half;
    }
    return if (arr.len > 0 and arr[base] < target) base + 1 else base;
}

fn gallopUpperBound(arr: []const i64, prev: usize, target: i64) usize {
    if (prev < arr.len and (prev == 0 or arr[prev - 1] <= target)) {
        if (arr[prev] > target) return prev;
        var step: usize = 1;
        var lo = prev;
        while (lo + step < arr.len and arr[lo + step] <= target) {
            lo += step;
            step <<= 1;
        }
        const hi = @min(arr.len, lo + step);
        return lo + upperBoundI64(arr[lo..hi], target);
    }
    return upperBoundI64(arr, target);
}

fn gallopLowerBound(arr: []const i64, prev: usize, target: i64) usize {
    if (prev < arr.len and (prev == 0 or arr[prev - 1] < target)) {
        if (arr[prev] >= target) return prev;
        var step: usize = 1;
        var lo = prev;
        while (lo + step < arr.len and arr[lo + step] < target) {
            lo += step;
            step <<= 1;
        }
        const hi = @min(arr.len, lo + step);
        return lo + lowerBoundI64(arr[lo..hi], target);
    }
    return lowerBoundI64(arr, target);
}

/// Compact stable bottom-up merge sort on `(times, rows)` slices (only invoked on unsorted partitions).
noinline fn sortPartitionByTime(alloc: std.mem.Allocator, times: []i64, rows: []i32) KError!void {
    const n = times.len;
    if (n <= 1) return;
    const run: usize = 16;
    var s: usize = 0;
    while (s < n) : (s += run) {
        const end = @min(n, s + run);
        var i = s + 1;
        while (i < end) : (i += 1) {
            const kt = times[i];
            const kr = rows[i];
            var j = i;
            while (j > s and times[j - 1] > kt) : (j -= 1) {
                times[j] = times[j - 1];
                rows[j] = rows[j - 1];
            }
            times[j] = kt;
            rows[j] = kr;
        }
    }
    if (n <= run) return;

    const tmp_t = try alloc.alloc(i64, n);
    defer alloc.free(tmp_t);
    const tmp_r = try alloc.alloc(i32, n);
    defer alloc.free(tmp_r);

    var st = times;
    var dt = tmp_t;
    var sr = rows;
    var dr = tmp_r;
    var width: usize = run;
    while (width < n) : (width *= 2) {
        var left: usize = 0;
        while (left < n) : (left += width * 2) {
            const mid = @min(n, left + width);
            const right = @min(n, left + width * 2);
            var a = left;
            var b = mid;
            var k = left;
            while (a < mid and b < right) : (k += 1) {
                if (st[a] <= st[b]) {
                    dt[k] = st[a];
                    dr[k] = sr[a];
                    a += 1;
                } else {
                    dt[k] = st[b];
                    dr[k] = sr[b];
                    b += 1;
                }
            }
            while (a < mid) : ({
                a += 1;
                k += 1;
            }) {
                dt[k] = st[a];
                dr[k] = sr[a];
            }
            while (b < right) : ({
                b += 1;
                k += 1;
            }) {
                dt[k] = st[b];
                dr[k] = sr[b];
            }
        }
        const swap_t = st;
        st = dt;
        dt = swap_t;
        const swap_r = sr;
        sr = dr;
        dr = swap_r;
    }
    if (st.ptr != times.ptr) {
        @memcpy(times, st);
        @memcpy(rows, sr);
    }
}

noinline fn probeAsofUnpartRange(
    l_times: []const i64,
    l_valid: []const bool,
    r_times: []const i64,
    r_rows: ?[]const i32,
    start: usize,
    end: usize,
    match: []i32,
) void {
    if (start >= end) return;
    if (r_times.len == 0) {
        @memset(match[start..end], -1);
        return;
    }
    var cur: usize = 0;
    var prev_t: i64 = std.math.maxInt(i64);
    var have_cur = false;
    var i = start;
    while (i < end) : (i += 1) {
        if (l_valid.len != 0 and !l_valid[i]) {
            match[i] = -1;
            continue;
        }
        const lt = l_times[i];
        var pos: usize = undefined;
        if (have_cur and lt >= prev_t) {
            // Adaptive sequential gallop: O(1) amortized for sorted tick streams!
            var p = cur;
            while (p < r_times.len and r_times[p] <= lt) : (p += 1) {
                if (p - cur >= 16) {
                    p = cur + upperBoundI64(r_times[cur..], lt);
                    break;
                }
            }
            pos = p;
        } else {
            pos = upperBoundI64(r_times, lt);
        }
        cur = pos;
        prev_t = lt;
        have_cur = true;
        match[i] = if (pos == 0) -1 else if (r_rows) |rr| rr[pos - 1] else @intCast(pos - 1);
    }
}

const PartSpan = struct {
    start: u32,
    end: u32,
};

noinline fn probeAsofPartLutRange(
    l_col: *const DenseHeader,
    l_times: []const i64,
    l_valid: []const bool,
    min_v: i64,
    lut: []const i32,
    spans: []const PartSpan,
    p_times: []const i64,
    p_rows: []const i32,
    start: usize,
    end: usize,
    match: []i32,
) void {
    const span_len = lut.len;
    const is_i32 = (l_col.header.dtype == .i32);
    const is_sym = (l_col.header.dtype == .sym);
    const i32_src = if (is_i32) l_col.payloadConst(.i32) else &[_]i32{};
    const sym_src = if (is_sym) l_col.payloadConst(.sym) else &[_]u32{};
    var sym_cur: [1024]u32 = undefined;
    const use_cur = spans.len <= sym_cur.len;
    if (use_cur) @memset(sym_cur[0..spans.len], 0);

    var i = start;
    while (i < end) : (i += 1) {
        if (l_valid.len != 0 and !l_valid[i]) {
            match[i] = -1;
            continue;
        }
        const kv: i64 = if (is_i32) i32_src[i] else if (is_sym) sym_src[i] else readKeyInt(l_col, i);
        const diff_ov = @subWithOverflow(kv, min_v);
        if (diff_ov[1] != 0 or diff_ov[0] < 0 or @as(u64, @intCast(diff_ov[0])) >= span_len) {
            match[i] = -1;
            continue;
        }
        const gid = lut[@intCast(diff_ov[0])];
        if (gid < 0) {
            match[i] = -1;
            continue;
        }
        const ug: usize = @intCast(gid);
        const sp = spans[ug];
        const pt = p_times[sp.start..sp.end];
        const lt = l_times[i];
        const pos = if (use_cur) blk: {
            const p = gallopUpperBound(pt, sym_cur[ug], lt);
            sym_cur[ug] = @intCast(p);
            break :blk p;
        } else upperBoundI64(pt, lt);
        match[i] = if (pos == 0) -1 else p_rows[sp.start + pos - 1];
    }
}

noinline fn probeAsofPartHashRange(
    l_pkeys: []const *ObjHeader,
    r_pkeys: []const *ObjHeader,
    p_classes: []const KeyClass,
    l_times: []const i64,
    l_valid: []const bool,
    ht_tbl: []const HashEntry,
    ht_mask: usize,
    ht_gid: []const i32,
    spans: []const PartSpan,
    p_times: []const i64,
    p_rows: []const i32,
    start: usize,
    end: usize,
    match: []i32,
) void {
    var i = start;
    while (i < end) : (i += 1) {
        if (l_valid.len != 0 and !l_valid[i]) {
            match[i] = -1;
            continue;
        }
        const h = hashRowKeys(l_pkeys, p_classes, i);
        var slot = @as(usize, @truncate(h)) & ht_mask;
        var gid: i32 = -1;
        while (true) {
            const rep_r = ht_tbl[slot].first_row;
            if (rep_r < 0) break;
            if (ht_tbl[slot].hash == h and rowKeysEqual(l_pkeys, r_pkeys, p_classes, i, @intCast(rep_r))) {
                gid = ht_gid[slot];
                break;
            }
            slot = (slot + 1) & ht_mask;
        }
        if (gid < 0) {
            match[i] = -1;
            continue;
        }
        const sp = spans[@intCast(gid)];
        const pos = upperBoundI64(p_times[sp.start..sp.end], l_times[i]);
        match[i] = if (pos == 0) -1 else p_rows[sp.start + pos - 1];
    }
}

const OrderedTimes = struct {
    times: []i64,
    valid: []bool,
    borrowed: bool,
};

const PartitionedTimeIndex = struct {
    unpart: bool,
    active_rt: []const i64,
    active_rr: ?[]const i32,
    use_lut: bool,
    lut_min: i64,
    lut: []i32,
    ht_tbl: []HashEntry,
    ht_gid: []i32,
    ht_mask: usize,
    spans: []PartSpan,
    p_times: []i64,
    p_rows: []i32,
    total_valid_r: usize,
};

/// Shared right-table time-partition index builder used by `aj`, `wj`, and `wj1`.
noinline fn buildPartitionedTimeIndex(
    arena: std.mem.Allocator,
    pool: ?*MorselPool,
    r_pkeys: []const *ObjHeader,
    p_classes: []const KeyClass,
    r_t_times: []const i64,
    r_t_valid: []const bool,
    right_nrows: usize,
) KError!PartitionedTimeIndex {
    const plen = r_pkeys.len;
    if (plen == 0) {
        var r_sorted = (r_t_valid.len == 0);
        if (r_sorted) {
            for (1..right_nrows) |r| {
                if (r_t_times[r] < r_t_times[r - 1]) {
                    r_sorted = false;
                    break;
                }
            }
        }
        var active_rt: []const i64 = r_t_times;
        var active_rr: ?[]const i32 = null;
        if (!r_sorted) {
            var vcount: usize = 0;
            if (r_t_valid.len == 0) {
                vcount = right_nrows;
            } else {
                for (r_t_valid) |ok| {
                    if (ok) vcount += 1;
                }
            }
            const owned_rt = try arena.alloc(i64, vcount);
            const owned_rr = try arena.alloc(i32, vcount);
            var k: usize = 0;
            for (0..right_nrows) |r| {
                if (r_t_valid.len == 0 or r_t_valid[r]) {
                    owned_rt[k] = r_t_times[r];
                    owned_rr[k] = @intCast(r);
                    k += 1;
                }
            }
            try sortPartitionByTime(arena, owned_rt, owned_rr);
            active_rt = owned_rt;
            active_rr = owned_rr;
        }
        return .{
            .unpart = true,
            .active_rt = active_rt,
            .active_rr = active_rr,
            .use_lut = false,
            .lut_min = 0,
            .lut = &.{},
            .ht_tbl = &.{},
            .ht_gid = &.{},
            .ht_mask = 0,
            .spans = &.{},
            .p_times = &.{},
            .p_rows = &.{},
            .total_valid_r = active_rt.len,
        };
    }

    var use_lut = false;
    var lut_min: i64 = 0;
    var lut: []i32 = &.{};
    var ht_tbl: []HashEntry = &.{};
    var ht_gid: []i32 = &.{};
    var ht_mask: usize = 0;
    var r_gids: []i32 = &.{};
    var counts: std.ArrayListUnmanaged(u32) = .empty;
    var total_valid_r: usize = 0;

    if (plen == 1 and (p_classes[0] == .int_like or p_classes[0] == .sym)) {
        const rk_col = asDense(r_pkeys[0]);
        if (singleIntKeySpan(rk_col, right_nrows, 65_536)) |sp| {
            use_lut = true;
            lut_min = sp.min_v;
            lut = try arena.alloc(i32, sp.span);
            const raw_cnt = try arena.alloc(u32, sp.span);
            @memset(raw_cnt, 0);
            if (r_t_valid.len == 0 and rk_col.header.dtype == .i32) {
                for (rk_col.payloadConst(.i32)[0..right_nrows]) |x| {
                    raw_cnt[@intCast(@as(i64, x) - lut_min)] += 1;
                }
                total_valid_r = right_nrows;
            } else if (r_t_valid.len == 0 and rk_col.header.dtype == .sym) {
                for (rk_col.payloadConst(.sym)[0..right_nrows]) |x| {
                    raw_cnt[@intCast(@as(i64, x) - lut_min)] += 1;
                }
                total_valid_r = right_nrows;
            } else {
                for (0..right_nrows) |r| {
                    if (r_t_valid.len != 0 and !r_t_valid[r]) continue;
                    raw_cnt[@intCast(readKeyInt(rk_col, r) - lut_min)] += 1;
                    total_valid_r += 1;
                }
            }
            for (raw_cnt, 0..) |c, off| {
                if (c > 0) {
                    lut[off] = @intCast(counts.items.len);
                    try counts.append(arena, c);
                } else {
                    lut[off] = -1;
                }
            }
        }
    }

    if (!use_lut) {
        r_gids = try arena.alloc(i32, right_nrows);
        var cap: usize = 16;
        while (cap < right_nrows * 2) cap <<= 1;
        ht_mask = cap - 1;
        ht_tbl = try arena.alloc(HashEntry, cap);
        for (ht_tbl) |*e| e.* = .{ .hash = 0, .first_row = -1 };
        ht_gid = try arena.alloc(i32, cap);
        @memset(ht_gid, -1);

        for (0..right_nrows) |r| {
            if (r_t_valid.len != 0 and !r_t_valid[r]) {
                r_gids[r] = -1;
                continue;
            }
            const h = hashRowKeys(r_pkeys, p_classes, r);
            var slot = @as(usize, @truncate(h)) & ht_mask;
            var gid: i32 = undefined;
            while (true) {
                const rep = ht_tbl[slot].first_row;
                if (rep < 0) {
                    gid = @intCast(counts.items.len);
                    ht_tbl[slot] = .{ .hash = h, .first_row = @intCast(r) };
                    ht_gid[slot] = gid;
                    try counts.append(arena, 1);
                    break;
                }
                if (ht_tbl[slot].hash == h and rowKeysEqual(r_pkeys, r_pkeys, p_classes, @intCast(rep), r)) {
                    gid = ht_gid[slot];
                    counts.items[@intCast(gid)] += 1;
                    break;
                }
                slot = (slot + 1) & ht_mask;
            }
            r_gids[r] = gid;
            total_valid_r += 1;
        }
    }

    const ng = counts.items.len;
    const spans = try arena.alloc(PartSpan, ng);
    const cursors = try arena.alloc(u32, ng);
    const unsorted = try arena.alloc(bool, ng);
    @memset(unsorted, false);

    var acc_off: u32 = 0;
    for (0..ng) |g| {
        spans[g] = .{ .start = acc_off, .end = acc_off + counts.items[g] };
        cursors[g] = acc_off;
        acc_off += counts.items[g];
    }

    const p_times = try arena.alloc(i64, total_valid_r);
    const p_rows = try arena.alloc(i32, total_valid_r);

    if (use_lut) {
        const rk_col = asDense(r_pkeys[0]);
        const is_i32 = (rk_col.header.dtype == .i32);
        const is_sym = (rk_col.header.dtype == .sym);
        if (canParallel(pool, right_nrows) and r_t_valid.len == 0 and ng <= 4096 and (is_i32 or is_sym)) {
            const nchunks: usize = 8;
            const csz = (right_nrows + nchunks - 1) / nchunks;
            const c_cnt = try arena.alloc(u32, nchunks * ng);
            @memset(c_cnt, 0);
            const CntCtx = struct { col: *const DenseHeader, is_i32: bool, min_v: i64, lut: []const i32, ng: usize, csz: usize, n: usize, cnt: []u32 };
            const cnt_w = struct {
                fn run(ctx: CntCtx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |b| {
                        const s = b * ctx.csz;
                        const e = @min(ctx.n, s + ctx.csz);
                        const my = ctx.cnt[b * ctx.ng .. (b + 1) * ctx.ng];
                        if (ctx.is_i32) {
                            for (ctx.col.payloadConst(.i32)[s..e]) |x| {
                                my[@intCast(ctx.lut[@intCast(@as(i64, x) - ctx.min_v)])] += 1;
                            }
                        } else {
                            for (ctx.col.payloadConst(.sym)[s..e]) |x| {
                                my[@intCast(ctx.lut[@intCast(@as(i64, x) - ctx.min_v)])] += 1;
                            }
                        }
                    }
                }
            }.run;
            _ = pool.?.run(nchunks, 1, 8, CntCtx{ .col = rk_col, .is_i32 = is_i32, .min_v = lut_min, .lut = lut, .ng = ng, .csz = csz, .n = right_nrows, .cnt = c_cnt }, cnt_w);

            // Convert per-chunk counts into exact per-chunk write offsets inside each partition span
            const c_off = try arena.alloc(u32, nchunks * ng);
            for (0..ng) |g| {
                var off = spans[g].start;
                for (0..nchunks) |b| {
                    c_off[b * ng + g] = off;
                    off += c_cnt[b * ng + g];
                }
            }
            const ScatCtx = struct { col: *const DenseHeader, is_i32: bool, min_v: i64, lut: []const i32, rt: []const i64, ng: usize, csz: usize, n: usize, offs: []u32, pt: []i64, pr: []i32 };
            const scat_w = struct {
                fn run(ctx: ScatCtx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |b| {
                        const s = b * ctx.csz;
                        const e = @min(ctx.n, s + ctx.csz);
                        const my_off = ctx.offs[b * ctx.ng .. (b + 1) * ctx.ng];
                        const i32_s = if (ctx.is_i32) ctx.col.payloadConst(.i32) else &[_]i32{};
                        const sym_s = if (!ctx.is_i32) ctx.col.payloadConst(.sym) else &[_]u32{};
                        for (s..e) |row| {
                            const kv: i64 = if (ctx.is_i32) i32_s[row] else sym_s[row];
                            const ug: usize = @intCast(ctx.lut[@intCast(kv - ctx.min_v)]);
                            const pos = my_off[ug];
                            ctx.pt[pos] = ctx.rt[row];
                            ctx.pr[pos] = @intCast(row);
                            my_off[ug] = pos + 1;
                        }
                    }
                }
            }.run;
            _ = pool.?.run(nchunks, 1, 8, ScatCtx{ .col = rk_col, .is_i32 = is_i32, .min_v = lut_min, .lut = lut, .rt = r_t_times, .ng = ng, .csz = csz, .n = right_nrows, .offs = c_off, .pt = p_times, .pr = p_rows }, scat_w);

            // Parallel sortedness check per partition (100% exact across chunk boundaries too!)
            const ChkCtx = struct { sp: []const PartSpan, pt: []const i64, u: []bool };
            const chk_w = struct {
                fn run(ctx: ChkCtx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |g| {
                        const s = ctx.sp[g].start;
                        const e = ctx.sp[g].end;
                        var k = s + 1;
                        while (k < e) : (k += 1) {
                            if (ctx.pt[k] < ctx.pt[k - 1]) {
                                ctx.u[g] = true;
                                break;
                            }
                        }
                    }
                }
            }.run;
            _ = pool.?.run(ng, 16, 8, ChkCtx{ .sp = spans, .pt = p_times, .u = unsorted }, chk_w);
        } else {
            const i32_src = if (is_i32) rk_col.payloadConst(.i32) else &[_]i32{};
            const sym_src = if (is_sym) rk_col.payloadConst(.sym) else &[_]u32{};
            for (0..right_nrows) |r| {
                if (r_t_valid.len != 0 and !r_t_valid[r]) continue;
                const kv: i64 = if (is_i32) i32_src[r] else if (is_sym) sym_src[r] else readKeyInt(rk_col, r);
                const ug: usize = @intCast(lut[@intCast(kv - lut_min)]);
                const pos = cursors[ug];
                const t = r_t_times[r];
                if (pos > spans[ug].start and t < p_times[pos - 1]) unsorted[ug] = true;
                p_times[pos] = t;
                p_rows[pos] = @intCast(r);
                cursors[ug] = pos + 1;
            }
        }
    } else {
        for (0..right_nrows) |r| {
            const gid = r_gids[r];
            if (gid < 0) continue;
            const ug: usize = @intCast(gid);
            const pos = cursors[ug];
            const t = r_t_times[r];
            if (pos > spans[ug].start and t < p_times[pos - 1]) unsorted[ug] = true;
            p_times[pos] = t;
            p_rows[pos] = @intCast(r);
            cursors[ug] = pos + 1;
        }
    }

    for (0..ng) |g| {
        if (unsorted[g]) {
            try sortPartitionByTime(arena, p_times[spans[g].start..spans[g].end], p_rows[spans[g].start..spans[g].end]);
        }
    }

    return .{
        .unpart = false,
        .active_rt = p_times,
        .active_rr = p_rows,
        .use_lut = use_lut,
        .lut_min = lut_min,
        .lut = lut,
        .ht_tbl = ht_tbl,
        .ht_gid = ht_gid,
        .ht_mask = ht_mask,
        .spans = spans,
        .p_times = p_times,
        .p_rows = p_rows,
        .total_valid_r = total_valid_r,
    };
}

/// As-of join: `aj[keys; left; right]` (exact match on `keys[0..k-2]`, prevailing `right.t <= left.t` on `keys[k-1]`).
pub noinline fn evalAsofJoin(
    session: *Session,
    key_names: []const []const u8,
    left_val: Value,
    right_val: Value,
) KError!Value {
    if (key_names.len == 0) return error.Domain;
    const heap = &session.heap;
    var arena_state = std.heap.ArenaAllocator.init(session.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const left = try openTable(arena, heap, left_val);
    defer releaseTableCols(heap, left.cols);
    const right = try openTable(arena, heap, right_val);
    defer releaseTableCols(heap, right.cols);
    return evalAsofJoinInner(session, arena, key_names, &left, &right);
}

noinline fn evalAsofJoinInner(
    session: *Session,
    arena: std.mem.Allocator,
    key_names: []const []const u8,
    left: *const TableView,
    right: *const TableView,
) KError!Value {
    const heap = &session.heap;
    const pool = session.vm.pool;
    if (left.nrows > std.math.maxInt(i32) or right.nrows > std.math.maxInt(i32)) return error.Unsupported;

    const klen = key_names.len;
    const plen = klen - 1;
    const key_syms = try arena.alloc(u32, klen);
    const l_pkeys = try arena.alloc(*ObjHeader, plen);
    const r_pkeys = try arena.alloc(*ObjHeader, plen);
    const p_classes = try arena.alloc(KeyClass, plen);

    for (key_names[0..plen], 0..) |kn, ki| {
        const sid = session.symbols.lookup(kn) orelse return error.Domain;
        const li = left.findCol(sid) orelse return error.Domain;
        const ri = right.findCol(sid) orelse return error.Domain;
        const lc = try classifyKeyDType(left.cols[li].dtype);
        const rc = try classifyKeyDType(right.cols[ri].dtype);
        if (lc != rc) return error.Type;
        key_syms[ki] = sid;
        l_pkeys[ki] = try left.column(heap, li);
        r_pkeys[ki] = try right.column(heap, ri);
        p_classes[ki] = lc;
    }

    const t_sid = session.symbols.lookup(key_names[plen]) orelse return error.Domain;
    const lt_col_idx = left.findCol(t_sid) orelse return error.Domain;
    const rt_col_idx = right.findCol(t_sid) orelse return error.Domain;
    key_syms[plen] = t_sid;

    if (!left.cols[lt_col_idx].dtype.isNumeric() or !right.cols[rt_col_idx].dtype.isNumeric()) return error.Type;
    const lt_col = asDense(try left.column(heap, lt_col_idx));
    const rt_col = asDense(try right.column(heap, rt_col_idx));
    const use_float = lt_col.header.dtype.isFloat() or rt_col.header.dtype.isFloat();

    const schema = try buildJoinSchema(arena, left, right, key_syms);
    const match = try arena.alloc(i32, left.nrows);
    if (left.nrows == 0 or right.nrows == 0) {
        @memset(match, -1);
        return buildLeftPreservingOutput(heap, pool, &schema, left, right, match);
    }

    const l_t = try extractOrderedTimes(arena, lt_col, left.nrows, use_float);
    const r_t = try extractOrderedTimes(arena, rt_col, right.nrows, use_float);
    const idx = try buildPartitionedTimeIndex(arena, pool, r_pkeys, p_classes, r_t.times, r_t.valid, right.nrows);

    if (idx.unpart) {
        if (canParallel(pool, left.nrows)) {
            const Ctx = struct { lt: []const i64, lv: []const bool, rt: []const i64, rr: ?[]const i32, m: []i32 };
            const w = struct {
                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                    probeAsofUnpartRange(ctx.lt, ctx.lv, ctx.rt, ctx.rr, r.start, r.end, ctx.m);
                }
            }.run;
            _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lt = l_t.times, .lv = l_t.valid, .rt = idx.active_rt, .rr = idx.active_rr, .m = match }, w);
        } else {
            probeAsofUnpartRange(l_t.times, l_t.valid, idx.active_rt, idx.active_rr, 0, left.nrows, match);
        }
    } else if (idx.use_lut) {
        const lpk0 = asDense(l_pkeys[0]);
        if (canParallel(pool, left.nrows)) {
            const Ctx = struct { lc: *const DenseHeader, lt: []const i64, lv: []const bool, mv: i64, lut: []const i32, sp: []const PartSpan, pt: []const i64, pr: []const i32, m: []i32 };
            const w = struct {
                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                    probeAsofPartLutRange(ctx.lc, ctx.lt, ctx.lv, ctx.mv, ctx.lut, ctx.sp, ctx.pt, ctx.pr, r.start, r.end, ctx.m);
                }
            }.run;
            _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lc = lpk0, .lt = l_t.times, .lv = l_t.valid, .mv = idx.lut_min, .lut = idx.lut, .sp = idx.spans, .pt = idx.p_times, .pr = idx.p_rows, .m = match }, w);
        } else {
            probeAsofPartLutRange(lpk0, l_t.times, l_t.valid, idx.lut_min, idx.lut, idx.spans, idx.p_times, idx.p_rows, 0, left.nrows, match);
        }
    } else {
        if (canParallel(pool, left.nrows)) {
            const Ctx = struct { lp: []const *ObjHeader, rp: []const *ObjHeader, pc: []const KeyClass, lt: []const i64, lv: []const bool, ht: []const HashEntry, hm: usize, hg: []const i32, sp: []const PartSpan, pt: []const i64, pr: []const i32, m: []i32 };
            const w = struct {
                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                    probeAsofPartHashRange(ctx.lp, ctx.rp, ctx.pc, ctx.lt, ctx.lv, ctx.ht, ctx.hm, ctx.hg, ctx.sp, ctx.pt, ctx.pr, r.start, r.end, ctx.m);
                }
            }.run;
            _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lp = l_pkeys, .rp = r_pkeys, .pc = p_classes, .lt = l_t.times, .lv = l_t.valid, .ht = idx.ht_tbl, .hm = idx.ht_mask, .hg = idx.ht_gid, .sp = idx.spans, .pt = idx.p_times, .pr = idx.p_rows, .m = match }, w);
        } else {
            probeAsofPartHashRange(l_pkeys, r_pkeys, p_classes, l_t.times, l_t.valid, idx.ht_tbl, idx.ht_mask, idx.ht_gid, idx.spans, idx.p_times, idx.p_rows, 0, left.nrows, match);
        }
    }

    return buildLeftPreservingOutput(heap, pool, &schema, left, right, match);
}

// ---------------------------------------------------------------------------
// Window Join (`wj` & `wj1`) — Contiguous Partitioned Windows + Parallel Aggs
// ---------------------------------------------------------------------------

const WindowAggKind = enum(u8) {
    sum,
    min,
    max,
    avg,
    count,
    count_unique,
    first,
    last,
    wavg,
    argmax,
    argmin,
    list,
    custom,
};

const WindowAggSpec = struct {
    out_sym: u32,
    kind: WindowAggKind,
    fn_val: Value,
    col_indices: [4]usize,
    n_cols: u8,
    mask_col: ?usize = null,
};

fn classifyAggSym(name: []const u8) ?WindowAggKind {
    if (std.mem.eql(u8, name, "sum")) return .sum;
    if (std.mem.eql(u8, name, "min")) return .min;
    if (std.mem.eql(u8, name, "max")) return .max;
    if (std.mem.eql(u8, name, "avg") or std.mem.eql(u8, name, "mean")) return .avg;
    if (std.mem.eql(u8, name, "count")) return .count;
    if (std.mem.eql(u8, name, "first")) return .first;
    if (std.mem.eql(u8, name, "last")) return .last;
    if (std.mem.eql(u8, name, "wavg")) return .wavg;
    if (std.mem.eql(u8, name, "argmax")) return .argmax;
    if (std.mem.eql(u8, name, "argmin")) return .argmin;
    if (std.mem.eql(u8, name, "list")) return .list;
    return null;
}

fn simpleVerb(val: Value) ?value_mod.BuiltinId {
    if (val.tag() == .builtin) return val.asBuiltin();
    if (val.tag() != .closure) return null;
    const cl: *const heap_mod.ClosureObj = @fieldParentPtr("header", val.asHeapHeader());
    return switch (cl.payload) {
        .forced_monad => |m| m.verb,
        else => null,
    };
}

// Recognize the actual train, including a stored value or forced monads.
// Other compositions retain their ordinary callable semantics.
fn isCountUnique(val: Value) bool {
    if (val.tag() != .closure) return false;
    const cl: *const heap_mod.ClosureObj = @fieldParentPtr("header", val.asHeapHeader());
    if (cl.payload != .composition) return false;
    const c = cl.payload.composition;
    const outer = simpleVerb(c.f);
    return (outer == .take or outer == .count) and simpleVerb(c.g) == .find;
}

fn classifyAggCallable(val: Value) ?WindowAggKind {
    if (val.tag() == .builtin) {
        return switch (val.asBuiltin()) {
            .count, .take => .count,
            .mul => .first,
            .identity => .list,
            else => .custom,
        };
    }
    if (val.tag() == .closure) {
        const cl: *const heap_mod.ClosureObj = @fieldParentPtr("header", val.asHeapHeader());
        return switch (cl.payload) {
            .derived => |d| blk: {
                if (d.adverb == .over and d.base.tag() == .builtin) {
                    break :blk switch (d.base.asBuiltin()) {
                        .add => .sum,
                        .minimum => .min,
                        .maximum => .max,
                        else => .custom,
                    };
                }
                break :blk .custom;
            },
            .forced_monad => |fm| switch (fm.verb) {
                .count, .take => .count,
                .mul => .first,
                .identity => .list,
                else => .custom,
            },
            else => .custom,
        };
    }
    return null;
}

noinline fn readAsF64(col: *const DenseHeader, row: usize) f64 {
    return switch (col.header.dtype) {
        .f64 => col.payloadConst(.f64)[row],
        .f32 => @floatCast(col.payloadConst(.f32)[row]),
        .f16 => @floatCast(col.payloadConst(.f16)[row]),
        .bf16 => @floatCast(@as(f32, @bitCast(@as(u32, col.payloadConst(.bf16)[row]) << 16))),
        .i64 => blk: {
            const iv = col.payloadConst(.i64)[row];
            break :blk if (iv == value_mod.int_null) std.math.nan(f64) else @floatFromInt(iv);
        },
        .i32 => @floatFromInt(col.payloadConst(.i32)[row]),
        .i16 => @floatFromInt(col.payloadConst(.i16)[row]),
        .i8 => @floatFromInt(col.payloadConst(.i8)[row]),
        .bit => @floatFromInt(@intFromBool(array_mod.bitGet(col.payloadConst(.bit), row))),
        else => std.math.nan(f64),
    };
}

fn valueToF64(v: Value) ?f64 {
    if (v.isFloat()) return v.asFloat();
    if (v.isInt()) {
        const iv = v.asInt();
        return if (iv == value_mod.int_null) std.math.nan(f64) else @floatFromInt(iv);
    }
    if (v.isBool()) return @floatFromInt(@intFromBool(v.asBool()));
    return null;
}

fn valueToI64(v: Value) ?i64 {
    if (v.isInt()) return v.asInt();
    if (v.isBool()) return @intFromBool(v.asBool());
    return null;
}

noinline fn probeWindowUnpartRange(
    w0: []const i64,
    w1: []const i64,
    w_valid: []const bool,
    r_times: []const i64,
    include_prevailing: bool,
    start: usize,
    end: usize,
    out_lo: []u32,
    out_hi: []u32,
) void {
    if (start >= end) return;
    if (r_times.len == 0) {
        @memset(out_lo[start..end], 0);
        @memset(out_hi[start..end], 0);
        return;
    }
    var cur_lo: usize = 0;
    var cur_hi: usize = 0;
    var i = start;
    while (i < end) : (i += 1) {
        if ((w_valid.len != 0 and !w_valid[i]) or w0[i] > w1[i]) {
            out_lo[i] = 0;
            out_hi[i] = 0;
            continue;
        }
        const hi = gallopUpperBound(r_times, cur_hi, w1[i]);
        cur_hi = hi;
        var lo: usize = undefined;
        if (include_prevailing) {
            const p0 = gallopUpperBound(r_times, cur_lo, w0[i]);
            cur_lo = p0;
            lo = if (p0 > 0) p0 - 1 else 0;
        } else {
            lo = gallopLowerBound(r_times, cur_lo, w0[i]);
            cur_lo = lo;
        }
        out_lo[i] = @intCast(lo);
        out_hi[i] = @intCast(hi);
    }
}

noinline fn probeWindowPartLutRange(
    l_col: *const DenseHeader,
    w0: []const i64,
    w1: []const i64,
    w_valid: []const bool,
    min_v: i64,
    lut: []const i32,
    spans: []const PartSpan,
    p_times: []const i64,
    include_prevailing: bool,
    start: usize,
    end: usize,
    out_lo: []u32,
    out_hi: []u32,
) void {
    const span_len = lut.len;
    const is_i32 = (l_col.header.dtype == .i32);
    const is_sym = (l_col.header.dtype == .sym);
    const i32_src = if (is_i32) l_col.payloadConst(.i32) else &[_]i32{};
    const sym_src = if (is_sym) l_col.payloadConst(.sym) else &[_]u32{};
    var sym_lo: [1024]u32 = undefined;
    var sym_hi: [1024]u32 = undefined;
    const use_cur = spans.len <= sym_lo.len;
    if (use_cur) {
        @memset(sym_lo[0..spans.len], 0);
        @memset(sym_hi[0..spans.len], 0);
    }

    var i = start;
    while (i < end) : (i += 1) {
        if ((w_valid.len != 0 and !w_valid[i]) or w0[i] > w1[i]) {
            out_lo[i] = 0;
            out_hi[i] = 0;
            continue;
        }
        const kv: i64 = if (is_i32) i32_src[i] else if (is_sym) sym_src[i] else readKeyInt(l_col, i);
        const diff_ov = @subWithOverflow(kv, min_v);
        if (diff_ov[1] != 0 or diff_ov[0] < 0 or @as(u64, @intCast(diff_ov[0])) >= span_len) {
            out_lo[i] = 0;
            out_hi[i] = 0;
            continue;
        }
        const gid = lut[@intCast(diff_ov[0])];
        if (gid < 0) {
            out_lo[i] = 0;
            out_hi[i] = 0;
            continue;
        }
        const ug: usize = @intCast(gid);
        const sp = spans[ug];
        const pt = p_times[sp.start..sp.end];
        const hi = if (use_cur) blk: {
            const p = gallopUpperBound(pt, sym_hi[ug], w1[i]);
            sym_hi[ug] = @intCast(p);
            break :blk p;
        } else upperBoundI64(pt, w1[i]);
        var lo: usize = undefined;
        if (include_prevailing) {
            const p0 = if (use_cur) blk: {
                const p = gallopUpperBound(pt, sym_lo[ug], w0[i]);
                sym_lo[ug] = @intCast(p);
                break :blk p;
            } else upperBoundI64(pt, w0[i]);
            lo = if (p0 > 0) p0 - 1 else 0;
        } else {
            lo = if (use_cur) blk: {
                const p = gallopLowerBound(pt, sym_lo[ug], w0[i]);
                sym_lo[ug] = @intCast(p);
                break :blk p;
            } else lowerBoundI64(pt, w0[i]);
        }
        out_lo[i] = sp.start + @as(u32, @intCast(lo));
        out_hi[i] = sp.start + @as(u32, @intCast(hi));
    }
}

noinline fn probeWindowPartHashRange(
    l_pkeys: []const *ObjHeader,
    r_pkeys: []const *ObjHeader,
    p_classes: []const KeyClass,
    w0: []const i64,
    w1: []const i64,
    w_valid: []const bool,
    ht_tbl: []const HashEntry,
    ht_mask: usize,
    ht_gid: []const i32,
    spans: []const PartSpan,
    p_times: []const i64,
    include_prevailing: bool,
    start: usize,
    end: usize,
    out_lo: []u32,
    out_hi: []u32,
) void {
    var i = start;
    while (i < end) : (i += 1) {
        if ((w_valid.len != 0 and !w_valid[i]) or w0[i] > w1[i]) {
            out_lo[i] = 0;
            out_hi[i] = 0;
            continue;
        }
        const h = hashRowKeys(l_pkeys, p_classes, i);
        var slot = @as(usize, @truncate(h)) & ht_mask;
        var gid: i32 = -1;
        while (true) {
            const rep_r = ht_tbl[slot].first_row;
            if (rep_r < 0) break;
            if (ht_tbl[slot].hash == h and rowKeysEqual(l_pkeys, r_pkeys, p_classes, i, @intCast(rep_r))) {
                gid = ht_gid[slot];
                break;
            }
            slot = (slot + 1) & ht_mask;
        }
        if (gid < 0) {
            out_lo[i] = 0;
            out_hi[i] = 0;
            continue;
        }
        const sp = spans[@intCast(gid)];
        const pt = p_times[sp.start..sp.end];
        const hi = upperBoundI64(pt, w1[i]);
        const lo = if (include_prevailing) blk: {
            const p0 = upperBoundI64(pt, w0[i]);
            break :blk if (p0 > 0) p0 - 1 else 0;
        } else lowerBoundI64(pt, w0[i]);
        out_lo[i] = sp.start + @as(u32, @intCast(lo));
        out_hi[i] = sp.start + @as(u32, @intCast(hi));
    }
}

noinline fn permuteColToF64(
    arena: std.mem.Allocator,
    pool: ?*MorselPool,
    col: *const DenseHeader,
    p_rows: ?[]const i32,
    n: usize,
) KError![]const f64 {
    if (p_rows == null and col.header.dtype == .f64) return col.payloadConst(.f64)[0..n];
    const dst = try arena.alloc(f64, n);
    if (n == 0) return dst;
    const dt = col.header.dtype;
    if (p_rows) |pr| {
        if (dt == .f64 and canParallel(pool, n)) {
            const Ctx = struct { s: []const f64, pr: []const i32, d: []f64 };
            const w = struct {
                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                    for (ctx.pr[r.start..r.end], ctx.d[r.start..r.end]) |ri, *out| out.* = ctx.s[@intCast(ri)];
                }
            }.run;
            _ = pool.?.run(n, 65_536, 8, Ctx{ .s = col.payloadConst(.f64), .pr = pr, .d = dst }, w);
            return dst;
        }
        if (dt == .f64) {
            const s = col.payloadConst(.f64);
            for (pr, dst) |ri, *out| out.* = s[@intCast(ri)];
            return dst;
        }
        if (dt == .i32) {
            const s = col.payloadConst(.i32);
            for (pr, dst) |ri, *out| out.* = @floatFromInt(s[@intCast(ri)]);
            return dst;
        }
        for (pr, dst) |ri, *out| out.* = readAsF64(col, @intCast(ri));
    } else {
        for (0..n) |k| dst[k] = readAsF64(col, k);
    }
    return dst;
}

noinline fn permuteColToI64(
    arena: std.mem.Allocator,
    pool: ?*MorselPool,
    col: *const DenseHeader,
    p_rows: ?[]const i32,
    n: usize,
) KError![]const i64 {
    if (p_rows == null and col.header.dtype == .i64) return col.payloadConst(.i64)[0..n];
    const dst = try arena.alloc(i64, n);
    if (n == 0) return dst;
    const dt = col.header.dtype;
    if (p_rows) |pr| {
        if (dt == .i64 and canParallel(pool, n)) {
            const Ctx = struct { s: []const i64, pr: []const i32, d: []i64 };
            const w = struct {
                fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                    for (ctx.pr[r.start..r.end], ctx.d[r.start..r.end]) |ri, *out| out.* = ctx.s[@intCast(ri)];
                }
            }.run;
            _ = pool.?.run(n, 65_536, 8, Ctx{ .s = col.payloadConst(.i64), .pr = pr, .d = dst }, w);
            return dst;
        }
        if (dt == .i32) {
            const s = col.payloadConst(.i32);
            for (pr, dst) |ri, *out| out.* = s[@intCast(ri)];
            return dst;
        }
        for (pr, dst) |ri, *out| out.* = readKeyInt(col, @intCast(ri));
    } else {
        for (0..n) |k| dst[k] = readKeyInt(col, k);
    }
    return dst;
}

noinline fn runWindowAggI64Range(
    kind: WindowAggKind,
    p_vals: []const i64,
    p_rows: ?[]const i32,
    w_lo: []const u32,
    w_hi: []const u32,
    start: usize,
    end: usize,
    dst: []i64,
) void {
    switch (kind) {
        .sum => {
            for (start..end) |i| {
                const lo = w_lo[i];
                const hi = w_hi[i];
                var acc: i64 = 0;
                if (comptime morsel_mod.supported) {
                    if (p_rows) |pr| {
                        for (pr[lo..hi]) |ri| {
                            const x = p_vals[@intCast(ri)];
                            if (x != value_mod.int_null) acc +%= x;
                        }
                        dst[i] = acc;
                        continue;
                    }
                }
                for (p_vals[lo..hi]) |x| {
                    if (x != value_mod.int_null) acc +%= x;
                }
                dst[i] = acc;
            }
        },
        .min => {
            for (start..end) |i| {
                const lo = w_lo[i];
                const hi = w_hi[i];
                var best: i64 = std.math.maxInt(i64);
                var any = false;
                if (comptime morsel_mod.supported) {
                    if (p_rows) |pr| {
                        for (pr[lo..hi]) |ri| {
                            const x = p_vals[@intCast(ri)];
                            if (x != value_mod.int_null and (!any or x < best)) {
                                best = x;
                                any = true;
                            }
                        }
                        dst[i] = if (any) best else value_mod.int_null;
                        continue;
                    }
                }
                for (p_vals[lo..hi]) |x| {
                    if (x != value_mod.int_null and (!any or x < best)) {
                        best = x;
                        any = true;
                    }
                }
                dst[i] = if (any) best else value_mod.int_null;
            }
        },
        .max => {
            for (start..end) |i| {
                const lo = w_lo[i];
                const hi = w_hi[i];
                var best: i64 = std.math.minInt(i64);
                var any = false;
                if (comptime morsel_mod.supported) {
                    if (p_rows) |pr| {
                        for (pr[lo..hi]) |ri| {
                            const x = p_vals[@intCast(ri)];
                            if (x != value_mod.int_null and (!any or x > best)) {
                                best = x;
                                any = true;
                            }
                        }
                        dst[i] = if (any) best else value_mod.int_null;
                        continue;
                    }
                }
                for (p_vals[lo..hi]) |x| {
                    if (x != value_mod.int_null and (!any or x > best)) {
                        best = x;
                        any = true;
                    }
                }
                dst[i] = if (any) best else value_mod.int_null;
            }
        },
        else => unreachable,
    }
}

noinline fn runWindowAggF64Range(
    kind: WindowAggKind,
    p_vals: []const f64,
    p_wts: []const f64,
    p_rows: ?[]const i32,
    w_lo: []const u32,
    w_hi: []const u32,
    start: usize,
    end: usize,
    dst: []f64,
) void {
    const nan = std.math.nan(f64);
    switch (kind) {
        .sum => {
            for (start..end) |i| {
                const lo = w_lo[i];
                const hi = w_hi[i];
                var acc: f64 = 0.0;
                if (comptime morsel_mod.supported) {
                    if (p_rows) |pr| {
                        for (pr[lo..hi]) |ri| {
                            const x = p_vals[@intCast(ri)];
                            if (x == x) acc += x;
                        }
                        dst[i] = acc;
                        continue;
                    }
                }
                for (p_vals[lo..hi]) |x| {
                    if (x == x) acc += x;
                }
                dst[i] = acc;
            }
        },
        .min => {
            for (start..end) |i| {
                const lo = w_lo[i];
                const hi = w_hi[i];
                var best: f64 = std.math.inf(f64);
                var any = false;
                if (comptime morsel_mod.supported) {
                    if (p_rows) |pr| {
                        for (pr[lo..hi]) |ri| {
                            const x = p_vals[@intCast(ri)];
                            if (x == x and (!any or x < best)) {
                                best = x;
                                any = true;
                            }
                        }
                        dst[i] = if (any) best else nan;
                        continue;
                    }
                }
                for (p_vals[lo..hi]) |x| {
                    if (x == x and (!any or x < best)) {
                        best = x;
                        any = true;
                    }
                }
                dst[i] = if (any) best else nan;
            }
        },
        .max => {
            for (start..end) |i| {
                const lo = w_lo[i];
                const hi = w_hi[i];
                var best: f64 = -std.math.inf(f64);
                var any = false;
                if (comptime morsel_mod.supported) {
                    if (p_rows) |pr| {
                        for (pr[lo..hi]) |ri| {
                            const x = p_vals[@intCast(ri)];
                            if (x == x and (!any or x > best)) {
                                best = x;
                                any = true;
                            }
                        }
                        dst[i] = if (any) best else nan;
                        continue;
                    }
                }
                for (p_vals[lo..hi]) |x| {
                    if (x == x and (!any or x > best)) {
                        best = x;
                        any = true;
                    }
                }
                dst[i] = if (any) best else nan;
            }
        },
        .avg => {
            for (start..end) |i| {
                const lo = w_lo[i];
                const hi = w_hi[i];
                var acc: f64 = 0.0;
                var cnt: usize = 0;
                if (comptime morsel_mod.supported) {
                    if (p_rows) |pr| {
                        for (pr[lo..hi]) |ri| {
                            const x = p_vals[@intCast(ri)];
                            if (x == x) {
                                acc += x;
                                cnt += 1;
                            }
                        }
                        dst[i] = if (cnt > 0) acc / @as(f64, @floatFromInt(cnt)) else nan;
                        continue;
                    }
                }
                for (p_vals[lo..hi]) |x| {
                    if (x == x) {
                        acc += x;
                        cnt += 1;
                    }
                }
                dst[i] = if (cnt > 0) acc / @as(f64, @floatFromInt(cnt)) else nan;
            }
        },
        .wavg => {
            for (start..end) |i| {
                const lo = w_lo[i];
                const hi = w_hi[i];
                var num: f64 = 0.0;
                var den: f64 = 0.0;
                if (comptime morsel_mod.supported) {
                    if (p_rows) |pr| {
                        for (pr[lo..hi]) |ri| {
                            const u: usize = @intCast(ri);
                            const wt = p_wts[u];
                            const val = p_vals[u];
                            if (wt == wt and val == val) {
                                num += wt * val;
                                den += wt;
                            }
                        }
                        dst[i] = if (den != 0.0) num / den else nan;
                        continue;
                    }
                }
                for (p_wts[lo..hi], p_vals[lo..hi]) |wt, val| {
                    if (wt == wt and val == val) {
                        num += wt * val;
                        den += wt;
                    }
                }
                dst[i] = if (den != 0.0) num / den else nan;
            }
        },
        else => unreachable,
    }
}

noinline fn slicePermutedColumn(heap: *Heap, src_hdr: *const ObjHeader, lo: usize, hi: usize) KError!Value {
    const n = hi - lo;
    if (src_hdr.kind == .string_array) {
        return array_mod.sliceAxis0(heap, @constCast(src_hdr), lo, n, 1);
    }
    const src = asDense(src_hdr);
    const dt = src.header.dtype;
    if (dt == .bit) {
        const out = try heap.allocDense(.bit, n, null);
        errdefer heap.releaseHeader(&out.header);
        const dst_w = out.payloadMut(.bit);
        @memset(dst_w, 0);
        const src_w = src.payloadConst(.bit);
        for (0..n) |i| {
            if (array_mod.bitGet(src_w, lo + i)) array_mod.bitSet(dst_w, i, true);
        }
        return Value.obj(&out.header);
    }
    if (dt == .val) {
        const out = try heap.allocDense(.val, n, null);
        errdefer heap.releaseHeader(&out.header);
        const dst = out.payloadMut(.val);
        const s = src.payloadConst(.val);
        for (0..n) |i| dst[i] = heap.retain(s[lo + i]);
        return Value.obj(&out.header);
    }
    const out = try heap.allocDense(dt, n, null);
    errdefer heap.releaseHeader(&out.header);
    const elem_sz = try dt.payloadBytes(1);
    if (n > 0) {
        src.syncToHost();
        const src_p = src.rawBytesConst() + heap_mod.dense_payload_offset + lo * elem_sz;
        const dst_p = out.rawBytes() + heap_mod.dense_payload_offset;
        @memcpy(dst_p[0 .. n * elem_sz], src_p[0 .. n * elem_sz]);
    }
    return Value.obj(&out.header);
}

/// Window join: `wj[w; keys; left; (right; agg1; ...)]` (`include_prevailing=true`)
/// and `wj1[w; keys; left; (right; agg1; ...)]` (`include_prevailing=false`).
pub noinline fn evalWindowJoin(
    session: *Session,
    include_prevailing: bool,
    w_val: Value,
    key_names: []const []const u8,
    left_val: Value,
    spec_val: Value,
) KError!Value {
    if (key_names.len == 0) return error.Domain;
    const heap = &session.heap;
    var arena_state = std.heap.ArenaAllocator.init(session.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    if (!table_mod.isArray(spec_val) or spec_val.asObj().dtype != .val) return error.Type;
    const spec_d = try array_mod.ensureDense(heap, @constCast(spec_val.asObj()));
    defer heap.releaseHeader(&spec_d.header);
    const spec_items = spec_d.payloadConst(.val);
    if (spec_items.len == 0) return error.Domain;

    const left = try openTable(arena, heap, left_val);
    defer releaseTableCols(heap, left.cols);
    const right = try openTable(arena, heap, spec_items[0]);
    defer releaseTableCols(heap, right.cols);

    return evalWindowJoinInner(session, arena, include_prevailing, w_val, key_names, &left, &right, spec_items[1..]);
}

noinline fn parseWindowAggSpec(
    session: *Session,
    right: *const TableView,
    entry: Value,
    grouped: bool,
) KError!WindowAggSpec {
    const heap = &session.heap;
    if (!table_mod.isArray(entry)) return error.Type;
    const ed = try array_mod.ensureDense(heap, @constCast(entry.asObj()));
    defer heap.releaseHeader(&ed.header);

    // K tightens a list of all symbols like (`min; `bid) or (`min_bid; `min; `bid) into a `.sym` array!
    var raw_vals: [8]Value = undefined;
    const len: usize = ed.len;
    if (len < 2 or len > raw_vals.len) return error.Domain;
    if (ed.header.dtype == .sym) {
        const ss = ed.payloadConst(.sym);
        for (0..len) |i| raw_vals[i] = Value.sym(ss[i]);
    } else if (ed.header.dtype == .val) {
        const vs = ed.payloadConst(.val);
        for (0..len) |i| raw_vals[i] = vs[i];
    } else {
        return error.Type;
    }

    var out_sym: ?u32 = null;
    var fn_idx: usize = 0;
    if (len >= 3 and raw_vals[0].isSym()) {
        if (classifyAggCallable(raw_vals[1]) != null) {
            out_sym = raw_vals[0].asSym();
            fn_idx = 1;
        } else if (raw_vals[1].isSym() and classifyAggSym(session.symbols.nameOf(raw_vals[1].asSym())) != null) {
            const k0 = classifyAggSym(session.symbols.nameOf(raw_vals[0].asSym()));
            const first_is_2arg = (k0 == .wavg or k0 == .argmax or k0 == .argmin) and right.findCol(raw_vals[1].asSym()) != null;
            if (!first_is_2arg) {
                out_sym = raw_vals[0].asSym();
                fn_idx = 1;
            }
        }
    }

    const fn_val = raw_vals[fn_idx];
    const kind: WindowAggKind = if (grouped and isCountUnique(fn_val)) .count_unique else if (fn_val.isSym())
        classifyAggSym(session.symbols.nameOf(fn_val.asSym())) orelse return error.Domain
    else
        classifyAggCallable(fn_val) orelse return error.Type;

    const col_slice = raw_vals[fn_idx + 1 .. len];
    if (col_slice.len == 0 or col_slice.len > 4) return error.Domain;
    const is_two_col = (kind == .wavg or kind == .argmax or kind == .argmin);
    const inputs: usize = if (is_two_col) 2 else 1;
    // The mask follows all native operands. Never consume a value or
    // weight as a predicate, or change the arity of window callbacks.
    const masked = grouped and col_slice.len == inputs + 1 and switch (kind) {
        .count, .count_unique, .sum, .min, .max, .avg, .wavg => true,
        else => false,
    };
    if (!masked and kind != .custom and col_slice.len != inputs) return error.Arity;

    var col_indices: [4]usize = .{ 0, 0, 0, 0 };
    var last_col_sym: u32 = 0;
    for (col_slice, 0..) |cv, ci| {
        const sid: u32 = if (cv.isSym())
            cv.asSym()
        else if (table_mod.isArray(cv) and cv.asObj().dtype == .u8 and cv.asObj().kind == .dense_array) blk: {
            const sd: *const DenseHeader = @fieldParentPtr("header", cv.asObj());
            break :blk session.symbols.lookup(sd.payloadConst(.u8)) orelse return error.Domain;
        } else return error.Type;
        col_indices[ci] = right.findCol(sid) orelse return error.Domain;
        if (!masked or ci < inputs) last_col_sym = sid;
    }

    return .{
        .out_sym = out_sym orelse last_col_sym,
        .kind = kind,
        .fn_val = fn_val,
        .col_indices = col_indices,
        .n_cols = @intCast(col_slice.len - @intFromBool(masked)),
        .mask_col = if (masked) col_indices[inputs] else null,
    };
}

const WindowBounds = struct {
    w0: []i64,
    w1: []i64,
    valid: []bool,
    use_float: bool,
};

noinline fn parseWindowBounds(
    arena: std.mem.Allocator,
    heap: *Heap,
    w_val: Value,
    lt_col: *const DenseHeader,
    rt_col: *const DenseHeader,
    left_nrows: usize,
    right_nrows: usize,
) KError!WindowBounds {
    if (!table_mod.isArray(w_val)) return error.Type;
    const wd = try array_mod.ensureDense(heap, @constCast(w_val.asObj()));
    defer heap.releaseHeader(&wd.header);
    if (wd.len != 2) return error.Length;

    var use_float = lt_col.header.dtype.isFloat() or rt_col.header.dtype.isFloat();
    var is_relative = false;
    var rel_i0: i64 = 0;
    var rel_i1: i64 = 0;
    var rel_f0: f64 = 0.0;
    var rel_f1: f64 = 0.0;
    var w0_arr: ?*DenseHeader = null;
    var w1_arr: ?*DenseHeader = null;
    defer {
        if (w0_arr) |a| heap.releaseHeader(&a.header);
        if (w1_arr) |a| heap.releaseHeader(&a.header);
    }

    if (wd.header.dtype.isNumeric()) {
        is_relative = true;
        if (wd.header.dtype.isFloat()) use_float = true;
        rel_f0 = readAsF64(wd, 0);
        rel_f1 = readAsF64(wd, 1);
        if (!use_float) {
            rel_i0 = readKeyInt(wd, 0);
            rel_i1 = readKeyInt(wd, 1);
        }
    } else if (wd.header.dtype == .val) {
        const ws = wd.payloadConst(.val);
        if (table_mod.isArray(ws[0]) and table_mod.isArray(ws[1])) {
            w0_arr = try array_mod.ensureDense(heap, @constCast(ws[0].asObj()));
            w1_arr = try array_mod.ensureDense(heap, @constCast(ws[1].asObj()));
            if (w0_arr.?.len != left_nrows or w1_arr.?.len != left_nrows) return error.Length;
            if (!w0_arr.?.header.dtype.isNumeric() or !w1_arr.?.header.dtype.isNumeric()) return error.Type;
            if (w0_arr.?.header.dtype.isFloat() or w1_arr.?.header.dtype.isFloat()) use_float = true;
        } else {
            is_relative = true;
            if (ws[0].isFloat() or ws[1].isFloat()) use_float = true;
            rel_f0 = valueToF64(ws[0]) orelse return error.Type;
            rel_f1 = valueToF64(ws[1]) orelse return error.Type;
            if (!use_float) {
                rel_i0 = valueToI64(ws[0]) orelse return error.Type;
                rel_i1 = valueToI64(ws[1]) orelse return error.Type;
            }
        }
    } else {
        return error.Type;
    }

    if (left_nrows == 0 or right_nrows == 0) {
        return .{ .w0 = &.{}, .w1 = &.{}, .valid = &.{}, .use_float = use_float };
    }

    if (is_relative) {
        const w0_times = try arena.alloc(i64, left_nrows);
        const w1_times = try arena.alloc(i64, left_nrows);
        if (!use_float) {
            const l_t = try extractOrderedTimes(arena, lt_col, left_nrows, false);
            if (rel_i0 == value_mod.int_null or rel_i1 == value_mod.int_null) {
                const wv = try arena.alloc(bool, left_nrows);
                @memset(wv, false);
                return .{ .w0 = w0_times, .w1 = w1_times, .valid = wv, .use_float = false };
            }
            for (0..left_nrows) |i| {
                w0_times[i] = l_t.times[i] +| rel_i0;
                w1_times[i] = l_t.times[i] +| rel_i1;
            }
            return .{ .w0 = w0_times, .w1 = w1_times, .valid = l_t.valid, .use_float = false };
        }
        const tmp_valid = try arena.alloc(bool, left_nrows);
        var any_bad = false;
        for (0..left_nrows) |i| {
            const tf = readAsF64(lt_col, i);
            const o0 = floatToOrderedI64(tf + rel_f0);
            const o1 = floatToOrderedI64(tf + rel_f1);
            if (o0 != null and o1 != null) {
                w0_times[i] = o0.?;
                w1_times[i] = o1.?;
                tmp_valid[i] = true;
            } else {
                w0_times[i] = 0;
                w1_times[i] = -1;
                tmp_valid[i] = false;
                any_bad = true;
            }
        }
        return .{ .w0 = w0_times, .w1 = w1_times, .valid = if (any_bad) tmp_valid else &.{}, .use_float = true };
    }

    const t0 = try extractOrderedTimes(arena, w0_arr.?, left_nrows, use_float);
    const t1 = try extractOrderedTimes(arena, w1_arr.?, left_nrows, use_float);
    var w_valid: []bool = &.{};
    if (t0.valid.len != 0 or t1.valid.len != 0) {
        w_valid = try arena.alloc(bool, left_nrows);
        for (0..left_nrows) |i| {
            w_valid[i] = (t0.valid.len == 0 or t0.valid[i]) and (t1.valid.len == 0 or t1.valid[i]);
        }
    }
    return .{ .w0 = t0.times, .w1 = t1.times, .valid = w_valid, .use_float = use_float };
}

// ---------------------------------------------------------------------------
// Wide-Window O(1) Accelerators (1024-Block-Reset Prefix Sums & 32/512-Block RMQ)
// ---------------------------------------------------------------------------

const BlockPrefixF64 = struct {
    local_num: []f64,
    local_den: []f64,
    blk_num: []f64,
    blk_den: []f64,

    noinline fn build(arena: std.mem.Allocator, pool: ?*MorselPool, wts_opt: ?[]const f64, vals: []const f64) KError!BlockPrefixF64 {
        const n = vals.len;
        const nblocks = (n + 1023) >> 10;
        const lnum = try arena.alloc(f64, n);
        const lden = try arena.alloc(f64, n);
        const bnum = try arena.alloc(f64, nblocks);
        const bden = try arena.alloc(f64, nblocks);

        const worker = struct {
            fn buildRange(w_opt: ?[]const f64, v: []const f64, ln: []f64, ld: []f64, bn: []f64, bd: []f64, b_start: usize, b_end: usize) void {
                for (b_start..b_end) |b| {
                    const s = b << 10;
                    const e = @min(v.len, s + 1024);
                    var num: f64 = 0.0;
                    var den: f64 = 0.0;
                    if (w_opt) |w| {
                        for (s..e) |idx| {
                            ln[idx] = num;
                            ld[idx] = den;
                            const wt = w[idx];
                            const val = v[idx];
                            if (wt == wt and val == val) {
                                num += wt * val;
                                den += wt;
                            }
                        }
                    } else {
                        for (s..e) |idx| {
                            ln[idx] = num;
                            ld[idx] = den;
                            const val = v[idx];
                            if (val == val) {
                                num += val;
                                den += 1.0;
                            }
                        }
                    }
                    bn[b] = num;
                    bd[b] = den;
                }
            }
        };

        if (canParallel(pool, n) and nblocks >= 8) {
            const Ctx = struct { w: ?[]const f64, v: []const f64, ln: []f64, ld: []f64, bn: []f64, bd: []f64 };
            const run_w = struct {
                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                    worker.buildRange(c.w, c.v, c.ln, c.ld, c.bn, c.bd, r.start, r.end);
                }
            }.run;
            _ = pool.?.run(nblocks, 32, 8, Ctx{ .w = wts_opt, .v = vals, .ln = lnum, .ld = lden, .bn = bnum, .bd = bden }, run_w);
        } else {
            worker.buildRange(wts_opt, vals, lnum, lden, bnum, bden, 0, nblocks);
        }
        return .{ .local_num = lnum, .local_den = lden, .blk_num = bnum, .blk_den = bden };
    }

    noinline fn query(self: *const BlockPrefixF64, lo: usize, hi: usize) struct { num: f64, den: f64 } {
        if (lo >= hi) return .{ .num = 0.0, .den = 0.0 };
        const b_lo = lo >> 10;
        const b_hi = hi >> 10;
        if (b_lo == b_hi) {
            return .{
                .num = self.local_num[hi] - self.local_num[lo],
                .den = self.local_den[hi] - self.local_den[lo],
            };
        }
        var num = (self.blk_num[b_lo] - self.local_num[lo]) + (if ((hi & 1023) != 0) self.local_num[hi] else 0.0);
        var den = (self.blk_den[b_lo] - self.local_den[lo]) + (if ((hi & 1023) != 0) self.local_den[hi] else 0.0);
        for (b_lo + 1..b_hi) |b| {
            num += self.blk_num[b];
            den += self.blk_den[b];
        }
        return .{ .num = num, .den = den };
    }
};

fn BlockRmq(comptime T: type) type {
    const is_f64 = (T == f64);
    return struct {
        const Self = @This();
        blk32: []T,
        any32: []u8,
        sup512: []T,
        anysup: []u8,

        inline fn isValid(x: T) bool {
            return if (is_f64) (x == x) else (x != value_mod.int_null);
        }

        inline fn emptySentinel() T {
            return if (is_f64) std.math.nan(f64) else value_mod.int_null;
        }

        inline fn initExtreme(is_max: bool) T {
            return if (is_f64)
                (if (is_max) -std.math.inf(f64) else std.math.inf(f64))
            else
                (if (is_max) std.math.minInt(i64) else std.math.maxInt(i64));
        }

        noinline fn build(arena: std.mem.Allocator, pool: ?*MorselPool, vals: []const T, is_max: bool) KError!Self {
            const n = vals.len;
            const nb32 = (n + 31) >> 5;
            const ns512 = (n + 511) >> 9;
            const b32 = try arena.alloc(T, nb32);
            const a32 = try arena.alloc(u8, nb32);
            const s512 = try arena.alloc(T, ns512);
            const as512 = try arena.alloc(u8, ns512);

            const worker = struct {
                fn buildSuper(v: []const T, mx: bool, b_arr: []T, a_arr: []u8, s_arr: []T, as_arr: []u8, s_start: usize, s_end: usize) void {
                    const init_v = initExtreme(mx);
                    const nb_total = b_arr.len;
                    for (s_start..s_end) |sb| {
                        const b_lo = sb << 4;
                        const b_hi = @min(nb_total, b_lo + 16);
                        var s_best = init_v;
                        var s_any: u8 = 0;
                        for (b_lo..b_hi) |b| {
                            const lo = b << 5;
                            const hi = @min(v.len, lo + 32);
                            var best = init_v;
                            var any: u8 = 0;
                            for (v[lo..hi]) |x| {
                                if (isValid(x) and (any == 0 or (if (mx) x > best else x < best))) {
                                    best = x;
                                    any = 1;
                                }
                            }
                            b_arr[b] = best;
                            a_arr[b] = any;
                            if (any != 0 and (s_any == 0 or (if (mx) best > s_best else best < s_best))) {
                                s_best = best;
                                s_any = 1;
                            }
                        }
                        s_arr[sb] = s_best;
                        as_arr[sb] = s_any;
                    }
                }
            };

            if (canParallel(pool, n) and ns512 >= 8) {
                const Ctx = struct { v: []const T, mx: bool, b32: []T, a32: []u8, s512: []T, as512: []u8 };
                const run_w = struct {
                    fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                        worker.buildSuper(c.v, c.mx, c.b32, c.a32, c.s512, c.as512, r.start, r.end);
                    }
                }.run;
                _ = pool.?.run(ns512, 8, 8, Ctx{ .v = vals, .mx = is_max, .b32 = b32, .a32 = a32, .s512 = s512, .as512 = as512 }, run_w);
            } else {
                worker.buildSuper(vals, is_max, b32, a32, s512, as512, 0, ns512);
            }
            return .{ .blk32 = b32, .any32 = a32, .sup512 = s512, .anysup = as512 };
        }

        noinline fn query(self: *const Self, vals: []const T, lo: usize, hi: usize, is_max: bool) T {
            if (lo >= hi) return emptySentinel();
            var best = initExtreme(is_max);
            var any = false;
            if (hi - lo <= 64) {
                for (vals[lo..hi]) |x| {
                    if (isValid(x) and (!any or (if (is_max) x > best else x < best))) {
                        best = x;
                        any = true;
                    }
                }
                return if (any) best else emptySentinel();
            }
            const b_first = (lo + 31) >> 5;
            const b_last = hi >> 5;
            for (vals[lo .. b_first << 5]) |x| {
                if (isValid(x) and (!any or (if (is_max) x > best else x < best))) {
                    best = x;
                    any = true;
                }
            }
            const s_first = (b_first + 15) >> 4;
            const s_last = b_last >> 4;
            if (s_first <= s_last) {
                for (b_first..s_first << 4) |b| {
                    if (self.any32[b] != 0 and (!any or (if (is_max) self.blk32[b] > best else self.blk32[b] < best))) {
                        best = self.blk32[b];
                        any = true;
                    }
                }
                for (s_first..s_last) |sb| {
                    if (self.anysup[sb] != 0 and (!any or (if (is_max) self.sup512[sb] > best else self.sup512[sb] < best))) {
                        best = self.sup512[sb];
                        any = true;
                    }
                }
                for (s_last << 4..b_last) |b| {
                    if (self.any32[b] != 0 and (!any or (if (is_max) self.blk32[b] > best else self.blk32[b] < best))) {
                        best = self.blk32[b];
                        any = true;
                    }
                }
            } else {
                for (b_first..b_last) |b| {
                    if (self.any32[b] != 0 and (!any or (if (is_max) self.blk32[b] > best else self.blk32[b] < best))) {
                        best = self.blk32[b];
                        any = true;
                    }
                }
            }
            for (vals[b_last << 5 .. hi]) |x| {
                if (isValid(x) and (!any or (if (is_max) x > best else x < best))) {
                    best = x;
                    any = true;
                }
            }
            return if (any) best else emptySentinel();
        }
    };
}
const BlockRmqF64 = BlockRmq(f64);
const BlockRmqI64 = BlockRmq(i64);

noinline fn evalSingleWindowAgg(
    session: *Session,
    arena: std.mem.Allocator,
    right: *const TableView,
    agg: WindowAggSpec,
    left_nrows: usize,
    total_valid_r: usize,
    p_rows_opt: ?[]const i32,
    w_lo: []const u32,
    w_hi: []const u32,
    prefer_direct: bool,
    wide_windows: bool,
    cache_f64: []?[]const f64,
    cache_i64: []?[]const i64,
    cache_pref_f64: []?BlockPrefixF64,
) KError!Value {
    const heap = &session.heap;
    const pool = session.vm.pool;
    switch (agg.kind) {
        .count_unique => return error.Domain,
        .count => {
            const out = try heap.allocDense(.i64, left_nrows, null);
            const dst = out.payloadMut(.i64);
            for (0..left_nrows) |i| dst[i] = @intCast(w_hi[i] - w_lo[i]);
            return Value.obj(&out.header);
        },
        .first, .last => {
            const match = try arena.alloc(i32, left_nrows);
            const pick_first = (agg.kind == .first);
            if (p_rows_opt) |pr| {
                for (0..left_nrows) |i| {
                    match[i] = if (w_lo[i] < w_hi[i]) pr[if (pick_first) w_lo[i] else w_hi[i] - 1] else -1;
                }
            } else {
                for (0..left_nrows) |i| {
                    match[i] = if (w_lo[i] < w_hi[i]) @intCast(if (pick_first) w_lo[i] else w_hi[i] - 1) else -1;
                }
            }
            return gatherColumn(heap, pool, try right.column(heap, agg.col_indices[0]), match);
        },
        .sum, .min, .max, .avg, .wavg => {
            const v_ci = if (agg.kind == .wavg) agg.col_indices[1] else agg.col_indices[0];
            if (!right.cols[v_ci].dtype.isNumeric()) return error.Type;
            const v_col = asDense(try right.column(heap, v_ci));
            if ((agg.kind == .sum or agg.kind == .min or agg.kind == .max) and !v_col.header.dtype.isFloat()) {
                const use_dir = prefer_direct and v_col.header.dtype == .i64;
                const p_vals = if (use_dir) v_col.payloadConst(.i64) else cache_i64[v_ci] orelse cached: {
                    const v = try permuteColToI64(arena, pool, v_col, p_rows_opt, total_valid_r);
                    cache_i64[v_ci] = v;
                    break :cached v;
                };
                const pr_arg = if (use_dir) p_rows_opt else null;
                const out = try heap.allocDense(.i64, left_nrows, null);
                const dst = out.payloadMut(.i64);
                if (wide_windows and pr_arg == null) {
                    if (agg.kind == .sum) {
                        const pref = try arena.alloc(i64, total_valid_r + 1);
                        var acc: i64 = 0;
                        for (p_vals, 0..) |x, idx| {
                            pref[idx] = acc;
                            if (x != value_mod.int_null) acc +%= x;
                        }
                        pref[total_valid_r] = acc;
                        for (0..left_nrows) |i| dst[i] = pref[w_hi[i]] -% pref[w_lo[i]];
                        return Value.obj(&out.header);
                    }
                    const is_mx = (agg.kind == .max);
                    const rmq = try BlockRmqI64.build(arena, pool, p_vals, is_mx);
                    if (canParallel(pool, left_nrows)) {
                        const Ctx = struct { rmq: BlockRmqI64, pv: []const i64, lo: []const u32, hi: []const u32, mx: bool, d: []i64 };
                        const w = struct {
                            fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                for (r.start..r.end) |i| c.d[i] = c.rmq.query(c.pv, c.lo[i], c.hi[i], c.mx);
                            }
                        }.run;
                        _ = pool.?.run(left_nrows, 16_384, 8, Ctx{ .rmq = rmq, .pv = p_vals, .lo = w_lo, .hi = w_hi, .mx = is_mx, .d = dst }, w);
                    } else {
                        for (0..left_nrows) |i| dst[i] = rmq.query(p_vals, w_lo[i], w_hi[i], is_mx);
                    }
                    return Value.obj(&out.header);
                }
                if (canParallel(pool, left_nrows)) {
                    const Ctx = struct { k: WindowAggKind, pv: []const i64, pr: ?[]const i32, lo: []const u32, hi: []const u32, d: []i64 };
                    const w = struct {
                        fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                            runWindowAggI64Range(ctx.k, ctx.pv, ctx.pr, ctx.lo, ctx.hi, r.start, r.end, ctx.d);
                        }
                    }.run;
                    _ = pool.?.run(left_nrows, 65_536, 8, Ctx{ .k = agg.kind, .pv = p_vals, .pr = pr_arg, .lo = w_lo, .hi = w_hi, .d = dst }, w);
                } else {
                    runWindowAggI64Range(agg.kind, p_vals, pr_arg, w_lo, w_hi, 0, left_nrows, dst);
                }
                return Value.obj(&out.header);
            }

            const w_col_opt: ?*const DenseHeader = if (agg.kind == .wavg) blk: {
                const wh = try right.column(heap, agg.col_indices[0]);
                if (!wh.dtype.isNumeric()) return error.Type;
                break :blk asDense(wh);
            } else null;
            const use_dir = prefer_direct and v_col.header.dtype == .f64 and (w_col_opt == null or w_col_opt.?.header.dtype == .f64);
            const p_vals = if (use_dir) v_col.payloadConst(.f64) else cache_f64[v_ci] orelse cached: {
                const v = try permuteColToF64(arena, pool, v_col, p_rows_opt, total_valid_r);
                cache_f64[v_ci] = v;
                break :cached v;
            };
            var p_wts: []const f64 = &.{};
            if (agg.kind == .wavg) {
                const w_ci = agg.col_indices[0];
                p_wts = if (use_dir) w_col_opt.?.payloadConst(.f64) else cache_f64[w_ci] orelse cached: {
                    const v = try permuteColToF64(arena, pool, w_col_opt.?, p_rows_opt, total_valid_r);
                    cache_f64[w_ci] = v;
                    break :cached v;
                };
            }
            const pr_arg = if (use_dir) p_rows_opt else null;
            const out = try heap.allocDense(.f64, left_nrows, null);
            const dst = out.payloadMut(.f64);
            if (wide_windows and pr_arg == null) {
                switch (agg.kind) {
                    .sum, .avg, .wavg => {
                        const bp = if (agg.kind == .wavg)
                            try BlockPrefixF64.build(arena, pool, p_wts, p_vals)
                        else
                            (cache_pref_f64[v_ci] orelse built: {
                                const b = try BlockPrefixF64.build(arena, pool, null, p_vals);
                                cache_pref_f64[v_ci] = b;
                                break :built b;
                            });
                        const div_den = (agg.kind != .sum);
                        const nan = std.math.nan(f64);
                        if (canParallel(pool, left_nrows)) {
                            const Ctx = struct { bp: BlockPrefixF64, lo: []const u32, hi: []const u32, div_den: bool, d: []f64 };
                            const w = struct {
                                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                    const qnan = std.math.nan(f64);
                                    for (r.start..r.end) |i| {
                                        const q = c.bp.query(c.lo[i], c.hi[i]);
                                        c.d[i] = if (c.div_den) (if (q.den != 0.0) q.num / q.den else qnan) else q.num;
                                    }
                                }
                            }.run;
                            _ = pool.?.run(left_nrows, 16_384, 8, Ctx{ .bp = bp, .lo = w_lo, .hi = w_hi, .div_den = div_den, .d = dst }, w);
                        } else {
                            for (0..left_nrows) |i| {
                                const q = bp.query(w_lo[i], w_hi[i]);
                                dst[i] = if (div_den) (if (q.den != 0.0) q.num / q.den else nan) else q.num;
                            }
                        }
                        return Value.obj(&out.header);
                    },
                    .min, .max => {
                        const is_mx = (agg.kind == .max);
                        const rmq = try BlockRmqF64.build(arena, pool, p_vals, is_mx);
                        if (canParallel(pool, left_nrows)) {
                            const Ctx = struct { rmq: BlockRmqF64, pv: []const f64, lo: []const u32, hi: []const u32, mx: bool, d: []f64 };
                            const w = struct {
                                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                    for (r.start..r.end) |i| c.d[i] = c.rmq.query(c.pv, c.lo[i], c.hi[i], c.mx);
                                }
                            }.run;
                            _ = pool.?.run(left_nrows, 16_384, 8, Ctx{ .rmq = rmq, .pv = p_vals, .lo = w_lo, .hi = w_hi, .mx = is_mx, .d = dst }, w);
                        } else {
                            for (0..left_nrows) |i| dst[i] = rmq.query(p_vals, w_lo[i], w_hi[i], is_mx);
                        }
                        return Value.obj(&out.header);
                    },
                    else => {},
                }
            }
            if (canParallel(pool, left_nrows)) {
                const Ctx = struct { k: WindowAggKind, pv: []const f64, pw: []const f64, pr: ?[]const i32, lo: []const u32, hi: []const u32, d: []f64 };
                const w = struct {
                    fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                        runWindowAggF64Range(ctx.k, ctx.pv, ctx.pw, ctx.pr, ctx.lo, ctx.hi, r.start, r.end, ctx.d);
                    }
                }.run;
                _ = pool.?.run(left_nrows, 65_536, 8, Ctx{ .k = agg.kind, .pv = p_vals, .pw = p_wts, .pr = pr_arg, .lo = w_lo, .hi = w_hi, .d = dst }, w);
            } else {
                runWindowAggF64Range(agg.kind, p_vals, p_wts, pr_arg, w_lo, w_hi, 0, left_nrows, dst);
            }
            return Value.obj(&out.header);
        },
        .argmax, .argmin => return error.Unsupported,
        .list, .custom => {
            var perm_cols: [4]*ObjHeader = undefined;
            var perm_owned: [4]bool = .{ false, false, false, false };
            var perm_built: usize = 0;
            defer for (0..perm_built) |ci| {
                if (perm_owned[ci]) heap.releaseHeader(perm_cols[ci]);
            };
            for (0..agg.n_cols) |ci| {
                const rc = try right.column(heap, agg.col_indices[ci]);
                if (p_rows_opt) |pr| {
                    const gv = try gatherColumn(heap, pool, rc, pr);
                    perm_cols[ci] = gv.asObj();
                    perm_owned[ci] = true;
                } else {
                    perm_cols[ci] = rc;
                    perm_owned[ci] = false;
                }
                perm_built += 1;
            }
            const out = try heap.allocDense(.val, left_nrows, null);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(.val);
            @memset(dst, Value.nil());
            if (agg.kind == .list) {
                for (0..left_nrows) |i| dst[i] = try slicePermutedColumn(heap, perm_cols[0], w_lo[i], w_hi[i]);
                return Value.obj(&out.header);
            }
            var call_args: [4]Value = undefined;
            for (0..left_nrows) |i| {
                var arg_built: usize = 0;
                defer for (0..arg_built) |ci| heap.release(call_args[ci]);
                for (0..agg.n_cols) |ci| {
                    call_args[ci] = try slicePermutedColumn(heap, perm_cols[ci], w_lo[i], w_hi[i]);
                    arg_built += 1;
                }
                dst[i] = try session.vm.callValue(agg.fn_val, call_args[0..agg.n_cols]);
            }
            return table_mod.tightenList(heap, Value.obj(&out.header));
        },
    }
}

noinline fn evalWindowJoinInner(
    session: *Session,
    arena: std.mem.Allocator,
    include_prevailing: bool,
    w_val: Value,
    key_names: []const []const u8,
    left: *const TableView,
    right: *const TableView,
    raw_aggs: []const Value,
) KError!Value {
    const heap = &session.heap;
    const pool = session.vm.pool;
    if (left.nrows > std.math.maxInt(i32) or right.nrows > std.math.maxInt(i32)) return error.Unsupported;

    const klen = key_names.len;
    const plen = klen - 1;
    const key_syms = try arena.alloc(u32, klen);
    const l_pkeys = try arena.alloc(*ObjHeader, plen);
    const r_pkeys = try arena.alloc(*ObjHeader, plen);
    const p_classes = try arena.alloc(KeyClass, plen);

    for (key_names[0..plen], 0..) |kn, ki| {
        const sid = session.symbols.lookup(kn) orelse return error.Domain;
        const li = left.findCol(sid) orelse return error.Domain;
        const ri = right.findCol(sid) orelse return error.Domain;
        const lc = try classifyKeyDType(left.cols[li].dtype);
        const rc = try classifyKeyDType(right.cols[ri].dtype);
        if (lc != rc) return error.Type;
        key_syms[ki] = sid;
        l_pkeys[ki] = try left.column(heap, li);
        r_pkeys[ki] = try right.column(heap, ri);
        p_classes[ki] = lc;
    }

    const t_sid = session.symbols.lookup(key_names[plen]) orelse return error.Domain;
    const lt_col_idx = left.findCol(t_sid) orelse return error.Domain;
    const rt_col_idx = right.findCol(t_sid) orelse return error.Domain;
    key_syms[plen] = t_sid;

    if (!left.cols[lt_col_idx].dtype.isNumeric() or !right.cols[rt_col_idx].dtype.isNumeric()) return error.Type;
    const lt_col = asDense(try left.column(heap, lt_col_idx));
    const rt_col = asDense(try right.column(heap, rt_col_idx));

    const aggs = try arena.alloc(WindowAggSpec, raw_aggs.len);
    for (raw_aggs, 0..) |rv, ai| {
        aggs[ai] = try parseWindowAggSpec(session, right, rv, false);
    }

    const wb = try parseWindowBounds(arena, heap, w_val, lt_col, rt_col, left.nrows, right.nrows);

    const w_lo = try arena.alloc(u32, left.nrows);
    const w_hi = try arena.alloc(u32, left.nrows);
    var p_rows_opt: ?[]const i32 = null;
    var total_valid_r: usize = 0;

    if (left.nrows > 0 and right.nrows > 0) {
        const r_t = try extractOrderedTimes(arena, rt_col, right.nrows, wb.use_float);
        const idx = try buildPartitionedTimeIndex(arena, pool, r_pkeys, p_classes, r_t.times, r_t.valid, right.nrows);
        p_rows_opt = idx.active_rr;
        total_valid_r = idx.total_valid_r;

        if (idx.unpart) {
            if (canParallel(pool, left.nrows)) {
                const Ctx = struct { w0: []const i64, w1: []const i64, wv: []const bool, rt: []const i64, prev: bool, lo: []u32, hi: []u32 };
                const w = struct {
                    fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                        probeWindowUnpartRange(ctx.w0, ctx.w1, ctx.wv, ctx.rt, ctx.prev, r.start, r.end, ctx.lo, ctx.hi);
                    }
                }.run;
                _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .w0 = wb.w0, .w1 = wb.w1, .wv = wb.valid, .rt = idx.active_rt, .prev = include_prevailing, .lo = w_lo, .hi = w_hi }, w);
            } else {
                probeWindowUnpartRange(wb.w0, wb.w1, wb.valid, idx.active_rt, include_prevailing, 0, left.nrows, w_lo, w_hi);
            }
        } else if (idx.use_lut) {
            const lpk0 = asDense(l_pkeys[0]);
            if (canParallel(pool, left.nrows)) {
                const Ctx = struct { lc: *const DenseHeader, w0: []const i64, w1: []const i64, wv: []const bool, mv: i64, lut: []const i32, sp: []const PartSpan, pt: []const i64, prev: bool, lo: []u32, hi: []u32 };
                const w = struct {
                    fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                        probeWindowPartLutRange(ctx.lc, ctx.w0, ctx.w1, ctx.wv, ctx.mv, ctx.lut, ctx.sp, ctx.pt, ctx.prev, r.start, r.end, ctx.lo, ctx.hi);
                    }
                }.run;
                _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lc = lpk0, .w0 = wb.w0, .w1 = wb.w1, .wv = wb.valid, .mv = idx.lut_min, .lut = idx.lut, .sp = idx.spans, .pt = idx.p_times, .prev = include_prevailing, .lo = w_lo, .hi = w_hi }, w);
            } else {
                probeWindowPartLutRange(lpk0, wb.w0, wb.w1, wb.valid, idx.lut_min, idx.lut, idx.spans, idx.p_times, include_prevailing, 0, left.nrows, w_lo, w_hi);
            }
        } else {
            if (canParallel(pool, left.nrows)) {
                const Ctx = struct { lp: []const *ObjHeader, rp: []const *ObjHeader, pc: []const KeyClass, w0: []const i64, w1: []const i64, wv: []const bool, ht: []const HashEntry, hm: usize, hg: []const i32, sp: []const PartSpan, pt: []const i64, prev: bool, lo: []u32, hi: []u32 };
                const w = struct {
                    fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                        probeWindowPartHashRange(ctx.lp, ctx.rp, ctx.pc, ctx.w0, ctx.w1, ctx.wv, ctx.ht, ctx.hm, ctx.hg, ctx.sp, ctx.pt, ctx.prev, r.start, r.end, ctx.lo, ctx.hi);
                    }
                }.run;
                _ = pool.?.run(left.nrows, 65_536, 8, Ctx{ .lp = l_pkeys, .rp = r_pkeys, .pc = p_classes, .w0 = wb.w0, .w1 = wb.w1, .wv = wb.valid, .ht = idx.ht_tbl, .hm = idx.ht_mask, .hg = idx.ht_gid, .sp = idx.spans, .pt = idx.p_times, .prev = include_prevailing, .lo = w_lo, .hi = w_hi }, w);
            } else {
                probeWindowPartHashRange(l_pkeys, r_pkeys, p_classes, wb.w0, wb.w1, wb.valid, idx.ht_tbl, idx.ht_mask, idx.ht_gid, idx.spans, idx.p_times, include_prevailing, 0, left.nrows, w_lo, w_hi);
            }
        }
    } else {
        @memset(w_lo, 0);
        @memset(w_hi, 0);
    }

    var total_win_elems: usize = 0;
    for (w_lo, w_hi) |lo, hi| total_win_elems += hi - lo;
    const prefer_direct = (comptime morsel_mod.supported) and (p_rows_opt != null and total_win_elems * 2 < total_valid_r);
    const wide_windows = !prefer_direct and left.nrows >= 64 and total_valid_r >= 64 and total_win_elems >= left.nrows * 16;

    const cache_f64 = try arena.alloc(?[]const f64, right.cols.len);
    @memset(cache_f64, null);
    const cache_i64 = try arena.alloc(?[]const i64, right.cols.len);
    @memset(cache_i64, null);
    const cache_pref_f64 = try arena.alloc(?BlockPrefixF64, right.cols.len);
    @memset(cache_pref_f64, null);

    const agg_vals = try arena.alloc(Value, aggs.len);
    var built_aggs: usize = 0;
    errdefer for (agg_vals[0..built_aggs]) |v| heap.release(v);

    for (aggs, 0..) |agg, ai| {
        agg_vals[ai] = try evalSingleWindowAgg(session, arena, right, agg, left.nrows, total_valid_r, p_rows_opt, w_lo, w_hi, prefer_direct, wide_windows, cache_f64, cache_i64, cache_pref_f64);
        built_aggs += 1;
    }

    // Assemble output table: retain untouched left columns zero-copy; replace colliding non-key cols or append new cols.
    const max_cols = left.syms.len + aggs.len;
    const out_syms = try arena.alloc(u32, max_cols);
    const out_vals = try arena.alloc(Value, max_cols);
    const replaced = try arena.alloc(bool, left.syms.len);
    @memset(replaced, false);
    var out_n: usize = left.syms.len;
    for (0..left.syms.len) |li| {
        out_syms[li] = left.syms[li];
        out_vals[li] = Value.obj(left.cols[li]);
    }

    for (aggs, 0..) |agg, ai| {
        var slot: ?usize = null;
        if (left.findCol(agg.out_sym)) |li| {
            var is_k = false;
            for (key_syms) |ks| {
                if (ks == agg.out_sym) {
                    is_k = true;
                    break;
                }
            }
            if (!is_k and !replaced[li]) {
                slot = li;
                replaced[li] = true;
            }
        }
        if (slot) |li| {
            out_vals[li] = agg_vals[ai];
        } else {
            out_syms[out_n] = agg.out_sym;
            out_vals[out_n] = agg_vals[ai];
            out_n += 1;
        }
    }

    const keys_arr = try array_mod.initDense(heap, .sym, out_n);
    defer heap.release(keys_arr);
    @memcpy(@as(*DenseHeader, @fieldParentPtr("header", keys_arr.asObj())).payloadMut(.sym), out_syms[0..out_n]);

    const vals_arr = try array_mod.initDense(heap, .val, out_n);
    defer heap.release(vals_arr);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals_arr.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());
    for (0..out_n) |c| {
        if (c < left.syms.len and !replaced[c]) {
            vslots[c] = heap.retain(out_vals[c]);
        } else {
            // Transfer ownership of agg_vals[ai] into vslots[c]
            vslots[c] = out_vals[c];
        }
    }
    // Ownership of all agg_vals has been transferred to vals_arr; prevent errdefer double-release on allocTable error
    built_aggs = 0;

    const tbl = try heap.allocTable(keys_arr, vals_arr);
    return Value.obj(&tbl.header);
}

// ---------------------------------------------------------------------------
// Multi-Agg Table Group-By (`gb[keys; tbl; aggs]`) — Single-Pass GID + Parallel Aggs
// ---------------------------------------------------------------------------

noinline fn rehashGroupTable(
    arena: std.mem.Allocator,
    ht_tbl: *[]HashEntry,
    ht_gid: *[]u32,
) KError!void {
    const new_cap = ht_tbl.*.len * 2;
    const new_tbl = try arena.alloc(HashEntry, new_cap);
    const new_gid = try arena.alloc(u32, new_cap);
    for (new_tbl) |*e| e.* = .{ .hash = 0, .first_row = -1 };
    const new_mask = new_cap - 1;
    for (ht_tbl.*, ht_gid.*) |e, g| {
        if (e.first_row >= 0) {
            var ns = @as(usize, @truncate(e.hash)) & new_mask;
            while (new_tbl[ns].first_row >= 0) ns = (ns + 1) & new_mask;
            new_tbl[ns] = e;
            new_gid[ns] = g;
        }
    }
    ht_tbl.* = new_tbl;
    ht_gid.* = new_gid;
}

noinline fn insertGroupHash(
    arena: std.mem.Allocator,
    k_cols: []const *ObjHeader,
    classes: []const KeyClass,
    row: usize,
    ht_tbl: *[]HashEntry,
    ht_gid: *[]u32,
    rep_list: *std.ArrayListUnmanaged(i32),
) KError!u32 {
    if (rep_list.items.len * 2 >= ht_tbl.*.len) {
        try rehashGroupTable(arena, ht_tbl, ht_gid);
    }
    const tbl = ht_tbl.*;
    const gids = ht_gid.*;
    const mask = tbl.len - 1;
    const h = hashRowKeys(k_cols, classes, row);
    var slot = @as(usize, @truncate(h)) & mask;
    while (true) {
        const rep = tbl[slot].first_row;
        if (rep < 0) {
            const g: u32 = @intCast(rep_list.items.len);
            tbl[slot] = .{ .hash = h, .first_row = @intCast(row) };
            gids[slot] = g;
            try rep_list.append(arena, @intCast(row));
            return g;
        }
        if (tbl[slot].hash == h and rowKeysEqual(k_cols, k_cols, classes, @intCast(rep), row)) {
            return gids[slot];
        }
        slot = (slot + 1) & mask;
    }
}

noinline fn assignLutParallelOrSerial(
    arena: std.mem.Allocator,
    pool: ?*MorselPool,
    k_cols: []const *DenseHeader,
    min0: i64,
    min1: i64,
    span1: usize,
    total_span: usize,
    nrows: usize,
    mask_words: ?[]const u64,
    gids: []u32,
) KError![]i32 {
    const is_2k = (k_cols.len == 2);
    const c0 = k_cols[0];
    const c1 = if (is_2k) k_cols[1] else c0;

    if (canParallel(pool, nrows) and total_span <= 65_536) {
        const nw: usize = 8;
        const w_first = try arena.alloc(i32, nw * total_span);
        @memset(w_first, std.math.maxInt(i32));
        const Ctx = struct {
            is_2k: bool,
            c0: *const DenseHeader,
            c1: *const DenseHeader,
            m0: i64,
            m1: i64,
            s1: usize,
            ts: usize,
            mw: ?[]const u64,
            gids: []u32,
            wf: []i32,
        };
        const w = struct {
            fn run(c: Ctx, wi: usize, r: morsel_mod.Range) void {
                const mf = c.wf[wi * c.ts .. (wi + 1) * c.ts];
                if (c.mw == null and !c.is_2k and (c.c0.header.dtype == .i32 or c.c0.header.dtype == .sym)) {
                    const is_i32 = (c.c0.header.dtype == .i32);
                    const raw = keyBits32(c.c0);
                    for (r.start..r.end) |i| {
                        const kv: i64 = if (is_i32) @as(i32, @bitCast(raw[i])) else raw[i];
                        const off: usize = @intCast(kv - c.m0);
                        c.gids[i] = @intCast(off);
                        const ii: i32 = @intCast(i);
                        if (ii < mf[off]) mf[off] = ii;
                    }
                    return;
                }
                if (c.mw == null and c.is_2k and c.c0.header.dtype == .i32 and c.c1.header.dtype == .i32) {
                    const r0 = c.c0.payloadConst(.i32);
                    const r1 = c.c1.payloadConst(.i32);
                    for (r.start..r.end) |i| {
                        const off: usize = @as(usize, @intCast(@as(i64, r0[i]) - c.m0)) * c.s1 + @as(usize, @intCast(@as(i64, r1[i]) - c.m1));
                        c.gids[i] = @intCast(off);
                        const ii: i32 = @intCast(i);
                        if (ii < mf[off]) mf[off] = ii;
                    }
                    return;
                }
                const Sub = struct { c: Ctx, mf: []i32 };
                forEachActiveRow(c.mw, r.start, r.end, Sub{ .c = c, .mf = mf }, struct {
                    inline fn step(s: Sub, i: usize) void {
                        const off: usize = if (!s.c.is_2k)
                            @intCast(readKeyInt(s.c.c0, i) - s.c.m0)
                        else
                            @as(usize, @intCast(readKeyInt(s.c.c0, i) - s.c.m0)) * s.c.s1 + @as(usize, @intCast(readKeyInt(s.c.c1, i) - s.c.m1));
                        s.c.gids[i] = @intCast(off);
                        const ii: i32 = @intCast(i);
                        if (ii < s.mf[off]) s.mf[off] = ii;
                    }
                }.step);
            }
        }.run;
        const used = pool.?.run(nrows, 65_536, nw, Ctx{
            .is_2k = is_2k,
            .c0 = c0,
            .c1 = c1,
            .m0 = min0,
            .m1 = min1,
            .s1 = span1,
            .ts = total_span,
            .mw = mask_words,
            .gids = gids,
            .wf = w_first,
        }, w);

        const f0 = w_first[0..total_span];
        for (1..used) |wi| {
            const fw = w_first[wi * total_span .. (wi + 1) * total_span];
            for (0..total_span) |off| {
                if (fw[off] < f0[off]) f0[off] = fw[off];
            }
        }
        // Collect active `(first_row << 16) | off` pairs and sort ascending by `first_row` to preserve exact K first-appearance order!
        var pairs = try arena.alloc(u64, total_span);
        var ng: usize = 0;
        for (f0, 0..) |fr, off| {
            if (fr != std.math.maxInt(i32)) {
                pairs[ng] = (@as(u64, @as(u32, @intCast(fr))) << 32) | @as(u64, off);
                ng += 1;
            }
        }
        // Compact Ciura-gap Shell sort on `pairs[0..ng]` (~180 bytes of code vs ~28 KB `std.sort.pdq`!)
        {
            const gaps = [_]usize{ 16945, 7531, 3347, 1750, 701, 301, 132, 57, 23, 10, 4, 1 };
            for (gaps) |gap| {
                if (gap >= ng) continue;
                var i = gap;
                while (i < ng) : (i += 1) {
                    const tmp = pairs[i];
                    var j = i;
                    while (j >= gap and pairs[j - gap] > tmp) : (j -= gap) {
                        pairs[j] = pairs[j - gap];
                    }
                    pairs[j] = tmp;
                }
            }
        }
        const lut = try arena.alloc(u32, total_span);
        const rep_rows = try arena.alloc(i32, ng);
        for (pairs[0..ng], 0..) |p, g| {
            const fr: i32 = @intCast(p >> 32);
            const off: usize = @intCast(p & 0xffff_ffff);
            lut[off] = @intCast(g);
            rep_rows[g] = fr;
        }
        const MapCtx = struct { gids: []u32, lut: []const u32, mw: ?[]const u64 };
        const map_w = struct {
            fn run(mc: MapCtx, _: usize, r: morsel_mod.Range) void {
                if (mc.mw) |mw| {
                    forEachActiveRow(mw, r.start, r.end, mc, struct {
                        inline fn step(m: MapCtx, idx: usize) void {
                            m.gids[idx] = m.lut[m.gids[idx]];
                        }
                    }.step);
                } else {
                    for (mc.gids[r.start..r.end]) |*slot| slot.* = mc.lut[slot.*];
                }
            }
        }.run;
        _ = pool.?.run(nrows, 131_072, nw, MapCtx{ .gids = gids, .lut = lut, .mw = mask_words }, map_w);
        return rep_rows;
    }

    const lut = try arena.alloc(i32, total_span);
    @memset(lut, -1);
    const rep_buf = try arena.alloc(i32, total_span);
    var ng: usize = 0;
    const SerCtx = struct {
        is_2k: bool,
        c0: *const DenseHeader,
        c1: *const DenseHeader,
        min0: i64,
        min1: i64,
        span1: usize,
        lut: []i32,
        rep_buf: []i32,
        ng: *usize,
        gids: []u32,
    };
    forEachActiveRow(mask_words, 0, nrows, SerCtx{
        .is_2k = is_2k,
        .c0 = c0,
        .c1 = c1,
        .min0 = min0,
        .min1 = min1,
        .span1 = span1,
        .lut = lut,
        .rep_buf = rep_buf,
        .ng = &ng,
        .gids = gids,
    }, struct {
        inline fn step(sc: SerCtx, i: usize) void {
            const off: usize = if (!sc.is_2k)
                @intCast(readKeyInt(sc.c0, i) - sc.min0)
            else
                @as(usize, @intCast(readKeyInt(sc.c0, i) - sc.min0)) * sc.span1 + @as(usize, @intCast(readKeyInt(sc.c1, i) - sc.min1));
            var g = sc.lut[off];
            if (g < 0) {
                g = @intCast(sc.ng.*);
                sc.lut[off] = g;
                sc.rep_buf[sc.ng.*] = @intCast(i);
                sc.ng.* += 1;
            }
            sc.gids[i] = @intCast(g);
        }
    }.step);
    return rep_buf[0..ng];
}

noinline fn assignGroupIds(
    arena: std.mem.Allocator,
    pool: ?*MorselPool,
    k_cols: []const *ObjHeader,
    classes: []const KeyClass,
    nrows: usize,
    mask_words: ?[]const u64,
) KError!struct {
    gids: []u32,
    rep_rows: []i32,
} {
    const gids = try arena.alloc(u32, nrows);
    var rep_list: std.ArrayListUnmanaged(i32) = .empty;
    if (nrows == 0) return .{ .gids = gids, .rep_rows = &.{} };

    // Global ungrouped aggregation (`keys = ()`)
    if (k_cols.len == 0) {
        @memset(gids, 0);
        var first_r: i32 = 0;
        if (mask_words) |mw| {
            var it = BitRowIter.init(mw, 0, nrows);
            if (it.next()) |r0| first_r = @intCast(r0) else return .{ .gids = gids, .rep_rows = &.{} };
        }
        try rep_list.append(arena, first_r);
        return .{ .gids = gids, .rep_rows = rep_list.items };
    }

    // Symbols from other columns can interleave with a compact key set.
    // Allow two slots per input row for symbols, still capped at 1M slots.
    if (k_cols.len == 1 and (classes[0] == .int_like or classes[0] == .sym)) {
        const kd0 = @constCast(asDense(k_cols[0]));
        const limit = std.math.clamp(if (classes[0] == .sym) nrows *| 2 else nrows, 65_536, 1 << 20);
        if (singleIntKeySpanMasked(kd0, nrows, limit, mask_words)) |sp| {
            const kd_arr = [_]*DenseHeader{kd0};
            const reps = try assignLutParallelOrSerial(arena, pool, &kd_arr, sp.min_v, 0, 1, sp.span, nrows, mask_words, gids);
            return .{ .gids = gids, .rep_rows = reps };
        }
    }

    // Fast Path 1b: 2-column integer/sym key fitting in 2D direct LUT (`span0 * span1 <= 65_536`, parallelized!)
    // OR 64-bit inline packed-key hash table (zero `readKeyInt`/`rowKeysEqual` overhead!)
    if (k_cols.len == 2 and (classes[0] == .int_like or classes[0] == .sym) and (classes[1] == .int_like or classes[1] == .sym)) {
        const kd0 = @constCast(asDense(k_cols[0]));
        const kd1 = @constCast(asDense(k_cols[1]));
        if (singleIntKeySpanMasked(kd0, nrows, 65_536, mask_words)) |sp0| {
            if (singleIntKeySpanMasked(kd1, nrows, 65_536 / @max(sp0.span, 1), mask_words)) |sp1| {
                const prod = sp0.span *| sp1.span;
                if (prod > 0 and prod <= 65_536) {
                    const kd_arr = [_]*DenseHeader{ kd0, kd1 };
                    const reps = try assignLutParallelOrSerial(arena, pool, &kd_arr, sp0.min_v, sp1.min_v, sp1.span, prod, nrows, mask_words, gids);
                    return .{ .gids = gids, .rep_rows = reps };
                }
            }
        }
        if (canPack32Key(kd0) and canPack32Key(kd1)) {
            var p_cap: usize = 64;
            const est = @min(nrows * 2, 1 << 20);
            while (p_cap < est) p_cap <<= 1;
            var ptbl = try arena.alloc(PackedKeyEntry, p_cap);
            for (ptbl) |*e| e.* = .{ .key = 0, .val = -1 };
            const both_32 = (kd0.header.dtype == .i32 or kd0.header.dtype == .sym) and
                (kd1.header.dtype == .i32 or kd1.header.dtype == .sym);
            const s0: []const u32 = if (both_32) keyBits32(kd0) else &[_]u32{};
            const s1: []const u32 = if (both_32) keyBits32(kd1) else &[_]u32{};
            var it = if (mask_words) |mw| BitRowIter.init(mw, 0, nrows) else undefined;
            var plain_i: usize = 0;
            while (if (mask_words != null) it.next() else if (plain_i < nrows) blk: {
                const cur = plain_i;
                plain_i += 1;
                break :blk cur;
            } else null) |i| {
                if (rep_list.items.len * 2 >= ptbl.len) {
                    const new_cap = ptbl.len * 2;
                    const new_tbl = try arena.alloc(PackedKeyEntry, new_cap);
                    for (new_tbl) |*e| e.* = .{ .key = 0, .val = -1 };
                    const nmask = new_cap - 1;
                    for (ptbl) |e| {
                        if (e.val >= 0) {
                            var ns = @as(usize, @truncate(hashU64(e.key))) & nmask;
                            while (new_tbl[ns].val >= 0) ns = (ns + 1) & nmask;
                            new_tbl[ns] = e;
                        }
                    }
                    ptbl = new_tbl;
                }
                const pk: u64 = if (both_32) ((@as(u64, s0[i]) << 32) | @as(u64, s1[i])) else pack2KeysAt(kd0, kd1, i);
                const mask = ptbl.len - 1;
                var slot = @as(usize, @truncate(hashU64(pk))) & mask;
                while (true) {
                    const e = ptbl[slot];
                    if (e.val < 0) {
                        const g: i32 = @intCast(rep_list.items.len);
                        ptbl[slot] = .{ .key = pk, .val = g };
                        try rep_list.append(arena, @intCast(i));
                        gids[i] = @intCast(g);
                        break;
                    }
                    if (e.key == pk) {
                        gids[i] = @intCast(e.val);
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            return .{ .gids = gids, .rep_rows = rep_list.items };
        }
    }

    var cap: usize = 64;
    const init_est = @min(nrows * 2, 1 << 20);
    while (cap < init_est) cap <<= 1;
    var ht_tbl = try arena.alloc(HashEntry, cap);
    var ht_gid = try arena.alloc(u32, cap);
    for (ht_tbl) |*e| e.* = .{ .hash = 0, .first_row = -1 };

    // Fast Path 2a: single `StringArray` key with adjacent-run bypass & direct flat hash probe
    if (k_cols.len == 1 and k_cols[0].kind == .string_array) {
        const sa = asStringArray(k_cols[0]);
        var prev_s: []const u8 = &.{};
        var have_prev = false;
        var prev_gid: u32 = 0;
        var it = if (mask_words) |mw| BitRowIter.init(mw, 0, nrows) else undefined;
        var plain_i: usize = 0;
        while (if (mask_words != null) it.next() else if (plain_i < nrows) blk: {
            const cur = plain_i;
            plain_i += 1;
            break :blk cur;
        } else null) |i| {
            const s = sa.sliceAt(i);
            if (have_prev and std.mem.eql(u8, s, prev_s)) {
                gids[i] = prev_gid;
                continue;
            }
            if (rep_list.items.len * 2 >= ht_tbl.len) {
                try rehashGroupTable(arena, &ht_tbl, &ht_gid);
            }
            const h = hashU64(0x9e3779b97f4a7c15 ^ (hashBytes(s) +% 0x9e3779b97f4a7c15));
            const mask = ht_tbl.len - 1;
            var slot = @as(usize, @truncate(h)) & mask;
            var g: u32 = 0;
            while (true) {
                const rep = ht_tbl[slot].first_row;
                if (rep < 0) {
                    g = @intCast(rep_list.items.len);
                    ht_tbl[slot] = .{ .hash = h, .first_row = @intCast(i) };
                    ht_gid[slot] = g;
                    try rep_list.append(arena, @intCast(i));
                    break;
                }
                if (ht_tbl[slot].hash == h and std.mem.eql(u8, sa.sliceAt(@intCast(rep)), s)) {
                    g = ht_gid[slot];
                    break;
                }
                slot = (slot + 1) & mask;
            }
            gids[i] = g;
            prev_s = s;
            prev_gid = g;
            have_prev = true;
        }
        return .{ .gids = gids, .rep_rows = rep_list.items };
    }

    // Fast Path 2b: single boxed UTF-8 string key with L1 pointer-identity cache (native)
    if (comptime morsel_mod.supported) {
        if (k_cols.len == 1 and classes[0] == .str_val and k_cols[0].kind == .dense_array) {
            var cache_raw: [512]u64 = undefined;
            @memset(&cache_raw, 0);
            var cache_gid: [512]u32 = undefined;
            var prev_raw: u64 = 0;
            var prev_gid: u32 = 0;
            const str_items = asDense(k_cols[0]).payloadConst(.val)[0..nrows];
            var it = if (mask_words) |mw| BitRowIter.init(mw, 0, nrows) else undefined;
            var plain_i: usize = 0;
            while (if (mask_words != null) it.next() else if (plain_i < nrows) blk: {
                const cur = plain_i;
                plain_i += 1;
                break :blk cur;
            } else null) |i| {
                const raw = str_items[i].raw;
                if (raw == prev_raw) {
                    gids[i] = prev_gid;
                    continue;
                }
                const cs = @as(usize, @truncate((raw >> 5) ^ (raw >> 14))) & 511;
                if (cache_raw[cs] == raw) {
                    const g = cache_gid[cs];
                    gids[i] = g;
                    prev_raw = raw;
                    prev_gid = g;
                    continue;
                }
                const g = try insertGroupHash(arena, k_cols, classes, i, &ht_tbl, &ht_gid, &rep_list);
                gids[i] = g;
                cache_raw[cs] = raw;
                cache_gid[cs] = g;
                prev_raw = raw;
                prev_gid = g;
            }
            return .{ .gids = gids, .rep_rows = rep_list.items };
        }
    }

    // General Path 3: flat open-addressing hash table (multi-key, wide int, float, Wasm string)
    if (mask_words) |mw| {
        var it = BitRowIter.init(mw, 0, nrows);
        while (it.next()) |i| {
            gids[i] = try insertGroupHash(arena, k_cols, classes, i, &ht_tbl, &ht_gid, &rep_list);
        }
    } else {
        for (0..nrows) |i| {
            gids[i] = try insertGroupHash(arena, k_cols, classes, i, &ht_tbl, &ht_gid, &rep_list);
        }
    }
    return .{ .gids = gids, .rep_rows = rep_list.items };
}

noinline fn gbArgExtremeRange(
    col: *const DenseHeader,
    gs: []const u32,
    mw: ?[]const u64,
    is_mx: bool,
    start: usize,
    end: usize,
    bv: []f64,
    br: []i32,
) void {
    const is_f64 = (col.header.dtype == .f64);
    const f64s = if (is_f64) col.payloadConst(.f64) else &[_]f64{};
    if (mw == null) {
        for (start..end) |i| {
            const x = if (is_f64) f64s[i] else readAsF64(col, i);
            if (x != x) continue;
            const g = gs[i];
            const cur_r = br[g];
            if (cur_r < 0 or (if (is_mx) (x > bv[g]) else (x < bv[g]))) {
                bv[g] = x;
                br[g] = @intCast(i);
            }
        }
        return;
    }
    const Ctx = struct { col: *const DenseHeader, is_f64: bool, f64s: []const f64, gs: []const u32, is_mx: bool, bv: []f64, br: []i32 };
    forEachActiveRow(mw, start, end, Ctx{ .col = col, .is_f64 = is_f64, .f64s = f64s, .gs = gs, .is_mx = is_mx, .bv = bv, .br = br }, struct {
        inline fn step(c: Ctx, i: usize) void {
            const x = if (c.is_f64) c.f64s[i] else readAsF64(c.col, i);
            if (x != x) return;
            const g = c.gs[i];
            const cur_r = c.br[g];
            if (cur_r < 0 or (if (c.is_mx) (x > c.bv[g]) else (x < c.bv[g]))) {
                c.bv[g] = x;
                c.br[g] = @intCast(i);
            }
        }
    }.step);
}

noinline fn gbArgExtremeRows(
    arena: std.mem.Allocator,
    pool: ?*MorselPool,
    ord_col: *const DenseHeader,
    gids: []const u32,
    mask_words: ?[]const u64,
    ng: usize,
    is_max: bool,
) KError![]i32 {
    const nrows = gids.len;
    const best_rows = try arena.alloc(i32, ng);
    @memset(best_rows, -1);
    if (nrows == 0 or ng == 0) return best_rows;

    const use_par = canParallel(pool, nrows) and ng <= 65_536;
    const nw: usize = if (comptime morsel_mod.supported) (if (use_par) (if (ng <= 8192) 8 else 4) else 1) else 1;
    const w_val = try arena.alloc(f64, nw * ng);
    const init_v: f64 = if (is_max) -std.math.inf(f64) else std.math.inf(f64);
    @memset(w_val, init_v);

    if (comptime morsel_mod.supported) {
        if (use_par) {
            const w_row = try arena.alloc(i32, nw * ng);
            @memset(w_row, -1);
            const Ctx = struct { col: *const DenseHeader, gs: []const u32, mw: ?[]const u64, ng: usize, mx: bool, wv: []f64, wr: []i32 };
            const w = struct {
                fn run(ctx: Ctx, wi: usize, r: morsel_mod.Range) void {
                    const off = wi * ctx.ng;
                    gbArgExtremeRange(ctx.col, ctx.gs, ctx.mw, ctx.mx, r.start, r.end, ctx.wv[off .. off + ctx.ng], ctx.wr[off .. off + ctx.ng]);
                }
            }.run;
            const used = pool.?.run(nrows, 65_536, nw, Ctx{ .col = ord_col, .gs = gids, .mw = mask_words, .ng = ng, .mx = is_max, .wv = w_val, .wr = w_row }, w);
            for (0..ng) |g| {
                var bv = init_v;
                var br: i32 = -1;
                for (0..used) |wi| {
                    const wr = w_row[wi * ng + g];
                    if (wr < 0) continue;
                    const wv = w_val[wi * ng + g];
                    if (br < 0 or (if (is_max) (wv > bv) else (wv < bv)) or (wv == bv and wr < br)) {
                        bv = wv;
                        br = wr;
                    }
                }
                best_rows[g] = br;
            }
            return best_rows;
        }
    }
    gbArgExtremeRange(ord_col, gids, mask_words, is_max, 0, nrows, w_val[0..ng], best_rows);
    return best_rows;
}

noinline fn gbWorkI64Range(
    k: WindowAggKind,
    c: *const DenseHeader,
    gs: []const u32,
    mw: ?[]const u64,
    s: usize,
    e: usize,
    acc: []i64,
    any: []u8,
) void {
    if (mw == null) {
        if (c.header.dtype == .i64) {
            const vs = c.payloadConst(.i64);
            if (k == .sum) {
                for (s..e) |i| {
                    const x = vs[i];
                    if (x != value_mod.int_null) acc[gs[i]] +%= x;
                }
            } else {
                for (s..e) |i| {
                    const x = vs[i];
                    if (x == value_mod.int_null) continue;
                    const g = gs[i];
                    if (any[g] == 0 or (if (k == .min) (x < acc[g]) else (x > acc[g]))) {
                        acc[g] = x;
                        any[g] = 1;
                    }
                }
            }
            return;
        }
        if (c.header.dtype == .i32) {
            const vs = c.payloadConst(.i32);
            if (k == .sum) {
                for (s..e) |i| acc[gs[i]] +%= vs[i];
            } else {
                for (s..e) |i| {
                    const x: i64 = vs[i];
                    const g = gs[i];
                    if (any[g] == 0 or (if (k == .min) (x < acc[g]) else (x > acc[g]))) {
                        acc[g] = x;
                        any[g] = 1;
                    }
                }
            }
            return;
        }
        for (s..e) |i| {
            const x = readKeyInt(c, i);
            if (x == value_mod.int_null) continue;
            const g = gs[i];
            if (k == .sum) {
                acc[g] +%= x;
            } else if (any[g] == 0 or (if (k == .min) (x < acc[g]) else (x > acc[g]))) {
                acc[g] = x;
                any[g] = 1;
            }
        }
        return;
    }
    if (c.header.dtype == .i32 and k == .sum) {
        const Ctx32 = struct { vs: []const i32, gs: []const u32, acc: []i64 };
        forEachActiveRow(mw, s, e, Ctx32{ .vs = c.payloadConst(.i32), .gs = gs, .acc = acc }, struct {
            inline fn step(ctx: Ctx32, i: usize) void {
                ctx.acc[ctx.gs[i]] +%= ctx.vs[i];
            }
        }.step);
        return;
    }
    const Ctx = struct { k: WindowAggKind, c: *const DenseHeader, gs: []const u32, acc: []i64, any: []u8 };
    forEachActiveRow(mw, s, e, Ctx{ .k = k, .c = c, .gs = gs, .acc = acc, .any = any }, struct {
        inline fn step(ctx: Ctx, i: usize) void {
            const x = readKeyInt(ctx.c, i);
            if (x == value_mod.int_null) return;
            const g = ctx.gs[i];
            if (ctx.k == .sum) {
                ctx.acc[g] +%= x;
            } else if (ctx.any[g] == 0 or (if (ctx.k == .min) (x < ctx.acc[g]) else (x > ctx.acc[g]))) {
                ctx.acc[g] = x;
                ctx.any[g] = 1;
            }
        }
    }.step);
}

noinline fn gbWorkF64Range(
    k: WindowAggKind,
    vc: *const DenseHeader,
    wc: ?*const DenseHeader,
    gs: []const u32,
    mw: ?[]const u64,
    s: usize,
    e: usize,
    a: []f64,
    b: []f64,
) void {
    if (mw == null and vc.header.dtype == .f64 and k != .wavg) {
        const vs = vc.payloadConst(.f64);
        for (s..e) |i| {
            const x = vs[i];
            if (x != x) continue;
            const g = gs[i];
            switch (k) {
                .sum => a[g] += x,
                .avg => {
                    a[g] += x;
                    b[g] += 1.0;
                },
                .min, .max => if (b[g] == 0.0 or (if (k == .min) (x < a[g]) else (x > a[g]))) {
                    a[g] = x;
                    b[g] = 1.0;
                },
                else => unreachable,
            }
        }
        return;
    }
    if (mw != null and vc.header.dtype == .f64 and k != .wavg) {
        const CtxF = struct { k: WindowAggKind, vs: []const f64, gs: []const u32, a: []f64, b: []f64 };
        forEachActiveRow(mw, s, e, CtxF{ .k = k, .vs = vc.payloadConst(.f64), .gs = gs, .a = a, .b = b }, struct {
            inline fn step(ctx: CtxF, i: usize) void {
                const x = ctx.vs[i];
                if (x != x) return;
                const g = ctx.gs[i];
                switch (ctx.k) {
                    .sum => ctx.a[g] += x,
                    .avg => {
                        ctx.a[g] += x;
                        ctx.b[g] += 1.0;
                    },
                    .min, .max => if (ctx.b[g] == 0.0 or (if (ctx.k == .min) (x < ctx.a[g]) else (x > ctx.a[g]))) {
                        ctx.a[g] = x;
                        ctx.b[g] = 1.0;
                    },
                    else => unreachable,
                }
            }
        }.step);
        return;
    }
    const Ctx = struct { k: WindowAggKind, vc: *const DenseHeader, wc: ?*const DenseHeader, gs: []const u32, a: []f64, b: []f64 };
    forEachActiveRow(mw, s, e, Ctx{ .k = k, .vc = vc, .wc = wc, .gs = gs, .a = a, .b = b }, struct {
        inline fn step(ctx: Ctx, i: usize) void {
            const x = readAsF64(ctx.vc, i);
            if (x != x) return;
            const g = ctx.gs[i];
            if (ctx.k == .wavg) {
                const wt = readAsF64(ctx.wc.?, i);
                if (wt == wt) {
                    ctx.a[g] += wt * x;
                    ctx.b[g] += wt;
                }
            } else if (ctx.k == .sum) {
                ctx.a[g] += x;
            } else if (ctx.k == .avg) {
                ctx.a[g] += x;
                ctx.b[g] += 1.0;
            } else if (ctx.b[g] == 0.0 or (if (ctx.k == .min) (x < ctx.a[g]) else (x > ctx.a[g]))) {
                ctx.a[g] = x;
                ctx.b[g] = 1.0;
            }
        }
    }.step);
}

noinline fn gbMergeI64(k: WindowAggKind, ng: usize, used: usize, w_acc: []i64, w_any: []u8, dst: []i64) void {
    const a0 = w_acc[0..ng];
    const f0 = w_any[0..ng];
    for (1..used) |wi| {
        const aw = w_acc[wi * ng .. (wi + 1) * ng];
        const fw = w_any[wi * ng .. (wi + 1) * ng];
        for (0..ng) |g| {
            if (k == .sum) {
                a0[g] +%= aw[g];
            } else if (fw[g] != 0 and (f0[g] == 0 or (if (k == .min) (aw[g] < a0[g]) else (aw[g] > a0[g])))) {
                a0[g] = aw[g];
                f0[g] = 1;
            }
        }
    }
    if (k == .sum) {
        @memcpy(dst, a0);
    } else {
        for (0..ng) |g| dst[g] = if (f0[g] != 0) a0[g] else value_mod.int_null;
    }
}

noinline fn gbMergeF64(k: WindowAggKind, ng: usize, used: usize, w_a: []f64, w_b: []f64, dst: []f64) void {
    const a0 = w_a[0..ng];
    const b0 = w_b[0..ng];
    for (1..used) |wi| {
        const aw = w_a[wi * ng .. (wi + 1) * ng];
        const bw = w_b[wi * ng .. (wi + 1) * ng];
        for (0..ng) |g| {
            if (k == .min or k == .max) {
                if (bw[g] != 0.0 and (b0[g] == 0.0 or (if (k == .min) (aw[g] < a0[g]) else (aw[g] > a0[g])))) {
                    a0[g] = aw[g];
                    b0[g] = 1.0;
                }
            } else {
                a0[g] += aw[g];
                b0[g] += bw[g];
            }
        }
    }
    const nan = std.math.nan(f64);
    for (0..ng) |g| {
        dst[g] = switch (k) {
            .sum => a0[g],
            .min, .max => if (b0[g] != 0.0) a0[g] else nan,
            .avg, .wavg => if (b0[g] != 0.0) a0[g] / b0[g] else nan,
            else => unreachable,
        };
    }
}

/// Single-pass L1-morsel-fused multi-agg `gb` for `ng <= 4096` and `aggs.len >= 2`:
/// scans `gids` ONCE across `MorselPool` instead of launching `A` separate pool scans!
noinline fn tryEvalFusedMultiGroupAgg(
    session: *Session,
    arena: std.mem.Allocator,
    tbl: *const TableView,
    aggs: []const WindowAggSpec,
    gids: []const u32,
    mask_words: ?[]const u64,
    ng: usize,
    out_slots: []Value,
) KError!bool {
    const nrows = gids.len;
    if (ng == 0 or ng > 4096 or nrows < 4096 or aggs.len < 2 or aggs.len > 16) return false;
    for (aggs) |agg| {
        if (agg.mask_col != null) return false;
        switch (agg.kind) {
            .count => {},
            .sum, .min, .max, .avg => {
                if (!tbl.cols[agg.col_indices[0]].dtype.isNumeric()) return false;
            },
            .wavg => {
                if (!tbl.cols[agg.col_indices[0]].dtype.isNumeric() or !tbl.cols[agg.col_indices[1]].dtype.isNumeric()) return false;
            },
            else => return false,
        }
    }

    const heap = &session.heap;
    const pool = session.vm.pool;
    const use_par = canParallel(pool, nrows);
    const nw: usize = if (comptime morsel_mod.supported) (if (use_par) 8 else 1) else 1;
    const na = aggs.len;

    const is_i64_agg = try arena.alloc(bool, na);
    const w_cnt = try arena.alloc(u32, nw * ng);
    @memset(w_cnt, 0);
    const w_ia = try arena.alloc(i64, na * nw * ng);
    const w_if = try arena.alloc(u8, na * nw * ng);
    const w_fa = try arena.alloc(f64, na * nw * ng);
    const w_fb = try arena.alloc(f64, na * nw * ng);

    var need_count = false;
    for (aggs, 0..) |agg, ai| {
        if (agg.kind == .count) {
            need_count = true;
            is_i64_agg[ai] = true;
            continue;
        }
        const v_ci = if (agg.kind == .wavg) agg.col_indices[1] else agg.col_indices[0];
        const v_col = tbl.cols[v_ci];
        const int_mode = (agg.kind == .sum or agg.kind == .min or agg.kind == .max) and !v_col.dtype.isFloat();
        is_i64_agg[ai] = int_mode;
        const base = ai * nw * ng;
        if (int_mode) {
            const init_i: i64 = switch (agg.kind) {
                .sum => 0,
                .min => std.math.maxInt(i64),
                .max => std.math.minInt(i64),
                else => unreachable,
            };
            @memset(w_ia[base .. base + nw * ng], init_i);
            @memset(w_if[base .. base + nw * ng], 0);
        } else {
            const init_f: f64 = switch (agg.kind) {
                .min => std.math.inf(f64),
                .max => -std.math.inf(f64),
                else => 0.0,
            };
            @memset(w_fa[base .. base + nw * ng], init_f);
            @memset(w_fb[base .. base + nw * ng], 0.0);
        }
    }

    const FusedCtx = struct {
        tbl: *const TableView,
        aggs: []const WindowAggSpec,
        is_i64: []const bool,
        gids: []const u32,
        mw: ?[]const u64,
        ng: usize,
        nw: usize,
        need_count: bool,
        w_cnt: []u32,
        w_ia: []i64,
        w_if: []u8,
        w_fa: []f64,
        w_fb: []f64,

        fn runRange(self: @This(), wi: usize, start: usize, end: usize) void {
            const tile: usize = 512;
            var pos = start;
            while (pos < end) : (pos += tile) {
                const te = @min(end, pos + tile);
                if (self.need_count) {
                    const my_c = self.w_cnt[wi * self.ng .. (wi + 1) * self.ng];
                    if (self.mw) |mw| {
                        const CntCtx = struct { gs: []const u32, my_c: []u32 };
                        forEachActiveRow(mw, pos, te, CntCtx{ .gs = self.gids, .my_c = my_c }, struct {
                            inline fn step(cc: CntCtx, r: usize) void {
                                cc.my_c[cc.gs[r]] += 1;
                            }
                        }.step);
                    } else {
                        for (self.gids[pos..te]) |g| my_c[g] += 1;
                    }
                }
                for (self.aggs, 0..) |agg, ai| {
                    if (agg.kind == .count) continue;
                    const off = (ai * self.nw + wi) * self.ng;
                    if (self.is_i64[ai]) {
                        gbWorkI64Range(agg.kind, asDense(self.tbl.cols[agg.col_indices[0]]), self.gids, self.mw, pos, te, self.w_ia[off .. off + self.ng], self.w_if[off .. off + self.ng]);
                    } else {
                        const v_ci = if (agg.kind == .wavg) agg.col_indices[1] else agg.col_indices[0];
                        const wc_opt = if (agg.kind == .wavg) asDense(self.tbl.cols[agg.col_indices[0]]) else null;
                        gbWorkF64Range(agg.kind, asDense(self.tbl.cols[v_ci]), wc_opt, self.gids, self.mw, pos, te, self.w_fa[off .. off + self.ng], self.w_fb[off .. off + self.ng]);
                    }
                }
            }
        }
    };

    const fctx = FusedCtx{
        .tbl = tbl,
        .aggs = aggs,
        .is_i64 = is_i64_agg,
        .gids = gids,
        .mw = mask_words,
        .ng = ng,
        .nw = nw,
        .need_count = need_count,
        .w_cnt = w_cnt,
        .w_ia = w_ia,
        .w_if = w_if,
        .w_fa = w_fa,
        .w_fb = w_fb,
    };

    const used: usize = if (comptime morsel_mod.supported) blk: {
        if (use_par) {
            const w = struct {
                fn run(c: FusedCtx, wi: usize, r: morsel_mod.Range) void {
                    c.runRange(wi, r.start, r.end);
                }
            }.run;
            break :blk pool.?.run(nrows, 65_536, nw, fctx, w);
        }
        fctx.runRange(0, 0, nrows);
        break :blk 1;
    } else blk: {
        fctx.runRange(0, 0, nrows);
        break :blk 1;
    };

    for (aggs, 0..) |agg, ai| {
        if (agg.kind == .count) {
            const out = try heap.allocDense(.i64, ng, null);
            const dst = out.payloadMut(.i64);
            @memset(dst, 0);
            for (0..used) |wi| {
                const my = w_cnt[wi * ng .. (wi + 1) * ng];
                for (0..ng) |g| dst[g] += my[g];
            }
            out_slots[ai] = Value.obj(&out.header);
        } else if (is_i64_agg[ai]) {
            const out = try heap.allocDense(.i64, ng, null);
            const base = ai * nw * ng;
            gbMergeI64(agg.kind, ng, used, w_ia[base .. base + nw * ng], w_if[base .. base + nw * ng], out.payloadMut(.i64));
            out_slots[ai] = Value.obj(&out.header);
        } else {
            const out = try heap.allocDense(.f64, ng, null);
            const base = ai * nw * ng;
            gbMergeF64(agg.kind, ng, used, w_fa[base .. base + nw * ng], w_fb[base .. base + nw * ng], out.payloadMut(.f64));
            out_slots[ai] = Value.obj(&out.header);
        }
    }
    return true;
}

// Count unique (group, value) pairs using the same equality as grouping.
// Store only representative row offsets. The source outlives this call.
fn distinctCounts(session: *Session, col: *ObjHeader, gids: []const u32, mask: ?[]const u64, ng: usize) KError!Value {
    const cols = [_]*ObjHeader{col};
    const classes = [_]KeyClass{try classifyKeyDType(col.dtype)};
    const active = if (mask) |bits| kernels.popcountBits(bits, gids.len) else gids.len;
    if (gids.len > std.math.maxInt(u32)) return error.Length;
    const capacity = std.math.ceilPowerOfTwo(usize, active +| (active / 2) +| 1) catch return error.OutOfMemory;
    const slots = try session.allocator.alloc(u32, capacity);
    defer session.allocator.free(slots);
    @memset(slots, 0);
    const out = try session.heap.allocDense(.i64, ng, null);
    const dst = out.payloadMut(.i64);
    @memset(dst, 0);
    var it = if (mask) |bits| BitRowIter.init(bits, 0, gids.len) else undefined;
    var plain: usize = 0;
    while (if (mask != null) it.next() else if (plain < gids.len) blk: {
        const row = plain;
        plain += 1;
        break :blk row;
    } else null) |row| {
        const g = gids[row];
        const hash = hashU64(hashRowKeys(&cols, &classes, row) ^ g);
        var pos = @as(usize, @truncate(hash)) & (capacity - 1);
        while (slots[pos] != 0) : (pos = (pos + 1) & (capacity - 1)) {
            const prev = slots[pos] - 1;
            if (gids[prev] == g and rowKeysEqual(&cols, &cols, &classes, prev, row)) break;
        } else {
            slots[pos] = @intCast(row + 1);
            dst[g] += 1;
        }
    }
    return Value.obj(&out.header);
}

noinline fn evalSingleGroupAgg(
    session: *Session,
    arena: std.mem.Allocator,
    tbl: *const TableView,
    agg: WindowAggSpec,
    gids: []const u32,
    mask_words: ?[]const u64,
    rep_rows: []const i32,
    argmax_cache: []?[]i32,
    argmin_cache: []?[]i32,
) KError!Value {
    const heap = &session.heap;
    const pool = session.vm.pool;
    const nrows = gids.len;
    const ng = rep_rows.len;
    const use_par = canParallel(pool, nrows) and ng > 0 and ng <= 65_536;
    const nw: usize = if (comptime morsel_mod.supported) (if (use_par) (if (ng <= 8192) 8 else 4) else 1) else 1;

    switch (agg.kind) {
        .count_unique => return distinctCounts(session, tbl.cols[agg.col_indices[0]], gids, mask_words, ng),
        .first => return gatherColumn(heap, pool, tbl.cols[agg.col_indices[0]], rep_rows),
        .last => {
            const last_r = try arena.alloc(i32, ng);
            @memset(last_r, -1);
            if (mask_words) |mw| {
                const LCtx = struct { gs: []const u32, last_r: []i32 };
                forEachActiveRow(mw, 0, nrows, LCtx{ .gs = gids, .last_r = last_r }, struct {
                    inline fn step(lc: LCtx, i: usize) void {
                        lc.last_r[lc.gs[i]] = @intCast(i);
                    }
                }.step);
            } else {
                for (gids, 0..) |g, i| last_r[g] = @intCast(i);
            }
            return gatherColumn(heap, pool, tbl.cols[agg.col_indices[0]], last_r);
        },
        .count => {
            const out = try heap.allocDense(.i64, ng, null);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(.i64);
            @memset(dst, 0);
            if (nrows == 0 or ng == 0) return Value.obj(&out.header);
            if (comptime morsel_mod.supported) {
                if (use_par) {
                    const w_cnt = try arena.alloc(u32, nw * ng);
                    @memset(w_cnt, 0);
                    const Ctx = struct { gs: []const u32, mw: ?[]const u64, ng: usize, wc: []u32 };
                    const w = struct {
                        fn run(ctx: Ctx, wi: usize, r: morsel_mod.Range) void {
                            const my = ctx.wc[wi * ctx.ng .. (wi + 1) * ctx.ng];
                            if (ctx.mw) |mw| {
                                const Sub = struct { gs: []const u32, my: []u32 };
                                forEachActiveRow(mw, r.start, r.end, Sub{ .gs = ctx.gs, .my = my }, struct {
                                    inline fn step(s: Sub, idx: usize) void {
                                        s.my[s.gs[idx]] += 1;
                                    }
                                }.step);
                            } else {
                                for (ctx.gs[r.start..r.end]) |g| my[g] += 1;
                            }
                        }
                    }.run;
                    const used = pool.?.run(nrows, 65_536, nw, Ctx{ .gs = gids, .mw = mask_words, .ng = ng, .wc = w_cnt }, w);
                    for (0..used) |wi| {
                        const my = w_cnt[wi * ng .. (wi + 1) * ng];
                        for (0..ng) |g| dst[g] += my[g];
                    }
                    return Value.obj(&out.header);
                }
            }
            if (mask_words) |mw| {
                const Sub = struct { gs: []const u32, dst: []i64 };
                forEachActiveRow(mw, 0, nrows, Sub{ .gs = gids, .dst = dst }, struct {
                    inline fn step(s: Sub, idx: usize) void {
                        s.dst[s.gs[idx]] += 1;
                    }
                }.step);
            } else {
                for (gids) |g| dst[g] += 1;
            }
            return Value.obj(&out.header);
        },
        .argmax, .argmin => {
            const val_col = tbl.cols[agg.col_indices[0]];
            const ord_ci = agg.col_indices[1];
            const ord_hdr = tbl.cols[ord_ci];
            if (!ord_hdr.dtype.isNumeric()) return error.Type;
            const ord_col = asDense(ord_hdr);
            const is_max = (agg.kind == .argmax);
            const cache = if (is_max) argmax_cache else argmin_cache;
            const best_rows = cache[ord_ci] orelse blk: {
                const r = try gbArgExtremeRows(arena, pool, ord_col, gids, mask_words, ng, is_max);
                cache[ord_ci] = r;
                break :blk r;
            };
            return gatherColumn(heap, pool, val_col, best_rows);
        },
        .sum, .min, .max, .avg, .wavg => {
            const v_ci = if (agg.kind == .wavg) agg.col_indices[1] else agg.col_indices[0];
            const col_hdr = tbl.cols[v_ci];
            if (!col_hdr.dtype.isNumeric()) return error.Type;
            const col = asDense(col_hdr);
            if ((agg.kind == .sum or agg.kind == .min or agg.kind == .max) and !col.header.dtype.isFloat()) {
                const out = try heap.allocDense(.i64, ng, null);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(.i64);
                // A sum of flags counts set bits. Accumulate in the final
                // column and never read group IDs for excluded rows.
                if (agg.kind == .sum and col.header.dtype == .bit) {
                    @memset(dst, 0);
                    var it = BitRowIter.init(col.payloadConst(.bit), 0, nrows);
                    while (it.next()) |i| {
                        if (mask_words == null or array_mod.bitGet(mask_words.?, i)) dst[gids[i]] += 1;
                    }
                    return Value.obj(&out.header);
                }
                const init_v: i64 = switch (agg.kind) {
                    .sum => 0,
                    .min => std.math.maxInt(i64),
                    .max => std.math.minInt(i64),
                    else => unreachable,
                };
                if (nrows == 0 or ng == 0) {
                    @memset(dst, if (agg.kind == .sum) 0 else value_mod.int_null);
                    return Value.obj(&out.header);
                }
                // Serial sums require neither a merge buffer nor presence flags.
                if (agg.kind == .sum and !use_par) {
                    @memset(dst, 0);
                    gbWorkI64Range(.sum, col, gids, mask_words, 0, nrows, dst, &.{});
                    return Value.obj(&out.header);
                }
                const w_acc = try arena.alloc(i64, nw * ng);
                const w_any = try arena.alloc(u8, nw * ng);
                @memset(w_acc, init_v);
                @memset(w_any, 0);
                const used: usize = if (comptime morsel_mod.supported) blk: {
                    if (use_par) {
                        const Ctx = struct { k: WindowAggKind, c: *const DenseHeader, gs: []const u32, mw: ?[]const u64, ng: usize, wa: []i64, wf: []u8 };
                        const w = struct {
                            fn run(ctx: Ctx, wi: usize, r: morsel_mod.Range) void {
                                const off = wi * ctx.ng;
                                gbWorkI64Range(ctx.k, ctx.c, ctx.gs, ctx.mw, r.start, r.end, ctx.wa[off .. off + ctx.ng], ctx.wf[off .. off + ctx.ng]);
                            }
                        }.run;
                        break :blk pool.?.run(nrows, 65_536, nw, Ctx{ .k = agg.kind, .c = col, .gs = gids, .mw = mask_words, .ng = ng, .wa = w_acc, .wf = w_any }, w);
                    }
                    gbWorkI64Range(agg.kind, col, gids, mask_words, 0, nrows, w_acc[0..ng], w_any[0..ng]);
                    break :blk 1;
                } else blk: {
                    gbWorkI64Range(agg.kind, col, gids, mask_words, 0, nrows, w_acc[0..ng], w_any[0..ng]);
                    break :blk 1;
                };
                gbMergeI64(agg.kind, ng, used, w_acc, w_any, dst);
                return Value.obj(&out.header);
            }

            const w_col_opt: ?*const DenseHeader = if (agg.kind == .wavg) blk: {
                const wh = tbl.cols[agg.col_indices[0]];
                if (!wh.dtype.isNumeric()) return error.Type;
                break :blk asDense(wh);
            } else null;
            const out = try heap.allocDense(.f64, ng, null);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(.f64);
            const init_a: f64 = switch (agg.kind) {
                .min => std.math.inf(f64),
                .max => -std.math.inf(f64),
                else => 0.0,
            };
            if (nrows == 0 or ng == 0) {
                @memset(dst, if (agg.kind == .sum) 0.0 else std.math.nan(f64));
                return Value.obj(&out.header);
            }
            const w_a = try arena.alloc(f64, nw * ng);
            const w_b = try arena.alloc(f64, nw * ng);
            @memset(w_a, init_a);
            @memset(w_b, 0.0);
            const used: usize = if (comptime morsel_mod.supported) blk: {
                if (use_par) {
                    const Ctx = struct { k: WindowAggKind, vc: *const DenseHeader, wc: ?*const DenseHeader, gs: []const u32, mw: ?[]const u64, ng: usize, wa: []f64, wb: []f64 };
                    const w = struct {
                        fn run(ctx: Ctx, wi: usize, r: morsel_mod.Range) void {
                            const off = wi * ctx.ng;
                            gbWorkF64Range(ctx.k, ctx.vc, ctx.wc, ctx.gs, ctx.mw, r.start, r.end, ctx.wa[off .. off + ctx.ng], ctx.wb[off .. off + ctx.ng]);
                        }
                    }.run;
                    break :blk pool.?.run(nrows, 65_536, nw, Ctx{ .k = agg.kind, .vc = col, .wc = w_col_opt, .gs = gids, .mw = mask_words, .ng = ng, .wa = w_a, .wb = w_b }, w);
                }
                gbWorkF64Range(agg.kind, col, w_col_opt, gids, mask_words, 0, nrows, w_a[0..ng], w_b[0..ng]);
                break :blk 1;
            } else blk: {
                gbWorkF64Range(agg.kind, col, w_col_opt, gids, mask_words, 0, nrows, w_a[0..ng], w_b[0..ng]);
                break :blk 1;
            };
            gbMergeF64(agg.kind, ng, used, w_a, w_b, dst);
            return Value.obj(&out.header);
        },
        .list, .custom => return error.Unsupported,
    }
}

/// Multi-agg table group-by: `gb[keys; tbl; aggs]` (and zero-materialization masked `gb[keys; tbl; aggs; mask]`).
pub noinline fn evalGroupBy(
    session: *Session,
    key_names: []const []const u8,
    tbl_val: Value,
    aggs_val: Value,
) KError!Value {
    return evalGroupByMasked(session, key_names, tbl_val, aggs_val, null);
}

pub noinline fn evalGroupByMasked(
    session: *Session,
    key_names: []const []const u8,
    tbl_val: Value,
    aggs_val: Value,
    mask_opt: ?Value,
) KError!Value {
    const heap = &session.heap;
    const pool = session.vm.pool;
    var arena_state = std.heap.ArenaAllocator.init(session.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    if (!table_mod.isTable(tbl_val)) return error.Type;
    const tbl_obj: *const TableObj = @fieldParentPtr("header", tbl_val.asObj());

    // Validate optional mask (`gb[keys; tbl[&mask]; aggs]`). Non-`.bit` masks (e.g. `& 0 2 1`) fall back cleanly to `&mask` + table slice.
    var mask_words: ?[]const u64 = null;
    const full_nrows = table_mod.tableRowCount(tbl_obj);
    var active_rows = full_nrows;
    if (mask_opt) |mv| {
        if (mv.isObj() and mv.asObj().kind == .dense_array and mv.asObj().dtype == .bit and mv.asObj().rank == 1) {
            const md: *const DenseHeader = @fieldParentPtr("header", mv.asObj());
            const mw = md.payloadConst(.bit);
            if (kernels.hasBitSetFrom(mw, full_nrows, md.len)) return error.Index;
            active_rows = @min(full_nrows, md.len);
            const active_cnt = kernels.popcountBits(mw, active_rows);
            if (active_cnt == 0) {
                active_rows = 0;
            } else if (active_cnt < active_rows) {
                mask_words = mw;
            }
        } else {
            const w = try session.vm.evalMonad(.amp, mv);
            defer heap.release(w);
            const sub_tbl = try table_mod.tableLookupWithPool(heap, pool, tbl_obj, w);
            defer heap.release(sub_tbl);
            return evalGroupByMasked(session, key_names, sub_tbl, aggs_val, null);
        }
    }

    if (active_rows > std.math.maxInt(i32)) return error.Unsupported;
    const syms = array_mod.contiguousSlice(.sym, tbl_obj.columns.asObj()) orelse return error.Internal;
    const ncols = syms.len;
    const vals_d: *const DenseHeader = @fieldParentPtr("header", tbl_obj.values.asObj());
    const src_vslots = vals_d.payloadConst(.val);
    const cols = try arena.alloc(*ObjHeader, ncols);
    for (0..ncols) |c| {
        if (!table_mod.isArray(src_vslots[c])) return error.Type;
        cols[c] = @constCast(src_vslots[c].asObj());
    }
    var tbl = TableView{ .syms = syms, .cols = cols, .nrows = active_rows };

    // Parse keys and agg specs BEFORE materializing columns so unreferenced columns stay 100% untouched!
    const needed = try arena.alloc(bool, ncols);
    @memset(needed, false);

    const klen = key_names.len;
    const key_syms = try arena.alloc(u32, klen);
    const key_cis = try arena.alloc(usize, klen);
    const k_classes = try arena.alloc(KeyClass, klen);
    for (key_names, 0..) |kn, ki| {
        const sid = session.symbols.lookup(kn) orelse return error.Domain;
        const ci = tbl.findCol(sid) orelse return error.Domain;
        key_syms[ki] = sid;
        key_cis[ki] = ci;
        k_classes[ki] = try classifyKeyDType(cols[ci].dtype);
        needed[ci] = true;
    }

    if (!table_mod.isArray(aggs_val)) return error.Type;
    const ad = try array_mod.ensureDense(heap, @constCast(aggs_val.asObj()));
    defer heap.releaseHeader(&ad.header);
    var single_buf = [_]Value{aggs_val};
    const raw_aggs: []const Value = if (ad.header.dtype == .val and ad.len > 0 and table_mod.isArray(ad.payloadConst(.val)[0]))
        ad.payloadConst(.val)
    else if (ad.len == 0)
        &.{}
    else
        single_buf[0..1];

    const aggs = try arena.alloc(WindowAggSpec, raw_aggs.len);
    for (raw_aggs, 0..) |rv, ai| {
        aggs[ai] = try parseWindowAggSpec(session, &tbl, rv, true);
        if (aggs[ai].mask_col) |ci| needed[ci] = true;
        if (aggs[ai].kind != .count) {
            for (0..aggs[ai].n_cols) |ci_pos| {
                needed[aggs[ai].col_indices[ci_pos]] = true;
            }
        }
    }

    // Selectively materialize ONLY referenced columns (`needed[c] == true`)!
    const materialized = try arena.alloc(bool, ncols);
    @memset(materialized, false);
    defer {
        for (0..ncols) |c| {
            if (materialized[c]) heap.releaseHeader(cols[c]);
        }
    }
    for (0..ncols) |c| {
        if (!needed[c]) continue;
        const ch = cols[c];
        if (ch.kind == .string_array) {
            heap.retainHeader(ch);
            cols[c] = ch;
        } else {
            const d = try array_mod.ensureDense(heap, ch);
            cols[c] = &d.header;
        }
        materialized[c] = true;
    }

    const k_cols = try arena.alloc(*ObjHeader, klen);
    for (0..klen) |ki| k_cols[ki] = cols[key_cis[ki]];

    const grp = try assignGroupIds(arena, pool, k_cols, k_classes, active_rows, mask_words);

    const argmax_cache = try arena.alloc(?[]i32, ncols);
    @memset(argmax_cache, null);
    const argmin_cache = try arena.alloc(?[]i32, ncols);
    @memset(argmin_cache, null);

    const out_n = klen + aggs.len;
    const keys_arr = try array_mod.initDense(heap, .sym, out_n);
    defer heap.release(keys_arr);
    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys_arr.asObj())).payloadMut(.sym);
    for (0..klen) |ki| kslots[ki] = key_syms[ki];
    for (aggs, 0..) |agg, ai| kslots[klen + ai] = agg.out_sym;

    const vals_arr = try array_mod.initDense(heap, .val, out_n);
    defer heap.release(vals_arr);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals_arr.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    for (0..klen) |ki| {
        vslots[ki] = try gatherColumn(heap, pool, k_cols[ki], grp.rep_rows);
    }
    if (!(try tryEvalFusedMultiGroupAgg(session, arena, &tbl, aggs, grp.gids, mask_words, grp.rep_rows.len, vslots[klen .. klen + aggs.len]))) {
        // Each reduction finishes before the next, so a table filter and
        // any number of per-column filters need just one intersection.
        var intersection: ?[]u64 = null;
        for (aggs, 0..) |agg, ai| {
            var filter = mask_words;
            if (agg.mask_col) |ci| {
                // Assign groups before applying the aggregate predicate so
                // groups without matches retain the empty reduction.
                const pred = cols[ci];
                if (pred.dtype != .bit) return error.Type;
                const bits = asDense(pred).payloadConst(.bit);
                filter = bits;
                if (mask_words) |mw| {
                    const both = intersection orelse try arena.alloc(u64, (active_rows + 63) / 64);
                    intersection = both;
                    for (both, 0..) |*word, i| word.* = bits[i] & mw[i];
                    filter = both;
                }
            }
            vslots[klen + ai] = try evalSingleGroupAgg(session, arena, &tbl, agg, grp.gids, filter, grp.rep_rows, argmax_cache, argmin_cache);
        }
    }

    const out_tbl = try heap.allocTable(keys_arr, vals_arr);
    return Value.obj(&out_tbl.header);
}

// ---------------------------------------------------------------------------
// Zero-Leak Unit Tests (`lj`, `ij`, `aj`, `wj`, `wj1`)
// ---------------------------------------------------------------------------

test "lj, ij, aj, wj, and wj1 cover single/multi-key, collisions, nulls, duplicates, unsorted inputs, lambdas, and zero leaks" {
    const AccountingAllocator = @import("accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 4, .gpu_mode = .off });
        defer s.destroy();

        const checks = [_][]const u8{
            // 1. lj: left-preserving, unmatched nulls, first-match-wins on right dups, colliding non-key overlay
            "L:+`k`v`c!(`a`b`c`a; 10 20 30 40; 1.0 2.0 3.0 4.0); R:+`k`c`w!(`a`b`a; 9.0 0n 8.0; 100 200 300); J:lj[`k; L; R]; (4=#J) & (J[`w]~100 200 0N 100) & (J[`c]~9.0 2.0 3.0 9.0) & (J[`v]~10 20 30 40)",
            // Floating equality, duplicate keys, lazy payloads and a gather with misses.
            "L:+`k`a`b!(0n -0.0 2.5 9.0;!4;|10 20 30 40);R:+`k`v!(0.0 0n 0n 2.5;|!4);J:lj[`k;L;R];(J[`v]~2 3 0 0N)&(J[`a]~!4)&(J[`b]~40 30 20 10)",
            // Sparse signed i32 keys exercise both hash probes and i32 overlays.
            "L:+`k`s`v!(-1000000 1000000 500000;`a`b`c;100000 200000 300000); R:+`k`s`v!(1000000 -1000000;`b`a;800000 900000); (lj[`k;L;R][`v]~900000 800000 300000) & (lj[`k`s;L;R][`v]~900000 800000 300000)",
            "T:+`k`s`v!(-1000000 1000000 -1000000;`a`b`a;10 20 30); G:gb[`k`s;T;(`sums;+/;`v)]; (G[`k]~-1000000 1000000) & (G[`sums]~40 20)",
            "L:+`t`v!(100000 100002 100004;100000 200000 300000); R:+`t`v!(100001 100003;800000 900000); aj[`t;L;R][`v]~100000 800000 900000",
            // 2. ij: inner join with 1:N duplicates on right, colliding col overwritten by right, plus 1:1 LUT fast path
            "L:+`k`v`c!(1 2 3; 10 20 30; 1.0 2.0 3.0); R:+`k`c`w!(2 1 2; 22.0 11.0 23.0; 200 100 201); J:ij[`k; L; R]; (3=#J) & (J[`k]~1 2 2) & (J[`v]~10 20 20) & (J[`w]~100 200 201) & (J[`c]~11.0 22.0 23.0)",
            "L:+`k`v!(1 2 3; 10 20 30); R:+`k`w!(3 1; 300 100); J:ij[`k;L;R]; (2=#J) & (J[`k]~1 3) & (J[`w]~100 300)",
            // 3. multi-key lj & ij (date + sym)
            "L:+`d`s`x!(1 1 2;`a`b`a;10 20 30); R:+`d`s`y!(1 2;`a`a;100 200); (lj[`d`s;L;R][`y]~100 0N 200) & (ij[`d`s;L;R][`x]~10 30)",
            // 4. aj partitioned (`sym`t): prevailing <= match, last-of-tied timestamps wins, before-first-quote -> null, unsorted right!
            "TR:+`sym`t`px!(`AAPL`AAPL`MSFT`AAPL`NVDA; 100 105 102 90 100; 10.0 11.0 20.0 9.0 50.0); QT:+`sym`t`bid!(`AAPL`MSFT`AAPL`AAPL`AAPL; 100 100 95 100 104; 100.1 200.1 95.1 100.2 104.1); A:aj[`sym`t; TR; QT]; (5=#A) & (A[`t]~100 105 102 90 100) & ((100.2=A[`bid][0])&(104.1=A[`bid][1])&(200.1=A[`bid][2])&(^A[`bid][3])&(^A[`bid][4]))",
            // 5. aj unpartitioned (`t) with float timestamps and NaN
            "L:+`t`x!(1.5 2.0 0.5 0n; 1 2 3 4); R:+`t`y!(2.0 1.0 1.5; 20 10 15); A:aj[`t; L; R]; A[`y]~15 20 0N 0N",
            // 6. string-key lj & aj (Parquet/CSV string columns)
            "L:+`s`t`v!((\"aa\";\"bb\";\"aa\"); 10 20 30; 1 2 3); R:+`s`t`q!((\"aa\";\"aa\"); 5 25; 50 250); (lj[`s;L;R][`q]~50 0N 50) & (aj[`s`t;L;R][`q]~50 0N 250)",
            // 7. wj vs wj1 prevailing-quote semantics (exact kdb invariant + tied timestamps at w0 + empty window)
            "TR:+`sym`t!(`a`a`a`b; 25 20 -5 25); QT:+`sym`t`bid!(`a`a`a`a`a; 10 20 20 30 40; 100.0 200.0 205.0 300.0 400.0); W:wj[-5 10; `sym`t; TR; (QT; (`lo; &/; `bid); (`hi; |/; `bid); (`n; #; `bid))]; W1:wj1[-5 10; `sym`t; TR; (QT; (`lo; &/; `bid); (`hi; |/; `bid); (`n; #; `bid))]; (W[`n]~2 4 0 0) & (W1[`n]~3 3 0 0) & (205.0=W[`lo][0]) & (200.0=W1[`lo][0]) & (300.0=W[`hi][0]) & (100.0=W[`lo][1]) & (200.0=W1[`lo][1]) & (^W[`lo][2]) & (^W[`lo][3])",
            // 8. wj[0 0; ...] with `last matches aj identically!
            "TR:+`sym`t!(`AAPL`AAPL`MSFT`AAPL`NVDA; 100 105 102 90 100); QT:+`sym`t`bid!(`AAPL`MSFT`AAPL`AAPL`AAPL; 100 100 95 100 104; 100.1 200.1 95.1 100.2 104.1); A:aj[`sym`t; TR; QT]; W:wj[0 0; `sym`t; TR; (QT; (`last; `bid))]; (A[`bid]~W[`bid])",
            // 9. wj with explicit kdb (w_start; w_end) vectors, wavg, avg, sum, first, last, and custom K lambda `{+/x*y}`!
            "TR:+`sym`t!(`a`a; 10 20); QT:+`sym`t`sz`px!(`a`a`a`a; 5 10 15 20; 10 30 20 40; 100.0 102.0 104.0 106.0); W:wj[(0 10; 10 20); `sym`t; TR; (QT; (`ssz; +/; `sz); (`vwap; `wavg; `sz; `px); (`avgpx; `avg; `px); (`notional; {+/x*y}; `sz; `px))]; (W[`ssz]~40 90) & (101.5=W[`vwap][0]) & (101.0=W[`avgpx][0]) & (4060.0=W[`notional][0]) & (9380.0=W[`notional][1])",
            // 10. wj1 unpartitioned (`t) with float timestamps + `::` list agg + string-key wj
            "L:+`t`x!(1.5 3.0; 1 2); R:+`t`v!(1.0 2.0 3.0; 10 20 30); W:wj1[-0.5 0.5; `t; L; (R; (`s; `sum; `v); (`vs; ::; `v))]; (W[`s]~30 30) & (W[`vs][0]~10 20) & (W[`vs][1]~(,30))",
            "L:+`s`t!((\"aa\";\"bb\";\"aa\"); 10 20 30); R:+`s`t`q!((\"aa\";\"aa\";\"aa\"); 5 12 25; 50 120 250); W:wj[-5 5; `s`t; L; (R; (`qsum; +/; `q); (`qfirst; *; `q))]; (W[`qsum]~170 0 250) & (W[`qfirst]~50 0N 250)",
            // 11. gb multi-agg table group-by: LUT int, string keys, multi-key, null-skipping avg/min/max/sum/count/wavg/argmax/argmin + global ()
            "T:+`c`st`d`tx`tn`pr!((\"US\";\"US\";\"FR\";\"US\";\"FR\"); (\"S1\";\"S2\";\"S3\";\"S4\";\"S5\"); 1 2 3 4 5; 10.0 30.0 25.0 0n 40.0; 1.0 5.0 2.0 0n 10.0; 2.0 3.0 1.0 5.0 4.0); G:gb[`c; T; ((`n; #; `pr); (`am; `avg; `tx); (`mx; |/; `tx); (`mn; &/; `tn); (`sp; +/; `pr); (`bst; `argmax; `st; `tx); (`bdt; `argmax; `d; `tx); (`wst; `argmin; `st; `tn))]; (2=#G) & (G[`n]~3 2) & (20.0=G[`am][0]) & (32.5=G[`am][1]) & (30.0=G[`mx][0]) & (40.0=G[`mx][1]) & (1.0=G[`mn][0]) & (2.0=G[`mn][1]) & (10.0=G[`sp][0]) & (5.0=G[`sp][1]) & (G[`bst][0]~\"S2\") & (G[`bst][1]~\"S5\") & (G[`bdt]~2 5) & (G[`wst][0]~\"S1\") & (G[`wst][1]~\"S3\")",
            "T:+`k1`k2`v!(1 1 2 1; 10 20 10 10; 5 7 9 11); G:gb[`k1`k2; T; ((`s; +/; `v); (`c; #; `v))]; (3=#G) & (G[`s]~16 7 9) & (G[`c]~2 1 1)",
            "T:+(,`v)!,10.0 20.0 0n 30.0; G:gb[(); T; ((`s; +/; `v); (`a; `avg; `v))]; (1=#G) & (60.0=G[`s][0]) & (20.0=G[`a][0])",
            // 12. fused zero-alloc `op/'v@g` (G1) + fast pointer-cached `` `$ `` cast (S2)
            "k:1 2 1 2 1; v:10.0 20.0 30.0 0n 50.0; g:=k; ((+/'(0^v)@g)~1 2!90.0 20.0) & ((|/'v@g)~1 2!50.0 20.0) & ((&/'v@.g)~10.0 20.0) & ((+/'(~^v)@.g)~3 1) & ((`$(\"aa\";\"bb\";\"aa\"))~`aa`bb`aa)",
            // 13. zero-materialization masked `gb[keys; T[&m]; aggs]`, `(T[&m])[col]`, `+/(T[&m])[col]`, `x[&m]`
            "T:+`k`s`px`qty`unused!(`a`b`a`b`a`c; `x`y`x`y`z`x; 10.0 20.0 30.0 40.0 50.0 60.0; 1 2 3 4 5 6; 100 200 300 400 500 600); m:T[`qty]>2; sub:T[&m]; (gb[`k; T[&m]; ((`n; #; `px); (`sp; +/; `px); (`lst; `last; `qty); (`amx; `argmax; `s; `px))] ~ gb[`k; sub; ((`n; #; `px); (`sp; +/; `px); (`lst; `last; `qty); (`amx; `argmax; `s; `px))]) & (gb[`k`s; T[&m]; ((`sp; +/; `px); (`sq; +/; `qty))] ~ gb[`k`s; sub; ((`sp; +/; `px); (`sq; +/; `qty))]) & (gb[(); T[&m]; ((`f; *; `px); (`s; +/; `px))] ~ gb[(); sub; ((`f; *; `px); (`s; +/; `px))]) & (((T[&m])[`px]) ~ 30.0 40.0 50.0 60.0) & (((T[&m])[`k`px]) ~ (sub[`k`px])) & ((+/(T[&m])[`px]) = 180.0)",
            // 14. masked `gb` & `T[&m]` edge cases: all-zero mask, all-one mask, short mask, non-boolean count mask `& 0 2 1`, StringArray key
            "S:fromcsv \"u,v\\naa,10\\nbb,20\\naa,30\\ncc,40\\n\"; m0:4#0b; m1:4#1b; ms:101b; mc:0 2 1 0; (gb[`u; S[&m0]; (`s; +/; `v)] ~ gb[`u; S[!0]; (`s; +/; `v)]) & (gb[`u; S[&m1]; (`s; +/; `v)] ~ gb[`u; S; (`s; +/; `v)]) & (gb[`u; S[&ms]; (`s; +/; `v)] ~ gb[`u; S[0 2]; (`s; +/; `v)]) & (gb[`u; S[&mc]; (`s; +/; `v)] ~ gb[`u; S[1 1 2]; (`s; +/; `v)]) & (((S[`u])[&ms]) ~ ((S[0 2])[`u]))",
        };
        for (checks) |expr| {
            const r = try s.eval(expr);
            defer s.heap.release(r);
            try std.testing.expect(r.isBool() and r.asBool());
        }
    }
    try acct.expectZeroLeaks();
}

test "grouped flag sums preserve first occurrence, masks, and partial words" {
    const s = try Session.create(std.testing.allocator, .{ .gpu_mode = .off });
    defer s.destroy();
    // 65,537 keys cross the small lookup limit. The second pass contributes
    // one more row per key. A short mask deliberately omits its final row.
    const checks = [_][]const u8{
        "n:65537;i:!2*n;k:(n!i)-50000;t:+`k`a`b!(k;i<n;i>n-1);g:gb[`k;t;((`x;+/;`a);(`y;+/;`b))];(g[`k]~n#k)&(g[`x]~g[`y])&(n=+/g[`x])",
        "m:0<(!131073);g:gb[`k;t[&m];(`x;+/;`a)];(n=#g)&(g[`k]~n#1_k)&((n-1)=+/g[`x])&(0=*|g[`x])",
        "t:+`k`a!(`b`a`c`a`c;11011b);g:gb[`k;t[&01110b];(`x;+/;`a)];(g[`k]~`a`c)&(g[`x]~2 0)",
        "g:gb[`k;t[&00000b];(`x;+/;`a)];0=#g",
        "t:+`k`a!(10000000 -10000000 10000000;101b);g:gb[`k;t;(`x;+/;`a)];(g[`k]~10000000 -10000000)&(g[`x]~2 0)",
    };
    for (checks) |expr| {
        const got = try s.eval(expr);
        defer s.heap.release(got);
        if (!got.isBool() or !got.asBool()) {
            std.debug.print("failed grouped flag check: {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
}

test "gb recognizes count after unique, and reduction masks intersect the input mask" {
    const s = try Session.create(std.testing.allocator, .{ .gpu_mode = .off });
    defer s.destroy();
    const cases = [_][]const u8{
        "q:+`k`v`w`ok`other!(`b`a`a`b`a;1 2 2 3 4;1 1 1 2 2;01101b;10010b);5=#q",
        "f:#?;r:gb[`k;q;((`d;f;`v);(`s;#:?:;`v;`ok);(`direct;#?;`v;`ok))];(r[`d]~2 2)&(r[`s]~0 2)&(r[`s]~r[`direct])",
        "r:gb[`k;q;(#?;`v;`ok)];r[`v]~0 2",
        "r:gb[`k;q;((`n;#;`v;`ok);(`s;+/;`v;`ok);(`lo;&/;`v;`ok);(`hi;|/;`v;`ok);(`a;`avg;`v;`ok);(`w;`wavg;`w;`v;`ok))];(r[`n]~0 3)&(r[`s]~0 8)&(r[`lo]~0N 2)&(r[`hi]~0N 4)&(r[`a]~0n 2.6666666666666665)&(r[`w]~0n 3.0)",
        "r:gb[`k;q[&1110b];((`s;+/;`v;`ok);(`o;+/;`v;`other);(`d;#?;`v;`ok))];(r[`s]~0 4)&(r[`o]~1 0)&(r[`d]~0 1)",
        "r:gb[`k;q[&00000b];(#?;`v;`ok)];0=#r",
        "i:!140003;q:+`k`v`ok!(2!i;i;0=2!i);r:gb[`k;q;((`n;#;`v;`ok);(`s;+/;`v;`ok))];(r[`n]~70002 0)&(r[`s]~4900210002 0)",
    };
    for (cases) |expr| {
        const got = try s.eval(expr);
        defer s.heap.release(got);
        if (!got.isBool() or !got.asBool()) {
            std.debug.print("failed grouped mask check: {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
    try std.testing.expectError(error.Type, s.eval("gb[`k;q;(#?;`v;`v)]"));
    try std.testing.expectError(error.Domain, s.eval("gb[`k;q;(#?;`v;`missing)]"));
    try std.testing.expectError(error.Arity, s.eval("gb[`k;q;(#?;`v;`ok;`ok)]"));
    try std.testing.expectError(error.Unsupported, s.eval("gb[`k;q;(#|;`v)]"));
    try std.testing.expectError(error.Domain, s.eval("gb[`k;q;(`n;`countdistinct;`v)]"));
    try std.testing.expectError(error.Domain, s.eval("gb[`k;q;(`n;`countif;`ok)]"));
    try std.testing.expectError(error.Domain, s.eval("gb[`k;q;(`n;`countdistinctif;`v;`ok)]"));
}

test "grouped #? follows key equality and skips masked rows" {
    const s = try Session.create(std.testing.allocator, .{ .gpu_mode = .off });
    defer s.destroy();
    const cases = [_][]const u8{
        "t:+`k`v!(`b`a`a`b`a;`a`a`a`b`b);g:gb[`k;t;((`hits;#;`v);(`runs;#?;`v))];(g[`runs]~2 2)&(g[`hits]~2 3)",
        "q:+`k`v`ok!(`b`a`a`b`a;1 2 2 3 4;01101b);r:gb[`k;q;((`hits;+/;`ok);(`runs;#?;`v;`ok);(`base;#;`v))];(r[`hits]~0 3)&(r[`runs]~0 2)&(r[`base]~2 3)",
        "r:gb[`k;q[&1110b];((`hits;+/;`ok);(`runs;#?;`v;`ok))];(r[`hits]~0 2)&(r[`runs]~0 1)",
        "g:gb[`k;t[&0111b];(`n;#?;`v)];(g[`k]~`a`b)&(g[`n]~1 1)",
        "g:gb[`k;t[&00000b];(`n;#?;`v)];0=#g",
        "t:+`k`v!(0 0 1 1 1;0N 0N 0N 3 3);g:gb[`k;t;(`n;#?;`v)];g[`n]~1 2",
        "t:+`k`v!(0 0 0 1 1;0n 0n 1.0 0.0 -0.0);g:gb[`k;t;(`n;#?;`v)];g[`n]~2 1",
        "i:!140003;t:+`k`v`ok!(2!i;70000!i;0=2!i);g:gb[`k;t;((`hits;+/;`ok);(`runs;#?;`v;`ok))];(g[`hits]~70002 0)&(g[`runs]~35000 0)",
        "i:!140003;t:+`k`v!(2!i;70000!i);g:gb[`k;t;(`n;#?;`v)];g[`n]~35000 35000",
    };
    for (cases) |expr| {
        const got = try s.eval(expr);
        defer s.heap.release(got);
        if (!got.isBool() or !got.asBool()) {
            std.debug.print("failed #? check: {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
}
