const std = @import("std");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const kernels = @import("kernels.zig");
const morsel_mod = @import("morsel.zig");
const verbs = @import("verbs.zig");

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
        .dense_array, .strided_view, .range_array, .string_array => true,
        else => false,
    };
}

pub inline fn isDict(v: Value) bool {
    return v.isObj() and v.asObj().kind == .dict;
}

pub inline fn isTable(v: Value) bool {
    return v.isObj() and v.asObj().kind == .table;
}

/// True for scalar/atom/callable/nil values (i.e. NOT an array, dict, or table).
pub inline fn isAtom(v: Value) bool {
    if (!v.isObj()) return true;
    return switch (v.asObj().kind) {
        .dense_array, .strided_view, .range_array, .string_array, .dict, .table => false,
        else => true,
    };
}

pub const ColMapFn = *const fn (*const anyopaque, Value) KError!Value;

/// Applies `col_fn(ctx, col)` to every column of `t`, returning either a `TableObj` (if `!as_dict`)
/// or a tightened `DictObj` keyed by `t.columns` (if `as_dict`). Single non-generic instance for small code size.
pub noinline fn mapTableColumnsRaw(
    heap: *Heap,
    t: *const TableObj,
    ctx: *const anyopaque,
    col_fn: ColMapFn,
    as_dict: bool,
) KError!Value {
    const ncols = array_mod.arrayLen(t.columns.asObj());
    const new_vals = try array_mod.initDense(heap, .val, ncols);
    errdefer heap.release(new_vals);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", new_vals.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..ncols) |c| {
        const col = try array_mod.getElement(heap, t.values.asObj(), c);
        defer heap.release(col);
        slots[c] = try col_fn(ctx, col);
    }
    if (as_dict) {
        const tight = try tightenList(heap, new_vals);
        defer heap.release(tight);
        const out_d = try heap.allocDict(t.columns, tight);
        return Value.obj(&out_d.header);
    }
    const out_tbl = try heap.allocTable(t.columns, new_vals);
    heap.release(new_vals);
    return Value.obj(&out_tbl.header);
}

pub inline fn mapTableColumns(
    heap: *Heap,
    t: *const TableObj,
    ctx: anytype,
    comptime col_fn: fn (@TypeOf(ctx), Value) KError!Value,
) KError!Value {
    const Ctx = @TypeOf(ctx);
    const thunk = struct {
        fn call(raw: *const anyopaque, col: Value) KError!Value {
            const p: *const Ctx = @ptrCast(@alignCast(raw));
            return col_fn(p.*, col);
        }
    }.call;
    return mapTableColumnsRaw(heap, t, @ptrCast(&ctx), thunk, false);
}

pub inline fn reduceTableColumns(
    heap: *Heap,
    t: *const TableObj,
    ctx: anytype,
    comptime col_fn: fn (@TypeOf(ctx), Value) KError!Value,
) KError!Value {
    const Ctx = @TypeOf(ctx);
    const thunk = struct {
        fn call(raw: *const anyopaque, col: Value) KError!Value {
            const p: *const Ctx = @ptrCast(@alignCast(raw));
            return col_fn(p.*, col);
        }
    }.call;
    return mapTableColumnsRaw(heap, t, @ptrCast(&ctx), thunk, true);
}

/// Appends a single row dictionary `row` to table `t` (`t , row`).
pub noinline fn tableAppendRow(heap: *Heap, t: *const TableObj, row: *const DictObj) KError!Value {
    const ncols = array_mod.arrayLen(t.columns.asObj());
    if (!isArray(row.keys)) return error.Type;
    if (ncols != array_mod.arrayLen(row.keys.asObj())) return error.Domain;
    const new_vals = try array_mod.initDense(heap, .val, ncols);
    errdefer heap.release(new_vals);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", new_vals.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..ncols) |c| {
        const col_sym = try array_mod.getElement(heap, t.columns.asObj(), c);
        const r_idx = (try dictFindKey(heap, row, col_sym)) orelse return error.Domain;
        const r_val = try array_mod.getAxis0Item(heap, row.values.asObj(), r_idx);
        defer heap.release(r_val);
        const col = try array_mod.getElement(heap, t.values.asObj(), c);
        defer heap.release(col);
        slots[c] = try appendAny(heap, col, r_val);
    }
    const out_tbl = try heap.allocTable(t.columns, new_vals);
    heap.release(new_vals);
    return Value.obj(&out_tbl.header);
}

/// Constructs a K dictionary `keys!values`.
/// Keys may also be a table of compound keys, one row per value.
pub fn makeDict(heap: *Heap, keys: Value, values: Value) KError!Value {
    var k_owned = false;
    var v_owned = false;
    const k_arr = if (isArray(keys) or isTable(keys)) keys else blk: {
        k_owned = true;
        break :blk try enlistScalar(heap, keys);
    };
    defer if (k_owned) heap.release(k_arr);

    const v_arr = if (isArray(values)) values else blk: {
        v_owned = true;
        break :blk try enlistScalar(heap, values);
    };
    defer if (v_owned) heap.release(v_arr);

    const klen = if (isTable(k_arr)) tableRowCount(@fieldParentPtr("header", k_arr.asObj())) else array_mod.axis0Len(k_arr.asObj());
    const vlen = array_mod.axis0Len(v_arr.asObj());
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
        const elem = try array_mod.getAxis0Item(heap, d.values.asObj(), c);
        cols_slots[c] = elem;
        if (isArray(elem)) {
            const rlen = array_mod.axis0Len(elem.asObj());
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
    if (isTable(d.keys)) return findRow(heap, @fieldParentPtr("header", d.keys.asObj()), key);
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

pub fn findRow(heap: *Heap, t: *const TableObj, row: Value) KError!?usize {
    const n = array_mod.arrayLen(t.columns.asObj());
    const dict: ?*const DictObj = if (isDict(row)) @fieldParentPtr("header", row.asObj()) else null;
    const cells = if (dict) |d| d.values else row;
    if (!isArray(cells)) return error.Type;
    if (array_mod.axis0Len(cells.asObj()) != n) return error.Length;
    const order = try heap.backing.alloc(usize, n);
    defer heap.backing.free(order);
    for (order, 0..) |*slot, i| {
        slot.* = if (dict) |d| blk: {
            if (!isArray(d.keys) or d.keys.asObj().dtype != .sym) return error.Type;
            const sym = try array_mod.getElement(heap, t.columns.asObj(), i);
            break :blk try dictFindKey(heap, d, sym) orelse return error.Domain;
        } else i;
    }
    const cols = array_mod.contiguousSlice(.val, t.values.asObj()).?;
    rows: for (0..tableRowCount(t)) |i| {
        for (cols, 0..) |col, j| {
            const a = try array_mod.getAxis0Item(heap, col.asObj(), i);
            defer heap.release(a);
            const b = try array_mod.getAxis0Item(heap, cells.asObj(), order[j]);
            defer heap.release(b);
            if (!try verbs.deepMatch(heap, a, b)) continue :rows;
        }
        return i;
    }
    return null;
}

pub fn dictLookup(heap: *Heap, d: *const DictObj, key: Value) KError!Value {
    if (isTable(d.keys) and isTable(key)) {
        const rows = try @import("join.zig").findRows(heap, d.keys, key);
        defer heap.release(rows);
        return verbs.indexArrayByArrayNoWrap(heap, null, d.values.asObj(), rows.asObj());
    }
    if (isArray(key) and !isTable(d.keys)) {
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
        return array_mod.getAxis0Item(heap, d.values.asObj(), idx);
    }
    return nullForDType(heap, d.values.asObj().dtype);
}

/// Fast bitmask table filter `t[&m]`:
/// - For 1-column tables, streams `m` directly with zero `idx_vec` allocation.
/// - For multi-column tables, expands `m` once (`0 <= ri < nrows` guaranteed, skipping OOB re-validation)
///   and gathers fixed-width columns in parallel across `MorselPool` while main gathers string/bit columns.
pub noinline fn tableFilterBitMask(
    heap: *Heap,
    pool: ?*morsel_mod.MorselPool,
    t: *const TableObj,
    m_hdr: *const ObjHeader,
) KError!?Value {
    if (m_hdr.rank != 1 or m_hdr.dtype != .bit) return null;
    const words = array_mod.contiguousSlice(.bit, m_hdr) orelse return null;
    const ncols = array_mod.arrayLen(t.columns.asObj());
    if (ncols == 0) return heap.retain(Value.obj(@constCast(&t.header)));
    const nrows = tableRowCount(t);
    const m_len = array_mod.arrayLen(m_hdr);
    if (m_len > nrows and kernels.hasBitSetFrom(words, nrows, m_len)) return error.Index;
    if (m_len != nrows) return null; // rare `< nrows` mask falls back to standard `t[&m]`

    // An exact predicate can keep every row after row-group pruning.
    // Share the immutable table before allocating indices or gathering columns.
    if (kernels.popcountBits(words, m_len) == nrows)
        return heap.retain(Value.obj(@constCast(&t.header)));

    const vals_d: *const DenseHeader = @fieldParentPtr("header", t.values.asObj());
    const src_cols = vals_d.payloadConst(.val);

    if (ncols == 1) {
        const c0 = (try kernels.filter1DBitMask(heap, pool, src_cols[0].asObj(), m_hdr)) orelse return null;
        errdefer heap.release(c0);
        const new_cols = try array_mod.initDense(heap, .val, 1);
        @as(*DenseHeader, @fieldParentPtr("header", new_cols.asObj())).payloadMut(.val)[0] = c0;
        const sub = try heap.allocTable(t.columns, new_cols);
        heap.release(new_cols);
        return Value.obj(&sub.header);
    }

    const idxs_val = try kernels.whereBitMaskWithPool(heap, pool, m_hdr);
    defer heap.release(idxs_val);
    const ih = idxs_val.asObj();
    const out_rows = array_mod.arrayLen(ih);

    const new_cols = try array_mod.initDense(heap, .val, ncols);
    errdefer heap.release(new_cols);
    const col_slots = @as(*DenseHeader, @fieldParentPtr("header", new_cols.asObj())).payloadMut(.val);
    @memset(col_slots, Value.nil());

    if ((comptime morsel_mod.supported) and pool != null and out_rows > 0 and out_rows * ncols >= 32_768) {
        if (array_mod.contiguousSlice(.i32, ih)) |i32_idxs| {
            const ColJob = struct {
                eb: u8,
                src_ptr: [*]const u8,
                dst_ptr: [*]u8,
            };
            var jobs_buf: [64]ColJob = undefined;
            var main_buf: [64]usize = undefined;
            if (ncols <= 64) {
                var njobs: usize = 0;
                var nmain: usize = 0;
                for (0..ncols) |c| {
                    const ch = src_cols[c].asObj();
                    if (ch.rank == 1 and ch.kind == .dense_array and ch.dtype != .val and ch.dtype != .bit) {
                        const cd: *const DenseHeader = @fieldParentPtr("header", ch);
                        cd.syncToHost();
                        const out_c = try heap.allocDense(ch.dtype, out_rows, null);
                        col_slots[c] = Value.obj(&out_c.header);
                        jobs_buf[njobs] = .{
                            .eb = @intCast(ch.dtype.elemBytes()),
                            .src_ptr = cd.rawBytesConst() + heap_mod.dense_payload_offset,
                            .dst_ptr = out_c.rawBytes() + heap_mod.dense_payload_offset,
                        };
                        njobs += 1;
                    } else {
                        main_buf[nmain] = c;
                        nmain += 1;
                    }
                }
                if (njobs >= 2 or (njobs >= 1 and nmain >= 1)) {
                    const chunk_rows: usize = 65_536;
                    const row_chunks = (out_rows + chunk_rows - 1) / chunk_rows;
                    const total_tasks = njobs * row_chunks;
                    const ParCtx = struct {
                        heap: *Heap,
                        src_cols: []const Value,
                        col_slots: []Value,
                        ih: *const ObjHeader,
                        idxs: []const i32,
                        jobs: []const ColJob,
                        main_cols: []const usize,
                        out_rows: usize,
                        row_chunks: usize,
                        chunk_rows: usize,
                        main_err: ?KError = null,

                        fn runTask(raw: *anyopaque, _: usize, range: morsel_mod.Range) void {
                            const self: *@This() = @ptrCast(@alignCast(raw));
                            for (range.start..range.end) |ti| {
                                const j = self.jobs[ti / self.row_chunks];
                                const rc = ti % self.row_chunks;
                                const s = rc * self.chunk_rows;
                                const e = @min(self.out_rows, s + self.chunk_rows);
                                const idx_sub = self.idxs[s..e];
                                switch (j.eb) {
                                    1 => {
                                        const dst = j.dst_ptr[s..e];
                                        for (idx_sub, dst) |ri, *d| d.* = j.src_ptr[@intCast(ri)];
                                    },
                                    2 => {
                                        const sp: [*]const u16 = @ptrCast(@alignCast(j.src_ptr));
                                        const dp = @as([*]u16, @ptrCast(@alignCast(j.dst_ptr)))[s..e];
                                        for (idx_sub, dp) |ri, *d| d.* = sp[@intCast(ri)];
                                    },
                                    4 => {
                                        const sp: [*]const u32 = @ptrCast(@alignCast(j.src_ptr));
                                        const dp = @as([*]u32, @ptrCast(@alignCast(j.dst_ptr)))[s..e];
                                        for (idx_sub, dp) |ri, *d| d.* = sp[@intCast(ri)];
                                    },
                                    else => {
                                        const sp: [*]const u64 = @ptrCast(@alignCast(j.src_ptr));
                                        const dp = @as([*]u64, @ptrCast(@alignCast(j.dst_ptr)))[s..e];
                                        for (idx_sub, dp) |ri, *d| d.* = sp[@intCast(ri)];
                                    },
                                }
                            }
                        }

                        fn runMain(raw: *anyopaque) void {
                            const self: *@This() = @ptrCast(@alignCast(raw));
                            for (self.main_cols) |c| {
                                self.col_slots[c] = verbs.indexArrayByArrayNoWrap(self.heap, null, self.src_cols[c].asObj(), self.ih) catch |e| {
                                    self.main_err = e;
                                    break;
                                };
                            }
                        }
                    };
                    var pctx = ParCtx{
                        .heap = heap,
                        .src_cols = src_cols,
                        .col_slots = col_slots,
                        .ih = ih,
                        .idxs = i32_idxs,
                        .jobs = jobs_buf[0..njobs],
                        .main_cols = main_buf[0..nmain],
                        .out_rows = out_rows,
                        .row_chunks = row_chunks,
                        .chunk_rows = chunk_rows,
                    };
                    _ = pool.?.runErasedWithMain(
                        total_tasks,
                        1,
                        morsel_mod.default_max_workers,
                        @ptrCast(&pctx),
                        ParCtx.runTask,
                        if (nmain > 0) @ptrCast(&pctx) else null,
                        if (nmain > 0) ParCtx.runMain else null,
                    );
                    if (pctx.main_err) |e| return e;
                    const sub = try heap.allocTable(t.columns, new_cols);
                    heap.release(new_cols);
                    return Value.obj(&sub.header);
                }
            }
        }
    }

    for (0..ncols) |c| {
        col_slots[c] = try verbs.indexArrayByArrayNoWrap(heap, pool, src_cols[c].asObj(), ih);
    }
    const sub = try heap.allocTable(t.columns, new_cols);
    heap.release(new_cols);
    return Value.obj(&sub.header);
}

pub fn tableLookup(heap: *Heap, t: *const TableObj, idx: Value) KError!Value {
    return tableLookupWithPool(heap, null, t, idx);
}

pub fn tableLookupWithPool(heap: *Heap, pool: ?*morsel_mod.MorselPool, t: *const TableObj, idx: Value) KError!Value {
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
        const tight = blk: {
            const row_vals = try array_mod.initDense(heap, .val, ncols);
            errdefer heap.release(row_vals);
            const dense: *DenseHeader = @fieldParentPtr("header", row_vals.asObj());
            const slots = dense.payloadMut(.val);
            @memset(slots, Value.nil());
            var homogeneous = true;
            for (0..ncols) |c| {
                const col = try array_mod.getElement(heap, t.values.asObj(), c);
                defer heap.release(col);
                slots[c] = try array_mod.getElement(heap, col.asObj(), ru);
                if (slots[c].tag() != slots[0].tag()) homogeneous = false;
            }
            // Mixed numeric fields must round-trip without converting integers to floats.
            break :blk if (homogeneous) try tightenList(heap, row_vals) else row_vals;
        };
        defer heap.release(tight);
        const d = try heap.allocDict(t.columns, tight);
        return Value.obj(&d.header);
    }

    // Row slice by integer array: `t[0 2]` -> filtered Table (zero-boxing typed column gather!)
    if (isArray(idx) and idx.asObj().dtype.isSignedInt()) {
        const ih = idx.asObj();
        const n = array_mod.arrayLen(ih);
        const nrows = tableRowCount(t);
        const ncols = array_mod.arrayLen(t.columns.asObj());

        // Validate all row indices upfront (`0 <= ri < nrows`) so OOB raises `error.Index`
        if (array_mod.contiguousSlice(.i32, ih)) |i32_slice| {
            for (i32_slice) |ri| {
                if (ri < 0 or @as(usize, @intCast(ri)) >= nrows) return error.Index;
            }
        } else {
            var ibuf: [kernels.chunk_len]i64 = undefined;
            var base: usize = 0;
            while (base < n) : (base += kernels.chunk_len) {
                const cnt = @min(kernels.chunk_len, n - base);
                kernels.loadChunk(i64, ih, base, ibuf[0..cnt]);
                for (ibuf[0..cnt]) |ri| {
                    if (ri < 0 or @as(usize, @intCast(ri)) >= nrows) return error.Index;
                }
            }
        }

        const new_cols = try array_mod.initDense(heap, .val, ncols);
        errdefer heap.release(new_cols);
        const cols_dense: *DenseHeader = @fieldParentPtr("header", new_cols.asObj());
        const col_slots = cols_dense.payloadMut(.val);
        @memset(col_slots, Value.nil());

        if (ih.rank == 1) {
            for (0..ncols) |c| {
                const col = try array_mod.getElement(heap, t.values.asObj(), c);
                defer heap.release(col);
                col_slots[c] = try verbs.indexArrayByArrayNoWrap(heap, pool, col.asObj(), ih);
            }
        } else {
            for (0..ncols) |c| {
                const col = try array_mod.getElement(heap, t.values.asObj(), c);
                defer heap.release(col);
                const gathered = try array_mod.initDense(heap, .val, n);
                errdefer heap.release(gathered);
                const gd: *DenseHeader = @fieldParentPtr("header", gathered.asObj());
                const gs = gd.payloadMut(.val);
                @memset(gs, Value.nil());
                for (0..n) |i| {
                    const ri_val = try array_mod.getElement(heap, ih, i);
                    defer heap.release(ri_val);
                    gs[i] = try array_mod.getElement(heap, col.asObj(), @intCast(ri_val.asInt()));
                }
                col_slots[c] = try tightenList(heap, gathered);
            }
        }
        const sub = try heap.allocTable(t.columns, new_cols);
        heap.release(new_cols);
        return Value.obj(&sub.header);
    }

    return error.Type;
}

/// Inserts or updates `key -> val` in a dict, returning a new DictObj (preserving COW).
pub fn dictSetEntry(heap: *Heap, d: *const DictObj, key: Value, val: Value) KError!Value {
    if (isTable(d.keys)) return error.Type;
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
    const out = try packAtoms(heap, items) orelse return list_val;
    heap.release(list_val);
    return out;
}

/// Borrow the input so callers can retain a slice view when no packing applies.
pub fn packAtoms(heap: *Heap, items: []const Value) KError!?Value {
    if (items.len == 0) return null;

    const first_tag = items[0].tag();
    switch (first_tag) {
        .bool => {
            for (items[1..]) |it| {
                if (it.tag() != .bool) return null;
            }
            const out = try array_mod.initDense(heap, .bit, items.len);
            const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
            const words = od.payloadMut(.bit);
            for (items, 0..) |it, i| {
                if (it.asBool()) array_mod.bitSet(words, i, true);
            }
            return out;
        },
        .char => {
            for (items[1..]) |it| {
                if (it.tag() != .char) return null;
            }
            const out = try array_mod.initDense(heap, .u8, items.len);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.u8);
            for (items, dst) |it, *d| d.* = it.asChar();
            return out;
        },
        .sym => {
            for (items[1..]) |it| {
                if (it.tag() != .sym) return null;
            }
            const out = try array_mod.initDense(heap, .sym, items.len);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.sym);
            for (items, dst) |it, *d| d.* = it.asSym();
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
                    else => return null,
                }
            }
            if (any_f64) {
                const out = try array_mod.initDense(heap, .f64, items.len);
                const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f64);
                for (items, dst) |it, *d| {
                    d.* = if (it.isInt()) value_mod.intToFloat(f64, it.asInt()) else it.asFloat();
                }
                return out;
            }
            if (any_f32) {
                const out = try array_mod.initDense(heap, .f32, items.len);
                const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f32);
                for (items, dst) |it, *d| {
                    d.* = if (it.isInt()) value_mod.intToFloat(f32, it.asInt()) else it.asFloat32();
                }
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
            return out;
        },
        else => return null,
    }
}

pub fn setArrayIndex(heap: *Heap, arr_val: Value, idx: usize, new_elem: Value) KError!Value {
    const hdr = arr_val.asObj();
    const len = array_mod.axis0Len(hdr);
    if (idx >= len) return error.Index;

    // Fast dense rank-2 row replacement when `new_elem` is a conformable same-dtype 1D row
    if (hdr.kind == .dense_array and hdr.rank == 2 and hdr.dtype != .val and hdr.dtype != .bit and isArray(new_elem)) {
        const nh = new_elem.asObj();
        const src_d: *DenseHeader = @fieldParentPtr("header", hdr);
        const cols = src_d.shape.?.dims[1];
        if (nh.rank == 1 and nh.dtype == hdr.dtype and array_mod.arrayLen(nh) == cols) {
            const nd = try array_mod.ensureDense(heap, nh);
            defer heap.releaseHeader(&nd.header);
            const eb = hdr.dtype.elemBytes();
            const row_bytes = cols * eb;
            const out_d: *DenseHeader = if (hdr.isUnique()) blk: {
                heap.retainHeader(hdr);
                break :blk src_d;
            } else blk: {
                const dims = [_]usize{ len, cols };
                const c = try heap.allocDense(hdr.dtype, src_d.len, &dims);
                src_d.syncToHost();
                @memcpy((c.rawBytes() + heap_mod.dense_payload_offset)[0 .. src_d.len * eb], (src_d.rawBytesConst() + heap_mod.dense_payload_offset)[0 .. src_d.len * eb]);
                break :blk c;
            };
            out_d.prepareHostWrite();
            const dst_ptr = out_d.rawBytes() + heap_mod.dense_payload_offset + idx * row_bytes;
            nd.syncToHost();
            const src_ptr = nd.rawBytesConst() + heap_mod.dense_payload_offset;
            @memcpy(dst_ptr[0..row_bytes], src_ptr[0..row_bytes]);
            return Value.obj(&out_d.header);
        }
    }

    const out = try array_mod.initDense(heap, .val, len);
    errdefer heap.release(out);
    const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const slots = dense.payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..len) |i| {
        if (i == idx) {
            slots[i] = heap.retain(new_elem);
        } else {
            slots[i] = try array_mod.getAxis0Item(heap, hdr, i);
        }
    }
    return tightenList(heap, out);
}

pub fn appendAny(heap: *Heap, arr_val: Value, elem: Value) KError!Value {
    const hdr = arr_val.asObj();
    const len = array_mod.axis0Len(hdr);
    const out = try array_mod.initDense(heap, .val, len + 1);
    errdefer heap.release(out);
    const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const slots = dense.payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..len) |i| {
        slots[i] = try array_mod.getAxis0Item(heap, hdr, i);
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
