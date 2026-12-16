const random = @import("random.zig");
const join = @import("join.zig");
const std = @import("std");
const lexer = @import("lexer.zig");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const kernels = @import("kernels.zig");
const blas_mod = @import("blas.zig");
const morsel_mod = @import("morsel.zig");
const table_mod = @import("table.zig");
const render_mod = @import("render.zig");
const gpu_mod = @import("gpu.zig");
const fusion_mod = @import("fusion.zig");
const vm_mod = @import("vm.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const VerbKind = lexer.VerbKind;
const Heap = heap_mod.Heap;
const DType = heap_mod.DType;
const ObjHeader = heap_mod.ObjHeader;
const DenseHeader = heap_mod.DenseHeader;
const StridedView = heap_mod.StridedView;
const DictObj = heap_mod.DictObj;
const TableObj = heap_mod.TableObj;
const Vm = vm_mod.Vm;

const isArray = table_mod.isArray;
const isDict = table_mod.isDict;
const isTable = table_mod.isTable;
const isAtom = table_mod.isAtom;

// ---------------------------------------------------------------------------
// Monadic Verbs
// ---------------------------------------------------------------------------

pub fn evalMonad(vm: *Vm, verb: VerbKind, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (rhs.isObj()) {
        const k = rhs.asObj().kind;
        if (k == .dict or k == .table) {
            switch (verb) {
                .minus, .percent, .tilde, .caret, .underscore => return liftMonadDictTable(vm, verb, rhs),
                else => {},
            }
        }
    }
    return switch (verb) {
        .colon => heap.retain(rhs),
        .plus => monadFlip(vm, rhs),
        .minus => monadNegate(vm, rhs),
        .star => monadFirst(heap, rhs),
        .percent => monadSqrt(vm, rhs),
        .amp => monadWhere(vm, rhs),
        .pipe => monadReverse(heap, rhs),
        .lt => monadGrade(vm, rhs, true),
        .gt => monadGrade(vm, rhs, false),
        .eq => monadGroup(heap, rhs),
        .tilde => monadNot(vm, rhs),
        .bang => monadIota(vm, rhs),
        .comma => table_mod.enlistScalar(heap, rhs),
        .caret => mapNulls(heap, null, rhs),
        .hash => monadCount(heap, rhs),
        .underscore => monadFloorLower(vm, rhs),
        .dollar => monadString(vm, rhs),
        .question => if (rhs.isInt()) random.uniform(vm, rhs.asInt(), 1) else monadUnique(heap, rhs),
        .at => monadType(vm, rhs),
        .dot => monadValue(vm, rhs),
    };
}

noinline fn packHomogeneousColsRange(
    comptime ElemU: type,
    srcs: []const [*]const ElemU,
    dst: [*]ElemU,
    d_cols: usize,
    r_start: usize,
    r_end: usize,
) void {
    if (d_cols == 1) {
        @memcpy(dst[r_start..r_end], srcs[0][r_start..r_end]);
        return;
    }
    if ((ElemU == u32 or ElemU == u64) and d_cols == 2) {
        const s0 = srcs[0];
        const s1 = srcs[1];
        for (r_start..r_end) |r| {
            dst[r * 2] = s0[r];
            dst[r * 2 + 1] = s1[r];
        }
        return;
    }
    if ((ElemU == u32 or ElemU == u64) and d_cols == 4) {
        const s0 = srcs[0];
        const s1 = srcs[1];
        const s2 = srcs[2];
        const s3 = srcs[3];
        for (r_start..r_end) |r| {
            const o = r * 4;
            dst[o] = s0[r];
            dst[o + 1] = s1[r];
            dst[o + 2] = s2[r];
            dst[o + 3] = s3[r];
        }
        return;
    }
    const tile: usize = 64;
    var r0 = r_start;
    while (r0 < r_end) : (r0 += tile) {
        const r1 = @min(r0 + tile, r_end);
        for (r0..r1) |r| {
            const row_out = dst + r * d_cols;
            for (srcs, 0..) |sp, j| row_out[j] = sp[r];
        }
    }
}

fn promoteFlipDType(a: DType, b: DType) DType {
    if (a == b) return a;
    if (a == .f64 or b == .f64) return .f64;
    if (a.isFloat() or b.isFloat()) {
        return if (a == .i64 or b == .i64) .f64 else .f32;
    }
    if (a == .i64 or b == .i64) return .i64;
    if (a == .i32 or b == .i32) return .i32;
    return .i16;
}

noinline fn tryFlipNumericColumnsToDense2D(vm: *Vm, hdr: *const ObjHeader, nrows: usize) KError!?Value {
    if (hdr.kind != .dense_array or nrows == 0) return null;
    const heap = vm.heap;
    const list_d: *const DenseHeader = @fieldParentPtr("header", hdr);
    const rslots = list_d.payloadConst(.val);
    if (!isArray(rslots[0])) return null;
    const h0 = rslots[0].asObj();
    if (h0.rank != 1 or !h0.dtype.isNumeric() or h0.dtype == .bit) return null;
    const cols = array_mod.arrayLen(h0);
    if (cols == 0) return null;

    var target_dt = h0.dtype;
    var same_dt = true;
    for (rslots[1..]) |sv| {
        if (!isArray(sv)) return null;
        const sh = sv.asObj();
        if (sh.rank != 1 or !sh.dtype.isNumeric() or sh.dtype == .bit) return null;
        if (array_mod.arrayLen(sh) != cols) return null;
        if (sh.dtype != target_dt) {
            same_dt = false;
            target_dt = promoteFlipDType(target_dt, sh.dtype);
        }
    }

    const total = std.math.mul(usize, cols, nrows) catch return error.OutOfMemory;
    const col_denses = heap.backing.alloc(*DenseHeader, nrows) catch return error.OutOfMemory;
    var pinned: usize = 0;
    defer {
        for (col_denses[0..pinned]) |cd| heap.releaseHeader(&cd.header);
        heap.backing.free(col_denses);
    }
    for (rslots, 0..) |sv, j| {
        const cd = try array_mod.ensureDense(heap, @constCast(sv.asObj()));
        cd.syncToHost();
        col_denses[j] = cd;
        pinned += 1;
    }

    const dims = [_]usize{ cols, nrows };
    const out_dense = try heap.allocDense(target_dt, total, &dims);
    errdefer heap.releaseHeader(&out_dense.header);

    if (same_dt) {
        switch (target_dt.elemBytes()) {
            inline 1, 2, 4, 8 => |eb| {
                const ElemU = if (eb == 1) u8 else if (eb == 2) u16 else if (eb == 4) u32 else u64;
                const ptrs = heap.backing.alloc([*]const ElemU, nrows) catch return error.OutOfMemory;
                defer heap.backing.free(ptrs);
                for (col_denses, 0..) |cd, j| {
                    ptrs[j] = @ptrCast(@alignCast(cd.rawBytesConst() + heap_mod.dense_payload_offset));
                }
                const dst: [*]ElemU = @ptrCast(@alignCast(out_dense.rawBytes() + heap_mod.dense_payload_offset));
                if ((comptime morsel_mod.supported) and vm.pool != null and total >= 131_072 and cols >= 4096) {
                    const Ctx = struct { srcs: []const [*]const ElemU, dst: [*]ElemU, d_cols: usize };
                    const worker = struct {
                        fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                            packHomogeneousColsRange(ElemU, c.srcs, c.dst, c.d_cols, r.start, r.end);
                        }
                    }.run;
                    const grain = @max(@as(usize, 4096), (cols + 15) / 16);
                    _ = vm.pool.?.run(cols, grain, 8, Ctx{ .srcs = ptrs, .dst = dst, .d_cols = nrows }, worker);
                } else {
                    packHomogeneousColsRange(ElemU, ptrs, dst, nrows, 0, cols);
                }
            },
            else => unreachable,
        }
        return Value.obj(&out_dense.header);
    }

    // Mixed numeric columns: convert column-by-column into `target_dt` without template explosion
    const out_is_flt = target_dt.isFloat();
    for (col_denses, 0..) |cd, j| {
        const cdt = cd.header.dtype;
        for (0..cols) |r| {
            const out_idx = r * nrows + j;
            if (out_is_flt) {
                const vf: f64 = switch (cdt) {
                    .i8 => @floatFromInt(cd.payloadConst(.i8)[r]),
                    .i16 => @floatFromInt(cd.payloadConst(.i16)[r]),
                    .i32 => @floatFromInt(cd.payloadConst(.i32)[r]),
                    .i64 => blk: {
                        const v = cd.payloadConst(.i64)[r];
                        break :blk if (v == value_mod.int_null) std.math.nan(f64) else @floatFromInt(v);
                    },
                    .f16 => @floatCast(cd.payloadConst(.f16)[r]),
                    .bf16 => @floatCast(heap_mod.bf16ToF32(cd.payloadConst(.bf16)[r])),
                    .f32 => @floatCast(cd.payloadConst(.f32)[r]),
                    .f64 => cd.payloadConst(.f64)[r],
                    else => unreachable,
                };
                if (target_dt == .f32) out_dense.payloadMut(.f32)[out_idx] = @floatCast(vf) else out_dense.payloadMut(.f64)[out_idx] = vf;
            } else {
                const vi: i64 = switch (cdt) {
                    .i8 => cd.payloadConst(.i8)[r],
                    .i16 => cd.payloadConst(.i16)[r],
                    .i32 => cd.payloadConst(.i32)[r],
                    .i64 => cd.payloadConst(.i64)[r],
                    else => unreachable,
                };
                switch (target_dt) {
                    .i16 => out_dense.payloadMut(.i16)[out_idx] = @intCast(vi),
                    .i32 => out_dense.payloadMut(.i32)[out_idx] = @intCast(vi),
                    .i64 => out_dense.payloadMut(.i64)[out_idx] = vi,
                    else => unreachable,
                }
            }
        }
    }
    return Value.obj(&out_dense.header);
}

fn monadFlip(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (isDict(rhs)) return table_mod.dictToTable(heap, @fieldParentPtr("header", rhs.asObj()));
    if (isTable(rhs)) return table_mod.tableToDict(heap, @fieldParentPtr("header", rhs.asObj()));
    if (!isArray(rhs)) {
        const row = try table_mod.enlistScalar(heap, rhs);
        defer heap.release(row);
        return table_mod.enlistScalar(heap, row);
    }

    const hdr = rhs.asObj();
    if (hdr.rank == 2) return array_mod.transpose2D(heap, hdr);
    if (hdr.dtype == .val) {
        const nrows = array_mod.arrayLen(hdr);
        if (nrows == 0) return array_mod.initDense(heap, .val, 0);

        // Zero-copy StridedView transpose for contiguous row-major or column-strided flat matrices
        if (hdr.kind == .dense_array) {
            const d: *const DenseHeader = @fieldParentPtr("header", hdr);
            const rslots = d.payloadConst(.val);
            if (rslots[0].isObj() and rslots[0].asObj().kind == .strided_view) {
                const v0: *const StridedView = @fieldParentPtr("header", rslots[0].asObj());
                const dt = v0.header.dtype;
                const cols = v0.len;
                if (cols > 0 and v0.header.rank == 1 and dt != .val and dt != .bit) {
                    const base = v0.base;
                    const start = v0.elem_offset;
                    if (v0.strides[0] == 1) {
                        // Row-major contiguous -> zero-copy column views (stride = cols)
                        var ok = true;
                        for (rslots[1..], 1..) |sv, r| {
                            if (!sv.isObj() or sv.asObj().kind != .strided_view) {
                                ok = false;
                                break;
                            }
                            const vr: *const StridedView = @fieldParentPtr("header", sv.asObj());
                            if (vr.base != base or vr.len != cols or vr.strides[0] != 1 or vr.elem_offset != start + r * cols) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            const out = try array_mod.initDense(heap, .val, cols);
                            errdefer heap.release(out);
                            const col_slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
                            @memset(col_slots, Value.nil());
                            const stride_c: isize = @intCast(cols);
                            for (0..cols) |c| {
                                const view = try heap.allocStrided(base, start + c, nrows, &.{nrows}, &.{stride_c});
                                col_slots[c] = Value.obj(&view.header);
                            }
                            return out;
                        }
                    } else if (v0.strides[0] == @as(isize, @intCast(nrows))) {
                        // Column-strided transposed -> restore zero-copy row-major views (stride = 1)
                        var ok = true;
                        for (rslots[1..], 1..) |sv, r| {
                            if (!sv.isObj() or sv.asObj().kind != .strided_view) {
                                ok = false;
                                break;
                            }
                            const vr: *const StridedView = @fieldParentPtr("header", sv.asObj());
                            if (vr.base != base or vr.len != cols or vr.strides[0] != v0.strides[0] or vr.elem_offset != start + r) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            const out = try array_mod.initDense(heap, .val, cols);
                            errdefer heap.release(out);
                            const col_slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
                            @memset(col_slots, Value.nil());
                            for (0..cols) |c| {
                                const view = try heap.allocStrided(base, start + c * nrows, nrows, &.{nrows}, &.{1});
                                col_slots[c] = Value.obj(&view.header);
                            }
                            return out;
                        }
                    }
                }
            }
        }

        // Fast contiguous [N, D] rank-2 DenseHeader pack for rectangular lists of 1D numeric columns
        if (try tryFlipNumericColumnsToDense2D(vm, hdr, nrows)) |mat_val| {
            return mat_val;
        }

        // Check rectangular list of arrays -> transpose into list of columns
        var ncols: ?usize = null;
        for (0..nrows) |r| {
            const row = try array_mod.getElement(heap, hdr, r);
            defer heap.release(row);
            if (isArray(row)) {
                const n = array_mod.arrayLen(row.asObj());
                if (ncols) |c| {
                    if (c != n and n != 1 and c != 1) return error.Length;
                    if (n > c) ncols = n;
                } else {
                    ncols = n;
                }
            }
        }
        const cols = ncols orelse return table_mod.enlistScalar(heap, rhs);
        const out = try array_mod.initDense(heap, .val, cols);
        errdefer heap.release(out);
        const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
        const col_slots = od.payloadMut(.val);
        @memset(col_slots, Value.nil());

        for (0..cols) |c| {
            const col = try array_mod.initDense(heap, .val, nrows);
            errdefer heap.release(col);
            const cd: *DenseHeader = @fieldParentPtr("header", col.asObj());
            const slots = cd.payloadMut(.val);
            @memset(slots, Value.nil());
            for (0..nrows) |r| {
                const row = try array_mod.getElement(heap, hdr, r);
                defer heap.release(row);
                if (isArray(row)) {
                    const rlen = array_mod.arrayLen(row.asObj());
                    slots[r] = try array_mod.getElement(heap, row.asObj(), if (rlen == 1) 0 else c);
                } else {
                    slots[r] = heap.retain(row);
                }
            }
            col_slots[c] = try table_mod.tightenList(heap, col);
        }
        return out;
    }
    // 1D flat vector: `+3 4 5` -> `,3 4 5`
    return table_mod.enlistScalar(heap, rhs);
}

fn monadNegate(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (rhs.isInt()) {
        const v = rhs.asInt();
        if (v == value_mod.int_null) return heap.intValue(v);
        const r = @subWithOverflow(@as(i64, 0), v);
        if (r[1] != 0) return error.Domain;
        return heap.intValue(r[0]);
    }
    if (rhs.isFloat()) return Value.float(-rhs.asFloat());
    if (rhs.isBool()) return Value.inlineInt(-@as(i64, @intFromBool(rhs.asBool())));
    if (rhs.isChar()) return Value.inlineInt(-@as(i64, @as(i8, @bitCast(rhs.asChar()))));
    if (isArray(rhs)) {
        const hdr = rhs.asObj();
        if (hdr.dtype.isNumeric()) {
            return kernels.binaryArrayScalar(heap, .sub, hdr, Value.inlineInt(0), true);
        }
        if (hdr.dtype == .u8) {
            const len = array_mod.arrayLen(hdr);
            const out = try array_mod.initDense(heap, .i16, len);
            errdefer heap.release(out);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i16);
            for (0..len) |i| {
                const c = (try array_mod.getElement(heap, hdr, i)).asChar();
                dst[i] = -@as(i16, @as(i8, @bitCast(c)));
            }
            return out;
        }
        if (hdr.dtype == .val) return mapListMonad(vm, .minus, hdr);
    }
    return error.Type;
}

fn monadFirst(heap: *Heap, rhs: Value) KError!Value {
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        return monadFirst(heap, d.values);
    }
    if (isTable(rhs)) {
        const t: *const TableObj = @fieldParentPtr("header", rhs.asObj());
        if (table_mod.tableRowCount(t) == 0) return error.Index;
        return table_mod.tableLookup(heap, t, Value.inlineInt(0));
    }
    if (isArray(rhs)) {
        const hdr = rhs.asObj();
        if (array_mod.axis0Len(hdr) == 0) return itemFill(heap, hdr);
        return array_mod.getAxis0Item(heap, hdr, 0);
    }
    return heap.retain(rhs);
}

fn monadSqrt(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (rhs.isFloat()) {
        if (rhs.tag() == .float32) {
            const x = rhs.asFloat32();
            return Value.float32(if (x < 0) std.math.nan(f32) else @sqrt(x));
        }
        const x = rhs.asFloat();
        return Value.float(if (x < 0) value_mod.floatNull() else @sqrt(x));
    }
    if (rhs.isInt()) {
        const x: f64 = @floatFromInt(rhs.asInt());
        return Value.float(if (x < 0) value_mod.floatNull() else @sqrt(x));
    }
    if (rhs.isBool()) return Value.float(if (rhs.asBool()) 1.0 else 0.0);
    if (rhs.isChar()) {
        const x: f64 = @floatFromInt(@as(i8, @bitCast(rhs.asChar())));
        return Value.float(if (x < 0) value_mod.floatNull() else @sqrt(x));
    }
    if (isArray(rhs)) {
        const hdr = rhs.asObj();
        if (hdr.dtype == .val) return mapListMonad(vm, .percent, hdr);
        if (hdr.dtype.isNumeric() or hdr.dtype == .u8) {
            const len = array_mod.arrayLen(hdr);
            var scratch: [1]usize = undefined;
            const dims = array_mod.arrayDims(hdr, &scratch);
            const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;

            if (hdr.dtype == .f32 or hdr.dtype.isHalfFloat()) {
                const can_reuse = hdr.dtype == .f32 and hdr.kind == .dense_array and hdr.isUnique();
                const out: *DenseHeader = if (can_reuse) blk: {
                    heap.retainHeader(hdr);
                    break :blk @fieldParentPtr("header", hdr);
                } else try heap.allocDense(.f32, len, out_dims);
                errdefer heap.releaseHeader(&out.header);
                // Keep resident f32 inputs on the device for standalone unary percent.
                if (comptime gpu_mod.is_gpu_host) {
                    if (hdr.kind == .dense_array and hdr.dtype == .f32 and
                        (hdr.flags.gpu_cached or (len >= 65_536 and (vm.gpu_mode == .metal or len >= gpu_mod.default_unary_min_len))))
                    {
                        if (vm.ensureGpu()) |g| {
                            const src: *const DenseHeader = @fieldParentPtr("header", hdr);
                            if ((hdr.flags.gpu_cached or len >= g.unary_min_len) and g.unaryF32Resident(.sqrt, src, out, len))
                                return Value.obj(&out.header);
                        }
                    }
                }
                const dst = out.payloadMut(.f32);
                if (array_mod.contiguousSlice(.f32, hdr)) |src| {
                    if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                        const Ctx = struct { src: []const f32, dst: []f32 };
                        const worker = struct {
                            fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                blas_mod.simdSqrtF32(c.src[r.start..r.end], c.dst[r.start..r.end]);
                            }
                        }.run;
                        _ = vm.pool.?.run(len, morsel_mod.default_grain, 8, Ctx{ .src = src, .dst = dst }, worker);
                    } else {
                        blas_mod.simdSqrtF32(src, dst);
                    }
                } else {
                    var buf: [kernels.chunk_len]f32 = undefined;
                    var base: usize = 0;
                    while (base < len) : (base += kernels.chunk_len) {
                        const cnt = @min(kernels.chunk_len, len - base);
                        kernels.loadChunk(f32, hdr, base, buf[0..cnt]);
                        blas_mod.simdSqrtF32(buf[0..cnt], dst[base .. base + cnt]);
                    }
                }
                return Value.obj(&out.header);
            }

            const can_reuse = hdr.dtype == .f64 and hdr.kind == .dense_array and hdr.isUnique();
            const out: *DenseHeader = if (can_reuse) blk: {
                heap.retainHeader(hdr);
                break :blk @fieldParentPtr("header", hdr);
            } else try heap.allocDense(.f64, len, out_dims);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(.f64);
            if (array_mod.contiguousSlice(.f64, hdr)) |src| {
                if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                    const Ctx = struct { src: []const f64, dst: []f64 };
                    const worker = struct {
                        fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                            blas_mod.simdSqrtF64(c.src[r.start..r.end], c.dst[r.start..r.end]);
                        }
                    }.run;
                    _ = vm.pool.?.run(len, morsel_mod.default_grain, 8, Ctx{ .src = src, .dst = dst }, worker);
                } else {
                    blas_mod.simdSqrtF64(src, dst);
                }
            } else if (hdr.dtype == .u8) {
                const d_u8 = try array_mod.ensureDense(heap, @constCast(hdr));
                defer heap.releaseHeader(&d_u8.header);
                const bytes = d_u8.payloadConst(.u8);
                var buf: [kernels.chunk_len]f64 = undefined;
                var base: usize = 0;
                while (base < len) : (base += kernels.chunk_len) {
                    const cnt = @min(kernels.chunk_len, len - base);
                    for (bytes[base .. base + cnt], buf[0..cnt]) |b, *f| f.* = @floatFromInt(@as(i8, @bitCast(b)));
                    blas_mod.simdSqrtF64(buf[0..cnt], dst[base .. base + cnt]);
                }
            } else {
                if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                    const Ctx = struct { hdr: *const ObjHeader, dst: []f64 };
                    const worker = struct {
                        fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                            var buf: [kernels.chunk_len]f64 = undefined;
                            var base: usize = r.start;
                            while (base < r.end) : (base += kernels.chunk_len) {
                                const cnt = @min(kernels.chunk_len, r.end - base);
                                kernels.loadChunk(f64, c.hdr, base, buf[0..cnt]);
                                blas_mod.simdSqrtF64(buf[0..cnt], c.dst[base .. base + cnt]);
                            }
                        }
                    }.run;
                    _ = vm.pool.?.run(len, morsel_mod.default_grain, 8, Ctx{ .hdr = hdr, .dst = dst }, worker);
                } else {
                    var buf: [kernels.chunk_len]f64 = undefined;
                    var base: usize = 0;
                    while (base < len) : (base += kernels.chunk_len) {
                        const cnt = @min(kernels.chunk_len, len - base);
                        kernels.loadChunk(f64, hdr, base, buf[0..cnt]);
                        blas_mod.simdSqrtF64(buf[0..cnt], dst[base .. base + cnt]);
                    }
                }
            }
            return Value.obj(&out.header);
        }
    }
    return error.Type;
}

fn monadWhere(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (rhs.isInt()) {
        const n = rhs.asInt();
        if (n < 0) return error.Domain;
        return table_mod.repeatScalar(heap, Value.inlineInt(0), @intCast(n));
    }
    if (rhs.isBool()) {
        return array_mod.initDense(heap, .i32, if (rhs.asBool()) 1 else 0);
    }
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        const idxs = try monadWhere(vm, d.values);
        defer heap.release(idxs);
        return gatherKeys(heap, d.keys, idxs);
    }
    if (!isArray(rhs)) return error.Type;
    const hdr = rhs.asObj();
    if (hdr.dtype == .bit) return kernels.whereBitMaskWithPool(heap, vm.pool, hdr);
    if (hdr.dtype.isSignedInt()) return kernels.whereIntCounts(heap, hdr);
    return error.Type;
}

fn monadReverse(heap: *Heap, rhs: Value) KError!Value {
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        const rk = try monadReverse(heap, d.keys);
        defer heap.release(rk);
        const rv = try monadReverse(heap, d.values);
        defer heap.release(rv);
        const out = try heap.allocDict(rk, rv);
        return Value.obj(&out.header);
    }
    if (isTable(rhs)) {
        const t: *const TableObj = @fieldParentPtr("header", rhs.asObj());
        return table_mod.mapTableColumns(heap, t, heap, struct {
            fn f(h: *Heap, col: Value) KError!Value {
                return monadReverse(h, col);
            }
        }.f);
    }
    if (isArray(rhs)) return array_mod.reverseAxis0(heap, rhs.asObj());
    if (isAtom(rhs)) return heap.retain(rhs);
    return error.Type;
}

fn monadGrade(vm: *Vm, rhs: Value, ascending: bool) KError!Value {
    const heap = vm.heap;
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        const order = try monadGrade(vm, d.values, ascending);
        defer heap.release(order);
        return gatherKeys(heap, d.keys, order);
    }
    if (isTable(rhs)) {
        return gradeTable(vm, @fieldParentPtr("header", rhs.asObj()), ascending);
    }
    if (!isArray(rhs)) return error.Type;
    const hdr = rhs.asObj();
    if (hdr.rank == 1 and hdr.dtype != .val and hdr.dtype != .sym) {
        return kernels.gradeVectorWithPool(heap, vm.pool, hdr, ascending);
    }
    // Fallback grade for `.val`, and rank >= 2 arrays (lexicographic row grade, e.g. `<+p` in Schulze method)
    const len = array_mod.axis0Len(hdr);
    const out = try array_mod.initDense(heap, .i32, len);
    errdefer heap.release(out);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i32);
    for (dst, 0..) |*slot, i| slot.* = @intCast(i);
    // Lexicographic grade for `.val` lists and rank >= 2 matrices (e.g. `<+p` in Schulze method)
    if (hdr.dtype == .val) {
        const dense = try array_mod.ensureDense(heap, @constCast(hdr));
        defer heap.releaseHeader(&dense.header);
        const items = dense.payloadConst(.val);
        try mergeSortValueIndices(vm, items, dst, ascending);
        return out;
    }
    if (hdr.rank >= 2 or hdr.dtype == .sym) {
        var rows_list = try table_mod.ValListBuilder.init(heap, len);
        defer rows_list.deinit();
        for (0..len) |r| rows_list.slots[r] = try array_mod.getAxis0Item(heap, hdr, r);
        try mergeSortValueIndices(vm, rows_list.slots, dst, ascending);
        return out;
    }
    return error.Type;
}

/// Compact stable bottom-up merge sort for index vectors (~1 KB code vs ~12 KB `std.sort.block`).
noinline fn mergeSortIndicesBy(
    heap: *Heap,
    dst: []i32,
    ascending: bool,
    ctx: *const anyopaque,
    cmp: *const fn (*const anyopaque, usize, usize) std.math.Order,
) KError!void {
    const len = dst.len;
    if (len <= 1) return;
    const run: usize = 16;
    var start: usize = 0;
    while (start < len) : (start += run) {
        const end = @min(len, start + run);
        var i = start + 1;
        while (i < end) : (i += 1) {
            const key_idx = dst[i];
            var j = i;
            while (j > start) : (j -= 1) {
                const ord = cmp(ctx, @intCast(dst[j - 1]), @intCast(key_idx));
                const greater = if (ascending) ord == .gt else ord == .lt;
                if (!greater) break;
                dst[j] = dst[j - 1];
            }
            dst[j] = key_idx;
        }
    }
    if (len <= run) return;

    const tmp = heap.backing.alloc(i32, len) catch return error.OutOfMemory;
    defer heap.backing.free(tmp);

    var src_buf: []i32 = dst;
    var dst_buf: []i32 = tmp;
    var width: usize = run;
    while (width < len) : (width *= 2) {
        var left: usize = 0;
        while (left < len) : (left += width * 2) {
            const mid = @min(len, left + width);
            const right = @min(len, left + width * 2);
            var a = left;
            var b = mid;
            var k = left;
            while (a < mid and b < right) : (k += 1) {
                const ord = cmp(ctx, @intCast(src_buf[a]), @intCast(src_buf[b]));
                const take_left = if (ascending) ord != .gt else ord != .lt;
                if (take_left) {
                    dst_buf[k] = src_buf[a];
                    a += 1;
                } else {
                    dst_buf[k] = src_buf[b];
                    b += 1;
                }
            }
            while (a < mid) : ({
                a += 1;
                k += 1;
            }) dst_buf[k] = src_buf[a];
            while (b < right) : ({
                b += 1;
                k += 1;
            }) dst_buf[k] = src_buf[b];
        }
        const swap = src_buf;
        src_buf = dst_buf;
        dst_buf = swap;
    }
    if (src_buf.ptr != dst.ptr) @memcpy(dst, src_buf);
}

fn mergeSortValueIndices(vm: *Vm, items: []const Value, dst: []i32, ascending: bool) KError!void {
    const heap = vm.heap;
    const Ctx = struct { vm: *Vm, items: []const Value };
    const ctx = Ctx{ .vm = vm, .items = items };
    return mergeSortIndicesBy(heap, dst, ascending, @ptrCast(&ctx), struct {
        fn cmp(raw: *const anyopaque, a: usize, b: usize) std.math.Order {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            return compareValuesLex(c.vm, c.items[a], c.items[b]);
        }
    }.cmp);
}

pub fn compareValuesLex(vm: *Vm, a: Value, b: Value) std.math.Order {
    const heap = vm.heap;
    if (a.raw == b.raw) return .eq;
    if (a.isInt() and b.isInt()) return std.math.order(a.asInt(), b.asInt());
    if (a.isFloat() and b.isFloat()) return std.math.order(a.asFloat(), b.asFloat());
    if (a.isInt() and b.isFloat()) return std.math.order(@as(f64, @floatFromInt(a.asInt())), b.asFloat());
    if (a.isFloat() and b.isInt()) return std.math.order(a.asFloat(), @as(f64, @floatFromInt(b.asInt())));
    if (a.isChar() and b.isChar()) return std.math.order(a.asChar(), b.asChar());
    if (a.isBool()) return compareValuesLex(vm, Value.inlineInt(@intFromBool(a.asBool())), b);
    if (b.isBool()) return compareValuesLex(vm, a, Value.inlineInt(@intFromBool(b.asBool())));
    if (a.isSym() and b.isSym()) return std.mem.order(u8, vm.symbols.nameOf(a.asSym()), vm.symbols.nameOf(b.asSym()));
    if (isArray(a) and isArray(b)) {
        const ah = a.asObj();
        const bh = b.asObj();
        const alen = array_mod.axis0Len(ah);
        const blen = array_mod.axis0Len(bh);
        const n = @min(alen, blen);
        for (0..n) |i| {
            const ea = array_mod.getAxis0Item(heap, ah, i) catch return .eq;
            defer heap.release(ea);
            const eb = array_mod.getAxis0Item(heap, bh, i) catch return .eq;
            defer heap.release(eb);
            const ord = compareValuesLex(vm, ea, eb);
            if (ord != .eq) return ord;
        }
        return std.math.order(alen, blen);
    }
    return std.math.order(@backingInt(a.tag()), @backingInt(b.tag()));
}

/// O(N) hash / 256-LUT `=x` (group): returns Dict mapping unique elements -> `i32` index vectors,
/// or on non-negative integer scalar `n`, returns `n x n` unit/identity matrix.
fn monadGroup(heap: *Heap, rhs: Value) KError!Value {
    if (isTable(rhs)) return tableGroups(heap, rhs, .group);
    if (rhs.isInt()) {
        const n_i = rhs.asInt();
        if (n_i < 0) return error.Domain;
        const n: usize = @intCast(n_i);
        const out = try array_mod.initDense(heap, .val, n);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..n) |r| {
            const row = try array_mod.initDense(heap, .i8, n);
            const rdst = @as(*DenseHeader, @fieldParentPtr("header", row.asObj())).payloadMut(.i8);
            @memset(rdst, 0);
            rdst[r] = 1;
            slots[r] = row;
        }
        return out;
    }
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        const grp = try monadGroup(heap, d.values);
        defer heap.release(grp);
        const gd: *const DictObj = @fieldParentPtr("header", grp.asObj());
        const ng = array_mod.arrayLen(gd.keys.asObj());
        const new_vals = try array_mod.initDense(heap, .val, ng);
        errdefer heap.release(new_vals);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", new_vals.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..ng) |i| {
            const idxs = try array_mod.getElement(heap, gd.values.asObj(), i);
            defer heap.release(idxs);
            slots[i] = try gatherKeys(heap, d.keys, idxs);
        }
        const out = try heap.allocDict(gd.keys, new_vals);
        heap.release(new_vals);
        return Value.obj(&out.header);
    }
    if (!isArray(rhs)) return error.Type;
    const hdr = rhs.asObj();
    const len = array_mod.axis0Len(hdr);

    if (len == 0) {
        const groups = try array_mod.emptyWithPrototype(heap, try array_mod.initDense(heap, .i64, 0));
        defer heap.release(groups);
        return table_mod.makeDict(heap, rhs, groups);
    }
    // Fast 2-pass direct-indexed counting group for 1D 8-bit (`i8`/`u8`) and small-range (`<= 4096`) `i32`/`sym`/`i64`
    if (len > 0 and hdr.rank == 1) {
        if (try groupDirectFast(heap, hdr)) |dict_val| return dict_val;
        switch (hdr.dtype) {
            .i16, .i32, .i64, .f32, .f64, .sym => return groupHashNumeric(heap, hdr),
            else => {},
        }
    }
    if (hdr.kind == .string_array) return stringGroups(heap, hdr, .group);
    return groupItems(heap, hdr, .group);
}

// Distinct, group, counts and reductions share a streaming string index.
// Only group and explicit classification need a per-row buffer.
const StringGroups = struct {
    sa: *const heap_mod.StringArray,
    map: std.StringHashMapUnmanaged(u32) = .empty,
    rows: std.ArrayListUnmanaged(usize) = .empty,
    bytes: usize = 0,
    previous: ?[]const u8 = null,
    last: u32 = 0,

    noinline fn id(self: *StringGroups, arena: std.mem.Allocator, i: usize) KError!u32 {
        const s = self.sa.sliceAt(i);
        if (self.previous) |prev| if (std.mem.eql(u8, s, prev)) return self.last;
        const entry = try self.map.getOrPut(arena, s);
        if (!entry.found_existing) {
            entry.value_ptr.* = @intCast(self.rows.items.len);
            try self.rows.append(arena, i);
            self.bytes += s.len;
        }
        self.previous = s;
        self.last = entry.value_ptr.*;
        return self.last;
    }

    fn keys(self: *StringGroups, heap: *Heap) KError!Value {
        const out = try heap.allocStringArray(self.rows.items.len, self.bytes);
        var pos: usize = 0;
        out.offsets[0] = 0;
        for (self.rows.items, 0..) |row, i| {
            const s = self.sa.sliceAt(row);
            @memcpy(out.bytes[pos..][0..s.len], s);
            pos += s.len;
            out.offsets[i + 1] = @intCast(pos);
        }
        return Value.obj(&out.header);
    }
};

fn stringGroups(heap: *Heap, hdr: *const ObjHeader, op: GroupOp) KError!Value {
    var scratch = std.heap.ArenaAllocator.init(heap.backing);
    defer scratch.deinit();
    const arena = scratch.allocator();
    var index = StringGroups{ .sa = @fieldParentPtr("header", hdr) };
    const n = index.sa.len;
    if (op != .reduce and op != .count) {
        const keep_ids = op == .group or op == .classify;
        const ids = try arena.alloc(u32, if (keep_ids) n else 0);
        for (0..n) |i| {
            const id = try index.id(arena, i);
            if (keep_ids) ids[i] = id;
        }
        if (op == .cardinality) return heap.intValue(@intCast(index.rows.items.len));
        if (op == .classify) return array_mod.fromSlice(heap, .i32, @ptrCast(ids));
        const keys = try index.keys(heap);
        if (op == .unique) return keys;
        defer heap.release(keys);
        return groupedResult(heap, arena, keys, ids, index.rows.items.len, op);
    }
    const vals = switch (op == .reduce and op.reduce.values.dtype.isFloat()) {
        inline else => |float| blk: {
            const T = if (float) f64 else i64;
            var acc: std.ArrayListUnmanaged(T) = .empty;
            var buf: [kernels.chunk_len]T = undefined;
            var start: usize = 0;
            while (start < n) : (start += buf.len) {
                const chunk = buf[0..@min(buf.len, n - start)];
                if (op == .count) @memset(chunk, 1) else kernels.loadChunk(T, op.reduce.values, start, chunk);
                for (chunk, start..) |v, i| {
                    const id = try index.id(arena, i);
                    if (id == acc.items.len) try acc.append(arena, v) else acc.items[id] = try combineGroup(T, if (op == .count) .sum else op.reduce.op, acc.items[id], v);
                }
            }
            break :blk if (float) try packFloatResults(heap, op.reduce.values.dtype, acc.items) else try packTightInts(heap, acc.items);
        },
    };
    defer heap.release(vals);
    const keys = try index.keys(heap);
    defer heap.release(keys);
    return table_mod.makeDict(heap, keys, vals);
}

// Structural keys for boxed lists and matrix rows. Hash leading-axis
// items recursively so views and equivalent boxed rows probe the same
// slots. A hash hit is never sufficient evidence of equality.
fn itemHash(heap: *Heap, v: Value) KError!u64 {
    if (v.isBool()) return canonicalValueKey(Value.inlineInt(@intFromBool(v.asBool()))).?;
    if (canonicalValueKey(v)) |key| return key;
    if (!isArray(v)) return 0;
    const h = v.asObj();
    var hash: u64 = array_mod.axis0Len(h);
    for (0..array_mod.axis0Len(h)) |i| {
        const cell = try array_mod.getAxis0Item(heap, h, i);
        defer heap.release(cell);
        hash = (hash ^ try itemHash(heap, cell)) *% 0x9e3779b97f4a7c15;
        hash ^= hash >> 32;
    }
    return hash;
}

const ItemIndex = struct {
    slots: []u32,
    first: []u32,
    source: *const ObjHeader,
    len: usize = 0,
    const empty = std.math.maxInt(u32);

    fn init(alloc: std.mem.Allocator, source: *const ObjHeader) KError!ItemIndex {
        const n = array_mod.axis0Len(source);
        if (n > std.math.maxInt(i32)) return error.Length;
        const cap = std.math.ceilPowerOfTwo(usize, n + n / 2 + 1) catch return error.OutOfMemory;
        const slots = try alloc.alloc(u32, cap);
        @memset(slots, empty);
        return .{ .slots = slots, .first = try alloc.alloc(u32, n), .source = source };
    }
    fn probe(self: ItemIndex, heap: *Heap, x: Value) KError!*u32 {
        const hash = (try itemHash(heap, x)) *% 0x9e3779b97f4a7c15;
        const mask = self.slots.len - 1;
        var pos = @as(usize, @truncate(hash ^ (hash >> 32))) & mask;
        while (self.slots[pos] != empty) : (pos = (pos + 1) & mask) {
            const prev = try array_mod.getAxis0Item(heap, self.source, self.first[self.slots[pos]]);
            defer heap.release(prev);
            if (try deepMatch(heap, prev, x)) break;
        }
        return &self.slots[pos];
    }
    fn build(self: *ItemIndex, heap: *Heap, ids: ?[]u32) KError!void {
        for (0..self.first.len) |i| {
            const x = try array_mod.getAxis0Item(heap, self.source, i);
            defer heap.release(x);
            const slot = try self.probe(heap, x);
            if (slot.* == empty) {
                slot.* = @intCast(self.len);
                self.first[self.len] = @intCast(i);
                self.len += 1;
            }
            if (ids) |dst| dst[i] = slot.*;
        }
    }
};

fn groupItems(heap: *Heap, hdr: *const ObjHeader, op: GroupOp) KError!Value {
    var scratch = std.heap.ArenaAllocator.init(heap.backing);
    defer scratch.deinit();
    const arena = scratch.allocator();
    var index = try ItemIndex.init(arena, hdr);
    const keep_ids = op != .unique and op != .cardinality;
    const ids = try arena.alloc(u32, if (keep_ids) index.first.len else 0);
    try index.build(heap, if (keep_ids) ids else null);
    if (op == .cardinality) return heap.intValue(@intCast(index.len));
    if (op == .classify) return array_mod.fromSlice(heap, .i32, @ptrCast(ids));
    const keys = blk: {
        const raw = try array_mod.initDense(heap, .val, index.len);
        errdefer heap.release(raw);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", raw.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (index.first[0..index.len], slots) |row, *k| k.* = try array_mod.getAxis0Item(heap, hdr, row);
        break :blk try table_mod.tightenList(heap, raw);
    };
    if (op == .unique) return keys;
    defer heap.release(keys);
    return groupedResult(heap, arena, keys, ids, index.len, op);
}

noinline fn groupDirectFast(heap: *Heap, hdr: *const ObjHeader) KError!?Value {
    return switch (hdr.dtype) {
        inline .u8, .i8 => |dt| groupDirectTyped(heap, dt, 256, hdr, true),
        inline .i32, .sym, .i64 => |dt| groupDirectTyped(heap, dt, 4096, hdr, false),
        else => null,
    };
}

noinline fn groupHashNumeric(heap: *Heap, hdr: *const ObjHeader) KError!Value {
    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);
    const len = dense.len;
    var scratch_state = std.heap.ArenaAllocator.init(heap.backing);
    defer scratch_state.deinit();
    const scratch = scratch_state.allocator();

    const row_gid = scratch.alloc(u32, len) catch return error.OutOfMemory;
    var map = try kernels.KeyIndex.init(heap.backing, dense, .groups);
    defer map.deinit(heap.backing);
    var counts: std.ArrayListUnmanaged(u32) = .empty;
    var first_idx: std.ArrayListUnmanaged(u32) = .empty;

    for (0..len) |i| {
        const next_id: u32 = @intCast(counts.items.len);
        const id = try map.groupId(heap.backing, i, first_idx.items);
        row_gid[i] = id;
        if (id == next_id) {
            try counts.append(scratch, 1);
            try first_idx.append(scratch, @intCast(i));
        } else {
            counts.items[id] += 1;
        }
    }

    const keys_val = try buildTypedKeysFromIndices(heap, &dense.header, first_idx.items);
    defer heap.release(keys_val);

    const vals_val = try groupIndices(heap, scratch, row_gid, counts.items);
    defer heap.release(vals_val);
    return table_mod.makeDict(heap, keys_val, vals_val);
}

fn groupIndices(heap: *Heap, scratch: std.mem.Allocator, row_gid: []const u32, counts: []const u32) KError!Value {
    const n_unique = counts.len;
    const vals_val = try array_mod.initDense(heap, .val, n_unique);
    errdefer heap.release(vals_val);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals_val.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    const bucket_ptrs = scratch.alloc([*]i32, n_unique) catch return error.OutOfMemory;
    for (0..n_unique) |g| {
        const b = try array_mod.initDense(heap, .i32, counts[g]);
        vslots[g] = b;
        bucket_ptrs[g] = @as(*DenseHeader, @fieldParentPtr("header", b.asObj())).payloadMut(.i32).ptr;
    }

    for (row_gid, 0..) |gid, i| {
        const cur = &bucket_ptrs[gid];
        cur.*[0] = @intCast(i);
        cur.* += 1;
    }

    return vals_val;
}

const GroupOp = union(enum) {
    group,
    count,
    unique,
    cardinality,
    classify,
    reduce: struct { op: GroupAggOp, values: *const ObjHeader },
};

noinline fn classifySparse(heap: *Heap, dense: *const DenseHeader, dst: []i32) KError!void {
    const index = try kernels.KeyIndex.init(heap.backing, dense, .rows);
    defer index.deinit(heap.backing);
    var next: i32 = 0;
    for (dst, 0..) |*d, i| {
        const first = index.firstRow(i);
        if (first == i) {
            d.* = next;
            next += 1;
        } else d.* = dst[first];
    }
}

pub fn classify(heap: *Heap, val: Value) KError!Value {
    if (isTable(val)) return tableGroups(heap, val, .classify);
    if (isArray(val)) {
        const h = val.asObj();
        if (h.kind == .string_array) return stringGroups(heap, h, .classify);
        if (h.rank == 2 and h.dtype != .val and array_mod.axis0Len(h) != 0) return groupItems(heap, h, .classify);
        // Size-optimized builds reuse the typed unique and find kernels below.
        if ((comptime @import("builtin").mode != .small) and h.rank == 1 and h.kind == .dense_array and array_mod.arrayLen(h) > 0) switch (h.dtype) {
            inline .i16, .i32, .i64, .sym, .f64, .f32 => |dt| {
                const dense: *const DenseHeader = @fieldParentPtr("header", h);
                dense.syncToHost();
                // Repeated rows read their ID from the output itself.
                if (dense.len > std.math.maxInt(i32)) return error.Length;
                const out = try heap.allocDense(.i32, dense.len, null);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(.i32);
                if (comptime dt != .f32) {
                    if (kernels.CompactKeys.from(dense.payloadConst(dt), 65535)) |bins| {
                        const slots = try heap.backing.alloc(i32, bins.count);
                        defer heap.backing.free(slots);
                        @memset(slots, -1);
                        var next: i32 = 0;
                        for (dense.payloadConst(dt), dst) |x, *d| {
                            const slot = &slots[bins.index(x)];
                            if (slot.* < 0) {
                                slot.* = next;
                                next += 1;
                            }
                            d.* = slot.*;
                        }
                        return Value.obj(&out.header);
                    }
                }
                try classifySparse(heap, dense, dst);
                return Value.obj(&out.header);
            },
            else => {},
        };
    }
    const keys = try monadUnique(heap, val);
    defer heap.release(keys);
    return dyadFind(heap, keys, val);
}

// Scoped to one straight-line run of direct reductions. Retain the source
// for identity checks and to prevent in-place mutation between reductions.
// Group IDs have a separate lifetime from the classifier's hash scratch.
pub const TableGroups = struct {
    source: Value = Value.nil(),
    keys: Value = Value.nil(),
    ids: []u32 = &.{},

    pub noinline fn clear(self: *TableGroups, heap: *Heap) void {
        if (self.source.isNil()) return;
        heap.release(self.source);
        heap.release(self.keys);
        heap.backing.free(self.ids);
        self.* = .{};
    }
};

fn tableGroups(heap: *Heap, val: Value, op: GroupOp) KError!Value {
    return tableGroupsWithReuse(heap, val, op, null, false);
}

fn tableGroupsWithReuse(heap: *Heap, val: Value, op: GroupOp, cache: ?*TableGroups, keep: bool) KError!Value {
    var scratch = std.heap.ArenaAllocator.init(heap.backing);
    defer scratch.deinit();
    const arena = scratch.allocator();
    if (cache) |c| {
        if (c.source.raw == val.raw) {
            const n = table_mod.tableRowCount(@fieldParentPtr("header", c.keys.asObj()));
            return groupedResult(heap, arena, c.keys, c.ids, n, op);
        }
        c.clear(heap);
    }
    const groups = try join.classifyRows(arena, if (keep) heap.backing else arena, heap, val);
    if (keep) {
        cache.?.ids = groups.ids;
        cache.?.source = heap.retain(val);
    }
    if (op == .cardinality) return heap.intValue(@intCast(groups.reps.len));
    if (op == .classify) return array_mod.fromSlice(heap, .i32, @ptrCast(groups.ids));
    const idx = try array_mod.fromSlice(heap, .i32, groups.reps);
    defer heap.release(idx);
    const keys = try table_mod.tableLookup(heap, @fieldParentPtr("header", val.asObj()), idx);
    if (op == .unique) return keys;
    defer heap.release(keys);
    if (keep) cache.?.keys = heap.retain(keys);
    return groupedResult(heap, arena, keys, groups.ids, groups.reps.len, op);
}

// With at most 2^31 - 1 rows all partial sums of i32 inputs fit i64.
inline fn combineI32(comptime op: GroupAggOp, x: i64, y: i64) i64 {
    return switch (op) {
        .sum => x + y,
        .min => @min(x, y),
        .max => @max(x, y),
    };
}

fn groupedResult(heap: *Heap, arena: std.mem.Allocator, keys: Value, ids: []const u32, n: usize, op: GroupOp) KError!Value {
    if (op == .reduce) {
        const v = op.reduce.values;
        // A grouped flag sum only needs the set bits. The final physical
        // word can include bits outside a contiguous slice.
        if (op.reduce.op == .sum) {
            if (array_mod.contiguousSlice(.bit, v)) |words| {
                const acc = try arena.alloc(i64, n);
                @memset(acc, 0);
                for (words, 0..) |word, wi| {
                    var bits = word;
                    while (bits != 0) : (bits &= bits - 1) {
                        const row = wi * 64 + @ctz(bits);
                        if (row >= ids.len) break;
                        acc[ids[row]] += 1;
                    }
                }
                const values = try packTightInts(heap, acc);
                defer heap.release(values);
                return table_mod.makeDict(heap, keys, values);
            }
        }
        if (@import("builtin").mode != .small and ids.len <= std.math.maxInt(i32)) {
            // Partial counts from earlier reductions are typically packed
            // to bytes or shorts. Their sums also fit i64 at this row bound.
            if (op.reduce.op == .sum) {
                inline for (.{ DType.i8, DType.i16 }) |dtype| {
                    if (array_mod.contiguousSlice(dtype, v)) |src| {
                        const acc = try arena.alloc(i64, n);
                        @memset(acc, 0);
                        for (ids, src) |id, x| acc[id] += x;
                        const values = try packTightInts(heap, acc);
                        defer heap.release(values);
                        return table_mod.makeDict(heap, keys, values);
                    }
                }
            }
            if (array_mod.contiguousSlice(.i32, v)) |src| {
                // Split long dependency chains on hot groups across four lanes.
                const striped = n <= 8192 and ids.len >= 16 * n;
                const acc = try arena.alloc(i64, if (striped) 4 * n else n);
                switch (op.reduce.op) {
                    inline else => |kind| {
                        @memset(acc, switch (kind) {
                            .sum => 0,
                            .min => std.math.maxInt(i32),
                            .max => std.math.minInt(i32),
                        });
                        if (striped) {
                            for (ids, src, 0..) |id, x, i| {
                                const slot = id * 4 + (i & 3);
                                acc[slot] = combineI32(kind, acc[slot], x);
                            }
                            for (0..n) |i| {
                                const a = acc[4 * i ..][0..4];
                                acc[i] = combineI32(kind, combineI32(kind, a[0], a[1]), combineI32(kind, a[2], a[3]));
                            }
                        } else for (ids, src) |id, x| {
                            acc[id] = combineI32(kind, acc[id], x);
                        }
                    },
                }
                const values = try packTightInts(heap, acc[0..n]);
                defer heap.release(values);
                return table_mod.makeDict(heap, keys, values);
            }
        }
        // IDs are consecutive in first-occurrence order. The first
        // observation initializes each accumulator, including nulls.
        const vals = switch (v.dtype.isFloat()) {
            inline else => |float| blk: {
                const T = if (float) f64 else i64;
                const acc = try arena.alloc(T, n);
                var used: usize = 0;
                var buf: [kernels.chunk_len]T = undefined;
                var start: usize = 0;
                while (start < ids.len) : (start += buf.len) {
                    const chunk = buf[0..@min(buf.len, ids.len - start)];
                    kernels.loadChunk(T, v, start, chunk);
                    for (chunk, start..) |x, i| {
                        const id = ids[i];
                        if (id == used) {
                            acc[id] = x;
                            used += 1;
                        } else acc[id] = try combineGroup(T, op.reduce.op, acc[id], x);
                    }
                }
                break :blk if (float) try packFloatResults(heap, v.dtype, acc) else try packTightInts(heap, acc);
            },
        };
        defer heap.release(vals);
        return table_mod.makeDict(heap, keys, vals);
    }
    const counts = try arena.alloc(u32, n);
    @memset(counts, 0);
    for (ids) |id| counts[id] += 1;
    const values = if (op == .count) try array_mod.fromSlice(heap, .i32, @ptrCast(counts)) else try groupIndices(heap, arena, ids, counts);
    defer heap.release(values);
    return table_mod.makeDict(heap, keys, values);
}

noinline fn groupDirectByOffs(heap: *Heap, hdr: *const ObjHeader, min_v: i64, span: usize, len: usize) KError!Value {
    var counts: [4096]u32 = undefined;
    @memset(counts[0..span], 0);
    var slot_of: [4096]u16 = undefined;
    @memset(slot_of[0..span], 0xffff);
    var order: [4096]u16 = undefined;
    var n_unique: usize = 0;

    var k_buf: [kernels.chunk_len]u16 = undefined;
    var base: usize = 0;
    while (base < len) : (base += kernels.chunk_len) {
        const count = @min(kernels.chunk_len, len - base);
        loadKeyOffsets(hdr, min_v, base, k_buf[0..count]);
        for (k_buf[0..count]) |off| {
            if (slot_of[off] == 0xffff) {
                slot_of[off] = @intCast(n_unique);
                order[n_unique] = off;
                n_unique += 1;
            }
            counts[off] += 1;
        }
    }

    const keys_val = try buildOrderedKeysFromOffs(heap, hdr.dtype, min_v, order[0..n_unique]);
    errdefer heap.release(keys_val);

    const vals_b = try table_mod.ValListBuilder.init(heap, n_unique);
    errdefer vals_b.deinit();

    var bucket_ptrs: [4096][*]i32 = undefined;
    var write_pos: [4096]u32 = undefined;
    @memset(write_pos[0..n_unique], 0);
    for (0..n_unique) |ui| {
        const off = order[ui];
        const barr = try array_mod.initDense(heap, .i32, counts[off]);
        vals_b.slots[ui] = barr;
        bucket_ptrs[ui] = @as(*DenseHeader, @fieldParentPtr("header", barr.asObj())).payloadMut(.i32).ptr;
    }

    base = 0;
    while (base < len) : (base += kernels.chunk_len) {
        const count = @min(kernels.chunk_len, len - base);
        loadKeyOffsets(hdr, min_v, base, k_buf[0..count]);
        for (k_buf[0..count], 0..) |off, j| {
            const ui = slot_of[off];
            const pos = write_pos[ui];
            bucket_ptrs[ui][pos] = @intCast(base + j);
            write_pos[ui] = pos + 1;
        }
    }

    const d = try heap.allocDict(keys_val, vals_b.val);
    heap.release(keys_val);
    vals_b.deinit();
    return Value.obj(&d.header);
}

fn groupDirectTyped(
    heap: *Heap,
    comptime dt: heap_mod.DType,
    comptime max_span: usize,
    hdr: *const ObjHeader,
    comptime full_byte_domain: bool,
) KError!?Value {
    const src = array_mod.contiguousSlice(dt, hdr) orelse return null;
    if (!full_byte_domain and src.len < 32) return null;

    var min_v: i64 = if (full_byte_domain) (if (dt == .i8) -128 else 0) else 0;
    var span: usize = if (full_byte_domain) 256 else 0;
    if (!full_byte_domain) {
        const ms = minMaxSpanSimd(dt.ElemType(), src, max_span) orelse return null;
        min_v = ms.min_v;
        span = ms.span;
    }
    return try groupDirectByOffs(heap, hdr, min_v, span, src.len);
}

// ---------------------------------------------------------------------------
// Fused Single-Pass O(G)-Memory Grouped Reductions (`#'=k`, `(+/'|&/'||/') v@=k`)
// ---------------------------------------------------------------------------

pub const GroupAggOp = kernels.ReduceOp;

// A null reduction selects the count-after-unique train. Process one indexed
// vector at a time and reuse the ordinary reduction kernel
// so float ordering, integer overflow and nulls agree with explicit gathers.
pub noinline fn tryIndexReduce(vm: *Vm, op: ?GroupAggOp, v: Value, g: Value) KError!?Value {
    if (vm.max_steps != 0 or !isArray(v)) return null;
    const h = v.asObj();
    if (h.rank != 1 or !(h.dtype.isNumeric() or (op == null and h.dtype == .sym))) return null;
    if (isDict(g)) {
        const d: *const DictObj = @fieldParentPtr("header", g.asObj());
        const reduced = try reduceIndices(vm, op, h, d.values) orelse return null;
        defer vm.heap.release(reduced);
        return try table_mod.makeDict(vm.heap, d.keys, reduced);
    }
    return reduceIndices(vm, op, h, g);
}

fn reduceIndices(vm: *Vm, op: ?GroupAggOp, h: *const ObjHeader, vals: Value) KError!?Value {
    if (!isArray(vals) or vals.asObj().rank != 1) return null;
    const items = array_mod.contiguousSlice(.val, vals.asObj()) orelse return null;
    var size: usize = 0;
    for (items) |item| {
        if (!isArray(item)) return null;
        const idx = item.asObj();
        if (idx.rank != 1 or idx.kind != .dense_array or idx.dtype != .i32) return null;
        size = @max(size, array_mod.arrayLen(idx));
    }
    // Leave potential GPU reductions on the normal dispatch path.
    if (h.dtype == .f32 and size >= 65536) return null;
    const slen = array_mod.arrayLen(h);
    const heap = vm.heap;
    const out = try table_mod.ValListBuilder.init(heap, items.len);
    var complete = false;
    defer if (!complete) out.deinit();
    if (h.dtype == .bit) {
        if (op != .sum) return null;
        const words = array_mod.contiguousSlice(.bit, h) orelse return null;
        for (items, out.slots) |item, *slot| {
            try vm.checkCancelled();
            const idx: *const DenseHeader = @fieldParentPtr("header", item.asObj());
            var count: i64 = 0;
            for (idx.payloadConst(.i32)) |i| {
                // Out-of-range bits gather as false under @.
                if (i >= 0 and i < slen) count += @intFromBool(array_mod.bitGet(words, @intCast(i)));
            }
            slot.* = try heap.intValue(count);
        }
    } else {
        const src = array_mod.contiguousBytes(h) orelse return null;
        const tmp = try heap.allocDense(h.dtype, size, null);
        defer heap.releaseHeader(&tmp.header);
        const dst = tmp.rawBytes() + heap_mod.dense_payload_offset;
        const width: u8 = @intCast(h.dtype.elemBytes());
        for (items, out.slots) |item, *slot| {
            try vm.checkCancelled();
            const idx: *const DenseHeader = @fieldParentPtr("header", item.asObj());
            const indices = idx.payloadConst(.i32);
            tmp.len = indices.len;
            if (!gatherSpanDynamic(width, false, 0, src, slen, false, @ptrCast(indices.ptr), dst, 0, indices.len, false)) return null;
            slot.* = if (op) |reduce|
                try kernels.reduceFlat(heap, vm.pool, reduce, &tmp.header)
            else
                try cardinality(heap, Value.obj(&tmp.header));
        }
    }
    const result = try out.finishTighten();
    complete = true;
    return result;
}

/// Preserve ordinary null propagation and the order and packing of a Kiwi list.
pub noinline fn packStats(heap: *Heap, fields: @import("compile.zig").Fields, stats: kernels.IntStats, rows: usize) KError!Value {
    const all = [_]i64{ stats.sum, stats.min, stats.max, @intCast(rows) };
    var out: [4]i64 = undefined;
    for (out[0..fields.len], 0..) |*x, i| {
        const j = fields.index(i);
        x.* = if (j != 3 and stats.valid != rows) value_mod.int_null else all[j];
    }
    if (fields.len == 1) return heap.intValue(out[0]);
    return packTightInts(heap, out[0..fields.len]);
}

pub noinline fn packTightInts(heap: *Heap, vals: []const i64) KError!Value {
    if (vals.len == 0) return array_mod.initDense(heap, .val, 0);
    var min_v: i64 = vals[0];
    var max_v: i64 = vals[0];
    for (vals[1..]) |x| {
        if (x < min_v) min_v = x;
        if (x > max_v) max_v = x;
    }
    if (min_v >= std.math.minInt(i8) and max_v <= std.math.maxInt(i8)) {
        const out = try array_mod.initDense(heap, .i8, vals.len);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i8);
        for (vals, dst) |x, *d| d.* = @intCast(x);
        return out;
    }
    if (min_v >= std.math.minInt(i16) and max_v <= std.math.maxInt(i16)) {
        const out = try array_mod.initDense(heap, .i16, vals.len);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i16);
        for (vals, dst) |x, *d| d.* = @intCast(x);
        return out;
    }
    if (min_v >= std.math.minInt(i32) and max_v <= std.math.maxInt(i32)) {
        const out = try array_mod.initDense(heap, .i32, vals.len);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i32);
        for (vals, dst) |x, *d| d.* = @intCast(x);
        return out;
    }
    const out = try array_mod.initDense(heap, .i64, vals.len);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
    @memcpy(dst, vals);
    return out;
}

noinline fn packFloatResults(heap: *Heap, out_dt: DType, vals: []const f64) KError!Value {
    if (out_dt == .f32) {
        const out = try array_mod.initDense(heap, .f32, vals.len);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f32);
        for (vals, dst) |x, *d| d.* = @floatCast(x);
        return out;
    }
    const out = try array_mod.initDense(heap, .f64, vals.len);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f64);
    @memcpy(dst, vals);
    return out;
}

noinline fn groupDirectRange(
    comptime Acc: type,
    comptime T: type,
    k_src: []const T,
    values: []const f64,
    min_v: i64,
    span: usize,
    start: usize,
    end: usize,
    wa: []Acc,
    wf: []u32,
) void {
    const count = Acc == u32;
    if ((comptime T != u32) and span <= 64) {
        var s0: [64]Acc = @splat(0);
        var s1: [64]Acc = @splat(0);
        var s2: [64]Acc = @splat(0);
        var s3: [64]Acc = @splat(0);
        var seen: u64 = 0;
        var i = start;
        while (i + 4 <= end) : (i += 4) {
            const o0: usize = @intCast(@as(i64, k_src[i]) - min_v);
            const o1: usize = @intCast(@as(i64, k_src[i + 1]) - min_v);
            const o2: usize = @intCast(@as(i64, k_src[i + 2]) - min_v);
            const o3: usize = @intCast(@as(i64, k_src[i + 3]) - min_v);
            s0[o0] += if (count) 1 else values[i];
            s1[o1] += if (count) 1 else values[i + 1];
            s2[o2] += if (count) 1 else values[i + 2];
            s3[o3] += if (count) 1 else values[i + 3];
            const m = (@as(u64, 1) << @intCast(o0)) | (@as(u64, 1) << @intCast(o1)) | (@as(u64, 1) << @intCast(o2)) | (@as(u64, 1) << @intCast(o3));
            if ((seen & m) != m) {
                @branchHint(.unlikely);
                const offs = [4]usize{ o0, o1, o2, o3 };
                for (offs, 0..) |o, lane| {
                    const bit = @as(u64, 1) << @intCast(o);
                    if ((seen & bit) == 0) {
                        seen |= bit;
                        const pos: u32 = @intCast(i + lane);
                        if (pos < wf[o]) wf[o] = pos;
                    }
                }
            }
        }
        while (i < end) : (i += 1) {
            const o: usize = @intCast(@as(i64, k_src[i]) - min_v);
            s0[o] += if (count) 1 else values[i];
            const bit = @as(u64, 1) << @intCast(o);
            if ((seen & bit) == 0) {
                seen |= bit;
                const pos: u32 = @intCast(i);
                if (pos < wf[o]) wf[o] = pos;
            }
        }
        for (0..span) |s| wa[s] += (s0[s] + s1[s]) + (s2[s] + s3[s]);
        return;
    }
    // Each worker visits its own ranges in increasing order. Once all slots have
    // appeared, the remaining rows only need the sum.
    var remaining = span;
    var i = start;
    while (i < end) : (i += 1) {
        const o: usize = @intCast(@as(i64, k_src[i]) - min_v);
        wa[o] += if (count) 1 else values[i];
        if (wf[o] == std.math.maxInt(u32)) {
            wf[o] = @intCast(i);
            remaining -= 1;
            if (remaining == 0) {
                i += 1;
                break;
            }
        }
    }
    if (count) {
        while (end - i >= 4) : (i += 4) {
            inline for (0..4) |j| wa[@intCast(@as(i64, k_src[i + j]) - min_v)] += 1;
        }
    }
    while (i < end) : (i += 1) {
        wa[@intCast(@as(i64, k_src[i]) - min_v)] += if (count) 1 else values[i];
    }
}

fn minMaxSpanSimd(comptime T: type, src: []const T, max_span: usize) ?struct { min_v: i64, span: usize } {
    var lo: T = src[0];
    var hi: T = src[0];
    var i: usize = 1;
    if (comptime (T == i32 or T == i64)) {
        if (src.len >= 16) {
            const V4 = @Vector(4, T);
            var vlo: V4 = src[0..4].*;
            var vhi: V4 = vlo;
            i = 4;
            while (i + 4 <= src.len) : (i += 4) {
                const v: V4 = src[i..][0..4].*;
                vlo = @min(vlo, v);
                vhi = @max(vhi, v);
            }
            lo = @reduce(.Min, vlo);
            hi = @reduce(.Max, vhi);
        }
    }
    while (i < src.len) : (i += 1) {
        if (src[i] < lo) lo = src[i];
        if (src[i] > hi) hi = src[i];
    }
    const min_v: i64 = @intCast(lo);
    const max_v: i64 = @intCast(hi);
    const diff_ov = @subWithOverflow(max_v, min_v);
    if (diff_ov[1] != 0 or diff_ov[0] < 0 or diff_ov[0] >= @as(i64, @intCast(max_span))) return null;
    return .{ .min_v = min_v, .span = @intCast(diff_ov[0] + 1) };
}

noinline fn loadKeyOffsets(kh: *const ObjHeader, min_v: i64, base: usize, dst: []u16) void {
    switch (kh.dtype) {
        .i8 => {
            const s = array_mod.contiguousSlice(.i8, kh).?[base .. base + dst.len];
            for (s, dst) |x, *d| d.* = @intCast(@as(i32, x) + 128);
        },
        .u8 => {
            const s = array_mod.contiguousSlice(.u8, kh).?[base .. base + dst.len];
            for (s, dst) |x, *d| d.* = x;
        },
        inline .i16, .i32, .sym, .i64 => |dt| {
            const s = array_mod.contiguousSlice(dt, kh).?[base .. base + dst.len];
            for (s, dst) |x, *d| d.* = @intCast(@as(i64, x) - min_v);
        },
        else => unreachable,
    }
}

noinline fn buildOrderedKeysFromOffs(heap: *Heap, dt: DType, min_v: i64, order: []const u16) KError!Value {
    const n = order.len;
    return switch (dt) {
        inline .i8, .u8, .i16, .i32, .sym, .i64 => |cdt| blk: {
            const keys_val = try array_mod.initDense(heap, cdt, n);
            const kdst = @as(*DenseHeader, @fieldParentPtr("header", keys_val.asObj())).payloadMut(cdt);
            for (0..n) |ui| kdst[ui] = @intCast(min_v + @as(i64, order[ui]));
            break :blk keys_val;
        },
        else => unreachable,
    };
}

noinline fn groupCountDirectSerial(heap: *Heap, kh: *const ObjHeader, min_v: i64, span: usize, len: usize) KError!Value {
    var slot_of: [4096]u16 = undefined;
    @memset(slot_of[0..span], 0xffff);
    var order: [4096]u16 = undefined;
    var counts: [4096]i64 = undefined;
    var n_unique: usize = 0;

    var k_buf: [kernels.chunk_len]u16 = undefined;
    var base: usize = 0;
    while (base < len) : (base += kernels.chunk_len) {
        const count = @min(kernels.chunk_len, len - base);
        loadKeyOffsets(kh, min_v, base, k_buf[0..count]);
        for (k_buf[0..count]) |off| {
            var slot = slot_of[off];
            if (slot == 0xffff) {
                slot = @intCast(n_unique);
                slot_of[off] = slot;
                order[n_unique] = off;
                counts[slot] = 1;
                n_unique += 1;
            } else {
                counts[slot] += 1;
            }
        }
    }

    const keys_val = try buildOrderedKeysFromOffs(heap, kh.dtype, min_v, order[0..n_unique]);
    defer heap.release(keys_val);
    const vals_val = try packTightInts(heap, counts[0..n_unique]);
    defer heap.release(vals_val);
    const d = try heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
}

noinline fn groupAggDirectSerial(heap: *Heap, op: GroupAggOp, kh: *const ObjHeader, vh: *const ObjHeader, min_v: i64, span: usize, len: usize) KError!Value {
    var slot_of: [4096]u16 = undefined;
    @memset(slot_of[0..span], 0xffff);
    var order: [4096]u16 = undefined;
    var n_unique: usize = 0;
    var k_buf: [kernels.chunk_len]u16 = undefined;

    if (vh.dtype.isFloat()) {
        var acc: [4096]f64 = undefined;
        var v_buf: [kernels.chunk_len]f64 = undefined;
        var base: usize = 0;
        while (base < len) : (base += kernels.chunk_len) {
            const count = @min(kernels.chunk_len, len - base);
            loadKeyOffsets(kh, min_v, base, k_buf[0..count]);
            kernels.loadChunk(f64, vh, base, v_buf[0..count]);
            for (k_buf[0..count], v_buf[0..count]) |off, vx| {
                var slot = slot_of[off];
                if (slot == 0xffff) {
                    slot = @intCast(n_unique);
                    slot_of[off] = slot;
                    order[n_unique] = off;
                    acc[slot] = vx;
                    n_unique += 1;
                } else {
                    acc[slot] = switch (op) {
                        .sum => acc[slot] + vx,
                        .min => kernels.floatExtreme(true, acc[slot], vx),
                        .max => kernels.floatExtreme(false, acc[slot], vx),
                    };
                }
            }
        }
        const keys_val = try buildOrderedKeysFromOffs(heap, kh.dtype, min_v, order[0..n_unique]);
        defer heap.release(keys_val);
        const vals_val = try packFloatResults(heap, vh.dtype, acc[0..n_unique]);
        defer heap.release(vals_val);
        const d = try heap.allocDict(keys_val, vals_val);
        return Value.obj(&d.header);
    }

    var acc: [4096]i64 = undefined;
    if (op == .sum) @memset(acc[0..span], 0);
    if (@import("builtin").mode != .small and len <= std.math.maxInt(i32) and kh.dtype == .i32 and array_mod.contiguousSlice(.i32, vh) != null) {
        const keys = array_mod.contiguousSlice(.i32, kh).?;
        const vals = array_mod.contiguousSlice(.i32, vh).?;
        // Once every slot has appeared, first-seen tracking is finished.
        var i: usize = 0;
        while (i < len and n_unique < span) : (i += 1) {
            const off: u16 = @intCast(@as(i64, keys[i]) - min_v);
            if (slot_of[off] == 0xffff) {
                slot_of[off] = @intCast(n_unique);
                order[n_unique] = off;
                n_unique += 1;
                acc[off] = vals[i];
            } else acc[off] = try combineGroup(i64, op, acc[off], vals[i]);
        }
        switch (op) {
            inline else => |kind| for (keys[i..], vals[i..]) |key, x| {
                const off: u16 = @intCast(@as(i64, key) - min_v);
                acc[off] = combineI32(kind, acc[off], x);
            },
        }
    } else {
        var v_buf: [kernels.chunk_len]i64 = undefined;
        const can_overflow = (op == .sum and vh.dtype == .i64);
        var base: usize = 0;
        while (base < len) : (base += kernels.chunk_len) {
            const count = @min(kernels.chunk_len, len - base);
            loadKeyOffsets(kh, min_v, base, k_buf[0..count]);
            kernels.loadChunk(i64, vh, base, v_buf[0..count]);
            for (k_buf[0..count], v_buf[0..count]) |off, vx| {
                if (op == .sum and !can_overflow) {
                    if (slot_of[off] == 0xffff) {
                        slot_of[off] = @intCast(n_unique);
                        order[n_unique] = off;
                        n_unique += 1;
                    }
                    acc[off] += vx;
                } else if (slot_of[off] == 0xffff) {
                    slot_of[off] = @intCast(n_unique);
                    order[n_unique] = off;
                    acc[off] = vx;
                    n_unique += 1;
                } else {
                    switch (op) {
                        .sum => {
                            const s = @addWithOverflow(acc[off], vx);
                            if (s[1] != 0) return error.Domain;
                            acc[off] = s[0];
                        },
                        .min => acc[off] = @min(acc[off], vx),
                        .max => acc[off] = @max(acc[off], vx),
                    }
                }
            }
        }
    }
    var out_vals: [4096]i64 = undefined;
    for (0..n_unique) |ui| out_vals[ui] = acc[order[ui]];

    const keys_val = try buildOrderedKeysFromOffs(heap, kh.dtype, min_v, order[0..n_unique]);
    defer heap.release(keys_val);
    const vals_val = try packTightInts(heap, out_vals[0..n_unique]);
    defer heap.release(vals_val);
    const d = try heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
}

// The native path uses u32 first-row positions. Keep
// the temporary tables proportional to the input even for sparse keys.
fn directLimit(comptime dt: DType, len: usize, fallback: usize) usize {
    if (morsel_mod.supported and (dt == .i32 or dt == .i64) and len <= std.math.maxInt(u32))
        return @max(fallback, len);
    return fallback;
}

// The caller obtains the bounds from a full scan and caps span at keys.len.
// Require two windows' worth of diversity across eight evenly spaced windows.
// Fold offsets into an 8 KiB bitmap. Collisions only favor hashing.
fn preferDirectGroups(keys: anytype, low: i64, span: usize) bool {
    if (span <= 4096) return true;
    var bitmap: [1024]u64 = undefined;
    const bits = bitmap[0..@min(bitmap.len, (span + 63) / 64)];
    @memset(bits, 0);
    const width: usize = @min(span / 16, 4096);
    for (0..8) |i| {
        const start = (keys.len - width) / 7 * i;
        for (keys[start..][0..width]) |key| {
            const slot: u16 = @truncate(@as(u64, @intCast(@as(i64, key) - low)));
            bits[slot >> 6] |= @as(u64, 1) << @truncate(slot);
        }
    }
    var occupied: usize = 0;
    for (bits) |word| occupied += @popCount(word);
    return occupied >= 2 * width;
}

test "group sampling handles duplicate runs and wide sparse keys" {
    var keys: [131072]i32 = @splat(0);
    for (keys[65536..], 0..) |*key, i| key.* = @intCast(i);
    try std.testing.expect(preferDirectGroups(&keys, 0, 65536));
    std.mem.reverse(i32, &keys);
    try std.testing.expect(preferDirectGroups(&keys, 0, 65536));
    for (&keys, 0..) |*key, i| key.* = if (i % 2 == 0) 0 else 65535;
    try std.testing.expect(!preferDirectGroups(&keys, 0, 65536));
    for (keys[0..4096], 0..) |*key, i| key.* = @intCast(i);
    try std.testing.expect(!preferDirectGroups(&keys, 0, 65536));
}

test "ordered group labels preserve first occurrences across bitmap words" {
    var keys: [100]i32 = @splat(-1);
    keys[31] = 1;
    keys[32] = 2;
    keys[99] = 0;
    const rows = [_]u32{ 0, 99, 31, 32 };
    var scratch: [4]u32 = undefined;
    var out: [4]i32 = undefined;
    const bits = firstHitBits(&rows, &scratch);
    try std.testing.expectEqualSlices(u32, &.{ 0x80000001, 1, 0, 8 }, bits);
    orderedLabels(i32, &keys, bits, &out);
    try std.testing.expectEqualSlices(i32, &.{ -1, 1, 2, 0 }, &out);
    try std.testing.expect(firstHitBits(&rows, scratch[0..3]).len == 0);
    try std.testing.expect(firstHitBits(&.{ 3, 2, 1, 0 }, &scratch).len == 0);
}

// All slots are populated. For a short prefix the linear scan costs less.
noinline fn firstHitBits(rows: []const u32, scratch: []u32) []const u32 {
    const last = std.mem.max(u32, rows);
    const words = @as(usize, last) / 32 + 1;
    if (last / 2 < rows.len or words > scratch.len) return &.{};
    const bits = scratch[0..words];
    @memset(bits, 0);
    for (rows) |pos| bits[pos >> 5] |= @as(u32, 1) << @truncate(pos);
    return bits;
}

noinline fn orderedLabels(comptime T: type, keys: []const T, bits: []const u32, key_out: []T) void {
    var seen: usize = 0;
    for (bits, 0..) |word, i| {
        var mask = word;
        while (mask != 0) : (mask &= mask - 1) {
            key_out[seen] = keys[32 * i + @ctz(mask)];
            seen += 1;
        }
    }
    std.debug.assert(seen == key_out.len);
}

noinline fn mergeGroups(comptime Acc: type, totals: []Acc, first: []u32, span: usize, used: usize) usize {
    // Merge in worker order, reusing the first worker's storage.
    for (1..used) |w| {
        for (0..span) |k| {
            totals[k] += totals[w * span + k];
            first[k] = @min(first[k], first[w * span + k]);
        }
    }
    var n: usize = 0;
    for (first[0..span]) |pos| n += @intFromBool(pos != std.math.maxInt(u32));
    return n;
}

fn groupNumeric(
    comptime Acc: type,
    comptime dt: DType,
    vm: *Vm,
    keys: []const dt.ElemType(),
    values: []const f64,
    low: i64,
    span: usize,
) KError!?Value {
    const heap = vm.heap;
    if (!preferDirectGroups(keys, low, span)) return null;
    const pool = if (keys.len >= kernels.parallel_min_len) vm.pool else null;
    const grain = morsel_mod.default_grain;
    // At most one slot per input row across all worker tables.
    const nw = if (pool) |p| @min(p.workerCount(), 8, 1 + (keys.len - 1) / grain, keys.len / span) else 1;
    const totals = try heap.backing.alloc(Acc, nw * span);
    defer heap.backing.free(totals);
    const first = try heap.backing.alloc(u32, nw * span);
    defer heap.backing.free(first);
    @memset(totals, 0);
    @memset(first, std.math.maxInt(u32));

    const Job = struct {
        src: []const dt.ElemType(),
        vals: []const f64,
        min: i64,
        slots: usize,
        acc: []Acc,
        rows: []u32,
        fn run(ctx: @This(), w: usize, r: morsel_mod.Range) void {
            const start = w * ctx.slots;
            groupDirectRange(Acc, dt.ElemType(), ctx.src, ctx.vals, ctx.min, ctx.slots, r.start, r.end, ctx.acc[start..][0..ctx.slots], ctx.rows[start..][0..ctx.slots]);
        }
    };
    const job = Job{ .src = keys, .vals = values, .min = low, .slots = span, .acc = totals, .rows = first };
    const used = if (pool) |p| p.run(keys.len, grain, nw, job, Job.run) else blk: {
        job.run(0, .{ .start = 0, .end = keys.len });
        break :blk 1;
    };

    const n = mergeGroups(Acc, totals, first, span, used);
    const labels = try array_mod.initDense(heap, dt, n);
    defer heap.release(labels);
    const key_out = @as(*DenseHeader, @fieldParentPtr("header", labels.asObj())).payloadMut(dt);
    // With no duplicates the input already gives the group order.
    if (Acc == u32 and n == keys.len) {
        @memcpy(key_out, keys);
        const ones = try heap.allocDense(.i8, n, null);
        defer heap.release(Value.obj(&ones.header));
        @memset(ones.payloadMut(.i8), 1);
        return Value.obj(&(try heap.allocDict(labels, Value.obj(&ones.header))).header);
    }
    // Counts fit in u32 because the input length does. Choose the narrowest
    // signed result before gathering, avoiding an intermediate i64 vector.
    const out_dt: DType = if (Acc == f64) .f64 else blk: {
        const max = std.mem.max(u32, totals[0..span]);
        break :blk if (max <= 127) .i8 else if (max <= 32767) .i16 else if (max <= 2147483647) .i32 else .i64;
    };
    const result = try array_mod.initDense(heap, out_dt, n);
    const dst: *DenseHeader = @fieldParentPtr("header", result.asObj());
    // The merge freed all worker slots after the first span. Reuse those
    // words only when every position is known and the prefix is long.
    const bits = if (first.len > span and n == span) firstHitBits(first[0..span], first[span..]) else &.{};
    if (bits.len != 0) {
        orderedLabels(dt.ElemType(), keys, bits, key_out);
    }
    switch (out_dt) {
        inline .i8, .i16, .i32, .i64, .f64 => |t| {
            if ((t == .f64) != (Acc == f64)) unreachable;
            const out = dst.payloadMut(t);
            if (bits.len != 0) {
                for (key_out, out) |key, *item| {
                    const off: usize = @intCast(@as(i64, key) - low);
                    item.* = if (Acc == u32) @intCast(totals[off]) else totals[off];
                }
            } else {
                var seen: usize = 0;
                for (keys, 0..) |key, row| {
                    const off: usize = @intCast(@as(i64, key) - low);
                    if (first[off] == row) {
                        key_out[seen] = key;
                        out[seen] = if (Acc == u32) @intCast(totals[off]) else totals[off];
                        seen += 1;
                        if (seen == n) break;
                    }
                }
            }
        },
        else => unreachable,
    }
    defer heap.release(result);
    return Value.obj(&(try heap.allocDict(labels, result)).header);
}

fn groupCountDirect(
    vm: *Vm,
    comptime dt: DType,
    comptime max_span: usize,
    hdr: *const ObjHeader,
    comptime full_byte_domain: bool,
) KError!?Value {
    const heap = vm.heap;
    const src = array_mod.contiguousSlice(dt, hdr) orelse return null;
    if (src.len == 0) return null;

    var min_v: i64 = if (full_byte_domain) (if (dt == .i8) -128 else 0) else 0;
    var span: usize = if (full_byte_domain) 256 else 0;
    if (!full_byte_domain) {
        const ms = minMaxSpanSimd(dt.ElemType(), src, directLimit(dt, src.len, max_span)) orelse return null;
        min_v = ms.min_v;
        span = ms.span;
    }

    if (comptime morsel_mod.supported and (dt == .i32 or dt == .i64)) {
        if (src.len >= 4096 and src.len <= std.math.maxInt(u32))
            return try groupNumeric(u32, dt, vm, src, &.{}, min_v, span);
    }
    return try groupCountDirectSerial(heap, hdr, min_v, span, src.len);
}

noinline fn buildTypedKeysFromIndices(heap: *Heap, kh: *const ObjHeader, first_indices: []const u32) KError!Value {
    const n = first_indices.len;
    const dt = kh.dtype;
    const eb = dt.elemBytes();
    const kd: *const DenseHeader = @fieldParentPtr("header", kh);
    const src_bytes = kd.rawBytesConst() + heap_mod.dense_payload_offset;
    const out = try array_mod.initDense(heap, dt, n);
    const dst_bytes = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).rawBytes() + heap_mod.dense_payload_offset;
    // Dispatch by storage width once so each gather is a fixed-size copy.
    switch (eb) {
        inline 1, 2, 4, 8 => |width| for (first_indices, 0..) |fi, i| {
            const off = @as(usize, fi) * width;
            @memcpy(dst_bytes[i * width ..][0..width], src_bytes[off..][0..width]);
        },
        else => unreachable,
    }
    return out;
}

// A count is a sum of ones. Keep first rows and accumulators on the
// backing allocator so growth can release old buffers even for many groups.
inline fn combineGroup(comptime T: type, op: GroupAggOp, a: T, b: T) KError!T {
    return switch (op) {
        .sum => if (T == f64) a + b else std.math.add(i64, a, b) catch return error.Domain,
        .min => if (T == f64) kernels.floatExtreme(true, a, b) else @min(a, b),
        .max => if (T == f64) kernels.floatExtreme(false, a, b) else @max(a, b),
    };
}

noinline fn groupAggHash(vm: *Vm, op: GroupAggOp, kh: *const ObjHeader, vh: ?*const ObjHeader) KError!?Value {
    if (kh.kind != .dense_array) return null;
    switch (kh.dtype) {
        .i16, .i32, .i64, .sym, .f32, .f64 => {},
        else => return null,
    }
    const dense: *const DenseHeader = @fieldParentPtr("header", kh);
    const len = dense.len;
    if (len == 0 or len > std.math.maxInt(u32)) return null;

    const alloc = vm.allocator;
    var map = try kernels.KeyIndex.init(alloc, dense, .groups);
    defer map.deinit(alloc);
    var first_idx: std.ArrayListUnmanaged(u32) = .empty;
    defer first_idx.deinit(alloc);

    const vals_val = if (vh == null) blk: {
        var counts: std.ArrayListUnmanaged(i64) = .empty;
        defer counts.deinit(alloc);
        for (0..len) |i| {
            const id = try map.groupId(alloc, i, first_idx.items);
            if (id == first_idx.items.len) {
                try first_idx.append(alloc, @intCast(i));
                try counts.append(alloc, 1);
            } else counts.items[id] += 1;
        }
        break :blk try packTightInts(vm.heap, counts.items);
    } else switch (vh.?.dtype.isFloat()) {
        inline else => |float| blk: {
            const T = if (float) f64 else i64;
            var acc: std.ArrayListUnmanaged(T) = .empty;
            defer acc.deinit(alloc);
            var buf: [kernels.chunk_len]T = undefined;
            var base: usize = 0;
            while (base < len) : (base += kernels.chunk_len) {
                const chunk = buf[0..@min(kernels.chunk_len, len - base)];
                kernels.loadChunk(T, vh.?, base, chunk);
                for (chunk, base..) |x, i| {
                    const id = try map.groupId(alloc, i, first_idx.items);
                    if (id == first_idx.items.len) {
                        try first_idx.append(alloc, @intCast(i));
                        try acc.append(alloc, x);
                        continue;
                    }
                    const slot = &acc.items[id];
                    slot.* = try combineGroup(T, op, slot.*, x);
                }
            }
            break :blk if (float) try packFloatResults(vm.heap, vh.?.dtype, acc.items) else try packTightInts(vm.heap, acc.items);
        },
    };
    defer vm.heap.release(vals_val);
    const keys_val = try buildTypedKeysFromIndices(vm.heap, kh, first_idx.items);
    defer vm.heap.release(keys_val);
    const d = try vm.heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
}

inline fn ptrCacheSlot(raw: u64) usize {
    return @as(usize, @truncate((raw >> 5) ^ (raw >> 14))) & 511;
}

const StrGidState = struct {
    const Res = struct { gid: u32, is_new: bool };
    map: std.StringHashMapUnmanaged(u32),
    keys: std.ArrayListUnmanaged(Value),
    cache_raw: [512]u64,
    cache_gid: [512]u32,
    prev_raw: u64,
    prev_gid: u32,

    fn init(self: *StrGidState) void {
        self.map = .empty;
        self.keys = .empty;
        @memset(&self.cache_raw, 0);
        self.prev_raw = 0;
        self.prev_gid = 0;
    }

    noinline fn lookupSlow(self: *StrGidState, alloc: std.mem.Allocator, it: Value, cs: usize) KError!?Res {
        if (!isArray(it) or it.asObj().dtype != .u8 or it.asObj().kind != .dense_array) return null;
        const sd: *const DenseHeader = @fieldParentPtr("header", it.asObj());
        const gop = try self.map.getOrPut(alloc, sd.payloadConst(.u8));
        var g: u32 = undefined;
        var is_new = false;
        if (!gop.found_existing) {
            g = @intCast(self.keys.items.len);
            gop.value_ptr.* = g;
            try self.keys.append(alloc, it);
            is_new = true;
        } else {
            g = gop.value_ptr.*;
        }
        self.cache_raw[cs] = it.raw;
        self.cache_gid[cs] = g;
        self.prev_raw = it.raw;
        self.prev_gid = g;
        return .{ .gid = g, .is_new = is_new };
    }

    inline fn lookup(self: *StrGidState, alloc: std.mem.Allocator, it: Value) KError!?Res {
        const raw = it.raw;
        if (raw == self.prev_raw) return .{ .gid = self.prev_gid, .is_new = false };
        const cs = ptrCacheSlot(raw);
        if (self.cache_raw[cs] == raw) {
            const g = self.cache_gid[cs];
            self.prev_raw = raw;
            self.prev_gid = g;
            return .{ .gid = g, .is_new = false };
        }
        return self.lookupSlow(alloc, it, cs);
    }
};

noinline fn finishStrGroupDict(heap: *Heap, keys: []const Value, vals_val: Value) KError!Value {
    defer heap.release(vals_val);
    const keys_val = try array_mod.initDense(heap, .val, keys.len);
    defer heap.release(keys_val);
    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys_val.asObj())).payloadMut(.val);
    for (keys, kslots) |kv, *dst| dst.* = heap.retain(kv);
    const dict = try heap.allocDict(keys_val, vals_val);
    return Value.obj(&dict.header);
}

fn groupCountStrings(vm: *Vm, hdr: *const ObjHeader) KError!?Value {
    if (hdr.kind == .string_array) return try stringGroups(vm.heap, hdr, .count);
    if (hdr.kind != .dense_array or hdr.dtype != .val) return null;
    const d: *const DenseHeader = @fieldParentPtr("header", hdr);
    const items = d.payloadConst(.val);
    if (items.len == 0) return null;

    const heap = vm.heap;
    var scratch_state = std.heap.ArenaAllocator.init(vm.allocator);
    defer scratch_state.deinit();
    const alloc = scratch_state.allocator();
    var st: StrGidState = undefined;
    st.init();
    var counts: std.ArrayListUnmanaged(i64) = .empty;

    for (items) |it| {
        const lk = (try st.lookup(alloc, it)) orelse return null;
        if (lk.is_new) {
            try counts.append(alloc, 1);
        } else {
            counts.items[lk.gid] += 1;
        }
    }

    return try finishStrGroupDict(heap, st.keys.items, try packTightInts(heap, counts.items));
}

/// Fused single-pass `#' =k` (grouped count / frequency histogram with O(G) memory).
pub fn tryGroupedCount(vm: *Vm, k_val: Value, cache: *TableGroups, keep: bool) KError!?Value {
    if (isTable(k_val)) return try tableGroupsWithReuse(vm.heap, k_val, .count, cache, keep);
    if (!isArray(k_val)) return null;
    const kh = k_val.asObj();
    if (kh.rank != 1 or array_mod.arrayLen(kh) == 0) return null;

    if (kh.kind == .range_array) {
        const r: *const heap_mod.RangeArray = @fieldParentPtr("header", kh);
        if (r.step != 0) {
            const counts = try vm.heap.allocDense(.i8, r.len, null);
            defer vm.heap.releaseHeader(&counts.header);
            @memset(counts.payloadMut(.i8), 1);
            const dict = try vm.heap.allocDict(k_val, Value.obj(&counts.header));
            return Value.obj(&dict.header);
        }
    }

    const direct = switch (kh.dtype) {
        .i8 => try groupCountDirect(vm, .i8, 256, kh, true),
        .u8 => try groupCountDirect(vm, .u8, 256, kh, true),
        .i16 => try groupCountDirect(vm, .i16, 4096, kh, false),
        .i32 => try groupCountDirect(vm, .i32, 4096, kh, false),
        .sym => try groupCountDirect(vm, .sym, 4096, kh, false),
        .i64 => try groupCountDirect(vm, .i64, 4096, kh, false),
        .val => return groupCountStrings(vm, kh),
        else => null,
    };
    if (direct) |res| return res;
    return groupAggHash(vm, .sum, kh, null);
}

fn groupAggDirect(
    vm: *Vm,
    comptime dt: DType,
    comptime max_span: usize,
    comptime full_byte_domain: bool,
    op: GroupAggOp,
    kh: *const ObjHeader,
    vh: *const ObjHeader,
) KError!?Value {
    const heap = vm.heap;
    const k_src = array_mod.contiguousSlice(dt, kh) orelse return null;
    const len = k_src.len;
    if (len == 0) return null;

    var min_v: i64 = if (full_byte_domain) (if (dt == .i8) -128 else 0) else 0;
    var span: usize = if (full_byte_domain) 256 else 0;
    if (!full_byte_domain) {
        const ms = minMaxSpanSimd(dt.ElemType(), k_src, directLimit(dt, k_src.len, max_span)) orelse return null;
        min_v = ms.min_v;
        span = ms.span;
    }

    if (comptime morsel_mod.supported and (dt == .i32 or dt == .i64)) {
        if (op == .sum and len >= 4096 and len <= std.math.maxInt(u32)) {
            if (array_mod.contiguousSlice(.f64, vh)) |vals|
                return try groupNumeric(f64, dt, vm, k_src, vals, min_v, span);
        }
    }
    if (span > max_span) return null;
    return try groupAggDirectSerial(heap, op, kh, vh, min_v, span, len);
}

noinline fn groupAggStrings(vm: *Vm, op: GroupAggOp, kh: *const ObjHeader, vh: *const ObjHeader) KError!?Value {
    if (kh.kind == .string_array) return try stringGroups(vm.heap, kh, .{ .reduce = .{ .op = op, .values = vh } });
    if (kh.kind != .dense_array or kh.dtype != .val) return null;
    const kd: *const DenseHeader = @fieldParentPtr("header", kh);
    const items = kd.payloadConst(.val);
    const len = items.len;
    if (len == 0) return null;

    const heap = vm.heap;
    var scratch_state = std.heap.ArenaAllocator.init(vm.allocator);
    defer scratch_state.deinit();
    const alloc = scratch_state.allocator();
    var st: StrGidState = undefined;
    st.init();

    if (vh.dtype.isFloat()) {
        var acc: std.ArrayListUnmanaged(f64) = .empty;
        const direct_f64 = array_mod.contiguousSlice(.f64, vh);
        var v_buf: [kernels.chunk_len]f64 = undefined;
        var base: usize = 0;
        while (base < len) : (base += kernels.chunk_len) {
            const count = @min(kernels.chunk_len, len - base);
            const vals_slice: []const f64 = if (direct_f64) |df| df[base .. base + count] else blk: {
                kernels.loadChunk(f64, vh, base, v_buf[0..count]);
                break :blk v_buf[0..count];
            };
            for (items[base .. base + count], vals_slice) |it, vx| {
                const lk = (try st.lookup(alloc, it)) orelse return null;
                if (lk.is_new) {
                    try acc.append(alloc, vx);
                } else {
                    acc.items[lk.gid] = switch (op) {
                        .sum => acc.items[lk.gid] + vx,
                        .min => kernels.floatExtreme(true, acc.items[lk.gid], vx),
                        .max => kernels.floatExtreme(false, acc.items[lk.gid], vx),
                    };
                }
            }
        }
        return try finishStrGroupDict(heap, st.keys.items, try packFloatResults(heap, vh.dtype, acc.items));
    }

    var acc: std.ArrayListUnmanaged(i64) = .empty;
    var v_buf: [kernels.chunk_len]i64 = undefined;
    var base: usize = 0;
    while (base < len) : (base += kernels.chunk_len) {
        const count = @min(kernels.chunk_len, len - base);
        kernels.loadChunk(i64, vh, base, v_buf[0..count]);
        for (items[base .. base + count], v_buf[0..count]) |it, vx| {
            const lk = (try st.lookup(alloc, it)) orelse return null;
            if (lk.is_new) {
                try acc.append(alloc, vx);
            } else {
                switch (op) {
                    .sum => {
                        const ov = @addWithOverflow(acc.items[lk.gid], vx);
                        if (ov[1] != 0) return error.Domain;
                        acc.items[lk.gid] = ov[0];
                    },
                    .min => acc.items[lk.gid] = @min(acc.items[lk.gid], vx),
                    .max => acc.items[lk.gid] = @max(acc.items[lk.gid], vx),
                }
            }
        }
    }
    return try finishStrGroupDict(heap, st.keys.items, try packTightInts(heap, acc.items));
}

/// Grouped reductions avoid materializing row lists. Tables use one group ID per row.
pub noinline fn tryGroupedAgg(vm: *Vm, op: GroupAggOp, v_val: Value, k_val: Value, cache: *TableGroups, keep: bool) KError!?Value {
    if (!isArray(v_val)) return null;
    const vh = v_val.asObj();
    if (vh.rank != 1 or !vh.dtype.isNumeric()) return null;
    // Preserve `.bit` boolean min/max result types via normal path
    if (vh.dtype == .bit and op != .sum) return null;
    if (isTable(k_val)) {
        const n = table_mod.tableRowCount(@fieldParentPtr("header", k_val.asObj()));
        if (n == 0 or n != array_mod.arrayLen(vh)) return null;
        return try tableGroupsWithReuse(vm.heap, k_val, .{ .reduce = .{ .op = op, .values = vh } }, cache, keep);
    }
    if (!isArray(k_val)) return null;
    const kh = k_val.asObj();
    if (kh.rank != 1) return null;
    const len = array_mod.arrayLen(kh);
    if (len == 0 or len != array_mod.arrayLen(vh)) return null;

    const direct = switch (kh.dtype) {
        .i8 => try groupAggDirect(vm, .i8, 256, true, op, kh, vh),
        .u8 => try groupAggDirect(vm, .u8, 256, true, op, kh, vh),
        .i16 => try groupAggDirect(vm, .i16, 4096, false, op, kh, vh),
        .i32 => try groupAggDirect(vm, .i32, 4096, false, op, kh, vh),
        .sym => try groupAggDirect(vm, .sym, 4096, false, op, kh, vh),
        .i64 => try groupAggDirect(vm, .i64, 4096, false, op, kh, vh),
        .val => return groupAggStrings(vm, op, kh, vh),
        else => null,
    };
    if (direct) |res| return res;
    return groupAggHash(vm, op, kh, vh);
}

/// O(N) hash / 256-LUT `?x` (unique): preserves first-appearance order.
fn monadUnique(heap: *Heap, rhs: Value) KError!Value {
    return uniqueResult(heap, rhs, false);
}

pub fn cardinality(heap: *Heap, rhs: Value) KError!Value {
    return uniqueResult(heap, rhs, true);
}

noinline fn uniqueResult(heap: *Heap, rhs: Value, count_only: bool) KError!Value {
    const op: GroupOp = if (count_only) .cardinality else .unique;
    if (isTable(rhs)) return tableGroups(heap, rhs, op);
    if (!isArray(rhs)) return error.Type;
    const hdr = rhs.asObj();
    const len = array_mod.axis0Len(hdr);

    if (hdr.rank == 1 and len != 0) {
        if (array_mod.contiguousSlice(.bit, hdr)) |words| {
            const n = kernels.popcountBits(words, len);
            const distinct: usize = if (n == 0 or n == len) 1 else 2;
            if (count_only) return Value.inlineInt(@intCast(distinct));
            const first = array_mod.bitGet(words, 0);
            const bits = [_]bool{ first, !first };
            return array_mod.fromBoolSlice(heap, bits[0..distinct]);
        }
    }

    if (hdr.kind == .range_array) {
        const r: *const heap_mod.RangeArray = @fieldParentPtr("header", hdr);
        if (count_only) return heap.intValue(if (r.step == 0 and len > 0) 1 else @intCast(len));
        if (r.step != 0 or len <= 1) return heap.retain(rhs);
        return array_mod.initRange(heap, r.start, 0, 1);
    }

    if (hdr.rank == 1 and (hdr.dtype == .u8 or hdr.dtype == .i8)) {
        const dense = try array_mod.ensureDense(heap, hdr);
        defer heap.releaseHeader(&dense.header);
        dense.syncToHost();
        const bytes = dense.rawBytesConst() + heap_mod.dense_payload_offset;
        var seen: [256]bool = @splat(false);
        var kept: [256]u8 = undefined;
        var n: usize = 0;
        for (bytes[0..len]) |b| {
            if (seen[b]) continue;
            seen[b] = true;
            kept[n] = b;
            n += 1;
        }
        if (count_only) return heap.intValue(@intCast(n));
        const out = try heap.allocDense(hdr.dtype, n, null);
        @memcpy((out.rawBytes() + heap_mod.dense_payload_offset)[0..n], kept[0..n]);
        return Value.obj(&out.header);
    }

    // Typed numeric / sym fast path: small-range bitset (zero hashing) or flat open-addressed table (zero Value boxing)
    if (hdr.rank == 1) switch (hdr.dtype) {
        .i16, .i32, .i64, .f32, .f64, .sym => {
            const dense = try array_mod.ensureDense(heap, hdr);
            defer heap.releaseHeader(&dense.header);
            return uniqueTyped(heap, dense, count_only);
        },
        else => {},
    };

    if (hdr.kind == .string_array) return stringGroups(heap, hdr, op);
    return groupItems(heap, hdr, op);
}

noinline fn uniqueHash(heap: *Heap, dense: *DenseHeader, count_only: bool) KError!Value {
    var kept: std.ArrayListUnmanaged(u32) = .empty;
    defer kept.deinit(heap.backing);
    var pos: usize = 0;
    // Keep repeated keys in a small direct table. Switch on the first
    // collision, before a long input can pay for repeated probe chains.
    if (dense.len > 4096) {
        const small = try kernels.KeyIndex.init(heap.backing, dense, .groups);
        defer small.deinit(heap.backing);
        while (pos < dense.len) : (pos += 1) {
            const row = small.directRow(pos) orelse break;
            if (row == pos) try kept.append(heap.backing, row);
        }
        if (pos == dense.len and count_only) return heap.intValue(@intCast(kept.items.len));
        if (pos == dense.len) return buildTypedKeysFromIndices(heap, &dense.header, kept.items);
    }
    const map = try kernels.KeyIndex.init(heap.backing, dense, .rows);
    defer map.deinit(heap.backing);
    // Replay only first occurrences. A long constant prefix is read once.
    for (kept.items) |row| _ = map.firstRow(row);
    if (count_only) {
        var n = kept.items.len;
        for (pos..dense.len) |i| n += @intFromBool(map.firstRow(i) == i);
        return heap.intValue(@intCast(n));
    }
    if (pos == kept.items.len) {
        // Keep an implicit identity permutation until the first duplicate.
        while (pos < dense.len and map.firstRow(pos) == pos) : (pos += 1) {}
        if (pos == dense.len) return heap.retain(Value.obj(&dense.header));
        try kept.ensureTotalCapacity(heap.backing, pos);
        for (kept.items.len..pos) |j| kept.appendAssumeCapacity(@intCast(j));
        pos += 1;
    }
    for (pos..dense.len) |j| {
        if (map.firstRow(j) == j) try kept.append(heap.backing, @intCast(j));
    }
    return buildTypedKeysFromIndices(heap, &dense.header, kept.items);
}

fn uniqueTyped(heap: *Heap, dense: *DenseHeader, count_only: bool) KError!Value {
    const dt = dense.header.dtype;
    const len = dense.len;
    if (len == 0) return if (count_only) Value.inlineInt(0) else array_mod.initDense(heap, dt, 0);
    if (count_only and len <= 8 and (dt == .i32 or dt == .sym)) {
        const src: []const u32 = if (dt == .sym) dense.payloadConst(.sym) else @ptrCast(dense.payloadConst(.i32));
        var n: i64 = 0;
        outer: for (src, 0..) |x, i| {
            for (src[0..i]) |earlier| if (x == earlier) continue :outer;
            n += 1;
        }
        return Value.inlineInt(n);
    }
    const bins = switch (dt) {
        inline .i16, .i32, .i64, .sym, .f64 => |ty| kernels.CompactKeys.from(dense.payloadConst(ty), 65535),
        else => null,
    } orelse return uniqueHash(heap, dense, count_only);
    var stack_words: [1024]u64 = undefined;
    const words = stack_words[0 .. (bins.count + 63) >> 6];
    @memset(words, 0);
    const width = dt.elemBytes();
    const kept = try heap.backing.alignedAlloc(u8, .@"8", if (count_only) 0 else width * @min(len, bins.count));
    defer heap.backing.free(kept);
    var n: usize = 0;
    switch (dt) {
        inline .i16, .i32, .i64, .sym, .f64 => |ty| {
            const src = dense.payloadConst(ty);
            const dst: [*]ty.ElemType() = @ptrCast(kept.ptr);
            var start: usize = 0;
            while (start < len and n < bins.count) : (start += kernels.chunk_len) {
                for (src[start..@min(start + kernels.chunk_len, len)]) |x| {
                    const off = bins.index(x);
                    const w = &words[off >> 6];
                    const bit: u64 = @as(u64, 1) << @intCast(off & 63);
                    if (w.* & bit == 0) {
                        w.* |= bit;
                        if (!count_only) dst[n] = x;
                        n += 1;
                    }
                }
            }
        },
        else => unreachable,
    }
    if (count_only) return heap.intValue(@intCast(n));
    const out = try heap.allocDense(dt, n, null);
    @memcpy((out.rawBytes() + heap_mod.dense_payload_offset)[0 .. n * width], kept[0 .. n * width]);
    return Value.obj(&out.header);
}

fn monadNot(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (rhs.isBool()) return Value.fromBool(!rhs.asBool());
    if (rhs.isInt()) return Value.fromBool(rhs.asInt() == 0);
    if (rhs.isFloat()) return Value.fromBool(rhs.asFloat() == 0.0);
    if (rhs.isChar()) return Value.inlineInt(@intFromBool(rhs.asChar() == 0));
    if (isArray(rhs)) {
        const hdr = rhs.asObj();
        if (hdr.dtype == .val) return mapListMonad(vm, .tilde, hdr);
        if (hdr.dtype == .bit) {
            return kernels.compareArrayScalar(heap, vm.pool, .equal, hdr, Value.fromBool(false), false);
        }
        if (hdr.dtype == .u8) {
            var scratch: [1]usize = undefined;
            const out = try array_mod.initDenseWithShape(heap, .i8, array_mod.arrayDims(hdr, &scratch));
            errdefer heap.release(out);
            const d: *DenseHeader = @fieldParentPtr("header", out.asObj());
            for (d.payloadMut(.i8), 0..) |*x, i| x.* = @intFromBool((try array_mod.getElement(heap, hdr, i)).asChar() == 0);
            return out;
        }
        if (hdr.dtype.isNumeric()) {
            return kernels.compareArrayScalar(heap, vm.pool, .equal, hdr, Value.inlineInt(0), false);
        }
    }
    return error.Type;
}

fn monadIota(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        return heap.retain(d.keys);
    }
    if (isTable(rhs)) {
        const t: *const TableObj = @fieldParentPtr("header", rhs.asObj());
        return heap.retain(t.columns);
    }
    // Namespace key listing: `!`a`b` -> keys of dict at `a.b`
    if (isArray(rhs) and rhs.asObj().dtype == .sym) {
        const target = try monadValue(vm, rhs);
        defer heap.release(target);
        return monadIota(vm, target);
    }
    if (rhs.isInt()) {
        const n = rhs.asInt();
        if (n < 0) return array_mod.initRange(heap, n, 1, @intCast(-n));
        return array_mod.initIota(heap, @intCast(n));
    }
    // Odometer `!2 3` / `!101b` -> list of `d` coordinate vectors of length `prod(dims)`
    if (isArray(rhs) and (rhs.asObj().dtype.isSignedInt() or rhs.asObj().dtype == .bit)) {
        const hdr = rhs.asObj();
        const ndims = array_mod.arrayLen(hdr);
        if (ndims == 0) return array_mod.initDenseWithShape(heap, .i64, &.{ 0, 1 });
        if (ndims > 8) return error.Rank;
        var dims: [8]usize = undefined;
        var total: usize = 1;
        for (0..ndims) |d| {
            const elem = try array_mod.getElement(heap, hdr, d);
            defer heap.release(elem);
            const v: i64 = if (elem.isBool()) @intFromBool(elem.asBool()) else if (elem.isInt()) elem.asInt() else return error.Type;
            if (v < 0) return error.Domain;
            dims[d] = @intCast(v);
            total = std.math.mul(usize, total, dims[d]) catch return error.OutOfMemory;
        }
        const out = try array_mod.initDense(heap, .val, ndims);
        errdefer heap.release(out);
        const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
        const slots = od.payloadMut(.val);
        @memset(slots, Value.nil());

        var stride: usize = total;
        for (0..ndims) |d| {
            stride = if (dims[d] == 0) 0 else stride / dims[d];
            const row = try array_mod.initDense(heap, .i32, total);
            const rdst = @as(*DenseHeader, @fieldParentPtr("header", row.asObj())).payloadMut(.i32);
            if (dims[d] > 0) {
                for (0..total) |i| {
                    rdst[i] = @intCast((i / stride) % dims[d]);
                }
            }
            slots[d] = row;
        }
        return out;
    }
    return error.Type;
}

// Both forms of ^ preserve keys, nested lists and array dimensions.
fn mapNulls(heap: *Heap, fill: ?Value, rhs: Value) KError!Value {
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        const values = try mapNulls(heap, fill, d.values);
        defer heap.release(values);
        return table_mod.makeDict(heap, d.keys, values);
    }
    if (isTable(rhs)) {
        const Ctx = struct { heap: *Heap, fill: ?Value };
        return table_mod.mapTableColumns(heap, @fieldParentPtr("header", rhs.asObj()), Ctx{ .heap = heap, .fill = fill }, struct {
            fn column(context: Ctx, col: Value) KError!Value {
                return mapNulls(context.heap, context.fill, col);
            }
        }.column);
    }
    if (isArray(rhs)) {
        const h = rhs.asObj();
        if (h.rank > 1) {
            var scratch: [1]usize = undefined;
            const flat = try array_mod.reshape(heap, h, &.{array_mod.arrayLen(h)});
            defer heap.release(flat);
            const mapped = try mapNulls(heap, fill, flat);
            defer heap.release(mapped);
            return array_mod.reshape(heap, mapped.asObj(), array_mod.arrayDims(h, &scratch));
        }
        if (h.dtype == .val) {
            const out = try table_mod.ValListBuilder.init(heap, array_mod.axis0Len(h));
            errdefer out.deinit();
            for (out.slots, 0..) |*slot, i| {
                const child = try array_mod.getAxis0Item(heap, h, i);
                defer heap.release(child);
                slot.* = try mapNulls(heap, fill, child);
            }
            return out.finishTighten();
        }
    }
    return if (fill) |v| fillNulls(heap, v, rhs) else monadIsNull(heap, rhs);
}

fn monadIsNull(heap: *Heap, rhs: Value) KError!Value {
    if (isAtom(rhs)) return Value.fromBool(isScalarNull(rhs));
    if (!isArray(rhs)) return error.Type;
    const hdr = rhs.asObj();
    const len = array_mod.arrayLen(hdr);
    // `.bit`/`.i8`/`.i16`/`.i32` cannot represent `int_null` (`minInt(i64)`) -> all-zero `.bit` in O(1) memset!
    switch (hdr.dtype) {
        .bit, .i8, .i16, .i32 => return array_mod.initDense(heap, .bit, len),
        .u8 => return kernels.compareArrayScalar(heap, null, .equal, hdr, Value.char(' '), false),
        .i64 => {
            const null_v = try heap.intValue(value_mod.int_null);
            defer heap.release(null_v);
            return kernels.compareArrayScalar(heap, null, .equal, hdr, null_v, false);
        },
        .f32, .f64 => |dt_tag| {
            const out = try array_mod.initDense(heap, .bit, len);
            errdefer heap.release(out);
            const words = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.bit);
            switch (dt_tag) {
                inline .f32, .f64 => |dt| {
                    if (array_mod.contiguousSlice(dt, hdr)) |src| {
                        const T = dt.ElemType();
                        const lanes = if (dt == .f64) 4 else 8;
                        const Vec = @Vector(lanes, T);
                        const MaskInt = if (dt == .f64) u4 else u8;
                        var w_idx: usize = 0;
                        var i: usize = 0;
                        while (i + 64 <= len) : ({
                            i += 64;
                            w_idx += 1;
                        }) {
                            var word: u64 = 0;
                            var sub: usize = 0;
                            while (sub < 64) : (sub += lanes) {
                                const v: Vec = src[i + sub ..][0..lanes].*;
                                const bits: MaskInt = @bitCast(v != v);
                                word |= @as(u64, bits) << @intCast(sub);
                            }
                            words[w_idx] = word;
                        }
                        while (i < len) : (i += 1) {
                            if (src[i] != src[i]) array_mod.bitSet(words, i, true);
                        }
                        return out;
                    }
                },
                else => unreachable,
            }
            heap.release(out);
        },
        .sym => {
            if (array_mod.contiguousSlice(.sym, hdr)) |src| {
                const out = try array_mod.initDense(heap, .bit, len);
                errdefer heap.release(out);
                const words = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.bit);
                for (src, 0..) |s, i| {
                    if (s == 0) array_mod.bitSet(words, i, true);
                }
                return out;
            }
        },
        else => {},
    }
    const out = try array_mod.initDense(heap, .bit, len);
    errdefer heap.release(out);
    const words = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.bit);
    for (0..len) |i| {
        const elem = try array_mod.getElement(heap, hdr, i);
        defer heap.release(elem);
        if (isScalarNull(elem)) array_mod.bitSet(words, i, true);
    }
    return out;
}

pub fn isScalarNull(v: Value) bool {
    return switch (v.tag()) {
        .int => v.asInt() == value_mod.int_null,
        .float, .float32 => std.math.isNan(v.asFloat()),
        .sym => v.asSym() == 0,
        .char => v.asChar() == ' ',
        .nil => true,
        else => false,
    };
}

fn monadCount(heap: *Heap, rhs: Value) KError!Value {
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        return heap.intValue(@intCast(array_mod.axis0Len(d.values.asObj())));
    }
    if (isTable(rhs)) {
        const t: *const TableObj = @fieldParentPtr("header", rhs.asObj());
        return heap.intValue(@intCast(table_mod.tableRowCount(t)));
    }
    if (isArray(rhs)) {
        var scratch: [1]usize = undefined;
        const dims = array_mod.arrayDims(rhs.asObj(), &scratch);
        return heap.intValue(@intCast(dims[0]));
    }
    return Value.inlineInt(1);
}

fn floorDenseToInt(heap: *Heap, comptime dt: DType, src: []const dt.ElemType()) KError!Value {
    const T = dt.ElemType();
    const len = src.len;
    const out32 = try array_mod.initDense(heap, .i32, len);
    var out32_live = true;
    errdefer if (out32_live) heap.release(out32);
    const dst32 = @as(*DenseHeader, @fieldParentPtr("header", out32.asObj())).payloadMut(.i32);

    const min_i32_f: T = if (dt == .f64) -2147483647.0 else -2147483520.0;
    const max_i32_f: T = if (dt == .f64) 2147483647.0 else 2147483520.0;
    const lanes = if (dt == .f64) 4 else 8;
    const VecF = @Vector(lanes, T);
    const VecI = @Vector(lanes, i32);
    const lo_v: VecF = @splat(min_i32_f);
    const hi_v: VecF = @splat(max_i32_f);

    var i: usize = 0;
    var overflow_at: ?usize = null;
    while (i + lanes <= len) : (i += lanes) {
        const v: VecF = src[i..][0..lanes].*;
        const fl = @floor(v);
        if (@reduce(.And, (fl >= lo_v) & (fl <= hi_v))) {
            const iv: VecI = @intFromFloat(fl);
            dst32[i..][0..lanes].* = iv;
        } else {
            overflow_at = i;
            break;
        }
    }
    if (overflow_at == null) {
        while (i < len) : (i += 1) {
            const fl = @floor(src[i]);
            if (fl >= min_i32_f and fl <= max_i32_f) {
                dst32[i] = @intFromFloat(fl);
            } else {
                overflow_at = i;
                break;
            }
        }
    }
    if (overflow_at == null) return out32;

    // Fallback to i64 when any element is NaN/Inf or outside i32 range
    const start = overflow_at.?;
    const out64 = try array_mod.initDense(heap, .i64, len);
    errdefer heap.release(out64);
    const dst64 = @as(*DenseHeader, @fieldParentPtr("header", out64.asObj())).payloadMut(.i64);
    for (0..start) |k| dst64[k] = dst32[k];
    heap.release(out32);
    out32_live = false;
    for (start..len) |k| {
        const f: f64 = @floatCast(src[k]);
        if (!std.math.isFinite(f)) {
            dst64[k] = value_mod.int_null;
        } else {
            const fl = @floor(f);
            dst64[k] = if (fl >= -9.223372036854774e18 and fl <= 9.223372036854774e18)
                @intFromFloat(fl)
            else
                value_mod.int_null;
        }
    }
    return out64;
}

fn monadFloorLower(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (rhs.isFloat()) {
        const f = rhs.asFloat();
        if (!std.math.isFinite(f)) return heap.intValue(value_mod.int_null);
        return heap.intValue(@intFromFloat(@floor(f)));
    }
    if (rhs.isInt()) return heap.retain(rhs);
    if (rhs.isChar()) return Value.char(std.ascii.toLower(rhs.asChar()));
    if (isArray(rhs)) {
        const hdr = rhs.asObj();
        const len = array_mod.arrayLen(hdr);
        if (hdr.dtype == .u8) {
            const dense = try array_mod.ensureDense(heap, @constCast(hdr));
            defer heap.releaseHeader(&dense.header);
            const src = dense.payloadConst(.u8);
            const out = try array_mod.initDense(heap, .u8, len);
            errdefer heap.release(out);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.u8);
            for (src, dst) |c, *d| {
                d.* = if (c >= 'A' and c <= 'Z') c + 32 else c;
            }
            return out;
        }
        if (hdr.dtype == .f64) {
            const dense = try array_mod.ensureDense(heap, @constCast(hdr));
            defer heap.releaseHeader(&dense.header);
            return floorDenseToInt(heap, .f64, dense.payloadConst(.f64));
        }
        if (hdr.dtype == .f32) {
            const dense = try array_mod.ensureDense(heap, @constCast(hdr));
            defer heap.releaseHeader(&dense.header);
            return floorDenseToInt(heap, .f32, dense.payloadConst(.f32));
        }
        if (hdr.dtype.isSignedInt()) return heap.retain(rhs);
        if (hdr.dtype == .val) return mapListMonad(vm, .underscore, hdr);
    }
    return error.Type;
}

fn monadString(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (isArray(rhs)) {
        const hdr = rhs.asObj();
        const len = array_mod.axis0Len(hdr);
        const out = try array_mod.initDense(heap, .val, len);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..len) |i| {
            const elem = try array_mod.getAxis0Item(heap, hdr, i);
            defer heap.release(elem);
            slots[i] = try monadString(vm, elem);
        }
        return out;
    }
    const text = if (rhs.isSym())
        try vm.allocator.dupe(u8, vm.symbols.nameOf(rhs.asSym()))
    else if (rhs.isChar())
        try vm.allocator.dupe(u8, &.{rhs.asChar()})
    else if (rhs.isBool())
        try vm.allocator.dupe(u8, if (rhs.asBool()) "1" else "0")
    else
        try render_mod.formatValue(vm.allocator, heap, vm.symbols, rhs);
    defer vm.allocator.free(text);
    return array_mod.fromSlice(heap, .u8, text);
}

fn monadType(vm: *Vm, rhs: Value) KError!Value {
    const name: []const u8 = switch (rhs.tag()) {
        .bool => "i",
        .char => "c",
        .int => "i",
        .float, .float32 => "f",
        .sym => "s",
        .builtin => "v",
        .closure => blk: {
            const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", rhs.asHeapHeader());
            break :blk switch (clos.payload) {
                .bytecode, .native => "o",
                .projection => "p",
                .composition => "q",
                .derived => "r",
                .forced_monad => "v",
            };
        },
        .nil => "n",
        .obj => switch (rhs.asObj().kind) {
            .dict => "a",
            .table => "M",
            .dense_array, .strided_view, .range_array, .string_array => switch (rhs.asObj().dtype) {
                .bit => "I",
                .u8 => "C",
                .i8, .i16, .i32, .i64 => "I",
                .f16, .bf16, .f32, .f64 => "F",
                .sym => "S",
                .val => "A",
            },
            else => "o",
        },
    };
    return Value.sym(try vm.symbols.intern(name));
}

fn monadValue(vm: *Vm, rhs: Value) KError!Value {
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        return vm.heap.retain(d.values);
    }
    if (rhs.isSym()) {
        return vm.heap.retain(vm.getGlobal(rhs.asSym()) orelse return error.Name);
    }
    // Namespace path lookup: `.`a`b` -> global `a` then dict key `` `b ``
    if (isArray(rhs) and rhs.asObj().dtype == .sym) {
        const sh = rhs.asObj();
        const n = array_mod.arrayLen(sh);
        if (n == 0) return error.Domain;
        const root_sv = try array_mod.getElement(vm.heap, sh, 0);
        var cur = vm.heap.retain(vm.getGlobal(root_sv.asSym()) orelse return error.Name);
        errdefer vm.heap.release(cur);
        for (1..n) |i| {
            const kv = try array_mod.getElement(vm.heap, sh, i);
            if (!isDict(cur)) return error.Type;
            const d: *const DictObj = @fieldParentPtr("header", cur.asObj());
            const next = try table_mod.dictLookup(vm.heap, d, kv);
            vm.heap.release(cur);
            cur = next;
        }
        return cur;
    }
    if (rhs.isChar()) {
        const buf = [1]u8{rhs.asChar()};
        return vm.evalSource(&buf);
    }
    if (isArray(rhs) and rhs.asObj().dtype == .u8) {
        const dense = try array_mod.ensureDense(vm.heap, @constCast(rhs.asObj()));
        defer vm.heap.releaseHeader(&dense.header);
        return vm.evalSource(dense.payloadConst(.u8));
    }
    return error.Type;
}

fn mapListMonad(vm: *Vm, verb: VerbKind, hdr: *const ObjHeader) KError!Value {
    const heap = vm.heap;
    const len = array_mod.arrayLen(hdr);
    const out = try array_mod.initDense(heap, .val, len);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..len) |i| {
        const elem = try array_mod.getElement(heap, hdr, i);
        defer heap.release(elem);
        slots[i] = try evalMonad(vm, verb, elem);
    }
    return table_mod.tightenList(heap, out);
}

// ---------------------------------------------------------------------------
// Dyadic Verbs
// ---------------------------------------------------------------------------

pub fn evalDyad(vm: *Vm, verb: VerbKind, lhs: Value, rhs: Value) KError!Value {
    return evalDyadReuse(vm, verb, lhs, rhs, false, false);
}

pub fn evalDyadReuse(vm: *Vm, verb: VerbKind, lhs: Value, rhs: Value, reuse_lhs: bool, reuse_rhs: bool) KError!Value {
    const heap = vm.heap;
    return switch (verb) {
        .colon => heap.retain(rhs),
        .plus => dyadArithmetic(vm, .add, lhs, rhs, reuse_lhs, reuse_rhs),
        .minus => dyadArithmetic(vm, .sub, lhs, rhs, reuse_lhs, reuse_rhs),
        .star => dyadArithmetic(vm, .mul, lhs, rhs, reuse_lhs, reuse_rhs),
        .percent => dyadArithmetic(vm, .div, lhs, rhs, reuse_lhs, reuse_rhs),
        .amp => dyadArithmetic(vm, .min, lhs, rhs, reuse_lhs, reuse_rhs),
        .pipe => dyadArithmetic(vm, .max, lhs, rhs, reuse_lhs, reuse_rhs),
        .lt => dyadCompare(vm, .less, lhs, rhs),
        .gt => dyadCompare(vm, .more, lhs, rhs),
        .eq => dyadCompare(vm, .equal, lhs, rhs),
        .tilde => Value.fromBool(try deepMatch(heap, lhs, rhs)),
        .bang => dyadBang(vm, lhs, rhs),
        .comma => dyadConcat(heap, lhs, rhs),
        .hash => dyadTakeReshape(vm, lhs, rhs),
        .underscore => dyadDropCut(vm, lhs, rhs),
        .caret => dyadCaret(heap, lhs, rhs),
        .dollar => dyadCast(vm, lhs, rhs),
        .question => if (lhs.isInt()) random.sample(vm, lhs.asInt(), rhs) else dyadFind(heap, lhs, rhs),
        .at => evalIndexOpts(vm, lhs, &.{rhs}, false),
        .dot => dyadDot(vm, lhs, rhs),
    };
}

inline fn pickReusableDense(v: Value, allow: bool) ?*DenseHeader {
    if (!allow or !v.isObj()) return null;
    const hdr = v.asObj();
    if (hdr.kind == .dense_array and hdr.ref_count == 1) {
        return @fieldParentPtr("header", hdr);
    }
    return null;
}

fn scalarKeepsF32(v: Value) ?f32 {
    if (v.isFloat()) {
        const f = v.asFloat();
        if (!std.math.isFinite(f) or @abs(f) <= std.math.floatMax(f32)) return @floatCast(f);
        return null;
    }
    if (v.isBool()) return if (v.asBool()) 1.0 else 0.0;
    if (v.isInt()) {
        const x = v.asInt();
        if (x >= std.math.minInt(i32) and x <= std.math.maxInt(i32)) return @floatFromInt(x);
    }
    return null;
}

fn tryCudaBinaryArrays(vm: *Vm, op: kernels.BinaryOp, lh: *const ObjHeader, rh: *const ObjHeader, reuse: ?*DenseHeader) KError!?Value {
    if (comptime !gpu_mod.is_gpu_host) return null;
    if (op == .min or op == .max) return null; // GPU extrema can discard NaNs.
    if (lh.kind != .dense_array or rh.kind != .dense_array or lh.dtype != .f32 or rh.dtype != .f32) return null;
    const ld: *const DenseHeader = @fieldParentPtr("header", lh);
    const rd: *const DenseHeader = @fieldParentPtr("header", rh);
    if (lh.rank != rh.rank or ld.len != rd.len or ld.len == 0) return null;
    var ls_buf: [1]usize = undefined;
    var rs_buf: [1]usize = undefined;
    const ldims = ld.dimsSlice(&ls_buf);
    const rdims = rd.dimsSlice(&rs_buf);
    if (!std.mem.eql(usize, ldims, rdims)) return null;
    const any_cached = lh.flags.gpu_cached or rh.flags.gpu_cached;
    const eager_ok = if (comptime gpu_mod.is_metal)
        (vm.gpu_mode == .metal and ld.len >= 65_536)
    else
        ((vm.gpu_mode == .metal and ld.len >= 65_536) or ld.len >= gpu_mod.default_unary_min_len);
    if (!any_cached and !eager_ok) return null;

    const g = vm.ensureGpu() orelse return null;
    const out_dims: ?[]const usize = if (lh.rank >= 2) ldims else null;
    const out: *DenseHeader = if (reuse) |r| blk: {
        if (r.header.dtype == .f32 and r.header.rank == lh.rank and r.len == ld.len) {
            vm.heap.retainHeader(&r.header);
            break :blk r;
        }
        break :blk try vm.heap.allocDense(.f32, ld.len, out_dims);
    } else try vm.heap.allocDense(.f32, ld.len, out_dims);
    errdefer vm.heap.releaseHeader(&out.header);

    if (g.binaryF32Resident(@backingInt(op), ld, rd, out, ld.len)) {
        return Value.obj(&out.header);
    }
    vm.heap.releaseHeader(&out.header);
    return null;
}

fn tryCudaBinaryScalar(vm: *Vm, op: kernels.BinaryOp, ah: *const ObjHeader, scalar: Value, swap: bool, reuse: ?*DenseHeader) KError!?Value {
    if (comptime !gpu_mod.is_gpu_host) return null;
    if (op == .min or op == .max) return null; // GPU extrema can discard NaNs.
    if (ah.kind != .dense_array or ah.dtype != .f32) return null;
    const s = scalarKeepsF32(scalar) orelse return null;
    const ad: *const DenseHeader = @fieldParentPtr("header", ah);
    if (ad.len == 0) return null;
    const eager_ok = if (comptime gpu_mod.is_metal)
        (vm.gpu_mode == .metal and ad.len >= 65_536)
    else
        ((vm.gpu_mode == .metal and ad.len >= 65_536) or ad.len >= gpu_mod.default_unary_min_len);
    if (!ah.flags.gpu_cached and !eager_ok) return null;

    const g = vm.ensureGpu() orelse return null;
    var s_buf: [1]usize = undefined;
    const dims = ad.dimsSlice(&s_buf);
    const out_dims: ?[]const usize = if (ah.rank >= 2) dims else null;
    const out: *DenseHeader = if (reuse) |r| blk: {
        if (r.header.dtype == .f32 and r.header.rank == ah.rank and r.len == ad.len) {
            vm.heap.retainHeader(&r.header);
            break :blk r;
        }
        break :blk try vm.heap.allocDense(.f32, ad.len, out_dims);
    } else try vm.heap.allocDense(.f32, ad.len, out_dims);
    errdefer vm.heap.releaseHeader(&out.header);

    if (g.binaryScalarF32Resident(@backingInt(op), ad, s, swap, out, ad.len)) {
        return Value.obj(&out.header);
    }
    vm.heap.releaseHeader(&out.header);
    return null;
}

fn tryGpuBroadcast2DCol(
    vm: *Vm,
    op: kernels.BinaryOp,
    mat_hdr: *const ObjHeader,
    vec_hdr: *const ObjHeader,
    swap: bool,
    reuse: ?*DenseHeader,
) KError!?Value {
    if (comptime !gpu_mod.is_gpu_host) return null;
    if (op == .min or op == .max) return null; // GPU extrema can discard NaNs.
    const m_gpu_dt = mat_hdr.dtype == .f32 or mat_hdr.dtype == .f16 or mat_hdr.dtype == .bf16;
    const v_gpu_dt = vec_hdr.dtype == .f32 or vec_hdr.dtype == .f16 or vec_hdr.dtype == .bf16;
    if (mat_hdr.kind != .dense_array or vec_hdr.kind != .dense_array or !m_gpu_dt or !v_gpu_dt) return null;
    if (mat_hdr.rank < 2 or vec_hdr.rank != mat_hdr.rank - 1) return null;
    const md: *const DenseHeader = @fieldParentPtr("header", mat_hdr);
    const vd: *const DenseHeader = @fieldParentPtr("header", vec_hdr);
    var m_buf: [1]usize = undefined;
    var v_buf: [1]usize = undefined;
    const mdims = md.dimsSlice(&m_buf);
    const vdims = vd.dimsSlice(&v_buf);
    const cols = mdims[mdims.len - 1];
    if (cols == 0 or md.len == 0 or !std.mem.eql(usize, mdims[0 .. mdims.len - 1], vdims)) return null;
    const rows = vd.len;
    const any_cached = mat_hdr.flags.gpu_cached or vec_hdr.flags.gpu_cached;
    const eager_ok = if (comptime gpu_mod.is_metal)
        (vm.gpu_mode == .metal and md.len >= 65_536)
    else
        ((vm.gpu_mode == .metal and md.len >= 65_536) or md.len >= gpu_mod.default_unary_min_len);
    if (!any_cached and !eager_ok) return null;

    const g = vm.ensureGpu() orelse return null;
    const out: *DenseHeader = if (reuse) |r| blk: {
        var r_buf: [1]usize = undefined;
        if (r.header.dtype == .f32 and r.header.rank == mat_hdr.rank and r.len == md.len and std.mem.eql(usize, r.dimsSlice(&r_buf), mdims)) {
            vm.heap.retainHeader(&r.header);
            break :blk r;
        }
        break :blk try vm.heap.allocDense(.f32, md.len, mdims);
    } else try vm.heap.allocDense(.f32, md.len, mdims);
    errdefer vm.heap.releaseHeader(&out.header);

    if (g.broadcast2DF32Resident(@backingInt(op), md, vd, out, rows, cols, false, swap)) {
        return Value.obj(&out.header);
    }
    vm.heap.releaseHeader(&out.header);
    return null;
}

fn dyadArithmetic(vm: *Vm, op: kernels.BinaryOp, lhs: Value, rhs: Value, reuse_lhs: bool, reuse_rhs: bool) KError!Value {
    const heap = vm.heap;
    const l_arr = isArray(lhs);
    const r_arr = isArray(rhs);

    // Fast SIMD path for numeric arrays (+ O(1) RangeArray +/- RangeArray fusion + COW in-place reuse!)
    if (l_arr and r_arr) {
        const lh = lhs.asObj();
        const rh = rhs.asObj();
        if (lh.kind == .range_array and rh.kind == .range_array and (op == .add or op == .sub)) {
            const lr: *const heap_mod.RangeArray = @fieldParentPtr("header", lh);
            const rr: *const heap_mod.RangeArray = @fieldParentPtr("header", rh);
            if (lr.len != rr.len) return error.Length;
            if (!lr.hasIntNull() and !rr.hasIntNull()) {
                const sign: i128 = if (op == .add) 1 else -1;
                if (try checkedRange(heap, lr.start + sign * rr.start, lr.step + sign * rr.step, lr.len)) |v| return v;
            }
        }
        if (lh.dtype.isNumeric() and rh.dtype.isNumeric()) {
            // Leading-axes broadcast matching K list-of-rows conformability:
            // `(..., M, N) op (..., M)` (e.g. `z - |/ 'z`, `s - (|/')'s`, `e % (+/')'e`) and symmetric.
            if (lh.rank >= 2 and rh.rank == lh.rank - 1) {
                var l_buf: [1]usize = undefined;
                var r_buf: [1]usize = undefined;
                const ldims = array_mod.arrayDims(lh, &l_buf);
                const rdims = array_mod.arrayDims(rh, &r_buf);
                if (std.mem.eql(usize, ldims[0 .. ldims.len - 1], rdims)) {
                    const reuse = pickReusableDense(lhs, reuse_lhs);
                    if (try tryGpuBroadcast2DCol(vm, op, lh, rh, false, reuse)) |gpu_val| return gpu_val;
                    return kernels.broadcast2DReuse(heap, vm.pool, op, lh, rh, false, false, reuse);
                }
            } else if (rh.rank >= 2 and lh.rank == rh.rank - 1) {
                var l_buf: [1]usize = undefined;
                var r_buf: [1]usize = undefined;
                const ldims = array_mod.arrayDims(lh, &l_buf);
                const rdims = array_mod.arrayDims(rh, &r_buf);
                if (std.mem.eql(usize, rdims[0 .. rdims.len - 1], ldims)) {
                    const reuse = pickReusableDense(rhs, reuse_rhs);
                    if (try tryGpuBroadcast2DCol(vm, op, rh, lh, true, reuse)) |gpu_val| return gpu_val;
                    return kernels.broadcast2DReuse(heap, vm.pool, op, rh, lh, false, true, reuse);
                }
            }
            const reuse = pickReusableDense(lhs, reuse_lhs) orelse pickReusableDense(rhs, reuse_rhs);
            if (try tryCudaBinaryArrays(vm, op, lh, rh, reuse)) |gpu_val| return gpu_val;
            return kernels.binaryArraysReuse(heap, vm.pool, op, lh, rh, reuse);
        }
        return conformBinaryList(vm, binaryToVerb(op), lh, rh);
    }
    if ((lhs.isObj() and !l_arr) or (rhs.isObj() and !r_arr)) {
        if (isDict(lhs) or isDict(rhs) or isTable(lhs) or isTable(rhs)) {
            return liftDyadDictTable(vm, binaryToVerb(op), lhs, rhs);
        }
    }
    if (l_arr) {
        const lh = lhs.asObj();
        if (lh.kind == .range_array and rhs.isInt()) {
            if (try tryRangeScalarOp(heap, op, @fieldParentPtr("header", lh), rhs.asInt(), false)) |rv| return rv;
        }
        if (lh.dtype.isNumeric() and isNumericScalar(rhs)) {
            const reuse = pickReusableDense(lhs, reuse_lhs);
            if (try tryCudaBinaryScalar(vm, op, lh, rhs, false, reuse)) |gpu_val| return gpu_val;
            return kernels.binaryArrayScalarWithPool(heap, vm.pool, op, lh, rhs, false, reuse);
        }
        return conformArrayScalar(vm, binaryToVerb(op), lh, rhs, false);
    }
    if (r_arr) {
        const rh = rhs.asObj();
        if (rh.kind == .range_array and lhs.isInt()) {
            if (try tryRangeScalarOp(heap, op, @fieldParentPtr("header", rh), lhs.asInt(), true)) |rv| return rv;
        }
        if (rh.dtype.isNumeric() and isNumericScalar(lhs)) {
            const reuse = pickReusableDense(rhs, reuse_rhs);
            if (try tryCudaBinaryScalar(vm, op, rh, lhs, true, reuse)) |gpu_val| return gpu_val;
            return kernels.binaryArrayScalarWithPool(heap, vm.pool, op, rh, lhs, true, reuse);
        }
        return conformArrayScalar(vm, binaryToVerb(op), rh, lhs, true);
    }

    // Scalar op Scalar (supporting char as signed/unsigned byte in arithmetic)
    if (op == .div or lhs.isFloat() or rhs.isFloat()) {
        const lf = try scalarToF64(lhs);
        const rf = try scalarToF64(rhs);
        const r: f64 = switch (op) {
            .add => lf + rf,
            .sub => lf - rf,
            .mul => lf * rf,
            .div => lf / rf,
            .min => kernels.floatExtreme(true, lf, rf),
            .max => kernels.floatExtreme(false, lf, rf),
        };
        return Value.float(r);
    }
    if (lhs.isBool() and rhs.isBool() and (op == .min or op == .max)) {
        return Value.fromBool(if (op == .min) (lhs.asBool() and rhs.asBool()) else (lhs.asBool() or rhs.asBool()));
    }
    const li = try scalarToI64(lhs);
    const ri = try scalarToI64(rhs);
    return heap.intValue(try kernels.checkedInt(op, li, ri));
}

fn dyadCompare(vm: *Vm, op: kernels.CompareOp, lhs: Value, rhs: Value) KError!Value {
    const heap = vm.heap;
    const l_arr = isArray(lhs);
    const r_arr = isArray(rhs);

    if (l_arr and r_arr) {
        const lh = lhs.asObj();
        const rh = rhs.asObj();
        if (lh.dtype.isNumeric() and rh.dtype.isNumeric() and lh.rank == rh.rank) {
            return kernels.compareArraysWithPool(heap, vm.pool, op, lh, rh);
        }
        if (lh.dtype == .u8 and rh.dtype == .u8) {
            if (array_mod.arrayLen(lh) != array_mod.arrayLen(rh)) return error.Length;
            const len = array_mod.arrayLen(lh);
            const out = try array_mod.initDense(heap, .bit, len);
            errdefer heap.release(out);
            const words = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.bit);
            for (0..len) |i| {
                const a = (try array_mod.getElement(heap, lh, i)).asChar();
                const b = (try array_mod.getElement(heap, rh, i)).asChar();
                const hit = switch (op) {
                    .less => a < b,
                    .more => a > b,
                    .equal => a == b,
                };
                if (hit) array_mod.bitSet(words, i, true);
            }
            return out;
        }
        return conformBinaryList(vm, compareToVerb(op), lh, rh);
    }
    if ((lhs.isObj() and !l_arr) or (rhs.isObj() and !r_arr)) {
        if (isDict(lhs) or isDict(rhs) or isTable(lhs) or isTable(rhs)) {
            return liftDyadDictTable(vm, compareToVerb(op), lhs, rhs);
        }
    }
    if (l_arr) {
        const lh = lhs.asObj();
        if ((lh.dtype.isNumeric() and isNumericScalar(rhs)) or (lh.dtype == .u8 and rhs.isChar())) {
            return kernels.compareArrayScalar(heap, vm.pool, op, lh, rhs, false);
        }
        return conformArrayScalar(vm, compareToVerb(op), lh, rhs, false);
    }
    if (r_arr) {
        const rh = rhs.asObj();
        if ((rh.dtype.isNumeric() and isNumericScalar(lhs)) or (rh.dtype == .u8 and lhs.isChar())) {
            return kernels.compareArrayScalar(heap, vm.pool, op, rh, lhs, true);
        }
        return conformArrayScalar(vm, compareToVerb(op), rh, lhs, true);
    }

    if (lhs.isChar() and rhs.isChar()) {
        const a = lhs.asChar();
        const b = rhs.asChar();
        return Value.fromBool(switch (op) {
            .less => a < b,
            .more => a > b,
            .equal => a == b,
        });
    }
    if (lhs.isSym() and rhs.isSym()) {
        if (op == .equal) return Value.fromBool(lhs.asSym() == rhs.asSym());
        return Value.fromBool(compareValuesLex(vm, lhs, rhs) == (if (op == .less) std.math.Order.lt else .gt));
    }
    if (lhs.isFloat() or rhs.isFloat()) {
        const lf = try scalarToF64(lhs);
        const rf = try scalarToF64(rhs);
        return Value.fromBool(switch (op) {
            .less => lf < rf,
            .more => lf > rf,
            .equal => lf == rf,
        });
    }
    const li = try scalarToI64(lhs);
    const ri = try scalarToI64(rhs);
    return Value.fromBool(switch (op) {
        .less => li < ri,
        .more => li > ri,
        .equal => li == ri,
    });
}

fn conformBinaryList(vm: *Vm, verb: VerbKind, lh: *const ObjHeader, rh: *const ObjHeader) KError!Value {
    const heap = vm.heap;
    const len = array_mod.axis0Len(lh);
    if (len != array_mod.axis0Len(rh)) return error.Length;
    const out = try array_mod.initDense(heap, .val, len);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..len) |i| {
        const a = try array_mod.getAxis0Item(heap, lh, i);
        defer heap.release(a);
        const b = try array_mod.getAxis0Item(heap, rh, i);
        defer heap.release(b);
        slots[i] = try evalDyad(vm, verb, a, b);
    }
    return table_mod.tightenList(heap, out);
}

fn conformArrayScalar(vm: *Vm, verb: VerbKind, ah: *const ObjHeader, sc: Value, sc_on_left: bool) KError!Value {
    const heap = vm.heap;
    const len = array_mod.axis0Len(ah);
    // Compare interned IDs directly, without boxing a boolean for every row.
    // Keep the generic empty-list and nested-array semantics below.
    if (verb == .eq and sc.isSym() and ah.rank == 1 and len != 0) {
        if (array_mod.contiguousSlice(.sym, ah)) |ids| {
            const bits = try heap.allocDense(.bit, len, null);
            for (bits.payloadMut(.bit), 0..) |*word, i| {
                const start = i * 64;
                word.* = kernels.simdCompareScalarWord(u32, .equal, ids[start..@min(start + 64, len)], sc.asSym());
            }
            return Value.obj(&bits.header);
        }
    }
    if (len == 0 and ah.dtype == .val and isNumericScalar(sc)) {
        if (ah.prototype()) |p| {
            const mapped = if (sc_on_left) try evalDyad(vm, verb, sc, p) else try evalDyad(vm, verb, p, sc);
            defer heap.release(mapped);
            return array_mod.emptyWithPrototype(heap, try fillLike(heap, mapped));
        }
        return array_mod.emptyWithPrototype(heap, try table_mod.repeatScalar(heap, sc, 0));
    }
    const out = try array_mod.initDense(heap, .val, len);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..len) |i| {
        const a = try array_mod.getAxis0Item(heap, ah, i);
        defer heap.release(a);
        slots[i] = if (sc_on_left) try evalDyad(vm, verb, sc, a) else try evalDyad(vm, verb, a, sc);
    }
    return table_mod.tightenList(heap, out);
}

pub fn deepMatch(heap: *Heap, a: Value, b: Value) KError!bool {
    if (a.raw == b.raw) return true;
    if ((a.isInt() or a.isBool()) and (b.isInt() or b.isBool())) {
        const ia: i64 = if (a.isBool()) @intFromBool(a.asBool()) else a.asInt();
        const ib: i64 = if (b.isBool()) @intFromBool(b.asBool()) else b.asInt();
        return ia == ib;
    }
    if (a.isFloat() and b.isFloat()) {
        const fa = a.asFloat();
        const fb = b.asFloat();
        if (std.math.isNan(fa) and std.math.isNan(fb)) return true;
        return fa == fb;
    }
    if (isDict(a) and isDict(b)) {
        const da: *const DictObj = @fieldParentPtr("header", a.asObj());
        const db: *const DictObj = @fieldParentPtr("header", b.asObj());
        return (try deepMatch(heap, da.keys, db.keys)) and (try deepMatch(heap, da.values, db.values));
    }
    if (isTable(a) and isTable(b)) {
        const ta: *const TableObj = @fieldParentPtr("header", a.asObj());
        const tb: *const TableObj = @fieldParentPtr("header", b.asObj());
        return (try deepMatch(heap, ta.columns, tb.columns)) and (try deepMatch(heap, ta.values, tb.values));
    }
    if (isArray(a) and isArray(b)) {
        const ah = a.asObj();
        const bh = b.asObj();
        if (ah.kind == .string_array and bh.kind == .string_array) {
            const sa: *const heap_mod.StringArray = @fieldParentPtr("header", ah);
            const sb: *const heap_mod.StringArray = @fieldParentPtr("header", bh);
            return sa.len == sb.len and std.mem.eql(u32, sa.offsets, sb.offsets) and std.mem.eql(u8, sa.bytes, sb.bytes);
        }
        if ((ah.kind == .string_array or bh.kind == .string_array) and ah.rank == bh.rank) {
            const sa_hdr = if (ah.kind == .string_array) ah else bh;
            const other_hdr = if (ah.kind == .string_array) bh else ah;
            const sa: *const heap_mod.StringArray = @fieldParentPtr("header", sa_hdr);
            if (sa.len != array_mod.arrayLen(other_hdr)) return false;
            if (sa.len == 0) return dtypeFamily(other_hdr.dtype) == dtypeFamily(.val);
            if (other_hdr.dtype != .val) return false;
            for (0..sa.len) |i| {
                const s = sa.sliceAt(i);
                const eb = try array_mod.getElement(heap, other_hdr, i);
                defer heap.release(eb);
                if (!isArray(eb) or eb.asObj().dtype != .u8 or eb.asObj().rank != 1) return false;
                if (array_mod.contiguousSlice(.u8, eb.asObj())) |bs| {
                    if (!std.mem.eql(u8, s, bs)) return false;
                } else {
                    const ed = try array_mod.ensureDense(heap, @constCast(eb.asObj()));
                    defer heap.releaseHeader(&ed.header);
                    if (!std.mem.eql(u8, s, ed.payloadConst(.u8))) return false;
                }
            }
            return true;
        }
        if (ah.rank != bh.rank) {
            if (ah.dtype != .val and bh.dtype != .val) return false;
            const alen = array_mod.axis0Len(ah);
            if (alen != array_mod.axis0Len(bh)) return false;
            for (0..alen) |i| {
                const ea = try array_mod.getAxis0Item(heap, ah, i);
                defer heap.release(ea);
                const eb = try array_mod.getAxis0Item(heap, bh, i);
                defer heap.release(eb);
                if (!try deepMatch(heap, ea, eb)) return false;
            }
            return true;
        }
        var sa: [1]usize = undefined;
        var sb: [1]usize = undefined;
        if (!std.mem.eql(usize, array_mod.arrayDims(ah, &sa), array_mod.arrayDims(bh, &sb))) return false;
        const len = array_mod.arrayLen(ah);
        if (len == 0) {
            if (ah.prototype()) |p| return deepMatch(heap, p, bh.prototype() orelse return false);
            return bh.prototype() == null and dtypeFamily(ah.dtype) == dtypeFamily(bh.dtype);
        }
        // Allow `.val` and typed arrays to match element-by-element (e.g. `(,1) ~ 1_(2 3;1)`).
        if (ah.dtype != .val and bh.dtype != .val and dtypeFamily(ah.dtype) != dtypeFamily(bh.dtype)) {
            if (!((ah.dtype == .bit and bh.dtype.isSignedInt()) or (bh.dtype == .bit and ah.dtype.isSignedInt()))) {
                return false;
            }
        }
        for (0..len) |i| {
            const ea = try array_mod.getElement(heap, ah, i);
            defer heap.release(ea);
            const eb = try array_mod.getElement(heap, bh, i);
            defer heap.release(eb);
            if (!try deepMatch(heap, ea, eb)) return false;
        }
        return true;
    }
    return false;
}

fn dtypeFamily(dt: DType) u8 {
    return switch (dt) {
        .bit => 0,
        .u8 => 1,
        .i8, .i16, .i32, .i64 => 2,
        .f16, .bf16, .f32, .f64 => 3,
        .sym => 4,
        .val => 5,
    };
}

noinline fn divModSliceI32(m: i64, src: []const i32, dst: []i32) void {
    const len = src.len;
    if (m > 0) {
        const mi: i32 = @intCast(m);
        if ((m & (m - 1)) == 0) {
            const mask: i32 = mi - 1;
            const mask_v: @Vector(8, i32) = @splat(mask);
            var i: usize = 0;
            while (i + 8 <= len) : (i += 8) {
                const v: @Vector(8, i32) = src[i..][0..8].*;
                dst[i..][0..8].* = v & mask_v;
            }
            while (i < len) : (i += 1) dst[i] = src[i] & mask;
            return;
        }
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(m));
        const inv_v: @Vector(4, f64) = @splat(inv);
        const m64_v: @Vector(4, i64) = @splat(m);
        const zero_v: @Vector(4, i64) = @splat(0);
        var i: usize = 0;
        while (i + 4 <= len) : (i += 4) {
            const x32: @Vector(4, i32) = src[i..][0..4].*;
            const x64: @Vector(4, i64) = x32;
            const fx: @Vector(4, f64) = @floatFromInt(x32);
            const q: @Vector(4, i64) = @intFromFloat(@floor(fx * inv_v));
            var r = x64 - q * m64_v;
            r = @select(i64, r >= m64_v, r - m64_v, r);
            r = @select(i64, r < zero_v, r + m64_v, r);
            const r32: @Vector(4, i32) = @intCast(r);
            dst[i..][0..4].* = r32;
        }
        while (i < len) : (i += 1) dst[i] = @intCast(@mod(@as(i64, src[i]), m));
    } else {
        const d: i64 = -m;
        if ((d & (d - 1)) == 0) {
            const shift: u5 = @intCast(@ctz(@as(u64, @intCast(d))));
            const shift_v: @Vector(8, u5) = @splat(shift);
            var i: usize = 0;
            while (i + 8 <= len) : (i += 8) {
                const v: @Vector(8, i32) = src[i..][0..8].*;
                dst[i..][0..8].* = v >> shift_v;
            }
            while (i < len) : (i += 1) dst[i] = src[i] >> shift;
            return;
        }
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(d));
        const inv_v: @Vector(4, f64) = @splat(inv);
        const d64_v: @Vector(4, i64) = @splat(d);
        const zero_v: @Vector(4, i64) = @splat(0);
        const one_v: @Vector(4, i64) = @splat(1);
        var i: usize = 0;
        while (i + 4 <= len) : (i += 4) {
            const x32: @Vector(4, i32) = src[i..][0..4].*;
            const x64: @Vector(4, i64) = x32;
            const fx: @Vector(4, f64) = @floatFromInt(x32);
            var q: @Vector(4, i64) = @intFromFloat(@floor(fx * inv_v));
            const r = x64 - q * d64_v;
            q = @select(i64, r >= d64_v, q + one_v, q);
            q = @select(i64, r < zero_v, q - one_v, q);
            const q32: @Vector(4, i32) = @intCast(q);
            dst[i..][0..4].* = q32;
        }
        while (i < len) : (i += 1) dst[i] = @intCast(@divFloor(@as(i64, src[i]), d));
    }
}

noinline fn divModSliceI64(m: i64, src: []const i64, dst: []i64) void {
    const len = src.len;
    const null_v: @Vector(4, i64) = @splat(value_mod.int_null);

    if (m > 0 and (m & (m - 1)) == 0) {
        const mask: i64 = m - 1;
        const mask_v: @Vector(4, i64) = @splat(mask);
        var i: usize = 0;
        while (i + 4 <= len) : (i += 4) {
            const v: @Vector(4, i64) = src[i..][0..4].*;
            const res = v & mask_v;
            dst[i..][0..4].* = if (@reduce(.Or, v == null_v))
                @select(i64, v == null_v, null_v, res)
            else
                res;
        }
        while (i < len) : (i += 1) {
            dst[i] = if (src[i] == value_mod.int_null) value_mod.int_null else (src[i] & mask);
        }
        return;
    }
    if (m > 0) {
        for (src, dst) |x, *d| {
            d.* = if (x == value_mod.int_null) value_mod.int_null else @mod(x, m);
        }
    } else {
        const dv: i64 = -m;
        for (src, dst) |x, *d| {
            d.* = if (x == value_mod.int_null) value_mod.int_null else @divFloor(x, dv);
        }
    }
}

/// Dyadic `!`: integer mod (`a!b`) / div (`-a!b`) when `lhs` is int scalar, else dict (`keys!vals`).
noinline fn dyadBang(vm: *Vm, lhs: Value, rhs: Value) KError!Value {
    const heap = vm.heap;
    // Resolve compact unary native calls (sin!n) after name lookup so
    // shadowing the name with an array still constructs a dictionary.
    if (lhs.tag() == .closure and rhs.isInt()) {
        const f: *const heap_mod.ClosureObj = @fieldParentPtr("header", lhs.asHeapHeader());
        if (f.payload == .native and f.payload.native.arity == 1) {
            const indices = try monadIota(vm, rhs);
            defer heap.release(indices);
            return vm.callValue(lhs, &.{indices});
        }
    }
    if (lhs.isInt()) {
        const m = lhs.asInt();
        if (m == 0 or m == value_mod.int_null) return error.Domain;
        if (isDict(rhs) or isTable(rhs)) return liftDyadDictTable(vm, .bang, lhs, rhs);
        if (isArray(rhs)) {
            const rh = rhs.asObj();
            if (rh.dtype == .val) {
                const len = array_mod.axis0Len(rh);
                const out = try table_mod.ValListBuilder.init(heap, len);
                errdefer out.deinit();
                for (0..len) |i| {
                    const sub = try array_mod.getAxis0Item(heap, rh, i);
                    defer heap.release(sub);
                    out.slots[i] = try dyadBang(vm, lhs, sub);
                }
                return out.finishTighten();
            }
            const len = array_mod.arrayLen(rh);
            var s_buf: [1]usize = undefined;
            const dims = array_mod.arrayDims(rh, &s_buf);
            const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;

            if (rh.dtype.isFloat()) {
                const out = try heap.allocDense(if (m > 0) .f64 else .i64, len, out_dims);
                errdefer heap.releaseHeader(&out.header);
                for (0..len) |i| {
                    const x = (try array_mod.getElement(heap, rh, i)).asFloat();
                    if (m > 0) out.payloadMut(.f64)[i] = @mod(x, @as(f64, @floatFromInt(m))) else out.payloadMut(.i64)[i] = try floatQuotient(x, m);
                }
                return Value.obj(&out.header);
            }
            if ((rh.dtype == .i8 or rh.dtype == .i16 or rh.dtype == .i32 or rh.dtype == .bit) and m >= -std.math.maxInt(i32) and m <= std.math.maxInt(i32)) {
                const out = try heap.allocDense(.i32, len, out_dims);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(.i32);
                if (array_mod.contiguousSlice(.i32, rh)) |src| {
                    if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                        const Ctx = struct { m: i64, src: []const i32, dst: []i32 };
                        const worker = struct {
                            fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                divModSliceI32(c.m, c.src[r.start..r.end], c.dst[r.start..r.end]);
                            }
                        }.run;
                        _ = vm.pool.?.run(len, morsel_mod.default_grain, 8, Ctx{ .m = m, .src = src, .dst = dst }, worker);
                    } else {
                        divModSliceI32(m, src, dst);
                    }
                } else if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                    const Ctx = struct { m: i64, rh: *const ObjHeader, dst: []i32 };
                    const worker = struct {
                        fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                            var buf: [kernels.chunk_len]i32 = undefined;
                            var base: usize = r.start;
                            while (base < r.end) : (base += kernels.chunk_len) {
                                const cnt = @min(kernels.chunk_len, r.end - base);
                                kernels.loadChunk(i32, c.rh, base, buf[0..cnt]);
                                divModSliceI32(c.m, buf[0..cnt], c.dst[base .. base + cnt]);
                            }
                        }
                    }.run;
                    _ = vm.pool.?.run(len, morsel_mod.default_grain, 8, Ctx{ .m = m, .rh = rh, .dst = dst }, worker);
                } else {
                    var buf: [kernels.chunk_len]i32 = undefined;
                    var base: usize = 0;
                    while (base < len) : (base += kernels.chunk_len) {
                        const cnt = @min(kernels.chunk_len, len - base);
                        kernels.loadChunk(i32, rh, base, buf[0..cnt]);
                        divModSliceI32(m, buf[0..cnt], dst[base .. base + cnt]);
                    }
                }
                return Value.obj(&out.header);
            }
            if ((rh.dtype.isSignedInt() or rh.dtype == .bit) and m != std.math.minInt(i64)) {
                const out = try heap.allocDense(.i64, len, out_dims);
                errdefer heap.releaseHeader(&out.header);
                const dst = out.payloadMut(.i64);
                if (array_mod.contiguousSlice(.i64, rh)) |src| {
                    if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                        const Ctx = struct { m: i64, src: []const i64, dst: []i64 };
                        const worker = struct {
                            fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                divModSliceI64(c.m, c.src[r.start..r.end], c.dst[r.start..r.end]);
                            }
                        }.run;
                        _ = vm.pool.?.run(len, morsel_mod.default_grain, 8, Ctx{ .m = m, .src = src, .dst = dst }, worker);
                    } else {
                        divModSliceI64(m, src, dst);
                    }
                } else {
                    var buf: [kernels.chunk_len]i64 = undefined;
                    var base: usize = 0;
                    while (base < len) : (base += kernels.chunk_len) {
                        const cnt = @min(kernels.chunk_len, len - base);
                        kernels.loadChunk(i64, rh, base, buf[0..cnt]);
                        divModSliceI64(m, buf[0..cnt], dst[base .. base + cnt]);
                    }
                }
                return Value.obj(&out.header);
            }
            const out = try heap.allocDense(.i64, len, out_dims);
            errdefer heap.releaseHeader(&out.header);
            const dst = out.payloadMut(.i64);
            for (0..len) |i| {
                const e = try array_mod.getElement(heap, rh, i);
                defer heap.release(e);
                dst[i] = try kDivMod(m, try scalarToI64(e));
            }
            return Value.obj(&out.header);
        }
        if (rhs.isFloat()) {
            const f = rhs.asFloat();
            const mf: f64 = @floatFromInt(m);
            if (m > 0) return Value.float(@mod(f, mf));
            return heap.intValue(try floatQuotient(f, m));
        }
        return heap.intValue(try kDivMod(m, try scalarToI64(rhs)));
    }
    return table_mod.makeDict(heap, lhs, rhs);
}

fn floatQuotient(x: f64, divisor: i64) KError!i64 {
    if (std.math.isNan(x)) return value_mod.int_null;
    const q = @floor(x / -@as(f64, @floatFromInt(divisor)));
    if (q < -0x1p63 or q >= 0x1p63) return error.Domain;
    return @intFromFloat(q);
}

fn kDivMod(m: i64, x: i64) KError!i64 {
    if (x == value_mod.int_null) return value_mod.int_null;
    if (m > 0) {
        return @mod(x, m);
    } else {
        const d = -m;
        return @divFloor(x, d);
    }
}

fn dyadConcat(heap: *Heap, lhs: Value, rhs: Value) KError!Value {
    if (isDict(lhs) and isDict(rhs)) {
        const db: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        if (isTable(db.keys)) return error.Type;
        var acc = heap.retain(lhs);
        errdefer heap.release(acc);
        const blen = array_mod.arrayLen(db.keys.asObj());
        for (0..blen) |i| {
            const k = try array_mod.getElement(heap, db.keys.asObj(), i);
            defer heap.release(k);
            const v = try array_mod.getElement(heap, db.values.asObj(), i);
            defer heap.release(v);
            const next = try table_mod.dictSetEntry(heap, @fieldParentPtr("header", acc.asObj()), k, v);
            heap.release(acc);
            acc = next;
        }
        return acc;
    }

    if (table_mod.isTable(lhs) and table_mod.isTable(rhs)) {
        const ta: *const TableObj = @fieldParentPtr("header", lhs.asObj());
        const tb: *const TableObj = @fieldParentPtr("header", rhs.asObj());
        const ncols = array_mod.arrayLen(ta.columns.asObj());
        if (ncols != array_mod.arrayLen(tb.columns.asObj())) return error.Domain;
        const syms_a = array_mod.contiguousSlice(.sym, ta.columns.asObj()) orelse return error.Internal;
        const new_vals = try array_mod.initDense(heap, .val, ncols);
        errdefer heap.release(new_vals);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", new_vals.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..ncols) |c| {
            const ca = try array_mod.getElement(heap, ta.values.asObj(), c);
            defer heap.release(ca);
            const cb = table_mod.tableLookup(heap, tb, Value.sym(syms_a[c])) catch return error.Domain;
            defer heap.release(cb);
            slots[c] = try dyadConcat(heap, ca, cb);
        }
        const out_tbl = try heap.allocTable(ta.columns, new_vals);
        heap.release(new_vals);
        return Value.obj(&out_tbl.header);
    }
    if (isTable(lhs) and isDict(rhs)) {
        return table_mod.tableAppendRow(heap, @fieldParentPtr("header", lhs.asObj()), @fieldParentPtr("header", rhs.asObj()));
    }

    const l_arr = isArray(lhs);
    const r_arr = isArray(rhs);

    if (l_arr and r_arr) {
        const lh = lhs.asObj();
        const rh = rhs.asObj();
        // Fast COW same-DType concat
        if (lh.dtype == rh.dtype and lh.rank == 1 and rh.rank == 1) {
            var out = heap.retain(lhs);
            errdefer heap.release(out);
            try array_mod.concatSameDType(heap, &out, rhs);
            return out;
        }
        const llen = array_mod.axis0Len(lh);
        const rlen = array_mod.axis0Len(rh);
        if (llen == 0) return heap.retain(rhs);
        if (rlen == 0) return heap.retain(lhs);
        const out = try array_mod.initDense(heap, .val, llen + rlen);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..llen) |i| slots[i] = try array_mod.getAxis0Item(heap, lh, i);
        for (0..rlen) |i| slots[llen + i] = try array_mod.getAxis0Item(heap, rh, i);
        return table_mod.tightenList(heap, out);
    }
    if (l_arr and !r_arr) {
        return table_mod.appendAny(heap, lhs, rhs);
    }
    if (!l_arr and r_arr) {
        const rh = rhs.asObj();
        const rlen = array_mod.axis0Len(rh);
        // Fast zero-boxing typed prepend (`scalar , typed_array`, e.g. `0,1_x`)
        if (rh.rank == 1) {
            if (try prependTypedFast(heap, lhs, rh, rlen)) |fast_out| return fast_out;
        }
        const out = try array_mod.initDense(heap, .val, rlen + 1);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        slots[0] = heap.retain(lhs);
        for (0..rlen) |i| slots[i + 1] = try array_mod.getAxis0Item(heap, rh, i);
        return table_mod.tightenList(heap, out);
    }

    // Scalar , Scalar
    const out = try array_mod.initDense(heap, .val, 2);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    slots[0] = heap.retain(lhs);
    slots[1] = heap.retain(rhs);
    return table_mod.tightenList(heap, out);
}

fn prependTypedFast(heap: *Heap, scalar: Value, rh: *const ObjHeader, rlen: usize) KError!?Value {
    var raw: [8]u8 = undefined;
    var elem_size: usize = 0;
    switch (rh.dtype) {
        .i8 => {
            if (!scalar.isInt()) return null;
            const sv = std.math.cast(i8, scalar.asInt()) orelse return null;
            raw[0] = @bitCast(sv);
            elem_size = 1;
        },
        .i16 => {
            if (!scalar.isInt()) return null;
            const sv = std.math.cast(i16, scalar.asInt()) orelse return null;
            @memcpy(raw[0..2], std.mem.asBytes(&sv));
            elem_size = 2;
        },
        .i32 => {
            if (!scalar.isInt()) return null;
            const sv = std.math.cast(i32, scalar.asInt()) orelse return null;
            @memcpy(raw[0..4], std.mem.asBytes(&sv));
            elem_size = 4;
        },
        .i64 => {
            if (!scalar.isInt()) return null;
            const sv = scalar.asInt();
            @memcpy(raw[0..8], std.mem.asBytes(&sv));
            elem_size = 8;
        },
        .f16 => {
            if (!scalar.isFloat() and !scalar.isInt()) return null;
            const sv: f16 = @floatCast(try scalarToF64(scalar));
            @memcpy(raw[0..2], std.mem.asBytes(&sv));
            elem_size = 2;
        },
        .bf16 => {
            if (!scalar.isFloat() and !scalar.isInt()) return null;
            const sv: u16 = heap_mod.f32ToBf16(@floatCast(try scalarToF64(scalar)));
            @memcpy(raw[0..2], std.mem.asBytes(&sv));
            elem_size = 2;
        },
        .f32 => {
            if (!scalar.isFloat() and !scalar.isInt()) return null;
            const sv: f32 = @floatCast(try scalarToF64(scalar));
            @memcpy(raw[0..4], std.mem.asBytes(&sv));
            elem_size = 4;
        },
        .f64 => {
            if (!scalar.isFloat() and !scalar.isInt()) return null;
            const sv: f64 = try scalarToF64(scalar);
            @memcpy(raw[0..8], std.mem.asBytes(&sv));
            elem_size = 8;
        },
        .u8 => {
            if (!scalar.isChar()) return null;
            raw[0] = scalar.asChar();
            elem_size = 1;
        },
        .sym => {
            if (!scalar.isSym()) return null;
            const sv = scalar.asSym();
            @memcpy(raw[0..4], std.mem.asBytes(&sv));
            elem_size = 4;
        },
        else => return null,
    }
    const dense = try array_mod.ensureDense(heap, @constCast(rh));
    defer heap.releaseHeader(&dense.header);
    const out = try array_mod.initDense(heap, rh.dtype, rlen + 1);
    const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const dst = od.rawBytes()[heap_mod.dense_payload_offset .. heap_mod.dense_payload_offset + (rlen + 1) * elem_size];
    dense.syncToHost();
    const src = dense.rawBytesConst()[heap_mod.dense_payload_offset .. heap_mod.dense_payload_offset + rlen * elem_size];
    @memcpy(dst[0..elem_size], raw[0..elem_size]);
    @memcpy(dst[elem_size..], src);
    return out;
}

/// Dyadic `#`: take (`n#x`, `-n#x`), multi-dim reshape (`2 3#x`, `0N 3#x`, `2 0N#x`),
/// callable filter (`{x>2}#x`), and dict key take (`` (`a;`b)#d ``).
// Fill one logical item, preserving trailing axes and heterogeneous children.
// Numeric zero extents carry their shape directly. Only empty general lists
// need an explicit item prototype.
pub fn itemFill(heap: *Heap, h: *const ObjHeader) KError!Value {
    if (h.prototype()) |p| return heap.retain(p);
    if (h.rank > 1) {
        var scratch: [1]usize = undefined;
        return filledShape(heap, h.dtype, array_mod.arrayDims(h, &scratch)[1..]);
    }
    if (h.dtype == .val) {
        if (h.kind == .string_array or array_mod.arrayLen(h) == 0) return array_mod.initDense(heap, .u8, 0);
        const first = try array_mod.getElement(heap, h, 0);
        defer heap.release(first);
        return fillLike(heap, first);
    }
    return table_mod.nullForDType(heap, h.dtype);
}

fn filledShape(heap: *Heap, dt: DType, dims: []const usize) KError!Value {
    const out = try array_mod.initDenseWithShape(heap, if (dt.isSignedInt()) .i64 else dt, dims);
    errdefer heap.release(out);
    const d: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const fill = try table_mod.nullForDType(heap, dt);
    defer heap.release(fill);
    for (0..d.len) |i| try writeElem(heap, d, i, fill);
    return out;
}

fn fillLike(heap: *Heap, v: Value) KError!Value {
    if (!isArray(v)) {
        const dt: DType = switch (v.tag()) {
            .int => .i64,
            .float, .float32 => .f64,
            .char => .u8,
            .sym => .sym,
            .bool => .bit,
            else => return heap.retain(v),
        };
        return table_mod.nullForDType(heap, dt);
    }
    const h = v.asObj();
    var scratch: [1]usize = undefined;
    if (h.dtype != .val) return filledShape(heap, h.dtype, array_mod.arrayDims(h, &scratch));
    const n = array_mod.axis0Len(h);
    if (n == 0) return heap.retain(v);
    const b = try table_mod.ValListBuilder.init(heap, n);
    errdefer b.deinit();
    for (b.slots, 0..) |*slot, i| {
        const child = try array_mod.getAxis0Item(heap, h, i);
        defer heap.release(child);
        slot.* = try fillLike(heap, child);
    }
    return b.val;
}

fn emptyLike(heap: *Heap, h: *const ObjHeader) KError!Value {
    if (h.rank > 1) {
        // An empty result must not pin the entire former backing buffer.
        var dims: [heap_mod.max_rank]usize = undefined;
        var scratch: [1]usize = undefined;
        @memcpy(dims[0..h.rank], array_mod.arrayDims(h, &scratch));
        dims[0] = 0;
        return array_mod.initDenseWithShape(heap, h.dtype, dims[0..h.rank]);
    }
    if (h.dtype != .val) return array_mod.initDense(heap, h.dtype, 0);
    if (array_mod.axis0Len(h) == 0) return heap.retain(Value.obj(@constCast(h)));
    const first = try array_mod.getAxis0Item(heap, h, 0);
    defer heap.release(first);
    if (isAtom(first)) return table_mod.repeatScalar(heap, first, 0);
    return array_mod.emptyWithPrototype(heap, try fillLike(heap, first));
}

// A zero inner axis has no payload but still consumes one source item
// per empty cell to determine the prototype (including cycled mixed lists).
fn emptyShape(vm: *Vm, rhs: Value, dims: []const usize, cursor: *usize) KError!Value {
    const heap = vm.heap;
    if (dims.len == 1) {
        if (!isArray(rhs)) return table_mod.repeatScalar(heap, rhs, 0);
        const h = rhs.asObj();
        const n = array_mod.axis0Len(h);
        if (h.rank == 1 and h.dtype != .val) return emptyLike(heap, h);
        if (n == 0) return array_mod.emptyWithPrototype(heap, try itemFill(heap, h));
        const e = try array_mod.getAxis0Item(heap, h, cursor.* % n);
        defer heap.release(e);
        cursor.* += 1;
        if (isAtom(e)) return table_mod.repeatScalar(heap, e, 0);
        return array_mod.emptyWithPrototype(heap, try fillLike(heap, e));
    }
    if (dims[0] == 0) {
        const row = try reshapeDims(vm, rhs, dims[1..]);
        defer heap.release(row);
        return array_mod.emptyWithPrototype(heap, try fillLike(heap, row));
    }
    const b = try table_mod.ValListBuilder.init(heap, dims[0]);
    errdefer b.deinit();
    for (b.slots) |*slot| slot.* = try emptyShape(vm, rhs, dims[1..], cursor);
    return b.val;
}

fn dyadTakeReshape(vm: *Vm, lhs: Value, rhs: Value) KError!Value {
    const heap = vm.heap;
    // Callable filter: `f # x` -> `x @ & f x`
    if (lhs.tag() == .closure or lhs.tag() == .builtin) {
        const mask = try vm.callValue(lhs, &.{rhs});
        defer heap.release(mask);
        if (isDict(rhs)) {
            const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
            const counts = if (isDict(mask)) blk: {
                const m: *const DictObj = @fieldParentPtr("header", mask.asObj());
                if (!try deepMatch(heap, d.keys, m.keys)) return error.Length;
                break :blk m.values;
            } else mask;
            if (!isArray(counts) or array_mod.axis0Len(counts.asObj()) != array_mod.axis0Len(d.values.asObj())) return error.Length;
            const positions = try monadWhere(vm, counts);
            defer heap.release(positions);
            return gatherDict(heap, d, positions);
        }
        const idxs = try monadWhere(vm, mask);
        defer heap.release(idxs);
        return evalIndex(vm, rhs, &.{idxs});
    }

    if (lhs.isInt()) {
        if (lhs.asInt() == value_mod.int_null)
            return if (isAtom(rhs)) table_mod.enlistScalar(heap, rhs) else heap.retain(rhs);
        if (isTable(rhs)) {
            const t: *const TableObj = @fieldParentPtr("header", rhs.asObj());
            const Ctx = struct { vm: *Vm, lhs: Value };
            return table_mod.mapTableColumns(heap, t, Ctx{ .vm = vm, .lhs = lhs }, struct {
                fn f(c: Ctx, col: Value) KError!Value {
                    return dyadTakeReshape(c.vm, c.lhs, col);
                }
            }.f);
        }
        if (isDict(rhs)) {
            const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
            const nk = try dyadTakeReshape(vm, lhs, d.keys);
            defer heap.release(nk);
            const nv = try dyadTakeReshape(vm, lhs, d.values);
            defer heap.release(nv);
            return table_mod.makeDict(heap, nk, nv);
        }
        const n = lhs.asInt();
        const count: usize = @intCast(@abs(n));
        if (isAtom(rhs)) {
            return table_mod.repeatScalar(heap, rhs, count);
        }
        if (!isArray(rhs)) return error.Type;
        const rh = rhs.asObj();
        if (rh.rank >= 2) {
            const rlen = array_mod.axis0Len(rh);
            if (count == 0) return emptyLike(heap, rh);
            if (rlen > 0 and count <= rlen) {
                if (n >= 0) return slice1D(heap, rh, 0, count);
                return slice1D(heap, rh, rlen - count, rlen);
            }
            if (rlen == 0) {
                const proto = try itemFill(heap, rh);
                defer heap.release(proto);
                return table_mod.repeatScalar(heap, proto, count);
            }
            var b = try table_mod.ValListBuilder.init(heap, count);
            errdefer b.deinit();
            const start_mod: usize = if (n >= 0) 0 else @intCast(@mod(@as(i128, @intCast(rlen)) - @as(i128, @intCast(count)), @as(i128, @intCast(rlen))));
            for (0..count) |i| {
                b.slots[i] = try array_mod.getAxis0Item(heap, rh, (start_mod + i) % rlen);
            }
            return b.finishTighten();
        }
        const rlen = array_mod.arrayLen(rh);
        if (rh.kind == .string_array) {
            const sa: *const heap_mod.StringArray = @fieldParentPtr("header", rh);
            if (count == 0) {
                const empty = try heap.allocStringArray(0, 0);
                return Value.obj(&empty.header);
            }
            if (rlen == 0) {
                const empty_rows = try heap.allocStringArray(count, 0);
                @memset(empty_rows.offsets, 0);
                return Value.obj(&empty_rows.header);
            }
            if (count <= rlen) {
                return if (n >= 0)
                    array_mod.sliceAxis0(heap, @constCast(rh), 0, count, 1)
                else
                    array_mod.sliceAxis0(heap, @constCast(rh), rlen - count, count, 1);
            }
            const start_mod: usize = if (n >= 0) 0 else @intCast(@mod(@as(i128, @intCast(rlen)) - @as(i128, @intCast(count)), @as(i128, @intCast(rlen))));
            var total_bytes: usize = 0;
            for (0..count) |i| {
                const idx = (start_mod + i) % rlen;
                total_bytes = std.math.add(usize, total_bytes, sa.offsets[idx + 1] - sa.offsets[idx]) catch return error.OutOfMemory;
            }
            const out_sa = try heap.allocStringArray(count, total_bytes);
            var bpos: usize = 0;
            out_sa.offsets[0] = 0;
            for (0..count) |i| {
                const s = sa.sliceAt((start_mod + i) % rlen);
                if (s.len > 0) {
                    @memcpy(out_sa.bytes[bpos .. bpos + s.len], s);
                    bpos += s.len;
                }
                out_sa.offsets[i + 1] = @intCast(bpos);
            }
            return Value.obj(&out_sa.header);
        }
        if (count == 0) return emptyLike(heap, rh);
        if (rlen == 0) {
            // Empty take fills with K nulls: int/bit -> 0N (`.i64`), float -> 0n, char -> ' ', sym -> `, val -> ""
            if (rh.dtype == .bit or rh.dtype.isSignedInt()) {
                const out = try array_mod.initDense(heap, .i64, count);
                @memset(@as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64), value_mod.int_null);
                return out;
            }
            const out = try array_mod.initDense(heap, rh.dtype, count);
            errdefer heap.release(out);
            const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
            if (rh.dtype == .val) @memset(od.payloadMut(.val), Value.nil());
            const nv = try itemFill(heap, rh);
            defer heap.release(nv);
            for (0..count) |i| try writeElem(heap, od, i, nv);
            return out;
        }
        const out = try array_mod.initDense(heap, rh.dtype, count);
        errdefer heap.release(out);
        const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
        if (rh.dtype == .val) @memset(od.payloadMut(.val), Value.nil());
        // A negative take starts partway through the cycle. Copy the suffix
        // once, then fill whole cycles from the already written destination.
        const start = if (n < 0) (rlen - count % rlen) % rlen else 0;
        if (rh.dtype != .val and rh.dtype != .bit) {
            if (array_mod.contiguousBytes(rh)) |src| {
                const width = rh.dtype.elemBytes();
                const dst = (od.rawBytes() + heap_mod.dense_payload_offset)[0 .. count * width];
                const suffix = @min(count, rlen - start) * width;
                @memcpy(dst[0..suffix], src[start * width ..][0..suffix]);
                const first = @min(count, rlen) * width;
                @memcpy(dst[suffix..first], src[0 .. first - suffix]);
                var filled = first;
                while (filled < dst.len) {
                    const chunk = @min(filled, dst.len - filled);
                    @memcpy(dst[filled..][0..chunk], dst[0..chunk]);
                    filled += chunk;
                }
                return out;
            }
        }
        var index = start;
        for (0..count) |i| {
            const elem = try array_mod.getElement(heap, rh, index);
            defer heap.release(elem);
            try writeElem(heap, od, i, elem);
            index += 1;
            if (index == rlen) index = 0;
        }
        return out;
    }

    // Dict key take: `keys # dict` -> new Dict with selected keys (missing filled with null)
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        const vals = try table_mod.dictLookup(heap, d, lhs);
        defer heap.release(vals);
        return table_mod.makeDict(heap, lhs, vals);
    }

    // Table column take: `syms # table` (e.g. `` `b`a#t `` or `(,`a)#t`) -> sub-table
    if (isTable(rhs) and isArray(lhs) and lhs.asObj().dtype == .sym) {
        return table_mod.tableLookup(heap, @fieldParentPtr("header", rhs.asObj()), lhs);
    }

    // Multi-dimensional reshape (2D list-of-rows or N-D): `2 3#!6`, `0N 3#"abcdefg"`, `2 0N#...`
    if (isArray(lhs) and lhs.asObj().dtype.isSignedInt()) {
        const lh = lhs.asObj();
        const ndims = array_mod.arrayLen(lh);
        if (ndims == 1) {
            const count = try array_mod.getElement(heap, lh, 0);
            defer heap.release(count);
            return dyadTakeReshape(vm, count, rhs);
        }
        if (ndims == 2) {
            const d0 = try getIntElem(heap, lh, 0);
            const d1 = try getIntElem(heap, lh, 1);
            if (d0 == value_mod.int_null or d1 == value_mod.int_null) {
                if (isAtom(rhs)) {
                    const row = try table_mod.enlistScalar(heap, rhs);
                    defer heap.release(row);
                    return dyadTakeReshape(vm, lhs, row);
                }
                if (!isArray(rhs)) return error.Type;
            }

            if (d0 == value_mod.int_null and d1 > 0) {
                const rlen = array_mod.axis0Len(rhs.asObj());
                // `0N k # x`: split into chunks of length k (last chunk may be shorter!)
                const k = std.math.cast(usize, d1) orelse return error.Domain;
                const nrows = if (rlen == 0) 0 else 1 + (rlen - 1) / k;
                const out = try array_mod.initDense(heap, .val, nrows);
                errdefer heap.release(out);
                const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
                @memset(slots, Value.nil());
                for (0..nrows) |r| {
                    const start = r * k;
                    const end = @min(start + k, rlen);
                    slots[r] = try slice1D(heap, rhs.asObj(), start, end);
                }
                return out;
            }
            if (d1 == value_mod.int_null and d0 > 0) {
                // `k 0N # x`: use boundaries floor(i * length / k)
                const rlen = array_mod.axis0Len(rhs.asObj());
                const k = std.math.cast(usize, d0) orelse return error.Domain;
                const out = try array_mod.initDense(heap, .val, k);
                errdefer heap.release(out);
                const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
                @memset(slots, Value.nil());
                var pos: usize = 0;
                for (0..k) |r| {
                    const end: usize = @intCast((@as(u128, r + 1) * rlen) / k);
                    slots[r] = try slice1D(heap, rhs.asObj(), pos, end);
                    pos = end;
                }
                return out;
            }
        }
        if (ndims >= 2 and ndims <= heap_mod.max_rank) {
            var dims: [heap_mod.max_rank]usize = undefined;
            for (dims[0..ndims], 0..) |*dim, d| {
                dim.* = std.math.cast(usize, try getIntElem(heap, lh, d)) orelse return error.Domain;
            }
            return reshapeDims(vm, rhs, dims[0..ndims]);
        }
    }
    return error.Type;
}

fn reshapeDims(vm: *Vm, rhs: Value, dims: []const usize) KError!Value {
    const heap = vm.heap;
    var total: usize = 1;
    for (dims) |d| total = std.math.mul(usize, total, d) catch return error.OutOfMemory;
    if (dims.len > 1 and total == 0) {
        if (isArray(rhs) and rhs.asObj().rank == 1 and rhs.asObj().dtype.isNumeric())
            return array_mod.initDenseWithShape(heap, rhs.asObj().dtype, dims);
        if (isNumericScalar(rhs)) {
            const v = try table_mod.repeatScalar(heap, rhs, 0);
            defer heap.release(v);
            return array_mod.initDenseWithShape(heap, v.asObj().dtype, dims);
        }
        var cursor: usize = 0;
        return emptyShape(vm, rhs, dims, &cursor);
    }
    if (dims.len > 1 and isArray(rhs)) {
        const h = rhs.asObj();
        if (h.rank == 1 and h.dtype.isNumeric() and array_mod.arrayLen(h) == total and (h.kind == .dense_array or h.kind == .strided_view))
            return array_mod.reshape(heap, @constCast(h), dims);
    }
    const count = try heap.intValue(std.math.cast(i64, total) orelse return error.OutOfMemory);
    defer heap.release(count);
    const flat = try dyadTakeReshape(vm, count, rhs);
    if (dims.len == 1) return flat;
    if (flat.isObj() and flat.asObj().kind == .dense_array and flat.asObj().dtype.isNumeric()) {
        const fd: *DenseHeader = @fieldParentPtr("header", flat.asObj());
        if (fd.header.isUnique() and fd.shape == null) {
            errdefer heap.release(flat);
            const meta = try heap.shape_pool.alloc(heap.backing);
            meta.dims = @splat(0);
            @memcpy(meta.dims[0..dims.len], dims);
            fd.shape = meta;
            fd.header.rank = @intCast(dims.len);
            return flat;
        }
    }
    defer heap.release(flat);
    return buildNestedShape(heap, flat.asObj(), dims, 0);
}

fn buildNestedShape(heap: *Heap, flat: *const ObjHeader, dims: []const usize, offset: usize) KError!Value {
    if (dims.len == 1) {
        return slice1D(heap, flat, offset, offset + dims[0]);
    }
    const outer = dims[0];
    var inner_stride: usize = 1;
    for (dims[1..]) |d| inner_stride *= d;
    const out = try array_mod.initDense(heap, .val, outer);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..outer) |i| {
        slots[i] = try buildNestedShape(heap, flat, dims[1..], offset + i * inner_stride);
    }
    return out;
}

fn dyadDropCut(vm: *Vm, lhs: Value, rhs: Value) KError!Value {
    const heap = vm.heap;
    // Callable reject: `f _ x` -> `x @ & ~ f x`
    if (lhs.tag() == .closure or lhs.tag() == .builtin) {
        const mask = try vm.callValue(lhs, &.{rhs});
        defer heap.release(mask);
        const inv = try monadNot(vm, mask);
        defer heap.release(inv);
        const idxs = try monadWhere(vm, inv);
        defer heap.release(idxs);
        return evalIndex(vm, rhs, &.{idxs});
    }

    if (lhs.isInt()) {
        if (isTable(rhs)) {
            const t: *const TableObj = @fieldParentPtr("header", rhs.asObj());
            const Ctx = struct { vm: *Vm, lhs: Value };
            return table_mod.mapTableColumns(heap, t, Ctx{ .vm = vm, .lhs = lhs }, struct {
                fn f(c: Ctx, col: Value) KError!Value {
                    return dyadDropCut(c.vm, c.lhs, col);
                }
            }.f);
        }
        if (isDict(rhs)) {
            const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
            const nk = try dyadDropCut(vm, lhs, d.keys);
            defer heap.release(nk);
            const nv = try dyadDropCut(vm, lhs, d.values);
            defer heap.release(nv);
            return table_mod.makeDict(heap, nk, nv);
        }
        if (!isArray(rhs)) return error.Type;
        const rh = rhs.asObj();
        const rlen = array_mod.axis0Len(rh);
        const n = lhs.asInt();
        // `0N_x`: drop all elements -> empty array of same dtype
        if (n == value_mod.int_null) {
            return array_mod.initDense(heap, if (rh.rank >= 2) .val else rh.dtype, 0);
        }
        const drop_n: usize = @intCast(@min(@abs(n), rlen));
        const start = if (n >= 0) drop_n else 0;
        const count = rlen - drop_n;
        if (drop_n != 0 and count != 0 and rh.rank == 1 and rh.dtype == .val and rh.kind != .string_array) {
            // Dropping heterogeneous items can expose a homogeneous vector.
            if (array_mod.contiguousSlice(.val, rh)) |slots| {
                if (try table_mod.packAtoms(heap, slots[start..][0..count])) |packed_val| return packed_val;
            }
        }
        return slice1D(heap, rh, start, start + count);
    }
    // Delete element at index: `arr _ int_idx` (e.g. `"abcd"_2` -> `"abd"`, `(,12)_0` -> `!0`)
    if (isArray(lhs) and rhs.isInt()) {
        const lh = lhs.asObj();
        const llen = array_mod.axis0Len(lh);
        const drop_i = rhs.asInt();
        if (drop_i < 0 or @as(usize, @intCast(drop_i)) >= llen) return heap.retain(lhs);
        const du: usize = @intCast(drop_i);
        if (lh.rank >= 2) {
            var b = try table_mod.ValListBuilder.init(heap, llen - 1);
            errdefer b.deinit();
            var wi: usize = 0;
            for (0..llen) |i| {
                if (i == du) continue;
                b.slots[wi] = try array_mod.getAxis0Item(heap, lh, i);
                wi += 1;
            }
            return b.finishTighten();
        }
        const out = try array_mod.initDense(heap, lh.dtype, llen - 1);
        errdefer heap.release(out);
        const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
        var wi: usize = 0;
        for (0..llen) |i| {
            if (i == du) continue;
            const elem = try array_mod.getElement(heap, lh, i);
            defer heap.release(elem);
            try writeElem(heap, od, wi, elem);
            wi += 1;
        }
        return out;
    }

    // Delete row at index from table: `t _ int_idx`
    if (isTable(lhs) and rhs.isInt()) {
        const t: *const TableObj = @fieldParentPtr("header", lhs.asObj());
        const Ctx = struct { vm: *Vm, rhs: Value };
        return table_mod.mapTableColumns(heap, t, Ctx{ .vm = vm, .rhs = rhs }, struct {
            fn f(c: Ctx, col: Value) KError!Value {
                return dyadDropCut(c.vm, col, c.rhs);
            }
        }.f);
    }

    // Drop column(s) from table: `t _ `a` or `` `a _ t `` (Growler style)
    if (isTable(lhs) and (rhs.isSym() or (isArray(rhs) and rhs.asObj().dtype == .sym))) {
        const as_dict = try table_mod.tableToDict(heap, @fieldParentPtr("header", lhs.asObj()));
        defer heap.release(as_dict);
        const dropped = try dyadDropCut(vm, as_dict, rhs);
        defer heap.release(dropped);
        return table_mod.dictToTable(heap, @fieldParentPtr("header", dropped.asObj()));
    }
    if ((lhs.isSym() or (isArray(lhs) and lhs.asObj().dtype == .sym)) and isTable(rhs)) {
        return dyadDropCut(vm, rhs, lhs);
    }
    // Growler-style dict key drop: `` `b _ d `` -> `d _ `b`
    if ((lhs.isSym() or isArray(lhs)) and isDict(rhs)) {
        return dyadDropCut(vm, rhs, lhs);
    }

    // Delete key(s) from dict: `dict _ key` (e.g. `(`a`b`c!3 4 5)_`b` -> `` `a`c!3 5 ``)
    if (isDict(lhs)) {
        const d: *const DictObj = @fieldParentPtr("header", lhs.asObj());
        if (isTable(d.keys)) return error.Type;
        const kh = d.keys.asObj();
        const len = array_mod.axis0Len(kh);
        const kept = try heap.backing.alloc(i64, len);
        defer heap.backing.free(kept);
        var count: usize = 0;
        outer: for (0..len) |i| {
            const k = try array_mod.getAxis0Item(heap, kh, i);
            defer heap.release(k);
            if (isArray(rhs)) {
                for (0..array_mod.axis0Len(rhs.asObj())) |j| {
                    const rk = try array_mod.getAxis0Item(heap, rhs.asObj(), j);
                    defer heap.release(rk);
                    if (try deepMatch(heap, k, rk)) continue :outer;
                }
            } else if (try deepMatch(heap, k, rhs)) continue;
            kept[count] = @intCast(i);
            count += 1;
        }
        const positions = try array_mod.fromSlice(heap, .i64, kept[0..count]);
        defer heap.release(positions);
        return gatherDict(heap, d, positions);
    }

    // Cut `indices _ x`
    if (isArray(lhs) and lhs.asObj().dtype.isSignedInt() and isArray(rhs)) {
        const lh = lhs.asObj();
        const rh = rhs.asObj();
        const ncuts = array_mod.arrayLen(lh);
        if (ncuts == 0) return array_mod.emptyWithPrototype(heap, try emptyLike(heap, rh));
        const rlen = array_mod.arrayLen(rh);
        const out = try array_mod.initDense(heap, .val, ncuts);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..ncuts) |i| {
            const s_i = try getIntElem(heap, lh, i);
            const e_i = if (i + 1 < ncuts) try getIntElem(heap, lh, i + 1) else @as(i64, @intCast(rlen));
            if (s_i < 0 or e_i < s_i or @as(usize, @intCast(e_i)) > rlen) return error.Domain;
            slots[i] = try slice1D(heap, rh, @intCast(s_i), @intCast(e_i));
        }
        return out;
    }
    return error.Type;
}

/// Dyadic `^`: without (`arr^excl` O(N) hash/256-LUT) when `lhs` is array, else fill (`val^arr`).
// Only find and except equate a character with its signed byte code.
// Grouping, keys and structural match retain their type distinctions.
fn exceptKey(v: Value) ?u64 {
    return canonicalValueKey(if (v.isChar()) Value.inlineInt(@as(i8, @bitCast(v.asChar()))) else v);
}

fn findNeedle(dt: DType, v: Value) ?Value {
    if (dt.isSignedInt() and v.isChar()) return Value.inlineInt(@as(i8, @bitCast(v.asChar())));
    if (dt == .u8 and v.isInt()) return Value.char(@bitCast(std.math.cast(i8, v.asInt()) orelse return null));
    return v;
}

fn dyadCaret(heap: *Heap, lhs: Value, rhs: Value) KError!Value {
    if (isArray(lhs)) {
        // Without: elements of `lhs` not present in `rhs`
        const lh = lhs.asObj();
        const llen = array_mod.arrayLen(lh);

        // 256-LUT fast path for `.u8` / `.i8`
        if ((lh.dtype == .u8 or lh.dtype == .i8) and (!isArray(rhs) or rhs.asObj().dtype == lh.dtype)) {
            var excl: [256]bool = @splat(false);
            if (isArray(rhs)) {
                const rh = rhs.asObj();
                const rlen = array_mod.arrayLen(rh);
                for (0..rlen) |i| {
                    const e = try array_mod.getElement(heap, rh, i);
                    const b: u8 = if (lh.dtype == .u8) e.asChar() else @bitCast(@as(i8, @intCast(e.asInt())));
                    excl[b] = true;
                }
            } else if (rhs.isChar()) {
                excl[rhs.asChar()] = true;
            } else if (rhs.isInt()) {
                if (std.math.cast(i8, rhs.asInt())) |v| excl[@as(u8, @bitCast(v))] = true;
            }

            if (lh.dtype == .u8) {
                var buf: std.ArrayListUnmanaged(u8) = .empty;
                defer buf.deinit(heap.backing);
                for (0..llen) |i| {
                    const c = (try array_mod.getElement(heap, lh, i)).asChar();
                    if (!excl[c]) try buf.append(heap.backing, c);
                }
                return array_mod.fromSlice(heap, .u8, buf.items);
            } else {
                var buf: std.ArrayListUnmanaged(i8) = .empty;
                defer buf.deinit(heap.backing);
                for (0..llen) |i| {
                    const v: i8 = @intCast((try array_mod.getElement(heap, lh, i)).asInt());
                    if (!excl[@as(u8, @bitCast(v))]) try buf.append(heap.backing, v);
                }
                return array_mod.fromSlice(heap, .i8, buf.items);
            }
        }

        // General O(N) hash set without
        var excl_set: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer excl_set.deinit(heap.backing);
        if (isArray(rhs)) {
            const rh = rhs.asObj();
            for (0..array_mod.arrayLen(rh)) |i| {
                const e = try array_mod.getElement(heap, rh, i);
                defer heap.release(e);
                if (exceptKey(e)) |k| try excl_set.put(heap.backing, k, {});
            }
        } else {
            if (exceptKey(rhs)) |k| try excl_set.put(heap.backing, k, {});
        }

        var kept: std.ArrayListUnmanaged(Value) = .empty;
        defer {
            for (kept.items) |it| heap.release(it);
            kept.deinit(heap.backing);
        }
        for (0..llen) |i| {
            const e = try array_mod.getElement(heap, lh, i);
            errdefer heap.release(e);
            const key = exceptKey(e) orelse return error.Type;
            if (!excl_set.contains(key)) {
                try kept.append(heap.backing, e);
            } else {
                heap.release(e);
            }
        }
        if (kept.items.len == 0) return array_mod.initDense(heap, lh.dtype, 0);
        const out = try array_mod.initDense(heap, .val, kept.items.len);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        for (kept.items, slots) |it, *dst| dst.* = heap.retain(it);
        return table_mod.tightenList(heap, out);
    }

    return mapNulls(heap, lhs, rhs);
}

fn fillNulls(heap: *Heap, lhs: Value, rhs: Value) KError!Value {
    // Fill: `scalar ^ arr` (preserve float dtype when filling a float array with an int scalar!)
    if (!isArray(rhs)) {
        return heap.retain(if (isScalarNull(rhs)) lhs else rhs);
    }
    const rh = rhs.asObj();
    const rlen = array_mod.arrayLen(rh);

    // Fast paths for dense/contiguous 1D numeric arrays (avoids boxing N elements into `.val`!)
    if (rh.rank == 1) {
        switch (rh.dtype) {
            // `.bit`/`.i8`/`.i16`/`.i32` cannot represent K null sentinels -> O(1) zero-copy!
            .bit, .i8, .i16, .i32 => return heap.retain(rhs),
            .i64 => if (lhs.isInt()) {
                if (array_mod.contiguousSlice(.i64, rh)) |src| {
                    const nv: @Vector(4, i64) = @splat(value_mod.int_null);
                    var has_null = false;
                    var i: usize = 0;
                    while (i + 4 <= rlen) : (i += 4) {
                        const v: @Vector(4, i64) = src[i..][0..4].*;
                        if (@reduce(.Or, v == nv)) {
                            has_null = true;
                            break;
                        }
                    }
                    if (!has_null) {
                        while (i < rlen) : (i += 1) {
                            if (src[i] == value_mod.int_null) {
                                has_null = true;
                                break;
                            }
                        }
                    }
                    if (!has_null) return heap.retain(rhs);
                    const fv = lhs.asInt();
                    const fvec: @Vector(4, i64) = @splat(fv);
                    const out = try array_mod.initDense(heap, .i64, rlen);
                    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
                    var j: usize = 0;
                    while (j + 4 <= rlen) : (j += 4) {
                        const v: @Vector(4, i64) = src[j..][0..4].*;
                        dst[j..][0..4].* = @select(i64, v == nv, fvec, v);
                    }
                    while (j < rlen) : (j += 1) dst[j] = if (src[j] == value_mod.int_null) fv else src[j];
                    return out;
                }
            },
            .f64 => if (lhs.isFloat() or lhs.isInt()) {
                if (array_mod.contiguousSlice(.f64, rh)) |src| {
                    var has_null = false;
                    var i: usize = 0;
                    while (i + 4 <= rlen) : (i += 4) {
                        const v: @Vector(4, f64) = src[i..][0..4].*;
                        if (@reduce(.Or, v != v)) {
                            has_null = true;
                            break;
                        }
                    }
                    if (!has_null) {
                        while (i < rlen) : (i += 1) {
                            if (src[i] != src[i]) {
                                has_null = true;
                                break;
                            }
                        }
                    }
                    if (!has_null) return heap.retain(rhs);
                    const fv: f64 = if (lhs.isFloat()) lhs.asFloat() else @floatFromInt(lhs.asInt());
                    const fvec: @Vector(4, f64) = @splat(fv);
                    const out = try array_mod.initDense(heap, .f64, rlen);
                    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f64);
                    var j: usize = 0;
                    while (j + 4 <= rlen) : (j += 4) {
                        const v: @Vector(4, f64) = src[j..][0..4].*;
                        dst[j..][0..4].* = @select(f64, v != v, fvec, v);
                    }
                    while (j < rlen) : (j += 1) dst[j] = if (src[j] != src[j]) fv else src[j];
                    return out;
                }
            },
            .f32 => if (lhs.isFloat() or lhs.isInt()) {
                if (array_mod.contiguousSlice(.f32, rh)) |src| {
                    var has_null = false;
                    var i: usize = 0;
                    while (i + 8 <= rlen) : (i += 8) {
                        const v: @Vector(8, f32) = src[i..][0..8].*;
                        if (@reduce(.Or, v != v)) {
                            has_null = true;
                            break;
                        }
                    }
                    if (!has_null) {
                        while (i < rlen) : (i += 1) {
                            if (src[i] != src[i]) {
                                has_null = true;
                                break;
                            }
                        }
                    }
                    if (!has_null) return heap.retain(rhs);
                    const fv: f32 = @floatCast(if (lhs.isFloat()) lhs.asFloat() else @as(f64, @floatFromInt(lhs.asInt())));
                    const fvec: @Vector(8, f32) = @splat(fv);
                    const out = try array_mod.initDense(heap, .f32, rlen);
                    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f32);
                    var j: usize = 0;
                    while (j + 8 <= rlen) : (j += 8) {
                        const v: @Vector(8, f32) = src[j..][0..8].*;
                        dst[j..][0..8].* = @select(f32, v != v, fvec, v);
                    }
                    while (j < rlen) : (j += 1) dst[j] = if (src[j] != src[j]) fv else src[j];
                    return out;
                }
            },
            else => {},
        }
    }

    const fill_val: Value = if (rh.dtype.isFloat() and lhs.isInt())
        Value.float(@floatFromInt(lhs.asInt()))
    else
        heap.retain(lhs);
    defer heap.release(fill_val);
    const out = try array_mod.initDense(heap, .val, rlen);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..rlen) |i| {
        const e = try array_mod.getElement(heap, rh, i);
        if (isScalarNull(e)) {
            heap.release(e);
            slots[i] = heap.retain(fill_val);
        } else {
            slots[i] = e;
        }
    }
    return table_mod.tightenList(heap, out);
}

noinline fn castStringsToSymFast(vm: *Vm, src: *const DenseHeader) KError!?Value {
    const items = src.payloadConst(.val);
    const len = items.len;
    const out = try array_mod.initDense(vm.heap, .sym, len);
    errdefer vm.heap.release(out);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.sym);

    var cache_raw: [512]u64 = undefined;
    @memset(&cache_raw, 0);
    var cache_sid: [512]u32 = undefined;
    var prev_raw: u64 = 0;
    var prev_sid: u32 = 0;

    for (items, dst) |it, *slot| {
        const raw = it.raw;
        if (raw == prev_raw) {
            slot.* = prev_sid;
            continue;
        }
        const cs = ptrCacheSlot(raw);
        if (cache_raw[cs] == raw) {
            const sid = cache_sid[cs];
            slot.* = sid;
            prev_raw = raw;
            prev_sid = sid;
            continue;
        }
        if (!isArray(it) or it.asObj().dtype != .u8 or it.asObj().kind != .dense_array) {
            vm.heap.release(out);
            return null;
        }
        const sd: *const DenseHeader = @fieldParentPtr("header", it.asObj());
        const sid = try vm.symbols.intern(sd.payloadConst(.u8));
        slot.* = sid;
        cache_raw[cs] = raw;
        cache_sid[cs] = sid;
        prev_raw = raw;
        prev_sid = sid;
    }
    return out;
}

noinline fn dyadCast(vm: *Vm, lhs: Value, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (lhs.isInt()) {
        if (isArray(rhs) and (rhs.asObj().dtype == .val or rhs.asObj().rank > 1)) return conformArrayScalar(vm, .dollar, rhs.asObj(), lhs, true);
        if (!rhs.isChar() and !(isArray(rhs) and rhs.asObj().dtype == .u8)) return error.Type;
        const width = lhs.asInt();
        if (width == value_mod.int_null) return error.Domain;
        if (@abs(width) > std.math.maxInt(isize)) return error.OutOfMemory;
        const n: usize = @intCast(@abs(width));
        const text = try heap.allocDense(.u8, n, null);
        errdefer heap.releaseHeader(&text.header);
        const dst = text.payloadMut(.u8);
        @memset(dst, ' ');
        const len = if (rhs.isChar()) @as(usize, 1) else array_mod.arrayLen(rhs.asObj());
        const count = @min(len, n);
        const start = if (width < 0) len - count else 0;
        const offset = if (width < 0) n - count else 0;
        for (dst[offset..][0..count], 0..) |*c, i| {
            c.* = if (rhs.isChar()) rhs.asChar() else (try array_mod.getElement(heap, rhs.asObj(), start + i)).asChar();
        }
        return Value.obj(&text.header);
    }
    if (!lhs.isSym()) return error.Type;
    const target = vm.symbols.nameOf(lhs.asSym());

    // Empty symbol `` `$x `` or `` `s$x ``: cast string / list of strings to symbol(s)
    if (target.len == 0 or std.mem.eql(u8, target, "s")) {
        if (isArray(rhs) and rhs.asObj().dtype == .u8) {
            const d = try array_mod.ensureDense(heap, @constCast(rhs.asObj()));
            defer heap.releaseHeader(&d.header);
            return Value.sym(try vm.symbols.intern(d.payloadConst(.u8)));
        }
        if (rhs.isChar()) return Value.sym(try vm.symbols.intern(&.{rhs.asChar()}));
        if (isArray(rhs) and rhs.asObj().dtype == .val) {
            if (array_mod.arrayLen(rhs.asObj()) == 0) return array_mod.initDense(heap, .sym, 0);
            if (rhs.asObj().kind == .string_array) {
                const sa: *const heap_mod.StringArray = @fieldParentPtr("header", rhs.asObj());
                const out = try array_mod.initDense(heap, .sym, sa.len);
                errdefer heap.release(out);
                const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.sym);
                var prev_s: []const u8 = &.{};
                var have_prev = false;
                var prev_sid: u32 = 0;
                for (0..sa.len) |i| {
                    const s = sa.sliceAt(i);
                    if (have_prev and std.mem.eql(u8, s, prev_s)) {
                        dst[i] = prev_sid;
                    } else {
                        const sid = try vm.symbols.intern(s);
                        dst[i] = sid;
                        prev_s = s;
                        prev_sid = sid;
                        have_prev = true;
                    }
                }
                return out;
            }
            if (comptime morsel_mod.supported) {
                if (rhs.asObj().kind == .dense_array) {
                    if (try castStringsToSymFast(vm, @fieldParentPtr("header", rhs.asObj()))) |sv| return sv;
                }
            }
            return mapCastList(vm, lhs, rhs.asObj());
        }
        return error.Type;
    }

    // Parse string to int (`I$"23"`) or float (`F$"-1.23e-4"`)
    if (std.mem.eql(u8, target, "I")) {
        if (isArray(rhs) and rhs.asObj().dtype == .u8) {
            const d = try array_mod.ensureDense(heap, @constCast(rhs.asObj()));
            defer heap.releaseHeader(&d.header);
            const trimmed = std.mem.trim(u8, d.payloadConst(.u8), " \t\r\n");
            if (trimmed.len == 0) return heap.intValue(value_mod.int_null);
            const parsed = std.fmt.parseInt(i64, trimmed, 10) catch value_mod.int_null;
            return heap.intValue(parsed);
        }
        if (isArray(rhs) and rhs.asObj().kind == .string_array) {
            const sa: *const heap_mod.StringArray = @fieldParentPtr("header", rhs.asObj());
            const out = try array_mod.initDense(heap, .i64, sa.len);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
            for (0..sa.len) |i| {
                const trimmed = std.mem.trim(u8, sa.sliceAt(i), " \t\r\n");
                dst[i] = if (trimmed.len == 0) value_mod.int_null else (std.fmt.parseInt(i64, trimmed, 10) catch value_mod.int_null);
            }
            return out;
        }
        if (isArray(rhs) and rhs.asObj().dtype == .val) {
            return mapCastList(vm, lhs, rhs.asObj());
        }
    }
    if (std.mem.eql(u8, target, "F")) {
        if (isArray(rhs) and rhs.asObj().dtype == .u8) {
            const d = try array_mod.ensureDense(heap, @constCast(rhs.asObj()));
            defer heap.releaseHeader(&d.header);
            const trimmed = std.mem.trim(u8, d.payloadConst(.u8), " \t\r\n");
            if (trimmed.len == 0) return Value.float(value_mod.floatNull());
            if (std.mem.eql(u8, trimmed, "0w")) return Value.float(std.math.inf(f64));
            if (std.mem.eql(u8, trimmed, "-0w")) return Value.float(-std.math.inf(f64));
            if (std.mem.eql(u8, trimmed, "0n")) return Value.float(value_mod.floatNull());
            const parsed = std.fmt.parseFloat(f64, trimmed) catch value_mod.floatNull();
            return Value.float(parsed);
        }
        if (isArray(rhs) and rhs.asObj().kind == .string_array) {
            const sa: *const heap_mod.StringArray = @fieldParentPtr("header", rhs.asObj());
            const out = try array_mod.initDense(heap, .f64, sa.len);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.f64);
            for (0..sa.len) |i| {
                const trimmed = std.mem.trim(u8, sa.sliceAt(i), " \t\r\n");
                dst[i] = if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "0n"))
                    value_mod.floatNull()
                else if (std.mem.eql(u8, trimmed, "0w"))
                    std.math.inf(f64)
                else if (std.mem.eql(u8, trimmed, "-0w"))
                    -std.math.inf(f64)
                else
                    (std.fmt.parseFloat(f64, trimmed) catch value_mod.floatNull());
            }
            return out;
        }
        if (isArray(rhs) and rhs.asObj().dtype == .val) {
            return mapCastList(vm, lhs, rhs.asObj());
        }
    }
    if (std.mem.eql(u8, target, "i")) {
        if (rhs.isChar()) return Value.inlineInt(@as(i64, @as(i8, @bitCast(rhs.asChar()))));
        if (rhs.isInt()) return heap.retain(rhs);
        if (rhs.isBool()) return Value.inlineInt(@intFromBool(rhs.asBool()));
        if (rhs.isFloat()) return heap.intValue(@intFromFloat(rhs.asFloat()));
        if (isArray(rhs)) {
            const rh = rhs.asObj();
            if (rh.dtype == .val) {
                if (array_mod.axis0Len(rh) == 0) return array_mod.emptyWithPrototype(heap, try array_mod.initDense(heap, .i64, 0));
                return mapCastList(vm, lhs, rh);
            }
            const len = array_mod.arrayLen(rh);
            var d_buf: [1]usize = undefined;
            const dims = array_mod.arrayDims(rh, &d_buf);
            const out_d = try heap.allocDense(.i32, len, if (dims.len >= 2) dims else null);
            const out = Value.obj(&out_d.header);
            errdefer heap.release(out);
            const dst = out_d.payloadMut(.i32);
            switch (rh.dtype) {
                inline .i8, .i16, .i32, .i64 => |dt| {
                    if (array_mod.contiguousSlice(dt, rh)) |src| {
                        for (src, dst) |v, *d| d.* = @intCast(v);
                        return out;
                    }
                },
                .u8 => if (array_mod.contiguousSlice(.u8, rh)) |src| {
                    for (src, dst) |v, *d| d.* = @as(i32, @as(i8, @bitCast(v)));
                    return out;
                },
                inline .f32, .f64 => |dt| {
                    if (array_mod.contiguousSlice(dt, rh)) |src| {
                        for (src, dst) |v, *d| d.* = @intFromFloat(v);
                        return out;
                    }
                },
                else => {},
            }
            for (0..len) |i| {
                const e = try array_mod.getElement(heap, rh, i);
                defer heap.release(e);
                dst[i] = switch (e.tag()) {
                    .char => @as(i32, @as(i8, @bitCast(e.asChar()))),
                    .int => @intCast(e.asInt()),
                    .bool => @intFromBool(e.asBool()),
                    .float, .float32 => @intFromFloat(e.asFloat()),
                    else => return error.Type,
                };
            }
            return out;
        }
    }
    if (std.mem.eql(u8, target, "f")) {
        if (isNumericScalar(rhs)) return Value.float(try scalarToF64(rhs));
        if (isArray(rhs)) {
            const rh = rhs.asObj();
            if (rh.dtype == .val) return mapCastList(vm, lhs, rh);
            const len = array_mod.arrayLen(rh);
            var d_buf: [1]usize = undefined;
            const dims = array_mod.arrayDims(rh, &d_buf);
            const out_d = try heap.allocDense(.f64, len, if (dims.len >= 2) dims else null);
            const out = Value.obj(&out_d.header);
            errdefer heap.release(out);
            const dst = out_d.payloadMut(.f64);
            switch (rh.dtype) {
                inline .i8, .i16, .i32 => |dt| {
                    if (array_mod.contiguousSlice(dt, rh)) |src| {
                        for (src, dst) |v, *d| d.* = @floatFromInt(v);
                        return out;
                    }
                },
                .i64 => if (array_mod.contiguousSlice(.i64, rh)) |src| {
                    for (src, dst) |v, *d| d.* = if (v == value_mod.int_null) value_mod.floatNull() else @floatFromInt(v);
                    return out;
                },
                .f16 => if (array_mod.contiguousSlice(.f16, rh)) |src| {
                    for (src, dst) |v, *d| d.* = @floatCast(v);
                    return out;
                },
                .bf16 => if (array_mod.contiguousSlice(.bf16, rh)) |src| {
                    for (src, dst) |v, *d| d.* = @floatCast(heap_mod.bf16ToF32(v));
                    return out;
                },
                .f32 => if (array_mod.contiguousSlice(.f32, rh)) |src| {
                    for (src, dst) |v, *d| d.* = @floatCast(v);
                    return out;
                },
                .f64 => if (array_mod.contiguousSlice(.f64, rh)) |src| {
                    @memcpy(dst, src);
                    return out;
                },
                else => {},
            }
            for (0..len) |i| {
                const e = try array_mod.getElement(heap, rh, i);
                defer heap.release(e);
                dst[i] = if (e.isInt() and e.asInt() == value_mod.int_null)
                    value_mod.floatNull()
                else
                    try scalarToF64(e);
            }
            return out;
        }
    }
    if (std.mem.eql(u8, target, "f16") or std.mem.eql(u8, target, "bf16") or std.mem.eql(u8, target, "f32") or std.mem.eql(u8, target, "e")) {
        if (isNumericScalar(rhs)) {
            const v: f32 = @floatCast(try scalarToF64(rhs));
            if (std.mem.eql(u8, target, "f16")) return Value.float32(@as(f32, @floatCast(@as(f16, @floatCast(v)))));
            if (std.mem.eql(u8, target, "bf16")) return Value.float32(heap_mod.bf16ToF32(heap_mod.f32ToBf16(v)));
            return Value.float32(v);
        }
        if (isArray(rhs)) {
            const rh = rhs.asObj();
            if (rh.dtype == .val) return mapCastList(vm, lhs, rh);
            if (!rh.dtype.isNumeric()) return error.Type;
            const len = array_mod.arrayLen(rh);
            var d_buf: [1]usize = undefined;
            const dims = array_mod.arrayDims(rh, &d_buf);
            const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;
            const out_dt: DType = if (std.mem.eql(u8, target, "f16"))
                .f16
            else if (std.mem.eql(u8, target, "bf16"))
                .bf16
            else
                .f32;
            if (rh.kind == .dense_array and rh.dtype == out_dt) {
                return heap.retain(rhs);
            }
            const out = try heap.allocDense(out_dt, len, out_dims);
            errdefer heap.releaseHeader(&out.header);

            if (comptime gpu_mod.is_gpu_host) {
                if (rh.kind == .dense_array and (rh.dtype == .f32 or rh.dtype == .f16 or rh.dtype == .bf16) and len > 0) {
                    const eager_ok = if (comptime gpu_mod.is_metal)
                        (vm.gpu_mode == .metal and len >= 65_536)
                    else
                        ((vm.gpu_mode == .metal and len >= 65_536) or len >= gpu_mod.default_unary_min_len);
                    if (rh.flags.gpu_cached or eager_ok) {
                        if (vm.ensureGpu()) |g| {
                            var cplan = fusion_mod.FusedPlan{
                                .node_count = 1,
                                .num_inputs = 1,
                                .reduce = .none,
                                .out_dtype = out_dt,
                            };
                            cplan.nodes[0] = .{ .op = .input, .a = 0, .b = 0 };
                            cplan.computeHash();
                            const rd: *const DenseHeader = @fieldParentPtr("header", rh);
                            const denses_arr = [_]?*const DenseHeader{rd};
                            const scalars_arr = [_]f64{0.0};
                            if (g.evalFusedF32Resident(&cplan, &denses_arr, &scalars_arr, 0, 0, out, len, 0, 0) == .array) {
                                return Value.obj(&out.header);
                            }
                        }
                    }
                }
            }

            if (array_mod.contiguousSlice(.f32, rh)) |src_f32| {
                switch (out_dt) {
                    .f32 => @memcpy(out.payloadMut(.f32), src_f32),
                    .f16 => {
                        const dst = out.payloadMut(.f16);
                        if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                            const Ctx = struct { s: []const f32, d: []f16 };
                            _ = vm.pool.?.run(len, 65_536, 8, Ctx{ .s = src_f32, .d = dst }, struct {
                                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                    for (c.s[r.start..r.end], c.d[r.start..r.end]) |v, *o| o.* = @floatCast(v);
                                }
                            }.run);
                        } else {
                            for (src_f32, dst) |v, *o| o.* = @floatCast(v);
                        }
                    },
                    .bf16 => {
                        const dst = out.payloadMut(.bf16);
                        if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                            const Ctx = struct { s: []const f32, d: []u16 };
                            _ = vm.pool.?.run(len, 65_536, 8, Ctx{ .s = src_f32, .d = dst }, struct {
                                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                    for (c.s[r.start..r.end], c.d[r.start..r.end]) |v, *o| o.* = heap_mod.f32ToBf16(v);
                                }
                            }.run);
                        } else {
                            for (src_f32, dst) |v, *o| o.* = heap_mod.f32ToBf16(v);
                        }
                    },
                    else => unreachable,
                }
                return Value.obj(&out.header);
            }
            if (out_dt == .f32) {
                if (array_mod.contiguousSlice(.f16, rh)) |src_f16| {
                    const dst = out.payloadMut(.f32);
                    if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                        const Ctx = struct { s: []const f16, d: []f32 };
                        _ = vm.pool.?.run(len, 65_536, 8, Ctx{ .s = src_f16, .d = dst }, struct {
                            fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                for (c.s[r.start..r.end], c.d[r.start..r.end]) |v, *o| o.* = @floatCast(v);
                            }
                        }.run);
                    } else {
                        for (src_f16, dst) |v, *o| o.* = @floatCast(v);
                    }
                    return Value.obj(&out.header);
                }
                if (array_mod.contiguousSlice(.bf16, rh)) |src_bf16| {
                    const dst = out.payloadMut(.f32);
                    if ((comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len) {
                        const Ctx = struct { s: []const u16, d: []f32 };
                        _ = vm.pool.?.run(len, 65_536, 8, Ctx{ .s = src_bf16, .d = dst }, struct {
                            fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                                for (c.s[r.start..r.end], c.d[r.start..r.end]) |v, *o| o.* = heap_mod.bf16ToF32(v);
                            }
                        }.run);
                    } else {
                        for (src_bf16, dst) |v, *o| o.* = heap_mod.bf16ToF32(v);
                    }
                    return Value.obj(&out.header);
                }
            }

            var chunk: [256]f32 = undefined;
            var i: usize = 0;
            while (i < len) : (i += 256) {
                const cnt = @min(@as(usize, 256), len - i);
                kernels.loadChunk(f32, rh, i, chunk[0..cnt]);
                switch (out_dt) {
                    .f32 => @memcpy(out.payloadMut(.f32)[i .. i + cnt], chunk[0..cnt]),
                    .f16 => {
                        const dst = out.payloadMut(.f16)[i .. i + cnt];
                        for (chunk[0..cnt], dst) |v, *d| d.* = @floatCast(v);
                    },
                    .bf16 => {
                        const dst = out.payloadMut(.bf16)[i .. i + cnt];
                        for (chunk[0..cnt], dst) |v, *d| d.* = heap_mod.f32ToBf16(v);
                    },
                    else => unreachable,
                }
            }
            return Value.obj(&out.header);
        }
    }
    if (std.mem.eql(u8, target, "c")) {
        if (rhs.isChar()) return rhs;
        if (rhs.isInt()) return Value.char(@truncate(@as(u64, @bitCast(rhs.asInt()))));
        if (isArray(rhs)) {
            const rh = rhs.asObj();
            if (rh.dtype == .val or rh.rank >= 2) return mapCastList(vm, lhs, rh);
            const len = array_mod.arrayLen(rh);
            const out = try array_mod.initDense(heap, .u8, len);
            errdefer heap.release(out);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.u8);
            switch (rh.dtype) {
                .u8 => if (array_mod.contiguousSlice(.u8, rh)) |src| {
                    @memcpy(dst, src);
                    return out;
                },
                inline .i8, .i16, .i32, .i64 => |dt| {
                    if (array_mod.contiguousSlice(dt, rh)) |src| {
                        for (src, dst) |v, *d| d.* = @truncate(@as(u64, @bitCast(@as(i64, v))));
                        return out;
                    }
                },
                else => {},
            }
            for (0..len) |i| {
                const e = try array_mod.getElement(heap, rh, i);
                defer heap.release(e);
                dst[i] = switch (e.tag()) {
                    .char => e.asChar(),
                    .int => @truncate(@as(u64, @bitCast(e.asInt()))),
                    else => return error.Type,
                };
            }
            return out;
        }
    }
    return error.Unsupported;
}

fn mapCastList(vm: *Vm, lhs: Value, rh: *const ObjHeader) KError!Value {
    const heap = vm.heap;
    const len = array_mod.axis0Len(rh);
    const out = try array_mod.initDense(heap, .val, len);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..len) |i| {
        const e = try array_mod.getAxis0Item(heap, rh, i);
        defer heap.release(e);
        slots[i] = try dyadCast(vm, lhs, e);
    }
    return table_mod.tightenList(heap, out);
}

fn gatherDict(heap: *Heap, d: *const DictObj, positions: Value) KError!Value {
    const keys = try gatherKeys(heap, d.keys, positions);
    defer heap.release(keys);
    const values = try indexArrayByArray(heap, d.values.asObj(), positions.asObj());
    defer heap.release(values);
    return table_mod.makeDict(heap, keys, values);
}

fn gatherKeys(heap: *Heap, keys: Value, indices: Value) KError!Value {
    if (isTable(keys)) return table_mod.tableLookup(heap, @fieldParentPtr("header", keys.asObj()), indices);
    return indexArrayByArray(heap, keys.asObj(), indices.asObj());
}

fn dyadFind(heap: *Heap, lhs: Value, rhs: Value) KError!Value {
    if (isTable(lhs)) {
        if (isTable(rhs)) return join.findRows(heap, lhs, rhs);
        const row = try table_mod.findRow(heap, @fieldParentPtr("header", lhs.asObj()), rhs);
        return heap.intValue(if (row) |i| @intCast(i) else value_mod.int_null);
    }
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        const found = try dyadFind(heap, lhs, d.values);
        defer heap.release(found);
        return table_mod.makeDict(heap, d.keys, found);
    }
    // Dict inverse find: `dict ? val` -> key matching `val` (or null key on miss)
    if (isDict(lhs)) {
        const d: *const DictObj = @fieldParentPtr("header", lhs.asObj());
        const idxs = try dyadFind(heap, d.values, rhs);
        defer heap.release(idxs);
        if (isArray(idxs)) {
            return gatherKeys(heap, d.keys, idxs);
        }
        if (isTable(d.keys)) return gatherKeys(heap, d.keys, idxs);
        const i = idxs.asInt();
        if (i < 0 or i == value_mod.int_null or @as(usize, @intCast(i)) >= array_mod.arrayLen(d.keys.asObj())) {
            return table_mod.nullForDType(heap, d.keys.asObj().dtype);
        }
        return array_mod.getElement(heap, d.keys.asObj(), @intCast(i));
    }
    if (!isArray(lhs)) return error.Type;
    const lh = lhs.asObj();
    const llen = array_mod.axis0Len(lh);
    if (lh.rank == 1 and isArray(rhs) and rhs.asObj().rank == 1 and lh.dtype == rhs.asObj().dtype and lh.dtype != .val and lh.dtype != .bit) {
        const raw = try kernels.findVector(heap, lh, rhs.asObj());
        // K6 / Growler: replace sentinel `llen` with `0N` (`int_null`) if any query missed
        const raw_slice = array_mod.contiguousSlice(.i32, raw.asObj()).?;
        var any_miss = false;
        for (raw_slice) |v| {
            if (v == @as(i32, @intCast(llen))) {
                any_miss = true;
                break;
            }
        }
        if (!any_miss) return raw;
        defer heap.release(raw);
        const out = try array_mod.initDense(heap, .i64, raw_slice.len);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
        for (raw_slice, dst) |v, *d| {
            d.* = if (v == @as(i32, @intCast(llen))) value_mod.int_null else @as(i64, v);
        }
        return out;
    }
    if (!isArray(rhs) and lh.rank == 1) {
        const needle = findNeedle(lh.dtype, rhs) orelse return heap.intValue(value_mod.int_null);
        // Portable 2x-unrolled `@Vector` scan for typed numeric / char / sym arrays (returns `0N` on miss)
        if ((lh.dtype == .f64 or lh.dtype == .f32) and (needle.isFloat() or needle.isInt())) {
            const target64 = try scalarToF64(needle);
            switch (lh.dtype) {
                inline .f64, .f32 => |dt| {
                    if (array_mod.contiguousSlice(dt, lh)) |hay| {
                        const T = dt.ElemType();
                        const target: T = @floatCast(target64);
                        if (std.math.isNan(target)) {
                            for (hay, 0..) |x, i| if (std.math.isNan(x)) return heap.intValue(@intCast(i));
                        } else if (kernels.findScalarSimd(T, hay, target)) |idx| {
                            return heap.intValue(@intCast(idx));
                        }
                        return heap.intValue(value_mod.int_null);
                    }
                },
                else => unreachable,
            }
        }
        if (lh.dtype.isSignedInt() and needle.isInt()) {
            const target = needle.asInt();
            switch (lh.dtype) {
                inline .i8, .i16, .i32, .i64 => |dt| {
                    if (array_mod.contiguousSlice(dt, lh)) |hay| {
                        const T = dt.ElemType();
                        if (std.math.cast(T, target)) |t| {
                            const hit = if (comptime (dt == .i32 or dt == .i64))
                                kernels.findScalarSimd(T, hay, t)
                            else
                                std.mem.indexOfScalar(T, hay, t);
                            if (hit) |idx| return heap.intValue(@intCast(idx));
                        }
                        return heap.intValue(value_mod.int_null);
                    }
                },
                else => unreachable,
            }
        }
        if (lh.dtype == .u8 and needle.isChar()) {
            if (array_mod.contiguousSlice(.u8, lh)) |hay| {
                if (std.mem.indexOfScalar(u8, hay, needle.asChar())) |idx| return heap.intValue(@intCast(idx));
                return heap.intValue(value_mod.int_null);
            }
        }
        if (lh.dtype == .sym and needle.isSym()) {
            if (array_mod.contiguousSlice(.sym, lh)) |hay| {
                if (std.mem.indexOfScalar(u32, hay, needle.asSym())) |idx| return heap.intValue(@intCast(idx));
                return heap.intValue(value_mod.int_null);
            }
        }
        for (0..llen) |i| {
            const e = try array_mod.getElement(heap, lh, i);
            defer heap.release(e);
            if (try deepMatch(heap, e, needle)) return heap.intValue(@intCast(i));
        }
        return heap.intValue(value_mod.int_null);
    }
    if (!isArray(rhs)) {
        for (0..llen) |i| {
            const e = try array_mod.getAxis0Item(heap, lh, i);
            defer heap.release(e);
            if (try deepMatch(heap, e, rhs)) return heap.intValue(@intCast(i));
        }
        return heap.intValue(value_mod.int_null);
    }
    const rh = rhs.asObj();
    // List-of-items / matrix-row direct item search: e.g. `("car0";"car1")?"car1"` -> `1` or `(2 3#!6)?3 4 5` -> `1`
    if (lh.kind == .string_array and rh.rank == 1 and rh.dtype == .u8) {
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", lh);
        const rd = try array_mod.ensureDense(heap, @constCast(rh));
        defer heap.releaseHeader(&rd.header);
        const needle = rd.payloadConst(.u8);
        for (0..sa.len) |i| {
            if (std.mem.eql(u8, sa.sliceAt(i), needle)) return heap.intValue(@intCast(i));
        }
        return heap.intValue(value_mod.int_null);
    }
    if (lh.dtype == .val or lh.rank >= 2) {
        var direct_hit: ?usize = null;
        for (0..llen) |i| {
            const e = try array_mod.getAxis0Item(heap, lh, i);
            defer heap.release(e);
            if (try deepMatch(heap, e, rhs)) {
                direct_hit = i;
                break;
            }
        }
        if (direct_hit) |hit| return heap.intValue(@intCast(hit));
        if (rh.dtype != .val and rh.rank < lh.rank) return heap.intValue(value_mod.int_null);
    }
    const rlen = array_mod.axis0Len(rh);
    const out = try array_mod.initDense(heap, .i64, rlen);
    errdefer heap.release(out);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);

    // O(N + M) StringHashMap fast path for string-list / StringArray lookup (`("a";"b") ? queries`)
    if (lh.dtype == .val and rh.dtype == .val and llen >= 16 and rlen >= 8) {
        if (lh.kind == .string_array) {
            const lsa: *const heap_mod.StringArray = @fieldParentPtr("header", lh);
            var smap: std.StringHashMapUnmanaged(usize) = .empty;
            defer smap.deinit(heap.backing);
            try smap.ensureTotalCapacity(heap.backing, @intCast(llen));
            for (0..llen) |i| {
                const gop = try smap.getOrPut(heap.backing, lsa.sliceAt(i));
                if (!gop.found_existing) gop.value_ptr.* = i;
            }
            if (rh.kind == .string_array) {
                const rsa: *const heap_mod.StringArray = @fieldParentPtr("header", rh);
                for (0..rlen) |qi| {
                    dst[qi] = if (smap.get(rsa.sliceAt(qi))) |hit| @intCast(hit) else value_mod.int_null;
                }
                return out;
            }
            if (array_mod.contiguousSlice(.val, rh)) |rslots| {
                for (rslots, 0..) |q, qi| {
                    if (isArray(q) and q.asObj().dtype == .u8 and q.asObj().kind == .dense_array) {
                        const qb = @as(*const DenseHeader, @fieldParentPtr("header", q.asObj())).payloadConst(.u8);
                        dst[qi] = if (smap.get(qb)) |hit| @intCast(hit) else value_mod.int_null;
                    } else {
                        dst[qi] = value_mod.int_null;
                    }
                }
                return out;
            }
        }
        if (array_mod.contiguousSlice(.val, lh)) |lslots| {
            if (array_mod.contiguousSlice(.val, rh)) |rslots| {
                var all_str = true;
                for (lslots) |e| {
                    if (!isArray(e) or e.asObj().dtype != .u8 or e.asObj().kind != .dense_array) {
                        all_str = false;
                        break;
                    }
                }
                if (all_str) {
                    var smap: std.StringHashMapUnmanaged(usize) = .empty;
                    defer smap.deinit(heap.backing);
                    try smap.ensureTotalCapacity(heap.backing, @intCast(llen));
                    for (lslots, 0..) |e, i| {
                        const bytes = @as(*const DenseHeader, @fieldParentPtr("header", e.asObj())).payloadConst(.u8);
                        const gop = try smap.getOrPut(heap.backing, bytes);
                        if (!gop.found_existing) gop.value_ptr.* = i;
                    }
                    for (rslots, 0..) |q, qi| {
                        if (isArray(q) and q.asObj().dtype == .u8 and q.asObj().kind == .dense_array) {
                            const qb = @as(*const DenseHeader, @fieldParentPtr("header", q.asObj())).payloadConst(.u8);
                            dst[qi] = if (smap.get(qb)) |hit| @intCast(hit) else value_mod.int_null;
                        } else {
                            dst[qi] = value_mod.int_null;
                        }
                    }
                    return out;
                }
            }
        }
    }

    var scratch = std.heap.ArenaAllocator.init(heap.backing);
    defer scratch.deinit();
    var index = try ItemIndex.init(scratch.allocator(), lh);
    try index.build(heap, null);
    for (dst, 0..) |*d, qi| {
        const q = try array_mod.getAxis0Item(heap, rh, qi);
        defer heap.release(q);
        const needle = if (lh.rank == 1) findNeedle(lh.dtype, q) orelse {
            d.* = value_mod.int_null;
            continue;
        } else q;
        const slot = try index.probe(heap, needle);
        d.* = if (slot.* == ItemIndex.empty) value_mod.int_null else index.first[slot.*];
    }
    return out;
}

fn dyadDot(vm: *Vm, lhs: Value, rhs: Value) KError!Value {
    // Function apply `f . args_list`
    if (lhs.tag() == .builtin or lhs.tag() == .closure) {
        if (!isArray(rhs)) return vm.callValue(lhs, &.{rhs});
        const rh = rhs.asObj();
        const len = array_mod.arrayLen(rh);
        if (len > 16) return error.Arity;
        var buf: [16]Value = undefined;
        var loaded: usize = 0;
        defer for (buf[0..loaded]) |v| vm.heap.release(v);
        for (0..len) |i| {
            buf[i] = try array_mod.getElement(vm.heap, rh, i);
            loaded += 1;
        }
        return vm.callValue(lhs, buf[0..len]);
    }
    // Deep indexing `x . idx_list`
    if (!isArray(rhs)) return evalIndex(vm, lhs, &.{rhs});
    const rh = rhs.asObj();
    const depth = array_mod.arrayLen(rh);
    var cur = vm.heap.retain(lhs);
    errdefer vm.heap.release(cur);
    for (0..depth) |i| {
        const idx = try array_mod.getElement(vm.heap, rh, i);
        defer vm.heap.release(idx);
        const next = try evalIndex(vm, cur, &.{idx});
        vm.heap.release(cur);
        cur = next;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Indexing & Amend (`x[i]`, `x[i;j]`, `@[d;i;f;y]`, `a[i]:v`)
// ---------------------------------------------------------------------------

/// Null and out-of-range indices request the caller's fill value.
inline fn gatherIndex(raw: i64, len: usize, wrap_neg: bool) ?usize {
    const i = if (wrap_neg and raw < 0 and raw != value_mod.int_null) raw + @as(i64, @intCast(len)) else raw;
    return if (@as(u64, @bitCast(i)) < len) @intCast(i) else null;
}

pub fn evalIndex(vm: *Vm, target: Value, args: []const Value) KError!Value {
    return evalIndexOpts(vm, target, args, true);
}

fn evalIndexOpts(vm: *Vm, target: Value, args: []const Value, wrap_neg: bool) KError!Value {
    const heap = vm.heap;
    if (args.len == 0) return heap.retain(target);
    if (args.len > 1) {
        // Multi-axis indexing: apply `args[0]`, then recursively apply `args[1..]` to each element if needed
        const first = if (args[0].isNil()) heap.retain(target) else try evalIndexOpts(vm, target, args[0..1], wrap_neg);
        defer heap.release(first);
        if (args[0].isNil() or isArray(args[0])) {
            if (!isArray(first)) return evalIndexOpts(vm, first, args[1..], wrap_neg);
            const fh = first.asObj();
            const len = array_mod.axis0Len(fh);
            const out = try array_mod.initDense(heap, .val, len);
            errdefer heap.release(out);
            const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
            @memset(slots, Value.nil());
            for (0..len) |i| {
                const row = try array_mod.getAxis0Item(heap, fh, i);
                defer heap.release(row);
                slots[i] = try evalIndexOpts(vm, row, args[1..], wrap_neg);
            }
            return table_mod.tightenList(heap, out);
        }
        return evalIndexOpts(vm, first, args[1..], wrap_neg);
    }

    const idx = args[0];
    if (target.tag() == .closure or target.tag() == .builtin or target.isSym()) {
        return vm.callValue(target, args);
    }
    if (idx.isNil()) return heap.retain(target);

    if (isDict(target)) return table_mod.dictLookup(heap, @fieldParentPtr("header", target.asObj()), idx);
    if (isTable(target)) return table_mod.tableLookupWithPool(heap, vm.pool, @fieldParentPtr("header", target.asObj()), idx);
    if (!isArray(target)) return error.Type;

    const hdr = target.asObj();
    if (idx.isInt() or idx.isChar()) {
        const i = gatherIndex(try scalarToI64(idx), array_mod.axis0Len(hdr), wrap_neg) orelse return itemFill(heap, hdr);
        return array_mod.getAxis0Item(heap, hdr, i);
    }
    if (idx.isBool()) {
        return evalIndexOpts(vm, target, &.{Value.inlineInt(@intFromBool(idx.asBool()))}, wrap_neg);
    }
    if (isArray(idx)) {
        return indexArrayByArrayOpts(heap, vm.pool, hdr, idx.asObj(), wrap_neg);
    }
    // Array indexed by Dict: `v @ (=k)` -> `k_keys ! (v @/: k_vals)` (SQL GROUP BY idiom)
    if (isDict(idx)) {
        const d: *const DictObj = @fieldParentPtr("header", idx.asObj());
        const indexed_vals = try evalIndexOpts(vm, target, &.{d.values}, wrap_neg);
        defer heap.release(indexed_vals);
        return table_mod.makeDict(heap, d.keys, indexed_vals);
    }
    return error.Type;
}

pub fn indexArrayByArray(heap: *Heap, src: *const ObjHeader, idx: *const ObjHeader) KError!Value {
    return indexArrayByArrayOpts(heap, null, src, idx, true);
}

pub fn indexArrayByArrayNoWrap(heap: *Heap, pool: ?*morsel_mod.MorselPool, src: *const ObjHeader, idx: *const ObjHeader) KError!Value {
    return indexArrayByArrayOpts(heap, pool, src, idx, false);
}

fn indexArrayByArrayOpts(heap: *Heap, pool: ?*morsel_mod.MorselPool, src: *const ObjHeader, idx: *const ObjHeader, wrap_neg: bool) KError!Value {
    const slen = array_mod.axis0Len(src);
    const ilen = array_mod.arrayLen(idx);

    if (ilen == 0 and idx.rank == 1 and (idx.dtype.isSignedInt() or idx.dtype == .u8))
        return emptyLike(heap, src);
    // Fast zero-boxing gather on `StringArray`: `sa[idx_vec]` -> `StringArray`
    if (src.kind == .string_array and idx.rank == 1 and idx.dtype.isSignedInt()) {
        if (try gatherStringArrayFast(heap, @fieldParentPtr("header", src), idx, ilen, wrap_neg)) |sa_out| {
            return sa_out;
        }
    }

    // Fast zero-boxing typed gather for 1D `src` + any 1D signed-int `idx` (`.i8`, `.i16`, `.i32`, `.i64`, views, ranges)
    if (src.rank == 1 and idx.rank == 1 and idx.dtype.isSignedInt() and src.dtype != .val) {
        if (try typedGatherFast(heap, pool, src, idx, slen, ilen, wrap_neg)) |fast_out| {
            return fast_out;
        }
    }

    // Fast contiguous 2D row gather: `mat[idx_vec]` -> rank-2 `(ilen, cols)` dense matrix
    if (src.rank == 2 and idx.rank == 1 and idx.dtype.isSignedInt() and src.kind == .dense_array and src.dtype != .val and src.dtype != .bit) {
        if (try gatherRows2DFast(heap, @fieldParentPtr("header", src), idx, ilen, wrap_neg)) |mat_out| {
            return mat_out;
        }
    }

    const out = try array_mod.initDense(heap, .val, ilen);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    for (0..ilen) |k| {
        const iv = try array_mod.getElement(heap, idx, k);
        defer heap.release(iv);
        if (isArray(iv)) {
            slots[k] = try indexArrayByArrayOpts(heap, pool, src, iv.asObj(), wrap_neg);
        } else {
            slots[k] = if (gatherIndex(try scalarToI64(iv), slen, wrap_neg)) |i|
                try array_mod.getAxis0Item(heap, src, i)
            else
                try itemFill(heap, src);
        }
    }
    return table_mod.tightenList(heap, out);
}

noinline fn gatherStringArrayFast(
    heap: *Heap,
    sa: *const heap_mod.StringArray,
    idx: *const ObjHeader,
    ilen: usize,
    wrap_neg: bool,
) KError!?Value {
    // Validate and size before allocating. The second pass copies directly
    // into the final offsets and bytes, including empty strings.
    var ibuf: [kernels.chunk_len]i64 = undefined;
    var total: usize = 0;
    var out: *heap_mod.StringArray = undefined;
    inline for (.{ false, true }) |copy| {
        if (copy) {
            out = try heap.allocStringArray(ilen, total);
            total = 0;
        }
        var base: usize = 0;
        while (base < ilen) : (base += kernels.chunk_len) {
            const chunk = ibuf[0..@min(kernels.chunk_len, ilen - base)];
            kernels.loadChunk(i64, idx, base, chunk);
            for (chunk, base..) |raw, k| {
                const i = gatherIndex(raw, sa.len, wrap_neg) orelse {
                    if (copy) unreachable;
                    return null;
                };
                const bytes = sa.sliceAt(i);
                if (copy) {
                    @memcpy(out.bytes[total..][0..bytes.len], bytes);
                    total += bytes.len;
                    out.offsets[k + 1] = @intCast(total);
                } else {
                    total = std.math.add(usize, total, bytes.len) catch return error.OutOfMemory;
                }
            }
        }
    }
    return Value.obj(&out.header);
}

fn gatherRows2DFast(
    heap: *Heap,
    src_dense: *const DenseHeader,
    idx: *const ObjHeader,
    ilen: usize,
    wrap_neg: bool,
) KError!?Value {
    var s_buf: [1]usize = undefined;
    const dims = src_dense.dimsSlice(&s_buf);
    const rows = dims[0];
    const cols = dims[1];
    if (rows == 0 or cols == 0) return null;
    const total = std.math.mul(usize, ilen, cols) catch return error.OutOfMemory;
    const out_dims = [_]usize{ ilen, cols };
    const out = try heap.allocDense(src_dense.header.dtype, total, &out_dims);
    errdefer heap.releaseHeader(&out.header);

    src_dense.syncToHost();
    const row_bytes = cols * src_dense.header.dtype.elemBytes();
    const src_bytes = src_dense.rawBytesConst() + heap_mod.dense_payload_offset;
    const dst_bytes = out.rawBytes() + heap_mod.dense_payload_offset;
    var ibuf: [kernels.chunk_len]i64 = undefined;
    var base: usize = 0;
    while (base < ilen) : (base += kernels.chunk_len) {
        const chunk = ibuf[0..@min(kernels.chunk_len, ilen - base)];
        kernels.loadChunk(i64, idx, base, chunk);
        for (chunk, base..) |raw, k| {
            const r = gatherIndex(raw, rows, wrap_neg) orelse {
                heap.releaseHeader(&out.header);
                return null;
            };
            @memcpy(dst_bytes[k * row_bytes .. (k + 1) * row_bytes], src_bytes[r * row_bytes .. (r + 1) * row_bytes]);
        }
    }
    return Value.obj(&out.header);
}

/// Bitwise-width gather loop (4 byte-width instantiations instead of 32 dtype pairs -> ~40 KB smaller Wasm).
fn gatherByWidth(
    comptime Elem: type,
    comptime Idx: type,
    s_slice: []const Elem,
    i_slice: []const Idx,
    dst: []Elem,
    wrap_neg: bool,
    oob_fill: ?Elem,
) bool {
    for (i_slice, dst) |raw_i, *d| {
        if (gatherIndex(raw_i, s_slice.len, wrap_neg)) |i| {
            d.* = s_slice[i];
        } else if (oob_fill) |fill| {
            d.* = fill;
        } else {
            return false;
        }
    }
    return true;
}

fn gatherSpanDynamic(
    elem_bytes: u8,
    has_fill: bool,
    fill_u64: u64,
    src_bytes: [*]const u8,
    slen: usize,
    idx_is_i64: bool,
    idx_bytes: [*]const u8,
    dst_bytes: [*]u8,
    start: usize,
    end: usize,
    wrap_neg: bool,
) bool {
    inline for (.{ i32, i64 }) |Idx| {
        if (idx_is_i64 == (Idx == i64)) {
            const indices = @as([*]const Idx, @ptrCast(@alignCast(idx_bytes)))[start..end];
            switch (elem_bytes) {
                inline 1, 2, 4, 8 => |width| {
                    const Elem = @Int(.unsigned, width * 8);
                    const src: [*]const Elem = @ptrCast(@alignCast(src_bytes));
                    const dst: [*]Elem = @ptrCast(@alignCast(dst_bytes));
                    return gatherByWidth(Elem, Idx, src[0..slen], indices, dst[start..end], wrap_neg, if (has_fill) @truncate(fill_u64) else null);
                },
                else => unreachable,
            }
        }
    }
    unreachable;
}

fn gatherDynamicDispatch(
    pool: ?*morsel_mod.MorselPool,
    elem_bytes: u8,
    has_fill: bool,
    fill_u64: u64,
    src_bytes: [*]const u8,
    slen: usize,
    idx_is_i64: bool,
    idx_bytes: [*]const u8,
    ilen: usize,
    dst_bytes: [*]u8,
    wrap_neg: bool,
) bool {
    if ((comptime morsel_mod.supported) and pool != null and ilen >= kernels.parallel_min_len) {
        var failed = std.atomic.Value(bool).init(false);
        const Ctx = struct {
            eb: u8,
            hf: bool,
            fill: u64,
            s: [*]const u8,
            slen: usize,
            i64_idx: bool,
            ib: [*]const u8,
            d: [*]u8,
            wrap: bool,
            failed: *std.atomic.Value(bool),
        };
        const worker = struct {
            fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                if (c.failed.load(.monotonic)) return;
                if (!gatherSpanDynamic(c.eb, c.hf, c.fill, c.s, c.slen, c.i64_idx, c.ib, c.d, r.start, r.end, c.wrap)) {
                    c.failed.store(true, .monotonic);
                }
            }
        }.run;
        _ = pool.?.run(ilen, morsel_mod.default_grain, 8, Ctx{
            .eb = elem_bytes,
            .hf = has_fill,
            .fill = fill_u64,
            .s = src_bytes,
            .slen = slen,
            .i64_idx = idx_is_i64,
            .ib = idx_bytes,
            .d = dst_bytes,
            .wrap = wrap_neg,
            .failed = &failed,
        }, worker);
        return !failed.load(.monotonic);
    }
    return gatherSpanDynamic(elem_bytes, has_fill, fill_u64, src_bytes, slen, idx_is_i64, idx_bytes, dst_bytes, 0, ilen, wrap_neg);
}

fn gatherChunkedDynamic(
    elem_bytes: u8,
    has_fill: bool,
    fill_u64: u64,
    src_bytes: [*]const u8,
    slen: usize,
    idx_hdr: *const ObjHeader,
    ilen: usize,
    dst_bytes: [*]u8,
    wrap_neg: bool,
) bool {
    var ibuf: [kernels.chunk_len]i64 = undefined;
    var base: usize = 0;
    while (base < ilen) : (base += kernels.chunk_len) {
        const cnt = @min(kernels.chunk_len, ilen - base);
        kernels.loadChunk(i64, idx_hdr, base, ibuf[0..cnt]);
        if (!gatherSpanDynamic(elem_bytes, has_fill, fill_u64, src_bytes, slen, true, @ptrCast(&ibuf), dst_bytes + base * elem_bytes, 0, cnt, wrap_neg)) {
            return false;
        }
    }
    return true;
}

fn typedGatherFast(
    heap: *Heap,
    pool: ?*morsel_mod.MorselPool,
    src: *const ObjHeader,
    idx: *const ObjHeader,
    slen: usize,
    ilen: usize,
    wrap_neg: bool,
) KError!?Value {
    // A complete forward or backward traversal can share the input.
    // Avoid retaining a large backing array for small selections.
    if (idx.kind == .range_array and ilen == slen and ilen != 0 and
        (src.kind == .dense_array or src.kind == .strided_view))
    {
        const r: *const heap_mod.RangeArray = @fieldParentPtr("header", idx);
        if (r.start == 0 and r.step == 1) return heap.retain(Value.obj(@constCast(src)));
        if (r.start == slen - 1 and r.step == -1) return try array_mod.reverseAxis0(heap, @constCast(src));
    }

    // O(ilen) closed-form gather on `RangeArray` (`(!N)[idx]` -> `start + ii * step`)
    if (src.kind == .range_array) {
        const ra: *const heap_mod.RangeArray = @fieldParentPtr("header", src);
        const out = try array_mod.initDense(heap, .i64, ilen);
        errdefer heap.release(out);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
        var ibuf: [kernels.chunk_len]i64 = undefined;
        var base: usize = 0;
        while (base < ilen) : (base += kernels.chunk_len) {
            const cnt = @min(kernels.chunk_len, ilen - base);
            kernels.loadChunk(i64, idx, base, ibuf[0..cnt]);
            for (ibuf[0..cnt], dst[base .. base + cnt]) |raw_i, *d| {
                if (gatherIndex(raw_i, slen, wrap_neg)) |ii| {
                    const v128 = @as(i128, ra.start) + @as(i128, ii) * @as(i128, ra.step);
                    d.* = std.math.cast(i64, v128) orelse return error.Domain;
                } else {
                    d.* = value_mod.int_null;
                }
            }
        }
        return out;
    }

    // Packed `.bit` gather (OOB fills `false` = `0`, zero Value boxing)
    if (src.dtype == .bit) {
        if (array_mod.contiguousSlice(.bit, src)) |src_words| {
            const out = try array_mod.initDense(heap, .bit, ilen);
            errdefer heap.release(out);
            const dst_words = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.bit);
            var ibuf: [kernels.chunk_len]i64 = undefined;
            var base: usize = 0;
            while (base < ilen) : (base += kernels.chunk_len) {
                const cnt = @min(kernels.chunk_len, ilen - base);
                kernels.loadChunk(i64, idx, base, ibuf[0..cnt]);
                for (ibuf[0..cnt], 0..) |raw_i, j| {
                    const ii = gatherIndex(raw_i, slen, wrap_neg) orelse continue;
                    if (array_mod.bitGet(src_words, ii)) {
                        array_mod.bitSet(dst_words, base + j, true);
                    }
                }
            }
            return out;
        }
        return null;
    }

    const src_bytes = array_mod.contiguousBytes(src) orelse return null;
    const eb: u8 = @intCast(src.dtype.elemBytes());
    const has_fill: bool = switch (src.dtype) {
        .u8, .f16, .bf16, .f32, .sym, .i64, .f64 => true,
        else => false,
    };
    const fill_u64: u64 = switch (src.dtype) {
        .u8 => ' ',
        .f16 => @as(u16, @bitCast(std.math.nan(f16))),
        .bf16 => 0x7fc0,
        .f32 => @as(u32, @bitCast(std.math.nan(f32))),
        .sym => 0,
        .i64 => @bitCast(value_mod.int_null),
        .f64 => @bitCast(value_mod.floatNull()),
        else => 0,
    };

    const out = try array_mod.initDense(heap, src.dtype, ilen);
    errdefer heap.release(out);
    const dst_bytes: [*]u8 = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).rawBytes() + heap_mod.dense_payload_offset;

    const ok: bool = if (array_mod.contiguousSlice(.i32, idx)) |i32_slice|
        gatherDynamicDispatch(pool, eb, has_fill, fill_u64, src_bytes, slen, false, @ptrCast(i32_slice.ptr), ilen, dst_bytes, wrap_neg)
    else if (array_mod.contiguousSlice(.i64, idx)) |i64_slice|
        gatherDynamicDispatch(pool, eb, has_fill, fill_u64, src_bytes, slen, true, @ptrCast(i64_slice.ptr), ilen, dst_bytes, wrap_neg)
    else
        gatherChunkedDynamic(eb, has_fill, fill_u64, src_bytes, slen, idx, ilen, dst_bytes, wrap_neg);

    if (!ok) {
        heap.release(out);
        return null;
    }
    return out;
}

/// 3-arg / 4-arg Amend `@[d; i; f]` / `@[d; i; f; y]` (also backs `a[i]:v` and `a[i]op:v`).
pub fn evalAmend(vm: *Vm, target: Value, idx: Value, func: Value, rhs_opt: ?Value) KError!Value {
    const heap = vm.heap;
    if (isDict(target)) {
        const d: *const DictObj = @fieldParentPtr("header", target.asObj());
        if (!isArray(idx)) {
            const found_existing = (try table_mod.dictFindKey(heap, d, idx)) != null;
            const new_val = if (rhs_opt) |y| blk: {
                if (!found_existing or (func.tag() == .builtin and func.asBuiltin() == .identity)) break :blk heap.retain(y);
                const old = try table_mod.dictLookup(heap, d, idx);
                defer heap.release(old);
                break :blk try vm.callValue(func, &.{ old, y });
            } else blk: {
                const old = try table_mod.dictLookup(heap, d, idx);
                defer heap.release(old);
                break :blk try vm.callValue(func, &.{old});
            };
            defer heap.release(new_val);
            return table_mod.dictSetEntry(heap, d, idx, new_val);
        }
        // Multi-key dict amend
        var cur = heap.retain(target);
        errdefer heap.release(cur);
        const klen = array_mod.arrayLen(idx.asObj());
        for (0..klen) |i| {
            const k = try array_mod.getElement(heap, idx.asObj(), i);
            defer heap.release(k);
            const y_i: ?Value = if (rhs_opt) |y|
                (if (isArray(y)) try array_mod.getElement(heap, y.asObj(), i) else heap.retain(y))
            else
                null;
            defer if (y_i) |yv| heap.release(yv);
            const next = try evalAmend(vm, cur, k, func, y_i);
            heap.release(cur);
            cur = next;
        }
        return cur;
    }

    if (isTable(target)) {
        const t: *const TableObj = @fieldParentPtr("header", target.asObj());
        if (idx.isSym()) {
            const as_dict = try table_mod.tableToDict(heap, t);
            defer heap.release(as_dict);
            const updated = try evalAmend(vm, as_dict, idx, func, rhs_opt);
            defer heap.release(updated);
            return table_mod.dictToTable(heap, @fieldParentPtr("header", updated.asObj()));
        }
        // Row amend: `@[t; row_idx; :; row_dict]`
        if (idx.isInt() and rhs_opt != null and isDict(rhs_opt.?)) {
            const row_dict: *const DictObj = @fieldParentPtr("header", rhs_opt.?.asObj());
            const ncols = array_mod.arrayLen(t.columns.asObj());
            const new_cols = try array_mod.initDense(heap, .val, ncols);
            errdefer heap.release(new_cols);
            const slots = @as(*DenseHeader, @fieldParentPtr("header", new_cols.asObj())).payloadMut(.val);
            @memset(slots, Value.nil());
            for (0..ncols) |c| {
                const col_name = try array_mod.getElement(heap, t.columns.asObj(), c);
                const col = try array_mod.getElement(heap, t.values.asObj(), c);
                defer heap.release(col);
                if (try table_mod.dictFindKey(heap, row_dict, col_name)) |ki| {
                    const rv = try array_mod.getElement(heap, row_dict.values.asObj(), ki);
                    defer heap.release(rv);
                    slots[c] = try evalAmend(vm, col, idx, func, rv);
                } else {
                    slots[c] = heap.retain(col);
                }
            }
            const out_t = try heap.allocTable(t.columns, new_cols);
            heap.release(new_cols);
            return Value.obj(&out_t.header);
        }
    }

    if (!isArray(target)) return error.Type;
    const th = target.asObj();
    const tlen = array_mod.axis0Len(th);

    // Elided index (`nil`): amend every slot of `target` (e.g. `a[1;]:0`)
    if (idx.isNil()) {
        const out = try array_mod.initDense(heap, .val, tlen);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..tlen) |ui| {
            const yk: ?Value = if (rhs_opt) |y|
                (if (isArray(y) and array_mod.axis0Len(y.asObj()) == tlen)
                    try array_mod.getAxis0Item(heap, y.asObj(), ui)
                else
                    heap.retain(y))
            else
                null;
            defer if (yk) |yv| heap.release(yv);
            if (yk) |y| {
                if (func.tag() == .builtin and func.asBuiltin() == .identity) {
                    slots[ui] = heap.retain(y);
                } else {
                    const old = try array_mod.getAxis0Item(heap, th, ui);
                    defer heap.release(old);
                    slots[ui] = try vm.callValue(func, &.{ old, y });
                }
            } else {
                const old = try array_mod.getAxis0Item(heap, th, ui);
                defer heap.release(old);
                slots[ui] = try vm.callValue(func, &.{old});
            }
        }
        return table_mod.tightenList(heap, out);
    }

    if (idx.isInt() or idx.isChar()) {
        const ii: i64 = if (idx.isInt()) idx.asInt() else @intCast(idx.asChar());
        if (ii < 0 or @as(usize, @intCast(ii)) >= tlen) return error.Index;
        const ui: usize = @intCast(ii);
        const new_val = if (rhs_opt) |y| blk: {
            if (func.tag() == .builtin and func.asBuiltin() == .identity) break :blk heap.retain(y);
            const old = try array_mod.getAxis0Item(heap, th, ui);
            defer heap.release(old);
            break :blk try vm.callValue(func, &.{ old, y });
        } else blk: {
            const old = try array_mod.getAxis0Item(heap, th, ui);
            defer heap.release(old);
            break :blk try vm.callValue(func, &.{old});
        };
        defer heap.release(new_val);
        return table_mod.setArrayIndex(heap, target, ui, new_val);
    }

    if (isArray(idx)) {
        const ih = idx.asObj();
        const ilen = array_mod.arrayLen(ih);
        var cur = heap.retain(target);
        errdefer heap.release(cur);
        for (0..ilen) |k| {
            const ik = try array_mod.getElement(heap, ih, k);
            defer heap.release(ik);
            const yk: ?Value = if (rhs_opt) |y|
                (if (isArray(y)) try array_mod.getElement(heap, y.asObj(), k) else heap.retain(y))
            else
                null;
            defer if (yk) |yv| heap.release(yv);
            const next = try evalAmend(vm, cur, ik, func, yk);
            heap.release(cur);
            cur = next;
        }
        return cur;
    }

    return error.Type;
}

pub fn evalIndexAssign(
    vm: *Vm,
    sym_id: u32,
    idx: Value,
    rhs: Value,
    compound_verb: ?VerbKind,
) KError!Value {
    const old = vm.getGlobal(sym_id) orelse return error.Name;
    const func = if (compound_verb) |cv| Value.builtin(cv.toBuiltinId()) else Value.builtin(.identity);
    const updated = try evalAmend(vm, old, idx, func, rhs);
    errdefer vm.heap.release(updated);
    try vm.setGlobal(sym_id, updated);
    return updated;
}

/// Ternary `?`: splice/insert/replace `?[target; pos_or_range; replacement]`.
pub fn evalSplice(vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 3) return error.Arity;
    const heap = vm.heap;
    const target = args[0];
    const pos_val = args[1];
    const repl = args[2];

    if (isTable(target)) {
        if (!isDict(repl)) return error.Type;
        const t: *const TableObj = @fieldParentPtr("header", target.asObj());
        const rd: *const DictObj = @fieldParentPtr("header", repl.asObj());
        const ncols = array_mod.arrayLen(t.columns.asObj());
        const new_cols = try array_mod.initDense(heap, .val, ncols);
        errdefer heap.release(new_cols);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", new_cols.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..ncols) |c| {
            const col_name = try array_mod.getElement(heap, t.columns.asObj(), c);
            const col = try array_mod.getElement(heap, t.values.asObj(), c);
            defer heap.release(col);
            const rv = try table_mod.dictLookup(heap, rd, col_name);
            defer heap.release(rv);
            slots[c] = try evalSplice(vm, &.{ col, pos_val, rv });
        }
        const out_t = try heap.allocTable(t.columns, new_cols);
        heap.release(new_cols);
        return Value.obj(&out_t.header);
    }

    if (!isArray(target)) return error.Type;
    const th = target.asObj();
    const len = array_mod.arrayLen(th);

    var lo: usize = 0;
    var hi: usize = 0;
    if (pos_val.isInt()) {
        const p = pos_val.asInt();
        if (p < 0 or @as(usize, @intCast(p)) > len) return error.Index;
        lo = @intCast(p);
        hi = lo;
    } else if (isArray(pos_val) and array_mod.arrayLen(pos_val.asObj()) == 2) {
        const p0 = try getIntElem(heap, pos_val.asObj(), 0);
        const p1 = try getIntElem(heap, pos_val.asObj(), 1);
        if (p0 < 0 or p1 < p0 or @as(usize, @intCast(p1)) > len) return error.Index;
        lo = @intCast(p0);
        hi = @intCast(p1);
    } else return error.Type;

    const repl_is_seq = isArray(repl) and (th.dtype != .val or repl.asObj().dtype == .val);
    const repl_len: usize = if (repl_is_seq) array_mod.arrayLen(repl.asObj()) else 1;
    const new_len = lo + repl_len + (len - hi);

    const out = try array_mod.initDense(heap, .val, new_len);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    @memset(slots, Value.nil());
    var wi: usize = 0;
    for (0..lo) |i| {
        slots[wi] = try array_mod.getElement(heap, th, i);
        wi += 1;
    }
    if (repl_is_seq) {
        const rh = repl.asObj();
        for (0..repl_len) |i| {
            slots[wi] = try array_mod.getElement(heap, rh, i);
            wi += 1;
        }
    } else {
        slots[wi] = heap.retain(repl);
        wi += 1;
    }
    for (hi..len) |i| {
        slots[wi] = try array_mod.getElement(heap, th, i);
        wi += 1;
    }
    return table_mod.tightenList(heap, out);
}

/// Top-level `@[d; i; f; y]` / `.[d; path; f; y]` dispatcher:
/// handles protected apply (`try`), global symbol amend, dotted namespace amend, and deep amend.
pub fn evalAmendDispatch(vm: *Vm, is_deep: bool, args: []const Value) KError!Value {
    if (args.len != 3 and args.len != 4) return error.Arity;
    const rhs_opt: ?Value = if (args.len == 4) args[3] else null;

    // Protected evaluation (try/trap): `.[f; args; handler]`
    if (is_deep and args.len == 3 and (args[0].tag() == .closure or args[0].tag() == .builtin)) {
        return evalDyad(vm, .dot, args[0], args[1]) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (args[2].tag() == .closure or args[2].tag() == .builtin) {
                const msg = try array_mod.fromSlice(vm.heap, .u8, @errorName(err));
                defer vm.heap.release(msg);
                return vm.callValue(args[2], &.{msg});
            }
            return vm.heap.retain(args[2]);
        };
    }

    // Symbol-target in-place global amend: `.[`a; 1; +; 2]` or `@[`a; 1; +; 2]`
    if (args[0].isSym()) {
        const sym_id = args[0].asSym();
        const cur = vm.getGlobal(sym_id) orelse return error.Name;
        var next_args: [4]Value = undefined;
        next_args[0] = cur;
        for (args[1..], 1..) |a, i| next_args[i] = a;
        const updated = try evalAmendDispatch(vm, is_deep, next_args[0..args.len]);
        errdefer vm.heap.release(updated);
        try vm.setGlobal(sym_id, updated);
        return updated;
    }

    // Namespace symbol-path deep amend: `.[`a`b; (); :; 0 1]`, `a.b[1]*:3`
    if (is_deep and isArray(args[0]) and args[0].asObj().dtype == .sym) {
        const sh = args[0].asObj();
        const n = array_mod.arrayLen(sh);
        if (n >= 1) {
            var syms: [16]u32 = undefined;
            if (n > syms.len) return error.Rank;
            for (0..n) |i| {
                const sv = try array_mod.getElement(vm.heap, sh, i);
                syms[i] = sv.asSym();
            }
            const root_sym = syms[0];
            if (n == 1) {
                var next_args: [4]Value = undefined;
                next_args[0] = Value.sym(root_sym);
                for (args[1..], 1..) |a, i| next_args[i] = a;
                return evalAmendDispatch(vm, true, next_args[0..args.len]);
            }
            var leaf_out: Value = Value.nil();
            errdefer vm.heap.release(leaf_out);
            const cur_root: Value = if (vm.getGlobal(root_sym)) |existing|
                (if (isDict(existing)) vm.heap.retain(existing) else try makeEmptySymDict(vm.heap))
            else
                try makeEmptySymDict(vm.heap);
            defer vm.heap.release(cur_root);
            const new_root = try amendNamespaceDict(vm, cur_root, syms[1..n], args[1], args[2], rhs_opt, &leaf_out);
            defer vm.heap.release(new_root);
            try vm.setGlobal(root_sym, new_root);
            return leaf_out;
        }
    }

    if (!is_deep) {
        return evalAmend(vm, args[0], args[1], args[2], rhs_opt);
    }
    const path = args[1];
    if (isArray(path) and array_mod.arrayLen(path.asObj()) == 0) {
        if (rhs_opt) |r| {
            return vm.callValue(args[2], &.{ args[0], r });
        }
        return vm.callValue(args[2], &.{args[0]});
    }
    if (!isArray(path)) {
        return evalAmend(vm, args[0], path, args[2], rhs_opt);
    }
    const ph = path.asObj();
    const depth = array_mod.arrayLen(ph);
    if (depth == 1) {
        const idx0 = try array_mod.getElement(vm.heap, ph, 0);
        defer vm.heap.release(idx0);
        return evalAmend(vm, args[0], idx0, args[2], rhs_opt);
    }
    return deepAmendStep(vm, args[0], ph, 0, depth, args[2], rhs_opt);
}

fn makeEmptySymDict(heap: *Heap) KError!Value {
    const keys = try array_mod.initDense(heap, .sym, 0);
    defer heap.release(keys);
    const vals = try array_mod.initDense(heap, .val, 0);
    defer heap.release(vals);
    return table_mod.makeDict(heap, keys, vals);
}

fn amendNamespaceDict(
    vm: *Vm,
    dict_val: Value,
    keys: []const u32,
    path: Value,
    func: Value,
    rhs_opt: ?Value,
    leaf_out: *Value,
) KError!Value {
    if (!isDict(dict_val)) return error.Type;
    const d: *const DictObj = @fieldParentPtr("header", dict_val.asObj());
    const key_val = Value.sym(keys[0]);

    if (keys.len == 1) {
        const empty_path = isArray(path) and array_mod.arrayLen(path.asObj()) == 0;
        const new_leaf: Value = if (empty_path and func.tag() == .builtin and func.asBuiltin() == .identity and rhs_opt != null)
            vm.heap.retain(rhs_opt.?)
        else blk: {
            const cur_leaf = try table_mod.dictLookup(vm.heap, d, key_val);
            defer vm.heap.release(cur_leaf);
            if (rhs_opt) |r| {
                break :blk try evalAmendDispatch(vm, true, &.{ cur_leaf, path, func, r });
            } else {
                break :blk try evalAmendDispatch(vm, true, &.{ cur_leaf, path, func });
            }
        };
        defer vm.heap.release(new_leaf);
        leaf_out.* = vm.heap.retain(new_leaf);
        return table_mod.dictSetEntry(vm.heap, d, key_val, new_leaf);
    }

    const child_dict: Value = if (try table_mod.dictFindKey(vm.heap, d, key_val)) |ki| blk: {
        const existing = try array_mod.getElement(vm.heap, d.values.asObj(), ki);
        if (isDict(existing)) break :blk existing;
        vm.heap.release(existing);
        break :blk try makeEmptySymDict(vm.heap);
    } else try makeEmptySymDict(vm.heap);
    defer vm.heap.release(child_dict);

    const new_child = try amendNamespaceDict(vm, child_dict, keys[1..], path, func, rhs_opt, leaf_out);
    defer vm.heap.release(new_child);
    return table_mod.dictSetEntry(vm.heap, d, key_val, new_child);
}

fn deepAmendStep(
    vm: *Vm,
    target: Value,
    path: *const ObjHeader,
    level: usize,
    depth: usize,
    func: Value,
    rhs_opt: ?Value,
) KError!Value {
    const idx = try array_mod.getElement(vm.heap, path, level);
    defer vm.heap.release(idx);
    if (level + 1 == depth) {
        return evalAmend(vm, target, idx, func, rhs_opt);
    }
    if (idx.isNil()) {
        if (!isArray(target)) return error.Type;
        const th = target.asObj();
        const tlen = array_mod.axis0Len(th);
        const out = try array_mod.initDense(vm.heap, .val, tlen);
        errdefer vm.heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..tlen) |k| {
            const child = try array_mod.getAxis0Item(vm.heap, th, k);
            defer vm.heap.release(child);
            const yk: ?Value = if (rhs_opt) |y|
                (if (isArray(y) and array_mod.axis0Len(y.asObj()) == tlen)
                    try array_mod.getAxis0Item(vm.heap, y.asObj(), k)
                else
                    vm.heap.retain(y))
            else
                null;
            defer if (yk) |yv| vm.heap.release(yv);
            slots[k] = try deepAmendStep(vm, child, path, level + 1, depth, func, yk);
        }
        return table_mod.tightenList(vm.heap, out);
    }
    if (isArray(idx)) {
        const ih = idx.asObj();
        const ilen = array_mod.axis0Len(ih);
        var cur = vm.heap.retain(target);
        errdefer vm.heap.release(cur);
        for (0..ilen) |k| {
            const ik = try array_mod.getAxis0Item(vm.heap, ih, k);
            defer vm.heap.release(ik);
            const yk: ?Value = if (rhs_opt) |y|
                (if (isArray(y) and array_mod.axis0Len(y.asObj()) == ilen)
                    try array_mod.getAxis0Item(vm.heap, y.asObj(), k)
                else
                    vm.heap.retain(y))
            else
                null;
            defer if (yk) |yv| vm.heap.release(yv);
            const child = try evalIndex(vm, cur, &.{ik});
            defer vm.heap.release(child);
            const updated_child = try deepAmendStep(vm, child, path, level + 1, depth, func, yk);
            defer vm.heap.release(updated_child);
            const next = try evalAmend(vm, cur, ik, Value.builtin(.identity), updated_child);
            vm.heap.release(cur);
            cur = next;
        }
        return cur;
    }
    const child = try evalIndex(vm, target, &.{idx});
    defer vm.heap.release(child);
    const updated_child = try deepAmendStep(vm, child, path, level + 1, depth, func, rhs_opt);
    defer vm.heap.release(updated_child);
    return evalAmend(vm, target, idx, Value.builtin(.identity), updated_child);
}

/// Pure-Zig zero-dep JSON serializer backing `` `j@x `` / `` `j x `` (dicts, tables -> row-object arrays, vectors, scalars).
pub fn encodeJsonValue(vm: *Vm, val: Value) KError!Value {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(vm.allocator);
    try writeJsonRec(vm, &out, val);
    return array_mod.fromSlice(vm.heap, .u8, out.items);
}

fn writeJsonEscapedStr(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), bytes: []const u8) KError!void {
    try out.ensureUnusedCapacity(allocator, bytes.len + 2);
    out.appendAssumeCapacity('"');
    var start: usize = 0;
    for (bytes, 0..) |b, i| {
        if (b < 0x20 or b == '"' or b == '\\') {
            if (i > start) try render_mod.putBytes(out, allocator, bytes[start..i]);
            switch (b) {
                '"' => try render_mod.putBytes(out, allocator, "\\\""),
                '\\' => try render_mod.putBytes(out, allocator, "\\\\"),
                '\n' => try render_mod.putBytes(out, allocator, "\\n"),
                '\r' => try render_mod.putBytes(out, allocator, "\\r"),
                '\t' => try render_mod.putBytes(out, allocator, "\\t"),
                else => {
                    var buf: [6]u8 = undefined;
                    const s = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{b}) catch unreachable;
                    try render_mod.putBytes(out, allocator, s);
                },
            }
            start = i + 1;
        }
    }
    if (start < bytes.len) try render_mod.putBytes(out, allocator, bytes[start..]);
    try render_mod.putByte(out, allocator, '"');
}

inline fn writeJsonInt(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), v: i64) KError!void {
    if (v == value_mod.int_null) {
        try render_mod.putBytes(out, alloc, "null");
    } else {
        try render_mod.putDecimal(out, alloc, v);
    }
}

noinline fn writeJsonFloat(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), f: f64) KError!void {
    if (!std.math.isFinite(f)) {
        try render_mod.putBytes(out, alloc, "null");
    } else {
        var buf: [64]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable;
        try render_mod.putBytes(out, alloc, s);
    }
}

fn writeJsonDenseCell(vm: *Vm, out: *std.ArrayListUnmanaged(u8), col: *const DenseHeader, idx: usize) KError!void {
    const alloc = vm.allocator;
    switch (col.header.dtype) {
        .bit => try render_mod.putBytes(out, alloc, if (array_mod.bitGet(col.payloadConst(.bit), idx)) "true" else "false"),
        .i8 => try writeJsonInt(alloc, out, col.payloadConst(.i8)[idx]),
        .i16 => try writeJsonInt(alloc, out, col.payloadConst(.i16)[idx]),
        .i32 => try writeJsonInt(alloc, out, col.payloadConst(.i32)[idx]),
        .i64 => try writeJsonInt(alloc, out, col.payloadConst(.i64)[idx]),
        .f32 => try writeJsonFloat(alloc, out, col.payloadConst(.f32)[idx]),
        .f64 => try writeJsonFloat(alloc, out, col.payloadConst(.f64)[idx]),
        .sym => try writeJsonEscapedStr(alloc, out, vm.symbols.nameOf(col.payloadConst(.sym)[idx])),
        else => {
            const cell = try array_mod.getDenseElement(vm.heap, col, idx);
            defer vm.heap.release(cell);
            try writeJsonRec(vm, out, cell);
        },
    }
}

noinline fn writeJsonRec(vm: *Vm, out: *std.ArrayListUnmanaged(u8), val: Value) KError!void {
    const alloc = vm.allocator;
    const heap = vm.heap;
    switch (val.tag()) {
        .nil => try render_mod.putBytes(out, alloc, "null"),
        .bool => try render_mod.putBytes(out, alloc, if (val.asBool()) "true" else "false"),
        .char => try writeJsonEscapedStr(alloc, out, &.{val.asChar()}),
        .sym => try writeJsonEscapedStr(alloc, out, vm.symbols.nameOf(val.asSym())),
        .int => try writeJsonInt(alloc, out, val.asInt()),
        .float, .float32 => try writeJsonFloat(alloc, out, val.asFloat()),
        .obj => {
            const hdr = val.asObj();
            if (hdr.kind == .dict) {
                const d: *const DictObj = @fieldParentPtr("header", hdr);
                if (isTable(d.keys)) return error.Type;
                const kh = d.keys.asObj();
                const vh = d.values.asObj();
                const n = array_mod.arrayLen(kh);
                try render_mod.putByte(out, alloc, '{');
                for (0..n) |i| {
                    if (i > 0) try render_mod.putByte(out, alloc, ',');
                    const k = try array_mod.getElement(heap, kh, i);
                    defer heap.release(k);
                    if (k.isSym()) {
                        try writeJsonEscapedStr(alloc, out, vm.symbols.nameOf(k.asSym()));
                    } else if (isArray(k) and k.asObj().dtype == .u8) {
                        const kd = try array_mod.ensureDense(heap, @constCast(k.asObj()));
                        defer heap.releaseHeader(&kd.header);
                        try writeJsonEscapedStr(alloc, out, kd.payloadConst(.u8));
                    } else {
                        const ks = try render_mod.formatValue(alloc, heap, vm.symbols, k);
                        defer alloc.free(ks);
                        try writeJsonEscapedStr(alloc, out, ks);
                    }
                    try render_mod.putByte(out, alloc, ':');
                    const v = try array_mod.getElement(heap, vh, i);
                    defer heap.release(v);
                    try writeJsonRec(vm, out, v);
                }
                try render_mod.putByte(out, alloc, '}');
                return;
            }
            if (hdr.kind == .table) {
                const t: *const TableObj = @fieldParentPtr("header", hdr);
                const ncols = array_mod.arrayLen(t.columns.asObj());
                const nrows = table_mod.tableRowCount(t);
                try render_mod.putByte(out, alloc, '[');
                if (nrows == 0 or ncols == 0) {
                    if (ncols == 0) {
                        for (0..nrows) |r| {
                            if (r > 0) try render_mod.putByte(out, alloc, ',');
                            try render_mod.putBytes(out, alloc, "{}");
                        }
                    }
                    try render_mod.putByte(out, alloc, ']');
                    return;
                }

                // Pre-encode `"{\"col0\":"`, `",\"col1\":"`, ... once, and hoist dense columns outside the row loop!
                const Span = struct { off: usize, len: usize };
                var prefix_buf: std.ArrayListUnmanaged(u8) = .empty;
                defer prefix_buf.deinit(alloc);
                const spans = try alloc.alloc(Span, ncols);
                defer alloc.free(spans);
                const cols = try alloc.alloc(*ObjHeader, ncols);
                var loaded_cols: usize = 0;
                defer {
                    for (cols[0..loaded_cols]) |ch| heap.releaseHeader(ch);
                    alloc.free(cols);
                }

                for (0..ncols) |c| {
                    const start = prefix_buf.items.len;
                    try prefix_buf.append(alloc, if (c == 0) '{' else ',');
                    const cname = try array_mod.getElement(heap, t.columns.asObj(), c);
                    try writeJsonEscapedStr(alloc, &prefix_buf, vm.symbols.nameOf(cname.asSym()));
                    try prefix_buf.append(alloc, ':');
                    spans[c] = .{ .off = start, .len = prefix_buf.items.len - start };

                    const col = try array_mod.getElement(heap, t.values.asObj(), c);
                    defer heap.release(col);
                    const ch = @constCast(col.asObj());
                    if (ch.kind == .string_array) {
                        heap.retainHeader(ch);
                        cols[c] = ch;
                    } else {
                        const cd = try array_mod.ensureDense(heap, ch);
                        cols[c] = &cd.header;
                    }
                    loaded_cols += 1;
                }

                try out.ensureUnusedCapacity(alloc, nrows * (prefix_buf.items.len + ncols * 8 + 2));
                const pbytes = prefix_buf.items;
                for (0..nrows) |r| {
                    if (r > 0) try render_mod.putByte(out, alloc, ',');
                    for (0..ncols) |c| {
                        const sp = spans[c];
                        try render_mod.putBytes(out, alloc, pbytes[sp.off .. sp.off + sp.len]);
                        const ch = cols[c];
                        if (ch.kind == .string_array) {
                            const sa: *const heap_mod.StringArray = @fieldParentPtr("header", ch);
                            try writeJsonEscapedStr(alloc, out, sa.sliceAt(r));
                        } else {
                            try writeJsonDenseCell(vm, out, @fieldParentPtr("header", ch), r);
                        }
                    }
                    try render_mod.putByte(out, alloc, '}');
                }
                try render_mod.putByte(out, alloc, ']');
                return;
            }
            if (hdr.kind == .string_array) {
                const sa: *const heap_mod.StringArray = @fieldParentPtr("header", hdr);
                try render_mod.putByte(out, alloc, '[');
                for (0..sa.len) |i| {
                    if (i > 0) try render_mod.putByte(out, alloc, ',');
                    try writeJsonEscapedStr(alloc, out, sa.sliceAt(i));
                }
                try render_mod.putByte(out, alloc, ']');
                return;
            }
            if (hdr.dtype == .u8 and hdr.rank == 1) {
                const dense = try array_mod.ensureDense(heap, @constCast(hdr));
                defer heap.releaseHeader(&dense.header);
                try writeJsonEscapedStr(alloc, out, dense.payloadConst(.u8));
                return;
            }
            if (hdr.rank == 1 and hdr.dtype != .val) {
                const dense = try array_mod.ensureDense(heap, @constCast(hdr));
                defer heap.releaseHeader(&dense.header);
                try render_mod.putByte(out, alloc, '[');
                for (0..dense.len) |i| {
                    if (i > 0) try out.append(alloc, ',');
                    try writeJsonDenseCell(vm, out, dense, i);
                }
                try render_mod.putByte(out, alloc, ']');
                return;
            }
            const n = array_mod.axis0Len(hdr);
            try render_mod.putByte(out, alloc, '[');
            for (0..n) |i| {
                if (i > 0) try render_mod.putByte(out, alloc, ',');
                const elem = try array_mod.getAxis0Item(heap, hdr, i);
                defer heap.release(elem);
                try writeJsonRec(vm, out, elem);
            }
            try render_mod.putByte(out, alloc, ']');
        },
        else => try render_mod.putBytes(out, alloc, "null"),
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn checkedRange(heap: *Heap, start: i128, step: i128, len: usize) KError!?Value {
    const s = std.math.cast(i64, start) orelse return null;
    const d = std.math.cast(i64, step) orelse return null;
    if (len > 1 and std.math.cast(i64, start + @as(i128, len - 1) * step) == null) return null;
    return try array_mod.initRange(heap, s, d, len);
}

fn tryRangeScalarOp(
    heap: *Heap,
    op: kernels.BinaryOp,
    r: *const heap_mod.RangeArray,
    sc: i64,
    sc_on_left: bool,
) KError!?Value {
    if (sc == value_mod.int_null or r.hasIntNull()) return null;
    const s: i128 = r.start;
    const d: i128 = r.step;
    return switch (op) {
        .add => checkedRange(heap, s + sc, d, r.len),
        .sub => if (sc_on_left) checkedRange(heap, sc - s, -d, r.len) else checkedRange(heap, s - sc, d, r.len),
        .mul => checkedRange(heap, s * sc, d * sc, r.len),
        else => null,
    };
}

fn getIntElem(heap: *Heap, hdr: *const ObjHeader, idx: usize) KError!i64 {
    const e = try array_mod.getElement(heap, hdr, idx);
    defer heap.release(e);
    if (!e.isInt()) return error.Type;
    return e.asInt();
}

fn slice1D(heap: *Heap, hdr: *const ObjHeader, start: usize, end: usize) KError!Value {
    const count = end - start;
    if (count == 0) return emptyLike(heap, hdr);
    return array_mod.sliceAxis0(heap, @constCast(hdr), start, count, 1);
}

fn writeElem(heap: *Heap, dense: *DenseHeader, idx: usize, elem: Value) KError!void {
    switch (dense.header.dtype) {
        .bit => array_mod.bitSet(dense.payloadMut(.bit), idx, elem.asBool()),
        .u8 => dense.payloadMut(.u8)[idx] = elem.asChar(),
        .i8 => dense.payloadMut(.i8)[idx] = @intCast(elem.asInt()),
        .i16 => dense.payloadMut(.i16)[idx] = @intCast(elem.asInt()),
        .i32 => dense.payloadMut(.i32)[idx] = @intCast(elem.asInt()),
        .i64 => dense.payloadMut(.i64)[idx] = elem.asInt(),
        .f16 => dense.payloadMut(.f16)[idx] = @floatCast(elem.asFloat()),
        .bf16 => dense.payloadMut(.bf16)[idx] = heap_mod.f32ToBf16(@floatCast(elem.asFloat())),
        .f32 => dense.payloadMut(.f32)[idx] = @floatCast(elem.asFloat()),
        .f64 => dense.payloadMut(.f64)[idx] = elem.asFloat(),
        .sym => dense.payloadMut(.sym)[idx] = elem.asSym(),
        .val => {
            const slot = &dense.payloadMut(.val)[idx];
            slot.* = heap.retain(elem);
        },
    }
}

fn isNumericScalar(v: Value) bool {
    return switch (v.tag()) {
        .bool, .int, .float, .float32 => true,
        else => false,
    };
}

fn scalarToI64(v: Value) KError!i64 {
    return switch (v.tag()) {
        .int => v.asInt(),
        .bool => @intFromBool(v.asBool()),
        .char => @as(i64, @as(i8, @bitCast(v.asChar()))),
        else => error.Type,
    };
}

fn scalarToF64(v: Value) KError!f64 {
    return switch (v.tag()) {
        .float, .float32 => v.asFloat(),
        .int => if (v.asInt() == value_mod.int_null) value_mod.floatNull() else @floatFromInt(v.asInt()),
        .bool => if (v.asBool()) 1.0 else 0.0,
        .char => @floatFromInt(@as(i8, @bitCast(v.asChar()))),
        else => error.Type,
    };
}

fn canonicalValueKey(v: Value) ?u64 {
    return switch (v.tag()) {
        .int => @as(u64, @bitCast(v.asInt())) ^ 0x9e37_79b9_7f4a_7c15,
        .float, .float32 => blk: {
            const f = v.asFloat();
            const bits: u64 = if (std.math.isNan(f)) value_mod.float_null_bits else if (f == 0.0) 0 else @bitCast(f);
            break :blk bits ^ 0x517c_c1b7_2722_0a95;
        },
        .bool, .char, .sym, .nil => v.raw,
        else => null,
    };
}

noinline fn liftMonadDictTable(vm: *Vm, verb: VerbKind, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (isDict(rhs)) {
        const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        const nv = try evalMonad(vm, verb, d.values);
        defer heap.release(nv);
        return table_mod.makeDict(heap, d.keys, nv);
    }
    const t: *const TableObj = @fieldParentPtr("header", rhs.asObj());
    const Ctx = struct { vm: *Vm, verb: VerbKind };
    return table_mod.mapTableColumns(heap, t, Ctx{ .vm = vm, .verb = verb }, struct {
        fn f(c: Ctx, col: Value) KError!Value {
            return evalMonad(c.vm, c.verb, col);
        }
    }.f);
}

// Key union in left-to-right order. Apply the operation only to shared keys.
pub fn pairDicts(vm: *Vm, da: *const DictObj, db: *const DictObj, op: union(enum) { verb: VerbKind, each: Value }) KError!Value {
    const heap = vm.heap;
    if (isTable(da.keys) or isTable(db.keys)) return error.Type;
    const alen = array_mod.axis0Len(da.keys.asObj());
    const blen = array_mod.axis0Len(db.keys.asObj());
    const same = try deepMatch(heap, da.keys, db.keys);
    var keys: std.ArrayListUnmanaged(Value) = .empty;
    defer {
        for (keys.items) |key| heap.release(key);
        keys.deinit(heap.backing);
    }
    var vals: std.ArrayListUnmanaged(Value) = .empty;
    defer {
        for (vals.items) |v| heap.release(v);
        vals.deinit(heap.backing);
    }
    const capacity = if (same) alen else alen + blen;
    try keys.ensureTotalCapacity(heap.backing, capacity);
    try vals.ensureTotalCapacity(heap.backing, capacity);
    for (0..alen) |i| {
        const key = try array_mod.getAxis0Item(heap, da.keys.asObj(), i);
        keys.appendAssumeCapacity(key);
        const a = try array_mod.getAxis0Item(heap, da.values.asObj(), i);
        defer heap.release(a);
        const idx: ?usize = if (same) i else try table_mod.dictFindKey(heap, db, key);
        const mapped = if (idx) |bi| blk: {
            const b = try array_mod.getAxis0Item(heap, db.values.asObj(), bi);
            defer heap.release(b);
            break :blk switch (op) {
                .verb => |verb| try evalDyad(vm, verb, a, b),
                .each => |base| try vm.callValue(base, &.{ a, b }),
            };
        } else heap.retain(a);
        vals.appendAssumeCapacity(mapped);
    }
    if (!same) for (0..blen) |i| {
        const key = try array_mod.getAxis0Item(heap, db.keys.asObj(), i);
        defer heap.release(key);
        if (try table_mod.dictFindKey(heap, da, key) == null) {
            keys.appendAssumeCapacity(heap.retain(key));
            vals.appendAssumeCapacity(try array_mod.getAxis0Item(heap, db.values.asObj(), i));
        }
    };
    const k = if (same) heap.retain(da.keys) else try tightenedItems(heap, keys.items);
    defer heap.release(k);
    const v = try tightenedItems(heap, vals.items);
    defer heap.release(v);
    return table_mod.makeDict(heap, k, v);
}

fn tightenedItems(heap: *Heap, items: []const Value) KError!Value {
    const out = try table_mod.ValListBuilder.init(heap, items.len);
    errdefer out.deinit();
    for (items, out.slots) |item, *slot| slot.* = heap.retain(item);
    return out.finishTighten();
}

noinline fn liftDyadDictTable(vm: *Vm, verb: VerbKind, lhs: Value, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (isTable(lhs) and isTable(rhs)) {
        const da = try table_mod.tableToDict(heap, @fieldParentPtr("header", lhs.asObj()));
        defer heap.release(da);
        const db = try table_mod.tableToDict(heap, @fieldParentPtr("header", rhs.asObj()));
        defer heap.release(db);
        const res = try liftDyadDictTable(vm, verb, da, db);
        defer heap.release(res);
        return table_mod.dictToTable(heap, @fieldParentPtr("header", res.asObj()));
    }
    if (isTable(lhs)) {
        const t: *const TableObj = @fieldParentPtr("header", lhs.asObj());
        const Ctx = struct { vm: *Vm, verb: VerbKind, rhs: Value };
        return table_mod.mapTableColumns(heap, t, Ctx{ .vm = vm, .verb = verb, .rhs = rhs }, struct {
            fn f(c: Ctx, col: Value) KError!Value {
                return evalDyad(c.vm, c.verb, col, c.rhs);
            }
        }.f);
    }
    if (isTable(rhs)) {
        const t: *const TableObj = @fieldParentPtr("header", rhs.asObj());
        const Ctx = struct { vm: *Vm, verb: VerbKind, lhs: Value };
        return table_mod.mapTableColumns(heap, t, Ctx{ .vm = vm, .verb = verb, .lhs = lhs }, struct {
            fn f(c: Ctx, col: Value) KError!Value {
                return evalDyad(c.vm, c.verb, c.lhs, col);
            }
        }.f);
    }
    if (isDict(lhs) and isDict(rhs)) {
        const da: *const DictObj = @fieldParentPtr("header", lhs.asObj());
        const db: *const DictObj = @fieldParentPtr("header", rhs.asObj());
        if (try deepMatch(heap, da.keys, db.keys)) {
            const nv = try evalDyad(vm, verb, da.values, db.values);
            defer heap.release(nv);
            return table_mod.makeDict(heap, da.keys, nv);
        }
        return pairDicts(vm, da, db, .{ .verb = verb });
    }
    if (isDict(lhs)) {
        const d: *const DictObj = @fieldParentPtr("header", lhs.asObj());
        const nv = try evalDyad(vm, verb, d.values, rhs);
        defer heap.release(nv);
        return table_mod.makeDict(heap, d.keys, nv);
    }
    const d: *const DictObj = @fieldParentPtr("header", rhs.asObj());
    const nv = try evalDyad(vm, verb, lhs, d.values);
    defer heap.release(nv);
    return table_mod.makeDict(heap, d.keys, nv);
}

fn compareTableRows(vm: *Vm, cols: []const Value, r1: usize, r2: usize) std.math.Order {
    const heap = vm.heap;
    for (cols) |col| {
        const a = array_mod.getAxis0Item(heap, col.asObj(), r1) catch return .eq;
        defer heap.release(a);
        const b = array_mod.getAxis0Item(heap, col.asObj(), r2) catch return .eq;
        defer heap.release(b);
        const ord = compareValuesLex(vm, a, b);
        if (ord != .eq) return ord;
    }
    return .eq;
}

noinline fn gradeTable(vm: *Vm, t: *const TableObj, ascending: bool) KError!Value {
    const heap = vm.heap;
    const ncols = array_mod.arrayLen(t.columns.asObj());
    const nrows = table_mod.tableRowCount(t);
    if (ncols == 0 or nrows == 0) return array_mod.initDense(heap, .i32, 0);
    const vals_d: *const DenseHeader = @fieldParentPtr("header", t.values.asObj());
    const cols = vals_d.payloadConst(.val);
    if (ncols == 1) return monadGrade(vm, cols[0], ascending);

    const out = try array_mod.initDense(heap, .i32, nrows);
    errdefer heap.release(out);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i32);
    for (dst, 0..) |*slot, i| slot.* = @intCast(i);
    const Ctx = struct { vm: *Vm, cols: []const Value };
    const ctx = Ctx{ .vm = vm, .cols = cols };
    try mergeSortIndicesBy(heap, dst, ascending, @ptrCast(&ctx), struct {
        fn cmp(raw: *const anyopaque, a: usize, b: usize) std.math.Order {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            return compareTableRows(c.vm, c.cols, a, b);
        }
    }.cmp);
    return out;
}

fn binaryToVerb(op: kernels.BinaryOp) VerbKind {
    return switch (op) {
        .add => .plus,
        .sub => .minus,
        .mul => .star,
        .div => .percent,
        .min => .amp,
        .max => .pipe,
    };
}

fn compareToVerb(op: kernels.CompareOp) VerbKind {
    return switch (op) {
        .less => .lt,
        .more => .gt,
        .equal => .eq,
    };
}

test "string gather preserves empty strings and wrapping across chunks" {
    var heap = Heap.init(std.testing.allocator, 0);
    defer heap.deinit();
    const strings = try heap.allocStringArray(3, 3);
    defer heap.releaseHeader(&strings.header);
    @memcpy(strings.offsets, &[_]u32{ 0, 1, 1, 3 });
    @memcpy(strings.bytes, "abc");
    const n = kernels.chunk_len + 1;
    inline for (.{ DType.i32, DType.i64 }) |dt| {
        const idx = try heap.allocDense(dt, n, null);
        defer heap.releaseHeader(&idx.header);
        const rows = idx.payloadMut(dt);
        @memset(rows, 1);
        rows[0] = 0;
        rows[n - 1] = -1;
        try std.testing.expect(try gatherStringArrayFast(&heap, strings, &idx.header, n, false) == null);
        const out = (try gatherStringArrayFast(&heap, strings, &idx.header, n, true)).?;
        defer heap.release(out);
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", out.asObj());
        try std.testing.expectEqualStrings("a", sa.sliceAt(0));
        try std.testing.expectEqualStrings("", sa.sliceAt(n - 2));
        try std.testing.expectEqualStrings("bc", sa.sliceAt(n - 1));
    }
    try std.testing.expect(gatherIndex(value_mod.int_null, 3, true) == null);
    try std.testing.expect(gatherIndex(-4, 3, true) == null);
}

test "direct aggregation preserves first positions across ranges and absent slots" {
    const unseen = std.math.maxInt(u32);
    var keys: [513]i32 = undefined;
    var values: [513]f64 = undefined;
    for ([_]usize{ 1, 64, 65, 257 }) |span| {
        for ([_]usize{ 1, 2 }) |stride| {
            var first: [257]u32 = @splat(unseen);
            var sums: [257]f64 = @splat(0);
            var counts: [257]u32 = @splat(0);
            for (&keys, &values, 0..) |*k, *v, i| {
                const off = (i * 37 * stride) % span;
                k.* = @as(i32, @intCast(off)) - 13;
                v.* = @as(f64, @floatFromInt(i)) - 0.5;
                first[off] = @min(first[off], @as(u32, @intCast(i)));
                sums[off] += v.*;
                counts[off] += 1;
            }
            inline for (.{ u32, f64 }) |Acc| {
                var wf: [257]u32 = @splat(unseen);
                var wa: [257]Acc = @splat(0);
                for ([_]usize{ 0, 259 }, [_]usize{ 259, 513 }) |start, end|
                    groupDirectRange(Acc, i32, &keys, if (Acc == u32) &.{} else &values, -13, span, start, end, &wa, &wf);
                try std.testing.expectEqualSlices(u32, &first, &wf);
                try std.testing.expectEqualSlices(Acc, if (Acc == u32) &counts else &sums, &wa);
            }
        }
    }
}
