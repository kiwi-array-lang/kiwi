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
        .caret => monadIsNull(heap, rhs),
        .hash => monadCount(heap, rhs),
        .underscore => monadFloorLower(vm, rhs),
        .dollar => monadString(vm, rhs),
        .question => monadUnique(heap, rhs),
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
        if (comptime heap_mod.is_gpu_host) {
            if (cd.header.flags.gpu_dirty) {
                if (heap_mod.gpu_sync_fn) |f| f(cd);
            }
        }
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
    if (!isArray(rhs)) return table_mod.enlistScalar(heap, rhs);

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
        if (array_mod.axis0Len(hdr) == 0) return table_mod.nullForDType(heap, hdr.dtype);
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
        return indexArrayByArray(heap, d.keys.asObj(), idxs.asObj());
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
        return indexArrayByArray(heap, d.keys.asObj(), order.asObj());
    }
    if (isTable(rhs)) {
        return gradeTable(vm, @fieldParentPtr("header", rhs.asObj()), ascending);
    }
    if (!isArray(rhs)) return error.Type;
    const hdr = rhs.asObj();
    if (hdr.rank == 1 and hdr.dtype != .val and hdr.dtype != .bit) {
        return kernels.gradeVectorWithPool(heap, vm.pool, hdr, ascending);
    }
    // Fallback grade for `.bit`, `.val`, and rank >= 2 arrays (lexicographic row grade, e.g. `<+p` in Schulze method)
    const len = array_mod.axis0Len(hdr);
    const out = try array_mod.initDense(heap, .i32, len);
    errdefer heap.release(out);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i32);
    for (dst, 0..) |*slot, i| slot.* = @intCast(i);
    if (hdr.rank == 1 and hdr.dtype == .bit) {
        var idx: usize = 0;
        const target = !ascending;
        for (0..len) |i| {
            const b = (try array_mod.getElement(heap, hdr, i)).asBool();
            if (b == target) {
                dst[idx] = @intCast(i);
                idx += 1;
            }
        }
        for (0..len) |i| {
            const b = (try array_mod.getElement(heap, hdr, i)).asBool();
            if (b != target) {
                dst[idx] = @intCast(i);
                idx += 1;
            }
        }
        return out;
    }
    // Lexicographic grade for `.val` lists and rank >= 2 matrices (e.g. `<+p` in Schulze method)
    if (hdr.dtype == .val) {
        const dense = try array_mod.ensureDense(heap, @constCast(hdr));
        defer heap.releaseHeader(&dense.header);
        const items = dense.payloadConst(.val);
        try mergeSortValueIndices(heap, items, dst, ascending);
        return out;
    }
    if (hdr.rank >= 2) {
        var rows_list = try table_mod.ValListBuilder.init(heap, len);
        defer rows_list.deinit();
        for (0..len) |r| rows_list.slots[r] = try array_mod.getAxis0Item(heap, hdr, r);
        try mergeSortValueIndices(heap, rows_list.slots, dst, ascending);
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

fn mergeSortValueIndices(heap: *Heap, items: []const Value, dst: []i32, ascending: bool) KError!void {
    const Ctx = struct { heap: *Heap, items: []const Value };
    const ctx = Ctx{ .heap = heap, .items = items };
    return mergeSortIndicesBy(heap, dst, ascending, @ptrCast(&ctx), struct {
        fn cmp(raw: *const anyopaque, a: usize, b: usize) std.math.Order {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            return compareValuesLex(c.heap, c.items[a], c.items[b]);
        }
    }.cmp);
}

fn compareValuesLex(heap: *Heap, a: Value, b: Value) std.math.Order {
    if (a.raw == b.raw) return .eq;
    if (a.isInt() and b.isInt()) return std.math.order(a.asInt(), b.asInt());
    if (a.isFloat() and b.isFloat()) return std.math.order(a.asFloat(), b.asFloat());
    if (a.isInt() and b.isFloat()) return std.math.order(@as(f64, @floatFromInt(a.asInt())), b.asFloat());
    if (a.isFloat() and b.isInt()) return std.math.order(a.asFloat(), @as(f64, @floatFromInt(b.asInt())));
    if (a.isChar() and b.isChar()) return std.math.order(a.asChar(), b.asChar());
    if (a.isBool() and b.isBool()) return std.math.order(@intFromBool(a.asBool()), @intFromBool(b.asBool()));
    if (a.isSym() and b.isSym()) return std.math.order(a.asSym(), b.asSym());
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
            const ord = compareValuesLex(heap, ea, eb);
            if (ord != .eq) return ord;
        }
        return std.math.order(alen, blen);
    }
    return std.math.order(@intFromEnum(a.tag()), @intFromEnum(b.tag()));
}

/// O(N) hash / 256-LUT `=x` (group): returns Dict mapping unique elements -> `i32` index vectors,
/// or on non-negative integer scalar `n`, returns `n x n` unit/identity matrix.
fn monadGroup(heap: *Heap, rhs: Value) KError!Value {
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
            slots[i] = try indexArrayByArray(heap, d.keys.asObj(), idxs.asObj());
        }
        const out = try heap.allocDict(gd.keys, new_vals);
        heap.release(new_vals);
        return Value.obj(&out.header);
    }
    if (!isArray(rhs)) return error.Type;
    const hdr = rhs.asObj();
    const len = array_mod.axis0Len(hdr);

    // Fast 2-pass direct-indexed counting group for 1D 8-bit (`i8`/`u8`) and small-range (`<= 4096`) `i32`/`sym`/`i64`
    if (len > 0 and hdr.rank == 1) {
        if (try groupDirectFast(heap, hdr)) |dict_val| return dict_val;
        switch (hdr.dtype) {
            .i16, .i32, .i64, .f32, .f64, .sym => return groupHashNumeric(heap, hdr),
            else => {},
        }
    }
    if (hdr.kind == .string_array) {
        return monadGroupStringArray(heap, @fieldParentPtr("header", hdr));
    }
    return monadGroupGeneric(heap, hdr, len);
}

noinline fn monadGroupStringArray(heap: *Heap, sa: *const heap_mod.StringArray) KError!Value {
    if (sa.len == 0) {
        const ek = try heap.allocStringArray(0, 0);
        defer heap.releaseHeader(&ek.header);
        const ev = try array_mod.initDense(heap, .val, 0);
        defer heap.release(ev);
        return table_mod.makeDict(heap, Value.obj(&ek.header), ev);
    }
    var scratch_state = std.heap.ArenaAllocator.init(heap.backing);
    defer scratch_state.deinit();
    const scratch = scratch_state.allocator();

    var uniq_rows: std.ArrayListUnmanaged(usize) = .empty;
    var uniq_bytes: usize = 0;
    var buckets: std.ArrayListUnmanaged(std.ArrayListUnmanaged(i32)) = .empty;
    var str_map: std.StringHashMapUnmanaged(usize) = .empty;
    var prev_s: []const u8 = &.{};
    var have_prev = false;
    var prev_bidx: usize = 0;

    for (0..sa.len) |i| {
        const s = sa.sliceAt(i);
        if (have_prev and std.mem.eql(u8, s, prev_s)) {
            try buckets.items[prev_bidx].append(scratch, @intCast(i));
            continue;
        }
        const gop = try str_map.getOrPut(scratch, s);
        if (!gop.found_existing) {
            const bidx = uniq_rows.items.len;
            try uniq_rows.append(scratch, i);
            uniq_bytes += s.len;
            try buckets.append(scratch, .empty);
            gop.value_ptr.* = bidx;
            prev_bidx = bidx;
        } else {
            prev_bidx = gop.value_ptr.*;
        }
        prev_s = s;
        have_prev = true;
        try buckets.items[prev_bidx].append(scratch, @intCast(i));
    }

    const n_unique = uniq_rows.items.len;
    const keys_sa = try heap.allocStringArray(n_unique, uniq_bytes);
    errdefer heap.releaseHeader(&keys_sa.header);
    var bpos: usize = 0;
    keys_sa.offsets[0] = 0;
    for (uniq_rows.items, 0..) |ri, ui| {
        const s = sa.sliceAt(ri);
        if (s.len > 0) {
            @memcpy(keys_sa.bytes[bpos .. bpos + s.len], s);
            bpos += s.len;
        }
        keys_sa.offsets[ui + 1] = @intCast(bpos);
    }

    const vals_val = try array_mod.initDense(heap, .val, n_unique);
    errdefer heap.release(vals_val);
    const vd: *DenseHeader = @fieldParentPtr("header", vals_val.asObj());
    const vslots = vd.payloadMut(.val);
    @memset(vslots, Value.nil());
    for (buckets.items, 0..) |b, ui| {
        vslots[ui] = try array_mod.fromSlice(heap, .i32, b.items);
    }
    const d = try heap.allocDict(Value.obj(&keys_sa.header), vals_val);
    heap.releaseHeader(&keys_sa.header);
    heap.release(vals_val);
    return Value.obj(&d.header);
}

noinline fn monadGroupGeneric(heap: *Heap, hdr: *const ObjHeader, len: usize) KError!Value {
    // O(N) counting path using canonical scalar key (arena scratch eliminates duplicated defer edges)
    var scratch_state = std.heap.ArenaAllocator.init(heap.backing);
    defer scratch_state.deinit();
    const scratch = scratch_state.allocator();

    var keys_list: std.ArrayListUnmanaged(Value) = .empty;
    defer for (keys_list.items) |k| heap.release(k);
    var buckets: std.ArrayListUnmanaged(std.ArrayListUnmanaged(i32)) = .empty;
    var map: std.AutoHashMapUnmanaged(u64, usize) = .empty;
    var str_map: std.StringHashMapUnmanaged(usize) = .empty;

    var prev_str_raw: u64 = 0;
    var prev_str_bidx: usize = 0;

    for (0..len) |i| {
        const elem = try array_mod.getAxis0Item(heap, hdr, i);
        errdefer heap.release(elem);
        if (canonicalValueKey(elem)) |key_hash| {
            const gop = try map.getOrPut(scratch, key_hash);
            if (!gop.found_existing) {
                const bidx = keys_list.items.len;
                try keys_list.append(scratch, elem);
                try buckets.append(scratch, .empty);
                gop.value_ptr.* = bidx;
                try buckets.items[bidx].append(scratch, @intCast(i));
            } else {
                heap.release(elem);
                try buckets.items[gop.value_ptr.*].append(scratch, @intCast(i));
            }
        } else if (isArray(elem) and elem.asObj().dtype == .u8 and elem.asObj().kind == .dense_array) {
            if (elem.raw == prev_str_raw) {
                heap.release(elem);
                try buckets.items[prev_str_bidx].append(scratch, @intCast(i));
            } else {
                const bytes = @as(*const DenseHeader, @fieldParentPtr("header", elem.asObj())).payloadConst(.u8);
                const gop = try str_map.getOrPut(scratch, bytes);
                if (!gop.found_existing) {
                    const bidx = keys_list.items.len;
                    try keys_list.append(scratch, elem);
                    try buckets.append(scratch, .empty);
                    gop.value_ptr.* = bidx;
                    prev_str_raw = elem.raw;
                    prev_str_bidx = bidx;
                    try buckets.items[bidx].append(scratch, @intCast(i));
                } else {
                    prev_str_raw = elem.raw;
                    prev_str_bidx = gop.value_ptr.*;
                    heap.release(elem);
                    try buckets.items[prev_str_bidx].append(scratch, @intCast(i));
                }
            }
        } else {
            var found_idx: ?usize = null;
            for (keys_list.items, 0..) |prev, ki| {
                if (try deepMatch(heap, prev, elem)) {
                    found_idx = ki;
                    break;
                }
            }
            if (found_idx) |ki| {
                heap.release(elem);
                try buckets.items[ki].append(scratch, @intCast(i));
            } else {
                const bidx = keys_list.items.len;
                try keys_list.append(scratch, elem);
                try buckets.append(scratch, .empty);
                try buckets.items[bidx].append(scratch, @intCast(i));
            }
        }
    }

    const n_unique = keys_list.items.len;
    const keys_val = try array_mod.initDense(heap, .val, n_unique);
    errdefer heap.release(keys_val);
    const kd: *DenseHeader = @fieldParentPtr("header", keys_val.asObj());
    for (keys_list.items, kd.payloadMut(.val)) |k, *dst| dst.* = heap.retain(k);
    const tight_keys = try table_mod.tightenList(heap, keys_val);
    errdefer heap.release(tight_keys);

    const vals_val = try array_mod.initDense(heap, .val, n_unique);
    errdefer heap.release(vals_val);
    const vd: *DenseHeader = @fieldParentPtr("header", vals_val.asObj());
    const vslots = vd.payloadMut(.val);
    @memset(vslots, Value.nil());
    for (buckets.items, 0..) |b, bi| {
        vslots[bi] = try array_mod.fromSlice(heap, .i32, b.items);
    }

    const d = try heap.allocDict(tight_keys, vals_val);
    heap.release(tight_keys);
    heap.release(vals_val);
    return Value.obj(&d.header);
}

noinline fn groupDirectFast(heap: *Heap, hdr: *const ObjHeader) KError!?Value {
    return switch (hdr.dtype) {
        inline .u8, .i8 => |dt| groupDirectTyped(heap, dt, 256, hdr, true),
        inline .i32, .sym, .i64 => |dt| groupDirectTyped(heap, dt, 4096, hdr, false),
        else => null,
    };
}

/// Shared non-generic open-addressed `u64 -> u32` hash map (used by `groupHashTyped` and `dyadFind`).
const FlatHashMapU64 = struct {
    keys: []u64,
    vals: []u32,
    used: []u8,
    count: usize = 0,

    fn init(alloc: std.mem.Allocator, initial_hint: usize) KError!FlatHashMapU64 {
        var cap: usize = 64;
        while (cap < initial_hint * 2 and cap < 2048) cap <<= 1;
        const keys = alloc.alloc(u64, cap) catch return error.OutOfMemory;
        const vals = alloc.alloc(u32, cap) catch {
            alloc.free(keys);
            return error.OutOfMemory;
        };
        const used = alloc.alloc(u8, cap) catch {
            alloc.free(vals);
            alloc.free(keys);
            return error.OutOfMemory;
        };
        @memset(used, 0);
        return .{ .keys = keys, .vals = vals, .used = used };
    }

    fn deinit(self: *FlatHashMapU64, alloc: std.mem.Allocator) void {
        alloc.free(self.keys);
        alloc.free(self.vals);
        alloc.free(self.used);
    }

    fn grow(self: *FlatHashMapU64, alloc: std.mem.Allocator) KError!void {
        const new_cap = self.keys.len * 2;
        const new_keys = alloc.alloc(u64, new_cap) catch return error.OutOfMemory;
        const new_vals = alloc.alloc(u32, new_cap) catch {
            alloc.free(new_keys);
            return error.OutOfMemory;
        };
        const new_used = alloc.alloc(u8, new_cap) catch {
            alloc.free(new_vals);
            alloc.free(new_keys);
            return error.OutOfMemory;
        };
        @memset(new_used, 0);
        const new_mask = new_cap - 1;
        for (0..self.keys.len) |si| {
            if (self.used[si] != 0) {
                const k = self.keys[si];
                var slot = @as(usize, @truncate((k *% 0x9E3779B97F4A7C15) >> 32)) & new_mask;
                while (new_used[slot] != 0) slot = (slot + 1) & new_mask;
                new_used[slot] = 1;
                new_keys[slot] = k;
                new_vals[slot] = self.vals[si];
            }
        }
        alloc.free(self.keys);
        alloc.free(self.vals);
        alloc.free(self.used);
        self.keys = new_keys;
        self.vals = new_vals;
        self.used = new_used;
    }

    inline fn getOrPut(self: *FlatHashMapU64, alloc: std.mem.Allocator, k: u64, next_val: u32) KError!struct { val: u32, found: bool } {
        if ((self.count + 1) * 10 >= self.keys.len * 7) try self.grow(alloc);
        const mask = self.keys.len - 1;
        var slot = @as(usize, @truncate((k *% 0x9E3779B97F4A7C15) >> 32)) & mask;
        while (true) {
            if (self.used[slot] == 0) {
                self.used[slot] = 1;
                self.keys[slot] = k;
                self.vals[slot] = next_val;
                self.count += 1;
                return .{ .val = next_val, .found = false };
            }
            if (self.keys[slot] == k) return .{ .val = self.vals[slot], .found = true };
            slot = (slot + 1) & mask;
        }
    }

    inline fn get(self: *const FlatHashMapU64, k: u64) ?u32 {
        const mask = self.keys.len - 1;
        var slot = @as(usize, @truncate((k *% 0x9E3779B97F4A7C15) >> 32)) & mask;
        while (true) {
            if (self.used[slot] == 0) return null;
            if (self.keys[slot] == k) return self.vals[slot];
            slot = (slot + 1) & mask;
        }
    }
};

/// Non-generic 2-pass flat-hash counting group (1 copy for all 6 numeric/sym dtypes — saves ~12 KB in Wasm).
noinline fn groupHashByKeys(heap: *Heap, dt: heap_mod.DType, src_bytes: []const u8, elem_size: usize, keys: []const u64) KError!Value {
    const len = keys.len;
    var scratch_state = std.heap.ArenaAllocator.init(heap.backing);
    defer scratch_state.deinit();
    const scratch = scratch_state.allocator();

    const row_gid = scratch.alloc(u32, len) catch return error.OutOfMemory;
    var map = try FlatHashMapU64.init(scratch, len);
    var counts: std.ArrayListUnmanaged(u32) = .empty;
    var first_idx: std.ArrayListUnmanaged(u32) = .empty;

    for (keys, 0..) |k, i| {
        const next_id: u32 = @intCast(counts.items.len);
        const res = try map.getOrPut(scratch, k, next_id);
        row_gid[i] = res.val;
        if (!res.found) {
            try counts.append(scratch, 1);
            try first_idx.append(scratch, @intCast(i));
        } else {
            counts.items[res.val] += 1;
        }
    }

    const n_unique = counts.items.len;
    const keys_val = try array_mod.initDense(heap, dt, n_unique);
    errdefer heap.release(keys_val);
    const kd: *DenseHeader = @fieldParentPtr("header", keys_val.asObj());
    const key_dst = kd.rawBytes()[heap_mod.dense_payload_offset .. heap_mod.dense_payload_offset + n_unique * elem_size];
    for (first_idx.items, 0..) |fi, gi| {
        const off = @as(usize, fi) * elem_size;
        @memcpy(key_dst[gi * elem_size .. (gi + 1) * elem_size], src_bytes[off .. off + elem_size]);
    }

    const vals_val = try array_mod.initDense(heap, .val, n_unique);
    errdefer heap.release(vals_val);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals_val.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    const bucket_ptrs = scratch.alloc([*]i32, n_unique) catch return error.OutOfMemory;
    for (0..n_unique) |g| {
        const b = try array_mod.initDense(heap, .i32, counts.items[g]);
        vslots[g] = b;
        bucket_ptrs[g] = @as(*DenseHeader, @fieldParentPtr("header", b.asObj())).payloadMut(.i32).ptr;
        counts.items[g] = 0; // reuse as write cursor
    }

    for (row_gid, 0..) |gid, i| {
        const cur = &counts.items[gid];
        bucket_ptrs[gid][cur.*] = @intCast(i);
        cur.* += 1;
    }

    const d = try heap.allocDict(keys_val, vals_val);
    heap.release(keys_val);
    heap.release(vals_val);
    return Value.obj(&d.header);
}

noinline fn groupHashNumeric(heap: *Heap, hdr: *const ObjHeader) KError!Value {
    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);
    const len = dense.len;
    const keys = heap.backing.alloc(u64, len) catch return error.OutOfMemory;
    defer heap.backing.free(keys);
    const dt = dense.header.dtype;
    var elem_size: usize = 0;
    switch (dt) {
        inline .i16, .i32, .i64, .f32, .f64, .sym => |cdt| {
            const src = dense.payloadConst(cdt);
            for (src, keys) |x, *k| k.* = canonicalUniqueBits(cdt, x);
            elem_size = @sizeOf(cdt.ElemType());
        },
        else => unreachable,
    }
    const src_bytes = dense.rawBytesConst()[heap_mod.dense_payload_offset .. heap_mod.dense_payload_offset + len * elem_size];
    return groupHashByKeys(heap, dt, src_bytes, elem_size, keys);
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

pub const GroupAggOp = enum(u8) {
    sum,
    min,
    max,
};

noinline fn packTightInts(heap: *Heap, vals: []const i64) KError!Value {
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

noinline fn sortGroupOrder(order: []u16, first_pos: []const u32) void {
    var i: usize = 1;
    while (i < order.len) : (i += 1) {
        const key = order[i];
        const key_pos = first_pos[key];
        var j = i;
        while (j > 0 and first_pos[order[j - 1]] > key_pos) : (j -= 1) {
            order[j] = order[j - 1];
        }
        order[j] = key;
    }
}

noinline fn countDirectRange(
    comptime T: type,
    src: []const T,
    min_v: i64,
    span: usize,
    start: usize,
    end: usize,
    wc: []u64,
    wf: []u32,
) void {
    if ((comptime T != u32) and span <= 64) {
        var c0: [64]u64 = @splat(0);
        var c1: [64]u64 = @splat(0);
        var c2: [64]u64 = @splat(0);
        var c3: [64]u64 = @splat(0);
        var seen: u64 = 0;
        var i = start;
        while (i + 4 <= end) : (i += 4) {
            const o0: usize = @intCast(@as(i64, src[i]) - min_v);
            const o1: usize = @intCast(@as(i64, src[i + 1]) - min_v);
            const o2: usize = @intCast(@as(i64, src[i + 2]) - min_v);
            const o3: usize = @intCast(@as(i64, src[i + 3]) - min_v);
            c0[o0] += 1;
            c1[o1] += 1;
            c2[o2] += 1;
            c3[o3] += 1;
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
            const o: usize = @intCast(@as(i64, src[i]) - min_v);
            c0[o] += 1;
            const bit = @as(u64, 1) << @intCast(o);
            if ((seen & bit) == 0) {
                seen |= bit;
                const pos: u32 = @intCast(i);
                if (pos < wf[o]) wf[o] = pos;
            }
        }
        for (0..span) |s| wc[s] += c0[s] + c1[s] + c2[s] + c3[s];
        return;
    }
    var seen: [64]u64 = @splat(0);
    var i = start;
    while (i < end) : (i += 1) {
        const o: usize = @intCast(@as(i64, src[i]) - min_v);
        wc[o] += 1;
        const bit = @as(u64, 1) << @intCast(o & 63);
        if ((seen[o >> 6] & bit) == 0) {
            @branchHint(.unlikely);
            seen[o >> 6] |= bit;
            const pos: u32 = @intCast(i);
            if (pos < wf[o]) wf[o] = pos;
        }
    }
}

noinline fn sumF64DirectRange(
    comptime T: type,
    k_src: []const T,
    v_src: []const f64,
    min_v: i64,
    span: usize,
    start: usize,
    end: usize,
    wa: []f64,
    wf: []u32,
) void {
    if ((comptime T != u32) and span <= 64) {
        var s0: [64]f64 = @splat(0.0);
        var s1: [64]f64 = @splat(0.0);
        var s2: [64]f64 = @splat(0.0);
        var s3: [64]f64 = @splat(0.0);
        var seen: u64 = 0;
        var i = start;
        while (i + 4 <= end) : (i += 4) {
            const o0: usize = @intCast(@as(i64, k_src[i]) - min_v);
            const o1: usize = @intCast(@as(i64, k_src[i + 1]) - min_v);
            const o2: usize = @intCast(@as(i64, k_src[i + 2]) - min_v);
            const o3: usize = @intCast(@as(i64, k_src[i + 3]) - min_v);
            s0[o0] += v_src[i];
            s1[o1] += v_src[i + 1];
            s2[o2] += v_src[i + 2];
            s3[o3] += v_src[i + 3];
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
            s0[o] += v_src[i];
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
    var seen: [64]u64 = @splat(0);
    var i = start;
    while (i < end) : (i += 1) {
        const o: usize = @intCast(@as(i64, k_src[i]) - min_v);
        wa[o] += v_src[i];
        const bit = @as(u64, 1) << @intCast(o & 63);
        if ((seen[o >> 6] & bit) == 0) {
            @branchHint(.unlikely);
            seen[o >> 6] |= bit;
            const pos: u32 = @intCast(i);
            if (pos < wf[o]) wf[o] = pos;
        }
    }
}

fn minMaxSpanSimd(comptime T: type, src: []const T, comptime max_span: usize) ?struct { min_v: i64, span: usize } {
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
    if (diff_ov[1] != 0 or diff_ov[0] < 0 or diff_ov[0] >= @as(i64, max_span)) return null;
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
                        .min => @min(acc[slot], vx),
                        .max => @max(acc[slot], vx),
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

    var out_vals: [4096]i64 = undefined;
    for (0..n_unique) |ui| out_vals[ui] = acc[order[ui]];

    const keys_val = try buildOrderedKeysFromOffs(heap, kh.dtype, min_v, order[0..n_unique]);
    defer heap.release(keys_val);
    const vals_val = try packTightInts(heap, out_vals[0..n_unique]);
    defer heap.release(vals_val);
    const d = try heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
}

noinline fn finishParallelGroupCount(
    heap: *Heap,
    dt: DType,
    min_v: i64,
    span: usize,
    used: usize,
    w_counts: []const u64,
    w_first: []const u32,
) KError!Value {
    var first_pos: [4096]u32 = undefined;
    var total_counts: [4096]u64 = undefined;
    var order: [4096]u16 = undefined;
    var n_unique: usize = 0;
    for (0..span) |s| {
        var cnt: u64 = 0;
        var fp: u32 = std.math.maxInt(u32);
        for (0..used) |w| {
            cnt += w_counts[w * span + s];
            const wfp = w_first[w * span + s];
            if (wfp < fp) fp = wfp;
        }
        first_pos[s] = fp;
        total_counts[s] = cnt;
        if (fp != std.math.maxInt(u32)) {
            order[n_unique] = @intCast(s);
            n_unique += 1;
        }
    }
    sortGroupOrder(order[0..n_unique], first_pos[0..span]);
    var counts: [4096]i64 = undefined;
    for (0..n_unique) |ui| counts[ui] = @intCast(total_counts[order[ui]]);
    const keys_val = try buildOrderedKeysFromOffs(heap, dt, min_v, order[0..n_unique]);
    defer heap.release(keys_val);
    const vals_val = try packTightInts(heap, counts[0..n_unique]);
    defer heap.release(vals_val);
    const d = try heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
}

noinline fn finishParallelGroupSumF64(
    heap: *Heap,
    dt: DType,
    min_v: i64,
    span: usize,
    used: usize,
    w_acc: []const f64,
    w_first: []const u32,
) KError!Value {
    var first_pos: [4096]u32 = undefined;
    var total_acc: [4096]f64 = undefined;
    var order: [4096]u16 = undefined;
    var n_unique: usize = 0;
    for (0..span) |s| {
        var sum_v: f64 = 0.0;
        var fp: u32 = std.math.maxInt(u32);
        for (0..used) |w| {
            sum_v += w_acc[w * span + s];
            const wfp = w_first[w * span + s];
            if (wfp < fp) fp = wfp;
        }
        first_pos[s] = fp;
        total_acc[s] = sum_v;
        if (fp != std.math.maxInt(u32)) {
            order[n_unique] = @intCast(s);
            n_unique += 1;
        }
    }
    sortGroupOrder(order[0..n_unique], first_pos[0..span]);
    var out_acc: [4096]f64 = undefined;
    for (0..n_unique) |ui| out_acc[ui] = total_acc[order[ui]];
    const keys_val = try buildOrderedKeysFromOffs(heap, dt, min_v, order[0..n_unique]);
    defer heap.release(keys_val);
    const vals_val = try packFloatResults(heap, .f64, out_acc[0..n_unique]);
    defer heap.release(vals_val);
    const d = try heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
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
        const ms = minMaxSpanSimd(dt.ElemType(), src, max_span) orelse return null;
        min_v = ms.min_v;
        span = ms.span;
    }

    // Fast 4-bank / MorselPool path for wide integer keys (native only; Wasm uses compact serial path)
    if (comptime (morsel_mod.supported and !full_byte_domain and (dt == .i32 or dt == .i64))) {
        if (src.len >= 4096 and src.len <= std.math.maxInt(u32)) {
            const use_par = (comptime morsel_mod.supported) and vm.pool != null and src.len >= kernels.parallel_min_len;
            const nw: usize = if (use_par) morsel_mod.max_workers else 1;
            const w_counts = heap.backing.alloc(u64, nw * span) catch return error.OutOfMemory;
            defer heap.backing.free(w_counts);
            const w_first = heap.backing.alloc(u32, nw * span) catch return error.OutOfMemory;
            defer heap.backing.free(w_first);
            @memset(w_counts, 0);
            @memset(w_first, std.math.maxInt(u32));

            var used: usize = 1;
            if (use_par) {
                const Ctx = struct { src: []const dt.ElemType(), min_v: i64, span: usize, w_counts: []u64, w_first: []u32 };
                const worker = struct {
                    fn run(ctx: Ctx, w: usize, r: morsel_mod.Range) void {
                        countDirectRange(dt.ElemType(), ctx.src, ctx.min_v, ctx.span, r.start, r.end, ctx.w_counts[w * ctx.span .. (w + 1) * ctx.span], ctx.w_first[w * ctx.span .. (w + 1) * ctx.span]);
                    }
                }.run;
                used = vm.pool.?.run(src.len, 65_536, 8, Ctx{ .src = src, .min_v = min_v, .span = span, .w_counts = w_counts, .w_first = w_first }, worker);
            } else {
                countDirectRange(dt.ElemType(), src, min_v, span, 0, src.len, w_counts[0..span], w_first[0..span]);
            }
            return try finishParallelGroupCount(heap, dt, min_v, span, used, w_counts, w_first);
        }
    }

    return try groupCountDirectSerial(heap, hdr, min_v, span, src.len);
}

noinline fn canonicalKeyBits(hdr: *const ObjHeader, idx: usize) ?u64 {
    return switch (hdr.dtype) {
        .i16 => @bitCast(@as(i64, array_mod.contiguousSlice(.i16, hdr).?[idx])),
        .i32 => @bitCast(@as(i64, array_mod.contiguousSlice(.i32, hdr).?[idx])),
        .i64 => @bitCast(array_mod.contiguousSlice(.i64, hdr).?[idx]),
        .sym => array_mod.contiguousSlice(.sym, hdr).?[idx],
        .f32 => blk: {
            const f = array_mod.contiguousSlice(.f32, hdr).?[idx];
            if (std.math.isNan(f)) break :blk @as(u64, 0x7fc0_0000);
            if (f == 0.0) break :blk @as(u64, 0);
            break :blk @as(u64, @as(u32, @bitCast(f)));
        },
        .f64 => blk: {
            const f = array_mod.contiguousSlice(.f64, hdr).?[idx];
            if (std.math.isNan(f)) break :blk @as(u64, 0x7ff8_0000_0000_0000);
            if (f == 0.0) break :blk @as(u64, 0);
            break :blk @bitCast(f);
        },
        else => null,
    };
}

noinline fn buildTypedKeysFromIndices(heap: *Heap, kh: *const ObjHeader, first_indices: []const u32) KError!Value {
    const n = first_indices.len;
    const dt = kh.dtype;
    const eb = dt.elemBytes();
    const kd: *const DenseHeader = @fieldParentPtr("header", kh);
    const src_bytes = kd.rawBytesConst() + heap_mod.dense_payload_offset;
    const out = try array_mod.initDense(heap, dt, n);
    const dst_bytes = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).rawBytes() + heap_mod.dense_payload_offset;
    for (first_indices, 0..) |fi, i| {
        const off = @as(usize, fi) * eb;
        @memcpy(dst_bytes[i * eb .. (i + 1) * eb], src_bytes[off .. off + eb]);
    }
    return out;
}

noinline fn groupCountHash(vm: *Vm, kh: *const ObjHeader) KError!?Value {
    if (kh.kind != .dense_array) return null;
    switch (kh.dtype) {
        .i16, .i32, .i64, .sym, .f32, .f64 => {},
        else => return null,
    }
    const len = array_mod.arrayLen(kh);
    if (len == 0 or len > std.math.maxInt(u32)) return null;

    var scratch_state = std.heap.ArenaAllocator.init(vm.allocator);
    defer scratch_state.deinit();
    const alloc = scratch_state.allocator();
    var map = try FlatHashMapU64.init(alloc, @min(len, 1024));
    var first_idx: std.ArrayListUnmanaged(u32) = .empty;
    var counts: std.ArrayListUnmanaged(i64) = .empty;

    for (0..len) |i| {
        const key = canonicalKeyBits(kh, i) orelse return null;
        const gop = try map.getOrPut(alloc, key, @intCast(first_idx.items.len));
        if (!gop.found) {
            try first_idx.append(alloc, @intCast(i));
            try counts.append(alloc, 1);
        } else {
            counts.items[gop.val] += 1;
        }
    }

    const keys_val = try buildTypedKeysFromIndices(vm.heap, kh, first_idx.items);
    defer vm.heap.release(keys_val);
    const vals_val = try packTightInts(vm.heap, counts.items);
    defer vm.heap.release(vals_val);
    const d = try vm.heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
}

noinline fn groupAggHash(vm: *Vm, op: GroupAggOp, kh: *const ObjHeader, vh: *const ObjHeader) KError!?Value {
    if (kh.kind != .dense_array) return null;
    switch (kh.dtype) {
        .i16, .i32, .i64, .sym, .f32, .f64 => {},
        else => return null,
    }
    const len = array_mod.arrayLen(kh);
    if (len == 0 or len > std.math.maxInt(u32)) return null;

    var scratch_state = std.heap.ArenaAllocator.init(vm.allocator);
    defer scratch_state.deinit();
    const alloc = scratch_state.allocator();
    var map = try FlatHashMapU64.init(alloc, @min(len, 1024));
    var first_idx: std.ArrayListUnmanaged(u32) = .empty;

    const vals_val: Value = if (vh.dtype.isFloat()) blk: {
        var acc: std.ArrayListUnmanaged(f64) = .empty;
        var v_buf: [kernels.chunk_len]f64 = undefined;
        var base: usize = 0;
        while (base < len) : (base += kernels.chunk_len) {
            const count = @min(kernels.chunk_len, len - base);
            kernels.loadChunk(f64, vh, base, v_buf[0..count]);
            for (0..count) |j| {
                const i = base + j;
                const vx = v_buf[j];
                const key = canonicalKeyBits(kh, i) orelse return null;
                const gop = try map.getOrPut(alloc, key, @intCast(first_idx.items.len));
                if (!gop.found) {
                    try first_idx.append(alloc, @intCast(i));
                    try acc.append(alloc, vx);
                } else {
                    const s = gop.val;
                    acc.items[s] = switch (op) {
                        .sum => acc.items[s] + vx,
                        .min => @min(acc.items[s], vx),
                        .max => @max(acc.items[s], vx),
                    };
                }
            }
        }
        break :blk try packFloatResults(vm.heap, vh.dtype, acc.items);
    } else blk: {
        var acc: std.ArrayListUnmanaged(i64) = .empty;
        var v_buf: [kernels.chunk_len]i64 = undefined;
        var base: usize = 0;
        while (base < len) : (base += kernels.chunk_len) {
            const count = @min(kernels.chunk_len, len - base);
            kernels.loadChunk(i64, vh, base, v_buf[0..count]);
            for (0..count) |j| {
                const i = base + j;
                const vx = v_buf[j];
                const key = canonicalKeyBits(kh, i) orelse return null;
                const gop = try map.getOrPut(alloc, key, @intCast(first_idx.items.len));
                if (!gop.found) {
                    try first_idx.append(alloc, @intCast(i));
                    try acc.append(alloc, vx);
                } else {
                    const s = gop.val;
                    switch (op) {
                        .sum => {
                            const ov = @addWithOverflow(acc.items[s], vx);
                            if (ov[1] != 0) return error.Domain;
                            acc.items[s] = ov[0];
                        },
                        .min => acc.items[s] = @min(acc.items[s], vx),
                        .max => acc.items[s] = @max(acc.items[s], vx),
                    }
                }
            }
        }
        break :blk try packTightInts(vm.heap, acc.items);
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

noinline fn finishStrArrayGroupDict(heap: *Heap, sa: *const heap_mod.StringArray, uniq_rows: []const usize, uniq_bytes: usize, vals_val: Value) KError!Value {
    defer heap.release(vals_val);
    const keys_sa = try heap.allocStringArray(uniq_rows.len, uniq_bytes);
    defer heap.releaseHeader(&keys_sa.header);
    var bpos: usize = 0;
    keys_sa.offsets[0] = 0;
    for (uniq_rows, 0..) |ri, ui| {
        const s = sa.sliceAt(ri);
        if (s.len > 0) {
            @memcpy(keys_sa.bytes[bpos .. bpos + s.len], s);
            bpos += s.len;
        }
        keys_sa.offsets[ui + 1] = @intCast(bpos);
    }
    const dict = try heap.allocDict(Value.obj(&keys_sa.header), vals_val);
    return Value.obj(&dict.header);
}

fn groupCountStrings(vm: *Vm, hdr: *const ObjHeader) KError!?Value {
    if (hdr.kind == .string_array) {
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", hdr);
        if (sa.len == 0) return null;
        const heap = vm.heap;
        var scratch_state = std.heap.ArenaAllocator.init(vm.allocator);
        defer scratch_state.deinit();
        const alloc = scratch_state.allocator();
        var map: std.StringHashMapUnmanaged(u32) = .empty;
        var uniq_rows: std.ArrayListUnmanaged(usize) = .empty;
        var uniq_bytes: usize = 0;
        var counts: std.ArrayListUnmanaged(i64) = .empty;
        var prev_s: []const u8 = &.{};
        var have_prev = false;
        var prev_g: u32 = 0;
        for (0..sa.len) |i| {
            const s = sa.sliceAt(i);
            if (have_prev and std.mem.eql(u8, s, prev_s)) {
                counts.items[prev_g] += 1;
                continue;
            }
            const gop = try map.getOrPut(alloc, s);
            if (!gop.found_existing) {
                const g: u32 = @intCast(uniq_rows.items.len);
                gop.value_ptr.* = g;
                try uniq_rows.append(alloc, i);
                uniq_bytes += s.len;
                try counts.append(alloc, 1);
                prev_g = g;
            } else {
                prev_g = gop.value_ptr.*;
                counts.items[prev_g] += 1;
            }
            prev_s = s;
            have_prev = true;
        }
        return try finishStrArrayGroupDict(heap, sa, uniq_rows.items, uniq_bytes, try packTightInts(heap, counts.items));
    }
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
pub fn tryGroupedCount(vm: *Vm, k_val: Value) KError!?Value {
    if (!isArray(k_val)) return null;
    const kh = k_val.asObj();
    if (kh.rank != 1 or array_mod.arrayLen(kh) == 0) return null;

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
    return groupCountHash(vm, kh);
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
        const ms = minMaxSpanSimd(dt.ElemType(), k_src, max_span) orelse return null;
        min_v = ms.min_v;
        span = ms.span;
    }

    // Fast 4-bank / MorselPool path for f64 sum over wide int keys (native only; Wasm uses compact serial path)
    if (comptime (morsel_mod.supported and !full_byte_domain and (dt == .i32 or dt == .i64))) {
        if (op == .sum and vh.dtype == .f64) {
            if (array_mod.contiguousSlice(.f64, vh)) |v_src| {
                if (len >= 4096 and len <= std.math.maxInt(u32)) {
                    const use_par = (comptime morsel_mod.supported) and vm.pool != null and len >= kernels.parallel_min_len;
                    const nw: usize = if (use_par) morsel_mod.max_workers else 1;
                    const w_acc = heap.backing.alloc(f64, nw * span) catch return error.OutOfMemory;
                    defer heap.backing.free(w_acc);
                    const w_first = heap.backing.alloc(u32, nw * span) catch return error.OutOfMemory;
                    defer heap.backing.free(w_first);
                    @memset(w_acc, 0.0);
                    @memset(w_first, std.math.maxInt(u32));

                    var used: usize = 1;
                    if (use_par) {
                        const Ctx = struct { k_src: []const dt.ElemType(), v_src: []const f64, min_v: i64, span: usize, w_acc: []f64, w_first: []u32 };
                        const worker = struct {
                            fn run(ctx: Ctx, w: usize, r: morsel_mod.Range) void {
                                sumF64DirectRange(dt.ElemType(), ctx.k_src, ctx.v_src, ctx.min_v, ctx.span, r.start, r.end, ctx.w_acc[w * ctx.span .. (w + 1) * ctx.span], ctx.w_first[w * ctx.span .. (w + 1) * ctx.span]);
                            }
                        }.run;
                        used = vm.pool.?.run(len, 65_536, 8, Ctx{ .k_src = k_src, .v_src = v_src, .min_v = min_v, .span = span, .w_acc = w_acc, .w_first = w_first }, worker);
                    } else {
                        sumF64DirectRange(dt.ElemType(), k_src, v_src, min_v, span, 0, len, w_acc[0..span], w_first[0..span]);
                    }
                    return try finishParallelGroupSumF64(heap, dt, min_v, span, used, w_acc, w_first);
                }
            }
        }
    }

    return try groupAggDirectSerial(heap, op, kh, vh, min_v, span, len);
}

noinline fn groupAggStrings(vm: *Vm, op: GroupAggOp, kh: *const ObjHeader, vh: *const ObjHeader) KError!?Value {
    if (kh.kind == .string_array) {
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", kh);
        const len = sa.len;
        if (len == 0) return null;
        const heap = vm.heap;
        var scratch_state = std.heap.ArenaAllocator.init(vm.allocator);
        defer scratch_state.deinit();
        const alloc = scratch_state.allocator();
        var map: std.StringHashMapUnmanaged(u32) = .empty;
        var uniq_rows: std.ArrayListUnmanaged(usize) = .empty;
        var uniq_bytes: usize = 0;
        var prev_s: []const u8 = &.{};
        var have_prev = false;
        var prev_g: u32 = 0;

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
                for (0..count) |j| {
                    const i = base + j;
                    const s = sa.sliceAt(i);
                    const vx = vals_slice[j];
                    var is_new = false;
                    var g: u32 = prev_g;
                    if (!(have_prev and std.mem.eql(u8, s, prev_s))) {
                        const gop = try map.getOrPut(alloc, s);
                        if (!gop.found_existing) {
                            g = @intCast(uniq_rows.items.len);
                            gop.value_ptr.* = g;
                            try uniq_rows.append(alloc, i);
                            uniq_bytes += s.len;
                            is_new = true;
                        } else {
                            g = gop.value_ptr.*;
                        }
                        prev_s = s;
                        prev_g = g;
                        have_prev = true;
                    }
                    if (is_new) {
                        try acc.append(alloc, vx);
                    } else {
                        acc.items[g] = switch (op) {
                            .sum => acc.items[g] + vx,
                            .min => @min(acc.items[g], vx),
                            .max => @max(acc.items[g], vx),
                        };
                    }
                }
            }
            return try finishStrArrayGroupDict(heap, sa, uniq_rows.items, uniq_bytes, try packFloatResults(heap, vh.dtype, acc.items));
        }

        var acc: std.ArrayListUnmanaged(i64) = .empty;
        var v_buf: [kernels.chunk_len]i64 = undefined;
        var base: usize = 0;
        while (base < len) : (base += kernels.chunk_len) {
            const count = @min(kernels.chunk_len, len - base);
            kernels.loadChunk(i64, vh, base, v_buf[0..count]);
            for (0..count) |j| {
                const i = base + j;
                const s = sa.sliceAt(i);
                const vx = v_buf[j];
                var is_new = false;
                var g: u32 = prev_g;
                if (!(have_prev and std.mem.eql(u8, s, prev_s))) {
                    const gop = try map.getOrPut(alloc, s);
                    if (!gop.found_existing) {
                        g = @intCast(uniq_rows.items.len);
                        gop.value_ptr.* = g;
                        try uniq_rows.append(alloc, i);
                        uniq_bytes += s.len;
                        is_new = true;
                    } else {
                        g = gop.value_ptr.*;
                    }
                    prev_s = s;
                    prev_g = g;
                    have_prev = true;
                }
                if (is_new) {
                    try acc.append(alloc, vx);
                } else {
                    switch (op) {
                        .sum => {
                            const ov = @addWithOverflow(acc.items[g], vx);
                            if (ov[1] != 0) return error.Domain;
                            acc.items[g] = ov[0];
                        },
                        .min => acc.items[g] = @min(acc.items[g], vx),
                        .max => acc.items[g] = @max(acc.items[g], vx),
                    }
                }
            }
        }
        return try finishStrArrayGroupDict(heap, sa, uniq_rows.items, uniq_bytes, try packTightInts(heap, acc.items));
    }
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
                        .min => @min(acc.items[lk.gid], vx),
                        .max => @max(acc.items[lk.gid], vx),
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

/// Fused single-pass `(+/'|&/'||/') v@=k` with O(G) memory (zero index or gather buffers).
pub noinline fn tryGroupedAgg(vm: *Vm, op: GroupAggOp, v_val: Value, k_val: Value) KError!?Value {
    if (!isArray(k_val) or !isArray(v_val)) return null;
    const kh = k_val.asObj();
    const vh = v_val.asObj();
    if (kh.rank != 1 or vh.rank != 1 or !vh.dtype.isNumeric()) return null;
    // Preserve `.bit` boolean min/max result types via normal path
    if (vh.dtype == .bit and op != .sum) return null;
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
    if (!isArray(rhs)) return error.Type;
    const hdr = rhs.asObj();
    const len = array_mod.axis0Len(hdr);

    // 256-entry stack bitset for 1D `i8`/`u8` (zero hash table!)
    if (hdr.rank == 1 and (hdr.dtype == .u8 or hdr.dtype == .i8)) {
        var seen: [256]bool = @splat(false);
        const dense = try array_mod.ensureDense(heap, @constCast(hdr));
        defer heap.releaseHeader(&dense.header);
        if (hdr.dtype == .u8) {
            const src = dense.payloadConst(.u8);
            var out_buf: [256]u8 = undefined;
            var out_len: usize = 0;
            for (src) |b| {
                if (!seen[b]) {
                    seen[b] = true;
                    out_buf[out_len] = b;
                    out_len += 1;
                }
            }
            return array_mod.fromSlice(heap, .u8, out_buf[0..out_len]);
        } else {
            const src = dense.payloadConst(.i8);
            var out_buf: [256]i8 = undefined;
            var out_len: usize = 0;
            for (src) |v| {
                const k: u8 = @bitCast(v);
                if (!seen[k]) {
                    seen[k] = true;
                    out_buf[out_len] = v;
                    out_len += 1;
                }
            }
            return array_mod.fromSlice(heap, .i8, out_buf[0..out_len]);
        }
    }

    // Typed numeric / sym fast path: small-range bitset (zero hashing) or flat open-addressed table (zero Value boxing)
    switch (hdr.dtype) {
        inline .i16, .i32, .i64, .f32, .f64, .sym => |dt| {
            if (hdr.rank == 1) {
                return uniqueTyped(dt, heap, hdr);
            }
        },
        else => {},
    }

    if (hdr.kind == .string_array) {
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", hdr);
        if (sa.len == 0) {
            const empty = try heap.allocStringArray(0, 0);
            return Value.obj(&empty.header);
        }
        var smap: std.StringHashMapUnmanaged(void) = .empty;
        defer smap.deinit(heap.backing);
        var uniq_rows: std.ArrayListUnmanaged(usize) = .empty;
        defer uniq_rows.deinit(heap.backing);
        var uniq_bytes: usize = 0;
        for (0..sa.len) |i| {
            const s = sa.sliceAt(i);
            const gop = try smap.getOrPut(heap.backing, s);
            if (!gop.found_existing) {
                try uniq_rows.append(heap.backing, i);
                uniq_bytes += s.len;
            }
        }
        const out_sa = try heap.allocStringArray(uniq_rows.items.len, uniq_bytes);
        var bpos: usize = 0;
        out_sa.offsets[0] = 0;
        for (uniq_rows.items, 0..) |ri, ui| {
            const s = sa.sliceAt(ri);
            if (s.len > 0) {
                @memcpy(out_sa.bytes[bpos .. bpos + s.len], s);
                bpos += s.len;
            }
            out_sa.offsets[ui + 1] = @intCast(bpos);
        }
        return Value.obj(&out_sa.header);
    }

    var map: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer map.deinit(heap.backing);
    var out_items: std.ArrayListUnmanaged(Value) = .empty;
    defer {
        for (out_items.items) |it| heap.release(it);
        out_items.deinit(heap.backing);
    }

    for (0..len) |i| {
        const elem = try array_mod.getAxis0Item(heap, hdr, i);
        errdefer heap.release(elem);
        if (canonicalValueKey(elem)) |key_hash| {
            const gop = try map.getOrPut(heap.backing, key_hash);
            if (!gop.found_existing) {
                try out_items.append(heap.backing, elem);
            } else {
                heap.release(elem);
            }
        } else {
            var dup = false;
            for (out_items.items) |prev| {
                if (try deepMatch(heap, prev, elem)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                try out_items.append(heap.backing, elem);
            } else {
                heap.release(elem);
            }
        }
    }

    const out = try array_mod.initDense(heap, .val, out_items.items.len);
    errdefer heap.release(out);
    const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
    for (out_items.items, od.payloadMut(.val)) |it, *dst| dst.* = heap.retain(it);
    return table_mod.tightenList(heap, out);
}

inline fn canonicalUniqueBits(comptime dt: DType, x: dt.ElemType()) u64 {
    return switch (dt) {
        .i16 => @as(u64, @as(u16, @bitCast(x))),
        .i32 => @as(u64, @as(u32, @bitCast(x))),
        .i64 => @bitCast(x),
        .sym => @as(u64, x),
        .f32 => blk: {
            if (std.math.isNan(x)) break :blk 0x7fc0_0000;
            if (x == 0.0) break :blk 0;
            break :blk @as(u64, @as(u32, @bitCast(x)));
        },
        .f64 => blk: {
            if (std.math.isNan(x)) break :blk 0x7ff8_0000_0000_0000;
            if (x == 0.0) break :blk 0;
            break :blk @bitCast(x);
        },
        else => @compileError("unsupported dtype in canonicalUniqueBits"),
    };
}

const FlatHashSetU64 = struct {
    keys: []u64,
    used: []u8,
    count: usize = 0,

    fn init(alloc: std.mem.Allocator, initial_hint: usize) KError!FlatHashSetU64 {
        var cap: usize = 64;
        while (cap < initial_hint * 2 and cap < 1024) cap <<= 1;
        const keys = alloc.alloc(u64, cap) catch return error.OutOfMemory;
        const used = alloc.alloc(u8, cap) catch {
            alloc.free(keys);
            return error.OutOfMemory;
        };
        @memset(used, 0);
        return .{ .keys = keys, .used = used };
    }

    fn deinit(self: *FlatHashSetU64, alloc: std.mem.Allocator) void {
        alloc.free(self.keys);
        alloc.free(self.used);
    }

    fn grow(self: *FlatHashSetU64, alloc: std.mem.Allocator) KError!void {
        const new_cap = self.keys.len * 2;
        const new_keys = alloc.alloc(u64, new_cap) catch return error.OutOfMemory;
        const new_used = alloc.alloc(u8, new_cap) catch {
            alloc.free(new_keys);
            return error.OutOfMemory;
        };
        @memset(new_used, 0);
        const new_mask = new_cap - 1;
        for (0..self.keys.len) |si| {
            if (self.used[si] != 0) {
                const k = self.keys[si];
                var slot = @as(usize, @truncate((k *% 0x9E3779B97F4A7C15) >> 32)) & new_mask;
                while (new_used[slot] != 0) slot = (slot + 1) & new_mask;
                new_used[slot] = 1;
                new_keys[slot] = k;
            }
        }
        alloc.free(self.keys);
        alloc.free(self.used);
        self.keys = new_keys;
        self.used = new_used;
    }

    /// Inserts `k` if absent; returns `true` if newly inserted.
    inline fn insert(self: *FlatHashSetU64, alloc: std.mem.Allocator, k: u64) KError!bool {
        if ((self.count + 1) * 10 >= self.keys.len * 7) try self.grow(alloc);
        const mask = self.keys.len - 1;
        var slot = @as(usize, @truncate((k *% 0x9E3779B97F4A7C15) >> 32)) & mask;
        while (true) {
            if (self.used[slot] == 0) {
                self.used[slot] = 1;
                self.keys[slot] = k;
                self.count += 1;
                return true;
            }
            if (self.keys[slot] == k) return false;
            slot = (slot + 1) & mask;
        }
    }
};

fn uniqueByKeys(heap: *Heap, dt: DType, src_bytes: []const u8, elem_size: usize, keys: []const u64) KError!Value {
    var set = try FlatHashSetU64.init(heap.backing, keys.len);
    defer set.deinit(heap.backing);
    var kept: std.ArrayListUnmanaged(u32) = .empty;
    defer kept.deinit(heap.backing);
    try kept.ensureTotalCapacity(heap.backing, @min(keys.len, 64));

    for (keys, 0..) |k, i| {
        if (try set.insert(heap.backing, k)) {
            try kept.append(heap.backing, @intCast(i));
        }
    }
    const out = try array_mod.initDense(heap, dt, kept.items.len);
    const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const dst = od.rawBytes()[heap_mod.dense_payload_offset .. heap_mod.dense_payload_offset + kept.items.len * elem_size];
    for (kept.items, 0..) |fi, oi| {
        const off = @as(usize, fi) * elem_size;
        @memcpy(dst[oi * elem_size .. (oi + 1) * elem_size], src_bytes[off .. off + elem_size]);
    }
    return out;
}

fn uniqueTyped(comptime dt: DType, heap: *Heap, hdr: *const ObjHeader) KError!Value {
    const T = dt.ElemType();
    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);
    const src = dense.payloadConst(dt);
    const len = src.len;
    if (len == 0) return array_mod.initDense(heap, dt, 0);

    // O(N) bitset path for small-range integer / sym arrays (span <= 65536 => <= 8 KiB L1 bitset, native i64 math)
    if (comptime (dt == .i16 or dt == .i32 or dt == .i64 or dt == .sym)) {
        var lo: i64 = src[0];
        var hi: i64 = src[0];
        for (src[1..]) |x| {
            const v: i64 = x;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        const diff_opt = std.math.sub(i64, hi, lo) catch null;
        if (diff_opt) |diff_i64| {
            if (diff_i64 <= 65536) {
                const nbits: usize = @intCast(diff_i64 + 1);
                const nwords: usize = (nbits + 63) >> 6;
                var stack_words: [1025]u64 = undefined;
                const words = stack_words[0..nwords];
                @memset(words, 0);

                var out_buf: std.ArrayListUnmanaged(T) = .empty;
                defer out_buf.deinit(heap.backing);
                try out_buf.ensureTotalCapacity(heap.backing, @min(len, nbits));
                for (src) |x| {
                    const off: usize = @intCast(@as(i64, x) - lo);
                    const w = &words[off >> 6];
                    const bit: u64 = @as(u64, 1) << @intCast(off & 63);
                    if ((w.* & bit) == 0) {
                        w.* |= bit;
                        out_buf.appendAssumeCapacity(x);
                    }
                }
                return array_mod.fromSlice(heap, dt, out_buf.items);
            }
        }
    }

    // Shared non-generic flat open-addressed hash table over raw canonical bit keys
    const keys = heap.backing.alloc(u64, len) catch return error.OutOfMemory;
    defer heap.backing.free(keys);
    for (src, keys) |x, *k| k.* = canonicalUniqueBits(dt, x);
    return uniqueByKeys(heap, dt, std.mem.sliceAsBytes(src), @sizeOf(T), keys);
}

fn monadNot(vm: *Vm, rhs: Value) KError!Value {
    const heap = vm.heap;
    if (rhs.isBool()) return Value.fromBool(!rhs.asBool());
    if (rhs.isInt()) return Value.fromBool(rhs.asInt() == 0);
    if (rhs.isFloat()) return Value.fromBool(rhs.asFloat() == 0.0);
    if (rhs.isChar()) return Value.fromBool(rhs.asChar() == 0);
    if (isArray(rhs)) {
        const hdr = rhs.asObj();
        if (hdr.dtype == .val) return mapListMonad(vm, .tilde, hdr);
        if (hdr.dtype == .bit) {
            return kernels.compareArrayScalar(heap, vm.pool, .equal, hdr, Value.fromBool(false), false);
        }
        if (hdr.dtype == .u8) {
            return kernels.compareArrayScalar(heap, vm.pool, .equal, hdr, Value.char(0), false);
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
        if (ndims == 0) return array_mod.initDense(heap, .val, 0);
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

fn isScalarNull(v: Value) bool {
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
        return heap.intValue(@intCast(array_mod.arrayLen(d.keys.asObj())));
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
            .dense_array, .strided_view, .range_array, .string_array => if (rhs.asObj().rank >= 2) "A" else switch (rhs.asObj().dtype) {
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
        .question => dyadFind(heap, lhs, rhs),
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

    if (g.binaryF32Resident(@intFromEnum(op), ld, rd, out, ld.len)) {
        return Value.obj(&out.header);
    }
    vm.heap.releaseHeader(&out.header);
    return null;
}

fn tryCudaBinaryScalar(vm: *Vm, op: kernels.BinaryOp, ah: *const ObjHeader, scalar: Value, swap: bool, reuse: ?*DenseHeader) KError!?Value {
    if (comptime !gpu_mod.is_gpu_host) return null;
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

    if (g.binaryScalarF32Resident(@intFromEnum(op), ad, s, swap, out, ad.len)) {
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

    if (g.broadcast2DF32Resident(@intFromEnum(op), md, vd, out, rows, cols, false, swap)) {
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
            const ns = if (op == .add) @addWithOverflow(lr.start, rr.start) else @subWithOverflow(lr.start, rr.start);
            const nd = if (op == .add) @addWithOverflow(lr.step, rr.step) else @subWithOverflow(lr.step, rr.step);
            if (ns[1] == 0 and nd[1] == 0) {
                var ok = true;
                if (lr.len > 1) {
                    const end = @as(i128, ns[0]) + @as(i128, @intCast(lr.len - 1)) * @as(i128, nd[0]);
                    if (end < std.math.minInt(i64) or end > std.math.maxInt(i64)) ok = false;
                }
                if (ok) return array_mod.initRange(heap, ns[0], nd[0], lr.len);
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
            .min => @min(lf, rf),
            .max => @max(lf, rf),
        };
        return Value.float(r);
    }
    if (lhs.isBool() and rhs.isBool() and (op == .min or op == .max)) {
        return Value.fromBool(if (op == .min) (lhs.asBool() and rhs.asBool()) else (lhs.asBool() or rhs.asBool()));
    }
    const li = try scalarToI64(lhs);
    const ri = try scalarToI64(rhs);
    if (li == value_mod.int_null or ri == value_mod.int_null) return heap.intValue(value_mod.int_null);
    const res: i64 = switch (op) {
        .add => blk: {
            const r = @addWithOverflow(li, ri);
            if (r[1] != 0) return error.Domain;
            break :blk r[0];
        },
        .sub => blk: {
            const r = @subWithOverflow(li, ri);
            if (r[1] != 0) return error.Domain;
            break :blk r[0];
        },
        .mul => blk: {
            const r = @mulWithOverflow(li, ri);
            if (r[1] != 0) return error.Domain;
            break :blk r[0];
        },
        .min => @min(li, ri),
        .max => @max(li, ri),
        .div => unreachable,
    };
    return heap.intValue(res);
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
        const a = lhs.asSym();
        const b = rhs.asSym();
        return Value.fromBool(switch (op) {
            .less => a < b,
            .more => a > b,
            .equal => a == b,
        });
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
        if (len == 0) return dtypeFamily(ah.dtype) == dtypeFamily(bh.dtype);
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
    if (lhs.isInt()) {
        const m = lhs.asInt();
        if (m == 0) return error.Domain;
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
            return heap.intValue(@intFromFloat(@floor(f / (-mf))));
        }
        return heap.intValue(try kDivMod(m, try scalarToI64(rhs)));
    }
    return table_mod.makeDict(heap, lhs, rhs);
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
    const src = dense.rawBytesConst()[heap_mod.dense_payload_offset .. heap_mod.dense_payload_offset + rlen * elem_size];
    @memcpy(dst[0..elem_size], raw[0..elem_size]);
    @memcpy(dst[elem_size..], src);
    return out;
}

/// Dyadic `#`: take (`n#x`, `-n#x`), multi-dim reshape (`2 3#x`, `0N 3#x`, `2 0N#x`),
/// callable filter (`{x>2}#x`), and dict key take (`` (`a;`b)#d ``).
fn dyadTakeReshape(vm: *Vm, lhs: Value, rhs: Value) KError!Value {
    const heap = vm.heap;
    // Callable filter: `f # x` -> `x @ & f x`
    if (lhs.tag() == .closure or lhs.tag() == .builtin) {
        const mask = try vm.callValue(lhs, &.{rhs});
        defer heap.release(mask);
        const idxs = try monadWhere(vm, mask);
        defer heap.release(idxs);
        return evalIndex(vm, rhs, &.{idxs});
    }

    if (lhs.isInt()) {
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
            if (count == 0) return array_mod.initDense(heap, .val, 0);
            if (rlen > 0 and count <= rlen) {
                if (n >= 0) return slice1D(heap, rh, 0, count);
                return slice1D(heap, rh, rlen - count, rlen);
            }
            var b = try table_mod.ValListBuilder.init(heap, count);
            errdefer b.deinit();
            const start_mod: usize = if (n >= 0 or rlen == 0) 0 else @intCast(@mod(@as(i128, @intCast(rlen)) - @as(i128, @intCast(count)), @as(i128, @intCast(rlen))));
            for (0..count) |i| {
                b.slots[i] = if (rlen == 0)
                    try array_mod.initDense(heap, rh.dtype, 0)
                else
                    try array_mod.getAxis0Item(heap, rh, (start_mod + i) % rlen);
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
        if (count == 0) return array_mod.initDense(heap, rh.dtype, 0);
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
            const nv = if (rh.dtype == .val)
                try array_mod.initDense(heap, .u8, 0)
            else
                try table_mod.nullForDType(heap, rh.dtype);
            defer heap.release(nv);
            for (0..count) |i| try writeElem(heap, od, i, nv);
            return out;
        }
        const out = try array_mod.initDense(heap, rh.dtype, count);
        errdefer heap.release(out);
        const od: *DenseHeader = @fieldParentPtr("header", out.asObj());
        if (n >= 0) {
            // Fast byte-width doubling-memcpy path for homogeneous flat contiguous arrays (e.g. `1000000#1 2 3 4`)
            const did_fast = blk: {
                if (rh.dtype == .val or rh.dtype == .bit) break :blk false;
                if (rh.kind != .dense_array and !(rh.kind == .strided_view and @as(*const heap_mod.StridedView, @fieldParentPtr("header", rh)).isContiguous())) break :blk false;
                const eb = rh.dtype.elemBytes();
                const src_b: [*]const u8 = if (rh.kind == .dense_array) b: {
                    const rd: *const DenseHeader = @fieldParentPtr("header", rh);
                    if (comptime heap_mod.is_gpu_host) {
                        if (rd.header.flags.gpu_dirty) if (heap_mod.gpu_sync_fn) |f| f(rd);
                    }
                    break :b rd.rawBytesConst() + heap_mod.dense_payload_offset;
                } else b: {
                    const sv: *const heap_mod.StridedView = @fieldParentPtr("header", rh);
                    if (comptime heap_mod.is_gpu_host) {
                        if (sv.base.header.flags.gpu_dirty) if (heap_mod.gpu_sync_fn) |f| f(sv.base);
                    }
                    break :b sv.base.rawBytesConst() + heap_mod.dense_payload_offset + sv.elem_offset * eb;
                };
                const dst_b = od.rawBytes() + heap_mod.dense_payload_offset;
                const first_b = @min(count, rlen) * eb;
                const total_b = count * eb;
                @memcpy(dst_b[0..first_b], src_b[0..first_b]);
                var filled_b: usize = first_b;
                while (filled_b < total_b) {
                    const chunk_b = @min(filled_b, total_b - filled_b);
                    @memcpy(dst_b[filled_b .. filled_b + chunk_b], dst_b[0..chunk_b]);
                    filled_b += chunk_b;
                }
                break :blk true;
            };
            if (!did_fast) {
                for (0..count) |i| {
                    const elem = try array_mod.getElement(heap, rh, i % rlen);
                    defer heap.release(elem);
                    try writeElem(heap, od, i, elem);
                }
            }
        } else {
            // Take from end (wrapping cyclically)
            const start_mod: usize = @intCast(@mod(@as(i128, @intCast(rlen)) - @as(i128, @intCast(count)), @as(i128, @intCast(rlen))));
            for (0..count) |i| {
                const elem = try array_mod.getElement(heap, rh, (start_mod + i) % rlen);
                defer heap.release(elem);
                try writeElem(heap, od, i, elem);
            }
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
        if (ndims == 2) {
            const d0 = try getIntElem(heap, lh, 0);
            const d1 = try getIntElem(heap, lh, 1);
            const rlen: usize = if (isArray(rhs)) array_mod.arrayLen(rhs.asObj()) else 1;

            if (d0 == value_mod.int_null and d1 > 0) {
                // `0N k # x`: split into chunks of length k (last chunk may be shorter!)
                const k: usize = @intCast(d1);
                const nrows = if (rlen == 0) 0 else (rlen + k - 1) / k;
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
                // `k 0N # x`: split into k chunks (remainder placed on trailing chunks per K/Growler)
                const k: usize = @intCast(d0);
                const out = try array_mod.initDense(heap, .val, k);
                errdefer heap.release(out);
                const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
                @memset(slots, Value.nil());
                const base_len = rlen / k;
                const extra = rlen % k;
                var pos: usize = 0;
                for (0..k) |r| {
                    const chunk = base_len + @as(usize, if (r >= k - extra) 1 else 0);
                    slots[r] = try slice1D(heap, rhs.asObj(), pos, pos + chunk);
                    pos += chunk;
                }
                return out;
            }
            if (d0 >= 0 and d1 >= 0) {
                const rows: usize = @intCast(d0);
                const cols: usize = @intCast(d1);
                const flat = try dyadTakeReshape(vm, try heap.intValue(@intCast(rows * cols)), rhs);
                if (rows > 0 and cols > 0 and flat.isObj() and flat.asObj().kind == .dense_array and flat.asObj().dtype.isNumeric()) {
                    const fd: *DenseHeader = @fieldParentPtr("header", flat.asObj());
                    if (fd.header.isUnique() and fd.shape == null) {
                        const meta = try heap.shape_pool.alloc(heap.backing);
                        meta.dims = @splat(0);
                        meta.dims[0] = rows;
                        meta.dims[1] = cols;
                        fd.shape = meta;
                        fd.header.rank = 2;
                        return flat;
                    }
                }
                defer heap.release(flat);
                // Non-numeric / zero-dim prototype fallback: K list-of-rows
                const out = try array_mod.initDense(heap, .val, rows);
                errdefer heap.release(out);
                const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
                @memset(slots, Value.nil());
                for (0..rows) |r| {
                    slots[r] = try slice1D(heap, flat.asObj(), r * cols, (r + 1) * cols);
                }
                return out;
            }
        }
        if (ndims >= 3 and ndims <= 8) {
            var dims: [8]usize = undefined;
            var total: usize = 1;
            var all_pos = true;
            for (0..ndims) |d| {
                const dv = try getIntElem(heap, lh, d);
                if (dv < 0) return error.Domain;
                dims[d] = @intCast(dv);
                if (dims[d] == 0) all_pos = false;
                total = std.math.mul(usize, total, dims[d]) catch return error.OutOfMemory;
            }
            const flat = try dyadTakeReshape(vm, try heap.intValue(@intCast(total)), rhs);
            if (all_pos and flat.isObj() and flat.asObj().kind == .dense_array and flat.asObj().dtype.isNumeric()) {
                const fd: *DenseHeader = @fieldParentPtr("header", flat.asObj());
                if (fd.header.isUnique() and fd.shape == null) {
                    const meta = try heap.shape_pool.alloc(heap.backing);
                    meta.dims = @splat(0);
                    @memcpy(meta.dims[0..ndims], dims[0..ndims]);
                    fd.shape = meta;
                    fd.header.rank = @intCast(ndims);
                    return flat;
                }
            }
            defer heap.release(flat);
            return buildNestedShape(heap, flat.asObj(), dims[0..ndims], 0);
        }
    }

    return error.Type;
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
        if (n >= 0) {
            const drop_n: usize = @min(rlen, @as(usize, @intCast(n)));
            return slice1D(heap, rh, drop_n, rlen);
        } else {
            const drop_n: usize = @min(rlen, @as(usize, @intCast(-n)));
            return slice1D(heap, rh, 0, rlen - drop_n);
        }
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
    if ((lhs.isSym() or (isArray(lhs) and lhs.asObj().dtype == .sym)) and isDict(rhs)) {
        return dyadDropCut(vm, rhs, lhs);
    }

    // Delete key(s) from dict: `dict _ key` (e.g. `(`a`b`c!3 4 5)_`b` -> `` `a`c!3 5 ``)
    if (isDict(lhs)) {
        const d: *const DictObj = @fieldParentPtr("header", lhs.asObj());
        const kh = d.keys.asObj();
        const vh = d.values.asObj();
        const len = array_mod.arrayLen(kh);
        var kept_k: std.ArrayListUnmanaged(Value) = .empty;
        defer {
            for (kept_k.items) |v| heap.release(v);
            kept_k.deinit(heap.backing);
        }
        var kept_v: std.ArrayListUnmanaged(Value) = .empty;
        defer {
            for (kept_v.items) |v| heap.release(v);
            kept_v.deinit(heap.backing);
        }
        for (0..len) |i| {
            const k = try array_mod.getElement(heap, kh, i);
            errdefer heap.release(k);
            var drop_this = false;
            if (isArray(rhs)) {
                const rh = rhs.asObj();
                for (0..array_mod.arrayLen(rh)) |j| {
                    const rk = try array_mod.getElement(heap, rh, j);
                    defer heap.release(rk);
                    if (try deepMatch(heap, k, rk)) {
                        drop_this = true;
                        break;
                    }
                }
            } else {
                drop_this = try deepMatch(heap, k, rhs);
            }
            if (!drop_this) {
                const v = try array_mod.getElement(heap, vh, i);
                try kept_k.append(heap.backing, k);
                try kept_v.append(heap.backing, v);
            } else {
                heap.release(k);
            }
        }
        const nk = try array_mod.initDense(heap, .val, kept_k.items.len);
        errdefer heap.release(nk);
        for (kept_k.items, @as(*DenseHeader, @fieldParentPtr("header", nk.asObj())).payloadMut(.val)) |x, *dst| dst.* = heap.retain(x);
        const tk = if (kept_k.items.len == 0) blk: {
            heap.release(nk);
            break :blk try array_mod.initDense(heap, kh.dtype, 0);
        } else try table_mod.tightenList(heap, nk);
        errdefer heap.release(tk);

        const nv = try array_mod.initDense(heap, .val, kept_v.items.len);
        errdefer heap.release(nv);
        for (kept_v.items, @as(*DenseHeader, @fieldParentPtr("header", nv.asObj())).payloadMut(.val)) |x, *dst| dst.* = heap.retain(x);
        const tv = if (kept_v.items.len == 0) blk: {
            heap.release(nv);
            break :blk try array_mod.initDense(heap, vh.dtype, 0);
        } else try table_mod.tightenList(heap, nv);
        defer heap.release(tv);
        defer heap.release(tk);
        const out_d = try heap.allocDict(tk, tv);
        return Value.obj(&out_d.header);
    }

    // Cut `indices _ x`
    if (isArray(lhs) and lhs.asObj().dtype.isSignedInt() and isArray(rhs)) {
        const lh = lhs.asObj();
        const rh = rhs.asObj();
        const ncuts = array_mod.arrayLen(lh);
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
            } else if (lh.dtype == .u8 and rhs.isChar()) {
                excl[rhs.asChar()] = true;
            } else if (lh.dtype == .i8 and rhs.isInt()) {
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
                if (canonicalValueKey(e)) |k| try excl_set.put(heap.backing, k, {});
            }
        } else {
            if (canonicalValueKey(rhs)) |k| try excl_set.put(heap.backing, k, {});
        }

        var kept: std.ArrayListUnmanaged(Value) = .empty;
        defer {
            for (kept.items) |it| heap.release(it);
            kept.deinit(heap.backing);
        }
        for (0..llen) |i| {
            const e = try array_mod.getElement(heap, lh, i);
            errdefer heap.release(e);
            const key = canonicalValueKey(e) orelse return error.Type;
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
            if (rh.dtype == .val) return mapCastList(vm, lhs, rh);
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

fn dyadFind(heap: *Heap, lhs: Value, rhs: Value) KError!Value {
    // Dict inverse find: `dict ? val` -> key matching `val` (or null key on miss)
    if (isDict(lhs)) {
        const d: *const DictObj = @fieldParentPtr("header", lhs.asObj());
        const idxs = try dyadFind(heap, d.values, rhs);
        defer heap.release(idxs);
        if (isArray(idxs)) {
            return indexArrayByArray(heap, d.keys.asObj(), idxs.asObj());
        }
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
        // Portable 2x-unrolled `@Vector` scan for typed numeric / char / sym arrays (returns `0N` on miss)
        if ((lh.dtype == .f64 or lh.dtype == .f32) and (rhs.isFloat() or rhs.isInt())) {
            const target64 = try scalarToF64(rhs);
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
        if (lh.dtype.isSignedInt() and rhs.isInt()) {
            const target = rhs.asInt();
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
        if (lh.dtype == .u8 and rhs.isChar()) {
            if (array_mod.contiguousSlice(.u8, lh)) |hay| {
                if (std.mem.indexOfScalar(u8, hay, rhs.asChar())) |idx| return heap.intValue(@intCast(idx));
                return heap.intValue(value_mod.int_null);
            }
        }
        if (lh.dtype == .sym and rhs.isSym()) {
            if (array_mod.contiguousSlice(.sym, lh)) |hay| {
                if (std.mem.indexOfScalar(u32, hay, rhs.asSym())) |idx| return heap.intValue(@intCast(idx));
                return heap.intValue(value_mod.int_null);
            }
        }
        for (0..llen) |i| {
            const e = try array_mod.getElement(heap, lh, i);
            defer heap.release(e);
            if (try deepMatch(heap, e, rhs)) return heap.intValue(@intCast(i));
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

    // O(N + M) canonical-key hash path for 1D mixed numeric vector lookup (`i32 ? i64`, `f32 ? f64`, etc.)
    if (lh.rank == 1 and rh.rank == 1 and lh.dtype.isNumeric() and rh.dtype.isNumeric() and llen >= 16 and rlen >= 8) {
        var map = try FlatHashMapU64.init(heap.backing, llen);
        defer map.deinit(heap.backing);
        var all_keyed = true;
        for (0..llen) |i| {
            const e = try array_mod.getElement(heap, lh, i);
            defer heap.release(e);
            if (canonicalValueKey(e)) |k| {
                _ = try map.getOrPut(heap.backing, k, @intCast(i));
            } else {
                all_keyed = false;
                break;
            }
        }
        if (all_keyed) {
            for (0..rlen) |qi| {
                const q = try array_mod.getElement(heap, rh, qi);
                defer heap.release(q);
                if (canonicalValueKey(q)) |k| {
                    dst[qi] = if (map.get(k)) |hit| @as(i64, hit) else value_mod.int_null;
                } else {
                    dst[qi] = value_mod.int_null;
                }
            }
            return out;
        }
    }

    for (0..rlen) |qi| {
        const q = try array_mod.getAxis0Item(heap, rh, qi);
        defer heap.release(q);
        var hit: i64 = value_mod.int_null;
        for (0..llen) |i| {
            const e = try array_mod.getAxis0Item(heap, lh, i);
            defer heap.release(e);
            if (try deepMatch(heap, e, q)) {
                hit = @intCast(i);
                break;
            }
        }
        dst[qi] = hit;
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
    if (idx.isInt()) {
        var i = idx.asInt();
        const len = array_mod.axis0Len(hdr);
        if (wrap_neg and i < 0 and i != value_mod.int_null) i += @intCast(len);
        if (i < 0 or @as(usize, @intCast(i)) >= len) return table_mod.nullForDType(heap, hdr.dtype);
        return array_mod.getAxis0Item(heap, hdr, @intCast(i));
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
            var ii = try scalarToI64(iv);
            if (wrap_neg and ii < 0 and ii != value_mod.int_null) ii += @intCast(slen);
            if (ii < 0 or @as(usize, @intCast(ii)) >= slen) {
                slots[k] = try table_mod.nullForDType(heap, src.dtype);
            } else {
                slots[k] = try array_mod.getAxis0Item(heap, src, @intCast(ii));
            }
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
    if (ilen == 0) {
        const empty = try heap.allocStringArray(0, 0);
        return Value.obj(&empty.header);
    }
    const slen = sa.len;
    const slen_i64: i64 = @intCast(slen);
    var total_bytes: usize = 0;

    if (array_mod.contiguousSlice(.i32, idx)) |i32s| {
        for (i32s) |raw_i| {
            var ii: i64 = raw_i;
            if (wrap_neg and ii < 0) ii += slen_i64;
            if (ii < 0 or @as(usize, @intCast(ii)) >= slen) return null;
            const u: usize = @intCast(ii);
            total_bytes += sa.offsets[u + 1] - sa.offsets[u];
        }
        const out_sa = try heap.allocStringArray(ilen, total_bytes);
        var bpos: usize = 0;
        out_sa.offsets[0] = 0;
        for (i32s, 0..) |raw_i, k| {
            var ii: i64 = raw_i;
            if (wrap_neg and ii < 0) ii += slen_i64;
            const s = sa.sliceAt(@intCast(ii));
            if (s.len > 0) {
                @memcpy(out_sa.bytes[bpos .. bpos + s.len], s);
                bpos += s.len;
            }
            out_sa.offsets[k + 1] = @intCast(bpos);
        }
        return Value.obj(&out_sa.header);
    }

    var ibuf: [kernels.chunk_len]i64 = undefined;
    var base: usize = 0;
    while (base < ilen) : (base += kernels.chunk_len) {
        const cnt = @min(kernels.chunk_len, ilen - base);
        kernels.loadChunk(i64, idx, base, ibuf[0..cnt]);
        for (ibuf[0..cnt]) |raw_i| {
            var ii = raw_i;
            if (wrap_neg and ii < 0 and ii != value_mod.int_null) ii += slen_i64;
            if (ii < 0 or @as(usize, @intCast(ii)) >= slen) return null;
            const u: usize = @intCast(ii);
            total_bytes += sa.offsets[u + 1] - sa.offsets[u];
        }
    }
    const out_sa = try heap.allocStringArray(ilen, total_bytes);
    var bpos: usize = 0;
    out_sa.offsets[0] = 0;
    base = 0;
    while (base < ilen) : (base += kernels.chunk_len) {
        const cnt = @min(kernels.chunk_len, ilen - base);
        kernels.loadChunk(i64, idx, base, ibuf[0..cnt]);
        for (ibuf[0..cnt], 0..) |raw_i, j| {
            var ii = raw_i;
            if (wrap_neg and ii < 0 and ii != value_mod.int_null) ii += slen_i64;
            const s = sa.sliceAt(@intCast(ii));
            if (s.len > 0) {
                @memcpy(out_sa.bytes[bpos .. bpos + s.len], s);
                bpos += s.len;
            }
            out_sa.offsets[base + j + 1] = @intCast(bpos);
        }
    }
    return Value.obj(&out_sa.header);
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

    // Ensure host-coherent if `src_dense` is GPU-dirty before raw row byte copies
    if (comptime heap_mod.is_gpu_host) {
        if (src_dense.header.flags.gpu_dirty) {
            if (heap_mod.gpu_sync_fn) |f| f(src_dense);
        }
    }
    const row_bytes = cols * src_dense.header.dtype.elemBytes();
    const src_bytes = src_dense.rawBytesConst() + heap_mod.dense_payload_offset;
    const dst_bytes = out.rawBytes() + heap_mod.dense_payload_offset;
    const rows_i64: i64 = @intCast(rows);

    for (0..ilen) |k| {
        const iv = try array_mod.getElement(heap, idx, k);
        defer heap.release(iv);
        var ii = try scalarToI64(iv);
        if (wrap_neg and ii < 0 and ii != value_mod.int_null) ii += rows_i64;
        if (ii < 0 or @as(usize, @intCast(ii)) >= rows) {
            heap.releaseHeader(&out.header);
            return null;
        }
        const r: usize = @intCast(ii);
        @memcpy(dst_bytes[k * row_bytes .. (k + 1) * row_bytes], src_bytes[r * row_bytes .. (r + 1) * row_bytes]);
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
    const slen = s_slice.len;
    const slen_i64: i64 = @intCast(slen);
    for (i_slice, dst) |raw_i, *d| {
        var ii: i64 = @intCast(raw_i);
        if (wrap_neg and ii < 0 and ii != value_mod.int_null) ii += slen_i64;
        if (@as(u64, @bitCast(ii)) < slen) {
            d.* = s_slice[@intCast(ii)];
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
    const cnt = end - start;
    if (idx_is_i64) {
        const i_slice = @as([*]const i64, @ptrCast(@alignCast(idx_bytes)))[start..end];
        return switch (elem_bytes) {
            1 => gatherByWidth(u8, i64, src_bytes[0..slen], i_slice, dst_bytes[start..end], wrap_neg, if (has_fill) @as(u8, @truncate(fill_u64)) else null),
            2 => gatherByWidth(u16, i64, @as([*]const u16, @ptrCast(@alignCast(src_bytes)))[0..slen], i_slice, @as([*]u16, @ptrCast(@alignCast(dst_bytes)))[start..end], wrap_neg, if (has_fill) @as(u16, @truncate(fill_u64)) else null),
            4 => gatherByWidth(u32, i64, @as([*]const u32, @ptrCast(@alignCast(src_bytes)))[0..slen], i_slice, @as([*]u32, @ptrCast(@alignCast(dst_bytes)))[start..end], wrap_neg, if (has_fill) @as(u32, @truncate(fill_u64)) else null),
            else => gatherByWidth(u64, i64, @as([*]const u64, @ptrCast(@alignCast(src_bytes)))[0..slen], i_slice, @as([*]u64, @ptrCast(@alignCast(dst_bytes)))[start..end], wrap_neg, if (has_fill) fill_u64 else null),
        };
    }
    _ = cnt;
    const i_slice = @as([*]const i32, @ptrCast(@alignCast(idx_bytes)))[start..end];
    return switch (elem_bytes) {
        1 => gatherByWidth(u8, i32, src_bytes[0..slen], i_slice, dst_bytes[start..end], wrap_neg, if (has_fill) @as(u8, @truncate(fill_u64)) else null),
        2 => gatherByWidth(u16, i32, @as([*]const u16, @ptrCast(@alignCast(src_bytes)))[0..slen], i_slice, @as([*]u16, @ptrCast(@alignCast(dst_bytes)))[start..end], wrap_neg, if (has_fill) @as(u16, @truncate(fill_u64)) else null),
        4 => gatherByWidth(u32, i32, @as([*]const u32, @ptrCast(@alignCast(src_bytes)))[0..slen], i_slice, @as([*]u32, @ptrCast(@alignCast(dst_bytes)))[start..end], wrap_neg, if (has_fill) @as(u32, @truncate(fill_u64)) else null),
        else => gatherByWidth(u64, i32, @as([*]const u64, @ptrCast(@alignCast(src_bytes)))[0..slen], i_slice, @as([*]u64, @ptrCast(@alignCast(dst_bytes)))[start..end], wrap_neg, if (has_fill) fill_u64 else null),
    };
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
    // O(ilen) closed-form gather on `RangeArray` (`(!N)[idx]` -> `start + ii * step`)
    if (src.kind == .range_array) {
        const ra: *const heap_mod.RangeArray = @fieldParentPtr("header", src);
        const out = try array_mod.initDense(heap, .i64, ilen);
        errdefer heap.release(out);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
        const slen_i64: i64 = @intCast(slen);
        var ibuf: [kernels.chunk_len]i64 = undefined;
        var base: usize = 0;
        while (base < ilen) : (base += kernels.chunk_len) {
            const cnt = @min(kernels.chunk_len, ilen - base);
            kernels.loadChunk(i64, idx, base, ibuf[0..cnt]);
            for (ibuf[0..cnt], dst[base .. base + cnt]) |raw_i, *d| {
                var ii = raw_i;
                if (wrap_neg and ii < 0 and ii != value_mod.int_null) ii += slen_i64;
                if (@as(u64, @bitCast(ii)) < slen) {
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
            const slen_i64: i64 = @intCast(slen);
            var ibuf: [kernels.chunk_len]i64 = undefined;
            var base: usize = 0;
            while (base < ilen) : (base += kernels.chunk_len) {
                const cnt = @min(kernels.chunk_len, ilen - base);
                kernels.loadChunk(i64, idx, base, ibuf[0..cnt]);
                for (ibuf[0..cnt], 0..) |raw_i, j| {
                    var ii = raw_i;
                    if (wrap_neg and ii < 0 and ii != value_mod.int_null) ii += slen_i64;
                    if (@as(u64, @bitCast(ii)) < slen and array_mod.bitGet(src_words, @intCast(ii))) {
                        array_mod.bitSet(dst_words, base + j, true);
                    }
                }
            }
            return out;
        }
        return null;
    }

    if (src.kind != .dense_array and src.kind != .strided_view) return null;
    if (src.kind == .strided_view) {
        const v: *const heap_mod.StridedView = @fieldParentPtr("header", src);
        if (v.header.rank != 1 or v.strides[0] != 1) return null;
    }

    if (comptime heap_mod.is_gpu_host) {
        const base_d: *const DenseHeader = if (src.kind == .dense_array)
            @fieldParentPtr("header", src)
        else
            @as(*const heap_mod.StridedView, @fieldParentPtr("header", src)).base;
        if (base_d.header.flags.gpu_dirty) {
            if (heap_mod.gpu_sync_fn) |f| f(base_d);
        }
    }

    const eb: u8 = switch (src.dtype) {
        .u8, .i8 => 1,
        .i16, .f16, .bf16 => 2,
        .i32, .f32, .sym => 4,
        .i64, .f64 => 8,
        else => return null,
    };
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

    const src_bytes: [*]const u8 = if (src.kind == .dense_array)
        @as(*const DenseHeader, @fieldParentPtr("header", src)).rawBytesConst() + heap_mod.dense_payload_offset
    else blk: {
        const v: *const heap_mod.StridedView = @fieldParentPtr("header", src);
        break :blk v.base.rawBytesConst() + heap_mod.dense_payload_offset + v.elem_offset * eb;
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
            if (i > start) try out.appendSlice(allocator, bytes[start..i]);
            switch (b) {
                '"' => try out.appendSlice(allocator, "\\\""),
                '\\' => try out.appendSlice(allocator, "\\\\"),
                '\n' => try out.appendSlice(allocator, "\\n"),
                '\r' => try out.appendSlice(allocator, "\\r"),
                '\t' => try out.appendSlice(allocator, "\\t"),
                else => {
                    var buf: [6]u8 = undefined;
                    const s = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{b}) catch unreachable;
                    try out.appendSlice(allocator, s);
                },
            }
            start = i + 1;
        }
    }
    if (start < bytes.len) try out.appendSlice(allocator, bytes[start..]);
    try out.append(allocator, '"');
}

inline fn writeJsonInt(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), v: i64) KError!void {
    if (v == value_mod.int_null) {
        try out.appendSlice(alloc, "null");
    } else {
        var buf: [32]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable;
        try out.appendSlice(alloc, s);
    }
}

inline fn writeJsonFloat(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), f: f64) KError!void {
    if (!std.math.isFinite(f)) {
        try out.appendSlice(alloc, "null");
    } else {
        var buf: [64]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable;
        try out.appendSlice(alloc, s);
    }
}

fn writeJsonDenseCell(vm: *Vm, out: *std.ArrayListUnmanaged(u8), col: *const DenseHeader, idx: usize) KError!void {
    const alloc = vm.allocator;
    switch (col.header.dtype) {
        .bit => try out.appendSlice(alloc, if (array_mod.bitGet(col.payloadConst(.bit), idx)) "true" else "false"),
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
        .nil => try out.appendSlice(alloc, "null"),
        .bool => try out.appendSlice(alloc, if (val.asBool()) "true" else "false"),
        .char => try writeJsonEscapedStr(alloc, out, &.{val.asChar()}),
        .sym => try writeJsonEscapedStr(alloc, out, vm.symbols.nameOf(val.asSym())),
        .int => {
            const v = val.asInt();
            if (v == value_mod.int_null) {
                try out.appendSlice(alloc, "null");
            } else {
                var buf: [32]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable;
                try out.appendSlice(alloc, s);
            }
        },
        .float, .float32 => {
            const f = val.asFloat();
            if (!std.math.isFinite(f)) {
                try out.appendSlice(alloc, "null");
            } else {
                var buf: [64]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable;
                try out.appendSlice(alloc, s);
            }
        },
        .obj => {
            const hdr = val.asObj();
            if (hdr.kind == .dict) {
                const d: *const DictObj = @fieldParentPtr("header", hdr);
                const kh = d.keys.asObj();
                const vh = d.values.asObj();
                const n = array_mod.arrayLen(kh);
                try out.append(alloc, '{');
                for (0..n) |i| {
                    if (i > 0) try out.append(alloc, ',');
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
                    try out.append(alloc, ':');
                    const v = try array_mod.getElement(heap, vh, i);
                    defer heap.release(v);
                    try writeJsonRec(vm, out, v);
                }
                try out.append(alloc, '}');
                return;
            }
            if (hdr.kind == .table) {
                const t: *const TableObj = @fieldParentPtr("header", hdr);
                const ncols = array_mod.arrayLen(t.columns.asObj());
                const nrows = table_mod.tableRowCount(t);
                try out.append(alloc, '[');
                if (nrows == 0 or ncols == 0) {
                    if (ncols == 0) {
                        for (0..nrows) |r| {
                            if (r > 0) try out.append(alloc, ',');
                            try out.appendSlice(alloc, "{}");
                        }
                    }
                    try out.append(alloc, ']');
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
                    if (r > 0) try out.append(alloc, ',');
                    for (0..ncols) |c| {
                        const sp = spans[c];
                        try out.appendSlice(alloc, pbytes[sp.off .. sp.off + sp.len]);
                        const ch = cols[c];
                        if (ch.kind == .string_array) {
                            const sa: *const heap_mod.StringArray = @fieldParentPtr("header", ch);
                            try writeJsonEscapedStr(alloc, out, sa.sliceAt(r));
                        } else {
                            try writeJsonDenseCell(vm, out, @fieldParentPtr("header", ch), r);
                        }
                    }
                    try out.append(alloc, '}');
                }
                try out.append(alloc, ']');
                return;
            }
            if (hdr.kind == .string_array) {
                const sa: *const heap_mod.StringArray = @fieldParentPtr("header", hdr);
                try out.append(alloc, '[');
                for (0..sa.len) |i| {
                    if (i > 0) try out.append(alloc, ',');
                    try writeJsonEscapedStr(alloc, out, sa.sliceAt(i));
                }
                try out.append(alloc, ']');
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
                try out.append(alloc, '[');
                for (0..dense.len) |i| {
                    if (i > 0) try out.append(alloc, ',');
                    try writeJsonDenseCell(vm, out, dense, i);
                }
                try out.append(alloc, ']');
                return;
            }
            const n = array_mod.axis0Len(hdr);
            try out.append(alloc, '[');
            for (0..n) |i| {
                if (i > 0) try out.append(alloc, ',');
                const elem = try array_mod.getAxis0Item(heap, hdr, i);
                defer heap.release(elem);
                try writeJsonRec(vm, out, elem);
            }
            try out.append(alloc, ']');
        },
        else => try out.appendSlice(alloc, "null"),
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn tryRangeScalarOp(
    heap: *Heap,
    op: kernels.BinaryOp,
    r: *const heap_mod.RangeArray,
    sc: i64,
    sc_on_left: bool,
) KError!?Value {
    if (sc == value_mod.int_null) return null;
    switch (op) {
        .add => {
            const s = @addWithOverflow(r.start, sc);
            if (s[1] != 0) return null;
            if (r.len > 1) {
                const end = @as(i128, s[0]) + @as(i128, @intCast(r.len - 1)) * @as(i128, r.step);
                if (end < std.math.minInt(i64) or end > std.math.maxInt(i64)) return null;
            }
            return try array_mod.initRange(heap, s[0], r.step, r.len);
        },
        .sub => {
            const new_start = if (sc_on_left) @subWithOverflow(sc, r.start) else @subWithOverflow(r.start, sc);
            if (new_start[1] != 0) return null;
            const new_step = if (sc_on_left) @subWithOverflow(@as(i64, 0), r.step) else .{ r.step, @as(u1, 0) };
            if (new_step[1] != 0) return null;
            if (r.len > 1) {
                const end = @as(i128, new_start[0]) + @as(i128, @intCast(r.len - 1)) * @as(i128, new_step[0]);
                if (end < std.math.minInt(i64) or end > std.math.maxInt(i64)) return null;
            }
            return try array_mod.initRange(heap, new_start[0], new_step[0], r.len);
        },
        .mul => {
            const new_start = @mulWithOverflow(r.start, sc);
            const new_step = @mulWithOverflow(r.step, sc);
            if (new_start[1] != 0 or new_step[1] != 0) return null;
            if (r.len > 1) {
                const end = @as(i128, new_start[0]) + @as(i128, @intCast(r.len - 1)) * @as(i128, new_step[0]);
                if (end < std.math.minInt(i64) or end > std.math.maxInt(i64)) return null;
            }
            return try array_mod.initRange(heap, new_start[0], new_step[0], r.len);
        },
        else => return null,
    }
}

fn getIntElem(heap: *Heap, hdr: *const ObjHeader, idx: usize) KError!i64 {
    const e = try array_mod.getElement(heap, hdr, idx);
    defer heap.release(e);
    if (!e.isInt()) return error.Type;
    return e.asInt();
}

fn slice1D(heap: *Heap, hdr: *const ObjHeader, start: usize, end: usize) KError!Value {
    const count = end - start;
    if (count == 0) return array_mod.initDense(heap, hdr.dtype, 0);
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
        .int => @floatFromInt(v.asInt()),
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
        const alen = array_mod.arrayLen(da.keys.asObj());
        const blen = array_mod.arrayLen(db.keys.asObj());
        var keys_list: std.ArrayListUnmanaged(Value) = .empty;
        defer {
            for (keys_list.items) |v| heap.release(v);
            keys_list.deinit(heap.backing);
        }
        var vals_list: std.ArrayListUnmanaged(Value) = .empty;
        defer {
            for (vals_list.items) |v| heap.release(v);
            vals_list.deinit(heap.backing);
        }
        for (0..alen) |i| {
            const k = try array_mod.getElement(heap, da.keys.asObj(), i);
            errdefer heap.release(k);
            const va = try array_mod.getAxis0Item(heap, da.values.asObj(), i);
            errdefer heap.release(va);
            const out_v = if (try table_mod.dictFindKey(heap, db, k)) |bi| blk: {
                const vb = try array_mod.getAxis0Item(heap, db.values.asObj(), bi);
                defer heap.release(vb);
                defer heap.release(va);
                break :blk try evalDyad(vm, verb, va, vb);
            } else va;
            errdefer heap.release(out_v);
            try keys_list.append(heap.backing, k);
            try vals_list.append(heap.backing, out_v);
        }
        for (0..blen) |i| {
            const k = try array_mod.getElement(heap, db.keys.asObj(), i);
            errdefer heap.release(k);
            if ((try table_mod.dictFindKey(heap, da, k)) == null) {
                const vb = try array_mod.getAxis0Item(heap, db.values.asObj(), i);
                errdefer heap.release(vb);
                try keys_list.append(heap.backing, k);
                try vals_list.append(heap.backing, vb);
            } else {
                heap.release(k);
            }
        }
        const n = keys_list.items.len;
        var kb = try table_mod.ValListBuilder.init(heap, n);
        errdefer kb.deinit();
        for (keys_list.items, 0..) |k, i| kb.slots[i] = heap.retain(k);
        const tk = try kb.finishTighten();
        defer heap.release(tk);
        var vb_b = try table_mod.ValListBuilder.init(heap, n);
        errdefer vb_b.deinit();
        for (vals_list.items, 0..) |v, i| vb_b.slots[i] = heap.retain(v);
        const tv = try vb_b.finishTighten();
        defer heap.release(tv);
        const out_d = try heap.allocDict(tk, tv);
        return Value.obj(&out_d.header);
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

fn compareTableRows(heap: *Heap, cols: []const Value, r1: usize, r2: usize) std.math.Order {
    for (cols) |col| {
        const a = array_mod.getAxis0Item(heap, col.asObj(), r1) catch return .eq;
        defer heap.release(a);
        const b = array_mod.getAxis0Item(heap, col.asObj(), r2) catch return .eq;
        defer heap.release(b);
        const ord = compareValuesLex(heap, a, b);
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
    const Ctx = struct { heap: *Heap, cols: []const Value };
    const ctx = Ctx{ .heap = heap, .cols = cols };
    try mergeSortIndicesBy(heap, dst, ascending, @ptrCast(&ctx), struct {
        fn cmp(raw: *const anyopaque, a: usize, b: usize) std.math.Order {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            return compareTableRows(c.heap, c.cols, a, b);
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
