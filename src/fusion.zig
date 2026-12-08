const std = @import("std");
const heap_mod = @import("heap.zig");
const value_mod = @import("value.zig");
const array_mod = @import("array.zig");
const kernels = @import("kernels.zig");
const blas_mod = @import("blas.zig");
const morsel_mod = @import("morsel.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const DType = heap_mod.DType;
const Heap = heap_mod.Heap;
const ObjHeader = heap_mod.ObjHeader;
const DenseHeader = heap_mod.DenseHeader;
const MorselPool = morsel_mod.MorselPool;

pub const max_nodes: usize = 16;
pub const max_inputs: usize = 8;
pub const tile_len: usize = 256;

pub const FusedOp = enum(u8) {
    // Leaves
    input = 0, // a = input index (0..num_inputs-1)
    const_f64 = 1, // a = const index in plan.consts (0..num_consts-1)

    // Binary elementwise (a = lhs node idx, b = rhs node idx)
    add = 2,
    sub = 3,
    mul = 4,
    div = 5,
    min = 6,
    max = 7,

    // Unary elementwise (a = arg node idx)
    neg = 8,
    exp = 9,
    log = 10,
    sin = 11,
    cos = 12,
    tanh = 13,
    sqrt = 14,

    // Scalar-LHS float NaN fill (`a ^ b` where `a` is scalar, replaces NaN in `b` with `a`)
    fill = 15,
};

pub const FusedNode = packed struct(u32) {
    op: FusedOp,
    a: u8,
    b: u8,
    pad: u8 = 0,
};

pub const FusedReduce = enum(u8) {
    none = 0,
    sum = 1,
    min = 2,
    max = 3,
};

pub const FusedPlan = struct {
    nodes: [max_nodes]FusedNode = undefined,
    node_count: u8 = 0,
    num_inputs: u8 = 0,
    num_consts: u8 = 0,
    reduce: FusedReduce = .none,
    /// Bitmask of `gpu_mod.UnaryOp` (0=exp, 1=log, 2=sin, 3=cos, 4=tanh, 5=sqrt) referenced via global math names.
    math_mask: u8 = 0,
    /// True if any transcendental/sqrt op is present (used for Apple Metal auto-dispatch heuristic).
    has_transcendental: bool = false,
    /// Interned symbol IDs for each global math name referenced in `math_mask` (for O(1) shadow guard).
    math_syms: [6]u32 = @splat(0),
    /// Scalar constant pool (indexed by `const_f64.a`). Kept out of the structural hash so changing
    /// scalar constants reuses the exact same compiled GPU/TPU kernel!
    consts: [max_nodes]f64 = @splat(0),
    /// Bitmask indicating which `consts[i]` originated from an integer literal (for exact K fallback typing).
    const_is_int: u16 = 0,
    /// Bitmask indicating which `consts[i]` originated from a `float32` literal (for exact K fallback typing).
    const_is_f32: u16 = 0,
    /// FNV-1a structural hash of `(nodes[0..node_count], num_inputs, reduce)` for GPU/TPU kernel caching.
    hash: u64 = 0,

    pub fn computeHash(self: *FusedPlan) void {
        var h: u64 = 0xcbf29ce484222325;
        const prime: u64 = 0x100000001b3;
        h = (h ^ self.node_count) *% prime;
        h = (h ^ self.num_inputs) *% prime;
        h = (h ^ self.num_consts) *% prime;
        h = (h ^ @intFromEnum(self.reduce)) *% prime;
        for (self.nodes[0..self.node_count]) |n| {
            const raw: u32 = @bitCast(n);
            h = (h ^ (raw & 0xff)) *% prime;
            h = (h ^ ((raw >> 8) & 0xff)) *% prime;
            h = (h ^ ((raw >> 16) & 0xff)) *% prime;
        }
        self.hash = h;
    }

    pub fn allConstsFitF32(self: *const FusedPlan) bool {
        for (self.consts[0..self.num_consts]) |c| {
            if (std.math.isFinite(c) and @abs(c) > std.math.floatMax(f32)) return false;
        }
        return true;
    }
};

pub const InputKind = enum(u8) {
    scalar,
    array,
    bcast_axis0, // 1D array of length `rows` broadcast across columns of a 2D (rows, cols) expression
};

pub const AnalyzedInputs = struct {
    work_dt: DType, // .f32 or .f64
    len: usize,
    rows: usize,
    cols: usize,
    is_2d: bool,
    out_rank: u8 = 1,
    out_dims: [heap_mod.max_rank]usize = @splat(0),
    all_dense_f32: bool,
    any_gpu_cached: bool,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    kinds: [max_inputs]InputKind,
    scalars: [max_inputs]f64,
    headers: [max_inputs]?*const ObjHeader,
    denses: [max_inputs]?*const DenseHeader,

    pub fn outDimsSlice(self: *const AnalyzedInputs) ?[]const usize {
        return if (self.out_rank >= 2) self.out_dims[0..self.out_rank] else null;
    }
};

/// Inspects runtime input values for `plan`. Returns `null` if any input is incompatible with
/// float-domain fusion (e.g. dicts, nested `.val` lists, integer arrays, mismatched shapes, or all scalars),
/// in which case the caller seamlessly runs the exact K fallback.
pub fn analyzeInputs(plan: *const FusedPlan, inputs: []const Value) ?AnalyzedInputs {
    if (inputs.len != plan.num_inputs or plan.num_inputs == 0 or plan.node_count == 0) return null;

    var res = AnalyzedInputs{
        .work_dt = .f32,
        .len = 0,
        .rows = 0,
        .cols = 0,
        .is_2d = false,
        .all_dense_f32 = true,
        .any_gpu_cached = false,
        .scalar_mask = 0,
        .bcast_axis0_mask = 0,
        .kinds = @splat(.scalar),
        .scalars = @splat(0.0),
        .headers = @splat(null),
        .denses = @splat(null),
    };

    if (!plan.allConstsFitF32()) res.work_dt = .f64;

    var has_array = false;
    var max_rank_seen: u8 = 0;
    var target_dims: [heap_mod.max_rank]usize = @splat(0);

    // Pass 1: classify each input as scalar or float array and find target shape (highest rank).
    for (inputs, 0..) |v, i| {
        if (v.isObj()) {
            const hdr = v.asObj();
            if (hdr.kind != .dense_array and hdr.kind != .strided_view and hdr.kind != .range_array) return null;
            if (!hdr.dtype.isFloat()) return null;
            if (hdr.dtype == .f64) res.work_dt = .f64;
            if (hdr.kind != .dense_array or hdr.dtype != .f32) {
                res.all_dense_f32 = false;
            } else {
                const dh: *const DenseHeader = @fieldParentPtr("header", hdr);
                res.denses[i] = dh;
                if (hdr.flags.gpu_cached) res.any_gpu_cached = true;
            }
            res.headers[i] = hdr;
            has_array = true;

            var scratch: [1]usize = undefined;
            const dims = array_mod.arrayDims(hdr, &scratch);
            if (dims.len > heap_mod.max_rank) return null;
            if (dims.len > max_rank_seen) {
                max_rank_seen = @intCast(dims.len);
                @memcpy(target_dims[0..dims.len], dims);
            } else if (dims.len == max_rank_seen) {
                if (!std.mem.eql(usize, target_dims[0..dims.len], dims)) return null;
            }
        } else if (v.isFloat()) {
            const f = v.asFloat();
            if (std.math.isFinite(f) and @abs(f) > std.math.floatMax(f32)) res.work_dt = .f64;
            res.scalars[i] = f;
            res.scalar_mask |= (@as(u8, 1) << @intCast(i));
        } else if (v.isInt()) {
            const iv = v.asInt();
            if (iv == value_mod.int_null) return null;
            if (iv < std.math.minInt(i32) or iv > std.math.maxInt(i32)) res.work_dt = .f64;
            res.scalars[i] = @floatFromInt(iv);
            res.scalar_mask |= (@as(u8, 1) << @intCast(i));
        } else if (v.isBool()) {
            res.scalars[i] = if (v.asBool()) 1.0 else 0.0;
            res.scalar_mask |= (@as(u8, 1) << @intCast(i));
        } else {
            return null;
        }
    }

    if (!has_array) return null;
    if (res.work_dt != .f32) res.all_dense_f32 = false;

    // Validate `.fill` (`a ^ b`): LHS must be scalar (list-LHS `^` is K `except` and must fall back).
    for (plan.nodes[0..plan.node_count]) |nd| {
        if (nd.op == .fill) {
            const lhs = plan.nodes[nd.a];
            const lhs_is_scalar = (lhs.op == .const_f64) or
                (lhs.op == .input and (res.scalar_mask & (@as(u8, 1) << @intCast(lhs.a))) != 0);
            if (!lhs_is_scalar) return null;
        }
    }

    // Pass 2: validate conformability across all array inputs (supports rank 1..max_rank with leading-axes broadcast).
    res.out_rank = max_rank_seen;
    res.out_dims = target_dims;
    if (max_rank_seen >= 2) {
        const cols = target_dims[max_rank_seen - 1];
        var rows: usize = 1;
        for (target_dims[0 .. max_rank_seen - 1]) |d| rows *= d;
        res.is_2d = true;
        res.rows = rows;
        res.cols = cols;
        res.len = rows * cols;
        for (inputs, 0..) |_, i| {
            const hdr = res.headers[i] orelse continue;
            var scratch: [1]usize = undefined;
            const dims = array_mod.arrayDims(hdr, &scratch);
            if (dims.len == max_rank_seen and std.mem.eql(usize, dims, target_dims[0..max_rank_seen])) {
                res.kinds[i] = .array;
            } else if (dims.len == max_rank_seen - 1 and rows > 0 and cols > 0 and std.mem.eql(usize, dims, target_dims[0 .. max_rank_seen - 1])) {
                // K leading-axes broadcast: `(..., M, N) op (..., M)`
                res.kinds[i] = .bcast_axis0;
                res.bcast_axis0_mask |= (@as(u8, 1) << @intCast(i));
            } else {
                return null;
            }
        }
    } else {
        const len_1d = target_dims[0];
        res.len = len_1d;
        for (inputs, 0..) |_, i| {
            const hdr = res.headers[i] orelse continue;
            if (array_mod.arrayLen(hdr) != len_1d) return null;
            res.kinds[i] = .array;
        }
    }

    // Flat 1D reduction on 2D input with no axis0 broadcast stays flat;
    // with axis0 broadcast, CPU/GPU both know `(rows, cols)` so both array & reduce work!
    return res;
}

/// Executes a `FusedPlan` on CPU using L1-resident `[tile_len]T` stack tiles,
/// Zig `@Vector` SIMD for arithmetic, `blas.unaryMath` (Accelerate vForce / SIMD) for math,
/// and `MorselPool` parallel work stealing for large arrays. Zero intermediate heap allocations!
pub fn execCpuFused(
    heap: *Heap,
    pool: ?*MorselPool,
    plan: *const FusedPlan,
    info: *const AnalyzedInputs,
) KError!Value {
    if (info.len == 0) {
        return switch (plan.reduce) {
            .none => blk: {
                const out = try heap.allocDense(info.work_dt, 0, info.outDimsSlice());
                break :blk Value.obj(&out.header);
            },
            .sum => Value.float(0.0),
            .min => Value.float(std.math.inf(f64)),
            .max => Value.float(-std.math.inf(f64)),
        };
    }

    return switch (info.work_dt) {
        .f32 => execCpuTyped(f32, .f32, heap, pool, plan, info),
        .f64 => execCpuTyped(f64, .f64, heap, pool, plan, info),
        else => unreachable,
    };
}

fn execCpuTyped(
    comptime T: type,
    comptime dt: DType,
    heap: *Heap,
    pool: ?*MorselPool,
    plan: *const FusedPlan,
    info: *const AnalyzedInputs,
) KError!Value {
    // Resolve contiguous host slices upfront (triggers sync if any dense input was gpu_dirty).
    var contig: [max_inputs]?[]const T = @splat(null);
    var consts_t: [max_nodes]T = undefined;
    var scalars_t: [max_inputs]T = undefined;
    for (0..plan.num_consts) |ci| consts_t[ci] = @floatCast(plan.consts[ci]);
    for (0..plan.num_inputs) |ii| {
        scalars_t[ii] = @floatCast(info.scalars[ii]);
        if (info.headers[ii]) |hdr| {
            if (hdr.dtype == dt) {
                contig[ii] = array_mod.contiguousSlice(dt, hdr);
            } else if (hdr.kind == .dense_array and hdr.flags.gpu_dirty) {
                const dh: *const DenseHeader = @fieldParentPtr("header", hdr);
                if (heap_mod.gpu_sync_fn) |f| f(dh);
            }
        }
    }

    const n = info.len;

    if (plan.reduce == .none) {
        const out = try heap.allocDense(dt, n, info.outDimsSlice());
        errdefer heap.releaseHeader(&out.header);
        const dst = out.payloadMut(dt);

        if (if (comptime morsel_mod.supported) pool else null) |p| {
            if (n >= kernels.parallel_min_len) {
                const Ctx = struct {
                    plan: *const FusedPlan,
                    info: *const AnalyzedInputs,
                    contig: [max_inputs]?[]const T,
                    consts: [max_nodes]T,
                    scalars: [max_inputs]T,
                    dst: []T,
                };
                const worker = struct {
                    fn run(ctx: Ctx, _: usize, r: morsel_mod.Range) void {
                        evalRangeStore(T, ctx.plan, ctx.info, &ctx.contig, &ctx.consts, &ctx.scalars, ctx.dst, r.start, r.end);
                    }
                };
                _ = p.run(n, 32_768, 8, Ctx{
                    .plan = plan,
                    .info = info,
                    .contig = contig,
                    .consts = consts_t,
                    .scalars = scalars_t,
                    .dst = dst,
                }, worker.run);
                return Value.obj(&out.header);
            }
        }
        evalRangeStore(T, plan, info, &contig, &consts_t, &scalars_t, dst, 0, n);
        return Value.obj(&out.header);
    }

    // Reducing fused path (`+/`, `&/`, `|/`): zero output allocation!
    const init_acc: T = switch (plan.reduce) {
        .sum => 0,
        .min => std.math.inf(T),
        .max => -std.math.inf(T),
        .none => unreachable,
    };

    if (if (comptime morsel_mod.supported) pool else null) |p| {
        if (n >= kernels.parallel_min_len) {
            var partials: [morsel_mod.max_workers]T = @splat(init_acc);
            const Ctx = struct {
                plan: *const FusedPlan,
                info: *const AnalyzedInputs,
                contig: [max_inputs]?[]const T,
                consts: [max_nodes]T,
                scalars: [max_inputs]T,
                partials: *[morsel_mod.max_workers]T,
            };
            const worker = struct {
                fn run(ctx: Ctx, w: usize, r: morsel_mod.Range) void {
                    const local = evalRangeReduce(T, ctx.plan, ctx.info, &ctx.contig, &ctx.consts, &ctx.scalars, r.start, r.end);
                    ctx.partials[w] = combineReduce(T, ctx.plan.reduce, ctx.partials[w], local);
                }
            };
            const used = p.run(n, 32_768, 8, Ctx{
                .plan = plan,
                .info = info,
                .contig = contig,
                .consts = consts_t,
                .scalars = scalars_t,
                .partials = &partials,
            }, worker.run);
            var total = init_acc;
            for (partials[0..used]) |pv| total = combineReduce(T, plan.reduce, total, pv);
            return Value.float(@floatCast(total));
        }
    }
    const total = evalRangeReduce(T, plan, info, &contig, &consts_t, &scalars_t, 0, n);
    return Value.float(@floatCast(total));
}

inline fn combineReduce(comptime T: type, red: FusedReduce, a: T, b: T) T {
    return switch (red) {
        .sum => a + b,
        .min => @min(a, b),
        .max => @max(a, b),
        .none => unreachable,
    };
}

noinline fn evalRangeStore(
    comptime T: type,
    plan: *const FusedPlan,
    info: *const AnalyzedInputs,
    contig: *const [max_inputs]?[]const T,
    consts: *const [max_nodes]T,
    scalars: *const [max_inputs]T,
    dst: []T,
    start: usize,
    end: usize,
) void {
    var tiles: [max_nodes][tile_len]T = undefined;
    var i: usize = start;
    while (i < end) : (i += tile_len) {
        const cnt = @min(tile_len, end - i);
        const root_slice = evalTile(T, plan, info, contig, consts, scalars, &tiles, i, cnt, dst[i .. i + cnt]);
        if (root_slice.ptr != dst[i .. i + cnt].ptr) {
            @memcpy(dst[i .. i + cnt], root_slice);
        }
    }
}

noinline fn evalRangeReduce(
    comptime T: type,
    plan: *const FusedPlan,
    info: *const AnalyzedInputs,
    contig: *const [max_inputs]?[]const T,
    consts: *const [max_nodes]T,
    scalars: *const [max_inputs]T,
    start: usize,
    end: usize,
) T {
    var tiles: [max_nodes][tile_len]T = undefined;
    const lanes: usize = if (T == f32) 8 else 4;
    const Vec = @Vector(lanes, T);
    const init_val: T = switch (plan.reduce) {
        .sum => 0,
        .min => std.math.inf(T),
        .max => -std.math.inf(T),
        .none => unreachable,
    };
    var acc0: Vec = @splat(init_val);
    var acc1: Vec = @splat(init_val);
    var tail_acc: T = init_val;

    var i: usize = start;
    while (i < end) : (i += tile_len) {
        const cnt = @min(tile_len, end - i);
        const root_slice = evalTile(T, plan, info, contig, consts, scalars, &tiles, i, cnt, null);
        var j: usize = 0;
        switch (plan.reduce) {
            .sum => {
                while (j + lanes * 2 <= cnt) : (j += lanes * 2) {
                    acc0 += root_slice[j..][0..lanes].*;
                    acc1 += root_slice[j + lanes ..][0..lanes].*;
                }
                while (j < cnt) : (j += 1) tail_acc += root_slice[j];
            },
            .min => {
                while (j + lanes * 2 <= cnt) : (j += lanes * 2) {
                    acc0 = @min(acc0, @as(Vec, root_slice[j..][0..lanes].*));
                    acc1 = @min(acc1, @as(Vec, root_slice[j + lanes ..][0..lanes].*));
                }
                while (j < cnt) : (j += 1) tail_acc = @min(tail_acc, root_slice[j]);
            },
            .max => {
                while (j + lanes * 2 <= cnt) : (j += lanes * 2) {
                    acc0 = @max(acc0, @as(Vec, root_slice[j..][0..lanes].*));
                    acc1 = @max(acc1, @as(Vec, root_slice[j + lanes ..][0..lanes].*));
                }
                while (j < cnt) : (j += 1) tail_acc = @max(tail_acc, root_slice[j]);
            },
            .none => unreachable,
        }
    }

    return switch (plan.reduce) {
        .sum => @reduce(.Add, acc0 + acc1) + tail_acc,
        .min => @min(@reduce(.Min, @min(acc0, acc1)), tail_acc),
        .max => @max(@reduce(.Max, @max(acc0, acc1)), tail_acc),
        .none => unreachable,
    };
}

/// Evaluates `plan` over `[offset .. offset + cnt)` in L1 stack tiles.
/// If `out_direct` is non-null, writes the root node directly into `out_direct` to avoid a memcpy.
noinline fn evalTile(
    comptime T: type,
    plan: *const FusedPlan,
    info: *const AnalyzedInputs,
    contig: *const [max_inputs]?[]const T,
    consts: *const [max_nodes]T,
    scalars: *const [max_inputs]T,
    tiles: *[max_nodes][tile_len]T,
    offset: usize,
    cnt: usize,
    out_direct: ?[]T,
) []const T {
    // Each node resolves to either a slice (`ptrs[ni]`) or a broadcast scalar (`is_scalar[ni]` + `sc_val[ni]`).
    var ptrs: [max_nodes][]const T = undefined;
    var is_sc: [max_nodes]bool = @splat(false);
    var sc_val: [max_nodes]T = undefined;

    const root_idx = plan.node_count - 1;
    const lanes: usize = if (T == f32) 8 else 4;
    const Vec = @Vector(lanes, T);

    for (0..plan.node_count) |ni| {
        const node = plan.nodes[ni];
        const dst_buf: []T = if (ni == root_idx and out_direct != null)
            out_direct.?
        else
            tiles[ni][0..cnt];

        switch (node.op) {
            .const_f64 => {
                is_sc[ni] = true;
                sc_val[ni] = consts[node.a];
                if (ni == root_idx) {
                    @memset(dst_buf, sc_val[ni]);
                    ptrs[ni] = dst_buf;
                }
            },
            .input => {
                const ii = node.a;
                switch (info.kinds[ii]) {
                    .scalar => {
                        is_sc[ni] = true;
                        sc_val[ni] = scalars[ii];
                        if (ni == root_idx) {
                            @memset(dst_buf, sc_val[ni]);
                            ptrs[ni] = dst_buf;
                        }
                    },
                    .array => {
                        if (contig[ii]) |sl| {
                            ptrs[ni] = sl[offset .. offset + cnt];
                        } else {
                            kernels.loadChunk(T, info.headers[ii].?, offset, dst_buf);
                            ptrs[ni] = dst_buf;
                        }
                    },
                    .bcast_axis0 => {
                        // 1D vector of length `rows` broadcast along columns of 2D (rows, cols)
                        const cols = info.cols;
                        const row0 = offset / cols;
                        const row_end = (offset + cnt - 1) / cols;
                        if (row0 == row_end) {
                            // Common fast case: entire tile lies inside a single row -> pure scalar splat!
                            const rv: T = if (contig[ii]) |sl| sl[row0] else blk: {
                                var tmp: [1]T = undefined;
                                kernels.loadChunk(T, info.headers[ii].?, row0, &tmp);
                                break :blk tmp[0];
                            };
                            is_sc[ni] = true;
                            sc_val[ni] = rv;
                            if (ni == root_idx) {
                                @memset(dst_buf, rv);
                                ptrs[ni] = dst_buf;
                            }
                        } else if (contig[ii]) |sl| {
                            var row = row0;
                            var rem_in_row = cols - (offset % cols);
                            var j: usize = 0;
                            while (j < cnt) {
                                const take = @min(rem_in_row, cnt - j);
                                @memset(dst_buf[j .. j + take], sl[row]);
                                j += take;
                                row += 1;
                                rem_in_row = cols;
                            }
                            ptrs[ni] = dst_buf;
                        } else {
                            var j: usize = 0;
                            var tmp: [1]T = undefined;
                            while (j < cnt) : (j += 1) {
                                kernels.loadChunk(T, info.headers[ii].?, (offset + j) / cols, &tmp);
                                dst_buf[j] = tmp[0];
                            }
                            ptrs[ni] = dst_buf;
                        }
                    },
                }
            },
            .add, .sub, .mul, .div, .min, .max, .fill => {
                const a_sc = is_sc[node.a];
                const b_sc = is_sc[node.b];
                if (a_sc and b_sc) {
                    const av = sc_val[node.a];
                    const bv = sc_val[node.b];
                    sc_val[ni] = applyBinScalar(T, node.op, av, bv);
                    is_sc[ni] = true;
                    if (ni == root_idx) {
                        @memset(dst_buf, sc_val[ni]);
                        ptrs[ni] = dst_buf;
                    }
                } else if (node.op == .fill) {
                    const av = sc_val[node.a];
                    const bs = ptrs[node.b];
                    const avec: Vec = @splat(av);
                    var j: usize = 0;
                    while (j + lanes <= cnt) : (j += lanes) {
                        const bvec: Vec = bs[j..][0..lanes].*;
                        dst_buf[j..][0..lanes].* = @select(T, bvec != bvec, avec, bvec);
                    }
                    while (j < cnt) : (j += 1) dst_buf[j] = if (bs[j] != bs[j]) av else bs[j];
                    ptrs[ni] = dst_buf;
                } else {
                    const kop: kernels.BinaryOp = switch (node.op) {
                        .add => .add,
                        .sub => .sub,
                        .mul => .mul,
                        .div => .div,
                        .min => .min,
                        .max => .max,
                        else => unreachable,
                    };
                    if (!a_sc and !b_sc) {
                        switch (kop) {
                            inline else => |cop| kernels.simdFloatBinary(T, cop, ptrs[node.a], ptrs[node.b], dst_buf),
                        }
                    } else if (a_sc) {
                        switch (kop) {
                            inline else => |cop| kernels.simdFloatBinaryScalar(T, cop, ptrs[node.b], sc_val[node.a], true, dst_buf),
                        }
                    } else {
                        switch (kop) {
                            inline else => |cop| kernels.simdFloatBinaryScalar(T, cop, ptrs[node.a], sc_val[node.b], false, dst_buf),
                        }
                    }
                    ptrs[ni] = dst_buf;
                }
            },
            .neg => {
                if (is_sc[node.a]) {
                    is_sc[ni] = true;
                    sc_val[ni] = -sc_val[node.a];
                    if (ni == root_idx) {
                        @memset(dst_buf, sc_val[ni]);
                        ptrs[ni] = dst_buf;
                    }
                } else {
                    const as = ptrs[node.a];
                    var j: usize = 0;
                    while (j + lanes <= cnt) : (j += lanes) dst_buf[j..][0..lanes].* = -@as(Vec, as[j..][0..lanes].*);
                    while (j < cnt) : (j += 1) dst_buf[j] = -as[j];
                    ptrs[ni] = dst_buf;
                }
            },
            .exp, .log, .sin, .cos, .tanh, .sqrt => {
                if (is_sc[node.a]) {
                    is_sc[ni] = true;
                    sc_val[ni] = applyUnaryScalar(T, node.op, sc_val[node.a]);
                    if (ni == root_idx) {
                        @memset(dst_buf, sc_val[ni]);
                        ptrs[ni] = dst_buf;
                    }
                } else {
                    const as = ptrs[node.a];
                    const bop: blas_mod.UnaryMathOp = switch (node.op) {
                        .exp => .exp,
                        .log => .log,
                        .sin => .sin,
                        .cos => .cos,
                        .tanh => .tanh,
                        .sqrt => .sqrt,
                        else => unreachable,
                    };
                    if (!blas_mod.unaryMath(T, bop, as, dst_buf)) {
                        for (as, dst_buf) |v, *d| d.* = applyUnaryScalar(T, node.op, v);
                    }
                    ptrs[ni] = dst_buf;
                }
            },
        }
    }

    return ptrs[root_idx];
}

inline fn applyBinScalar(comptime T: type, op: FusedOp, a: T, b: T) T {
    return switch (op) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => a / b,
        .min => @min(a, b),
        .max => @max(a, b),
        .fill => if (b != b) a else b,
        else => unreachable,
    };
}

inline fn applyUnaryScalar(comptime T: type, op: FusedOp, x: T) T {
    return switch (op) {
        .exp => @exp(x),
        .log => @log(x),
        .sin => @sin(x),
        .cos => @cos(x),
        .tanh => @floatCast(std.math.tanh(@as(f64, x))),
        .sqrt => if (x < 0) std.math.nan(T) else @sqrt(x),
        else => unreachable,
    };
}

pub fn mathBit(idx: u3) u8 {
    return @as(u8, 1) << idx;
}

pub const FusedGpuResult = union(enum) {
    none,
    array,
    scalar: f32,
};

// ---------------------------------------------------------------------------
// Differential Oracle Test: Random FusedPlan DAGs vs Scalar Reference (0 Leaks)
// ---------------------------------------------------------------------------

fn evalScalarOracle(
    comptime T: type,
    plan: *const FusedPlan,
    in0: []const T,
    in1: []const T,
    in2_scalar: T,
    bcast_in1: bool,
    cols: usize,
    idx: usize,
) T {
    var vals: [max_nodes]T = undefined;
    for (0..plan.node_count) |ni| {
        const node = plan.nodes[ni];
        vals[ni] = switch (node.op) {
            .const_f64 => @floatCast(plan.consts[node.a]),
            .input => switch (node.a) {
                0 => in0[idx],
                1 => if (bcast_in1) in1[idx / cols] else in1[idx],
                2 => in2_scalar,
                else => unreachable,
            },
            .add, .sub, .mul, .div, .min, .max, .fill => applyBinScalar(T, node.op, vals[node.a], vals[node.b]),
            .neg => -vals[node.a],
            .exp, .log, .sin, .cos, .tanh, .sqrt => applyUnaryScalar(T, node.op, vals[node.a]),
        };
    }
    return vals[plan.node_count - 1];
}

test "differential oracle: 64 seeded random FusedPlan DAGs match scalar reference across f32/f64/2D/reduce with zero leaks" {
    const AccountingAllocator = @import("accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        const rows: usize = 13;
        const cols: usize = 41; // non-multiple of SIMD lanes & tile_len (533 elems)
        const n: usize = rows * cols;
        const dims2d = [_]usize{ rows, cols };

        const a32 = try heap.allocDense(.f32, n, null);
        defer heap.releaseHeader(&a32.header);
        const b32 = try heap.allocDense(.f32, n, null);
        defer heap.releaseHeader(&b32.header);
        const a64 = try heap.allocDense(.f64, n, null);
        defer heap.releaseHeader(&a64.header);
        const b64 = try heap.allocDense(.f64, n, null);
        defer heap.releaseHeader(&b64.header);
        const m2d = try heap.allocDense(.f32, n, &dims2d);
        defer heap.releaseHeader(&m2d.header);
        const r1d = try heap.allocDense(.f32, rows, null);
        defer heap.releaseHeader(&r1d.header);

        var prng = std.Random.DefaultPrng.init(0x5eed_f05e);
        const rng = prng.random();
        for (0..n) |i| {
            const x: f32 = rng.float(f32) * 1.6 - 0.8;
            const y: f32 = rng.float(f32) * 1.6 - 0.8;
            a32.payloadMut(.f32)[i] = x;
            b32.payloadMut(.f32)[i] = y;
            a64.payloadMut(.f64)[i] = @floatCast(x);
            b64.payloadMut(.f64)[i] = @floatCast(y);
            m2d.payloadMut(.f32)[i] = x;
        }
        for (0..rows) |r| {
            r1d.payloadMut(.f32)[r] = rng.float(f32) * 1.2 - 0.6;
        }

        const bin_ops = [_]FusedOp{ .add, .sub, .mul, .min, .max };
        const un_ops = [_]FusedOp{ .neg, .exp, .sin, .cos, .tanh };
        const reds = [_]FusedReduce{ .none, .sum, .min, .max };

        for (0..64) |case_idx| {
            var plan = FusedPlan{
                .num_inputs = 3,
                .num_consts = 2,
                .reduce = reds[case_idx % reds.len],
            };
            plan.consts[0] = 0.25 + @as(f64, @floatFromInt(case_idx % 5)) * 0.15;
            plan.consts[1] = -0.35;

            // Seed 5 leaf nodes (in0, in1, in2_scalar, const0, const1)
            plan.nodes[0] = .{ .op = .input, .a = 0, .b = 0 };
            plan.nodes[1] = .{ .op = .input, .a = 1, .b = 0 };
            plan.nodes[2] = .{ .op = .input, .a = 2, .b = 0 };
            plan.nodes[3] = .{ .op = .const_f64, .a = 0, .b = 0 };
            plan.nodes[4] = .{ .op = .const_f64, .a = 1, .b = 0 };
            plan.node_count = 5;

            const extra_ops: usize = 2 + (case_idx % 7); // total 7..13 nodes
            for (0..extra_ops) |_| {
                const cur = plan.node_count;
                if (rng.boolean()) {
                    const op = bin_ops[rng.intRangeLessThan(usize, 0, bin_ops.len)];
                    const lhs: u8 = rng.intRangeLessThan(u8, 0, cur);
                    const rhs: u8 = rng.intRangeLessThan(u8, 0, cur);
                    plan.nodes[cur] = .{ .op = op, .a = lhs, .b = rhs };
                } else {
                    const op = un_ops[rng.intRangeLessThan(usize, 0, un_ops.len)];
                    const arg: u8 = rng.intRangeLessThan(u8, 0, cur);
                    plan.nodes[cur] = .{ .op = op, .a = arg, .b = 0 };
                }
                plan.node_count += 1;
            }
            plan.computeHash();

            const sc_val: f64 = 0.42;
            const mode = case_idx % 3; // 0 = f32 1D, 1 = f64 1D, 2 = f32 2D col-broadcast
            const inputs = switch (mode) {
                0 => [_]Value{ Value.obj(&a32.header), Value.obj(&b32.header), Value.float(sc_val) },
                1 => [_]Value{ Value.obj(&a64.header), Value.obj(&b64.header), Value.float(sc_val) },
                2 => [_]Value{ Value.obj(&m2d.header), Value.obj(&r1d.header), Value.float(sc_val) },
                else => unreachable,
            };
            const info = analyzeInputs(&plan, &inputs).?;
            const got = try execCpuFused(&heap, null, &plan, &info);
            defer heap.release(got);

            if (mode == 1) {
                if (plan.reduce == .none) {
                    const got_sl = array_mod.contiguousSlice(.f64, got.asObj()).?;
                    for (0..n) |i| {
                        const want = evalScalarOracle(f64, &plan, a64.payloadConst(.f64), b64.payloadConst(.f64), sc_val, false, cols, i);
                        if (std.math.isFinite(want)) try std.testing.expectApproxEqAbs(want, got_sl[i], 1e-9);
                    }
                } else {
                    var acc: f64 = switch (plan.reduce) {
                        .sum => 0.0,
                        .min => std.math.inf(f64),
                        .max => -std.math.inf(f64),
                        .none => unreachable,
                    };
                    for (0..n) |i| {
                        const w = evalScalarOracle(f64, &plan, a64.payloadConst(.f64), b64.payloadConst(.f64), sc_val, false, cols, i);
                        acc = combineReduce(f64, plan.reduce, acc, w);
                    }
                    if (std.math.isFinite(acc)) try std.testing.expectApproxEqAbs(acc, got.asFloat(), 1e-7 * (@abs(acc) + 1.0));
                }
            } else {
                const in0 = if (mode == 0) a32.payloadConst(.f32) else m2d.payloadConst(.f32);
                const in1 = if (mode == 0) b32.payloadConst(.f32) else r1d.payloadConst(.f32);
                const bcast = (mode == 2);
                if (plan.reduce == .none) {
                    const got_sl = array_mod.contiguousSlice(.f32, got.asObj()).?;
                    for (0..n) |i| {
                        const want = evalScalarOracle(f32, &plan, in0, in1, @floatCast(sc_val), bcast, cols, i);
                        if (std.math.isFinite(want)) try std.testing.expectApproxEqAbs(want, got_sl[i], 1e-4 * (@abs(want) + 1.0));
                    }
                } else {
                    var acc: f32 = switch (plan.reduce) {
                        .sum => 0.0,
                        .min => std.math.inf(f32),
                        .max => -std.math.inf(f32),
                        .none => unreachable,
                    };
                    for (0..n) |i| {
                        const w = evalScalarOracle(f32, &plan, in0, in1, @floatCast(sc_val), bcast, cols, i);
                        acc = combineReduce(f32, plan.reduce, acc, w);
                    }
                    if (std.math.isFinite(acc)) try std.testing.expectApproxEqAbs(@as(f64, acc), got.asFloat(), 1e-3 * (@abs(@as(f64, acc)) + 1.0));
                }
            }
        }
    }
    try acct.expectZeroLeaks();
}

test "fused scalar^expr fill handles NaN, Inf, -0.0, integer 0N fallback, and list-LHS except with zero leaks" {
    const AccountingAllocator = @import("accounting_allocator.zig").AccountingAllocator;
    const Session = @import("session.zig").Session;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 4, .gpu_mode = .off });
        defer s.destroy();
        const checks = [_][]const u8{
            "9 = +/0^(1 0N 3 0N 5)",
            "(1 3) ~ (1 2 3 4)^2 4",
            "(1.0 3.0) ~ (1.0 2.0 3.0)^(1.0+1.0)",
            "a:1.0 2.0 3.0; b:1.0 1.0 1.0; l:2.0 3.0; (,4.0) ~ (a+b)^l",
            "a:1.0 0n 3.0; b:2.0 4.0 0n; f:10.0; 23.0 = +/f^(a+b)",
            "a:1.0 0n 0w -0w; b:0.0 1.0 0.0 0.0; r:5.0^(a+b); (1.0=r[0])&(5.0=r[1])&(0w=r[2])&(-0w=r[3])",
            "a:1.0 0n 3.0; b:1.0 1.0 1.0; r:0n^(a+b); (2.0=r[0])&(^r[1])&(4.0=r[2])",
            "a:0.0 0n; b:-0.0 1.0; r:5.0^(a*b); (0.0=r[0])&(5.0=r[1])",
        };
        for (checks) |expr| {
            const r = try s.eval(expr);
            defer s.heap.release(r);
            try std.testing.expect(r.isBool() and r.asBool());
        }
    }
    try acct.expectZeroLeaks();
}
