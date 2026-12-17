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
pub const max_tile_slots: usize = 10;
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

    // Boolean comparison predicates (used when `plan.is_bool_pred == true`)
    cmp_lt = 16,
    cmp_gt = 17,
    cmp_eq = 18,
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
    pub fn hasExtrema(self: *const FusedPlan) bool {
        if (self.reduce == .min or self.reduce == .max) return true;
        for (self.nodes[0..self.node_count]) |node| {
            if (node.op == .min or node.op == .max) return true;
        }
        return false;
    }

    nodes: [max_nodes]FusedNode = undefined,
    node_count: u8 = 0,
    num_inputs: u8 = 0,
    /// Last leaf reading each VM input in fallback evaluation order.
    last_input_node: [max_inputs]u8 = @splat(0xff),
    num_consts: u8 = 0,
    reduce: FusedReduce = .none,
    /// Epilogue output dtype for non-reducing plans (`.f32` default, or `.f16`/`.bf16` for `` `f16$(...) `` / `` `bf16$(...) ``).
    out_dtype: DType = .f32,
    out_cast_sym: u32 = 0,
    /// Bitmask of `gpu_mod.UnaryOp` (0=exp, 1=log, 2=sin, 3=cos, 4=tanh) referenced via global math names.
    math_mask: u8 = 0,
    /// True if any transcendental/sqrt op is present (used for Apple Metal auto-dispatch heuristic).
    has_transcendental: bool = false,
    /// True if this plan is a boolean predicate DAG (`&`/`|` over `<`/`>`/`=` or `.bit` leaves).
    is_bool_pred: bool = false,
    /// Liveness-colored L1 stack tile register slot (`0..max_tile_slots-1`) for each DAG node.
    tile_slots: [max_nodes]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5 },
    /// Interned symbol IDs for each global math name referenced in `math_mask` (for O(1) shadow guard).
    math_syms: [5]u32 = @splat(0),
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
        h = (h ^ @backingInt(self.reduce)) *% prime;
        h = (h ^ @backingInt(self.out_dtype)) *% prime;
        for (self.nodes[0..self.node_count]) |n| {
            const raw: u32 = @bitCast(n);
            h = (h ^ (raw & 0xff)) *% prime;
            h = (h ^ ((raw >> 8) & 0xff)) *% prime;
            h = (h ^ ((raw >> 16) & 0xff)) *% prime;
        }
        self.hash = h;

        // Compute last-use liveness coloring across DAG nodes so `tiles` uses <= 10 L1 slots instead of 16.
        var last_use: [max_nodes]u8 = @splat(0xff);
        for (0..self.node_count) |ni| {
            const nd = self.nodes[ni];
            switch (nd.op) {
                .input, .const_f64 => {},
                .neg, .exp, .log, .sin, .cos, .tanh, .sqrt => last_use[nd.a] = @intCast(ni),
                else => {
                    last_use[nd.a] = @intCast(ni);
                    last_use[nd.b] = @intCast(ni);
                },
            }
        }
        var free_mask: u16 = (@as(u16, 1) << max_tile_slots) - 1;
        for (0..self.node_count) |ni| {
            const nd = self.nodes[ni];
            if (nd.op == .const_f64 and ni + 1 < self.node_count) {
                self.tile_slots[ni] = 0;
                continue;
            }
            const slot: u8 = if (free_mask != 0) @intCast(@ctz(free_mask)) else @intCast(ni % max_tile_slots);
            self.tile_slots[ni] = slot;
            free_mask &= ~(@as(u16, 1) << @intCast(slot));
            switch (nd.op) {
                .input, .const_f64 => {},
                .neg, .exp, .log, .sin, .cos, .tanh, .sqrt => {
                    if (last_use[nd.a] == ni) free_mask |= (@as(u16, 1) << @intCast(self.tile_slots[nd.a]));
                },
                else => {
                    if (last_use[nd.a] == ni) free_mask |= (@as(u16, 1) << @intCast(self.tile_slots[nd.a]));
                    if (last_use[nd.b] == ni) free_mask |= (@as(u16, 1) << @intCast(self.tile_slots[nd.b]));
                },
            }
            if (last_use[ni] == 0xff and ni + 1 < self.node_count) {
                free_mask |= (@as(u16, 1) << @intCast(slot));
            }
        }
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

pub fn packInputDTypeBits(num_inputs: usize, denses: []const ?*const DenseHeader) u16 {
    var bits: u16 = 0;
    const lim = @min(num_inputs, @min(denses.len, max_inputs));
    for (0..lim) |ii| {
        if (denses[ii]) |d| {
            const code: u16 = switch (d.header.dtype) {
                .f16 => 1,
                .bf16 => 2,
                else => 0,
            };
            bits |= (code << @intCast(ii * 2));
        }
    }
    return bits;
}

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
            if (hdr.kind != .dense_array or (hdr.dtype != .f32 and hdr.dtype != .f16 and hdr.dtype != .bf16)) {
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
    return execCpuFusedOpts(heap, pool, plan, info, false);
}

pub fn execCpuFusedOpts(
    heap: *Heap,
    pool: ?*MorselPool,
    plan: *const FusedPlan,
    info: *const AnalyzedInputs,
    allow_cow: bool,
) KError!Value {
    if (info.len == 0) {
        return switch (plan.reduce) {
            .none => blk: {
                const empty_dt: DType = if (plan.out_dtype == .f16 or plan.out_dtype == .bf16) plan.out_dtype else info.work_dt;
                const out = try heap.allocDense(empty_dt, 0, info.outDimsSlice());
                break :blk Value.obj(&out.header);
            },
            .sum => Value.float(0.0),
            .min => Value.float(std.math.inf(f64)),
            .max => Value.float(-std.math.inf(f64)),
        };
    }

    return switch (info.work_dt) {
        .f32 => execCpuTyped(f32, .f32, heap, pool, plan, info, allow_cow),
        .f64 => execCpuTyped(f64, .f64, heap, pool, plan, info, allow_cow),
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
    allow_cow: bool,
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
            } else if (hdr.kind == .dense_array) {
                const dh: *const DenseHeader = @fieldParentPtr("header", hdr);
                dh.syncToHost();
            }
        }
    }

    const n = info.len;

    if (plan.reduce == .none) {
        if (plan.out_dtype == .f16 or plan.out_dtype == .bf16) {
            const out = try heap.allocDense(plan.out_dtype, n, info.outDimsSlice());
            errdefer heap.releaseHeader(&out.header);
            const is_bf16 = (plan.out_dtype == .bf16);
            const raw_u16: []u16 = if (is_bf16) out.payloadMut(.bf16) else @ptrCast(out.payloadMut(.f16));
            if (if (comptime morsel_mod.supported) pool else null) |p| {
                if (n >= kernels.parallel_min_len) {
                    const HalfCtx = struct {
                        plan: *const FusedPlan,
                        info: *const AnalyzedInputs,
                        contig: [max_inputs]?[]const T,
                        consts: [max_nodes]T,
                        scalars: [max_inputs]T,
                        dst: []u16,
                        is_bf16: bool,
                    };
                    const hw = struct {
                        fn run(ctx: HalfCtx, _: usize, r: morsel_mod.Range) void {
                            evalRangeStoreHalf(T, ctx.plan, ctx.info, &ctx.contig, &ctx.consts, &ctx.scalars, ctx.dst, ctx.is_bf16, r.start, r.end);
                        }
                    };
                    _ = p.run(n, 32_768, 8, HalfCtx{
                        .plan = plan,
                        .info = info,
                        .contig = contig,
                        .consts = consts_t,
                        .scalars = scalars_t,
                        .dst = raw_u16,
                        .is_bf16 = is_bf16,
                    }, hw.run);
                    return Value.obj(&out.header);
                }
            }
            evalRangeStoreHalf(T, plan, info, &contig, &consts_t, &scalars_t, raw_u16, is_bf16, 0, n);
            return Value.obj(&out.header);
        }

        // COW in-place output buffer reuse: if any dead full-shape dense input matches `dt` with `ref_count == 1`,
        // reuse its allocation directly (saves 100% of output write-allocate traffic!).
        var reuse_dense: ?*DenseHeader = null;
        if (allow_cow) {
            for (0..plan.num_inputs) |ii| {
                if (info.kinds[ii] == .array) {
                    if (info.headers[ii]) |hdr| {
                        if (hdr.kind == .dense_array and hdr.dtype == dt and hdr.isUnique()) {
                            reuse_dense = @constCast(@as(*const DenseHeader, @fieldParentPtr("header", hdr)));
                            break;
                        }
                    }
                }
            }
        }
        const out = if (reuse_dense) |rd| blk: {
            heap.retainHeader(&rd.header);
            break :blk rd;
        } else try heap.allocDense(dt, n, info.outDimsSlice());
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
        .min => kernels.floatExtreme(true, a, b),
        .max => kernels.floatExtreme(false, a, b),
        .none => unreachable,
    };
}

noinline fn evalRangeStoreHalf(
    comptime T: type,
    plan: *const FusedPlan,
    info: *const AnalyzedInputs,
    contig: *const [max_inputs]?[]const T,
    consts: *const [max_nodes]T,
    scalars: *const [max_inputs]T,
    dst: []u16,
    is_bf16: bool,
    start: usize,
    end: usize,
) void {
    var tiles: [max_tile_slots][tile_len]T = undefined;
    var scratch: [tile_len]T = undefined;
    var i: usize = start;
    while (i < end) : (i += tile_len) {
        const cnt = @min(tile_len, end - i);
        const root_slice = evalTile(T, plan, info, contig, consts, scalars, &tiles, i, cnt, scratch[0..cnt]);
        const out_sub = dst[i .. i + cnt];
        if (is_bf16) {
            for (root_slice, out_sub) |v, *d| d.* = heap_mod.f32ToBf16(@floatCast(v));
        } else {
            for (root_slice, out_sub) |v, *d| d.* = @bitCast(@as(f16, @floatCast(v)));
        }
    }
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
    var tiles: [max_tile_slots][tile_len]T = undefined;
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
    var tiles: [max_tile_slots][tile_len]T = undefined;
    const lanes: usize = kernels.simdLanes(T);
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
                    acc0 = kernels.floatExtreme(true, acc0, @as(Vec, root_slice[j..][0..lanes].*));
                    acc1 = kernels.floatExtreme(true, acc1, @as(Vec, root_slice[j + lanes ..][0..lanes].*));
                }
                while (j < cnt) : (j += 1) tail_acc = kernels.floatExtreme(true, tail_acc, root_slice[j]);
            },
            .max => {
                while (j + lanes * 2 <= cnt) : (j += lanes * 2) {
                    acc0 = kernels.floatExtreme(false, acc0, @as(Vec, root_slice[j..][0..lanes].*));
                    acc1 = kernels.floatExtreme(false, acc1, @as(Vec, root_slice[j + lanes ..][0..lanes].*));
                }
                while (j < cnt) : (j += 1) tail_acc = kernels.floatExtreme(false, tail_acc, root_slice[j]);
            },
            .none => unreachable,
        }
    }

    return switch (plan.reduce) {
        .sum => @reduce(.Add, acc0 + acc1) + tail_acc,
        .min => kernels.floatExtreme(true, kernels.reduceFloatExtreme(true, kernels.floatExtreme(true, acc0, acc1)), tail_acc),
        .max => kernels.floatExtreme(false, kernels.reduceFloatExtreme(false, kernels.floatExtreme(false, acc0, acc1)), tail_acc),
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
    tiles: *[max_tile_slots][tile_len]T,
    offset: usize,
    cnt: usize,
    out_direct: ?[]T,
) []const T {
    // Each node resolves to either a slice (`ptrs[ni]`) or a broadcast scalar (`is_scalar[ni]` + `sc_val[ni]`).
    var ptrs: [max_nodes][]const T = undefined;
    var is_sc: [max_nodes]bool = @splat(false);
    var sc_val: [max_nodes]T = undefined;

    const root_idx = plan.node_count - 1;
    const lanes: usize = kernels.simdLanes(T);
    const Vec = @Vector(lanes, T);

    for (0..plan.node_count) |ni| {
        const node = plan.nodes[ni];
        const dst_buf: []T = if (ni == root_idx and out_direct != null)
            out_direct.?
        else
            tiles[plan.tile_slots[ni]][0..cnt];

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
                            loadTileNonContig(T, info.headers[ii].?, offset, 0, dst_buf);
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
                                loadTileNonContig(T, info.headers[ii].?, row0, 0, &tmp);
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
                            loadTileNonContig(T, info.headers[ii].?, offset, cols, dst_buf);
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
                        kernels.simdFloatBinaryDispatch(T, kop, ptrs[node.a], ptrs[node.b], dst_buf);
                    } else if (a_sc) {
                        kernels.simdFloatBinaryScalarDispatch(T, kop, ptrs[node.b], sc_val[node.a], true, dst_buf);
                    } else {
                        kernels.simdFloatBinaryScalarDispatch(T, kop, ptrs[node.a], sc_val[node.b], false, dst_buf);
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
            .cmp_lt, .cmp_gt, .cmp_eq => unreachable,
        }
    }

    return ptrs[root_idx];
}

noinline fn loadTileNonContig(comptime T: type, hdr: *const ObjHeader, offset: usize, cols: usize, dst: []T) void {
    if (cols == 0) {
        kernels.loadChunk(T, hdr, offset, dst);
        return;
    }
    var tmp: [1]T = undefined;
    for (dst, 0..) |*d, j| {
        kernels.loadChunk(T, hdr, (offset + j) / cols, &tmp);
        d.* = tmp[0];
    }
}

// ---------------------------------------------------------------------------
// Fused Multi-Predicate Boolean Filter & Count Engine (`&` / `|` over `<` / `>` / `=`)
// Evaluates 64 rows (`1 u64` word) at a time with short-circuit `&`/`|` cache-line skipping!
// ---------------------------------------------------------------------------

const PredInputs = struct {
    len: usize = 0,
    is_arr: [max_inputs]bool = @splat(false),
    dtypes: [max_inputs]DType = @splat(.f64),
    raw_ptrs: [max_inputs][*]const u8 = undefined,
    sc_f64: [max_inputs]f64 = @splat(0),
    sc_i64: [max_inputs]i64 = @splat(0),
    sc_is_int: [max_inputs]bool = @splat(false),
};

noinline fn loadPredF64Slow(dt: DType, raw_ptr: [*]const u8, base: usize, cnt: usize, buf: *[64]f64) []const f64 {
    return switch (dt) {
        .f32 => blk: {
            for (@as([*]const f32, @ptrCast(@alignCast(raw_ptr)))[base .. base + cnt], buf[0..cnt]) |v, *d| d.* = v;
            break :blk buf[0..cnt];
        },
        else => unreachable,
    };
}

inline fn loadPredF64(dt: DType, raw_ptr: [*]const u8, base: usize, cnt: usize, buf: *[64]f64) []const f64 {
    if (dt == .f64) return @as([*]const f64, @ptrCast(@alignCast(raw_ptr)))[base .. base + cnt];
    return loadPredF64Slow(dt, raw_ptr, base, cnt, buf);
}

noinline fn loadPredI64Slow(dt: DType, raw_ptr: [*]const u8, base: usize, cnt: usize, buf: *[64]i64) []const i64 {
    return switch (dt) {
        .i32 => blk: {
            for (@as([*]const i32, @ptrCast(@alignCast(raw_ptr)))[base .. base + cnt], buf[0..cnt]) |v, *d| d.* = v;
            break :blk buf[0..cnt];
        },
        .i16 => blk: {
            for (@as([*]const i16, @ptrCast(@alignCast(raw_ptr)))[base .. base + cnt], buf[0..cnt]) |v, *d| d.* = v;
            break :blk buf[0..cnt];
        },
        .i8 => blk: {
            for (@as([*]const i8, @ptrCast(raw_ptr))[base .. base + cnt], buf[0..cnt]) |v, *d| d.* = v;
            break :blk buf[0..cnt];
        },
        else => unreachable,
    };
}

inline fn loadPredI64(dt: DType, raw_ptr: [*]const u8, base: usize, cnt: usize, buf: *[64]i64) []const i64 {
    if (dt == .i64) return @as([*]const i64, @ptrCast(@alignCast(raw_ptr)))[base .. base + cnt];
    return loadPredI64Slow(dt, raw_ptr, base, cnt, buf);
}

noinline fn compareScalarWordDynamic(dt: DType, raw_ptr: [*]const u8, op: kernels.CompareOp, sc_f: f64, sc_i: i64, is_int_sc: bool, base: usize, cnt: usize) u64 {
    _ = is_int_sc;
    if (dt.isFloat()) {
        var buf: [64]f64 = undefined;
        const sl = loadPredF64(dt, raw_ptr, base, cnt, &buf);
        return if (op == .equal) kernels.simdCompareScalarWordDyn(f64, true, false, sl, sc_f) else kernels.simdCompareScalarWordDyn(f64, false, op == .more, sl, sc_f);
    }
    var ibuf: [64]i64 = undefined;
    const isl = loadPredI64(dt, raw_ptr, base, cnt, &ibuf);
    return if (op == .equal) kernels.simdCompareScalarWordDyn(i64, true, false, isl, sc_i) else kernels.simdCompareScalarWordDyn(i64, false, op == .more, isl, sc_i);
}

noinline fn compareArrayWordDynamic(dt: DType, lp: [*]const u8, rp: [*]const u8, op: kernels.CompareOp, base: usize, cnt: usize) u64 {
    const p_lhs = if (op == .more) rp else lp;
    const p_rhs = if (op == .more) lp else rp;
    if (dt.isFloat()) {
        var lb: [64]f64 = undefined;
        var rb: [64]f64 = undefined;
        const ls = loadPredF64(dt, p_lhs, base, cnt, &lb);
        const rs = loadPredF64(dt, p_rhs, base, cnt, &rb);
        return if (op == .equal) kernels.simdCompareWord(f64, .equal, ls, rs) else kernels.simdCompareWord(f64, .less, ls, rs);
    }
    var lb: [64]i64 = undefined;
    var rb: [64]i64 = undefined;
    const ls = loadPredI64(dt, p_lhs, base, cnt, &lb);
    const rs = loadPredI64(dt, p_rhs, base, cnt, &rb);
    return if (op == .equal) kernels.simdCompareWord(i64, .equal, ls, rs) else kernels.simdCompareWord(i64, .less, ls, rs);
}

fn evalPredWord(plan: *const FusedPlan, pin: *const PredInputs, ni: u8, wi: usize, cnt: usize) u64 {
    const full_mask: u64 = if (cnt == 64) std.math.maxInt(u64) else ((@as(u64, 1) << @intCast(cnt)) - 1);
    const nd = plan.nodes[ni];
    switch (nd.op) {
        .min => {
            const lw = evalPredWord(plan, pin, nd.a, wi, cnt);
            if (lw == 0) return 0; // Short-circuit: skip RHS loads for all 64 rows!
            return lw & evalPredWord(plan, pin, nd.b, wi, cnt);
        },
        .max => {
            const lw = evalPredWord(plan, pin, nd.a, wi, cnt);
            if ((lw & full_mask) == full_mask) return full_mask;
            return (lw | evalPredWord(plan, pin, nd.b, wi, cnt)) & full_mask;
        },
        .input => {
            const ii = nd.a;
            if (pin.is_arr[ii]) {
                const words: [*]const u64 = @ptrCast(@alignCast(pin.raw_ptrs[ii]));
                return words[wi] & full_mask;
            }
            return if (pin.sc_i64[ii] != 0) full_mask else 0;
        },
        .cmp_lt, .cmp_gt, .cmp_eq => {
            const base = wi << 6;
            const la = plan.nodes[nd.a];
            const rb = plan.nodes[nd.b];
            const base_op: kernels.CompareOp = switch (nd.op) {
                .cmp_lt => .less,
                .cmp_gt => .more,
                .cmp_eq => .equal,
                else => unreachable,
            };
            const l_is_arr = la.op == .input and pin.is_arr[la.a];
            const r_is_arr = rb.op == .input and pin.is_arr[rb.a];
            if (l_is_arr and r_is_arr) {
                return compareArrayWordDynamic(pin.dtypes[la.a], pin.raw_ptrs[la.a], pin.raw_ptrs[rb.a], base_op, base, cnt);
            }
            if (l_is_arr) {
                const sc_f: f64 = if (rb.op == .const_f64) plan.consts[rb.a] else pin.sc_f64[rb.a];
                const sc_i: i64 = if (rb.op == .const_f64) @intFromFloat(plan.consts[rb.a]) else pin.sc_i64[rb.a];
                const is_i: bool = if (rb.op == .const_f64) ((plan.const_is_int & (@as(u16, 1) << @intCast(rb.a))) != 0) else pin.sc_is_int[rb.a];
                return compareScalarWordDynamic(pin.dtypes[la.a], pin.raw_ptrs[la.a], base_op, sc_f, sc_i, is_i, base, cnt);
            }
            // Scalar on left (`sc < arr` == `arr > sc`)
            const flipped: kernels.CompareOp = switch (base_op) {
                .less => .more,
                .more => .less,
                .equal => .equal,
            };
            const sc_f: f64 = if (la.op == .const_f64) plan.consts[la.a] else pin.sc_f64[la.a];
            const sc_i: i64 = if (la.op == .const_f64) @intFromFloat(plan.consts[la.a]) else pin.sc_i64[la.a];
            const is_i: bool = if (la.op == .const_f64) ((plan.const_is_int & (@as(u16, 1) << @intCast(la.a))) != 0) else pin.sc_is_int[la.a];
            return compareScalarWordDynamic(pin.dtypes[rb.a], pin.raw_ptrs[rb.a], flipped, sc_f, sc_i, is_i, base, cnt);
        },
        else => unreachable,
    }
}

pub fn execCpuPredFused(
    heap: *Heap,
    pool: ?*MorselPool,
    plan: *const FusedPlan,
    inputs: []const Value,
) KError!?Value {
    if (inputs.len != plan.num_inputs or plan.num_inputs == 0 or plan.node_count == 0) return null;

    var pin = PredInputs{};
    var has_arr = false;
    for (inputs, 0..) |v, i| {
        if (v.isObj()) {
            const hdr = v.asObj();
            if (hdr.rank != 1) return null;
            const dt = hdr.dtype;
            switch (dt) {
                .f64, .f32, .i64, .i32, .i16, .i8, .bit => {},
                else => return null,
            }
            const ptr = array_mod.contiguousBytes(hdr) orelse return null;
            const alen = array_mod.arrayLen(hdr);
            if (!has_arr) {
                pin.len = alen;
                has_arr = true;
            } else if (alen != pin.len) {
                return null; // Let fallback report exact K `error.Length`
            }
            pin.is_arr[i] = true;
            pin.dtypes[i] = dt;
            pin.raw_ptrs[i] = ptr;
        } else if (v.isInt()) {
            const iv = v.asInt();
            if (iv == value_mod.int_null) return null;
            pin.sc_i64[i] = iv;
            pin.sc_f64[i] = @floatFromInt(iv);
            pin.sc_is_int[i] = true;
        } else if (v.isFloat()) {
            const fv = v.asFloat();
            if (!std.math.isFinite(fv)) return null;
            pin.sc_f64[i] = fv;
        } else if (v.isBool()) {
            const bv: i64 = @intFromBool(v.asBool());
            pin.sc_i64[i] = bv;
            pin.sc_f64[i] = @floatFromInt(bv);
            pin.sc_is_int[i] = true;
        } else return null;
    }
    if (!has_arr) return null;

    // Validate every node's operand types (e.g. int array vs out-of-range/float scalar -> fallback)
    for (plan.nodes[0..plan.node_count]) |nd| {
        switch (nd.op) {
            .const_f64 => if (!std.math.isFinite(plan.consts[nd.a])) return null,
            .input => {},
            .min, .max => {},
            .cmp_lt, .cmp_gt, .cmp_eq => {
                const la = plan.nodes[nd.a];
                const rb = plan.nodes[nd.b];
                if ((la.op != .input and la.op != .const_f64) or (rb.op != .input and rb.op != .const_f64)) return null;
                const l_arr = la.op == .input and pin.is_arr[la.a];
                const r_arr = rb.op == .input and pin.is_arr[rb.a];
                if (!l_arr and !r_arr) return null;
                if (l_arr and r_arr) {
                    if (pin.dtypes[la.a] != pin.dtypes[rb.a] or pin.dtypes[la.a] == .bit) return null;
                } else {
                    const arr_i = if (l_arr) la.a else rb.a;
                    const sc_nd = if (l_arr) rb else la;
                    const adt = pin.dtypes[arr_i];
                    if (adt == .bit) return null;
                    const sc_f: f64 = if (sc_nd.op == .const_f64) plan.consts[sc_nd.a] else pin.sc_f64[sc_nd.a];
                    const sc_is_i: bool = if (sc_nd.op == .const_f64) ((plan.const_is_int & (@as(u16, 1) << @intCast(sc_nd.a))) != 0) else pin.sc_is_int[sc_nd.a];
                    const sc_i: i64 = if (sc_nd.op == .const_f64) (if (sc_is_i) @intFromFloat(sc_f) else 0) else pin.sc_i64[sc_nd.a];
                    if (adt.isSignedInt()) {
                        if (!sc_is_i) return null;
                        const fits = switch (adt) {
                            .i8 => sc_i >= std.math.minInt(i8) and sc_i <= std.math.maxInt(i8),
                            .i16 => sc_i >= std.math.minInt(i16) and sc_i <= std.math.maxInt(i16),
                            .i32 => sc_i >= std.math.minInt(i32) and sc_i <= std.math.maxInt(i32),
                            .i64 => true,
                            else => false,
                        };
                        if (!fits) return null;
                    } else if (adt == .f32) {
                        const is_f32_c = sc_nd.op == .const_f64 and (plan.const_is_f32 & (@as(u16, 1) << @intCast(sc_nd.a))) != 0;
                        if (!is_f32_c and @as(f64, @as(f32, @floatCast(sc_f))) != sc_f) return null;
                    }
                }
            },
            else => return null,
        }
    }
    // Any `.input` used directly as a boolean operand (at root or inside `.min`/`.max`) must have `.bit` dtype (or bool scalar)
    const root_ni: u8 = plan.node_count - 1;
    if (plan.nodes[root_ni].op == .input) {
        const ii = plan.nodes[root_ni].a;
        if (pin.is_arr[ii] and pin.dtypes[ii] != .bit) return null;
    }
    for (plan.nodes[0..plan.node_count]) |nd| {
        if (nd.op == .min or nd.op == .max) {
            for ([_]u8{ nd.a, nd.b }) |ci| {
                if (plan.nodes[ci].op == .input) {
                    const ii = plan.nodes[ci].a;
                    if (pin.is_arr[ii] and pin.dtypes[ii] != .bit) return null;
                }
            }
        }
    }

    const n = pin.len;
    const nwords = DType.bitWordCount(n);

    if (plan.reduce == .none) {
        const out = try heap.allocDense(.bit, n, null);
        errdefer heap.releaseHeader(&out.header);
        const dst_words = out.payloadMut(.bit);
        if ((comptime morsel_mod.supported) and pool != null and n >= kernels.parallel_min_len) {
            const Ctx = struct { plan: *const FusedPlan, pin: *const PredInputs, dw: []u64, n: usize, root: u8 };
            const worker = struct {
                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |wi| {
                        const cnt = @min(@as(usize, 64), c.n - (wi << 6));
                        c.dw[wi] = evalPredWord(c.plan, c.pin, c.root, wi, cnt);
                    }
                }
            }.run;
            _ = pool.?.run(nwords, 2048, 8, Ctx{ .plan = plan, .pin = &pin, .dw = dst_words, .n = n, .root = root_ni }, worker);
        } else {
            for (0..nwords) |wi| {
                const cnt = @min(@as(usize, 64), n - (wi << 6));
                dst_words[wi] = evalPredWord(plan, &pin, root_ni, wi, cnt);
            }
        }
        return Value.obj(&out.header);
    }

    if (plan.reduce == .sum) {
        if (n == 0) return Value.inlineInt(0);
        var total: i64 = 0;
        if ((comptime morsel_mod.supported) and pool != null and n >= kernels.parallel_min_len) {
            var partials: [morsel_mod.max_workers]i64 = @splat(0);
            const Ctx = struct { plan: *const FusedPlan, pin: *const PredInputs, partials: *[morsel_mod.max_workers]i64, n: usize, root: u8 };
            const worker = struct {
                fn run(c: Ctx, w: usize, r: morsel_mod.Range) void {
                    var sub: i64 = 0;
                    for (r.start..r.end) |wi| {
                        const cnt = @min(@as(usize, 64), c.n - (wi << 6));
                        sub += @intCast(@popCount(evalPredWord(c.plan, c.pin, c.root, wi, cnt)));
                    }
                    c.partials[w] += sub;
                }
            }.run;
            const used = pool.?.run(nwords, 2048, 8, Ctx{ .plan = plan, .pin = &pin, .partials = &partials, .n = n, .root = root_ni }, worker);
            for (partials[0..used]) |pv| total += pv;
        } else {
            for (0..nwords) |wi| {
                const cnt = @min(@as(usize, 64), n - (wi << 6));
                total += @intCast(@popCount(evalPredWord(plan, &pin, root_ni, wi, cnt)));
            }
        }
        return try heap.intValue(total);
    }

    return null;
}

inline fn applyBinScalar(comptime T: type, op: FusedOp, a: T, b: T) T {
    return switch (op) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => a / b,
        .min => kernels.floatExtreme(true, a, b),
        .max => kernels.floatExtreme(false, a, b),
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
            .cmp_lt, .cmp_gt, .cmp_eq => unreachable,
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
            // f16 and bf16 inputs fuse directly in L1 f32 SIMD tiles with zero intermediate allocations:
            "xh:`f16$1.0 2.0 3.0 4.0; xb:`bf16$2.0 4.0 6.0 8.0; 29.0 = +/((xh*0.5)+xb)+1.0",
        };
        for (checks) |expr| {
            const r = try s.eval(expr);
            defer s.heap.release(r);
            try std.testing.expect(r.isBool() and r.asBool());
        }
    }
    try acct.expectZeroLeaks();
}
