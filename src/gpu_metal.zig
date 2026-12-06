const std = @import("std");
const builtin = @import("builtin");

pub const is_apple_metal_host: bool = switch (builtin.os.tag) {
    .macos, .ios, .tvos, .visionos => builtin.cpu.arch == .aarch64 or builtin.cpu.arch == .x86_64,
    else => false,
};

pub const UnaryOp = enum(u8) {
    exp = 0,
    log = 1,
    sin = 2,
    cos = 3,
    tanh = 4,
    sqrt = 5,
};

pub const ReduceOp = enum(u8) {
    sum = 0,
    min = 1,
    max = 2,
};

pub const GpuMode = enum(u8) {
    off,
    auto,
    metal,
};

/// Describes a 16 KB page-aligned `DenseHeader` backing allocation that Metal can
/// wrap directly via `newBufferWithBytesNoCopy` without copying unified memory.
pub const NoCopySpan = struct {
    base: [*]u8,
    total_bytes: usize,
    offset: usize,
};

// Calibrated Apple Silicon dispatch thresholds (Metal only fires where it beats M4 AMX/vForce/NEON):
// - GEMM: M4 CPU Accelerate AMX wins up to ~1024^3 (0.07–2.8 ms); zero-copy Metal MPS wins >= 1536^3 (1.6x faster at 2048^3).
// - Unary transcendentals (exp/tanh/sin/cos/log): Accelerate vForce wins up to ~1M f32 (0.70 ms); zero-copy Metal wins >= 2M f32 (1.2x–6.8x faster).
pub const default_matmul_min_ops: usize = 1536 * 1536 * 1536;
pub const default_unary_min_len: usize = 2_097_152;

const Id = *anyopaque;
const Sel = *anyopaque;
const Class = *anyopaque;

const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

const MTLResourceStorageModeShared: usize = 0;
const MPSDataTypeFloat32: u32 = 0x10000000 | 32;

const ObjcGetClassFn = *const fn ([*:0]const u8) callconv(.c) ?Class;
const SelRegisterNameFn = *const fn ([*:0]const u8) callconv(.c) Sel;
const AutoreleasePushFn = *const fn () callconv(.c) ?*anyopaque;
const AutoreleasePopFn = *const fn (?*anyopaque) callconv(.c) void;
const CreateDeviceFn = *const fn () callconv(.c) ?Id;

const ObjcRuntime = struct {
    objc_msgSend: *const anyopaque,
    autoreleasePush: AutoreleasePushFn,
    autoreleasePop: AutoreleasePopFn,
    createSystemDefaultDevice: CreateDeviceFn,
    has_mps: bool,

    sel_alloc: Sel,
    sel_release: Sel,
    sel_stringWithUTF8String: Sel,
    sel_UTF8String: Sel,
    sel_name: Sel,
    sel_newCommandQueue: Sel,
    sel_newLibraryWithSource: Sel,
    sel_newFunctionWithName: Sel,
    sel_newComputePipelineState: Sel,
    sel_newBufferWithLength: Sel,
    sel_newBufferWithBytesNoCopy: Sel,
    sel_contents: Sel,
    sel_commandBuffer: Sel,
    sel_computeCommandEncoder: Sel,
    sel_setComputePipelineState: Sel,
    sel_setBufferOffsetAtIndex: Sel,
    sel_setBytesLengthAtIndex: Sel,
    sel_dispatchThreads: Sel,
    sel_dispatchThreadgroups: Sel,
    sel_endEncoding: Sel,
    sel_commit: Sel,
    sel_waitUntilCompleted: Sel,
    sel_maxTotalThreadsPerThreadgroup: Sel,
    sel_matrixDescriptor: Sel,
    sel_initWithBufferOffsetDesc: Sel,
    sel_initMatmul: Sel,
    sel_encodeMatmul: Sel,

    cls_NSString: Class,
    cls_MPSMatrixDescriptor: ?Class,
    cls_MPSMatrix: ?Class,
    cls_MPSMatrixMultiplication: ?Class,
};

var rt_init_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=loading, 2=ready, 3=failed
var rt_cached: ObjcRuntime = undefined;

fn lookup(comptime Fn: type, handle: *anyopaque, name: [*:0]const u8) ?Fn {
    const raw = std.c.dlsym(handle, name) orelse return null;
    return @ptrCast(@alignCast(raw));
}

fn loadObjcRuntime() ?*const ObjcRuntime {
    if (comptime !is_apple_metal_host) return null;
    const st = rt_init_state.load(.acquire);
    if (st == 2) return &rt_cached;
    if (st == 3) return null;

    if (rt_init_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        const ok = initObjcRuntimeInternal();
        rt_init_state.store(if (ok) 2 else 3, .release);
        return if (ok) &rt_cached else null;
    } else {
        while (true) {
            const cur = rt_init_state.load(.acquire);
            if (cur == 2) return &rt_cached;
            if (cur == 3) return null;
            std.atomic.spinLoopHint();
        }
    }
}

fn initObjcRuntimeInternal() bool {
    const objc_h = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true, .LOCAL = true }) orelse return false;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true, .LOCAL = true }) orelse return false;
    const metal_h = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true, .LOCAL = true }) orelse return false;
    const mps_h = std.c.dlopen("/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders", .{ .LAZY = true, .LOCAL = true });

    const get_cls = lookup(ObjcGetClassFn, objc_h, "objc_getClass") orelse return false;
    const reg_sel = lookup(SelRegisterNameFn, objc_h, "sel_registerName") orelse return false;
    const msg_send = std.c.dlsym(objc_h, "objc_msgSend") orelse return false;
    const ar_push = lookup(AutoreleasePushFn, objc_h, "objc_autoreleasePoolPush") orelse return false;
    const ar_pop = lookup(AutoreleasePopFn, objc_h, "objc_autoreleasePoolPop") orelse return false;
    const create_dev = lookup(CreateDeviceFn, metal_h, "MTLCreateSystemDefaultDevice") orelse return false;

    const cls_ns = get_cls("NSString") orelse return false;
    const cls_mps_desc = if (mps_h != null) get_cls("MPSMatrixDescriptor") else null;
    const cls_mps_mat = if (mps_h != null) get_cls("MPSMatrix") else null;
    const cls_mps_mm = if (mps_h != null) get_cls("MPSMatrixMultiplication") else null;

    rt_cached = .{
        .objc_msgSend = msg_send,
        .autoreleasePush = ar_push,
        .autoreleasePop = ar_pop,
        .createSystemDefaultDevice = create_dev,
        .has_mps = cls_mps_desc != null and cls_mps_mat != null and cls_mps_mm != null,
        .sel_alloc = reg_sel("alloc"),
        .sel_release = reg_sel("release"),
        .sel_stringWithUTF8String = reg_sel("stringWithUTF8String:"),
        .sel_UTF8String = reg_sel("UTF8String"),
        .sel_name = reg_sel("name"),
        .sel_newCommandQueue = reg_sel("newCommandQueue"),
        .sel_newLibraryWithSource = reg_sel("newLibraryWithSource:options:error:"),
        .sel_newFunctionWithName = reg_sel("newFunctionWithName:"),
        .sel_newComputePipelineState = reg_sel("newComputePipelineStateWithFunction:error:"),
        .sel_newBufferWithLength = reg_sel("newBufferWithLength:options:"),
        .sel_newBufferWithBytesNoCopy = reg_sel("newBufferWithBytesNoCopy:length:options:deallocator:"),
        .sel_contents = reg_sel("contents"),
        .sel_commandBuffer = reg_sel("commandBuffer"),
        .sel_computeCommandEncoder = reg_sel("computeCommandEncoder"),
        .sel_setComputePipelineState = reg_sel("setComputePipelineState:"),
        .sel_setBufferOffsetAtIndex = reg_sel("setBuffer:offset:atIndex:"),
        .sel_setBytesLengthAtIndex = reg_sel("setBytes:length:atIndex:"),
        .sel_dispatchThreads = reg_sel("dispatchThreads:threadsPerThreadgroup:"),
        .sel_dispatchThreadgroups = reg_sel("dispatchThreadgroups:threadsPerThreadgroup:"),
        .sel_endEncoding = reg_sel("endEncoding"),
        .sel_commit = reg_sel("commit"),
        .sel_waitUntilCompleted = reg_sel("waitUntilCompleted"),
        .sel_maxTotalThreadsPerThreadgroup = reg_sel("maxTotalThreadsPerThreadgroup"),
        .sel_matrixDescriptor = reg_sel("matrixDescriptorWithRows:columns:rowBytes:dataType:"),
        .sel_initWithBufferOffsetDesc = reg_sel("initWithBuffer:offset:descriptor:"),
        .sel_initMatmul = reg_sel("initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:"),
        .sel_encodeMatmul = reg_sel("encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:"),
        .cls_NSString = cls_ns,
        .cls_MPSMatrixDescriptor = cls_mps_desc,
        .cls_MPSMatrix = cls_mps_mat,
        .cls_MPSMatrixMultiplication = cls_mps_mm,
    };
    return true;
}

inline fn msgSend(rt: *const ObjcRuntime, comptime Fn: type) Fn {
    return @ptrCast(@alignCast(rt.objc_msgSend));
}

inline fn releaseObj(rt: *const ObjcRuntime, obj: ?Id) void {
    if (obj) |o| {
        const f = msgSend(rt, *const fn (Id, Sel) callconv(.c) void);
        f(o, rt.sel_release);
    }
}

inline fn nsString(rt: *const ObjcRuntime, cstr: [*:0]const u8) ?Id {
    const f = msgSend(rt, *const fn (Class, Sel, [*:0]const u8) callconv(.c) ?Id);
    return f(rt.cls_NSString, rt.sel_stringWithUTF8String, cstr);
}

// ---------------------------------------------------------------------------
// Minimal Embedded MSL Library (6 float4 unary transcendentals only)
// ---------------------------------------------------------------------------

const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\#define DEFINE_UNARY_F32(NAME, EXPR) \
    \\kernel void NAME(device const float* a [[buffer(0)]], \
    \\                 device float* out [[buffer(1)]], \
    \\                 constant uint& n [[buffer(2)]], \
    \\                 uint tid [[thread_position_in_grid]]) { \
    \\    uint base = tid * 4; \
    \\    if (base + 3 < n) { \
    \\        float4 x = *(device const float4*)(a + base); \
    \\        *(device float4*)(out + base) = (EXPR); \
    \\    } else { \
    \\        for (uint i = base; i < min(base + 4, n); ++i) { \
    \\            float x = a[i]; \
    \\            out[i] = (EXPR); \
    \\        } \
    \\    } \
    \\}
    \\
    \\DEFINE_UNARY_F32(unary_exp_f32, exp(x))
    \\DEFINE_UNARY_F32(unary_log_f32, log(x))
    \\DEFINE_UNARY_F32(unary_sin_f32, sin(x))
    \\DEFINE_UNARY_F32(unary_cos_f32, cos(x))
    \\DEFINE_UNARY_F32(unary_tanh_f32, tanh(x))
    \\DEFINE_UNARY_F32(unary_sqrt_f32, sqrt(x))
    \\
    \\kernel void reduce_f32(device const float* a [[buffer(0)]],
    \\                       device float* partials [[buffer(1)]],
    \\                       constant uint& n [[buffer(2)]],
    \\                       constant uint& op [[buffer(3)]],
    \\                       uint tid [[thread_position_in_threadgroup]],
    \\                       uint bid [[threadgroup_position_in_grid]],
    \\                       uint ntg [[threadgroups_per_grid]]) {
    \\    threadgroup float smem[256];
    \\    uint stride = ntg * 256u;
    \\    float acc = (op == 0u) ? 0.0f : ((op == 1u) ? INFINITY : -INFINITY);
    \\    for (uint i = bid * 256u + tid; i < n; i += stride) {
    \\        float v = a[i];
    \\        if (op == 0u) acc += v;
    \\        else if (op == 1u) acc = min(acc, v);
    \\        else acc = max(acc, v);
    \\    }
    \\    smem[tid] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = 128u; s > 0u; s >>= 1) {
    \\        if (tid < s) {
    \\            float o = smem[tid + s];
    \\            if (op == 0u) smem[tid] += o;
    \\            else if (op == 1u) smem[tid] = min(smem[tid], o);
    \\            else smem[tid] = max(smem[tid], o);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (tid == 0u) partials[bid] = smem[0];
    \\}
;

const PooledBuffer = struct {
    buf: ?Id = null,
    cap_bytes: usize = 0,
    ptr: ?[*]u8 = null,

    fn ensure(self: *PooledBuffer, rt: *const ObjcRuntime, device: Id, min_bytes: usize) bool {
        const need = @max(min_bytes, 4096);
        if (self.buf != null and self.cap_bytes >= need) return true;
        releaseObj(rt, self.buf);
        self.buf = null;
        self.cap_bytes = 0;
        self.ptr = null;

        var cap: usize = 65536;
        while (cap < need) cap *= 2;

        const f_new = msgSend(rt, *const fn (Id, Sel, usize, usize) callconv(.c) ?Id);
        const buf = f_new(device, rt.sel_newBufferWithLength, cap, MTLResourceStorageModeShared) orelse return false;
        const f_contents = msgSend(rt, *const fn (Id, Sel) callconv(.c) ?[*]u8);
        const ptr = f_contents(buf, rt.sel_contents) orelse {
            releaseObj(rt, buf);
            return false;
        };
        self.buf = buf;
        self.cap_bytes = cap;
        self.ptr = ptr;
        return true;
    }

    fn deinit(self: *PooledBuffer, rt: *const ObjcRuntime) void {
        releaseObj(rt, self.buf);
        self.* = .{};
    }
};

const MpsMatmulKey = struct {
    m: usize = 0,
    n: usize = 0,
    k: usize = 0,
    trans_a: bool = false,
    trans_b: bool = false,
};

const MpsMatmulCacheEntry = struct {
    key: MpsMatmulKey = .{},
    kernel: ?Id = null,
};

pub const MetalContext = struct {
    allocator: std.mem.Allocator,
    rt: *const ObjcRuntime,
    device: Id,
    queue: Id,
    library: Id,
    unary_pipes: [6]Id,
    reduce_pipe: Id,

    buf_a: PooledBuffer = .{},
    buf_b: PooledBuffer = .{},
    buf_out: PooledBuffer = .{},

    mps_cache: [8]MpsMatmulCacheEntry = @splat(.{}),
    mps_next_slot: usize = 0,

    matmul_min_ops: usize = default_matmul_min_ops,
    unary_min_len: usize = default_unary_min_len,

    dispatches_matmul: u64 = 0,
    dispatches_unary: u64 = 0,

    pub fn matmulMinOps(self: *const MetalContext, comptime _: type) usize {
        return self.matmul_min_ops;
    }

    pub fn init(allocator: std.mem.Allocator) ?*MetalContext {
        if (comptime !is_apple_metal_host) return null;
        const rt = loadObjcRuntime() orelse return null;

        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const device = rt.createSystemDefaultDevice() orelse return null;
        errdefer releaseObj(rt, device);

        const f_queue = msgSend(rt, *const fn (Id, Sel) callconv(.c) ?Id);
        const queue = f_queue(device, rt.sel_newCommandQueue) orelse return null;
        errdefer releaseObj(rt, queue);

        const ns_src = nsString(rt, msl_source.ptr) orelse return null;
        var err_obj: ?Id = null;
        const f_lib = msgSend(rt, *const fn (Id, Sel, Id, ?Id, *?Id) callconv(.c) ?Id);
        const library = f_lib(device, rt.sel_newLibraryWithSource, ns_src, null, &err_obj) orelse return null;
        errdefer releaseObj(rt, library);

        const unary_names = [_][*:0]const u8{
            "unary_exp_f32",
            "unary_log_f32",
            "unary_sin_f32",
            "unary_cos_f32",
            "unary_tanh_f32",
            "unary_sqrt_f32",
        };
        const self = allocator.create(MetalContext) catch return null;
        errdefer allocator.destroy(self);

        var unary_pipes: [6]?Id = @splat(null);
        errdefer for (unary_pipes) |p| releaseObj(rt, p);
        for (unary_names, 0..) |name, i| {
            unary_pipes[i] = compilePipeline(rt, device, library, name) orelse return null;
        }
        const reduce_pipe = compilePipeline(rt, device, library, "reduce_f32") orelse return null;
        errdefer releaseObj(rt, reduce_pipe);

        self.* = .{
            .allocator = allocator,
            .rt = rt,
            .device = device,
            .queue = queue,
            .library = library,
            .unary_pipes = .{ unary_pipes[0].?, unary_pipes[1].?, unary_pipes[2].?, unary_pipes[3].?, unary_pipes[4].?, unary_pipes[5].? },
            .reduce_pipe = reduce_pipe,
        };
        return self;
    }

    pub fn deinit(self: *MetalContext) void {
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        for (&self.mps_cache) |*entry| {
            releaseObj(rt, entry.kernel);
            entry.kernel = null;
        }
        self.buf_a.deinit(rt);
        self.buf_b.deinit(rt);
        self.buf_out.deinit(rt);
        for (self.unary_pipes) |p| releaseObj(rt, p);
        releaseObj(rt, self.reduce_pipe);
        releaseObj(rt, self.library);
        releaseObj(rt, self.queue);
        releaseObj(rt, self.device);
        self.allocator.destroy(self);
    }

    pub fn backendLabel(_: *const MetalContext) []const u8 {
        return "metal";
    }

    pub fn deviceName(self: *const MetalContext) []const u8 {
        const rt = self.rt;
        const f_name = msgSend(rt, *const fn (Id, Sel) callconv(.c) ?Id);
        const ns = f_name(self.device, rt.sel_name) orelse return "Apple Metal GPU";
        const f_utf8 = msgSend(rt, *const fn (Id, Sel) callconv(.c) ?[*:0]const u8);
        const cstr = f_utf8(ns, rt.sel_UTF8String) orelse return "Apple Metal GPU";
        return std.mem.span(cstr);
    }

    pub fn unaryF32(self: *MetalContext, op: UnaryOp, a: []const f32, out: []f32) bool {
        return self.unaryF32NoCopy(op, a, out, null, null);
    }

    pub fn unaryF32NoCopy(
        self: *MetalContext,
        op: UnaryOp,
        a: []const f32,
        out: []f32,
        a_nc: ?NoCopySpan,
        out_nc: ?NoCopySpan,
    ) bool {
        const n = a.len;
        if (n == 0 or n != out.len or n > std.math.maxInt(u32)) return false;
        const bytes = n * @sizeOf(f32);
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const same_base = a_nc != null and out_nc != null and a_nc.?.base == out_nc.?.base;
        const nc_a = tryWrapNoCopy(rt, self.device, a_nc);
        defer releaseObj(rt, nc_a);
        const nc_out = if (same_base) nc_a else tryWrapNoCopy(rt, self.device, out_nc);
        defer if (!same_base) releaseObj(rt, nc_out);

        var a_buf: Id = undefined;
        var a_off: usize = 0;
        if (nc_a) |b| {
            a_buf = b;
            a_off = a_nc.?.offset;
        } else {
            if (!self.buf_a.ensure(rt, self.device, bytes)) return false;
            @memcpy(self.buf_a.ptr.?[0..bytes], std.mem.sliceAsBytes(a));
            a_buf = self.buf_a.buf.?;
        }

        var out_buf: Id = undefined;
        var out_off: usize = 0;
        if (nc_out) |b| {
            out_buf = b;
            out_off = out_nc.?.offset;
        } else {
            if (!self.buf_out.ensure(rt, self.device, bytes)) return false;
            out_buf = self.buf_out.buf.?;
        }

        const cmd = newCommandBuffer(rt, self.queue) orelse return false;
        const enc = newComputeEncoder(rt, cmd) orelse return false;

        const pipe = self.unary_pipes[@intFromEnum(op)];
        setPipeline(rt, enc, pipe);
        setBuffer(rt, enc, a_buf, a_off, 0);
        setBuffer(rt, enc, out_buf, out_off, 1);
        var n_u32: u32 = @intCast(n);
        setBytes(rt, enc, &n_u32, @sizeOf(u32), 2);

        dispatch1D(rt, enc, pipe, (n + 3) / 4);
        endCommitWait(rt, enc, cmd);

        if (nc_out == null) {
            @memcpy(std.mem.sliceAsBytes(out), self.buf_out.ptr.?[0..bytes]);
        }
        self.dispatches_unary += 1;
        return true;
    }

    pub fn reduceF32NoCopy(
        self: *MetalContext,
        op: ReduceOp,
        a: []const f32,
        a_nc: ?NoCopySpan,
    ) ?f32 {
        const n = a.len;
        if (n == 0 or n > std.math.maxInt(u32)) return null;
        const bytes = n * @sizeOf(f32);
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const nc_a = tryWrapNoCopy(rt, self.device, a_nc);
        defer releaseObj(rt, nc_a);

        var a_buf: Id = undefined;
        var a_off: usize = 0;
        if (nc_a) |b| {
            a_buf = b;
            a_off = a_nc.?.offset;
        } else {
            if (!self.buf_a.ensure(rt, self.device, bytes)) return null;
            @memcpy(self.buf_a.ptr.?[0..bytes], std.mem.sliceAsBytes(a));
            a_buf = self.buf_a.buf.?;
        }

        const grid: usize = @min((n + 255) / 256, 1024);
        const part_bytes = grid * @sizeOf(f32);
        if (!self.buf_out.ensure(rt, self.device, part_bytes)) return null;

        const cmd = newCommandBuffer(rt, self.queue) orelse return null;
        const enc = newComputeEncoder(rt, cmd) orelse return null;

        setPipeline(rt, enc, self.reduce_pipe);
        setBuffer(rt, enc, a_buf, a_off, 0);
        setBuffer(rt, enc, self.buf_out.buf.?, 0, 1);
        var n_u32: u32 = @intCast(n);
        var op_u32: u32 = @intFromEnum(op);
        setBytes(rt, enc, &n_u32, @sizeOf(u32), 2);
        setBytes(rt, enc, &op_u32, @sizeOf(u32), 3);

        const f_disp_tg = msgSend(rt, *const fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void);
        f_disp_tg(enc, rt.sel_dispatchThreadgroups, .{ .width = grid, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        endCommitWait(rt, enc, cmd);

        const partials: [*]const f32 = @ptrCast(@alignCast(self.buf_out.ptr.?));
        self.dispatches_unary += 1;
        return switch (op) {
            .sum => blk: {
                var total: f64 = 0.0;
                for (partials[0..grid]) |p| total += @as(f64, p);
                break :blk @floatCast(total);
            },
            .min => blk: {
                var acc: f32 = partials[0];
                for (partials[1..grid]) |p| acc = @min(acc, p);
                break :blk acc;
            },
            .max => blk: {
                var acc: f32 = partials[0];
                for (partials[1..grid]) |p| acc = @max(acc, p);
                break :blk acc;
            },
        };
    }

    pub fn matmulF32(
        self: *MetalContext,
        m: usize,
        n: usize,
        k: usize,
        a: []const f32,
        lda: usize,
        trans_a: bool,
        b: []const f32,
        ldb: usize,
        trans_b: bool,
        out: []f32,
        ldc: usize,
    ) bool {
        return self.matmulF32NoCopy(m, n, k, a, lda, trans_a, b, ldb, trans_b, out, ldc, null, null, null);
    }

    /// Hardware-accelerated FP32 2D GEMM via Apple `MPSMatrixMultiplication`
    /// (`C[m x n] = op(A) * op(B)` where `op(A)` is `m x k` and `op(B)` is `k x n`).
    pub fn matmulF32NoCopy(
        self: *MetalContext,
        m: usize,
        n: usize,
        k: usize,
        a: []const f32,
        lda: usize,
        trans_a: bool,
        b: []const f32,
        ldb: usize,
        trans_b: bool,
        out: []f32,
        ldc: usize,
        a_nc: ?NoCopySpan,
        b_nc: ?NoCopySpan,
        c_nc: ?NoCopySpan,
    ) bool {
        const rt = self.rt;
        if (!rt.has_mps or m == 0 or n == 0 or k == 0) return false;

        const a_rows = if (trans_a) k else m;
        const a_cols = if (trans_a) m else k;
        const b_rows = if (trans_b) n else k;
        const b_cols = if (trans_b) k else n;

        const a_bytes = a_rows * a_cols * @sizeOf(f32);
        const b_bytes = b_rows * b_cols * @sizeOf(f32);
        const c_bytes = m * n * @sizeOf(f32);

        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const nc_a = if (lda == a_cols) tryWrapNoCopy(rt, self.device, a_nc) else null;
        defer releaseObj(rt, nc_a);
        const nc_b = if (ldb == b_cols) tryWrapNoCopy(rt, self.device, b_nc) else null;
        defer releaseObj(rt, nc_b);
        const nc_c = if (ldc == n) tryWrapNoCopy(rt, self.device, c_nc) else null;
        defer releaseObj(rt, nc_c);

        var a_buf: Id = undefined;
        var a_off: usize = 0;
        if (nc_a) |buf| {
            a_buf = buf;
            a_off = a_nc.?.offset;
        } else {
            if (!self.buf_a.ensure(rt, self.device, a_bytes)) return false;
            copyMatrixF32(self.buf_a.ptr.?, a, a_rows, a_cols, lda);
            a_buf = self.buf_a.buf.?;
        }

        var b_buf: Id = undefined;
        var b_off: usize = 0;
        if (nc_b) |buf| {
            b_buf = buf;
            b_off = b_nc.?.offset;
        } else {
            if (!self.buf_b.ensure(rt, self.device, b_bytes)) return false;
            copyMatrixF32(self.buf_b.ptr.?, b, b_rows, b_cols, ldb);
            b_buf = self.buf_b.buf.?;
        }

        var c_buf: Id = undefined;
        var c_off: usize = 0;
        if (nc_c) |buf| {
            c_buf = buf;
            c_off = c_nc.?.offset;
        } else {
            if (!self.buf_out.ensure(rt, self.device, c_bytes)) return false;
            c_buf = self.buf_out.buf.?;
        }

        const f_desc = msgSend(rt, *const fn (Class, Sel, usize, usize, usize, u32) callconv(.c) ?Id);
        const desc_a = f_desc(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptor, a_rows, a_cols, a_cols * 4, MPSDataTypeFloat32) orelse return false;
        const desc_b = f_desc(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptor, b_rows, b_cols, b_cols * 4, MPSDataTypeFloat32) orelse return false;
        const desc_c = f_desc(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptor, m, n, n * 4, MPSDataTypeFloat32) orelse return false;

        const f_alloc = msgSend(rt, *const fn (Class, Sel) callconv(.c) ?Id);
        const f_init_mat_off = msgSend(rt, *const fn (Id, Sel, Id, usize, Id) callconv(.c) ?Id);
        const mat_a = f_init_mat_off(f_alloc(rt.cls_MPSMatrix.?, rt.sel_alloc) orelse return false, rt.sel_initWithBufferOffsetDesc, a_buf, a_off, desc_a) orelse return false;
        defer releaseObj(rt, mat_a);
        const mat_b = f_init_mat_off(f_alloc(rt.cls_MPSMatrix.?, rt.sel_alloc) orelse return false, rt.sel_initWithBufferOffsetDesc, b_buf, b_off, desc_b) orelse return false;
        defer releaseObj(rt, mat_b);
        const mat_c = f_init_mat_off(f_alloc(rt.cls_MPSMatrix.?, rt.sel_alloc) orelse return false, rt.sel_initWithBufferOffsetDesc, c_buf, c_off, desc_c) orelse return false;
        defer releaseObj(rt, mat_c);

        const mm_kernel = self.getOrCreateMpsMatmul(.{
            .m = m,
            .n = n,
            .k = k,
            .trans_a = trans_a,
            .trans_b = trans_b,
        }) orelse return false;

        const cmd = newCommandBuffer(rt, self.queue) orelse return false;
        const f_encode = msgSend(rt, *const fn (Id, Sel, Id, Id, Id, Id) callconv(.c) void);
        f_encode(mm_kernel, rt.sel_encodeMatmul, cmd, mat_a, mat_b, mat_c);

        const f_commit = msgSend(rt, *const fn (Id, Sel) callconv(.c) void);
        f_commit(cmd, rt.sel_commit);
        f_commit(cmd, rt.sel_waitUntilCompleted);

        if (nc_c == null) {
            if (ldc == n) {
                @memcpy(std.mem.sliceAsBytes(out[0 .. m * n]), self.buf_out.ptr.?[0..c_bytes]);
            } else {
                const src: [*]const f32 = @ptrCast(@alignCast(self.buf_out.ptr.?));
                for (0..m) |r| {
                    @memcpy(out[r * ldc .. r * ldc + n], src[r * n .. r * n + n]);
                }
            }
        }
        self.dispatches_matmul += 1;
        return true;
    }

    fn getOrCreateMpsMatmul(self: *MetalContext, key: MpsMatmulKey) ?Id {
        for (&self.mps_cache) |*entry| {
            if (entry.kernel != null and std.meta.eql(entry.key, key)) {
                return entry.kernel;
            }
        }
        const rt = self.rt;
        const f_alloc = msgSend(rt, *const fn (Class, Sel) callconv(.c) ?Id);
        const raw = f_alloc(rt.cls_MPSMatrixMultiplication.?, rt.sel_alloc) orelse return null;
        const f_init = msgSend(rt, *const fn (Id, Sel, Id, bool, bool, usize, usize, usize, f64, f64) callconv(.c) ?Id);
        const kernel = f_init(
            raw,
            rt.sel_initMatmul,
            self.device,
            key.trans_a,
            key.trans_b,
            key.m,
            key.n,
            key.k,
            1.0,
            0.0,
        ) orelse return null;

        const slot = &self.mps_cache[self.mps_next_slot];
        releaseObj(rt, slot.kernel);
        slot.* = .{ .key = key, .kernel = kernel };
        self.mps_next_slot = (self.mps_next_slot + 1) % self.mps_cache.len;
        return kernel;
    }
};

fn tryWrapNoCopy(rt: *const ObjcRuntime, device: Id, span_opt: ?NoCopySpan) ?Id {
    const s = span_opt orelse return null;
    if (s.total_bytes < 65536) return null;
    if ((@intFromPtr(s.base) & 16383) != 0 or (s.total_bytes & 16383) != 0) return null;
    const f_nc = msgSend(rt, *const fn (Id, Sel, [*]u8, usize, usize, ?*anyopaque) callconv(.c) ?Id);
    return f_nc(device, rt.sel_newBufferWithBytesNoCopy, s.base, s.total_bytes, MTLResourceStorageModeShared, null);
}

fn copyMatrixF32(dst_bytes: [*]u8, src: []const f32, rows: usize, cols: usize, ld: usize) void {
    if (ld == cols) {
        const nbytes = rows * cols * @sizeOf(f32);
        @memcpy(dst_bytes[0..nbytes], std.mem.sliceAsBytes(src[0 .. rows * cols]));
    } else {
        const dst: [*]f32 = @ptrCast(@alignCast(dst_bytes));
        for (0..rows) |r| {
            @memcpy(dst[r * cols .. r * cols + cols], src[r * ld .. r * ld + cols]);
        }
    }
}

fn compilePipeline(rt: *const ObjcRuntime, device: Id, library: Id, name: [*:0]const u8) ?Id {
    const ns_name = nsString(rt, name) orelse return null;
    const f_fn = msgSend(rt, *const fn (Id, Sel, Id) callconv(.c) ?Id);
    const func = f_fn(library, rt.sel_newFunctionWithName, ns_name) orelse return null;
    defer releaseObj(rt, func);

    var err_obj: ?Id = null;
    const f_pipe = msgSend(rt, *const fn (Id, Sel, Id, *?Id) callconv(.c) ?Id);
    return f_pipe(device, rt.sel_newComputePipelineState, func, &err_obj);
}

inline fn newCommandBuffer(rt: *const ObjcRuntime, queue: Id) ?Id {
    const f = msgSend(rt, *const fn (Id, Sel) callconv(.c) ?Id);
    return f(queue, rt.sel_commandBuffer);
}

inline fn newComputeEncoder(rt: *const ObjcRuntime, cmd: Id) ?Id {
    const f = msgSend(rt, *const fn (Id, Sel) callconv(.c) ?Id);
    return f(cmd, rt.sel_computeCommandEncoder);
}

inline fn setPipeline(rt: *const ObjcRuntime, enc: Id, pipe: Id) void {
    const f = msgSend(rt, *const fn (Id, Sel, Id) callconv(.c) void);
    f(enc, rt.sel_setComputePipelineState, pipe);
}

inline fn setBuffer(rt: *const ObjcRuntime, enc: Id, buf: Id, offset: usize, idx: usize) void {
    const f = msgSend(rt, *const fn (Id, Sel, Id, usize, usize) callconv(.c) void);
    f(enc, rt.sel_setBufferOffsetAtIndex, buf, offset, idx);
}

inline fn setBytes(rt: *const ObjcRuntime, enc: Id, ptr: *const anyopaque, len: usize, idx: usize) void {
    const f = msgSend(rt, *const fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void);
    f(enc, rt.sel_setBytesLengthAtIndex, ptr, len, idx);
}

inline fn dispatch1D(rt: *const ObjcRuntime, enc: Id, pipe: Id, threads: usize) void {
    const f_max = msgSend(rt, *const fn (Id, Sel) callconv(.c) usize);
    const max_tg = @min(@max(f_max(pipe, rt.sel_maxTotalThreadsPerThreadgroup), 64), 256);
    const tg = @min(max_tg, threads);
    const f_disp = msgSend(rt, *const fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void);
    f_disp(enc, rt.sel_dispatchThreads, .{ .width = threads, .height = 1, .depth = 1 }, .{ .width = tg, .height = 1, .depth = 1 });
}

inline fn endCommitWait(rt: *const ObjcRuntime, enc: Id, cmd: Id) void {
    const f = msgSend(rt, *const fn (Id, Sel) callconv(.c) void);
    f(enc, rt.sel_endEncoding);
    f(cmd, rt.sel_commit);
    f(cmd, rt.sel_waitUntilCompleted);
}

// ---------------------------------------------------------------------------
// Oracle Tests (gracefully skipped in headless/sandboxed environments)
// ---------------------------------------------------------------------------

test "MetalContext unary transcendentals and MPS matmul match CPU oracle when available" {
    const ctx = MetalContext.init(std.testing.allocator) orelse return;
    defer ctx.deinit();

    // 1. Unary exp / tanh (non-multiple of 4 to test tail handling)
    const n: usize = 1029;
    var a: [n]f32 = undefined;
    var out: [n]f32 = undefined;
    for (0..n) |i| a[i] = @as(f32, @floatFromInt(i)) * 0.005 - 2.5;

    try std.testing.expect(ctx.unaryF32(.exp, &a, &out));
    for (0..n) |i| try std.testing.expectApproxEqRel(@exp(a[i]), out[i], 1e-4);

    try std.testing.expect(ctx.unaryF32(.tanh, &a, &out));
    for (0..n) |i| try std.testing.expectApproxEqAbs(@as(f32, @floatCast(std.math.tanh(@as(f64, a[i])))), out[i], 1e-4);

    // 1b. Reductions (sum / min / max, non-multiple of 256)
    var cpu_sum: f64 = 0.0;
    var cpu_min: f32 = a[0];
    var cpu_max: f32 = a[0];
    for (a) |v| {
        cpu_sum += @as(f64, v);
        cpu_min = @min(cpu_min, v);
        cpu_max = @max(cpu_max, v);
    }
    try std.testing.expectApproxEqRel(@as(f32, @floatCast(cpu_sum)), ctx.reduceF32NoCopy(.sum, &a, null).?, 1e-4);
    try std.testing.expectEqual(cpu_min, ctx.reduceF32NoCopy(.min, &a, null).?);
    try std.testing.expectEqual(cpu_max, ctx.reduceF32NoCopy(.max, &a, null).?);

    // 2. MPS 2D Matmul (including transposeRight)
    const m: usize = 16;
    const k: usize = 12;
    const cols: usize = 10;
    var ma: [m * k]f32 = undefined;
    var mb: [cols * k]f32 = undefined;
    var mc: [m * cols]f32 = undefined;
    for (&ma, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.5;
    for (&mb, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.25;
    try std.testing.expect(ctx.matmulF32(m, cols, k, &ma, k, false, &mb, k, true, &mc, cols));
    for (0..m) |r| {
        for (0..cols) |c| {
            var acc: f32 = 0;
            for (0..k) |t| acc += ma[r * k + t] * mb[c * k + t];
            try std.testing.expectApproxEqAbs(acc, mc[r * cols + c], 1e-3);
        }
    }
}
