const std = @import("std");
const builtin = @import("builtin");
const heap_mod = @import("heap.zig");
const fusion_mod = @import("fusion.zig");
const DenseHeader = heap_mod.DenseHeader;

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
const MPSDataTypeFloat16: u32 = 0x10000000 | 16;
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
    sel_retain: Sel,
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
    sel_matrixDescriptorBatched: Sel,
    sel_initWithBufferOffsetDesc: Sel,
    sel_initMatmul: Sel,
    sel_setBatchSize: Sel,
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
        .sel_retain = reg_sel("retain"),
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
        .sel_matrixDescriptorBatched = reg_sel("matrixDescriptorWithRows:columns:matrices:rowBytes:matrixBytes:dataType:"),
        .sel_initWithBufferOffsetDesc = reg_sel("initWithBuffer:offset:descriptor:"),
        .sel_initMatmul = reg_sel("initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:"),
        .sel_setBatchSize = reg_sel("setBatchSize:"),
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

inline fn retainObj(rt: *const ObjcRuntime, obj: ?Id) void {
    if (obj) |o| {
        const f = msgSend(rt, *const fn (Id, Sel) callconv(.c) ?Id);
        _ = f(o, rt.sel_retain);
    }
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
// Minimal Embedded MSL Library (unary, binary, binary-scalar, simdgroup reduce)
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
    \\inline float4 eval_bin4(float4 x, float4 y, uint op) {
    \\    switch (op) {
    \\        case 0u: return x + y;
    \\        case 1u: return x - y;
    \\        case 2u: return x * y;
    \\        case 3u: return x / y;
    \\        case 4u: return min(x, y);
    \\        default: return max(x, y);
    \\    }
    \\}
    \\
    \\inline float eval_bin1(float x, float y, uint op) {
    \\    switch (op) {
    \\        case 0u: return x + y;
    \\        case 1u: return x - y;
    \\        case 2u: return x * y;
    \\        case 3u: return x / y;
    \\        case 4u: return min(x, y);
    \\        default: return max(x, y);
    \\    }
    \\}
    \\
    \\kernel void binary_f32(device const float* a [[buffer(0)]],
    \\                       device const float* b [[buffer(1)]],
    \\                       device float* out [[buffer(2)]],
    \\                       constant uint& n [[buffer(3)]],
    \\                       constant uint& op [[buffer(4)]],
    \\                       uint tid [[thread_position_in_grid]]) {
    \\    uint base = tid * 4;
    \\    if (base + 3 < n) {
    \\        float4 x = *(device const float4*)(a + base);
    \\        float4 y = *(device const float4*)(b + base);
    \\        *(device float4*)(out + base) = eval_bin4(x, y, op);
    \\    } else {
    \\        for (uint i = base; i < min(base + 4, n); ++i) {
    \\            out[i] = eval_bin1(a[i], b[i], op);
    \\        }
    \\    }
    \\}
    \\
    \\kernel void binary_scalar_f32(device const float* a [[buffer(0)]],
    \\                              device float* out [[buffer(1)]],
    \\                              constant uint& n [[buffer(2)]],
    \\                              constant uint& op [[buffer(3)]],
    \\                              constant float& scalar [[buffer(4)]],
    \\                              constant uint& swap [[buffer(5)]],
    \\                              uint tid [[thread_position_in_grid]]) {
    \\    uint base = tid * 4;
    \\    if (base + 3 < n) {
    \\        float4 x = *(device const float4*)(a + base);
    \\        float4 s = float4(scalar);
    \\        *(device float4*)(out + base) = swap ? eval_bin4(s, x, op) : eval_bin4(x, s, op);
    \\    } else {
    \\        for (uint i = base; i < min(base + 4, n); ++i) {
    \\            float x = a[i];
    \\            out[i] = swap ? eval_bin1(scalar, x, op) : eval_bin1(x, scalar, op);
    \\        }
    \\    }
    \\}
    \\
    \\kernel void reduce_f32(device const float* a [[buffer(0)]],
    \\                       device float* partials [[buffer(1)]],
    \\                       constant uint& n [[buffer(2)]],
    \\                       constant uint& op [[buffer(3)]],
    \\                       uint tid [[thread_position_in_threadgroup]],
    \\                       uint bid [[threadgroup_position_in_grid]],
    \\                       uint ntg [[threadgroups_per_grid]],
    \\                       uint simd_lane [[thread_index_in_simdgroup]],
    \\                       uint simd_idx [[simdgroup_index_in_threadgroup]],
    \\                       uint simd_size [[threads_per_simdgroup]]) {
    \\    threadgroup float smem[32];
    \\    float ident = (op == 0u) ? 0.0f : ((op == 1u) ? INFINITY : -INFINITY);
    \\    float4 acc4 = float4(ident);
    \\    uint n4 = n >> 2;
    \\    uint stride4 = ntg * 256u;
    \\    device const float4* a4 = (device const float4*)a;
    \\    for (uint i = bid * 256u + tid; i < n4; i += stride4) {
    \\        float4 v = a4[i];
    \\        if (op == 0u) acc4 += v;
    \\        else if (op == 1u) acc4 = min(acc4, v);
    \\        else acc4 = max(acc4, v);
    \\    }
    \\    float acc;
    \\    if (op == 0u) acc = (acc4.x + acc4.y) + (acc4.z + acc4.w);
    \\    else if (op == 1u) acc = min(min(acc4.x, acc4.y), min(acc4.z, acc4.w));
    \\    else acc = max(max(acc4.x, acc4.y), max(acc4.z, acc4.w));
    \\    if (bid == 0u && tid < (n & 3u)) {
    \\        float v = a[(n4 << 2) + tid];
    \\        if (op == 0u) acc += v;
    \\        else if (op == 1u) acc = min(acc, v);
    \\        else acc = max(acc, v);
    \\    }
    \\    if (op == 0u) acc = simd_sum(acc);
    \\    else if (op == 1u) acc = simd_min(acc);
    \\    else acc = simd_max(acc);
    \\    if (simd_lane == 0u) smem[simd_idx] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tid == 0u) {
    \\        uint n_simd = (256u + simd_size - 1u) / simd_size;
    \\        float total = smem[0];
    \\        for (uint k = 1u; k < n_simd; ++k) {
    \\            float v = smem[k];
    \\            if (op == 0u) total += v;
    \\            else if (op == 1u) total = min(total, v);
    \\            else total = max(total, v);
    \\        }
    \\        partials[bid] = total;
    \\    }
    \\}
    \\
    \\inline float load_any_f(device const uchar* base, uint dt, uint idx) {
    \\    if (dt == 0u) return ((device const float*)base)[idx];
    \\    if (dt == 1u) return float(((device const half*)base)[idx]);
    \\    return as_type<float>(uint(((device const ushort*)base)[idx]) << 16u);
    \\}
    \\
    \\kernel void reduce_rows_small_f32(device const uchar* a [[buffer(0)]],
    \\                                  device float* out [[buffer(1)]],
    \\                                  constant uint& rows [[buffer(2)]],
    \\                                  constant uint& cols [[buffer(3)]],
    \\                                  constant uint& op_raw [[buffer(4)]],
    \\                                  uint r [[thread_position_in_grid]]) {
    \\    if (r >= rows) return;
    \\    uint dt = op_raw >> 8u;
    \\    uint op = op_raw & 0xffu;
    \\    uint roff = r * cols;
    \\    float acc = (op == 0u) ? 0.0f : load_any_f(a, dt, roff);
    \\    uint c0 = (op == 0u) ? 0u : 1u;
    \\    for (uint c = c0; c < cols; ++c) {
    \\        float v = load_any_f(a, dt, roff + c);
    \\        if (op == 0u) acc += v;
    \\        else if (op == 1u) acc = min(acc, v);
    \\        else acc = max(acc, v);
    \\    }
    \\    out[r] = acc;
    \\}
    \\
    \\kernel void reduce_rows_wide_f32(device const uchar* a [[buffer(0)]],
    \\                                 device float* out [[buffer(1)]],
    \\                                 constant uint& cols [[buffer(2)]],
    \\                                 constant uint& op_raw [[buffer(3)]],
    \\                                 uint tid [[thread_position_in_threadgroup]],
    \\                                 uint r [[threadgroup_position_in_grid]],
    \\                                 uint simd_lane [[thread_index_in_simdgroup]],
    \\                                 uint simd_idx [[simdgroup_index_in_threadgroup]],
    \\                                 uint simd_size [[threads_per_simdgroup]]) {
    \\    threadgroup float smem[32];
    \\    uint dt = op_raw >> 8u;
    \\    uint op = op_raw & 0xffu;
    \\    uint roff = r * cols;
    \\    float ident = (op == 0u) ? 0.0f : ((op == 1u) ? INFINITY : -INFINITY);
    \\    float acc = ident;
    \\    for (uint c = tid; c < cols; c += 256u) {
    \\        float v = load_any_f(a, dt, roff + c);
    \\        if (op == 0u) acc += v;
    \\        else if (op == 1u) acc = min(acc, v);
    \\        else acc = max(acc, v);
    \\    }
    \\    if (op == 0u) acc = simd_sum(acc);
    \\    else if (op == 1u) acc = simd_min(acc);
    \\    else acc = simd_max(acc);
    \\    if (simd_lane == 0u) smem[simd_idx] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (tid == 0u) {
    \\        uint n_simd = (256u + simd_size - 1u) / simd_size;
    \\        float total = smem[0];
    \\        for (uint k = 1u; k < n_simd; ++k) {
    \\            float v = smem[k];
    \\            if (op == 0u) total += v;
    \\            else if (op == 1u) total = min(total, v);
    \\            else total = max(total, v);
    \\        }
    \\        out[r] = total;
    \\    }
    \\}
    \\
    \\kernel void argmax_rows_small_f32(device const uchar* a [[buffer(0)]],
    \\                                  device int* out [[buffer(1)]],
    \\                                  constant uint& rows [[buffer(2)]],
    \\                                  constant uint& cols [[buffer(3)]],
    \\                                  constant uint& desc_raw [[buffer(4)]],
    \\                                  uint r [[thread_position_in_grid]]) {
    \\    if (r >= rows) return;
    \\    uint dt = desc_raw >> 8u;
    \\    uint desc = desc_raw & 0xffu;
    \\    uint roff = r * cols;
    \\    float best = load_any_f(a, dt, roff);
    \\    uint best_idx = 0u;
    \\    for (uint c = 1u; c < cols; ++c) {
    \\        float v = load_any_f(a, dt, roff + c);
    \\        bool better = desc ? ((isnan(best) && !isnan(v)) || (v > best))
    \\                           : ((!isnan(best) && isnan(v)) || (v < best));
    \\        if (better) { best = v; best_idx = c; }
    \\    }
    \\    out[r] = (int)best_idx;
    \\}
    \\
    \\kernel void argmax_rows_wide_f32(device const uchar* a [[buffer(0)]],
    \\                                 device int* out [[buffer(1)]],
    \\                                 constant uint& cols [[buffer(2)]],
    \\                                 constant uint& desc_raw [[buffer(3)]],
    \\                                 uint tid [[thread_position_in_threadgroup]],
    \\                                 uint r [[threadgroup_position_in_grid]]) {
    \\    threadgroup float s_val[256];
    \\    threadgroup uint s_idx[256];
    \\    uint dt = desc_raw >> 8u;
    \\    uint desc = desc_raw & 0xffu;
    \\    uint roff = r * cols;
    \\    float best = desc ? -INFINITY : INFINITY;
    \\    uint best_idx = 0xFFFFFFFFu;
    \\    for (uint c = tid; c < cols; c += 256u) {
    \\        float v = load_any_f(a, dt, roff + c);
    \\        bool better = (best_idx == 0xFFFFFFFFu) ||
    \\            (desc ? ((isnan(best) && !isnan(v)) || (v > best) || (v == best && c < best_idx))
    \\                  : ((!isnan(best) && isnan(v)) || (v < best) || (v == best && c < best_idx)));
    \\        if (better) { best = v; best_idx = c; }
    \\    }
    \\    s_val[tid] = best;
    \\    s_idx[tid] = best_idx;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = 128u; s > 0u; s >>= 1) {
    \\        if (tid < s) {
    \\            uint oi = s_idx[tid + s];
    \\            if (oi != 0xFFFFFFFFu) {
    \\                float ov = s_val[tid + s];
    \\                float bv = s_val[tid];
    \\                uint bi = s_idx[tid];
    \\                bool better = (bi == 0xFFFFFFFFu) ||
    \\                    (desc ? ((isnan(bv) && !isnan(ov)) || (ov > bv) || (ov == bv && oi < bi))
    \\                          : ((!isnan(bv) && isnan(ov)) || (ov < bv) || (ov == bv && oi < bi)));
    \\                if (better) { s_val[tid] = ov; s_idx[tid] = oi; }
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (tid == 0u) out[r] = (int)((s_idx[0] == 0xFFFFFFFFu) ? 0u : s_idx[0]);
    \\}
    \\
    \\kernel void broadcast2d_f32(device const uchar* a [[buffer(0)]],
    \\                            device const uchar* v [[buffer(1)]],
    \\                            device float* out [[buffer(2)]],
    \\                            constant uint& n [[buffer(3)]],
    \\                            constant uint& cols [[buffer(4)]],
    \\                            constant uint& op_raw [[buffer(5)]],
    \\                            constant uint& by_row [[buffer(6)]],
    \\                            constant uint& swap [[buffer(7)]],
    \\                            uint tid [[thread_position_in_grid]]) {
    \\    uint base = tid * 4u;
    \\    if (base >= n) return;
    \\    uint adt = (op_raw >> 8u) & 3u;
    \\    uint vdt = (op_raw >> 10u) & 3u;
    \\    uint op = op_raw & 0xffu;
    \\    if (adt == 0u && vdt == 0u) {
    \\        device const float* af = (device const float*)a;
    \\        device const float* vf = (device const float*)v;
    \\        if (!by_row && base + 3u < n && (base / cols) == ((base + 3u) / cols)) {
    \\            float4 x = *(device const float4*)(af + base);
    \\            float4 s = float4(vf[base / cols]);
    \\            *(device float4*)(out + base) = swap ? eval_bin4(s, x, op) : eval_bin4(x, s, op);
    \\            return;
    \\        }
    \\        if (by_row && base + 3u < n && (base % cols) + 3u < cols) {
    \\            uint c = base % cols;
    \\            float4 x = *(device const float4*)(af + base);
    \\            float4 y = float4(vf[c], vf[c + 1u], vf[c + 2u], vf[c + 3u]);
    \\            *(device float4*)(out + base) = swap ? eval_bin4(y, x, op) : eval_bin4(x, y, op);
    \\            return;
    \\        }
    \\    }
    \\    for (uint i = base; i < min(base + 4u, n); ++i) {
    \\        float ae = load_any_f(a, adt, i);
    \\        float ve = load_any_f(v, vdt, by_row ? (i % cols) : (i / cols));
    \\        out[i] = swap ? eval_bin1(ve, ae, op) : eval_bin1(ae, ve, op);
    \\    }
    \\}
    \\
    \\kernel void bf16_to_f32(device const ushort* src [[buffer(0)]],
    \\                        device float* dst [[buffer(1)]],
    \\                        constant uint& n [[buffer(2)]],
    \\                        uint tid [[thread_position_in_grid]]) {
    \\    uint base = tid * 4u;
    \\    if (base + 3u < n) {
    \\        ushort4 b = *(device const ushort4*)(src + base);
    \\        *(device float4*)(dst + base) = as_type<float4>(uint4(b) << 16u);
    \\    } else {
    \\        for (uint i = base; i < min(base + 4u, n); ++i) {
    \\            dst[i] = as_type<float>(uint(src[i]) << 16u);
    \\        }
    \\    }
    \\}
    \\
    \\kernel void f32_to_bf16(device const float* src [[buffer(0)]],
    \\                        device ushort* dst [[buffer(1)]],
    \\                        constant uint& n [[buffer(2)]],
    \\                        uint tid [[thread_position_in_grid]]) {
    \\    uint base = tid * 4u;
    \\    for (uint i = base; i < min(base + 4u, n); ++i) {
    \\        uint u = as_type<uint>(src[i]);
    \\        u += ((u & 0x7fffffffu) > 0x7f800000u) ? 0x00400000u : (0x7fffu + ((u >> 16) & 1u));
    \\        dst[i] = ushort(u >> 16);
    \\    }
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
    dtype_code: u8 = 0, // 0 = f32, 1 = f16, 2 = bf16
};

const MpsMatmulCacheEntry = struct {
    key: MpsMatmulKey = .{},
    kernel: ?Id = null,
};

const NoCopyCacheEntry = struct {
    base: ?[*]u8 = null,
    total_bytes: usize = 0,
    buf: ?Id = null,
};

const FusedPipeKey = struct {
    hash: u64 = 0,
    scalar_mask: u8 = 0,
    bcast_axis0_mask: u8 = 0,
    dtype_bits: u16 = 0,
};

const FusedPipeCacheEntry = struct {
    key: FusedPipeKey = .{},
    pipe: ?Id = null,
};

const PendingCopyback = struct {
    dense: *DenseHeader,
    stage_off: usize,
    bytes: usize,
};

const BoundBuf = struct {
    buf: Id,
    off: usize,
};

var g_metal_lock: std.atomic.Value(bool) = .init(false);
var g_metal_ctxs: [16]?*MetalContext = @splat(null);

inline fn lockMetalRegistry() void {
    while (g_metal_lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

inline fn unlockMetalRegistry() void {
    g_metal_lock.store(false, .release);
}

fn registerMetalContext(ctx: *MetalContext) void {
    lockMetalRegistry();
    defer unlockMetalRegistry();
    for (&g_metal_ctxs) |*slot| {
        if (slot.* == null) {
            slot.* = ctx;
            return;
        }
    }
}

fn unregisterMetalContext(ctx: *MetalContext) void {
    lockMetalRegistry();
    defer unlockMetalRegistry();
    for (&g_metal_ctxs) |*slot| {
        if (slot.* == ctx) {
            slot.* = null;
            return;
        }
    }
}

fn metalFlushForDense(dense: *const DenseHeader) void {
    var owner: ?*MetalContext = null;
    lockMetalRegistry();
    for (g_metal_ctxs) |slot| {
        if (slot) |ctx| {
            if (ctx.hasPendingDense(dense)) {
                owner = ctx;
                break;
            }
        }
    }
    unlockMetalRegistry();
    if (owner) |ctx| {
        ctx.flush();
    } else {
        @constCast(&dense.header.flags).gpu_dirty = false;
        @constCast(&dense.header.flags).gpu_cached = false;
    }
}

fn metalUnmapPtr(base: [*]u8) void {
    var matches: [16]?*MetalContext = @splat(null);
    var n: usize = 0;
    lockMetalRegistry();
    for (g_metal_ctxs) |slot| {
        if (slot) |ctx| {
            if (ctx.hasCachedBase(base)) {
                matches[n] = ctx;
                n += 1;
            }
        }
    }
    unlockMetalRegistry();
    for (matches[0..n]) |m| {
        if (m) |ctx| ctx.evictCachedBase(base);
    }
}

pub const MetalContext = struct {
    allocator: std.mem.Allocator,
    rt: *const ObjcRuntime,
    device: Id,
    queue: Id,
    library: Id,
    unary_pipes: [6]Id,
    binary_pipe: Id,
    binary_scalar_pipe: Id,
    reduce_pipe: Id,
    reduce_rows_small_pipe: Id,
    reduce_rows_wide_pipe: Id,
    argmax_rows_small_pipe: Id,
    argmax_rows_wide_pipe: Id,
    broadcast2d_pipe: Id,
    bf16_to_f32_pipe: Id,
    f32_to_bf16_pipe: Id,

    buf_a: PooledBuffer = .{},
    buf_b: PooledBuffer = .{},
    buf_out: PooledBuffer = .{},
    small_stage: PooledBuffer = .{},
    small_stage_off: usize = 0,
    pending_copybacks: [16]PendingCopyback = undefined,
    pending_copybacks_len: usize = 0,

    mps_cache: [8]MpsMatmulCacheEntry = @splat(.{}),
    mps_next_slot: usize = 0,

    // Persistent no-copy MTLBuffer cache (avoids kernel IOMMU page wiring per op;
    // evicted automatically by `heap_mod.gpu_unmap_fn` before `freeDenseBuffer`).
    nocopy_cache: [64]NoCopyCacheEntry = @splat(.{}),
    nocopy_next_slot: usize = 0,

    // Cached fused MSL pipelines keyed by (FusedPlan.hash, scalar_mask, bcast_axis0_mask).
    fused_cache: [32]FusedPipeCacheEntry = @splat(.{}),
    fused_next_slot: usize = 0,

    // Async command-buffer batching over unified memory (zero-copy, single sync on host read / reduce)
    active_cmd: ?Id = null,
    active_enc: ?Id = null,
    pending_ops: usize = 0,
    pending_dense: [64]*const DenseHeader = undefined,
    pending_dense_len: usize = 0,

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
        const binary_pipe = compilePipeline(rt, device, library, "binary_f32") orelse return null;
        errdefer releaseObj(rt, binary_pipe);
        const binary_scalar_pipe = compilePipeline(rt, device, library, "binary_scalar_f32") orelse return null;
        errdefer releaseObj(rt, binary_scalar_pipe);
        const reduce_pipe = compilePipeline(rt, device, library, "reduce_f32") orelse return null;
        errdefer releaseObj(rt, reduce_pipe);
        const reduce_rows_small_pipe = compilePipeline(rt, device, library, "reduce_rows_small_f32") orelse return null;
        errdefer releaseObj(rt, reduce_rows_small_pipe);
        const reduce_rows_wide_pipe = compilePipeline(rt, device, library, "reduce_rows_wide_f32") orelse return null;
        errdefer releaseObj(rt, reduce_rows_wide_pipe);
        const argmax_rows_small_pipe = compilePipeline(rt, device, library, "argmax_rows_small_f32") orelse return null;
        errdefer releaseObj(rt, argmax_rows_small_pipe);
        const argmax_rows_wide_pipe = compilePipeline(rt, device, library, "argmax_rows_wide_f32") orelse return null;
        errdefer releaseObj(rt, argmax_rows_wide_pipe);
        const broadcast2d_pipe = compilePipeline(rt, device, library, "broadcast2d_f32") orelse return null;
        errdefer releaseObj(rt, broadcast2d_pipe);
        const bf16_to_f32_pipe = compilePipeline(rt, device, library, "bf16_to_f32") orelse return null;
        errdefer releaseObj(rt, bf16_to_f32_pipe);
        const f32_to_bf16_pipe = compilePipeline(rt, device, library, "f32_to_bf16") orelse return null;
        errdefer releaseObj(rt, f32_to_bf16_pipe);

        self.* = .{
            .allocator = allocator,
            .rt = rt,
            .device = device,
            .queue = queue,
            .library = library,
            .unary_pipes = .{ unary_pipes[0].?, unary_pipes[1].?, unary_pipes[2].?, unary_pipes[3].?, unary_pipes[4].?, unary_pipes[5].? },
            .binary_pipe = binary_pipe,
            .binary_scalar_pipe = binary_scalar_pipe,
            .reduce_pipe = reduce_pipe,
            .reduce_rows_small_pipe = reduce_rows_small_pipe,
            .reduce_rows_wide_pipe = reduce_rows_wide_pipe,
            .argmax_rows_small_pipe = argmax_rows_small_pipe,
            .argmax_rows_wide_pipe = argmax_rows_wide_pipe,
            .broadcast2d_pipe = broadcast2d_pipe,
            .bf16_to_f32_pipe = bf16_to_f32_pipe,
            .f32_to_bf16_pipe = f32_to_bf16_pipe,
        };
        registerMetalContext(self);
        heap_mod.gpu_sync_fn = &metalFlushForDense;
        heap_mod.gpu_drop_fn = &metalFlushForDense;
        heap_mod.gpu_unmap_fn = &metalUnmapPtr;
        return self;
    }

    pub fn deinit(self: *MetalContext) void {
        self.flush();
        unregisterMetalContext(self);

        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        for (&self.nocopy_cache) |*entry| {
            releaseObj(rt, entry.buf);
            entry.* = .{};
        }
        for (&self.mps_cache) |*entry| {
            releaseObj(rt, entry.kernel);
            entry.kernel = null;
        }
        for (&self.fused_cache) |*entry| {
            releaseObj(rt, entry.pipe);
            entry.* = .{};
        }
        self.buf_a.deinit(rt);
        self.buf_b.deinit(rt);
        self.buf_out.deinit(rt);
        self.small_stage.deinit(rt);
        for (self.unary_pipes) |p| releaseObj(rt, p);
        releaseObj(rt, self.binary_pipe);
        releaseObj(rt, self.binary_scalar_pipe);
        releaseObj(rt, self.reduce_pipe);
        releaseObj(rt, self.reduce_rows_small_pipe);
        releaseObj(rt, self.reduce_rows_wide_pipe);
        releaseObj(rt, self.argmax_rows_small_pipe);
        releaseObj(rt, self.argmax_rows_wide_pipe);
        releaseObj(rt, self.broadcast2d_pipe);
        releaseObj(rt, self.bf16_to_f32_pipe);
        releaseObj(rt, self.f32_to_bf16_pipe);
        releaseObj(rt, self.library);
        releaseObj(rt, self.queue);
        releaseObj(rt, self.device);
        self.allocator.destroy(self);
    }

    fn hasPendingDense(self: *const MetalContext, dense: *const DenseHeader) bool {
        for (self.pending_dense[0..self.pending_dense_len]) |d| {
            if (d == dense) return true;
        }
        return false;
    }

    fn hasPendingBase(self: *const MetalContext, base: [*]u8) bool {
        for (self.pending_dense[0..self.pending_dense_len]) |d| {
            if (@as([*]u8, @constCast(d.rawBytesConst())) == base) return true;
        }
        return false;
    }

    fn hasCachedBase(self: *const MetalContext, base: [*]u8) bool {
        for (self.nocopy_cache) |entry| {
            if (entry.base == base) return true;
        }
        return false;
    }

    fn evictCachedBase(self: *MetalContext, base: [*]u8) void {
        if (self.hasPendingBase(base)) self.flush();
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);
        for (&self.nocopy_cache) |*entry| {
            if (entry.base == base) {
                releaseObj(rt, entry.buf);
                entry.* = .{};
            }
        }
    }

    fn getOrWrapNoCopy(self: *MetalContext, base: [*]u8, total_bytes: usize) ?Id {
        for (&self.nocopy_cache) |*entry| {
            if (entry.base == base) {
                if (entry.total_bytes == total_bytes) return entry.buf;
                if (self.hasPendingBase(base)) self.flush();
                releaseObj(self.rt, entry.buf);
                entry.* = .{};
                break;
            }
        }
        const span = NoCopySpan{ .base = base, .total_bytes = total_bytes, .offset = heap_mod.dense_payload_offset };
        const buf = tryWrapNoCopy(self.rt, self.device, span) orelse return null;

        // Place into an empty slot first, otherwise evict a non-pending slot.
        for (&self.nocopy_cache) |*entry| {
            if (entry.buf == null) {
                entry.* = .{ .base = base, .total_bytes = total_bytes, .buf = buf };
                return buf;
            }
        }
        for (0..self.nocopy_cache.len) |_| {
            const idx = self.nocopy_next_slot;
            self.nocopy_next_slot = (idx + 1) % self.nocopy_cache.len;
            const entry = &self.nocopy_cache[idx];
            if (entry.base == null or !self.hasPendingBase(entry.base.?)) {
                releaseObj(self.rt, entry.buf);
                entry.* = .{ .base = base, .total_bytes = total_bytes, .buf = buf };
                return buf;
            }
        }
        // All 64 cached entries are pending in the current batch: flush once and reuse slot 0.
        self.flush();
        releaseObj(self.rt, self.nocopy_cache[0].buf);
        self.nocopy_cache[0] = .{ .base = base, .total_bytes = total_bytes, .buf = buf };
        return buf;
    }

    fn endActiveEncoder(self: *MetalContext) void {
        if (self.active_enc) |enc| {
            const f = msgSend(self.rt, *const fn (Id, Sel) callconv(.c) void);
            f(enc, self.rt.sel_endEncoding);
            releaseObj(self.rt, enc);
            self.active_enc = null;
        }
    }

    pub fn flush(self: *MetalContext) void {
        if (self.active_cmd == null and self.pending_dense_len == 0) return;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        self.endActiveEncoder();
        if (self.active_cmd) |cmd| {
            const f = msgSend(rt, *const fn (Id, Sel) callconv(.c) void);
            f(cmd, rt.sel_commit);
            f(cmd, rt.sel_waitUntilCompleted);
            releaseObj(rt, cmd);
            self.active_cmd = null;
        }
        for (self.pending_copybacks[0..self.pending_copybacks_len]) |cb| {
            const dst = (cb.dense.rawBytes() + heap_mod.dense_payload_offset)[0..cb.bytes];
            const src = self.small_stage.ptr.?[cb.stage_off .. cb.stage_off + cb.bytes];
            @memcpy(dst, src);
        }
        self.pending_copybacks_len = 0;
        self.small_stage_off = 0;
        for (0..self.pending_dense_len) |i| {
            const d = self.pending_dense[i];
            @constCast(&d.header.flags).gpu_dirty = false;
            @constCast(&d.header.flags).gpu_cached = false;
        }
        self.pending_dense_len = 0;
        self.pending_ops = 0;
    }

    fn ensureActiveCommandBuffer(self: *MetalContext) ?Id {
        if (self.pending_ops >= 24 or self.pending_dense_len >= 56) {
            self.flush();
        }
        if (self.active_cmd) |cmd| return cmd;
        const cmd = newCommandBuffer(self.rt, self.queue) orelse return null;
        retainObj(self.rt, cmd);
        self.active_cmd = cmd;
        return cmd;
    }

    fn ensureActiveEncoder(self: *MetalContext) ?Id {
        if (self.pending_ops >= 24 or self.pending_dense_len >= 56) {
            self.flush();
        }
        if (self.active_enc) |enc| return enc;
        const cmd = self.ensureActiveCommandBuffer() orelse return null;
        const enc = newComputeEncoder(self.rt, cmd) orelse return null;
        retainObj(self.rt, enc);
        self.active_enc = enc;
        return enc;
    }

    fn canWrapDenseNoCopy(dense: *const DenseHeader) bool {
        const total = DenseHeader.allocTotalBytes(dense.cap_bytes);
        if (total < 65536) return false;
        return (@intFromPtr(dense.rawBytesConst()) & 16383) == 0 and (total & 16383) == 0;
    }

    fn bindDenseNoCopy(self: *MetalContext, dense: *const DenseHeader) ?Id {
        const base: [*]u8 = @constCast(dense.rawBytesConst());
        const total = DenseHeader.allocTotalBytes(dense.cap_bytes);
        const buf = self.getOrWrapNoCopy(base, total) orelse return null;
        if (!self.hasPendingDense(dense)) {
            if (self.pending_dense_len >= self.pending_dense.len) return null;
            self.pending_dense[self.pending_dense_len] = dense;
            self.pending_dense_len += 1;
            @constCast(&dense.header.flags).gpu_cached = true;
        }
        return buf;
    }

    fn bindDenseOrStageRead(self: *MetalContext, dense: *const DenseHeader, bytes: usize) ?BoundBuf {
        if (canWrapDenseNoCopy(dense)) {
            const b = self.bindDenseNoCopy(dense) orelse return null;
            return .{ .buf = b, .off = heap_mod.dense_payload_offset };
        }
        for (self.pending_copybacks[0..self.pending_copybacks_len]) |cb| {
            if (@as(*const DenseHeader, cb.dense) == dense) {
                return .{ .buf = self.small_stage.buf.?, .off = cb.stage_off };
            }
        }
        if (dense.header.flags.gpu_dirty) return null;
        const off = (self.small_stage_off + 255) & ~@as(usize, 255);
        const stage_cap: usize = 256 * 1024;
        if (off + bytes > stage_cap) return null;
        if (!self.small_stage.ensure(self.rt, self.device, stage_cap)) return null;
        const src = (dense.rawBytesConst() + heap_mod.dense_payload_offset)[0..bytes];
        @memcpy(self.small_stage.ptr.?[off .. off + bytes], src);
        self.small_stage_off = off + bytes;
        return .{ .buf = self.small_stage.buf.?, .off = off };
    }

    fn bindDenseOrStageWrite(self: *MetalContext, dense: *DenseHeader, bytes: usize) ?BoundBuf {
        if (canWrapDenseNoCopy(dense)) {
            const b = self.bindDenseNoCopy(dense) orelse return null;
            dense.header.flags.gpu_dirty = true;
            return .{ .buf = b, .off = heap_mod.dense_payload_offset };
        }
        if (self.pending_copybacks_len >= self.pending_copybacks.len) return null;
        if (self.pending_dense_len >= self.pending_dense.len) return null;
        const off = (self.small_stage_off + 255) & ~@as(usize, 255);
        const stage_cap: usize = 256 * 1024;
        if (off + bytes > stage_cap) return null;
        if (!self.small_stage.ensure(self.rt, self.device, stage_cap)) return null;
        self.pending_copybacks[self.pending_copybacks_len] = .{
            .dense = dense,
            .stage_off = off,
            .bytes = bytes,
        };
        self.pending_copybacks_len += 1;
        self.small_stage_off = off + bytes;
        if (!self.hasPendingDense(dense)) {
            self.pending_dense[self.pending_dense_len] = dense;
            self.pending_dense_len += 1;
            dense.header.flags.gpu_cached = true;
        }
        dense.header.flags.gpu_dirty = true;
        return .{ .buf = self.small_stage.buf.?, .off = off };
    }

    inline fn gpuDtCode(dt: heap_mod.DType) ?u32 {
        return switch (dt) {
            .f32 => 0,
            .f16 => 1,
            .bf16 => 2,
            else => null,
        };
    }

    pub fn reduceRowsF32Resident(
        self: *MetalContext,
        op: ReduceOp,
        a_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
    ) bool {
        if (rows == 0 or cols == 0 or rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return false;
        const adt = gpuDtCode(a_dense.header.dtype) orelse return false;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const enc = self.ensureActiveEncoder() orelse return false;
        const a_b = self.bindDenseOrStageRead(a_dense, rows * cols * a_dense.header.dtype.elemBytes()) orelse return false;
        const out_b = self.bindDenseOrStageWrite(out_dense, rows * @sizeOf(f32)) orelse return false;

        var rows_u32: u32 = @intCast(rows);
        var cols_u32: u32 = @intCast(cols);
        var op_u32: u32 = (adt << 8) | @intFromEnum(op);
        if (cols < 64) {
            setPipeline(rt, enc, self.reduce_rows_small_pipe);
            setBuffer(rt, enc, a_b.buf, a_b.off, 0);
            setBuffer(rt, enc, out_b.buf, out_b.off, 1);
            setBytes(rt, enc, &rows_u32, @sizeOf(u32), 2);
            setBytes(rt, enc, &cols_u32, @sizeOf(u32), 3);
            setBytes(rt, enc, &op_u32, @sizeOf(u32), 4);
            dispatch1D(rt, enc, self.reduce_rows_small_pipe, rows);
        } else {
            setPipeline(rt, enc, self.reduce_rows_wide_pipe);
            setBuffer(rt, enc, a_b.buf, a_b.off, 0);
            setBuffer(rt, enc, out_b.buf, out_b.off, 1);
            setBytes(rt, enc, &cols_u32, @sizeOf(u32), 2);
            setBytes(rt, enc, &op_u32, @sizeOf(u32), 3);
            const f_disp_tg = msgSend(rt, *const fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void);
            f_disp_tg(enc, rt.sel_dispatchThreadgroups, .{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        self.pending_ops += 1;
        self.dispatches_unary += 1;
        return true;
    }

    pub fn argmaxRowsF32Resident(
        self: *MetalContext,
        descending: bool,
        a_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
    ) bool {
        if (rows == 0 or cols == 0 or rows > std.math.maxInt(u32) or cols > std.math.maxInt(i32)) return false;
        const adt = gpuDtCode(a_dense.header.dtype) orelse return false;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const enc = self.ensureActiveEncoder() orelse return false;
        const a_b = self.bindDenseOrStageRead(a_dense, rows * cols * a_dense.header.dtype.elemBytes()) orelse return false;
        const out_b = self.bindDenseOrStageWrite(out_dense, rows * @sizeOf(i32)) orelse return false;

        var rows_u32: u32 = @intCast(rows);
        var cols_u32: u32 = @intCast(cols);
        var desc_u32: u32 = (adt << 8) | @as(u32, if (descending) 1 else 0);
        if (cols < 64) {
            setPipeline(rt, enc, self.argmax_rows_small_pipe);
            setBuffer(rt, enc, a_b.buf, a_b.off, 0);
            setBuffer(rt, enc, out_b.buf, out_b.off, 1);
            setBytes(rt, enc, &rows_u32, @sizeOf(u32), 2);
            setBytes(rt, enc, &cols_u32, @sizeOf(u32), 3);
            setBytes(rt, enc, &desc_u32, @sizeOf(u32), 4);
            dispatch1D(rt, enc, self.argmax_rows_small_pipe, rows);
        } else {
            setPipeline(rt, enc, self.argmax_rows_wide_pipe);
            setBuffer(rt, enc, a_b.buf, a_b.off, 0);
            setBuffer(rt, enc, out_b.buf, out_b.off, 1);
            setBytes(rt, enc, &cols_u32, @sizeOf(u32), 2);
            setBytes(rt, enc, &desc_u32, @sizeOf(u32), 3);
            const f_disp_tg = msgSend(rt, *const fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void);
            f_disp_tg(enc, rt.sel_dispatchThreadgroups, .{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        self.pending_ops += 1;
        self.dispatches_unary += 1;
        return true;
    }

    pub fn broadcast2DF32Resident(
        self: *MetalContext,
        op_code: u8,
        a_dense: *const DenseHeader,
        v_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
        by_row: bool,
        swap: bool,
    ) bool {
        const n = rows * cols;
        if (n == 0 or n > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return false;
        const adt = gpuDtCode(a_dense.header.dtype) orelse return false;
        const vdt = gpuDtCode(v_dense.header.dtype) orelse return false;
        const v_len = if (by_row) cols else rows;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const enc = self.ensureActiveEncoder() orelse return false;
        const a_b = self.bindDenseOrStageRead(a_dense, n * a_dense.header.dtype.elemBytes()) orelse return false;
        const v_b = self.bindDenseOrStageRead(v_dense, v_len * v_dense.header.dtype.elemBytes()) orelse return false;
        const out_b = self.bindDenseOrStageWrite(out_dense, n * @sizeOf(f32)) orelse return false;

        setPipeline(rt, enc, self.broadcast2d_pipe);
        setBuffer(rt, enc, a_b.buf, a_b.off, 0);
        setBuffer(rt, enc, v_b.buf, v_b.off, 1);
        setBuffer(rt, enc, out_b.buf, out_b.off, 2);
        var n_u32: u32 = @intCast(n);
        var cols_u32: u32 = @intCast(cols);
        var op_u32: u32 = (adt << 8) | (vdt << 10) | @as(u32, op_code);
        var by_row_u32: u32 = if (by_row) 1 else 0;
        var swap_u32: u32 = if (swap) 1 else 0;
        setBytes(rt, enc, &n_u32, @sizeOf(u32), 3);
        setBytes(rt, enc, &cols_u32, @sizeOf(u32), 4);
        setBytes(rt, enc, &op_u32, @sizeOf(u32), 5);
        setBytes(rt, enc, &by_row_u32, @sizeOf(u32), 6);
        setBytes(rt, enc, &swap_u32, @sizeOf(u32), 7);
        dispatch1D(rt, enc, self.broadcast2d_pipe, (n + 3) / 4);

        self.pending_ops += 1;
        self.dispatches_unary += 1;
        return true;
    }

    pub fn unaryF32Resident(
        self: *MetalContext,
        op: UnaryOp,
        a_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        n: usize,
    ) bool {
        if (n == 0 or n > std.math.maxInt(u32)) return false;
        if (!canWrapDenseNoCopy(a_dense) or !canWrapDenseNoCopy(out_dense)) return false;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const enc = self.ensureActiveEncoder() orelse return false;
        const a_buf = self.bindDenseNoCopy(a_dense) orelse return false;
        const out_buf = self.bindDenseNoCopy(out_dense) orelse return false;

        const pipe = self.unary_pipes[@intFromEnum(op)];
        setPipeline(rt, enc, pipe);
        setBuffer(rt, enc, a_buf, heap_mod.dense_payload_offset, 0);
        setBuffer(rt, enc, out_buf, heap_mod.dense_payload_offset, 1);
        var n_u32: u32 = @intCast(n);
        setBytes(rt, enc, &n_u32, @sizeOf(u32), 2);
        dispatch1D(rt, enc, pipe, (n + 3) / 4);

        out_dense.header.flags.gpu_dirty = true;
        self.pending_ops += 1;
        self.dispatches_unary += 1;
        return true;
    }

    pub fn binaryF32Resident(
        self: *MetalContext,
        op_code: u8,
        a_dense: *const DenseHeader,
        b_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        n: usize,
    ) bool {
        if (n == 0 or n > std.math.maxInt(u32)) return false;
        if (!canWrapDenseNoCopy(a_dense) or !canWrapDenseNoCopy(b_dense) or !canWrapDenseNoCopy(out_dense)) return false;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const enc = self.ensureActiveEncoder() orelse return false;
        const a_buf = self.bindDenseNoCopy(a_dense) orelse return false;
        const b_buf = self.bindDenseNoCopy(b_dense) orelse return false;
        const out_buf = self.bindDenseNoCopy(out_dense) orelse return false;

        setPipeline(rt, enc, self.binary_pipe);
        setBuffer(rt, enc, a_buf, heap_mod.dense_payload_offset, 0);
        setBuffer(rt, enc, b_buf, heap_mod.dense_payload_offset, 1);
        setBuffer(rt, enc, out_buf, heap_mod.dense_payload_offset, 2);
        var n_u32: u32 = @intCast(n);
        var op_u32: u32 = op_code;
        setBytes(rt, enc, &n_u32, @sizeOf(u32), 3);
        setBytes(rt, enc, &op_u32, @sizeOf(u32), 4);
        dispatch1D(rt, enc, self.binary_pipe, (n + 3) / 4);

        out_dense.header.flags.gpu_dirty = true;
        self.pending_ops += 1;
        self.dispatches_unary += 1;
        return true;
    }

    pub fn binaryScalarF32Resident(
        self: *MetalContext,
        op_code: u8,
        a_dense: *const DenseHeader,
        scalar: f32,
        swap: bool,
        out_dense: *DenseHeader,
        n: usize,
    ) bool {
        if (n == 0 or n > std.math.maxInt(u32)) return false;
        if (!canWrapDenseNoCopy(a_dense) or !canWrapDenseNoCopy(out_dense)) return false;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const enc = self.ensureActiveEncoder() orelse return false;
        const a_buf = self.bindDenseNoCopy(a_dense) orelse return false;
        const out_buf = self.bindDenseNoCopy(out_dense) orelse return false;

        setPipeline(rt, enc, self.binary_scalar_pipe);
        setBuffer(rt, enc, a_buf, heap_mod.dense_payload_offset, 0);
        setBuffer(rt, enc, out_buf, heap_mod.dense_payload_offset, 1);
        var n_u32: u32 = @intCast(n);
        var op_u32: u32 = op_code;
        var s_val: f32 = scalar;
        var sw_u32: u32 = if (swap) 1 else 0;
        setBytes(rt, enc, &n_u32, @sizeOf(u32), 2);
        setBytes(rt, enc, &op_u32, @sizeOf(u32), 3);
        setBytes(rt, enc, &s_val, @sizeOf(f32), 4);
        setBytes(rt, enc, &sw_u32, @sizeOf(u32), 5);
        dispatch1D(rt, enc, self.binary_scalar_pipe, (n + 3) / 4);

        out_dense.header.flags.gpu_dirty = true;
        self.pending_ops += 1;
        self.dispatches_unary += 1;
        return true;
    }

    pub fn reduceF32Resident(self: *MetalContext, op: ReduceOp, a_dense: *const DenseHeader, n: usize) ?f32 {
        if (n == 0 or n > std.math.maxInt(u32)) return null;
        if (!canWrapDenseNoCopy(a_dense)) return null;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const n4 = n >> 2;
        const grid: usize = @max(@min((n4 + 255) / 256, 512), 1);
        const part_bytes = grid * @sizeOf(f32);
        if (!self.buf_out.ensure(rt, self.device, part_bytes)) return null;

        const enc = self.ensureActiveEncoder() orelse return null;
        const a_buf = self.bindDenseNoCopy(a_dense) orelse return null;

        setPipeline(rt, enc, self.reduce_pipe);
        setBuffer(rt, enc, a_buf, heap_mod.dense_payload_offset, 0);
        setBuffer(rt, enc, self.buf_out.buf.?, 0, 1);
        var n_u32: u32 = @intCast(n);
        var op_u32: u32 = @intFromEnum(op);
        setBytes(rt, enc, &n_u32, @sizeOf(u32), 2);
        setBytes(rt, enc, &op_u32, @sizeOf(u32), 3);

        const f_disp_tg = msgSend(rt, *const fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void);
        f_disp_tg(enc, rt.sel_dispatchThreadgroups, .{ .width = grid, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        self.dispatches_unary += 1;
        self.flush();

        const partials: [*]const f32 = @ptrCast(@alignCast(self.buf_out.ptr.?));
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

    /// Generates and caches a single fused `float4` MSL kernel for `plan`, executing
    /// the entire elementwise DAG (+ optional `+/`, `&/`, `|/` reduction) in ONE pass!
    pub fn evalFusedF32Resident(
        self: *MetalContext,
        plan: *const fusion_mod.FusedPlan,
        denses: []const ?*const DenseHeader,
        scalars: []const f64,
        scalar_mask: u8,
        bcast_axis0_mask: u8,
        out_dense: ?*DenseHeader,
        n: usize,
        rows: usize,
        cols: usize,
    ) fusion_mod.FusedGpuResult {
        if (n == 0 or n > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return .none;
        if (plan.reduce == .none and out_dense == null) return .none;
        const rt = self.rt;
        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const dtype_bits = fusion_mod.packInputDTypeBits(plan.num_inputs, denses);
        const pipe = self.getOrCompileFusedPipe(plan, scalar_mask, bcast_axis0_mask, dtype_bits) orelse return .none;

        // Pack constants + scalar inputs into a single `constant float* c` buffer (no recompilation when values change!)
        var const_buf: [fusion_mod.max_nodes + fusion_mod.max_inputs]f32 = @splat(0.0);
        for (0..plan.num_consts) |ci| const_buf[ci] = @floatCast(plan.consts[ci]);
        for (0..plan.num_inputs) |ii| {
            if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                const_buf[fusion_mod.max_nodes + ii] = @floatCast(scalars[ii]);
            }
        }
        const const_bytes = (fusion_mod.max_nodes + fusion_mod.max_inputs) * @sizeOf(f32);

        const n4 = n >> 2;
        const grid: usize = if (plan.reduce != .none) @max(@min((n4 + 255) / 256, 512), 1) else 0;
        if (plan.reduce != .none) {
            if (!self.buf_out.ensure(rt, self.device, grid * @sizeOf(f32))) return .none;
        }

        const enc = self.ensureActiveEncoder() orelse return .none;

        var buf_idx: usize = 0;
        for (0..plan.num_inputs) |ii| {
            if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) continue;
            const d = denses[ii] orelse return .none;
            const is_bcast = (bcast_axis0_mask & (@as(u8, 1) << @intCast(ii))) != 0;
            const byte_len = (if (is_bcast) rows else n) * d.header.dtype.elemBytes();
            const bound = self.bindDenseOrStageRead(d, byte_len) orelse return .none;
            setBuffer(rt, enc, bound.buf, bound.off, buf_idx);
            buf_idx += 1;
        }

        if (plan.reduce == .none) {
            const od = out_dense.?;
            const out_b = self.bindDenseOrStageWrite(od, n * plan.out_dtype.elemBytes()) orelse return .none;
            setBuffer(rt, enc, out_b.buf, out_b.off, buf_idx);
        } else {
            setBuffer(rt, enc, self.buf_out.buf.?, 0, buf_idx);
        }
        buf_idx += 1;

        setBytes(rt, enc, &const_buf, const_bytes, buf_idx);
        buf_idx += 1;
        var dims: [2]u32 = .{ @intCast(n), @intCast(if (cols == 0) 1 else cols) };
        setBytes(rt, enc, &dims, @sizeOf([2]u32), buf_idx);

        setPipeline(rt, enc, pipe);
        if (plan.reduce == .none) {
            dispatch1D(rt, enc, pipe, (n + 3) / 4);
            self.pending_ops += 1;
            self.dispatches_unary += 1;
            return .array;
        }

        const f_disp_tg = msgSend(rt, *const fn (Id, Sel, MTLSize, MTLSize) callconv(.c) void);
        f_disp_tg(enc, rt.sel_dispatchThreadgroups, .{ .width = grid, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        self.dispatches_unary += 1;
        self.flush();

        const partials: [*]const f32 = @ptrCast(@alignCast(self.buf_out.ptr.?));
        const res: f32 = switch (plan.reduce) {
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
            .none => unreachable,
        };
        return .{ .scalar = res };
    }

    fn getOrCompileFusedPipe(
        self: *MetalContext,
        plan: *const fusion_mod.FusedPlan,
        scalar_mask: u8,
        bcast_axis0_mask: u8,
        dtype_bits: u16,
    ) ?Id {
        const key = FusedPipeKey{
            .hash = plan.hash,
            .scalar_mask = scalar_mask,
            .bcast_axis0_mask = bcast_axis0_mask,
            .dtype_bits = dtype_bits,
        };
        for (self.fused_cache) |entry| {
            if (entry.pipe != null and
                entry.key.hash == key.hash and
                entry.key.scalar_mask == key.scalar_mask and
                entry.key.bcast_axis0_mask == key.bcast_axis0_mask and
                entry.key.dtype_bits == key.dtype_bits)
            {
                return entry.pipe;
            }
        }

        var src_buf: [8192]u8 = undefined;
        const src_z = buildFusedMsl(&src_buf, plan, scalar_mask, bcast_axis0_mask, dtype_bits) orelse return null;
        const ns_src = nsString(self.rt, src_z.ptr) orelse return null;
        var err_obj: ?Id = null;
        const f_lib = msgSend(self.rt, *const fn (Id, Sel, Id, ?Id, *?Id) callconv(.c) ?Id);
        const lib = f_lib(self.device, self.rt.sel_newLibraryWithSource, ns_src, null, &err_obj) orelse return null;
        defer releaseObj(self.rt, lib);
        const pipe = compilePipeline(self.rt, self.device, lib, "fused_k") orelse return null;

        const slot = self.fused_next_slot;
        self.fused_next_slot = (slot + 1) % self.fused_cache.len;
        releaseObj(self.rt, self.fused_cache[slot].pipe);
        self.fused_cache[slot] = .{ .key = key, .pipe = pipe };
        return pipe;
    }

    pub fn matmulResident(
        self: *MetalContext,
        comptime T: type,
        a_dense: *const DenseHeader,
        b_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) bool {
        return self.matmulBatchedResident(T, a_dense, b_dense, out_dense, 1, m, n, k, trans_a, trans_b);
    }

    pub fn matmulBatchedResident(
        self: *MetalContext,
        comptime T: type,
        a_dense: *const DenseHeader,
        b_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) bool {
        if (comptime T != f32 and T != f16 and T != u16) return false;
        const rt = self.rt;
        if (!rt.has_mps or batch == 0 or m == 0 or n == 0 or k == 0) return false;

        const a_rows = if (trans_a) k else m;
        const a_cols = if (trans_a) m else k;
        const b_rows = if (trans_b) n else k;
        const b_cols = if (trans_b) k else n;
        const a_elems = batch * a_rows * a_cols;
        const b_elems = batch * b_rows * b_cols;
        const c_elems = batch * m * n;
        if (comptime T == u16) {
            if (a_elems > std.math.maxInt(u32) or b_elems > std.math.maxInt(u32) or c_elems > std.math.maxInt(u32)) return false;
            if (self.pending_ops > 0 and (self.buf_a.cap_bytes < a_elems * 4 or self.buf_b.cap_bytes < b_elems * 4 or self.buf_out.cap_bytes < c_elems * 4)) {
                self.flush();
            }
            if (!self.buf_a.ensure(rt, self.device, a_elems * 4)) return false;
            if (!self.buf_b.ensure(rt, self.device, b_elems * 4)) return false;
            if (!self.buf_out.ensure(rt, self.device, c_elems * 4)) return false;
        }

        const work_elem_bytes: usize = if (comptime T == f16) 2 else 4;
        const mps_dtype: u32 = if (comptime T == f16) MPSDataTypeFloat16 else MPSDataTypeFloat32;

        const pool = rt.autoreleasePush();
        defer rt.autoreleasePop(pool);

        const a_b = self.bindDenseOrStageRead(a_dense, a_elems * @sizeOf(T)) orelse return false;
        const b_b = self.bindDenseOrStageRead(b_dense, b_elems * @sizeOf(T)) orelse return false;
        const c_b = self.bindDenseOrStageWrite(out_dense, c_elems * @sizeOf(T)) orelse return false;

        // `MPSMatrixMultiplication` does not accept `MPSDataTypeBFloat16` directly: unpack `bf16 -> f32` on the
        // active compute encoder, run FP32 MPS GEMM on the same `MTLCommandBuffer`, and pack `f32 -> bf16` in-stream!
        if (comptime T == u16) {
            const enc_in = self.ensureActiveEncoder() orelse return false;
            setPipeline(rt, enc_in, self.bf16_to_f32_pipe);
            var na_u32: u32 = @intCast(a_elems);
            setBuffer(rt, enc_in, a_b.buf, a_b.off, 0);
            setBuffer(rt, enc_in, self.buf_a.buf.?, 0, 1);
            setBytes(rt, enc_in, &na_u32, @sizeOf(u32), 2);
            dispatch1D(rt, enc_in, self.bf16_to_f32_pipe, (a_elems + 3) / 4);

            var nb_u32: u32 = @intCast(b_elems);
            setBuffer(rt, enc_in, b_b.buf, b_b.off, 0);
            setBuffer(rt, enc_in, self.buf_b.buf.?, 0, 1);
            setBytes(rt, enc_in, &nb_u32, @sizeOf(u32), 2);
            dispatch1D(rt, enc_in, self.bf16_to_f32_pipe, (b_elems + 3) / 4);
        }

        // End any open compute encoder (without committing cmd!) so MPS encodes directly onto the same command buffer.
        self.endActiveEncoder();
        const cmd = self.ensureActiveCommandBuffer() orelse return false;

        const mps_a_buf = if (comptime T == u16) self.buf_a.buf.? else a_b.buf;
        const mps_a_off: usize = if (comptime T == u16) 0 else a_b.off;
        const mps_b_buf = if (comptime T == u16) self.buf_b.buf.? else b_b.buf;
        const mps_b_off: usize = if (comptime T == u16) 0 else b_b.off;
        const mps_c_buf = if (comptime T == u16) self.buf_out.buf.? else c_b.buf;
        const mps_c_off: usize = if (comptime T == u16) 0 else c_b.off;

        const desc_a = (if (batch == 1) blk: {
            const f_desc = msgSend(rt, *const fn (Class, Sel, usize, usize, usize, u32) callconv(.c) ?Id);
            break :blk f_desc(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptor, a_rows, a_cols, a_cols * work_elem_bytes, mps_dtype);
        } else blk: {
            const f_desc_b = msgSend(rt, *const fn (Class, Sel, usize, usize, usize, usize, usize, u32) callconv(.c) ?Id);
            break :blk f_desc_b(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptorBatched, a_rows, a_cols, batch, a_cols * work_elem_bytes, a_rows * a_cols * work_elem_bytes, mps_dtype);
        }) orelse return false;
        const desc_b = (if (batch == 1) blk: {
            const f_desc = msgSend(rt, *const fn (Class, Sel, usize, usize, usize, u32) callconv(.c) ?Id);
            break :blk f_desc(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptor, b_rows, b_cols, b_cols * work_elem_bytes, mps_dtype);
        } else blk: {
            const f_desc_b = msgSend(rt, *const fn (Class, Sel, usize, usize, usize, usize, usize, u32) callconv(.c) ?Id);
            break :blk f_desc_b(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptorBatched, b_rows, b_cols, batch, b_cols * work_elem_bytes, b_rows * b_cols * work_elem_bytes, mps_dtype);
        }) orelse return false;
        const desc_c = (if (batch == 1) blk: {
            const f_desc = msgSend(rt, *const fn (Class, Sel, usize, usize, usize, u32) callconv(.c) ?Id);
            break :blk f_desc(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptor, m, n, n * work_elem_bytes, mps_dtype);
        } else blk: {
            const f_desc_b = msgSend(rt, *const fn (Class, Sel, usize, usize, usize, usize, usize, u32) callconv(.c) ?Id);
            break :blk f_desc_b(rt.cls_MPSMatrixDescriptor.?, rt.sel_matrixDescriptorBatched, m, n, batch, n * work_elem_bytes, m * n * work_elem_bytes, mps_dtype);
        }) orelse return false;

        const f_alloc = msgSend(rt, *const fn (Class, Sel) callconv(.c) ?Id);
        const f_init_mat_off = msgSend(rt, *const fn (Id, Sel, Id, usize, Id) callconv(.c) ?Id);
        const mat_a = f_init_mat_off(f_alloc(rt.cls_MPSMatrix.?, rt.sel_alloc) orelse return false, rt.sel_initWithBufferOffsetDesc, mps_a_buf, mps_a_off, desc_a) orelse return false;
        defer releaseObj(rt, mat_a);
        const mat_b = f_init_mat_off(f_alloc(rt.cls_MPSMatrix.?, rt.sel_alloc) orelse return false, rt.sel_initWithBufferOffsetDesc, mps_b_buf, mps_b_off, desc_b) orelse return false;
        defer releaseObj(rt, mat_b);
        const mat_c = f_init_mat_off(f_alloc(rt.cls_MPSMatrix.?, rt.sel_alloc) orelse return false, rt.sel_initWithBufferOffsetDesc, mps_c_buf, mps_c_off, desc_c) orelse return false;
        defer releaseObj(rt, mat_c);

        const mm_kernel = self.getOrCreateMpsMatmul(.{
            .m = m,
            .n = n,
            .k = k,
            .trans_a = trans_a,
            .trans_b = trans_b,
            .dtype_code = if (comptime T == f16) 1 else 0,
        }) orelse return false;

        const f_set_bs = msgSend(rt, *const fn (Id, Sel, usize) callconv(.c) void);
        f_set_bs(mm_kernel, rt.sel_setBatchSize, batch);

        const f_encode = msgSend(rt, *const fn (Id, Sel, Id, Id, Id, Id) callconv(.c) void);
        f_encode(mm_kernel, rt.sel_encodeMatmul, cmd, mat_a, mat_b, mat_c);

        if (comptime T == u16) {
            const enc_out = self.ensureActiveEncoder() orelse return false;
            setPipeline(rt, enc_out, self.f32_to_bf16_pipe);
            var nc_u32: u32 = @intCast(c_elems);
            setBuffer(rt, enc_out, self.buf_out.buf.?, 0, 0);
            setBuffer(rt, enc_out, c_b.buf, c_b.off, 1);
            setBytes(rt, enc_out, &nc_u32, @sizeOf(u32), 2);
            dispatch1D(rt, enc_out, self.f32_to_bf16_pipe, (c_elems + 3) / 4);
        }

        self.pending_ops += 1;
        self.dispatches_matmul += 1;
        return true;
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
        self.flush();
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
        self.flush();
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

        const n4 = n >> 2;
        const grid: usize = @max(@min((n4 + 255) / 256, 512), 1);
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
        self.flush();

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

const MslWriter = struct {
    buf: []u8,
    pos: usize = 0,

    fn writeAll(self: *MslWriter, s: []const u8) error{NoSpaceLeft}!void {
        if (self.pos + s.len + 1 > self.buf.len) return error.NoSpaceLeft;
        @memcpy(self.buf[self.pos .. self.pos + s.len], s);
        self.pos += s.len;
    }

    fn writeUsize(self: *MslWriter, v: usize) error{NoSpaceLeft}!void {
        var tmp: [24]u8 = undefined;
        var n = v;
        var k: usize = tmp.len;
        if (n == 0) {
            k -= 1;
            tmp[k] = '0';
        } else {
            while (n > 0) : (n /= 10) {
                k -= 1;
                tmp[k] = @intCast('0' + (n % 10));
            }
        }
        return self.writeAll(tmp[k..]);
    }
};

fn emitFusedMslBody(
    w: *MslWriter,
    plan: *const fusion_mod.FusedPlan,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    dtype_bits: u16,
    vec4: bool,
) error{NoSpaceLeft}!void {
    const ty = if (vec4) "float4" else "float";
    const sq = if (vec4) "ksqrt4" else "ksqrt1";
    for (0..plan.node_count) |ni| {
        const node = plan.nodes[ni];
        try w.writeAll("    ");
        try w.writeAll(ty);
        try w.writeAll(" v");
        try w.writeUsize(ni);
        try w.writeAll(" = ");
        switch (node.op) {
            .const_f64 => {
                if (vec4) try w.writeAll("float4(");
                try w.writeAll("c[");
                try w.writeUsize(node.a);
                try w.writeAll("]");
                if (vec4) try w.writeAll(")");
            },
            .input => {
                const ii = node.a;
                const dt_code: u16 = (dtype_bits >> @intCast(@as(usize, ii) * 2)) & 3;
                if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                    if (vec4) try w.writeAll("float4(");
                    try w.writeAll("c[");
                    try w.writeUsize(fusion_mod.max_nodes + ii);
                    try w.writeAll("]");
                    if (vec4) try w.writeAll(")");
                } else if ((bcast_axis0_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                    if (vec4) {
                        try w.writeAll(if (dt_code == 2) "float4(kbf1(in" else if (dt_code == 1) "float4(float(in" else "float4(in");
                        try w.writeUsize(ii);
                        try w.writeAll(if (dt_code != 0) "[base / cols]))" else "[base / cols])");
                    } else {
                        try w.writeAll(if (dt_code == 2) "kbf1(in" else if (dt_code == 1) "float(in" else "in");
                        try w.writeUsize(ii);
                        try w.writeAll(if (dt_code != 0) "[i / cols])" else "[i / cols]");
                    }
                } else {
                    if (vec4) {
                        try w.writeAll(if (dt_code == 2) "kbf4(*(device const ushort4*)(in" else if (dt_code == 1) "float4(*(device const half4*)(in" else "*(device const float4*)(in");
                        try w.writeUsize(ii);
                        try w.writeAll(if (dt_code != 0) " + base))" else " + base)");
                    } else {
                        try w.writeAll(if (dt_code == 2) "kbf1(in" else if (dt_code == 1) "float(in" else "in");
                        try w.writeUsize(ii);
                        try w.writeAll(if (dt_code != 0) "[i])" else "[i]");
                    }
                }
            },
            .add, .sub, .mul, .div => {
                const sym: []const u8 = switch (node.op) {
                    .add => " + ",
                    .sub => " - ",
                    .mul => " * ",
                    .div => " / ",
                    else => unreachable,
                };
                try w.writeAll("v");
                try w.writeUsize(node.a);
                try w.writeAll(sym);
                try w.writeAll("v");
                try w.writeUsize(node.b);
            },
            .min, .max => {
                try w.writeAll(if (node.op == .min) "min(v" else "max(v");
                try w.writeUsize(node.a);
                try w.writeAll(", v");
                try w.writeUsize(node.b);
                try w.writeAll(")");
            },
            .fill => {
                try w.writeAll(if (vec4) "kfill4(v" else "kfill1(v");
                try w.writeUsize(node.a);
                try w.writeAll(", v");
                try w.writeUsize(node.b);
                try w.writeAll(")");
            },
            .neg => {
                try w.writeAll("-v");
                try w.writeUsize(node.a);
            },
            .exp => {
                try w.writeAll("exp(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .log => {
                try w.writeAll("log(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .sin => {
                try w.writeAll("sin(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .cos => {
                try w.writeAll("cos(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .tanh => {
                try w.writeAll("tanh(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .sqrt => {
                try w.writeAll(sq);
                try w.writeAll("(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            else => unreachable,
        }
        try w.writeAll(";\n");
    }
}

pub fn buildFusedMsl(
    buf: []u8,
    plan: *const fusion_mod.FusedPlan,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    dtype_bits: u16,
) ?[:0]const u8 {
    var w = MslWriter{ .buf = buf };
    buildFusedMslInner(&w, plan, scalar_mask, bcast_axis0_mask, dtype_bits) catch return null;
    buf[w.pos] = 0;
    return buf[0..w.pos :0];
}

fn buildFusedMslInner(
    w: *MslWriter,
    plan: *const fusion_mod.FusedPlan,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    dtype_bits: u16,
) error{NoSpaceLeft}!void {
    try w.writeAll(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\static inline float4 ksqrt4(float4 x) { return select(float4(NAN), sqrt(max(x, float4(0.0f))), x >= float4(0.0f)); }
        \\static inline float ksqrt1(float x) { return (x < 0.0f) ? NAN : sqrt(x); }
        \\static inline float4 kfill4(float4 a, float4 b) { return select(b, a, (as_type<uint4>(b) & 0x7fffffffu) > 0x7f800000u); }
        \\static inline float kfill1(float a, float b) { return ((as_type<uint>(b) & 0x7fffffffu) > 0x7f800000u) ? a : b; }
        \\
    );
    if ((dtype_bits & 0xAAAA) != 0) {
        try w.writeAll(
            \\static inline float4 kbf4(ushort4 b) { return as_type<float4>(uint4(b) << 16u); }
            \\static inline float kbf1(ushort b) { return as_type<float>(uint(b) << 16u); }
            \\
        );
    }
    if (plan.reduce == .none and plan.out_dtype == .bf16) {
        try w.writeAll(
            \\static inline ushort k2bf1(float x) { uint u = as_type<uint>(x); u += ((u & 0x7fffffffu) > 0x7f800000u) ? 0x00400000u : (0x7fffu + ((u >> 16) & 1u)); return ushort(u >> 16); }
            \\static inline ushort4 k2bf4(float4 x) { return ushort4(k2bf1(x.x), k2bf1(x.y), k2bf1(x.z), k2bf1(x.w)); }
            \\
        );
    }
    try w.writeAll("kernel void fused_k(");

    var bi: usize = 0;
    for (0..plan.num_inputs) |ii| {
        if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) continue;
        const dt_code: u16 = (dtype_bits >> @intCast(ii * 2)) & 3;
        try w.writeAll(if (dt_code == 2) "device const ushort* in" else if (dt_code == 1) "device const half* in" else "device const float* in");
        try w.writeUsize(ii);
        try w.writeAll(" [[buffer(");
        try w.writeUsize(bi);
        try w.writeAll(")]], ");
        bi += 1;
    }
    const out_decl = if (plan.reduce == .none and plan.out_dtype == .f16)
        "device half* out [[buffer("
    else if (plan.reduce == .none and plan.out_dtype == .bf16)
        "device ushort* out [[buffer("
    else
        "device float* out [[buffer(";
    try w.writeAll(out_decl);
    try w.writeUsize(bi);
    try w.writeAll(")]], constant float* c [[buffer(");
    try w.writeUsize(bi + 1);
    try w.writeAll(")]], constant uint2& dims [[buffer(");
    try w.writeUsize(bi + 2);
    try w.writeAll(")]], ");

    const root_ni = plan.node_count - 1;
    if (plan.reduce == .none) {
        try w.writeAll("uint tid [[thread_position_in_grid]]) {\n");
        try w.writeAll("  uint n = dims.x; uint cols = dims.y; uint base = tid * 4u;\n");
        try w.writeAll("  if (base >= n) return;\n");
        if (bcast_axis0_mask == 0) {
            try w.writeAll("  if (base + 3u < n) {\n");
        } else {
            try w.writeAll("  if (base + 3u < n && (base / cols) == ((base + 3u) / cols)) {\n");
        }
        try emitFusedMslBody(w, plan, scalar_mask, bcast_axis0_mask, dtype_bits, true);
        if (plan.out_dtype == .f16) {
            try w.writeAll("    *(device half4*)(out + base) = half4(v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n    return;\n  }\n");
        } else if (plan.out_dtype == .bf16) {
            try w.writeAll("    *(device ushort4*)(out + base) = k2bf4(v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n    return;\n  }\n");
        } else {
            try w.writeAll("    *(device float4*)(out + base) = v");
            try w.writeUsize(root_ni);
            try w.writeAll(";\n    return;\n  }\n");
        }
        try w.writeAll("  for (uint i = base; i < min(base + 4u, n); ++i) {\n");
        try emitFusedMslBody(w, plan, scalar_mask, bcast_axis0_mask, dtype_bits, false);
        if (plan.out_dtype == .f16) {
            try w.writeAll("    out[i] = half(v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n  }\n}\n");
        } else if (plan.out_dtype == .bf16) {
            try w.writeAll("    out[i] = k2bf1(v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n  }\n}\n");
        } else {
            try w.writeAll("    out[i] = v");
            try w.writeUsize(root_ni);
            try w.writeAll(";\n  }\n}\n");
        }
        return;
    }

    const ident = switch (plan.reduce) {
        .sum => "0.0f",
        .min => "INFINITY",
        .max => "-INFINITY",
        .none => unreachable,
    };
    const simd_fn = switch (plan.reduce) {
        .sum => "simd_sum",
        .min => "simd_min",
        .max => "simd_max",
        .none => unreachable,
    };

    try w.writeAll(
        \\uint tid [[thread_position_in_threadgroup]],
        \\uint bid [[threadgroup_position_in_grid]],
        \\uint num_groups [[threadgroups_per_grid]],
        \\uint simd_lane [[thread_index_in_simdgroup]],
        \\uint simd_idx [[simdgroup_index_in_threadgroup]],
        \\uint simd_size [[threads_per_simdgroup]]) {
        \\  threadgroup float smem[32];
        \\  uint n = dims.x; uint cols = dims.y;
        \\  uint n4 = n >> 2;
        \\  uint stride = num_groups * 256u;
        \\  uint gid = bid * 256u + tid;
        \\
    );
    try w.writeAll("  float4 acc4 = float4(");
    try w.writeAll(ident);
    try w.writeAll(");\n  float acc_s = ");
    try w.writeAll(ident);
    try w.writeAll(";\n  for (uint i4 = gid; i4 < n4; i4 += stride) {\n    uint base = i4 * 4u;\n");
    if (bcast_axis0_mask != 0) {
        try w.writeAll("    if ((base / cols) == ((base + 3u) / cols)) {\n");
    }
    try emitFusedMslBody(w, plan, scalar_mask, bcast_axis0_mask, dtype_bits, true);
    switch (plan.reduce) {
        .sum => {
            try w.writeAll("    acc4 += v");
            try w.writeUsize(root_ni);
            try w.writeAll(";\n");
        },
        .min => {
            try w.writeAll("    acc4 = min(acc4, v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n");
        },
        .max => {
            try w.writeAll("    acc4 = max(acc4, v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n");
        },
        .none => unreachable,
    }
    if (bcast_axis0_mask != 0) {
        try w.writeAll("    } else { for (uint i = base; i < base + 4u; ++i) {\n");
        try emitFusedMslBody(w, plan, scalar_mask, bcast_axis0_mask, dtype_bits, false);
        switch (plan.reduce) {
            .sum => {
                try w.writeAll("      acc_s += v");
                try w.writeUsize(root_ni);
                try w.writeAll(";\n");
            },
            .min => {
                try w.writeAll("      acc_s = min(acc_s, v");
                try w.writeUsize(root_ni);
                try w.writeAll(");\n");
            },
            .max => {
                try w.writeAll("      acc_s = max(acc_s, v");
                try w.writeUsize(root_ni);
                try w.writeAll(");\n");
            },
            .none => unreachable,
        }
        try w.writeAll("    } }\n");
    }
    try w.writeAll("  }\n");
    switch (plan.reduce) {
        .sum => try w.writeAll("  float acc = (acc4.x + acc4.y) + (acc4.z + acc4.w) + acc_s;\n"),
        .min => try w.writeAll("  float acc = min(min(min(acc4.x, acc4.y), min(acc4.z, acc4.w)), acc_s);\n"),
        .max => try w.writeAll("  float acc = max(max(max(acc4.x, acc4.y), max(acc4.z, acc4.w)), acc_s);\n"),
        .none => unreachable,
    }
    try w.writeAll("  if (gid == 0u) {\n    for (uint i = n4 * 4u; i < n; ++i) {\n");
    try emitFusedMslBody(w, plan, scalar_mask, bcast_axis0_mask, dtype_bits, false);
    switch (plan.reduce) {
        .sum => {
            try w.writeAll("      acc += v");
            try w.writeUsize(root_ni);
            try w.writeAll(";\n");
        },
        .min => {
            try w.writeAll("      acc = min(acc, v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n");
        },
        .max => {
            try w.writeAll("      acc = max(acc, v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n");
        },
        .none => unreachable,
    }
    try w.writeAll("    }\n  }\n  acc = ");
    try w.writeAll(simd_fn);
    try w.writeAll("(acc);\n  if (simd_lane == 0u) smem[simd_idx] = acc;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  if (tid == 0u) {\n    uint n_simd = (256u + simd_size - 1u) / simd_size;\n    float total = smem[0];\n    for (uint k = 1u; k < n_simd; ++k) {\n");
    switch (plan.reduce) {
        .sum => try w.writeAll("      total += smem[k];\n"),
        .min => try w.writeAll("      total = min(total, smem[k]);\n"),
        .max => try w.writeAll("      total = max(total, smem[k]);\n"),
        .none => unreachable,
    }
    try w.writeAll("    }\n    out[bid] = total;\n  }\n}\n");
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

    // 3. Fused f16 & bf16 MSL codegen + live GPU execution (`exp(in0 + in1)` where in0 is f16, in1 is bf16)
    var fplan = fusion_mod.FusedPlan{ .node_count = 4, .num_inputs = 2, .num_consts = 0, .reduce = .none };
    fplan.nodes[0] = .{ .op = .input, .a = 0, .b = 0 };
    fplan.nodes[1] = .{ .op = .input, .a = 1, .b = 0 };
    fplan.nodes[2] = .{ .op = .add, .a = 0, .b = 1 };
    fplan.nodes[3] = .{ .op = .exp, .a = 2, .b = 0 };
    fplan.computeHash();
    var msl_buf: [4096]u8 = undefined;
    const msl_src = buildFusedMsl(&msl_buf, &fplan, 0, 0, 1 | (2 << 2)).?;
    try std.testing.expect(std.mem.indexOf(u8, msl_src, "device const half* in0") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl_src, "device const ushort* in1") != null);

    var heap = heap_mod.Heap.init(std.testing.allocator, 0);
    defer heap.deinit();
    const fn_len: usize = 65_539; // page-aligned NoCopy + non-multiple-of-4 tail
    const d0 = try heap.allocDense(.f16, fn_len, null);
    defer heap.releaseHeader(&d0.header);
    const d1 = try heap.allocDense(.bf16, fn_len, null);
    defer heap.releaseHeader(&d1.header);
    const dout = try heap.allocDense(.f32, fn_len, null);
    defer heap.releaseHeader(&dout.header);
    const p0 = d0.payloadMut(.f16);
    const p1 = d1.payloadMut(.bf16);
    for (0..fn_len) |i| {
        p0[i] = @floatCast(@as(f32, @floatFromInt(i % 11)) * 0.1 - 0.5);
        p1[i] = heap_mod.f32ToBf16(@as(f32, @floatFromInt(i % 7)) * 0.125);
    }
    const denses_arr = [_]?*const DenseHeader{ d0, d1 };
    const scalars_arr = [_]f64{ 0.0, 0.0 };
    try std.testing.expect(ctx.evalFusedF32Resident(&fplan, &denses_arr, &scalars_arr, 0, 0, dout, fn_len, 0, 0) == .array);
    const pout = dout.payloadConst(.f32);
    for ([_]usize{ 0, 1, 3, 4, 1024, fn_len - 2, fn_len - 1 }) |idx| {
        const expected = @exp(@as(f32, @floatCast(p0[idx])) + heap_mod.bf16ToF32(p1[idx]));
        try std.testing.expectApproxEqRel(expected, pout[idx], 1e-4);
    }

    // 4. Fused epilogue output downcast (`out_dtype = .f16` & `.bf16`), MPS bf16 GEMM, and 2D row ops on f16/bf16
    var bf_plan = fplan;
    bf_plan.out_dtype = .bf16;
    bf_plan.computeHash();
    const d_bf_out = try heap.allocDense(.bf16, fn_len, null);
    defer heap.releaseHeader(&d_bf_out.header);
    try std.testing.expect(ctx.evalFusedF32Resident(&bf_plan, &denses_arr, &scalars_arr, 0, 0, d_bf_out, fn_len, 0, 0) == .array);
    const pbf = d_bf_out.payloadConst(.bf16);
    for ([_]usize{ 0, 1, 3, 4, 1024, fn_len - 2, fn_len - 1 }) |idx| {
        const expected = @exp(@as(f32, @floatCast(p0[idx])) + heap_mod.bf16ToF32(p1[idx]));
        try std.testing.expectApproxEqRel(expected, heap_mod.bf16ToF32(pbf[idx]), 2e-2);
    }

    {
        const bm: usize = 32;
        const bn: usize = 24;
        const bk: usize = 16;
        const dims_a = [_]usize{ bm, bk };
        const dims_b = [_]usize{ bk, bn };
        const dims_c = [_]usize{ bm, bn };
        const ba = try heap.allocDense(.bf16, bm * bk, &dims_a);
        defer heap.releaseHeader(&ba.header);
        const bb = try heap.allocDense(.bf16, bk * bn, &dims_b);
        defer heap.releaseHeader(&bb.header);
        const bc = try heap.allocDense(.bf16, bm * bn, &dims_c);
        defer heap.releaseHeader(&bc.header);
        for (ba.payloadMut(.bf16), 0..) |*slot, idx| slot.* = heap_mod.f32ToBf16(@as(f32, @floatFromInt(idx % 5)) * 0.25);
        for (bb.payloadMut(.bf16), 0..) |*slot, idx| slot.* = heap_mod.f32ToBf16(@as(f32, @floatFromInt(idx % 7)) * 0.5 - 1.0);
        try std.testing.expect(ctx.matmulBatchedResident(u16, ba, bb, bc, 1, bm, bn, bk, false, false));

        const brow_sum = try heap.allocDense(.f32, bm, null);
        defer heap.releaseHeader(&brow_sum.header);
        const brow_arg = try heap.allocDense(.i32, bm, null);
        defer heap.releaseHeader(&brow_arg.header);
        try std.testing.expect(ctx.reduceRowsF32Resident(.sum, bc, brow_sum, bm, bn));
        try std.testing.expect(ctx.argmaxRowsF32Resident(true, bc, brow_arg, bm, bn));

        const bc_host = bc.payloadConst(.bf16);
        const bsum_host = brow_sum.payloadConst(.f32);
        const barg_host = brow_arg.payloadConst(.i32);
        for (0..bm) |r| {
            var rsum: f32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            var best_c: i32 = 0;
            for (0..bn) |c| {
                var acc: f32 = 0;
                for (0..bk) |t| acc += heap_mod.bf16ToF32(ba.payloadConst(.bf16)[r * bk + t]) * heap_mod.bf16ToF32(bb.payloadConst(.bf16)[t * bn + c]);
                const got = heap_mod.bf16ToF32(bc_host[r * bn + c]);
                try std.testing.expectApproxEqAbs(acc, got, 5e-2);
                rsum += got;
                if (c == 0 or got > best_v) {
                    best_v = got;
                    best_c = @intCast(c);
                }
            }
            try std.testing.expectApproxEqAbs(rsum, bsum_host[r], 1e-3);
            try std.testing.expectEqual(best_c, barg_host[r]);
        }
    }
}
