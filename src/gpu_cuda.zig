const std = @import("std");
const builtin = @import("builtin");
const gpu_metal = @import("gpu_metal.zig");
const heap_mod = @import("heap.zig");
const DenseHeader = heap_mod.DenseHeader;

pub const UnaryOp = gpu_metal.UnaryOp;
pub const ReduceOp = gpu_metal.ReduceOp;
pub const GpuMode = gpu_metal.GpuMode;
pub const NoCopySpan = gpu_metal.NoCopySpan;

pub const is_cuda_host: bool = builtin.os.tag == .linux and builtin.cpu.arch != .wasm32;

// Discrete PCIe GPU thresholds:
// - GEMM (O(N^3) compute vs O(N^2) PCIe copy): cuBLAS wins strongly from ~512^3 upward on T4/L4/A100/P100.
// - Unary transcendentals (O(N) compute vs O(N) PCIe copy): only worthwhile at large sizes (>= 4M f32).
pub const default_matmul_min_ops: usize = 512 * 512 * 512;
pub const default_matmul_f64_low_rate_min_ops: usize = 1024 * 1024 * 1024;
pub const default_unary_min_len: usize = 4_194_304;

const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUdeviceptr = u64;

const CublasStatus = c_int;
const CublasHandle = *anyopaque;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;
const CUBLAS_TF32_TENSOR_OP_MATH: c_int = 3;

const NvrtcResult = c_int;
const NvrtcProgram = *anyopaque;

const CuInitFn = *const fn (u32) callconv(.c) CUresult;
const CuDeviceGetCountFn = *const fn (*c_int) callconv(.c) CUresult;
const CuDeviceGetFn = *const fn (*CUdevice, c_int) callconv(.c) CUresult;
const CuDeviceGetNameFn = *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult;
const CuDeviceGetAttributeFn = *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult;
const CuDevicePrimaryCtxRetainFn = *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult;
const CuDevicePrimaryCtxReleaseFn = *const fn (CUdevice) callconv(.c) CUresult;
const CuCtxSetCurrentFn = *const fn (?CUcontext) callconv(.c) CUresult;
const CuCtxSynchronizeFn = *const fn () callconv(.c) CUresult;
const CuMemAllocFn = *const fn (*CUdeviceptr, usize) callconv(.c) CUresult;
const CuMemFreeFn = *const fn (CUdeviceptr) callconv(.c) CUresult;
const CuMemAllocHostFn = *const fn (*?*anyopaque, usize) callconv(.c) CUresult;
const CuMemFreeHostFn = *const fn (*anyopaque) callconv(.c) CUresult;
const CuMemcpyHtoDFn = *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult;
const CuMemcpyDtoHFn = *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult;
const CuMemcpyHtoDAsyncFn = *const fn (CUdeviceptr, *const anyopaque, usize, ?*anyopaque) callconv(.c) CUresult;
const CuMemcpyDtoHAsyncFn = *const fn (*anyopaque, CUdeviceptr, usize, ?*anyopaque) callconv(.c) CUresult;
const CuStreamCreateFn = *const fn (*?*anyopaque, u32) callconv(.c) CUresult;
const CuStreamDestroyFn = *const fn (*anyopaque) callconv(.c) CUresult;
const CuStreamSynchronizeFn = *const fn (*anyopaque) callconv(.c) CUresult;
const CuModuleLoadDataFn = *const fn (*?CUmodule, *const anyopaque) callconv(.c) CUresult;
const CuModuleUnloadFn = *const fn (CUmodule) callconv(.c) CUresult;
const CuModuleGetFunctionFn = *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult;
const CuLaunchKernelFn = *const fn (
    CUfunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    ?*anyopaque,
    [*]?*anyopaque,
    ?*anyopaque,
) callconv(.c) CUresult;

const CublasCreateFn = *const fn (*?CublasHandle) callconv(.c) CublasStatus;
const CublasDestroyFn = *const fn (CublasHandle) callconv(.c) CublasStatus;
const CublasSetStreamFn = *const fn (CublasHandle, ?*anyopaque) callconv(.c) CublasStatus;
const CublasSetMathModeFn = *const fn (CublasHandle, c_int) callconv(.c) CublasStatus;
const CublasSgemmFn = *const fn (
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    CUdeviceptr,
    c_int,
    CUdeviceptr,
    c_int,
    *const f32,
    CUdeviceptr,
    c_int,
) callconv(.c) CublasStatus;
const CublasDgemmFn = *const fn (
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f64,
    CUdeviceptr,
    c_int,
    CUdeviceptr,
    c_int,
    *const f64,
    CUdeviceptr,
    c_int,
) callconv(.c) CublasStatus;

const NvrtcCreateProgramFn = *const fn (*?NvrtcProgram, [*:0]const u8, ?[*:0]const u8, c_int, ?[*]const [*:0]const u8, ?[*]const [*:0]const u8) callconv(.c) NvrtcResult;
const NvrtcDestroyProgramFn = *const fn (*?NvrtcProgram) callconv(.c) NvrtcResult;
const NvrtcCompileProgramFn = *const fn (NvrtcProgram, c_int, ?[*]const [*:0]const u8) callconv(.c) NvrtcResult;
const NvrtcGetPTXSizeFn = *const fn (NvrtcProgram, *usize) callconv(.c) NvrtcResult;
const NvrtcGetPTXFn = *const fn (NvrtcProgram, [*]u8) callconv(.c) NvrtcResult;

const CudaRuntime = struct {
    cuInit: CuInitFn,
    cuDeviceGetCount: CuDeviceGetCountFn,
    cuDeviceGet: CuDeviceGetFn,
    cuDeviceGetName: CuDeviceGetNameFn,
    cuDeviceGetAttribute: ?CuDeviceGetAttributeFn,
    cuDevicePrimaryCtxRetain: CuDevicePrimaryCtxRetainFn,
    cuDevicePrimaryCtxRelease: ?CuDevicePrimaryCtxReleaseFn,
    cuCtxSetCurrent: CuCtxSetCurrentFn,
    cuCtxSynchronize: CuCtxSynchronizeFn,
    cuMemAlloc: CuMemAllocFn,
    cuMemFree: CuMemFreeFn,
    cuMemAllocHost: ?CuMemAllocHostFn,
    cuMemFreeHost: ?CuMemFreeHostFn,
    cuMemcpyHtoD: CuMemcpyHtoDFn,
    cuMemcpyDtoH: CuMemcpyDtoHFn,
    cuMemcpyHtoDAsync: ?CuMemcpyHtoDAsyncFn,
    cuMemcpyDtoHAsync: ?CuMemcpyDtoHAsyncFn,
    cuStreamCreate: ?CuStreamCreateFn,
    cuStreamDestroy: ?CuStreamDestroyFn,
    cuStreamSynchronize: ?CuStreamSynchronizeFn,
    cuModuleLoadData: ?CuModuleLoadDataFn,
    cuModuleUnload: ?CuModuleUnloadFn,
    cuModuleGetFunction: ?CuModuleGetFunctionFn,
    cuLaunchKernel: ?CuLaunchKernelFn,

    cublasCreate: ?CublasCreateFn,
    cublasDestroy: ?CublasDestroyFn,
    cublasSetStream: ?CublasSetStreamFn,
    cublasSetMathMode: ?CublasSetMathModeFn,
    cublasSgemm: ?CublasSgemmFn,
    cublasDgemm: ?CublasDgemmFn,

    nvrtcCreateProgram: ?NvrtcCreateProgramFn,
    nvrtcDestroyProgram: ?NvrtcDestroyProgramFn,
    nvrtcCompileProgram: ?NvrtcCompileProgramFn,
    nvrtcGetPTXSize: ?NvrtcGetPTXSizeFn,
    nvrtcGetPTX: ?NvrtcGetPTXFn,
};

var rt_init_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=loading, 2=ready, 3=failed
var rt_cached: CudaRuntime = undefined;

fn lookup(comptime Fn: type, handle: *anyopaque, name: [*:0]const u8) ?Fn {
    const raw = std.c.dlsym(handle, name) orelse return null;
    return @ptrCast(@alignCast(raw));
}

fn dlopenFirst(paths: []const [*:0]const u8) ?*anyopaque {
    for (paths) |p| {
        if (std.c.dlopen(p, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn loadCudaRuntime() ?*const CudaRuntime {
    if (comptime !is_cuda_host) return null;
    const st = rt_init_state.load(.acquire);
    if (st == 2) return &rt_cached;
    if (st == 3) return null;

    if (rt_init_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        const ok = initCudaRuntimeInternal();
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

fn initCudaRuntimeInternal() bool {
    const cuda_h = dlopenFirst(&.{
        "libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        "libcuda.so",
    }) orelse return false;

    const cuInit = lookup(CuInitFn, cuda_h, "cuInit") orelse return false;
    const cuDeviceGetCount = lookup(CuDeviceGetCountFn, cuda_h, "cuDeviceGetCount") orelse return false;
    const cuDeviceGet = lookup(CuDeviceGetFn, cuda_h, "cuDeviceGet") orelse return false;
    const cuDeviceGetName = lookup(CuDeviceGetNameFn, cuda_h, "cuDeviceGetName") orelse return false;
    const cuDevicePrimaryCtxRetain = lookup(CuDevicePrimaryCtxRetainFn, cuda_h, "cuDevicePrimaryCtxRetain") orelse return false;
    const cuCtxSetCurrent = lookup(CuCtxSetCurrentFn, cuda_h, "cuCtxSetCurrent") orelse return false;
    const cuCtxSynchronize = lookup(CuCtxSynchronizeFn, cuda_h, "cuCtxSynchronize") orelse return false;
    const cuMemAlloc = lookup(CuMemAllocFn, cuda_h, "cuMemAlloc_v2") orelse lookup(CuMemAllocFn, cuda_h, "cuMemAlloc") orelse return false;
    const cuMemFree = lookup(CuMemFreeFn, cuda_h, "cuMemFree_v2") orelse lookup(CuMemFreeFn, cuda_h, "cuMemFree") orelse return false;
    const cuMemcpyHtoD = lookup(CuMemcpyHtoDFn, cuda_h, "cuMemcpyHtoD_v2") orelse lookup(CuMemcpyHtoDFn, cuda_h, "cuMemcpyHtoD") orelse return false;
    const cuMemcpyDtoH = lookup(CuMemcpyDtoHFn, cuda_h, "cuMemcpyDtoH_v2") orelse lookup(CuMemcpyDtoHFn, cuda_h, "cuMemcpyDtoH") orelse return false;

    if (cuInit(0) != 0) return false;
    var count: c_int = 0;
    if (cuDeviceGetCount(&count) != 0 or count <= 0) return false;

    const cublas_h = dlopenFirst(&.{
        "libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/lib/x86_64-linux-gnu/libcublas.so.12",
        "libcublas.so.11",
        "libcublas.so",
    }) orelse std.c.dlopen(null, .{ .LAZY = true });

    const nvrtc_h = dlopenFirst(&.{
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so.12",
        "libnvrtc.so.11",
        "libnvrtc.so",
    }) orelse std.c.dlopen(null, .{ .LAZY = true });

    rt_cached = .{
        .cuInit = cuInit,
        .cuDeviceGetCount = cuDeviceGetCount,
        .cuDeviceGet = cuDeviceGet,
        .cuDeviceGetName = cuDeviceGetName,
        .cuDeviceGetAttribute = lookup(CuDeviceGetAttributeFn, cuda_h, "cuDeviceGetAttribute"),
        .cuDevicePrimaryCtxRetain = cuDevicePrimaryCtxRetain,
        .cuDevicePrimaryCtxRelease = lookup(CuDevicePrimaryCtxReleaseFn, cuda_h, "cuDevicePrimaryCtxRelease_v2") orelse lookup(CuDevicePrimaryCtxReleaseFn, cuda_h, "cuDevicePrimaryCtxRelease"),
        .cuCtxSetCurrent = cuCtxSetCurrent,
        .cuCtxSynchronize = cuCtxSynchronize,
        .cuMemAlloc = cuMemAlloc,
        .cuMemFree = cuMemFree,
        .cuMemAllocHost = lookup(CuMemAllocHostFn, cuda_h, "cuMemAllocHost_v2") orelse lookup(CuMemAllocHostFn, cuda_h, "cuMemAllocHost"),
        .cuMemFreeHost = lookup(CuMemFreeHostFn, cuda_h, "cuMemFreeHost"),
        .cuMemcpyHtoD = cuMemcpyHtoD,
        .cuMemcpyDtoH = cuMemcpyDtoH,
        .cuMemcpyHtoDAsync = lookup(CuMemcpyHtoDAsyncFn, cuda_h, "cuMemcpyHtoDAsync_v2") orelse lookup(CuMemcpyHtoDAsyncFn, cuda_h, "cuMemcpyHtoDAsync"),
        .cuMemcpyDtoHAsync = lookup(CuMemcpyDtoHAsyncFn, cuda_h, "cuMemcpyDtoHAsync_v2") orelse lookup(CuMemcpyDtoHAsyncFn, cuda_h, "cuMemcpyDtoHAsync"),
        .cuStreamCreate = lookup(CuStreamCreateFn, cuda_h, "cuStreamCreate"),
        .cuStreamDestroy = lookup(CuStreamDestroyFn, cuda_h, "cuStreamDestroy_v2") orelse lookup(CuStreamDestroyFn, cuda_h, "cuStreamDestroy"),
        .cuStreamSynchronize = lookup(CuStreamSynchronizeFn, cuda_h, "cuStreamSynchronize"),
        .cuModuleLoadData = lookup(CuModuleLoadDataFn, cuda_h, "cuModuleLoadData"),
        .cuModuleUnload = lookup(CuModuleUnloadFn, cuda_h, "cuModuleUnload"),
        .cuModuleGetFunction = lookup(CuModuleGetFunctionFn, cuda_h, "cuModuleGetFunction"),
        .cuLaunchKernel = lookup(CuLaunchKernelFn, cuda_h, "cuLaunchKernel"),
        .cublasCreate = if (cublas_h) |h| lookup(CublasCreateFn, h, "cublasCreate_v2") else null,
        .cublasDestroy = if (cublas_h) |h| lookup(CublasDestroyFn, h, "cublasDestroy_v2") else null,
        .cublasSetStream = if (cublas_h) |h| lookup(CublasSetStreamFn, h, "cublasSetStream_v2") else null,
        .cublasSetMathMode = if (cublas_h) |h| lookup(CublasSetMathModeFn, h, "cublasSetMathMode") else null,
        .cublasSgemm = if (cublas_h) |h| lookup(CublasSgemmFn, h, "cublasSgemm_v2") else null,
        .cublasDgemm = if (cublas_h) |h| lookup(CublasDgemmFn, h, "cublasDgemm_v2") else null,
        .nvrtcCreateProgram = if (nvrtc_h) |h| lookup(NvrtcCreateProgramFn, h, "nvrtcCreateProgram") else null,
        .nvrtcDestroyProgram = if (nvrtc_h) |h| lookup(NvrtcDestroyProgramFn, h, "nvrtcDestroyProgram") else null,
        .nvrtcCompileProgram = if (nvrtc_h) |h| lookup(NvrtcCompileProgramFn, h, "nvrtcCompileProgram") else null,
        .nvrtcGetPTXSize = if (nvrtc_h) |h| lookup(NvrtcGetPTXSizeFn, h, "nvrtcGetPTXSize") else null,
        .nvrtcGetPTX = if (nvrtc_h) |h| lookup(NvrtcGetPTXFn, h, "nvrtcGetPTX") else null,
    };
    return rt_cached.cublasSgemm != null or rt_cached.nvrtcCompileProgram != null;
}

const cuda_unary_src: [*:0]const u8 =
    \\extern "C" {
    \\#define DEF_UNARY4(NAME, FN) \
    \\__global__ void NAME(const float* a, float* o, unsigned int n) { \
    \\    unsigned int i4 = blockIdx.x * blockDim.x + threadIdx.x; \
    \\    unsigned int n4 = n >> 2; \
    \\    if (i4 < n4) { \
    \\        float4 v = reinterpret_cast<const float4*>(a)[i4]; \
    \\        float4 r; \
    \\        r.x = FN(v.x); r.y = FN(v.y); r.z = FN(v.z); r.w = FN(v.w); \
    \\        reinterpret_cast<float4*>(o)[i4] = r; \
    \\    } else if (i4 == n4) { \
    \\        for (unsigned int i = n4 << 2; i < n; ++i) o[i] = FN(a[i]); \
    \\    } \
    \\}
    \\DEF_UNARY4(k_exp, expf)
    \\DEF_UNARY4(k_log, logf)
    \\DEF_UNARY4(k_sin, sinf)
    \\DEF_UNARY4(k_cos, cosf)
    \\DEF_UNARY4(k_tanh, tanhf)
    \\DEF_UNARY4(k_sqrt, sqrtf)
    \\__device__ __forceinline__ float apply_bin(float x, float y, int op) {
    \\    if (op == 0) return x + y;
    \\    if (op == 1) return x - y;
    \\    if (op == 2) return x * y;
    \\    if (op == 3) return x / y;
    \\    if (op == 4) return fminf(x, y);
    \\    return fmaxf(x, y);
    \\}
    \\__global__ void k_bin_f32(const float* a, const float* b, float* o, unsigned int n, int op) {
    \\    unsigned int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int n4 = n >> 2;
    \\    if (i4 < n4) {
    \\        float4 x = reinterpret_cast<const float4*>(a)[i4];
    \\        float4 y = reinterpret_cast<const float4*>(b)[i4];
    \\        float4 r;
    \\        r.x = apply_bin(x.x, y.x, op); r.y = apply_bin(x.y, y.y, op);
    \\        r.z = apply_bin(x.z, y.z, op); r.w = apply_bin(x.w, y.w, op);
    \\        reinterpret_cast<float4*>(o)[i4] = r;
    \\    } else if (i4 == n4) {
    \\        for (unsigned int i = n4 << 2; i < n; ++i) o[i] = apply_bin(a[i], b[i], op);
    \\    }
    \\}
    \\__global__ void k_bin_scalar_f32(const float* a, float s, float* o, unsigned int n, int op, int swap) {
    \\    unsigned int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int n4 = n >> 2;
    \\    if (i4 < n4) {
    \\        float4 v = reinterpret_cast<const float4*>(a)[i4];
    \\        float4 r;
    \\        r.x = swap ? apply_bin(s, v.x, op) : apply_bin(v.x, s, op);
    \\        r.y = swap ? apply_bin(s, v.y, op) : apply_bin(v.y, s, op);
    \\        r.z = swap ? apply_bin(s, v.z, op) : apply_bin(v.z, s, op);
    \\        r.w = swap ? apply_bin(s, v.w, op) : apply_bin(v.w, s, op);
    \\        reinterpret_cast<float4*>(o)[i4] = r;
    \\    } else if (i4 == n4) {
    \\        for (unsigned int i = n4 << 2; i < n; ++i) {
    \\            o[i] = swap ? apply_bin(s, a[i], op) : apply_bin(a[i], s, op);
    \\        }
    \\    }
    \\}
    \\__device__ __forceinline__ float reduce_comb(float acc, float v, int op) {
    \\    if (op == 0) return acc + v;
    \\    if (op == 1) return fminf(acc, v);
    \\    return fmaxf(acc, v);
    \\}
    \\__global__ void k_reduce_f32(const float* a, float* partials, unsigned int n, int op) {
    \\    __shared__ float smem[256];
    \\    unsigned int tid = threadIdx.x;
    \\    unsigned int idx = blockIdx.x * blockDim.x + tid;
    \\    unsigned int stride = gridDim.x * blockDim.x;
    \\    float acc = (op == 0) ? 0.0f : ((op == 1) ? __int_as_float(0x7f800000) : __int_as_float(0xff800000));
    \\    unsigned int n4 = n >> 2;
    \\    const float4* a4 = reinterpret_cast<const float4*>(a);
    \\    for (unsigned int i = idx; i < n4; i += stride) {
    \\        float4 v = a4[i];
    \\        acc = reduce_comb(acc, v.x, op);
    \\        acc = reduce_comb(acc, v.y, op);
    \\        acc = reduce_comb(acc, v.z, op);
    \\        acc = reduce_comb(acc, v.w, op);
    \\    }
    \\    if (idx == 0) {
    \\        for (unsigned int i = n4 << 2; i < n; ++i) acc = reduce_comb(acc, a[i], op);
    \\    }
    \\    smem[tid] = acc;
    \\    __syncthreads();
    \\    for (unsigned int s = 128; s >= 32; s >>= 1) {
    \\        if (tid < s) smem[tid] = reduce_comb(smem[tid], smem[tid + s], op);
    \\        __syncthreads();
    \\    }
    \\    if (tid < 32) {
    \\        float v = smem[tid];
    \\        for (int off = 16; off > 0; off >>= 1) {
    \\            v = reduce_comb(v, __shfl_down_sync(0xffffffffu, v, off), op);
    \\        }
    \\        if (tid == 0) partials[blockIdx.x] = v;
    \\    }
    \\}
    \\}
    \\
;

const DeviceBuf = struct {
    ptr: CUdeviceptr = 0,
    cap: usize = 0,

    fn ensure(self: *DeviceBuf, rt: *const CudaRuntime, bytes: usize) bool {
        if (bytes <= self.cap and self.ptr != 0) return true;
        if (self.ptr != 0) {
            _ = rt.cuMemFree(self.ptr);
            self.ptr = 0;
            self.cap = 0;
        }
        const alloc_bytes = @max(bytes, 4096);
        var dptr: CUdeviceptr = 0;
        if (rt.cuMemAlloc(&dptr, alloc_bytes) != 0) return false;
        self.ptr = dptr;
        self.cap = alloc_bytes;
        return true;
    }

    fn deinit(self: *DeviceBuf, rt: *const CudaRuntime) void {
        if (self.ptr != 0) {
            _ = rt.cuMemFree(self.ptr);
            self.ptr = 0;
            self.cap = 0;
        }
    }
};

const PinnedBuf = struct {
    ptr: ?[*]u8 = null,
    cap: usize = 0,
    in_flight: bool = false,

    fn ensure(self: *PinnedBuf, rt: *const CudaRuntime, bytes: usize) bool {
        if (bytes <= self.cap and self.ptr != null) return true;
        const alloc_fn = rt.cuMemAllocHost orelse return false;
        self.deinit(rt);
        const alloc_bytes = @max(bytes, 4096);
        var raw: ?*anyopaque = null;
        if (alloc_fn(&raw, alloc_bytes) != 0 or raw == null) return false;
        self.ptr = @ptrCast(raw.?);
        self.cap = alloc_bytes;
        self.in_flight = false;
        return true;
    }

    fn deinit(self: *PinnedBuf, rt: *const CudaRuntime) void {
        if (self.ptr) |p| {
            if (rt.cuMemFreeHost) |free_fn| _ = free_fn(@ptrCast(p));
            self.ptr = null;
            self.cap = 0;
            self.in_flight = false;
        }
    }
};

fn envTruthy(name: [*:0]const u8) bool {
    if (comptime !is_cuda_host) return false;
    const raw = std.c.getenv(name) orelse return false;
    const val = std.mem.span(raw);
    return std.mem.eql(u8, val, "1") or std.ascii.eqlIgnoreCase(val, "true") or std.ascii.eqlIgnoreCase(val, "on");
}

const VramPool = struct {
    const min_shift: u6 = 12; // 4 KiB
    const max_shift: u6 = 29; // 512 MiB
    const num_bins: usize = max_shift - min_shift + 1;
    const max_per_bin: usize = 8;
    const max_cached_bytes: usize = 512 * 1024 * 1024;

    bins: [num_bins][max_per_bin]CUdeviceptr = @splat(@splat(0)),
    counts: [num_bins]u8 = @splat(0),
    cached_bytes: usize = 0,

    fn bucketFor(bytes: usize) ?struct { idx: usize, cap: usize } {
        const min_cap: usize = @as(usize, 1) << min_shift;
        const max_cap: usize = @as(usize, 1) << max_shift;
        if (bytes > max_cap) return null;
        const cap = if (bytes <= min_cap) min_cap else std.math.ceilPowerOfTwo(usize, bytes) catch return null;
        const shift: u6 = @intCast(@ctz(cap));
        return .{ .idx = shift - min_shift, .cap = cap };
    }

    fn alloc(self: *VramPool, rt: *const CudaRuntime, bytes: usize) ?struct { dptr: CUdeviceptr, cap: usize } {
        if (bucketFor(bytes)) |b| {
            if (self.counts[b.idx] > 0) {
                self.counts[b.idx] -= 1;
                const dptr = self.bins[b.idx][self.counts[b.idx]];
                self.cached_bytes -= b.cap;
                return .{ .dptr = dptr, .cap = b.cap };
            }
            var dptr: CUdeviceptr = 0;
            if (rt.cuMemAlloc(&dptr, b.cap) != 0) return null;
            return .{ .dptr = dptr, .cap = b.cap };
        }
        var dptr: CUdeviceptr = 0;
        if (rt.cuMemAlloc(&dptr, bytes) != 0) return null;
        return .{ .dptr = dptr, .cap = bytes };
    }

    fn recycle(self: *VramPool, rt: *const CudaRuntime, dptr: CUdeviceptr, cap: usize) void {
        if (dptr == 0) return;
        if (bucketFor(cap)) |b| {
            if (b.cap == cap and self.counts[b.idx] < max_per_bin and self.cached_bytes + cap <= max_cached_bytes) {
                self.bins[b.idx][self.counts[b.idx]] = dptr;
                self.counts[b.idx] += 1;
                self.cached_bytes += cap;
                return;
            }
        }
        _ = rt.cuMemFree(dptr);
    }

    fn deinit(self: *VramPool, rt: *const CudaRuntime) void {
        for (0..num_bins) |bi| {
            for (0..self.counts[bi]) |si| {
                _ = rt.cuMemFree(self.bins[bi][si]);
            }
            self.counts[bi] = 0;
        }
        self.cached_bytes = 0;
    }
};

const ResidentEntry = struct {
    dptr: CUdeviceptr,
    cap: usize,
    bytes: usize,
    owner: *CudaContext,
};

var g_res_lock: std.atomic.Value(bool) = .init(false);
var g_residency: std.AutoHashMapUnmanaged(*const DenseHeader, ResidentEntry) = .empty;

inline fn lockResidency() void {
    while (g_res_lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

inline fn unlockResidency() void {
    g_res_lock.store(false, .release);
}

fn cudaSyncHook(dense: *const DenseHeader) void {
    lockResidency();
    const entry_opt = g_residency.get(dense);
    unlockResidency();
    if (entry_opt) |entry| {
        entry.owner.downloadResidentToHost(dense, entry.dptr, entry.bytes);
    }
    @constCast(&dense.header.flags).gpu_dirty = false;
}

fn cudaDropHook(dense: *const DenseHeader) void {
    lockResidency();
    const removed = g_residency.fetchRemove(dense);
    unlockResidency();
    @constCast(&dense.header.flags).gpu_cached = false;
    @constCast(&dense.header.flags).gpu_dirty = false;
    if (removed) |kv| {
        const e = kv.value;
        _ = e.owner.rt.cuCtxSetCurrent(e.owner.ctx);
        e.owner.vram_pool.recycle(e.owner.rt, e.dptr, e.cap);
    }
}

pub const CudaContext = struct {
    allocator: std.mem.Allocator,
    rt: *const CudaRuntime,
    dev: CUdevice,
    ctx: CUcontext,
    stream: ?*anyopaque = null,
    cublas: ?CublasHandle = null,
    module: ?CUmodule = null,
    unary_fns: [6]?CUfunction = .{ null, null, null, null, null, null },
    bin_fn: ?CUfunction = null,
    bin_scalar_fn: ?CUfunction = null,
    reduce_fn: ?CUfunction = null,
    has_unary: bool = false,

    buf_a: DeviceBuf = .{},
    buf_b: DeviceBuf = .{},
    buf_out: DeviceBuf = .{},
    pin_a: PinnedBuf = .{},
    pin_b: PinnedBuf = .{},
    pin_out: PinnedBuf = .{},
    vram_pool: VramPool = .{},
    host_stage: []u8 = &.{},

    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    cc_major: u32 = 0,
    cc_minor: u32 = 0,
    tf32_enabled: bool = false,

    dispatches_unary: u64 = 0,
    dispatches_matmul: u64 = 0,
    matmul_min_ops: usize = default_matmul_min_ops,
    unary_min_len: usize = default_unary_min_len,

    /// Datacenter GPUs with full-rate (1:2) FP64: P100 (6.0), V100 (7.0), A100 (8.0), H100/H200 (9.0), Blackwell (10.0+).
    pub fn hasFullRateF64(self: *const CudaContext) bool {
        return (self.cc_major == 6 and self.cc_minor == 0) or
            (self.cc_major == 7 and self.cc_minor == 0) or
            (self.cc_major == 8 and self.cc_minor == 0) or
            (self.cc_major >= 9 and self.cc_minor == 0);
    }

    pub fn matmulMinOps(self: *const CudaContext, comptime T: type) usize {
        if (T == f64 and self.cc_major != 0 and !self.hasFullRateF64() and self.matmul_min_ops == default_matmul_min_ops) {
            return default_matmul_f64_low_rate_min_ops;
        }
        return self.matmul_min_ops;
    }

    pub fn init(allocator: std.mem.Allocator) ?*CudaContext {
        const rt = loadCudaRuntime() orelse return null;

        var dev: CUdevice = 0;
        if (rt.cuDeviceGet(&dev, 0) != 0) return null;

        var ctx: ?CUcontext = null;
        if (rt.cuDevicePrimaryCtxRetain(&ctx, dev) != 0 or ctx == null) return null;
        if (rt.cuCtxSetCurrent(ctx) != 0) {
            if (rt.cuDevicePrimaryCtxRelease) |rel| _ = rel(dev);
            return null;
        }

        const self = allocator.create(CudaContext) catch {
            if (rt.cuDevicePrimaryCtxRelease) |rel| _ = rel(dev);
            return null;
        };
        self.* = .{
            .allocator = allocator,
            .rt = rt,
            .dev = dev,
            .ctx = ctx.?,
        };

        @memset(&self.name_buf, 0);
        if (rt.cuDeviceGetName(&self.name_buf, @intCast(self.name_buf.len - 1), dev) == 0) {
            self.name_len = std.mem.indexOfScalar(u8, &self.name_buf, 0) orelse 0;
        }
        if (rt.cuDeviceGetAttribute) |get_attr| {
            var maj: c_int = 0;
            var min: c_int = 0;
            if (get_attr(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == 0 and
                get_attr(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) == 0 and
                maj > 0 and min >= 0)
            {
                self.cc_major = @intCast(maj);
                self.cc_minor = @intCast(min);
            }
        }

        if (rt.cuStreamCreate) |sc| {
            var st: ?*anyopaque = null;
            if (sc(&st, 1) == 0) self.stream = st; // CU_STREAM_NON_BLOCKING = 1
        }

        if (rt.cublasCreate) |create| {
            var handle: ?CublasHandle = null;
            if (create(&handle) == 0) {
                self.cublas = handle;
                if (self.stream != null) {
                    if (rt.cublasSetStream) |set_st| _ = set_st(handle.?, self.stream);
                }
                if (self.cc_major >= 8 and envTruthy("KIWI_CUDA_TF32")) {
                    if (rt.cublasSetMathMode) |set_mm| {
                        if (set_mm(handle.?, CUBLAS_TF32_TENSOR_OP_MATH) == 0) {
                            self.tf32_enabled = true;
                        }
                    }
                }
            }
        }

        self.initUnaryKernels();
        if (self.cublas == null and !self.has_unary) {
            self.deinit();
            return null;
        }
        heap_mod.cuda_sync_fn = &cudaSyncHook;
        heap_mod.cuda_drop_fn = &cudaDropHook;
        return self;
    }

    fn initUnaryKernels(self: *CudaContext) void {
        const rt = self.rt;
        const create_prog = rt.nvrtcCreateProgram orelse return;
        const destroy_prog = rt.nvrtcDestroyProgram orelse return;
        const compile_prog = rt.nvrtcCompileProgram orelse return;
        const get_ptx_size = rt.nvrtcGetPTXSize orelse return;
        const get_ptx = rt.nvrtcGetPTX orelse return;
        const load_mod = rt.cuModuleLoadData orelse return;
        const get_fn = rt.cuModuleGetFunction orelse return;
        if (rt.cuLaunchKernel == null) return;

        var prog: ?NvrtcProgram = null;
        if (create_prog(&prog, cuda_unary_src, "kiwi_unary.cu", 0, null, null) != 0 or prog == null) return;
        defer if (prog != null) {
            _ = destroy_prog(&prog);
        };

        var compiled = false;
        if (self.cc_major >= 5) {
            var arch_buf: [48]u8 = undefined;
            if (std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ self.cc_major, self.cc_minor })) |arch_slice| {
                arch_buf[arch_slice.len] = 0;
                const arch_z: [*:0]const u8 = @ptrCast(&arch_buf);
                var opts = [_][*:0]const u8{arch_z};
                if (compile_prog(prog.?, 1, &opts) == 0) compiled = true;
            } else |_| {}
            if (!compiled) {
                // Retry with NVRTC's default virtual arch if the installed NVRTC is older than the GPU.
                _ = destroy_prog(&prog);
                prog = null;
                if (create_prog(&prog, cuda_unary_src, "kiwi_unary.cu", 0, null, null) != 0 or prog == null) return;
            }
        }
        if (!compiled) {
            if (compile_prog(prog.?, 0, null) != 0) return;
        }

        var ptx_size: usize = 0;
        if (get_ptx_size(prog.?, &ptx_size) != 0 or ptx_size == 0) return;
        const ptx = self.allocator.alloc(u8, ptx_size + 1) catch return;
        defer self.allocator.free(ptx);
        if (get_ptx(prog.?, ptx.ptr) != 0) return;
        ptx[ptx_size] = 0;

        var mod: ?CUmodule = null;
        if (load_mod(&mod, ptx.ptr) != 0 or mod == null) return;

        const names = [6][*:0]const u8{ "k_exp", "k_log", "k_sin", "k_cos", "k_tanh", "k_sqrt" };
        for (names, 0..) |nm, idx| {
            var f: ?CUfunction = null;
            if (get_fn(&f, mod.?, nm) != 0 or f == null) {
                if (rt.cuModuleUnload) |unload| _ = unload(mod.?);
                return;
            }
            self.unary_fns[idx] = f;
        }
        var f_bin: ?CUfunction = null;
        if (get_fn(&f_bin, mod.?, "k_bin_f32") == 0) self.bin_fn = f_bin;
        var f_bs: ?CUfunction = null;
        if (get_fn(&f_bs, mod.?, "k_bin_scalar_f32") == 0) self.bin_scalar_fn = f_bs;
        var f_red: ?CUfunction = null;
        if (get_fn(&f_red, mod.?, "k_reduce_f32") == 0) self.reduce_fn = f_red;
        self.module = mod;
        self.has_unary = true;
    }

    pub fn deinit(self: *CudaContext) void {
        const rt = self.rt;
        _ = rt.cuCtxSetCurrent(self.ctx);
        _ = self.syncStream();
        // Cleanly detach & free any resident entries still owned by this context
        var to_free: std.ArrayListUnmanaged(ResidentEntry) = .empty;
        defer to_free.deinit(std.heap.c_allocator);
        lockResidency();
        var it = g_residency.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.owner == self) {
                const dense = kv.key_ptr.*;
                @constCast(&dense.header.flags).gpu_cached = false;
                @constCast(&dense.header.flags).gpu_dirty = false;
                to_free.append(std.heap.c_allocator, kv.value_ptr.*) catch {};
            }
        }
        for (to_free.items) |entry| {
            _ = entry;
        }
        // Remove all entries owned by `self`
        var keys_to_rm: std.ArrayListUnmanaged(*const DenseHeader) = .empty;
        defer keys_to_rm.deinit(std.heap.c_allocator);
        var it2 = g_residency.iterator();
        while (it2.next()) |kv| {
            if (kv.value_ptr.owner == self) {
                keys_to_rm.append(std.heap.c_allocator, kv.key_ptr.*) catch {};
            }
        }
        for (keys_to_rm.items) |k| _ = g_residency.remove(k);
        unlockResidency();
        for (to_free.items) |entry| _ = rt.cuMemFree(entry.dptr);

        self.vram_pool.deinit(rt);
        self.buf_a.deinit(rt);
        self.buf_b.deinit(rt);
        self.buf_out.deinit(rt);
        self.pin_a.deinit(rt);
        self.pin_b.deinit(rt);
        self.pin_out.deinit(rt);
        if (self.host_stage.len != 0) self.allocator.free(self.host_stage);
        if (self.module) |m| {
            if (rt.cuModuleUnload) |unload| _ = unload(m);
        }
        if (self.cublas) |h| {
            if (rt.cublasDestroy) |destroy| _ = destroy(h);
        }
        if (self.stream) |st| {
            if (rt.cuStreamDestroy) |sd| _ = sd(st);
        }
        if (rt.cuDevicePrimaryCtxRelease) |rel| _ = rel(self.dev);
        self.allocator.destroy(self);
    }

    fn ensurePinnedReady(self: *CudaContext, pin: *PinnedBuf, bytes: usize) bool {
        if (pin.in_flight) {
            if (!self.syncStream()) return false;
        }
        return pin.ensure(self.rt, bytes);
    }

    fn downloadResidentToHost(self: *CudaContext, dense: *const DenseHeader, dptr: CUdeviceptr, bytes: usize) void {
        const rt = self.rt;
        if (rt.cuCtxSetCurrent(self.ctx) != 0) return;
        const dst_ptr: [*]u8 = @constCast(dense.rawBytesConst() + heap_mod.dense_payload_offset);
        if (self.useAsyncPinned() and self.ensurePinnedReady(&self.pin_out, bytes)) {
            if (rt.cuMemcpyDtoHAsync.?(self.pin_out.ptr.?, dptr, bytes, self.stream) == 0 and
                self.syncStream())
            {
                @memcpy(dst_ptr[0..bytes], self.pin_out.ptr.?[0..bytes]);
                return;
            }
        }
        _ = self.syncStream();
        _ = rt.cuMemcpyDtoH(dst_ptr, dptr, bytes);
    }

    fn ensureResident(self: *CudaContext, dense: *const DenseHeader, pin: *PinnedBuf, bytes: usize) ?CUdeviceptr {
        if (dense.header.flags.gpu_cached) {
            lockResidency();
            const existing = g_residency.get(dense);
            unlockResidency();
            if (existing) |e| {
                if (e.owner == self and e.bytes >= bytes) return e.dptr;
            }
        }
        const alloc = self.vram_pool.alloc(self.rt, bytes) orelse return null;
        const src_ptr: [*]const u8 = dense.rawBytesConst() + heap_mod.dense_payload_offset;
        const ok = if (self.useAsyncPinned() and self.ensurePinnedReady(pin, bytes)) blk: {
            @memcpy(pin.ptr.?[0..bytes], src_ptr[0..bytes]);
            const launched = self.rt.cuMemcpyHtoDAsync.?(alloc.dptr, pin.ptr.?, bytes, self.stream) == 0;
            if (launched) pin.in_flight = true;
            break :blk launched;
        } else self.rt.cuMemcpyHtoD(alloc.dptr, src_ptr, bytes) == 0;
        if (!ok) {
            self.vram_pool.recycle(self.rt, alloc.dptr, alloc.cap);
            return null;
        }
        lockResidency();
        const put_ok = blk: {
            g_residency.put(std.heap.c_allocator, dense, .{
                .dptr = alloc.dptr,
                .cap = alloc.cap,
                .bytes = bytes,
                .owner = self,
            }) catch break :blk false;
            break :blk true;
        };
        unlockResidency();
        if (!put_ok) {
            self.vram_pool.recycle(self.rt, alloc.dptr, alloc.cap);
            return null;
        }
        @constCast(&dense.header.flags).gpu_cached = true;
        return alloc.dptr;
    }

    fn allocResidentOutput(self: *CudaContext, out: *DenseHeader, bytes: usize) ?CUdeviceptr {
        // Freshly allocated output header (or overwrite): drop any prior entry first
        if (out.header.flags.gpu_cached) cudaDropHook(out);
        const alloc = self.vram_pool.alloc(self.rt, bytes) orelse return null;
        lockResidency();
        const put_ok = blk: {
            g_residency.put(std.heap.c_allocator, out, .{
                .dptr = alloc.dptr,
                .cap = alloc.cap,
                .bytes = bytes,
                .owner = self,
            }) catch break :blk false;
            break :blk true;
        };
        unlockResidency();
        if (!put_ok) {
            self.vram_pool.recycle(self.rt, alloc.dptr, alloc.cap);
            return null;
        }
        out.header.flags.gpu_cached = true;
        out.header.flags.gpu_dirty = true;
        return alloc.dptr;
    }

    inline fn syncStream(self: *CudaContext) bool {
        const ok = if (self.stream) |st|
            (if (self.rt.cuStreamSynchronize) |sync| sync(st) == 0 else self.rt.cuCtxSynchronize() == 0)
        else
            self.rt.cuCtxSynchronize() == 0;
        if (ok) {
            self.pin_a.in_flight = false;
            self.pin_b.in_flight = false;
            self.pin_out.in_flight = false;
        }
        return ok;
    }

    inline fn vec4Grid(n: usize, block: u32) u32 {
        const items = (n >> 2) + @as(usize, @intFromBool((n & 3) != 0));
        return @intCast((items + block - 1) / block);
    }

    /// VRAM-resident unary `f32` op: inputs stay cached in VRAM, output remains `gpu_dirty` until CPU reads it.
    pub fn unaryF32Resident(
        self: *CudaContext,
        op: UnaryOp,
        a_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        n: usize,
    ) bool {
        if (!self.has_unary or n == 0 or n > std.math.maxInt(u32)) return false;
        const func = self.unary_fns[@intFromEnum(op)] orelse return false;
        const launch = self.rt.cuLaunchKernel orelse return false;
        if (self.rt.cuCtxSetCurrent(self.ctx) != 0) return false;

        const bytes = n * @sizeOf(f32);
        var d_a = self.ensureResident(a_dense, &self.pin_a, bytes) orelse return false;
        var d_o: CUdeviceptr = undefined;
        if (a_dense == out_dense) {
            d_o = d_a;
            out_dense.header.flags.gpu_dirty = true;
        } else {
            d_o = self.allocResidentOutput(out_dense, bytes) orelse return false;
        }

        var n_u32: u32 = @intCast(n);
        var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_o), @ptrCast(&n_u32) };
        const block: u32 = 256;
        const grid: u32 = vec4Grid(n, block);
        if (launch(func, grid, 1, 1, block, 1, 1, 0, self.stream, &params, null) != 0) return false;
        self.dispatches_unary += 1;
        return true;
    }

    /// VRAM-resident binary `f32` array-array op (`op`: 0=add, 1=sub, 2=mul, 3=div, 4=min, 5=max).
    pub fn binaryF32Resident(
        self: *CudaContext,
        op_code: c_int,
        a_dense: *const DenseHeader,
        b_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        n: usize,
    ) bool {
        const func = self.bin_fn orelse return false;
        const launch = self.rt.cuLaunchKernel orelse return false;
        if (n == 0 or n > std.math.maxInt(u32)) return false;
        if (self.rt.cuCtxSetCurrent(self.ctx) != 0) return false;

        const bytes = n * @sizeOf(f32);
        var d_a = self.ensureResident(a_dense, &self.pin_a, bytes) orelse return false;
        var d_b = self.ensureResident(b_dense, &self.pin_b, bytes) orelse return false;
        var d_o: CUdeviceptr = undefined;
        if (out_dense == a_dense) {
            d_o = d_a;
            out_dense.header.flags.gpu_dirty = true;
        } else if (out_dense == b_dense) {
            d_o = d_b;
            out_dense.header.flags.gpu_dirty = true;
        } else {
            d_o = self.allocResidentOutput(out_dense, bytes) orelse return false;
        }

        var n_u32: u32 = @intCast(n);
        var op_c: c_int = op_code;
        var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_b), @ptrCast(&d_o), @ptrCast(&n_u32), @ptrCast(&op_c) };
        const block: u32 = 256;
        const grid: u32 = vec4Grid(n, block);
        if (launch(func, grid, 1, 1, block, 1, 1, 0, self.stream, &params, null) != 0) return false;
        self.dispatches_unary += 1;
        return true;
    }

    /// VRAM-resident binary `f32` array-scalar op (`swap = true` for `scalar op array`).
    pub fn binaryScalarF32Resident(
        self: *CudaContext,
        op_code: c_int,
        a_dense: *const DenseHeader,
        scalar: f32,
        swap: bool,
        out_dense: *DenseHeader,
        n: usize,
    ) bool {
        const func = self.bin_scalar_fn orelse return false;
        const launch = self.rt.cuLaunchKernel orelse return false;
        if (n == 0 or n > std.math.maxInt(u32)) return false;
        if (self.rt.cuCtxSetCurrent(self.ctx) != 0) return false;

        const bytes = n * @sizeOf(f32);
        var d_a = self.ensureResident(a_dense, &self.pin_a, bytes) orelse return false;
        var d_o: CUdeviceptr = undefined;
        if (out_dense == a_dense) {
            d_o = d_a;
            out_dense.header.flags.gpu_dirty = true;
        } else {
            d_o = self.allocResidentOutput(out_dense, bytes) orelse return false;
        }

        var s_val: f32 = scalar;
        var n_u32: u32 = @intCast(n);
        var op_c: c_int = op_code;
        var sw_c: c_int = if (swap) 1 else 0;
        var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&s_val), @ptrCast(&d_o), @ptrCast(&n_u32), @ptrCast(&op_c), @ptrCast(&sw_c) };
        const block: u32 = 256;
        const grid: u32 = vec4Grid(n, block);
        if (launch(func, grid, 1, 1, block, 1, 1, 0, self.stream, &params, null) != 0) return false;
        self.dispatches_unary += 1;
        return true;
    }

    /// VRAM-resident `f32` reduction (`sum`/`min`/`max`): runs in GPU shared memory + warp shuffle and downloads <= 4 KB of partials.
    pub fn reduceF32Resident(self: *CudaContext, op: ReduceOp, a_dense: *const DenseHeader, n: usize) ?f32 {
        const func = self.reduce_fn orelse return null;
        const launch = self.rt.cuLaunchKernel orelse return null;
        if (n == 0 or n > std.math.maxInt(u32)) return null;
        if (self.rt.cuCtxSetCurrent(self.ctx) != 0) return null;

        const bytes = n * @sizeOf(f32);
        var d_a = self.ensureResident(a_dense, &self.pin_a, bytes) orelse return null;

        const block: u32 = 256;
        const grid: u32 = @max(@min(vec4Grid(n, block), 1024), 1);
        const part_bytes: usize = @as(usize, grid) * @sizeOf(f32);
        if (!self.buf_out.ensure(self.rt, part_bytes)) return null;
        var d_part: CUdeviceptr = self.buf_out.ptr;
        var n_u32: u32 = @intCast(n);
        var op_c: c_int = @intFromEnum(op);
        var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_part), @ptrCast(&n_u32), @ptrCast(&op_c) };

        if (launch(func, grid, 1, 1, block, 1, 1, 0, self.stream, &params, null) != 0) return null;
        var host_part: [1024]f32 = undefined;
        if (self.useAsyncPinned() and self.ensurePinnedReady(&self.pin_out, part_bytes)) {
            if (self.rt.cuMemcpyDtoHAsync.?(self.pin_out.ptr.?, d_part, part_bytes, self.stream) != 0) return null;
            if (!self.syncStream()) return null;
            @memcpy(std.mem.sliceAsBytes(host_part[0..grid]), self.pin_out.ptr.?[0..part_bytes]);
        } else {
            if (!self.syncStream()) return null;
            if (self.rt.cuMemcpyDtoH(&host_part, d_part, part_bytes) != 0) return null;
        }

        self.dispatches_unary += 1;
        return switch (op) {
            .sum => blk: {
                var total: f64 = 0.0;
                for (host_part[0..grid]) |p| total += @as(f64, p);
                break :blk @floatCast(total);
            },
            .min => blk: {
                var acc: f32 = host_part[0];
                for (host_part[1..grid]) |p| acc = @min(acc, p);
                break :blk acc;
            },
            .max => blk: {
                var acc: f32 = host_part[0];
                for (host_part[1..grid]) |p| acc = @max(acc, p);
                break :blk acc;
            },
        };
    }

    /// VRAM-resident 2D GEMM (`C[m x n] = op(A) * op(B)`): inputs stay cached in VRAM, output stays `gpu_dirty`.
    pub fn matmulResident(
        self: *CudaContext,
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
        const handle = self.cublas orelse return false;
        if (m == 0 or n == 0 or k == 0) return false;
        const max_ci: usize = std.math.maxInt(c_int);
        if (m > max_ci or n > max_ci or k > max_ci) return false;
        if (self.rt.cuCtxSetCurrent(self.ctx) != 0) return false;

        const a_rows = if (trans_a) k else m;
        const a_cols = if (trans_a) m else k;
        const b_rows = if (trans_b) n else k;
        const b_cols = if (trans_b) k else n;

        const a_bytes = a_rows * a_cols * @sizeOf(T);
        const b_bytes = b_rows * b_cols * @sizeOf(T);
        const c_bytes = m * n * @sizeOf(T);

        const d_a = self.ensureResident(a_dense, &self.pin_a, a_bytes) orelse return false;
        const d_b = self.ensureResident(b_dense, &self.pin_b, b_bytes) orelse return false;
        const d_c = self.allocResidentOutput(out_dense, c_bytes) orelse return false;

        const op_a = if (trans_a) CUBLAS_OP_T else CUBLAS_OP_N;
        const op_b = if (trans_b) CUBLAS_OP_T else CUBLAS_OP_N;
        const alpha: T = 1.0;
        const beta: T = 0.0;

        if (T == f32) {
            const sgemm = self.rt.cublasSgemm orelse return false;
            if (sgemm(
                handle,
                op_b,
                op_a,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha,
                d_b,
                @intCast(b_cols),
                d_a,
                @intCast(a_cols),
                &beta,
                d_c,
                @intCast(n),
            ) != 0) return false;
        } else {
            const dgemm = self.rt.cublasDgemm orelse return false;
            if (dgemm(
                handle,
                op_b,
                op_a,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha,
                d_b,
                @intCast(b_cols),
                d_a,
                @intCast(a_cols),
                &beta,
                d_c,
                @intCast(n),
            ) != 0) return false;
        }

        self.dispatches_matmul += 1;
        return true;
    }

    pub fn backendLabel(_: *const CudaContext) []const u8 {
        return "cuda";
    }

    pub fn deviceName(self: *const CudaContext) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    inline fn useAsyncPinned(self: *const CudaContext) bool {
        return self.stream != null and
            self.rt.cuMemAllocHost != null and
            self.rt.cuMemcpyHtoDAsync != null and
            self.rt.cuMemcpyDtoHAsync != null and
            self.rt.cuStreamSynchronize != null;
    }

    pub fn unaryF32NoCopy(
        self: *CudaContext,
        op: UnaryOp,
        a: []const f32,
        out: []f32,
        _: ?NoCopySpan,
        _: ?NoCopySpan,
    ) bool {
        if (!self.has_unary) return false;
        const n = a.len;
        if (n == 0 or n != out.len or n > std.math.maxInt(u32)) return false;
        const func = self.unary_fns[@intFromEnum(op)] orelse return false;
        const launch = self.rt.cuLaunchKernel orelse return false;

        const rt = self.rt;
        if (rt.cuCtxSetCurrent(self.ctx) != 0) return false;

        const bytes = n * @sizeOf(f32);
        if (!self.buf_a.ensure(rt, bytes)) return false;
        if (!self.buf_out.ensure(rt, bytes)) return false;

        const block: u32 = 256;
        const grid: u32 = vec4Grid(n, block);
        var d_a: CUdeviceptr = self.buf_a.ptr;
        var d_o: CUdeviceptr = self.buf_out.ptr;
        var n_u32: u32 = @intCast(n);
        var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_o), @ptrCast(&n_u32) };

        if (self.useAsyncPinned() and self.ensurePinnedReady(&self.pin_a, bytes) and self.ensurePinnedReady(&self.pin_out, bytes)) {
            @memcpy(self.pin_a.ptr.?[0..bytes], std.mem.sliceAsBytes(a));
            if (rt.cuMemcpyHtoDAsync.?(self.buf_a.ptr, self.pin_a.ptr.?, bytes, self.stream) != 0) return false;
            self.pin_a.in_flight = true;
            if (launch(func, grid, 1, 1, block, 1, 1, 0, self.stream, &params, null) != 0) return false;
            if (rt.cuMemcpyDtoHAsync.?(self.pin_out.ptr.?, self.buf_out.ptr, bytes, self.stream) != 0) return false;
            if (!self.syncStream()) return false;
            @memcpy(std.mem.sliceAsBytes(out), self.pin_out.ptr.?[0..bytes]);
        } else {
            _ = self.syncStream();
            if (rt.cuMemcpyHtoD(self.buf_a.ptr, a.ptr, bytes) != 0) return false;
            if (launch(func, grid, 1, 1, block, 1, 1, 0, null, &params, null) != 0) return false;
            if (rt.cuMemcpyDtoH(out.ptr, self.buf_out.ptr, bytes) != 0) return false;
        }

        self.dispatches_unary += 1;
        return true;
    }

    fn uploadMatrix(self: *CudaContext, comptime T: type, dst: *DeviceBuf, pin: *PinnedBuf, src: []const T, rows: usize, cols: usize, ld: usize) bool {
        const bytes = rows * cols * @sizeOf(T);
        if (!dst.ensure(self.rt, bytes)) return false;

        if (self.useAsyncPinned() and self.ensurePinnedReady(pin, bytes)) {
            if (ld == cols) {
                @memcpy(pin.ptr.?[0..bytes], std.mem.sliceAsBytes(src[0 .. rows * cols]));
            } else {
                const packed_dst: [*]T = @ptrCast(@alignCast(pin.ptr.?));
                for (0..rows) |r| {
                    @memcpy(packed_dst[r * cols .. (r + 1) * cols], src[r * ld .. r * ld + cols]);
                }
            }
            const ok = self.rt.cuMemcpyHtoDAsync.?(dst.ptr, pin.ptr.?, bytes, self.stream) == 0;
            if (ok) pin.in_flight = true;
            return ok;
        }

        if (ld == cols) {
            return self.rt.cuMemcpyHtoD(dst.ptr, src.ptr, bytes) == 0;
        }
        if (self.host_stage.len < bytes) {
            if (self.host_stage.len != 0) self.allocator.free(self.host_stage);
            self.host_stage = self.allocator.alloc(u8, bytes) catch return false;
        }
        const packed_dst: [*]T = @ptrCast(@alignCast(self.host_stage.ptr));
        for (0..rows) |r| {
            @memcpy(packed_dst[r * cols .. (r + 1) * cols], src[r * ld .. r * ld + cols]);
        }
        return self.rt.cuMemcpyHtoD(dst.ptr, self.host_stage.ptr, bytes) == 0;
    }

    /// Hardware-accelerated FP32 2D GEMM via cuBLAS (`C[m x n] = op(A) * op(B)` row-major).
    pub fn matmulF32NoCopy(
        self: *CudaContext,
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
        _: ?NoCopySpan,
        _: ?NoCopySpan,
        _: ?NoCopySpan,
    ) bool {
        return self.matmulTyped(f32, m, n, k, a, lda, trans_a, b, ldb, trans_b, out, ldc);
    }

    pub fn matmulF64(
        self: *CudaContext,
        m: usize,
        n: usize,
        k: usize,
        a: []const f64,
        lda: usize,
        trans_a: bool,
        b: []const f64,
        ldb: usize,
        trans_b: bool,
        out: []f64,
        ldc: usize,
    ) bool {
        return self.matmulTyped(f64, m, n, k, a, lda, trans_a, b, ldb, trans_b, out, ldc);
    }

    fn matmulTyped(
        self: *CudaContext,
        comptime T: type,
        m: usize,
        n: usize,
        k: usize,
        a: []const T,
        lda: usize,
        trans_a: bool,
        b: []const T,
        ldb: usize,
        trans_b: bool,
        out: []T,
        ldc: usize,
    ) bool {
        const handle = self.cublas orelse return false;
        if (m == 0 or n == 0 or k == 0) return false;
        const max_ci: usize = std.math.maxInt(c_int);
        if (m > max_ci or n > max_ci or k > max_ci) return false;

        const rt = self.rt;
        if (rt.cuCtxSetCurrent(self.ctx) != 0) return false;

        const a_rows = if (trans_a) k else m;
        const a_cols = if (trans_a) m else k;
        const b_rows = if (trans_b) n else k;
        const b_cols = if (trans_b) k else n;

        // Async pinned H2D overlaps CPU staging of B with PCIe DMA of A
        if (!self.uploadMatrix(T, &self.buf_a, &self.pin_a, a, a_rows, a_cols, lda)) return false;
        if (!self.uploadMatrix(T, &self.buf_b, &self.pin_b, b, b_rows, b_cols, ldb)) return false;
        const c_bytes = m * n * @sizeOf(T);
        if (!self.buf_out.ensure(rt, c_bytes)) return false;

        // Row-major C[m x n] = op(A)[m x k] * op(B)[k x n]
        // <=> Col-major C^T[n x m] = op(B)^T[n x k] * op(A)^T[k x m].
        const op_a = if (trans_a) CUBLAS_OP_T else CUBLAS_OP_N;
        const op_b = if (trans_b) CUBLAS_OP_T else CUBLAS_OP_N;
        const alpha: T = 1.0;
        const beta: T = 0.0;

        if (T == f32) {
            const sgemm = rt.cublasSgemm orelse return false;
            if (sgemm(
                handle,
                op_b,
                op_a,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha,
                self.buf_b.ptr,
                @intCast(b_cols),
                self.buf_a.ptr,
                @intCast(a_cols),
                &beta,
                self.buf_out.ptr,
                @intCast(n),
            ) != 0) return false;
        } else {
            const dgemm = rt.cublasDgemm orelse return false;
            if (dgemm(
                handle,
                op_b,
                op_a,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha,
                self.buf_b.ptr,
                @intCast(b_cols),
                self.buf_a.ptr,
                @intCast(a_cols),
                &beta,
                self.buf_out.ptr,
                @intCast(n),
            ) != 0) return false;
        }

        if (self.useAsyncPinned() and self.ensurePinnedReady(&self.pin_out, c_bytes)) {
            if (rt.cuMemcpyDtoHAsync.?(self.pin_out.ptr.?, self.buf_out.ptr, c_bytes, self.stream) != 0) return false;
            if (!self.syncStream()) return false;
            if (ldc == n) {
                @memcpy(std.mem.sliceAsBytes(out[0 .. m * n]), self.pin_out.ptr.?[0..c_bytes]);
            } else {
                const src_c: [*]const T = @ptrCast(@alignCast(self.pin_out.ptr.?));
                for (0..m) |r| {
                    @memcpy(out[r * ldc .. r * ldc + n], src_c[r * n .. (r + 1) * n]);
                }
            }
        } else if (ldc == n) {
            _ = self.syncStream();
            if (rt.cuMemcpyDtoH(out.ptr, self.buf_out.ptr, c_bytes) != 0) return false;
        } else {
            _ = self.syncStream();
            if (self.host_stage.len < c_bytes) {
                if (self.host_stage.len != 0) self.allocator.free(self.host_stage);
                self.host_stage = self.allocator.alloc(u8, c_bytes) catch return false;
            }
            if (rt.cuMemcpyDtoH(self.host_stage.ptr, self.buf_out.ptr, c_bytes) != 0) return false;
            const src_c: [*]const T = @ptrCast(@alignCast(self.host_stage.ptr));
            for (0..m) |r| {
                @memcpy(out[r * ldc .. r * ldc + n], src_c[r * n .. (r + 1) * n]);
            }
        }

        self.dispatches_matmul += 1;
        return true;
    }
};

test "cuda cc fp64 rate and vec4Grid helpers" {
    var ctx: CudaContext = undefined;
    ctx.matmul_min_ops = default_matmul_min_ops;

    // P100 (6.0), V100 (7.0), A100 (8.0), H100 (9.0), Blackwell (10.0) => full-rate FP64
    for ([_][2]u32{ .{ 6, 0 }, .{ 7, 0 }, .{ 8, 0 }, .{ 9, 0 }, .{ 10, 0 } }) |cc| {
        ctx.cc_major = cc[0];
        ctx.cc_minor = cc[1];
        try std.testing.expect(ctx.hasFullRateF64());
        try std.testing.expectEqual(default_matmul_min_ops, ctx.matmulMinOps(f64));
        try std.testing.expectEqual(default_matmul_min_ops, ctx.matmulMinOps(f32));
    }
    // T4 (7.5), RTX 30xx (8.6), L4 (8.9) => low-rate FP64 gets higher f64 threshold
    for ([_][2]u32{ .{ 7, 5 }, .{ 8, 6 }, .{ 8, 9 } }) |cc| {
        ctx.cc_major = cc[0];
        ctx.cc_minor = cc[1];
        try std.testing.expect(!ctx.hasFullRateF64());
        try std.testing.expectEqual(default_matmul_f64_low_rate_min_ops, ctx.matmulMinOps(f64));
        try std.testing.expectEqual(default_matmul_min_ops, ctx.matmulMinOps(f32));
    }

    try std.testing.expectEqual(@as(u32, 1), CudaContext.vec4Grid(1, 256));
    try std.testing.expectEqual(@as(u32, 1), CudaContext.vec4Grid(1024, 256));
    try std.testing.expectEqual(@as(u32, 2), CudaContext.vec4Grid(1025, 256));
    try std.testing.expectEqual(@as(u32, 9766), CudaContext.vec4Grid(10_000_000, 256));
}
