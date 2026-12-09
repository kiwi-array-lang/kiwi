const std = @import("std");
const builtin = @import("builtin");
const gpu_metal = @import("gpu_metal.zig");
const heap_mod = @import("heap.zig");
const fusion_mod = @import("fusion.zig");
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
const HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 23;
const HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 61;

pub const GpuApiKind = enum(u8) {
    cuda,
    rocm,
};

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
const HIPBLAS_OP_N: c_int = 111;
const HIPBLAS_OP_T: c_int = 112;
const HIPBLAS_GEMM_DEFAULT: c_int = 160;
const HIPBLAS_R_16F_V1: c_int = 150;
const HIPBLAS_R_32F_V1: c_int = 151;
const HIPBLAS_R_16B_V1: c_int = 168;
const HIPBLAS_COMPUTE_32F: c_int = 2;
const HIPBLAS_COMPUTE_32F_FAST_16F: c_int = 4;
const HIPBLAS_COMPUTE_32F_FAST_16BF: c_int = 5;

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
const HipSetDeviceFn = *const fn (c_int) callconv(.c) CUresult;
const CuMemAllocFn = *const fn (*CUdeviceptr, usize) callconv(.c) CUresult;
const CuMemFreeFn = *const fn (CUdeviceptr) callconv(.c) CUresult;
const CuMemAllocHostFn = *const fn (*?*anyopaque, usize) callconv(.c) CUresult;
const HipHostMallocFn = *const fn (*?*anyopaque, usize, u32) callconv(.c) CUresult;
const CuMemFreeHostFn = *const fn (*anyopaque) callconv(.c) CUresult;
const CuMemcpyHtoDFn = *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult;
const CuMemcpyDtoHFn = *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult;
const CuMemcpyDtoDFn = *const fn (CUdeviceptr, CUdeviceptr, usize) callconv(.c) CUresult;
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
const CublasGemmExFn = *const fn (
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const anyopaque,
    CUdeviceptr,
    c_int,
    c_int,
    CUdeviceptr,
    c_int,
    c_int,
    *const anyopaque,
    CUdeviceptr,
    c_int,
    c_int,
    c_int,
    c_int,
) callconv(.c) CublasStatus;
const CublasSgemmStridedBatchedFn = *const fn (
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    CUdeviceptr,
    c_int,
    c_longlong,
    CUdeviceptr,
    c_int,
    c_longlong,
    *const f32,
    CUdeviceptr,
    c_int,
    c_longlong,
    c_int,
) callconv(.c) CublasStatus;
const CublasDgemmStridedBatchedFn = *const fn (
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f64,
    CUdeviceptr,
    c_int,
    c_longlong,
    CUdeviceptr,
    c_int,
    c_longlong,
    *const f64,
    CUdeviceptr,
    c_int,
    c_longlong,
    c_int,
) callconv(.c) CublasStatus;
const CublasGemmStridedBatchedExFn = *const fn (
    CublasHandle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const anyopaque,
    CUdeviceptr,
    c_int,
    c_int,
    c_longlong,
    CUdeviceptr,
    c_int,
    c_int,
    c_longlong,
    *const anyopaque,
    CUdeviceptr,
    c_int,
    c_int,
    c_longlong,
    c_int,
    c_int,
    c_int,
) callconv(.c) CublasStatus;

const CUDA_R_32F: c_int = 0;
const CUDA_R_16F: c_int = 2;
const CUDA_R_16BF: c_int = 14;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_COMPUTE_32F_FAST_16F: c_int = 74;
const CUBLAS_COMPUTE_32F_FAST_16BF: c_int = 75;
const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

const NvrtcCreateProgramFn = *const fn (*?NvrtcProgram, [*:0]const u8, ?[*:0]const u8, c_int, ?[*]const [*:0]const u8, ?[*]const [*:0]const u8) callconv(.c) NvrtcResult;
const NvrtcDestroyProgramFn = *const fn (*?NvrtcProgram) callconv(.c) NvrtcResult;
const NvrtcCompileProgramFn = *const fn (NvrtcProgram, c_int, ?[*]const [*:0]const u8) callconv(.c) NvrtcResult;
const NvrtcGetPTXSizeFn = *const fn (NvrtcProgram, *usize) callconv(.c) NvrtcResult;
const NvrtcGetPTXFn = *const fn (NvrtcProgram, [*]u8) callconv(.c) NvrtcResult;

const CudaRuntime = struct {
    api: GpuApiKind = .cuda,
    attr_cc_major: c_int = CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    attr_cc_minor: c_int = CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    blas_op_n: c_int = CUBLAS_OP_N,
    blas_op_t: c_int = CUBLAS_OP_T,
    blas_r_32f: c_int = CUDA_R_32F,
    blas_r_16f: c_int = CUDA_R_16F,
    blas_r_16bf: c_int = CUDA_R_16BF,
    blas_compute_32f: c_int = CUBLAS_COMPUTE_32F,
    blas_compute_32f_fast_16f: c_int = CUBLAS_COMPUTE_32F_FAST_16F,
    blas_compute_32f_fast_16bf: c_int = CUBLAS_COMPUTE_32F_FAST_16BF,
    blas_gemm_algo: c_int = CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    blas_has_fast_math_ex: bool = true,

    cuInit: CuInitFn,
    cuDeviceGetCount: CuDeviceGetCountFn,
    cuDeviceGet: CuDeviceGetFn,
    cuDeviceGetName: CuDeviceGetNameFn,
    cuDeviceGetAttribute: ?CuDeviceGetAttributeFn,
    cuDevicePrimaryCtxRetain: ?CuDevicePrimaryCtxRetainFn,
    cuDevicePrimaryCtxRelease: ?CuDevicePrimaryCtxReleaseFn,
    cuCtxSetCurrent: ?CuCtxSetCurrentFn,
    cuCtxSynchronize: CuCtxSynchronizeFn,
    hipSetDevice: ?HipSetDeviceFn = null,
    cuMemAlloc: CuMemAllocFn,
    cuMemFree: CuMemFreeFn,
    cuMemAllocHost: ?CuMemAllocHostFn,
    hipHostMalloc: ?HipHostMallocFn = null,
    cuMemFreeHost: ?CuMemFreeHostFn,
    cuMemcpyHtoD: CuMemcpyHtoDFn,
    cuMemcpyDtoH: CuMemcpyDtoHFn,
    cuMemcpyDtoD: ?CuMemcpyDtoDFn = null,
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
    cublasGemmEx: ?CublasGemmExFn,
    cublasSgemmStridedBatched: ?CublasSgemmStridedBatchedFn = null,
    cublasDgemmStridedBatched: ?CublasDgemmStridedBatchedFn = null,
    cublasGemmStridedBatchedEx: ?CublasGemmStridedBatchedExFn = null,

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
    const backend_env = std.c.getenv("KIWI_GPU_BACKEND");
    const want_only_rocm = if (backend_env) |ev| blk: {
        const s = std.mem.span(ev);
        break :blk std.ascii.eqlIgnoreCase(s, "rocm") or std.ascii.eqlIgnoreCase(s, "hip");
    } else false;
    const want_only_cuda = if (backend_env) |ev|
        std.ascii.eqlIgnoreCase(std.mem.span(ev), "cuda")
    else
        false;

    if (!want_only_rocm and initNvidiaCudaDriver()) return true;
    if (!want_only_cuda and initAmdRocmDriver()) return true;
    return false;
}

fn initNvidiaCudaDriver() bool {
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
        .api = .cuda,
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
        .cuMemcpyDtoD = lookup(CuMemcpyDtoDFn, cuda_h, "cuMemcpyDtoD_v2") orelse lookup(CuMemcpyDtoDFn, cuda_h, "cuMemcpyDtoD"),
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
        .cublasGemmEx = if (cublas_h) |h| lookup(CublasGemmExFn, h, "cublasGemmEx") else null,
        .cublasSgemmStridedBatched = if (cublas_h) |h| lookup(CublasSgemmStridedBatchedFn, h, "cublasSgemmStridedBatched") else null,
        .cublasDgemmStridedBatched = if (cublas_h) |h| lookup(CublasDgemmStridedBatchedFn, h, "cublasDgemmStridedBatched") else null,
        .cublasGemmStridedBatchedEx = if (cublas_h) |h| lookup(CublasGemmStridedBatchedExFn, h, "cublasGemmStridedBatchedEx") else null,
        .nvrtcCreateProgram = if (nvrtc_h) |h| lookup(NvrtcCreateProgramFn, h, "nvrtcCreateProgram") else null,
        .nvrtcDestroyProgram = if (nvrtc_h) |h| lookup(NvrtcDestroyProgramFn, h, "nvrtcDestroyProgram") else null,
        .nvrtcCompileProgram = if (nvrtc_h) |h| lookup(NvrtcCompileProgramFn, h, "nvrtcCompileProgram") else null,
        .nvrtcGetPTXSize = if (nvrtc_h) |h| lookup(NvrtcGetPTXSizeFn, h, "nvrtcGetPTXSize") else null,
        .nvrtcGetPTX = if (nvrtc_h) |h| lookup(NvrtcGetPTXFn, h, "nvrtcGetPTX") else null,
    };
    return rt_cached.cublasSgemm != null or rt_cached.nvrtcCompileProgram != null;
}

fn initAmdRocmDriver() bool {
    const hip_h = dlopenFirst(&.{
        "libamdhip64.so.7",
        "/opt/rocm/lib/libamdhip64.so.7",
        "libamdhip64.so.6",
        "/opt/rocm/lib/libamdhip64.so.6",
        "libamdhip64.so.5",
        "/opt/rocm/lib/libamdhip64.so.5",
        "libamdhip64.so",
        "/opt/rocm/lib/libamdhip64.so",
    }) orelse std.c.dlopen(null, .{ .LAZY = true }) orelse return false;

    const hipInit = lookup(CuInitFn, hip_h, "hipInit") orelse return false;
    const hipGetDeviceCount = lookup(CuDeviceGetCountFn, hip_h, "hipGetDeviceCount") orelse return false;
    const hipDeviceGet = lookup(CuDeviceGetFn, hip_h, "hipDeviceGet") orelse return false;
    const hipDeviceGetName = lookup(CuDeviceGetNameFn, hip_h, "hipDeviceGetName") orelse return false;
    const hipCtxSynchronize = lookup(CuCtxSynchronizeFn, hip_h, "hipCtxSynchronize") orelse
        lookup(CuCtxSynchronizeFn, hip_h, "hipDeviceSynchronize") orelse return false;
    const hipMalloc = lookup(CuMemAllocFn, hip_h, "hipMalloc") orelse return false;
    const hipFree = lookup(CuMemFreeFn, hip_h, "hipFree") orelse return false;
    const hipMemcpyHtoD = lookup(CuMemcpyHtoDFn, hip_h, "hipMemcpyHtoD") orelse return false;
    const hipMemcpyDtoH = lookup(CuMemcpyDtoHFn, hip_h, "hipMemcpyDtoH") orelse return false;

    const hipPrimaryRetain = lookup(CuDevicePrimaryCtxRetainFn, hip_h, "hipDevicePrimaryCtxRetain");
    const hipCtxSetCurrent = lookup(CuCtxSetCurrentFn, hip_h, "hipCtxSetCurrent");
    const hipSetDevice = lookup(HipSetDeviceFn, hip_h, "hipSetDevice");
    if ((hipPrimaryRetain == null or hipCtxSetCurrent == null) and hipSetDevice == null) return false;

    if (hipInit(0) != 0) return false;
    var count: c_int = 0;
    if (hipGetDeviceCount(&count) != 0 or count <= 0) return false;

    const hipblas_v3 = dlopenFirst(&.{
        "libhipblas.so.3",
        "/opt/rocm/lib/libhipblas.so.3",
    });
    const hipblas_h = hipblas_v3 orelse dlopenFirst(&.{
        "libhipblas.so.2",
        "/opt/rocm/lib/libhipblas.so.2",
        "libhipblas.so.1",
        "/opt/rocm/lib/libhipblas.so.1",
        "libhipblas.so",
        "/opt/rocm/lib/libhipblas.so",
    }) orelse std.c.dlopen(null, .{ .LAZY = true });

    const hiprtc_h = dlopenFirst(&.{
        "libhiprtc.so.7",
        "/opt/rocm/lib/libhiprtc.so.7",
        "libhiprtc.so.6",
        "/opt/rocm/lib/libhiprtc.so.6",
        "libhiprtc.so.5",
        "/opt/rocm/lib/libhiprtc.so.5",
        "libhiprtc.so",
        "/opt/rocm/lib/libhiprtc.so",
    }) orelse std.c.dlopen(null, .{ .LAZY = true });

    // ROCm 6.x exports hipblasGemmEx_v2 (hipDataType + hipblasComputeType_t);
    // ROCm 7.x (libhipblas.so.3, also exports hipblasGemmEx_64) promotes hipblasGemmEx itself to the v2 ABI;
    // older ROCm 5.x/early 6.x only has v1 hipblasGemmEx (hipblasDatatype_t).
    const gemm_ex_v2 = if (hipblas_h) |h| lookup(CublasGemmExFn, h, "hipblasGemmEx_v2") else null;
    const has_gemm_ex_64 = if (hipblas_h) |h| lookup(*const anyopaque, h, "hipblasGemmEx_64") != null else false;
    const gemm_ex_v1_or_v3 = if (gemm_ex_v2 == null and hipblas_h != null) lookup(CublasGemmExFn, hipblas_h.?, "hipblasGemmEx") else null;
    const use_v2_ex = (gemm_ex_v2 != null) or ((hipblas_v3 != null or has_gemm_ex_64) and gemm_ex_v1_or_v3 != null);
    const gemm_sb_ex = if (hipblas_h) |h|
        (lookup(CublasGemmStridedBatchedExFn, h, "hipblasGemmStridedBatchedEx_v2") orelse lookup(CublasGemmStridedBatchedExFn, h, "hipblasGemmStridedBatchedEx"))
    else
        null;

    rt_cached = .{
        .api = .rocm,
        .attr_cc_major = HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        .attr_cc_minor = HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        .blas_op_n = HIPBLAS_OP_N,
        .blas_op_t = HIPBLAS_OP_T,
        .blas_r_32f = if (use_v2_ex) CUDA_R_32F else HIPBLAS_R_32F_V1,
        .blas_r_16f = if (use_v2_ex) CUDA_R_16F else HIPBLAS_R_16F_V1,
        .blas_r_16bf = if (use_v2_ex) CUDA_R_16BF else HIPBLAS_R_16B_V1,
        .blas_compute_32f = if (use_v2_ex) HIPBLAS_COMPUTE_32F else HIPBLAS_R_32F_V1,
        .blas_compute_32f_fast_16f = HIPBLAS_COMPUTE_32F_FAST_16F,
        .blas_compute_32f_fast_16bf = HIPBLAS_COMPUTE_32F_FAST_16BF,
        .blas_gemm_algo = HIPBLAS_GEMM_DEFAULT,
        .blas_has_fast_math_ex = use_v2_ex,

        .cuInit = hipInit,
        .cuDeviceGetCount = hipGetDeviceCount,
        .cuDeviceGet = hipDeviceGet,
        .cuDeviceGetName = hipDeviceGetName,
        .cuDeviceGetAttribute = lookup(CuDeviceGetAttributeFn, hip_h, "hipDeviceGetAttribute"),
        .cuDevicePrimaryCtxRetain = hipPrimaryRetain,
        .cuDevicePrimaryCtxRelease = lookup(CuDevicePrimaryCtxReleaseFn, hip_h, "hipDevicePrimaryCtxRelease"),
        .cuCtxSetCurrent = hipCtxSetCurrent,
        .cuCtxSynchronize = hipCtxSynchronize,
        .hipSetDevice = hipSetDevice,
        .cuMemAlloc = hipMalloc,
        .cuMemFree = hipFree,
        .cuMemAllocHost = lookup(CuMemAllocHostFn, hip_h, "hipMemAllocHost"),
        .hipHostMalloc = lookup(HipHostMallocFn, hip_h, "hipHostMalloc"),
        .cuMemFreeHost = lookup(CuMemFreeHostFn, hip_h, "hipHostFree"),
        .cuMemcpyHtoD = hipMemcpyHtoD,
        .cuMemcpyDtoH = hipMemcpyDtoH,
        .cuMemcpyDtoD = lookup(CuMemcpyDtoDFn, hip_h, "hipMemcpyDtoD"),
        .cuMemcpyHtoDAsync = lookup(CuMemcpyHtoDAsyncFn, hip_h, "hipMemcpyHtoDAsync"),
        .cuMemcpyDtoHAsync = lookup(CuMemcpyDtoHAsyncFn, hip_h, "hipMemcpyDtoHAsync"),
        .cuStreamCreate = lookup(CuStreamCreateFn, hip_h, "hipStreamCreateWithFlags"),
        .cuStreamDestroy = lookup(CuStreamDestroyFn, hip_h, "hipStreamDestroy"),
        .cuStreamSynchronize = lookup(CuStreamSynchronizeFn, hip_h, "hipStreamSynchronize"),
        .cuModuleLoadData = lookup(CuModuleLoadDataFn, hip_h, "hipModuleLoadData"),
        .cuModuleUnload = lookup(CuModuleUnloadFn, hip_h, "hipModuleUnload"),
        .cuModuleGetFunction = lookup(CuModuleGetFunctionFn, hip_h, "hipModuleGetFunction"),
        .cuLaunchKernel = lookup(CuLaunchKernelFn, hip_h, "hipModuleLaunchKernel"),

        .cublasCreate = if (hipblas_h) |h| lookup(CublasCreateFn, h, "hipblasCreate") else null,
        .cublasDestroy = if (hipblas_h) |h| lookup(CublasDestroyFn, h, "hipblasDestroy") else null,
        .cublasSetStream = if (hipblas_h) |h| lookup(CublasSetStreamFn, h, "hipblasSetStream") else null,
        .cublasSetMathMode = null,
        .cublasSgemm = if (hipblas_h) |h| lookup(CublasSgemmFn, h, "hipblasSgemm") else null,
        .cublasDgemm = if (hipblas_h) |h| lookup(CublasDgemmFn, h, "hipblasDgemm") else null,
        .cublasGemmEx = gemm_ex_v2 orelse gemm_ex_v1_or_v3,
        .cublasSgemmStridedBatched = if (hipblas_h) |h| lookup(CublasSgemmStridedBatchedFn, h, "hipblasSgemmStridedBatched") else null,
        .cublasDgemmStridedBatched = if (hipblas_h) |h| lookup(CublasDgemmStridedBatchedFn, h, "hipblasDgemmStridedBatched") else null,
        .cublasGemmStridedBatchedEx = gemm_sb_ex,

        .nvrtcCreateProgram = if (hiprtc_h) |h| lookup(NvrtcCreateProgramFn, h, "hiprtcCreateProgram") else null,
        .nvrtcDestroyProgram = if (hiprtc_h) |h| lookup(NvrtcDestroyProgramFn, h, "hiprtcDestroyProgram") else null,
        .nvrtcCompileProgram = if (hiprtc_h) |h| lookup(NvrtcCompileProgramFn, h, "hiprtcCompileProgram") else null,
        .nvrtcGetPTXSize = if (hiprtc_h) |h| lookup(NvrtcGetPTXSizeFn, h, "hiprtcGetCodeSize") else null,
        .nvrtcGetPTX = if (hiprtc_h) |h| lookup(NvrtcGetPTXFn, h, "hiprtcGetCode") else null,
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
    \\#ifdef __HIP_PLATFORM_AMD__
    \\    for (unsigned int s = 128; s > 0; s >>= 1) {
    \\        if (tid < s) smem[tid] = reduce_comb(smem[tid], smem[tid + s], op);
    \\        __syncthreads();
    \\    }
    \\    if (tid == 0) partials[blockIdx.x] = smem[0];
    \\#else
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
    \\#endif
    \\}
    \\__device__ __forceinline__ float load_any_cf(const unsigned char* base, int dt, unsigned int idx) {
    \\    if (dt == 0) return reinterpret_cast<const float*>(base)[idx];
    \\    unsigned short h = reinterpret_cast<const unsigned short*>(base)[idx];
    \\    if (dt == 2) return __int_as_float((int)((unsigned int)h << 16));
    \\    unsigned int s = (unsigned int)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x03ffu, u;
    \\    if (e == 0u) { if (m == 0u) u = s; else { e = 1u; while ((m & 0x0400u) == 0u) { m <<= 1; --e; } m &= 0x03ffu; u = s | ((e + 112u) << 23) | (m << 13); } }
    \\    else if (e == 31u) { u = s | 0x7f800000u | (m << 13) | (m ? 0x00400000u : 0u); }
    \\    else { u = s | ((e + 112u) << 23) | (m << 13); }
    \\    return __int_as_float((int)u);
    \\}
    \\__global__ void k_reduce_rows_small_f32(const unsigned char* a, float* out, unsigned int rows, unsigned int cols, int op_raw) {
    \\    unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (r >= rows) return;
    \\    int dt = (op_raw >> 8) & 3;
    \\    int op = op_raw & 0xff;
    \\    unsigned int roff = r * cols;
    \\    float acc = (op == 0) ? 0.0f : load_any_cf(a, dt, roff);
    \\    unsigned int c0 = (op == 0) ? 0u : 1u;
    \\    for (unsigned int c = c0; c < cols; ++c) acc = reduce_comb(acc, load_any_cf(a, dt, roff + c), op);
    \\    out[r] = acc;
    \\}
    \\__global__ void k_reduce_rows_wide_f32(const unsigned char* a, float* out, unsigned int cols, int op_raw) {
    \\    __shared__ float smem[256];
    \\    unsigned int tid = threadIdx.x;
    \\    unsigned int r = blockIdx.x;
    \\    int dt = (op_raw >> 8) & 3;
    \\    int op = op_raw & 0xff;
    \\    unsigned int roff = r * cols;
    \\    float acc = (op == 0) ? 0.0f : ((op == 1) ? __int_as_float(0x7f800000) : __int_as_float(0xff800000));
    \\    for (unsigned int c = tid; c < cols; c += 256u) acc = reduce_comb(acc, load_any_cf(a, dt, roff + c), op);
    \\    smem[tid] = acc;
    \\    __syncthreads();
    \\#ifdef __HIP_PLATFORM_AMD__
    \\    for (unsigned int s = 128; s > 0; s >>= 1) {
    \\        if (tid < s) smem[tid] = reduce_comb(smem[tid], smem[tid + s], op);
    \\        __syncthreads();
    \\    }
    \\    if (tid == 0) out[r] = smem[0];
    \\#else
    \\    for (unsigned int s = 128; s >= 32; s >>= 1) {
    \\        if (tid < s) smem[tid] = reduce_comb(smem[tid], smem[tid + s], op);
    \\        __syncthreads();
    \\    }
    \\    if (tid < 32) {
    \\        float v = smem[tid];
    \\        for (int off = 16; off > 0; off >>= 1) v = reduce_comb(v, __shfl_down_sync(0xffffffffu, v, off), op);
    \\        if (tid == 0) out[r] = v;
    \\    }
    \\#endif
    \\}
    \\__device__ __forceinline__ bool arg_better(float v, unsigned int idx, float best, unsigned int best_idx, int desc) {
    \\    if (best_idx == 0xffffffffu) return true;
    \\    if (desc) return ((best != best && v == v) || (v > best) || (v == best && idx < best_idx));
    \\    return ((best == best && v != v) || (v < best) || (v == best && idx < best_idx));
    \\}
    \\__global__ void k_argmax_rows_small_f32(const unsigned char* a, int* out, unsigned int rows, unsigned int cols, int desc_raw) {
    \\    unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (r >= rows) return;
    \\    int dt = (desc_raw >> 8) & 3;
    \\    int desc = desc_raw & 0xff;
    \\    unsigned int roff = r * cols;
    \\    float best = load_any_cf(a, dt, roff);
    \\    unsigned int best_idx = 0u;
    \\    for (unsigned int c = 1u; c < cols; ++c) {
    \\        float v = load_any_cf(a, dt, roff + c);
    \\        if (arg_better(v, c, best, best_idx, desc)) { best = v; best_idx = c; }
    \\    }
    \\    out[r] = (int)best_idx;
    \\}
    \\__global__ void k_argmax_rows_wide_f32(const unsigned char* a, int* out, unsigned int cols, int desc_raw) {
    \\    __shared__ float s_val[256];
    \\    __shared__ unsigned int s_idx[256];
    \\    unsigned int tid = threadIdx.x;
    \\    unsigned int r = blockIdx.x;
    \\    int dt = (desc_raw >> 8) & 3;
    \\    int desc = desc_raw & 0xff;
    \\    unsigned int roff = r * cols;
    \\    float best = desc ? __int_as_float(0xff800000) : __int_as_float(0x7f800000);
    \\    unsigned int best_idx = 0xffffffffu;
    \\    for (unsigned int c = tid; c < cols; c += 256u) {
    \\        float v = load_any_cf(a, dt, roff + c);
    \\        if (arg_better(v, c, best, best_idx, desc)) { best = v; best_idx = c; }
    \\    }
    \\    s_val[tid] = best;
    \\    s_idx[tid] = best_idx;
    \\    __syncthreads();
    \\    for (unsigned int s = 128; s > 0; s >>= 1) {
    \\        if (tid < s) {
    \\            unsigned int oi = s_idx[tid + s];
    \\            if (oi != 0xffffffffu && arg_better(s_val[tid + s], oi, s_val[tid], s_idx[tid], desc)) {
    \\                s_val[tid] = s_val[tid + s];
    \\                s_idx[tid] = oi;
    \\            }
    \\        }
    \\        __syncthreads();
    \\    }
    \\    if (tid == 0) out[r] = (int)(s_idx[0] == 0xffffffffu ? 0u : s_idx[0]);
    \\}
    \\__global__ void k_broadcast2d_f32(const unsigned char* a, const unsigned char* v, float* o, unsigned int n, unsigned int cols, int op_raw, int by_row, int swap) {
    \\    unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    \\    if (base >= n) return;
    \\    int adt = (op_raw >> 8) & 3;
    \\    int vdt = (op_raw >> 10) & 3;
    \\    int op = op_raw & 0xff;
    \\    for (unsigned int i = base; i < n && i < base + 4u; ++i) {
    \\        float ae = load_any_cf(a, adt, i);
    \\        float ve = load_any_cf(v, vdt, by_row ? (i % cols) : (i / cols));
    \\        o[i] = swap ? apply_bin(ve, ae, op) : apply_bin(ae, ve, op);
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
        if (rt.cuMemAllocHost == null and rt.hipHostMalloc == null) return false;
        self.deinit(rt);
        const alloc_bytes = @max(bytes, 4096);
        var raw: ?*anyopaque = null;
        const rc = if (rt.cuMemAllocHost) |alloc_fn|
            alloc_fn(&raw, alloc_bytes)
        else
            rt.hipHostMalloc.?(&raw, alloc_bytes, 0);
        if (rc != 0 or raw == null) return false;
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

const FusedCudaKey = struct {
    hash: u64 = 0,
    scalar_mask: u8 = 0,
    bcast_axis0_mask: u8 = 0,
    dtype_bits: u16 = 0,
};

const FusedCudaEntry = struct {
    key: FusedCudaKey = .{},
    mod: ?CUmodule = null,
    func: ?CUfunction = null,
};

const FusedConsts = extern struct {
    v: [fusion_mod.max_nodes + fusion_mod.max_inputs]f32 = @splat(0.0),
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

/// Fast read-only scalar peek from VRAM (`M[i;j]` / `v[i]`): downloads only `dst.len` bytes
/// after syncing the GPU stream, keeping `gpu_dirty = true` so the matrix stays resident in VRAM.
fn cudaPeekHook(dense: *const DenseHeader, byte_offset: usize, dst: []u8) bool {
    lockResidency();
    const entry_opt = g_residency.get(dense);
    unlockResidency();
    const entry = entry_opt orelse return false;
    if (byte_offset + dst.len > entry.bytes) return false;
    if (!entry.owner.makeCurrent()) return false;
    if (!entry.owner.syncStream()) return false;
    return entry.owner.rt.cuMemcpyDtoH(dst.ptr, entry.dptr + @as(u64, @intCast(byte_offset)), dst.len) == 0;
}

fn cudaDropHook(dense: *const DenseHeader) void {
    lockResidency();
    const removed = g_residency.fetchRemove(dense);
    unlockResidency();
    @constCast(&dense.header.flags).gpu_cached = false;
    @constCast(&dense.header.flags).gpu_dirty = false;
    if (removed) |kv| {
        const e = kv.value;
        _ = e.owner.makeCurrent();
        e.owner.vram_pool.recycle(e.owner.rt, e.dptr, e.cap);
    }
}

pub const DLPackResidentInfo = struct {
    dptr: u64,
    dl_device_type: c_int, // 2 = kDLCUDA, 10 = kDLROCM
};

/// Synchronizes the owning stream and returns the raw VRAM device pointer for zero-copy DLPack export.
pub fn exportResidentDevicePtr(dense: *const DenseHeader) ?DLPackResidentInfo {
    if (comptime !is_cuda_host) return null;
    if (!dense.header.flags.gpu_cached) return null;
    lockResidency();
    const entry_opt = g_residency.get(dense);
    unlockResidency();
    const entry = entry_opt orelse return null;
    if (!entry.owner.makeCurrent()) return null;
    if (!entry.owner.syncStream()) return null;
    return .{
        .dptr = @intCast(entry.dptr),
        .dl_device_type = if (entry.owner.rt.api == .rocm) 10 else 2,
    };
}

/// Copies an external DLPack CUDA/ROCm VRAM buffer directly into a VRAM-resident `DenseHeader` (DtoD).
pub fn importFromDevicePtr(
    self: *CudaContext,
    out_dense: *DenseHeader,
    src_dptr: u64,
    bytes: usize,
    is_rocm_src: bool,
) bool {
    if (comptime !is_cuda_host) return false;
    if ((self.rt.api == .rocm) != is_rocm_src) return false;
    if (!self.makeCurrent()) return false;
    _ = self.syncStream();
    if (bytes == 0) return true;
    if (self.rt.cuMemcpyDtoD) |dtod| {
        const dst_dptr = self.allocResidentOutput(out_dense, bytes) orelse return false;
        if (dtod(dst_dptr, @intCast(src_dptr), bytes) == 0) return true;
        cudaDropHook(out_dense);
    }
    const host_dst = out_dense.rawBytes() + heap_mod.dense_payload_offset;
    return self.rt.cuMemcpyDtoH(host_dst, @intCast(src_dptr), bytes) == 0;
}

pub const CudaContext = struct {
    allocator: std.mem.Allocator,
    rt: *const CudaRuntime,
    dev: CUdevice,
    ctx: ?CUcontext,
    stream: ?*anyopaque = null,
    cublas: ?CublasHandle = null,
    module: ?CUmodule = null,
    unary_fns: [6]?CUfunction = .{ null, null, null, null, null, null },
    bin_fn: ?CUfunction = null,
    bin_scalar_fn: ?CUfunction = null,
    reduce_fn: ?CUfunction = null,
    reduce_rows_small_fn: ?CUfunction = null,
    reduce_rows_wide_fn: ?CUfunction = null,
    argmax_rows_small_fn: ?CUfunction = null,
    argmax_rows_wide_fn: ?CUfunction = null,
    broadcast2d_fn: ?CUfunction = null,
    has_unary: bool = false,
    fused_cache: [32]FusedCudaEntry = @splat(.{}),
    fused_next_slot: usize = 0,

    buf_a: DeviceBuf = .{},
    buf_b: DeviceBuf = .{},
    buf_out: DeviceBuf = .{},
    pin_ring: [4]PinnedBuf = @splat(.{}),
    pin_cursor: u2 = 0,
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

    inline fn makeCurrent(self: *const CudaContext) bool {
        if (self.ctx) |ctx| {
            if (self.rt.cuCtxSetCurrent) |set_ctx| return set_ctx(ctx) == 0;
        }
        if (self.rt.hipSetDevice) |set_dev| return set_dev(self.dev) == 0;
        return false;
    }

    /// Datacenter GPUs with full-rate (1:2 or 1:1) FP64:
    /// - NVIDIA: P100 (6.0), V100 (7.0), A100 (8.0), H100/H200 (9.0), Blackwell (10.0+).
    /// - AMD ROCm: CDNA family (cc_major == 9: MI100/MI200/MI300/MI325/MI350); RDNA (cc_major >= 10) is low-rate FP64.
    pub fn hasFullRateF64(self: *const CudaContext) bool {
        if (self.rt.api == .rocm) {
            return self.cc_major == 9;
        }
        return (self.cc_major == 6 and self.cc_minor == 0) or
            (self.cc_major == 7 and self.cc_minor == 0) or
            (self.cc_major == 8 and self.cc_minor == 0) or
            (self.cc_major >= 9 and self.cc_minor == 0);
    }

    pub fn supportsBf16Gemm(self: *const CudaContext) bool {
        if (self.cc_major == 0) return true;
        if (self.rt.api == .rocm) {
            // CDNA (gfx908+ MI100/200/300/325/350) and RDNA3/4 (gfx11+/12+) have native BF16 matrix units.
            return self.cc_major == 9 or self.cc_major >= 11;
        }
        return self.cc_major >= 8;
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
        if (rt.cuDevicePrimaryCtxRetain != null and rt.cuCtxSetCurrent != null) {
            if (rt.cuDevicePrimaryCtxRetain.?(&ctx, dev) == 0 and ctx != null) {
                if (rt.cuCtxSetCurrent.?(ctx) != 0) {
                    if (rt.cuDevicePrimaryCtxRelease) |rel| _ = rel(dev);
                    ctx = null;
                }
            } else {
                ctx = null;
            }
        }
        if (ctx == null) {
            const set_dev = rt.hipSetDevice orelse return null;
            if (set_dev(dev) != 0) return null;
        }

        const self = allocator.create(CudaContext) catch {
            if (ctx != null) {
                if (rt.cuDevicePrimaryCtxRelease) |rel| _ = rel(dev);
            }
            return null;
        };
        self.* = .{
            .allocator = allocator,
            .rt = rt,
            .dev = dev,
            .ctx = ctx,
        };

        @memset(&self.name_buf, 0);
        if (rt.cuDeviceGetName(&self.name_buf, @intCast(self.name_buf.len - 1), dev) == 0) {
            self.name_len = std.mem.indexOfScalar(u8, &self.name_buf, 0) orelse 0;
        }
        if (rt.cuDeviceGetAttribute) |get_attr| {
            var maj: c_int = 0;
            var min: c_int = 0;
            if (get_attr(&maj, rt.attr_cc_major, dev) == 0 and
                get_attr(&min, rt.attr_cc_minor, dev) == 0 and
                maj > 0 and min >= 0)
            {
                self.cc_major = @intCast(maj);
                self.cc_minor = @intCast(min);
            }
        }

        if (rt.cuStreamCreate) |sc| {
            var st: ?*anyopaque = null;
            if (sc(&st, 1) == 0) self.stream = st; // CU_STREAM_NON_BLOCKING / hipStreamNonBlocking = 1
        }

        if (rt.cublasCreate) |create| {
            var handle: ?CublasHandle = null;
            if (create(&handle) == 0) {
                self.cublas = handle;
                if (self.stream != null) {
                    if (rt.cublasSetStream) |set_st| _ = set_st(handle.?, self.stream);
                }
                if (rt.api == .cuda and self.cc_major >= 8 and envTruthy("KIWI_CUDA_TF32")) {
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
        heap_mod.gpu_sync_fn = &cudaSyncHook;
        heap_mod.gpu_drop_fn = &cudaDropHook;
        heap_mod.gpu_peek_fn = &cudaPeekHook;
        return self;
    }

    fn compileRtcToBlob(self: *CudaContext, src: [*:0]const u8, filename: [*:0]const u8) ?[]u8 {
        const rt = self.rt;
        const create_prog = rt.nvrtcCreateProgram orelse return null;
        const destroy_prog = rt.nvrtcDestroyProgram orelse return null;
        const compile_prog = rt.nvrtcCompileProgram orelse return null;
        const get_code_size = rt.nvrtcGetPTXSize orelse return null;
        const get_code = rt.nvrtcGetPTX orelse return null;

        var prog: ?NvrtcProgram = null;
        if (create_prog(&prog, src, filename, 0, null, null) != 0 or prog == null) return null;
        defer if (prog != null) {
            _ = destroy_prog(&prog);
        };

        var compiled = false;
        if (rt.api == .cuda) {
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
                    if (create_prog(&prog, src, filename, 0, null, null) != 0 or prog == null) return null;
                }
            }
        } else if (std.c.getenv("KIWI_ROCM_ARCH")) |arch_ev| {
            // On ROCm, hipRTC auto-detects the active GPU ISA (findIsa) when passed 0 options.
            // Only pass --offload-arch if the user explicitly overrides KIWI_ROCM_ARCH (e.g. gfx942).
            const arch_str = std.mem.span(arch_ev);
            var arch_buf: [64]u8 = undefined;
            if (std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--offload-arch={s}", .{arch_str})) |arch_slice| {
                arch_buf[arch_slice.len] = 0;
                const arch_z: [*:0]const u8 = @ptrCast(&arch_buf);
                var opts = [_][*:0]const u8{arch_z};
                if (compile_prog(prog.?, 1, &opts) == 0) compiled = true;
            } else |_| {}
            if (!compiled) {
                _ = destroy_prog(&prog);
                prog = null;
                if (create_prog(&prog, src, filename, 0, null, null) != 0 or prog == null) return null;
            }
        }
        if (!compiled) {
            if (compile_prog(prog.?, 0, null) != 0) return null;
        }

        var code_size: usize = 0;
        if (get_code_size(prog.?, &code_size) != 0 or code_size == 0) return null;
        const blob = self.allocator.alloc(u8, code_size + 1) catch return null;
        if (get_code(prog.?, blob.ptr) != 0) {
            self.allocator.free(blob);
            return null;
        }
        blob[code_size] = 0;
        return blob;
    }

    fn initUnaryKernels(self: *CudaContext) void {
        const rt = self.rt;
        const load_mod = rt.cuModuleLoadData orelse return;
        const get_fn = rt.cuModuleGetFunction orelse return;
        if (rt.cuLaunchKernel == null) return;

        const blob = self.compileRtcToBlob(cuda_unary_src, if (rt.api == .rocm) "kiwi_unary.hip" else "kiwi_unary.cu") orelse return;
        defer self.allocator.free(blob);

        var mod: ?CUmodule = null;
        if (load_mod(&mod, blob.ptr) != 0 or mod == null) return;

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
        var f_rrs: ?CUfunction = null;
        if (get_fn(&f_rrs, mod.?, "k_reduce_rows_small_f32") == 0) self.reduce_rows_small_fn = f_rrs;
        var f_rrw: ?CUfunction = null;
        if (get_fn(&f_rrw, mod.?, "k_reduce_rows_wide_f32") == 0) self.reduce_rows_wide_fn = f_rrw;
        var f_ars: ?CUfunction = null;
        if (get_fn(&f_ars, mod.?, "k_argmax_rows_small_f32") == 0) self.argmax_rows_small_fn = f_ars;
        var f_arw: ?CUfunction = null;
        if (get_fn(&f_arw, mod.?, "k_argmax_rows_wide_f32") == 0) self.argmax_rows_wide_fn = f_arw;
        var f_b2d: ?CUfunction = null;
        if (get_fn(&f_b2d, mod.?, "k_broadcast2d_f32") == 0) self.broadcast2d_fn = f_b2d;
        self.module = mod;
        self.has_unary = true;
    }

    pub fn deinit(self: *CudaContext) void {
        const rt = self.rt;
        _ = self.makeCurrent();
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
        for (&self.pin_ring) |*p| p.deinit(rt);
        self.pin_out.deinit(rt);
        if (self.host_stage.len != 0) self.allocator.free(self.host_stage);
        if (self.module) |m| {
            if (rt.cuModuleUnload) |unload| _ = unload(m);
        }
        for (&self.fused_cache) |*entry| {
            if (entry.mod) |m| {
                if (rt.cuModuleUnload) |unload| _ = unload(m);
            }
            entry.* = .{};
        }
        if (self.cublas) |h| {
            if (rt.cublasDestroy) |destroy| _ = destroy(h);
        }
        if (self.stream) |st| {
            if (rt.cuStreamDestroy) |sd| _ = sd(st);
        }
        if (self.ctx != null) {
            if (rt.cuDevicePrimaryCtxRelease) |rel| _ = rel(self.dev);
        }
        self.allocator.destroy(self);
    }

    inline fn nextPinned(self: *CudaContext) *PinnedBuf {
        const slot = &self.pin_ring[self.pin_cursor];
        self.pin_cursor +%= 1;
        return slot;
    }

    fn ensurePinnedReady(self: *CudaContext, pin: *PinnedBuf, bytes: usize) bool {
        if (pin.in_flight) {
            if (!self.syncStream()) return false;
        }
        return pin.ensure(self.rt, bytes);
    }

    fn downloadResidentToHost(self: *CudaContext, dense: *const DenseHeader, dptr: CUdeviceptr, bytes: usize) void {
        const rt = self.rt;
        if (!self.makeCurrent()) return;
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
            for (&self.pin_ring) |*p| p.in_flight = false;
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
        if (!self.makeCurrent()) return false;

        const bytes = n * @sizeOf(f32);
        var d_a = self.ensureResident(a_dense, self.nextPinned(), bytes) orelse return false;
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
        if (!self.makeCurrent()) return false;

        const bytes = n * @sizeOf(f32);
        var d_a = self.ensureResident(a_dense, self.nextPinned(), bytes) orelse return false;
        var d_b = self.ensureResident(b_dense, self.nextPinned(), bytes) orelse return false;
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
        if (!self.makeCurrent()) return false;

        const bytes = n * @sizeOf(f32);
        var d_a = self.ensureResident(a_dense, self.nextPinned(), bytes) orelse return false;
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
        if (!self.makeCurrent()) return null;

        const bytes = n * @sizeOf(f32);
        var d_a = self.ensureResident(a_dense, self.nextPinned(), bytes) orelse return null;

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

    inline fn cudaDtCode(dt: heap_mod.DType) ?c_int {
        return switch (dt) {
            .f32 => 0,
            .f16 => 1,
            .bf16 => 2,
            else => null,
        };
    }

    pub fn reduceRowsF32Resident(
        self: *CudaContext,
        op: ReduceOp,
        a_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
    ) bool {
        const launch = self.rt.cuLaunchKernel orelse return false;
        if (rows == 0 or cols == 0 or rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return false;
        const adt = cudaDtCode(a_dense.header.dtype) orelse return false;
        if (!self.makeCurrent()) return false;
        var d_a = self.ensureResident(a_dense, self.nextPinned(), rows * cols * a_dense.header.dtype.elemBytes()) orelse return false;
        var d_o = self.allocResidentOutput(out_dense, rows * @sizeOf(f32)) orelse return false;
        var rows_u32: u32 = @intCast(rows);
        var cols_u32: u32 = @intCast(cols);
        var op_c: c_int = (adt << 8) | @as(c_int, @intFromEnum(op));
        if (cols < 64) {
            const func = self.reduce_rows_small_fn orelse return false;
            var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_o), @ptrCast(&rows_u32), @ptrCast(&cols_u32), @ptrCast(&op_c) };
            const grid: u32 = @intCast((rows + 255) / 256);
            if (launch(func, grid, 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0) return false;
        } else {
            const func = self.reduce_rows_wide_fn orelse return false;
            var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_o), @ptrCast(&cols_u32), @ptrCast(&op_c) };
            if (launch(func, @intCast(rows), 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0) return false;
        }
        self.dispatches_unary += 1;
        return true;
    }

    pub fn argmaxRowsF32Resident(
        self: *CudaContext,
        descending: bool,
        a_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
    ) bool {
        const launch = self.rt.cuLaunchKernel orelse return false;
        if (rows == 0 or cols == 0 or rows > std.math.maxInt(u32) or cols > std.math.maxInt(i32)) return false;
        const adt = cudaDtCode(a_dense.header.dtype) orelse return false;
        if (!self.makeCurrent()) return false;
        var d_a = self.ensureResident(a_dense, self.nextPinned(), rows * cols * a_dense.header.dtype.elemBytes()) orelse return false;
        var d_o = self.allocResidentOutput(out_dense, rows * @sizeOf(i32)) orelse return false;
        var rows_u32: u32 = @intCast(rows);
        var cols_u32: u32 = @intCast(cols);
        var desc_c: c_int = (adt << 8) | @as(c_int, if (descending) 1 else 0);
        if (cols < 64) {
            const func = self.argmax_rows_small_fn orelse return false;
            var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_o), @ptrCast(&rows_u32), @ptrCast(&cols_u32), @ptrCast(&desc_c) };
            const grid: u32 = @intCast((rows + 255) / 256);
            if (launch(func, grid, 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0) return false;
        } else {
            const func = self.argmax_rows_wide_fn orelse return false;
            var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_o), @ptrCast(&cols_u32), @ptrCast(&desc_c) };
            if (launch(func, @intCast(rows), 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0) return false;
        }
        self.dispatches_unary += 1;
        return true;
    }

    pub fn broadcast2DF32Resident(
        self: *CudaContext,
        op_code: u8,
        a_dense: *const DenseHeader,
        v_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
        by_row: bool,
        swap: bool,
    ) bool {
        const func = self.broadcast2d_fn orelse return false;
        const launch = self.rt.cuLaunchKernel orelse return false;
        const n = rows * cols;
        if (n == 0 or n > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return false;
        const adt = cudaDtCode(a_dense.header.dtype) orelse return false;
        const vdt = cudaDtCode(v_dense.header.dtype) orelse return false;
        if (!self.makeCurrent()) return false;
        const v_len = if (by_row) cols else rows;
        var d_a = self.ensureResident(a_dense, self.nextPinned(), n * a_dense.header.dtype.elemBytes()) orelse return false;
        var d_v = self.ensureResident(v_dense, self.nextPinned(), v_len * v_dense.header.dtype.elemBytes()) orelse return false;
        var d_o: CUdeviceptr = undefined;
        if (out_dense == a_dense) {
            d_o = d_a;
            out_dense.header.flags.gpu_dirty = true;
        } else {
            d_o = self.allocResidentOutput(out_dense, n * @sizeOf(f32)) orelse return false;
        }
        var n_u32: u32 = @intCast(n);
        var cols_u32: u32 = @intCast(cols);
        var op_c: c_int = (adt << 8) | (vdt << 10) | @as(c_int, op_code);
        var by_row_c: c_int = if (by_row) 1 else 0;
        var swap_c: c_int = if (swap) 1 else 0;
        var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_v), @ptrCast(&d_o), @ptrCast(&n_u32), @ptrCast(&cols_u32), @ptrCast(&op_c), @ptrCast(&by_row_c), @ptrCast(&swap_c) };
        const grid: u32 = vec4Grid(n, 256);
        if (launch(func, grid, 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0) return false;
        self.dispatches_unary += 1;
        return true;
    }

    pub fn evalFusedF32Resident(
        self: *CudaContext,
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
        if (!self.has_unary or n == 0 or n > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return .none;
        const launch = self.rt.cuLaunchKernel orelse return .none;
        if (!self.makeCurrent()) return .none;

        const dtype_bits = fusion_mod.packInputDTypeBits(plan.num_inputs, denses);
        const func = self.getOrCompileFusedFn(plan, scalar_mask, bcast_axis0_mask, dtype_bits) orelse return .none;

        var d_ins: [fusion_mod.max_inputs]CUdeviceptr = @splat(0);
        var arr_count: usize = 0;
        for (0..plan.num_inputs) |ii| {
            if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) continue;
            const d = denses[ii] orelse return .none;
            const is_bcast = (bcast_axis0_mask & (@as(u8, 1) << @intCast(ii))) != 0;
            const bytes = (if (is_bcast) rows else n) * d.header.dtype.elemBytes();
            const pin = self.nextPinned();
            d_ins[arr_count] = self.ensureResident(d, pin, bytes) orelse return .none;
            arr_count += 1;
        }

        var consts = FusedConsts{};
        for (0..plan.num_consts) |ci| consts.v[ci] = @floatCast(plan.consts[ci]);
        for (0..plan.num_inputs) |ii| {
            if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                consts.v[fusion_mod.max_nodes + ii] = @floatCast(scalars[ii]);
            }
        }

        var n_u32: u32 = @intCast(n);
        var cols_u32: u32 = @intCast(if (cols == 0) 1 else cols);

        var params: [fusion_mod.max_inputs + 4]?*anyopaque = @splat(null);
        for (0..arr_count) |ai| params[ai] = @ptrCast(&d_ins[ai]);

        if (plan.reduce == .none) {
            const od = out_dense orelse return .none;
            var d_o = self.allocResidentOutput(od, n * plan.out_dtype.elemBytes()) orelse return .none;
            params[arr_count] = @ptrCast(&d_o);
            params[arr_count + 1] = @ptrCast(&consts);
            params[arr_count + 2] = @ptrCast(&n_u32);
            params[arr_count + 3] = @ptrCast(&cols_u32);
            const grid: u32 = vec4Grid(n, 256);
            if (launch(func, grid, 1, 1, 256, 1, 1, 0, self.stream, &params, null) != 0) return .none;
            self.dispatches_unary += 1;
            return .array;
        }

        const block: u32 = 256;
        const grid: u32 = @max(@min(vec4Grid(n, block), 1024), 1);
        const part_bytes: usize = @as(usize, grid) * @sizeOf(f32);
        if (!self.buf_out.ensure(self.rt, part_bytes)) return .none;
        var d_part: CUdeviceptr = self.buf_out.ptr;
        params[arr_count] = @ptrCast(&d_part);
        params[arr_count + 1] = @ptrCast(&consts);
        params[arr_count + 2] = @ptrCast(&n_u32);
        params[arr_count + 3] = @ptrCast(&cols_u32);
        if (launch(func, grid, 1, 1, block, 1, 1, 0, self.stream, &params, null) != 0) return .none;

        var host_part: [1024]f32 = undefined;
        if (self.useAsyncPinned() and self.ensurePinnedReady(&self.pin_out, part_bytes)) {
            if (self.rt.cuMemcpyDtoHAsync.?(self.pin_out.ptr.?, d_part, part_bytes, self.stream) != 0) return .none;
            if (!self.syncStream()) return .none;
            @memcpy(std.mem.sliceAsBytes(host_part[0..grid]), self.pin_out.ptr.?[0..part_bytes]);
        } else {
            if (!self.syncStream()) return .none;
            if (self.rt.cuMemcpyDtoH(&host_part, d_part, part_bytes) != 0) return .none;
        }
        self.dispatches_unary += 1;
        const res: f32 = switch (plan.reduce) {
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
            .none => unreachable,
        };
        return .{ .scalar = res };
    }

    fn getOrCompileFusedFn(
        self: *CudaContext,
        plan: *const fusion_mod.FusedPlan,
        scalar_mask: u8,
        bcast_axis0_mask: u8,
        dtype_bits: u16,
    ) ?CUfunction {
        const key = FusedCudaKey{
            .hash = plan.hash,
            .scalar_mask = scalar_mask,
            .bcast_axis0_mask = bcast_axis0_mask,
            .dtype_bits = dtype_bits,
        };
        for (self.fused_cache) |entry| {
            if (entry.func != null and
                entry.key.hash == key.hash and
                entry.key.scalar_mask == key.scalar_mask and
                entry.key.bcast_axis0_mask == key.bcast_axis0_mask and
                entry.key.dtype_bits == key.dtype_bits)
            {
                return entry.func;
            }
        }

        const rt = self.rt;
        const load_mod = rt.cuModuleLoadData orelse return null;
        const get_fn = rt.cuModuleGetFunction orelse return null;

        var src_buf: [8192]u8 = undefined;
        const src_z = buildFusedCuda(&src_buf, plan, scalar_mask, bcast_axis0_mask, dtype_bits) orelse return null;

        const blob = self.compileRtcToBlob(src_z.ptr, if (rt.api == .rocm) "kiwi_fused.hip" else "kiwi_fused.cu") orelse return null;
        defer self.allocator.free(blob);

        var mod: ?CUmodule = null;
        if (load_mod(&mod, blob.ptr) != 0 or mod == null) return null;
        var f: ?CUfunction = null;
        if (get_fn(&f, mod.?, "k_fused_f32") != 0 or f == null) {
            if (rt.cuModuleUnload) |unload| _ = unload(mod.?);
            return null;
        }

        const slot = self.fused_next_slot;
        self.fused_next_slot = (slot + 1) % self.fused_cache.len;
        if (self.fused_cache[slot].mod) |old_m| {
            if (rt.cuModuleUnload) |unload| _ = unload(old_m);
        }
        self.fused_cache[slot] = .{ .key = key, .mod = mod, .func = f };
        return f;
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
        if (!self.makeCurrent()) return false;

        const a_rows = if (trans_a) k else m;
        const a_cols = if (trans_a) m else k;
        const b_rows = if (trans_b) n else k;
        const b_cols = if (trans_b) k else n;

        const a_bytes = a_rows * a_cols * @sizeOf(T);
        const b_bytes = b_rows * b_cols * @sizeOf(T);
        const c_bytes = m * n * @sizeOf(T);

        const d_a = self.ensureResident(a_dense, self.nextPinned(), a_bytes) orelse return false;
        const d_b = self.ensureResident(b_dense, self.nextPinned(), b_bytes) orelse return false;
        const d_c = self.allocResidentOutput(out_dense, c_bytes) orelse return false;

        const op_a = if (trans_a) self.rt.blas_op_t else self.rt.blas_op_n;
        const op_b = if (trans_b) self.rt.blas_op_t else self.rt.blas_op_n;

        if (comptime T == f16 or T == u16) {
            if (comptime T == u16) {
                if (!self.supportsBf16Gemm()) return false;
            }
            const gemm_ex = self.rt.cublasGemmEx orelse return false;
            const dtype_c: c_int = if (comptime T == f16) self.rt.blas_r_16f else self.rt.blas_r_16bf;
            const alpha_f32: f32 = 1.0;
            const beta_f32: f32 = 0.0;
            if (gemm_ex(
                handle,
                op_b,
                op_a,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha_f32,
                d_b,
                dtype_c,
                @intCast(b_cols),
                d_a,
                dtype_c,
                @intCast(a_cols),
                &beta_f32,
                d_c,
                dtype_c,
                @intCast(n),
                self.rt.blas_compute_32f,
                self.rt.blas_gemm_algo,
            ) != 0) return false;
        } else if (comptime T == f32) {
            const alpha: f32 = 1.0;
            const beta: f32 = 0.0;
            const math_env = std.c.getenv("KIWI_GPU_MATH") orelse std.c.getenv("KIWI_CUDA_MATH");
            const fast_compute: ?c_int = if (self.rt.blas_has_fast_math_ex) blk_env: {
                const ev = math_env orelse break :blk_env null;
                const s = std.mem.span(ev);
                if (std.mem.eql(u8, s, "fp16") and (self.rt.api == .rocm or self.cc_major >= 7))
                    break :blk_env self.rt.blas_compute_32f_fast_16f;
                if (std.mem.eql(u8, s, "bf16") and self.supportsBf16Gemm())
                    break :blk_env self.rt.blas_compute_32f_fast_16bf;
                break :blk_env null;
            } else null;
            if (fast_compute) |ctype| {
                if (self.rt.cublasGemmEx) |gemm_ex| {
                    if (gemm_ex(
                        handle,
                        op_b,
                        op_a,
                        @intCast(n),
                        @intCast(m),
                        @intCast(k),
                        &alpha,
                        d_b,
                        self.rt.blas_r_32f,
                        @intCast(b_cols),
                        d_a,
                        self.rt.blas_r_32f,
                        @intCast(a_cols),
                        &beta,
                        d_c,
                        self.rt.blas_r_32f,
                        @intCast(n),
                        ctype,
                        self.rt.blas_gemm_algo,
                    ) == 0) {
                        self.dispatches_matmul += 1;
                        return true;
                    }
                }
            }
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
            const alpha: f64 = 1.0;
            const beta: f64 = 0.0;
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

    /// VRAM-resident strided-batched GEMM (`C[b, m, n] = op(A[b]) * op(B[b])` for `b in 0..batch`).
    pub fn matmulBatchedResident(
        self: *CudaContext,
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
        if (batch == 1) return self.matmulResident(T, a_dense, b_dense, out_dense, m, n, k, trans_a, trans_b);
        const handle = self.cublas orelse return false;
        if (batch == 0 or m == 0 or n == 0 or k == 0) return false;
        const max_ci: usize = std.math.maxInt(c_int);
        if (batch > max_ci or m > max_ci or n > max_ci or k > max_ci) return false;
        if (!self.makeCurrent()) return false;

        const a_rows = if (trans_a) k else m;
        const a_cols = if (trans_a) m else k;
        const b_rows = if (trans_b) n else k;
        const b_cols = if (trans_b) k else n;

        const stride_a: c_longlong = @intCast(a_rows * a_cols);
        const stride_b: c_longlong = @intCast(b_rows * b_cols);
        const stride_c: c_longlong = @intCast(m * n);

        const a_bytes = batch * a_rows * a_cols * @sizeOf(T);
        const b_bytes = batch * b_rows * b_cols * @sizeOf(T);
        const c_bytes = batch * m * n * @sizeOf(T);

        const d_a = self.ensureResident(a_dense, self.nextPinned(), a_bytes) orelse return false;
        const d_b = self.ensureResident(b_dense, self.nextPinned(), b_bytes) orelse return false;
        const d_c = self.allocResidentOutput(out_dense, c_bytes) orelse return false;

        const op_a = if (trans_a) self.rt.blas_op_t else self.rt.blas_op_n;
        const op_b = if (trans_b) self.rt.blas_op_t else self.rt.blas_op_n;

        if (comptime T == f16 or T == u16) {
            if (comptime T == u16) {
                if (!self.supportsBf16Gemm()) return false;
            }
            const gemm_ex = self.rt.cublasGemmStridedBatchedEx orelse return false;
            const dtype_c: c_int = if (comptime T == f16) self.rt.blas_r_16f else self.rt.blas_r_16bf;
            const alpha_f32: f32 = 1.0;
            const beta_f32: f32 = 0.0;
            if (gemm_ex(
                handle,
                op_b,
                op_a,
                @intCast(n),
                @intCast(m),
                @intCast(k),
                &alpha_f32,
                d_b,
                dtype_c,
                @intCast(b_cols),
                stride_b,
                d_a,
                dtype_c,
                @intCast(a_cols),
                stride_a,
                &beta_f32,
                d_c,
                dtype_c,
                @intCast(n),
                stride_c,
                @intCast(batch),
                self.rt.blas_compute_32f,
                self.rt.blas_gemm_algo,
            ) != 0) return false;
        } else if (comptime T == f32) {
            const alpha: f32 = 1.0;
            const beta: f32 = 0.0;
            const sgemm = self.rt.cublasSgemmStridedBatched orelse return false;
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
                stride_b,
                d_a,
                @intCast(a_cols),
                stride_a,
                &beta,
                d_c,
                @intCast(n),
                stride_c,
                @intCast(batch),
            ) != 0) return false;
        } else {
            const alpha: f64 = 1.0;
            const beta: f64 = 0.0;
            const dgemm = self.rt.cublasDgemmStridedBatched orelse return false;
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
                stride_b,
                d_a,
                @intCast(a_cols),
                stride_a,
                &beta,
                d_c,
                @intCast(n),
                stride_c,
                @intCast(batch),
            ) != 0) return false;
        }

        self.dispatches_matmul += 1;
        return true;
    }

    pub fn backendLabel(self: *const CudaContext) []const u8 {
        return switch (self.rt.api) {
            .cuda => "cuda",
            .rocm => "rocm",
        };
    }

    pub fn deviceName(self: *const CudaContext) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    inline fn useAsyncPinned(self: *const CudaContext) bool {
        return self.stream != null and
            (self.rt.cuMemAllocHost != null or self.rt.hipHostMalloc != null) and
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
        if (!self.makeCurrent()) return false;

        const bytes = n * @sizeOf(f32);
        if (!self.buf_a.ensure(rt, bytes)) return false;
        if (!self.buf_out.ensure(rt, bytes)) return false;

        const block: u32 = 256;
        const grid: u32 = vec4Grid(n, block);
        var d_a: CUdeviceptr = self.buf_a.ptr;
        var d_o: CUdeviceptr = self.buf_out.ptr;
        var n_u32: u32 = @intCast(n);
        var params = [_]?*anyopaque{ @ptrCast(&d_a), @ptrCast(&d_o), @ptrCast(&n_u32) };

        const pin_in = self.nextPinned();
        if (self.useAsyncPinned() and self.ensurePinnedReady(pin_in, bytes) and self.ensurePinnedReady(&self.pin_out, bytes)) {
            @memcpy(pin_in.ptr.?[0..bytes], std.mem.sliceAsBytes(a));
            if (rt.cuMemcpyHtoDAsync.?(self.buf_a.ptr, pin_in.ptr.?, bytes, self.stream) != 0) return false;
            pin_in.in_flight = true;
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
        if (!self.makeCurrent()) return false;

        const a_rows = if (trans_a) k else m;
        const a_cols = if (trans_a) m else k;
        const b_rows = if (trans_b) n else k;
        const b_cols = if (trans_b) k else n;

        // Async pinned H2D overlaps CPU staging of B with PCIe DMA of A
        if (!self.uploadMatrix(T, &self.buf_a, self.nextPinned(), a, a_rows, a_cols, lda)) return false;
        if (!self.uploadMatrix(T, &self.buf_b, self.nextPinned(), b, b_rows, b_cols, ldb)) return false;
        const c_bytes = m * n * @sizeOf(T);
        if (!self.buf_out.ensure(rt, c_bytes)) return false;

        // Row-major C[m x n] = op(A)[m x k] * op(B)[k x n]
        // <=> Col-major C^T[n x m] = op(B)^T[n x k] * op(A)^T[k x m].
        const op_a = if (trans_a) rt.blas_op_t else rt.blas_op_n;
        const op_b = if (trans_b) rt.blas_op_t else rt.blas_op_n;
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

const CudaWriter = struct {
    buf: []u8,
    pos: usize = 0,

    fn writeAll(self: *CudaWriter, s: []const u8) error{NoSpaceLeft}!void {
        if (self.pos + s.len + 1 > self.buf.len) return error.NoSpaceLeft;
        @memcpy(self.buf[self.pos .. self.pos + s.len], s);
        self.pos += s.len;
    }

    fn writeUsize(self: *CudaWriter, v: usize) error{NoSpaceLeft}!void {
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

fn emitFusedCudaBody(
    w: *CudaWriter,
    plan: *const fusion_mod.FusedPlan,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    dtype_bits: u16,
    use_vec4_lane: bool,
) error{NoSpaceLeft}!void {
    for (0..plan.node_count) |ni| {
        const node = plan.nodes[ni];
        try w.writeAll("    float v");
        try w.writeUsize(ni);
        try w.writeAll(" = ");
        switch (node.op) {
            .const_f64 => {
                try w.writeAll("c.v[");
                try w.writeUsize(node.a);
                try w.writeAll("]");
            },
            .input => {
                const ii = node.a;
                const dt_code: u16 = (dtype_bits >> @intCast(@as(usize, ii) * 2)) & 3;
                if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                    try w.writeAll("c.v[");
                    try w.writeUsize(fusion_mod.max_nodes + ii);
                    try w.writeAll("]");
                } else if ((bcast_axis0_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                    try w.writeAll(if (dt_code == 2) "kbf16(in" else if (dt_code == 1) "kf16(in" else "in");
                    try w.writeUsize(ii);
                    try w.writeAll(if (dt_code != 0) "[i / cols])" else "[i / cols]");
                } else if (use_vec4_lane) {
                    try w.writeAll("a");
                    try w.writeUsize(ii);
                    try w.writeAll("[lane]");
                } else {
                    try w.writeAll(if (dt_code == 2) "kbf16(in" else if (dt_code == 1) "kf16(in" else "in");
                    try w.writeUsize(ii);
                    try w.writeAll(if (dt_code != 0) "[i])" else "[i]");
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
            .min, .max, .fill => {
                try w.writeAll(if (node.op == .min) "fminf(v" else if (node.op == .max) "fmaxf(v" else "kfillf(v");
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
                try w.writeAll("expf(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .log => {
                try w.writeAll("logf(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .sin => {
                try w.writeAll("sinf(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .cos => {
                try w.writeAll("cosf(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .tanh => {
                try w.writeAll("tanhf(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            .sqrt => {
                try w.writeAll("ksqrtf(v");
                try w.writeUsize(node.a);
                try w.writeAll(")");
            },
            else => unreachable,
        }
        try w.writeAll(";\n");
    }
}

pub fn buildFusedCuda(
    buf: []u8,
    plan: *const fusion_mod.FusedPlan,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    dtype_bits: u16,
) ?[:0]const u8 {
    var w = CudaWriter{ .buf = buf };
    buildFusedCudaInner(&w, plan, scalar_mask, bcast_axis0_mask, dtype_bits) catch return null;
    buf[w.pos] = 0;
    return buf[0..w.pos :0];
}

fn buildFusedCudaInner(
    w: *CudaWriter,
    plan: *const fusion_mod.FusedPlan,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    dtype_bits: u16,
) error{NoSpaceLeft}!void {
    try w.writeAll(
        \\struct FusedConsts { float v[24]; };
        \\__device__ __forceinline__ float ksqrtf(float x) { return (x < 0.0f) ? __int_as_float(0x7fc00000) : sqrtf(x); }
        \\__device__ __forceinline__ float kfillf(float a, float b) { union { float f; unsigned int u; } x = { b }; return ((x.u & 0x7fffffffu) > 0x7f800000u) ? a : b; }
        \\
    );
    if ((dtype_bits & 0x5555) != 0) {
        try w.writeAll(
            \\__device__ __forceinline__ float kf16(unsigned short h) {
            \\  unsigned int s = (unsigned int)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x03ffu, u;
            \\  if (e == 0u) { if (m == 0u) u = s; else { e = 1u; while ((m & 0x0400u) == 0u) { m <<= 1; --e; } m &= 0x03ffu; u = s | ((e + 112u) << 23) | (m << 13); } }
            \\  else if (e == 31u) { u = s | 0x7f800000u | (m << 13) | (m ? 0x00400000u : 0u); }
            \\  else { u = s | ((e + 112u) << 23) | (m << 13); }
            \\  return __int_as_float((int)u);
            \\}
            \\
        );
    }
    if ((dtype_bits & 0xAAAA) != 0) {
        try w.writeAll("__device__ __forceinline__ float kbf16(unsigned short b) { return __int_as_float((int)((unsigned int)b << 16)); }\n");
    }
    if (plan.reduce == .none and plan.out_dtype == .bf16) {
        try w.writeAll("__device__ __forceinline__ unsigned short k2bf16(float x) { union { float f; unsigned int u; } t = { x }; t.u += ((t.u & 0x7fffffffu) > 0x7f800000u) ? 0x00400000u : (0x7fffu + ((t.u >> 16) & 1u)); return (unsigned short)(t.u >> 16); }\n");
    }
    if (plan.reduce == .none and plan.out_dtype == .f16) {
        try w.writeAll(
            \\__device__ __forceinline__ unsigned short k2f16(float x) {
            \\  union { float f; unsigned int u; } t = { x };
            \\  unsigned int s = (t.u >> 16) & 0x8000u, a = t.u & 0x7fffffffu;
            \\  if (a > 0x7f800000u) return (unsigned short)(s | 0x7e00u);
            \\  if (a >= 0x477fe000u) return (unsigned short)(s | 0x7c00u);
            \\  if (a < 0x33000000u) return (unsigned short)s;
            \\  if (a < 0x38800000u) {
            \\    unsigned int sh = 125u - (a >> 23), m = 0x800000u | (a & 0x7fffffu);
            \\    unsigned int r = m >> (sh + 1u);
            \\    if ((m & ((1u << (sh + 1u)) - 1u)) > (1u << sh) || ((m & ((1u << (sh + 1u)) - 1u)) == (1u << sh) && (r & 1u))) ++r;
            \\    return (unsigned short)(s | r);
            \\  }
            \\  unsigned int r = a + 0xc8000fffu + ((a >> 13) & 1u);
            \\  return (unsigned short)(s | (r >> 13));
            \\}
            \\
        );
    }
    try w.writeAll(
        \\extern "C" {
        \\__global__ void k_fused_f32(
    );
    for (0..plan.num_inputs) |ii| {
        if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) continue;
        const dt_code: u16 = (dtype_bits >> @intCast(ii * 2)) & 3;
        try w.writeAll(if (dt_code != 0) "const unsigned short* __restrict__ in" else "const float* __restrict__ in");
        try w.writeUsize(ii);
        try w.writeAll(", ");
    }
    const out_c_decl = if (plan.reduce == .none and (plan.out_dtype == .f16 or plan.out_dtype == .bf16))
        "unsigned short* __restrict__ out, FusedConsts c, unsigned int n, unsigned int cols) {\n"
    else
        "float* __restrict__ out, FusedConsts c, unsigned int n, unsigned int cols) {\n";
    try w.writeAll(out_c_decl);

    const root_ni = plan.node_count - 1;
    if (plan.reduce == .none) {
        try w.writeAll("  unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;\n");
        try w.writeAll("  unsigned int base = tid << 2;\n");
        try w.writeAll("  if (base >= n) return;\n");
        if (bcast_axis0_mask == 0) {
            try w.writeAll("  if (base + 4u <= n) {\n");
            for (0..plan.num_inputs) |ii| {
                if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) continue;
                const dt_code: u16 = (dtype_bits >> @intCast(ii * 2)) & 3;
                if (dt_code == 0) {
                    try w.writeAll("    float4 ld");
                    try w.writeUsize(ii);
                    try w.writeAll(" = reinterpret_cast<const float4*>(in");
                    try w.writeUsize(ii);
                    try w.writeAll(")[tid];\n    float a");
                    try w.writeUsize(ii);
                    try w.writeAll("[4] = { ld");
                    try w.writeUsize(ii);
                    try w.writeAll(".x, ld");
                    try w.writeUsize(ii);
                    try w.writeAll(".y, ld");
                    try w.writeUsize(ii);
                    try w.writeAll(".z, ld");
                    try w.writeUsize(ii);
                    try w.writeAll(".w };\n");
                } else {
                    const fn_nm = if (dt_code == 2) "kbf16" else "kf16";
                    try w.writeAll("    uint2 ld");
                    try w.writeUsize(ii);
                    try w.writeAll(" = reinterpret_cast<const uint2*>(in");
                    try w.writeUsize(ii);
                    try w.writeAll(")[tid];\n    float a");
                    try w.writeUsize(ii);
                    try w.writeAll("[4] = { ");
                    try w.writeAll(fn_nm);
                    try w.writeAll("((unsigned short)ld");
                    try w.writeUsize(ii);
                    try w.writeAll(".x), ");
                    try w.writeAll(fn_nm);
                    try w.writeAll("((unsigned short)(ld");
                    try w.writeUsize(ii);
                    try w.writeAll(".x >> 16)), ");
                    try w.writeAll(fn_nm);
                    try w.writeAll("((unsigned short)ld");
                    try w.writeUsize(ii);
                    try w.writeAll(".y), ");
                    try w.writeAll(fn_nm);
                    try w.writeAll("((unsigned short)(ld");
                    try w.writeUsize(ii);
                    try w.writeAll(".y >> 16)) };\n");
                }
            }
            try w.writeAll("    float r4[4];\n    #pragma unroll\n    for (unsigned int lane = 0u; lane < 4u; ++lane) {\n");
            try emitFusedCudaBody(w, plan, scalar_mask, bcast_axis0_mask, dtype_bits, true);
            try w.writeAll("      r4[lane] = v");
            try w.writeUsize(root_ni);
            if (plan.out_dtype == .f16) {
                try w.writeAll(";\n    }\n    reinterpret_cast<uint2*>(out)[tid] = make_uint2((unsigned int)k2f16(r4[0]) | ((unsigned int)k2f16(r4[1]) << 16), (unsigned int)k2f16(r4[2]) | ((unsigned int)k2f16(r4[3]) << 16));\n    return;\n  }\n");
            } else if (plan.out_dtype == .bf16) {
                try w.writeAll(";\n    }\n    reinterpret_cast<uint2*>(out)[tid] = make_uint2((unsigned int)k2bf16(r4[0]) | ((unsigned int)k2bf16(r4[1]) << 16), (unsigned int)k2bf16(r4[2]) | ((unsigned int)k2bf16(r4[3]) << 16));\n    return;\n  }\n");
            } else {
                try w.writeAll(";\n    }\n    reinterpret_cast<float4*>(out)[tid] = make_float4(r4[0], r4[1], r4[2], r4[3]);\n    return;\n  }\n");
            }
        }
        try w.writeAll("  unsigned int lim = (base + 4u < n) ? (base + 4u) : n;\n");
        try w.writeAll("  #pragma unroll\n  for (unsigned int i = base; i < lim; ++i) {\n");
        try emitFusedCudaBody(w, plan, scalar_mask, bcast_axis0_mask, dtype_bits, false);
        if (plan.out_dtype == .f16) {
            try w.writeAll("    out[i] = k2f16(v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n  }\n}\n}\n");
        } else if (plan.out_dtype == .bf16) {
            try w.writeAll("    out[i] = k2bf16(v");
            try w.writeUsize(root_ni);
            try w.writeAll(");\n  }\n}\n}\n");
        } else {
            try w.writeAll("    out[i] = v");
            try w.writeUsize(root_ni);
            try w.writeAll(";\n  }\n}\n}\n");
        }
        return;
    }

    const ident = switch (plan.reduce) {
        .sum => "0.0f",
        .min => "__int_as_float(0x7f800000)",
        .max => "__int_as_float(0xff800000)",
        .none => unreachable,
    };
    const comb_a = switch (plan.reduce) {
        .sum => "(",
        .min => "fminf(",
        .max => "fmaxf(",
        .none => unreachable,
    };
    const comb_mid = switch (plan.reduce) {
        .sum => " + ",
        .min, .max => ", ",
        .none => unreachable,
    };

    try w.writeAll(
        \\  __shared__ float smem[256];
        \\  unsigned int tid = threadIdx.x;
        \\  unsigned int gid = blockIdx.x * blockDim.x + tid;
        \\  unsigned int stride = gridDim.x * blockDim.x;
        \\  float acc = 
    );
    try w.writeAll(ident);
    try w.writeAll(";\n  for (unsigned int i = gid; i < n; i += stride) {\n");
    try emitFusedCudaBody(w, plan, scalar_mask, bcast_axis0_mask, dtype_bits, false);
    try w.writeAll("    acc = ");
    try w.writeAll(comb_a);
    try w.writeAll("acc");
    try w.writeAll(comb_mid);
    try w.writeAll("v");
    try w.writeUsize(root_ni);
    try w.writeAll(");\n  }\n  smem[tid] = acc;\n  __syncthreads();\n");
    try w.writeAll("#ifdef __HIP_PLATFORM_AMD__\n  for (unsigned int s = 128; s > 0; s >>= 1) {\n    if (tid < s) smem[tid] = ");
    try w.writeAll(comb_a);
    try w.writeAll("smem[tid]");
    try w.writeAll(comb_mid);
    try w.writeAll("smem[tid + s]);\n    __syncthreads();\n  }\n  if (tid == 0) out[blockIdx.x] = smem[0];\n#else\n  for (unsigned int s = 128; s >= 32; s >>= 1) {\n    if (tid < s) smem[tid] = ");
    try w.writeAll(comb_a);
    try w.writeAll("smem[tid]");
    try w.writeAll(comb_mid);
    try w.writeAll("smem[tid + s]);\n    __syncthreads();\n  }\n  if (tid < 32) {\n    float v = smem[tid];\n    for (int off = 16; off > 0; off >>= 1) v = ");
    try w.writeAll(comb_a);
    try w.writeAll("v");
    try w.writeAll(comb_mid);
    try w.writeAll("__shfl_down_sync(0xffffffffu, v, off));\n    if (tid == 0) out[blockIdx.x] = v;\n  }\n#endif\n}\n}\n");
}

test "cuda and rocm cc fp64 rate, bf16 support, and fused kernel portability" {
    var cuda_rt: CudaRuntime = undefined;
    cuda_rt.api = .cuda;
    var rocm_rt: CudaRuntime = undefined;
    rocm_rt.api = .rocm;

    var ctx: CudaContext = undefined;
    ctx.matmul_min_ops = default_matmul_min_ops;
    ctx.rt = &cuda_rt;
    try std.testing.expectEqualStrings("cuda", ctx.backendLabel());

    // NVIDIA: P100 (6.0), V100 (7.0), A100 (8.0), H100 (9.0), Blackwell (10.0) => full-rate FP64
    for ([_][2]u32{ .{ 6, 0 }, .{ 7, 0 }, .{ 8, 0 }, .{ 9, 0 }, .{ 10, 0 } }) |cc| {
        ctx.cc_major = cc[0];
        ctx.cc_minor = cc[1];
        try std.testing.expect(ctx.hasFullRateF64());
        try std.testing.expectEqual(default_matmul_min_ops, ctx.matmulMinOps(f64));
        try std.testing.expectEqual(default_matmul_min_ops, ctx.matmulMinOps(f32));
        try std.testing.expectEqual(cc[0] >= 8, ctx.supportsBf16Gemm());
    }
    // NVIDIA: T4 (7.5), RTX 30xx (8.6), L4 (8.9) => low-rate FP64 gets higher f64 threshold
    for ([_][2]u32{ .{ 7, 5 }, .{ 8, 6 }, .{ 8, 9 } }) |cc| {
        ctx.cc_major = cc[0];
        ctx.cc_minor = cc[1];
        try std.testing.expect(!ctx.hasFullRateF64());
        try std.testing.expectEqual(default_matmul_f64_low_rate_min_ops, ctx.matmulMinOps(f64));
        try std.testing.expectEqual(default_matmul_min_ops, ctx.matmulMinOps(f32));
        try std.testing.expectEqual(cc[0] >= 8, ctx.supportsBf16Gemm());
    }

    // AMD ROCm: CDNA (9.0/9.4: MI100/250/300X/325X) => full-rate FP64 + BF16; RDNA2 (10.3) => no BF16/low FP64; RDNA3/4 (11.0/12.0) => BF16/low FP64
    ctx.rt = &rocm_rt;
    try std.testing.expectEqualStrings("rocm", ctx.backendLabel());
    for ([_][2]u32{ .{ 9, 0 }, .{ 9, 4 } }) |cc| {
        ctx.cc_major = cc[0];
        ctx.cc_minor = cc[1];
        try std.testing.expect(ctx.hasFullRateF64());
        try std.testing.expect(ctx.supportsBf16Gemm());
        try std.testing.expectEqual(default_matmul_min_ops, ctx.matmulMinOps(f64));
    }
    ctx.cc_major = 10;
    ctx.cc_minor = 3;
    try std.testing.expect(!ctx.hasFullRateF64());
    try std.testing.expect(!ctx.supportsBf16Gemm());
    try std.testing.expectEqual(default_matmul_f64_low_rate_min_ops, ctx.matmulMinOps(f64));
    for ([_][2]u32{ .{ 11, 0 }, .{ 12, 0 } }) |cc| {
        ctx.cc_major = cc[0];
        ctx.cc_minor = cc[1];
        try std.testing.expect(!ctx.hasFullRateF64());
        try std.testing.expect(ctx.supportsBf16Gemm());
    }

    // Verify authoritative ROCm hipBLAS / HIP attribute constants
    try std.testing.expectEqual(@as(c_int, 23), HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    try std.testing.expectEqual(@as(c_int, 61), HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    try std.testing.expectEqual(@as(c_int, 111), HIPBLAS_OP_N);
    try std.testing.expectEqual(@as(c_int, 112), HIPBLAS_OP_T);
    try std.testing.expectEqual(@as(c_int, 160), HIPBLAS_GEMM_DEFAULT);
    try std.testing.expectEqual(@as(c_int, 2), HIPBLAS_COMPUTE_32F);

    try std.testing.expectEqual(@as(u32, 1), CudaContext.vec4Grid(1, 256));
    try std.testing.expectEqual(@as(u32, 1), CudaContext.vec4Grid(1024, 256));
    try std.testing.expectEqual(@as(u32, 2), CudaContext.vec4Grid(1025, 256));
    try std.testing.expectEqual(@as(u32, 9766), CudaContext.vec4Grid(10_000_000, 256));

    // Verify both static and fused kernel sources include AMD wave-agnostic __HIP_PLATFORM_AMD__ paths
    const static_src = std.mem.span(cuda_unary_src);
    try std.testing.expect(std.mem.indexOf(u8, static_src, "#ifdef __HIP_PLATFORM_AMD__") != null);

    var fplan = fusion_mod.FusedPlan{ .node_count = 4, .num_inputs = 2, .num_consts = 0, .reduce = .sum };
    fplan.nodes[0] = .{ .op = .input, .a = 0, .b = 0 };
    fplan.nodes[1] = .{ .op = .input, .a = 1, .b = 0 };
    fplan.nodes[2] = .{ .op = .sub, .a = 1, .b = 0 };
    fplan.nodes[3] = .{ .op = .exp, .a = 2, .b = 0 };
    var cu_buf: [4096]u8 = undefined;
    const cu_src = buildFusedCuda(&cu_buf, &fplan, 0, 1, 0).?;
    try std.testing.expect(std.mem.indexOf(u8, cu_src, "in0[i / cols]") != null);
    try std.testing.expect(std.mem.indexOf(u8, cu_src, "expf(v2)") != null);
    try std.testing.expect(std.mem.indexOf(u8, cu_src, "#ifdef __HIP_PLATFORM_AMD__") != null);
    try std.testing.expect(std.mem.indexOf(u8, cu_src, "__shfl_down_sync") != null);

    var eplan = fplan;
    eplan.reduce = .none;
    const ew_src = buildFusedCuda(&cu_buf, &eplan, 0, 0, 0).?;
    try std.testing.expect(std.mem.indexOf(u8, ew_src, "reinterpret_cast<const float4*>(in0)[tid]") != null);
    try std.testing.expect(std.mem.indexOf(u8, ew_src, "reinterpret_cast<float4*>(out)[tid] = make_float4") != null);

    const half_src = buildFusedCuda(&cu_buf, &eplan, 0, 0, 1 | (2 << 2)).?;
    try std.testing.expect(std.mem.indexOf(u8, half_src, "reinterpret_cast<const uint2*>(in0)[tid]") != null);
    try std.testing.expect(std.mem.indexOf(u8, half_src, "kf16((unsigned short)ld0.x)") != null);
    try std.testing.expect(std.mem.indexOf(u8, half_src, "kbf16((unsigned short)ld1.x)") != null);

    var out_f16_plan = eplan;
    out_f16_plan.out_dtype = .f16;
    out_f16_plan.computeHash();
    const out_f16_src = buildFusedCuda(&cu_buf, &out_f16_plan, 0, 0, 1 | (2 << 2)).?;
    try std.testing.expect(std.mem.indexOf(u8, out_f16_src, "unsigned short* __restrict__ out") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_f16_src, "k2f16(r4[0])") != null);

    var out_bf16_plan = eplan;
    out_bf16_plan.out_dtype = .bf16;
    out_bf16_plan.computeHash();
    const out_bf16_src = buildFusedCuda(&cu_buf, &out_bf16_plan, 0, 0, 2).?;
    try std.testing.expect(std.mem.indexOf(u8, out_bf16_src, "k2bf16(r4[0])") != null);
}
