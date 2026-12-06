const gpu_metal = @import("gpu_metal.zig");
const gpu_cuda = @import("gpu_cuda.zig");

pub const UnaryOp = gpu_metal.UnaryOp;
pub const ReduceOp = gpu_metal.ReduceOp;
pub const GpuMode = gpu_metal.GpuMode;
pub const NoCopySpan = gpu_metal.NoCopySpan;

pub const is_metal = gpu_metal.is_apple_metal_host;
pub const is_cuda = gpu_cuda.is_cuda_host;
pub const is_gpu_host = is_metal or is_cuda;

pub const GpuContext = if (is_cuda) gpu_cuda.CudaContext else gpu_metal.MetalContext;

pub const default_matmul_min_ops: usize = if (is_cuda)
    gpu_cuda.default_matmul_min_ops
else
    gpu_metal.default_matmul_min_ops;

pub const default_unary_min_len: usize = if (is_cuda)
    gpu_cuda.default_unary_min_len
else
    gpu_metal.default_unary_min_len;

pub const backend_label: []const u8 = if (is_metal)
    "metal"
else if (is_cuda)
    "cuda"
else
    "none";
