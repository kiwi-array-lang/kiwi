const std = @import("std");
const heap_mod = @import("heap.zig");
const fusion_mod = @import("fusion.zig");
const gpu_metal = @import("gpu_metal.zig");
const gpu_cuda = @import("gpu_cuda.zig");
const gpu_tpu = @import("gpu_tpu.zig");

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

pub const is_metal = gpu_metal.is_apple_metal_host;
pub const is_cuda = gpu_cuda.is_cuda_host;
pub const is_tpu = gpu_tpu.is_tpu_host;
pub const is_gpu_host = is_metal or is_cuda;

/// On Linux x86_64, dynamically probes NVIDIA CUDA, AMD ROCm/HIP, and Cloud TPU (PJRT `libtpu.so`).
/// Other platforms compile directly to their single backend with +0 bytes TPU code.
pub const LinuxAccelContext = struct {
    allocator: std.mem.Allocator,
    matmul_min_ops: usize = gpu_cuda.default_matmul_min_ops,
    unary_min_len: usize = gpu_cuda.default_unary_min_len,
    dispatches_matmul: u64 = 0,
    dispatches_unary: u64 = 0,
    backend: Backend,

    const Backend = union(enum) {
        cuda: *gpu_cuda.CudaContext,
        tpu: *gpu_tpu.TpuContext,
    };

    pub fn init(allocator: std.mem.Allocator) ?*LinuxAccelContext {
        const backend: Backend = if (gpu_cuda.CudaContext.init(allocator)) |c|
            .{ .cuda = c }
        else if (gpu_tpu.TpuContext.init(allocator)) |t|
            .{ .tpu = t }
        else
            return null;

        switch (backend) {
            inline else => |device| {
                const self = allocator.create(LinuxAccelContext) catch {
                    device.deinit();
                    return null;
                };
                self.* = .{
                    .allocator = allocator,
                    .matmul_min_ops = device.matmul_min_ops,
                    .unary_min_len = device.unary_min_len,
                    .backend = backend,
                };
                return self;
            },
        }
    }

    pub fn deinit(self: *LinuxAccelContext) void {
        switch (self.backend) {
            inline else => |device| device.deinit(),
        }
        self.allocator.destroy(self);
    }

    pub fn backendLabel(self: *const LinuxAccelContext) []const u8 {
        return switch (self.backend) {
            .cuda => |c| c.backendLabel(),
            .tpu => "tpu",
        };
    }

    pub fn deviceName(self: *const LinuxAccelContext) []const u8 {
        return switch (self.backend) {
            inline else => |device| device.deviceName(),
        };
    }

    pub fn matmulMinOps(self: *const LinuxAccelContext, comptime T: type) usize {
        return switch (self.backend) {
            .cuda => |c| if (T == f64 and !c.hasFullRateF64()) @max(self.matmul_min_ops, gpu_cuda.default_matmul_f64_low_rate_min_ops) else self.matmul_min_ops,
            .tpu => if (T == f64) std.math.maxInt(usize) else self.matmul_min_ops,
        };
    }

    pub fn unaryF32Resident(self: *LinuxAccelContext, op: UnaryOp, a_dense: *const heap_mod.DenseHeader, out_dense: *heap_mod.DenseHeader, n: usize) bool {
        const ok = switch (self.backend) {
            inline else => |device| device.unaryF32Resident(op, a_dense, out_dense, n),
        };
        if (ok) self.dispatches_unary += 1;
        return ok;
    }

    pub fn binaryF32Resident(self: *LinuxAccelContext, op: u8, a_dense: *const heap_mod.DenseHeader, b_dense: *const heap_mod.DenseHeader, out_dense: *heap_mod.DenseHeader, n: usize) bool {
        const ok = switch (self.backend) {
            inline else => |device| device.binaryF32Resident(op, a_dense, b_dense, out_dense, n),
        };
        if (ok) self.dispatches_unary += 1;
        return ok;
    }

    pub fn binaryScalarF32Resident(self: *LinuxAccelContext, op: u8, a_dense: *const heap_mod.DenseHeader, scalar: f32, swap: bool, out_dense: *heap_mod.DenseHeader, n: usize) bool {
        const ok = switch (self.backend) {
            inline else => |device| device.binaryScalarF32Resident(op, a_dense, scalar, swap, out_dense, n),
        };
        if (ok) self.dispatches_unary += 1;
        return ok;
    }

    pub fn reduceF32Resident(self: *LinuxAccelContext, rop: ReduceOp, a_dense: *const heap_mod.DenseHeader, n: usize) ?f32 {
        const res = switch (self.backend) {
            inline else => |device| device.reduceF32Resident(rop, a_dense, n),
        };
        if (res != null) self.dispatches_unary += 1;
        return res;
    }

    pub fn matmulResident(
        self: *LinuxAccelContext,
        comptime T: type,
        a_dense: *const heap_mod.DenseHeader,
        b_dense: *const heap_mod.DenseHeader,
        out_dense: *heap_mod.DenseHeader,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) bool {
        const ok = switch (self.backend) {
            inline else => |device| device.matmulResident(T, a_dense, b_dense, out_dense, m, n, k, trans_a, trans_b),
        };
        if (ok) self.dispatches_matmul += 1;
        return ok;
    }

    pub fn matmulBatchedResident(
        self: *LinuxAccelContext,
        comptime T: type,
        a_dense: *const heap_mod.DenseHeader,
        b_dense: *const heap_mod.DenseHeader,
        out_dense: *heap_mod.DenseHeader,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) bool {
        const ok = switch (self.backend) {
            inline else => |device| device.matmulBatchedResident(T, a_dense, b_dense, out_dense, batch, m, n, k, trans_a, trans_b),
        };
        if (ok) self.dispatches_matmul += 1;
        return ok;
    }

    pub fn reduceRowsF32Resident(self: *LinuxAccelContext, rop: ReduceOp, a_dense: *const heap_mod.DenseHeader, out_dense: *heap_mod.DenseHeader, rows: usize, cols: usize) bool {
        const ok = switch (self.backend) {
            inline else => |device| device.reduceRowsF32Resident(rop, a_dense, out_dense, rows, cols),
        };
        if (ok) self.dispatches_unary += 1;
        return ok;
    }

    pub fn argmaxRowsF32Resident(self: *LinuxAccelContext, descending: bool, a_dense: *const heap_mod.DenseHeader, out_dense: *heap_mod.DenseHeader, rows: usize, cols: usize) bool {
        const ok = switch (self.backend) {
            inline else => |device| device.argmaxRowsF32Resident(descending, a_dense, out_dense, rows, cols),
        };
        if (ok) self.dispatches_unary += 1;
        return ok;
    }

    pub fn broadcast2DF32Resident(self: *LinuxAccelContext, op: u8, a_dense: *const heap_mod.DenseHeader, v_dense: *const heap_mod.DenseHeader, out_dense: *heap_mod.DenseHeader, rows: usize, cols: usize, by_row: bool, swap: bool) bool {
        const ok = switch (self.backend) {
            inline else => |device| device.broadcast2DF32Resident(op, a_dense, v_dense, out_dense, rows, cols, by_row, swap),
        };
        if (ok) self.dispatches_unary += 1;
        return ok;
    }

    pub fn evalFusedF32Resident(
        self: *LinuxAccelContext,
        plan: *const fusion_mod.FusedPlan,
        denses: []const ?*const heap_mod.DenseHeader,
        scalars: []const f64,
        scalar_mask: u8,
        bcast_axis0_mask: u8,
        out_dense: ?*heap_mod.DenseHeader,
        n: usize,
        rows: usize,
        cols: usize,
    ) fusion_mod.FusedGpuResult {
        const res = switch (self.backend) {
            inline else => |device| device.evalFusedF32Resident(plan, denses, scalars, scalar_mask, bcast_axis0_mask, out_dense, n, rows, cols),
        };
        if (res != .none) self.dispatches_unary += 1;
        return res;
    }

    pub fn unaryF32NoCopy(
        self: *LinuxAccelContext,
        op: UnaryOp,
        a: []const f32,
        out: []f32,
        a_nc: ?NoCopySpan,
        out_nc: ?NoCopySpan,
    ) bool {
        return switch (self.backend) {
            .cuda => |c| c.unaryF32NoCopy(op, a, out, a_nc, out_nc),
            .tpu => false,
        };
    }

    pub fn matmulF32NoCopy(
        self: *LinuxAccelContext,
        m: usize,
        n: usize,
        k: usize,
        a: []const f32,
        lda: usize,
        trans_a: bool,
        b: []const f32,
        ldb: usize,
        trans_b: bool,
        c: []f32,
        ldc: usize,
        a_nc: ?NoCopySpan,
        b_nc: ?NoCopySpan,
        c_nc: ?NoCopySpan,
    ) bool {
        return switch (self.backend) {
            .cuda => |ctx| ctx.matmulF32NoCopy(m, n, k, a, lda, trans_a, b, ldb, trans_b, c, ldc, a_nc, b_nc, c_nc),
            .tpu => false,
        };
    }

    pub fn matmulF64(
        self: *LinuxAccelContext,
        m: usize,
        n: usize,
        k: usize,
        a: []const f64,
        lda: usize,
        trans_a: bool,
        b: []const f64,
        ldb: usize,
        trans_b: bool,
        c: []f64,
        ldc: usize,
    ) bool {
        return switch (self.backend) {
            .cuda => |ctx| ctx.matmulF64(m, n, k, a, lda, trans_a, b, ldb, trans_b, c, ldc),
            .tpu => false,
        };
    }
};

pub const GpuContext = if (is_cuda and is_tpu)
    LinuxAccelContext
else if (is_cuda)
    gpu_cuda.CudaContext
else
    gpu_metal.MetalContext;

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
