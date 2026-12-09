//! Pure-Zig OpenXLA PJRT TPU backend (`libtpu.so` via `dlopen`, zero external build deps).
//!
//! Compiled ONLY on `x86_64-linux` (`is_tpu_host`); macOS, iOS, watchOS, Wasm, BSD, and ARM64
//! Linux pay +0 bytes binary size and 0 ns runtime overhead.
//!
//! On non-TPU `x86_64-linux` hosts, `init()` performs a single cheap presence check
//! (`TPU_LIBRARY_PATH` / `PJRT_TPU_PATH` / `/dev/vfio/0` / `/dev/accel0`) and returns `null`
//! without calling `dlopen`. When a TPU is present (e.g. Google Colab `v5e-1` or Kaggle `v5e-8`),
//! it loads `libtpu.so`, resolves `GetPjrtApi`, emits plain-text StableHLO MLIR modules, caches
//! compiled `PJRT_LoadedExecutable`s by `(kind, op, shape, flags)`, and keeps `f32` arrays
//! HBM-resident across chained ops (`matmul` -> `tanh` -> `matmul` -> `reduce`).

const std = @import("std");
const builtin = @import("builtin");
const heap_mod = @import("heap.zig");
const gpu_metal = @import("gpu_metal.zig");
const fusion_mod = @import("fusion.zig");

pub const UnaryOp = gpu_metal.UnaryOp;
pub const ReduceOp = gpu_metal.ReduceOp;
pub const GpuMode = gpu_metal.GpuMode;
pub const NoCopySpan = gpu_metal.NoCopySpan;

/// Cloud TPUs (v4 / v5e / v5p / v6e) are Linux x86_64 hosts only.
pub const is_tpu_host: bool = builtin.os.tag == .linux and builtin.cpu.arch == .x86_64;

/// TPU MXU / HBM dispatch thresholds:
/// - GEMM: amortize host dispatch on matrices >= 256^3 (or any size when operand is HBM-resident).
/// - Elementwise / reductions: >= 1M f32 when uncached (or any size when HBM-resident).
pub const default_matmul_min_ops: usize = 256 * 256 * 256;
pub const default_unary_min_len: usize = 1_048_576;

const DenseHeader = heap_mod.DenseHeader;

// Minimal serialized xla.CompileOptionsProto:
//   executable_build_options (field 3, wire 2 = 0x1a, len 4) {
//     num_replicas (field 4, wire 0 = 0x20) = 1 (0x01)
//     num_partitions (field 5, wire 0 = 0x28) = 1 (0x01)
//   }
pub const minimal_compile_options = [_]u8{ 0x1a, 0x04, 0x20, 0x01, 0x28, 0x01 };

// =============================================================================
// OpenXLA PJRT C API ABI (exact layout from xla/pjrt/c/pjrt_c_api.h v0.x core)
// =============================================================================

const PJRT_Error = opaque {};
const PJRT_Event = opaque {};
const PJRT_Client = opaque {};
const PJRT_Device = opaque {};
const PJRT_DeviceDescription = opaque {};
const PJRT_LoadedExecutable = opaque {};
const PJRT_Buffer = opaque {};

const PJRT_Buffer_Type_F16: c_int = 10;
const PJRT_Buffer_Type_F32: c_int = 11;
const PJRT_Buffer_Type_BF16: c_int = 13;
const PJRT_HostBufferSemantics_kImmutableOnlyDuringCall: c_int = 0;

fn structSize(comptime T: type, comptime last_field: []const u8) usize {
    return @offsetOf(T, last_field) + @sizeOf(@FieldType(T, last_field));
}

pub const PJRT_Api_Version = extern struct {
    struct_size: usize = 0,
    extension_start: ?*anyopaque = null,
    major_version: c_int = 0,
    minor_version: c_int = 0,
};

const PJRT_Error_Destroy_Args = extern struct {
    struct_size: usize = structSize(@This(), "error_ptr"),
    extension_start: ?*anyopaque = null,
    error_ptr: ?*PJRT_Error = null,
};

const PJRT_Error_Message_Args = extern struct {
    struct_size: usize = structSize(@This(), "message_size"),
    extension_start: ?*anyopaque = null,
    error_ptr: ?*const PJRT_Error = null,
    message: ?[*]const u8 = null,
    message_size: usize = 0,
};

const PJRT_Plugin_Initialize_Args = extern struct {
    struct_size: usize = structSize(@This(), "extension_start"),
    extension_start: ?*anyopaque = null,
};

const PJRT_Event_Destroy_Args = extern struct {
    struct_size: usize = structSize(@This(), "event"),
    extension_start: ?*anyopaque = null,
    event: ?*PJRT_Event = null,
};

const PJRT_Event_Await_Args = extern struct {
    struct_size: usize = structSize(@This(), "event"),
    extension_start: ?*anyopaque = null,
    event: ?*PJRT_Event = null,
};

const PJRT_Client_Create_Args = extern struct {
    struct_size: usize = structSize(@This(), "kv_try_get_user_arg"),
    extension_start: ?*anyopaque = null,
    create_options: ?*const anyopaque = null,
    num_options: usize = 0,
    kv_get_callback: ?*const anyopaque = null,
    kv_get_user_arg: ?*anyopaque = null,
    kv_put_callback: ?*const anyopaque = null,
    kv_put_user_arg: ?*anyopaque = null,
    client: ?*PJRT_Client = null,
    kv_try_get_callback: ?*const anyopaque = null,
    kv_try_get_user_arg: ?*anyopaque = null,
};

const PJRT_Client_Destroy_Args = extern struct {
    struct_size: usize = structSize(@This(), "client"),
    extension_start: ?*anyopaque = null,
    client: ?*PJRT_Client = null,
};

const PJRT_Client_AddressableDevices_Args = extern struct {
    struct_size: usize = structSize(@This(), "num_addressable_devices"),
    extension_start: ?*anyopaque = null,
    client: ?*PJRT_Client = null,
    addressable_devices: ?[*]const ?*PJRT_Device = null,
    num_addressable_devices: usize = 0,
};

const PJRT_Program = extern struct {
    struct_size: usize = structSize(@This(), "format_size"),
    extension_start: ?*anyopaque = null,
    code: ?[*]u8 = null,
    code_size: usize = 0,
    format: ?[*]const u8 = null,
    format_size: usize = 0,
};

const PJRT_Client_Compile_Args = extern struct {
    struct_size: usize = structSize(@This(), "executable"),
    extension_start: ?*anyopaque = null,
    client: ?*PJRT_Client = null,
    program: ?*const PJRT_Program = null,
    compile_options: ?[*]const u8 = null,
    compile_options_size: usize = 0,
    executable: ?*PJRT_LoadedExecutable = null,
};

const PJRT_Client_BufferFromHostBuffer_Args = extern struct {
    struct_size: usize = structSize(@This(), "buffer"),
    extension_start: ?*anyopaque = null,
    client: ?*PJRT_Client = null,
    data: ?*const anyopaque = null,
    type: c_int = PJRT_Buffer_Type_F32,
    dims: ?[*]const i64 = null,
    num_dims: usize = 0,
    byte_strides: ?[*]const i64 = null,
    num_byte_strides: usize = 0,
    host_buffer_semantics: c_int = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
    device: ?*PJRT_Device = null,
    memory: ?*anyopaque = null,
    device_layout: ?*anyopaque = null,
    done_with_host_buffer: ?*PJRT_Event = null,
    buffer: ?*PJRT_Buffer = null,
};

const PJRT_DeviceDescription_Kind_Args = extern struct {
    struct_size: usize = structSize(@This(), "device_kind_size"),
    extension_start: ?*anyopaque = null,
    device_description: ?*PJRT_DeviceDescription = null,
    device_kind: ?[*]const u8 = null,
    device_kind_size: usize = 0,
};

const PJRT_Device_GetDescription_Args = extern struct {
    struct_size: usize = structSize(@This(), "device_description"),
    extension_start: ?*anyopaque = null,
    device: ?*PJRT_Device = null,
    device_description: ?*PJRT_DeviceDescription = null,
};

const PJRT_LoadedExecutable_Destroy_Args = extern struct {
    struct_size: usize = structSize(@This(), "executable"),
    extension_start: ?*anyopaque = null,
    executable: ?*PJRT_LoadedExecutable = null,
};

const PJRT_ExecuteOptions = extern struct {
    struct_size: usize = structSize(@This(), "num_custom_options"),
    extension_start: ?*anyopaque = null,
    send_callbacks: ?*anyopaque = null,
    recv_callbacks: ?*anyopaque = null,
    num_send_ops: usize = 0,
    num_recv_ops: usize = 0,
    launch_id: c_int = 0,
    non_donatable_input_indices: ?[*]const i64 = null,
    num_non_donatable_input_indices: usize = 0,
    context: ?*anyopaque = null,
    call_location: ?[*:0]const u8 = null,
    num_tasks: usize = 0,
    task_ids: ?[*]c_int = null,
    incarnation_ids: ?[*]i64 = null,
    multi_slice_config: ?*anyopaque = null,
    use_major_to_minor_data_layout_for_callbacks: bool = false,
    hlo_output_callbacks: ?*anyopaque = null,
    num_hlo_output_callbacks: usize = 0,
    custom_options: ?*const anyopaque = null,
    num_custom_options: usize = 0,
};

const PJRT_LoadedExecutable_Execute_Args = extern struct {
    struct_size: usize = structSize(@This(), "execute_device"),
    extension_start: ?*anyopaque = null,
    executable: ?*PJRT_LoadedExecutable = null,
    options: ?*PJRT_ExecuteOptions = null,
    argument_lists: ?[*]const ?[*]const ?*PJRT_Buffer = null,
    num_devices: usize = 1,
    num_args: usize = 0,
    output_lists: ?[*]const ?[*]?*PJRT_Buffer = null,
    device_complete_events: ?[*]?*PJRT_Event = null,
    execute_device: ?*PJRT_Device = null,
};

const PJRT_Buffer_Destroy_Args = extern struct {
    struct_size: usize = structSize(@This(), "buffer"),
    extension_start: ?*anyopaque = null,
    buffer: ?*PJRT_Buffer = null,
};

const PJRT_Buffer_MemoryLayout_Tiled = extern struct {
    struct_size: usize = structSize(@This(), "num_tiles"),
    extension_start: ?*anyopaque = null,
    minor_to_major: ?[*]const i64 = null,
    minor_to_major_size: usize = 0,
    tile_dims: ?[*]const i64 = null,
    tile_dim_sizes: ?[*]const usize = null,
    num_tiles: usize = 0,
};

const PJRT_Buffer_MemoryLayout = extern struct {
    struct_size: usize = structSize(@This(), "type"),
    extension_start: ?*anyopaque = null,
    tiled: PJRT_Buffer_MemoryLayout_Tiled = .{},
    type: c_int = 0, // PJRT_Buffer_MemoryLayout_Type_Tiled
};

const PJRT_Buffer_ToHostBuffer_Args = extern struct {
    struct_size: usize = structSize(@This(), "event"),
    extension_start: ?*anyopaque = null,
    src: ?*PJRT_Buffer = null,
    host_layout: ?*PJRT_Buffer_MemoryLayout = null,
    dst: ?*anyopaque = null,
    dst_size: usize = 0,
    event: ?*PJRT_Event = null,
};

/// Exact frozen core v0.x prefix of `struct PJRT_Api` (pjrt_c_api.h lines 3052..3140).
pub const PJRT_Api = extern struct {
    struct_size: usize,
    extension_start: ?*anyopaque,
    pjrt_api_version: PJRT_Api_Version,

    PJRT_Error_Destroy: ?*const fn (*PJRT_Error_Destroy_Args) callconv(.c) void,
    PJRT_Error_Message: ?*const fn (*PJRT_Error_Message_Args) callconv(.c) void,
    PJRT_Error_GetCode: ?*const anyopaque,

    PJRT_Plugin_Initialize: ?*const fn (*PJRT_Plugin_Initialize_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Plugin_Attributes: ?*const anyopaque,

    PJRT_Event_Destroy: ?*const fn (*PJRT_Event_Destroy_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Event_IsReady: ?*const anyopaque,
    PJRT_Event_Error: ?*const anyopaque,
    PJRT_Event_Await: ?*const fn (*PJRT_Event_Await_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Event_OnReady: ?*const anyopaque,

    PJRT_Client_Create: ?*const fn (*PJRT_Client_Create_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Client_Destroy: ?*const fn (*PJRT_Client_Destroy_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Client_PlatformName: ?*const anyopaque,
    PJRT_Client_ProcessIndex: ?*const anyopaque,
    PJRT_Client_PlatformVersion: ?*const anyopaque,
    PJRT_Client_Devices: ?*const anyopaque,
    PJRT_Client_AddressableDevices: ?*const fn (*PJRT_Client_AddressableDevices_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Client_LookupDevice: ?*const anyopaque,
    PJRT_Client_LookupAddressableDevice: ?*const anyopaque,
    PJRT_Client_AddressableMemories: ?*const anyopaque,
    PJRT_Client_Compile: ?*const fn (*PJRT_Client_Compile_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Client_DefaultDeviceAssignment: ?*const anyopaque,
    PJRT_Client_BufferFromHostBuffer: ?*const fn (*PJRT_Client_BufferFromHostBuffer_Args) callconv(.c) ?*PJRT_Error,

    PJRT_DeviceDescription_Id: ?*const anyopaque,
    PJRT_DeviceDescription_ProcessIndex: ?*const anyopaque,
    PJRT_DeviceDescription_Attributes: ?*const anyopaque,
    PJRT_DeviceDescription_Kind: ?*const fn (*PJRT_DeviceDescription_Kind_Args) callconv(.c) ?*PJRT_Error,
    PJRT_DeviceDescription_DebugString: ?*const anyopaque,
    PJRT_DeviceDescription_ToString: ?*const anyopaque,

    PJRT_Device_GetDescription: ?*const fn (*PJRT_Device_GetDescription_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Device_IsAddressable: ?*const anyopaque,
    PJRT_Device_LocalHardwareId: ?*const anyopaque,
    PJRT_Device_AddressableMemories: ?*const anyopaque,
    PJRT_Device_DefaultMemory: ?*const anyopaque,
    PJRT_Device_MemoryStats: ?*const anyopaque,

    PJRT_Memory_Id: ?*const anyopaque,
    PJRT_Memory_Kind: ?*const anyopaque,
    PJRT_Memory_DebugString: ?*const anyopaque,
    PJRT_Memory_ToString: ?*const anyopaque,
    PJRT_Memory_AddressableByDevices: ?*const anyopaque,

    PJRT_Executable_Destroy: ?*const anyopaque,
    PJRT_Executable_Name: ?*const anyopaque,
    PJRT_Executable_NumReplicas: ?*const anyopaque,
    PJRT_Executable_NumPartitions: ?*const anyopaque,
    PJRT_Executable_NumOutputs: ?*const anyopaque,
    PJRT_Executable_SizeOfGeneratedCodeInBytes: ?*const anyopaque,
    PJRT_Executable_GetCostAnalysis: ?*const anyopaque,
    PJRT_Executable_OutputMemoryKinds: ?*const anyopaque,
    PJRT_Executable_OptimizedProgram: ?*const anyopaque,
    PJRT_Executable_Serialize: ?*const anyopaque,

    PJRT_LoadedExecutable_Destroy: ?*const fn (*PJRT_LoadedExecutable_Destroy_Args) callconv(.c) ?*PJRT_Error,
    PJRT_LoadedExecutable_GetExecutable: ?*const anyopaque,
    PJRT_LoadedExecutable_AddressableDevices: ?*const anyopaque,
    PJRT_LoadedExecutable_Delete: ?*const anyopaque,
    PJRT_LoadedExecutable_IsDeleted: ?*const anyopaque,
    PJRT_LoadedExecutable_Execute: ?*const fn (*PJRT_LoadedExecutable_Execute_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Executable_DeserializeAndLoad: ?*const anyopaque,
    PJRT_LoadedExecutable_Fingerprint: ?*const anyopaque,

    PJRT_Buffer_Destroy: ?*const fn (*PJRT_Buffer_Destroy_Args) callconv(.c) ?*PJRT_Error,
    PJRT_Buffer_ElementType: ?*const anyopaque,
    PJRT_Buffer_Dimensions: ?*const anyopaque,
    PJRT_Buffer_UnpaddedDimensions: ?*const anyopaque,
    PJRT_Buffer_DynamicDimensionIndices: ?*const anyopaque,
    PJRT_Buffer_GetMemoryLayout: ?*const anyopaque,
    PJRT_Buffer_OnDeviceSizeInBytes: ?*const anyopaque,
    PJRT_Buffer_Device: ?*const anyopaque,
    PJRT_Buffer_Memory: ?*const anyopaque,
    PJRT_Buffer_Delete: ?*const anyopaque,
    PJRT_Buffer_IsDeleted: ?*const anyopaque,
    PJRT_Buffer_CopyToDevice: ?*const anyopaque,
    PJRT_Buffer_ToHostBuffer: ?*const fn (*PJRT_Buffer_ToHostBuffer_Args) callconv(.c) ?*PJRT_Error,
};

const GetPjrtApiFn = *const fn () callconv(.c) ?*const PJRT_Api;

// =============================================================================
// StableHLO MLIR Emitter (portable — unit-tested on all platforms including macOS!)
// =============================================================================

pub const ExecKind = enum(u8) {
    unary = 0,
    binary = 1,
    binary_scalar = 2,
    reduce = 3,
    matmul = 4,
    reduce_rows = 5,
    argmax_rows = 6,
    broadcast2d = 7,
    matmul_batched = 8,
};

pub const ExecKey = struct {
    kind: ExecKind,
    op: u8,
    flags: u8, // bit 0: swap / trans_a, bit 1: trans_b
    d0: usize, // unary/bin/red: dim0 (or n for 1D); matmul: m
    d1: usize, // unary/bin/red: dim1 (0 => 1D); matmul: n
    d2: usize, // matmul: k; else 0
    d3: usize = 0, // matmul_batched: batch; else 0
};

pub const FusedTpuKey = struct {
    hash: u64,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    dtype_bits: u16 = 0,
    d0: usize,
    d1: usize,
};

const BufWriter = struct {
    buf: []u8,
    pos: usize = 0,

    fn writeAll(self: *BufWriter, s: []const u8) error{NoSpaceLeft}!void {
        if (self.pos + s.len > self.buf.len) return error.NoSpaceLeft;
        @memcpy(self.buf[self.pos .. self.pos + s.len], s);
        self.pos += s.len;
    }

    fn writeByte(self: *BufWriter, b: u8) error{NoSpaceLeft}!void {
        if (self.pos >= self.buf.len) return error.NoSpaceLeft;
        self.buf[self.pos] = b;
        self.pos += 1;
    }

    fn writeUsize(self: *BufWriter, val: usize) error{NoSpaceLeft}!void {
        var tmp: [24]u8 = undefined;
        var v = val;
        var i: usize = tmp.len;
        while (true) {
            i -= 1;
            tmp[i] = @intCast('0' + (v % 10));
            v /= 10;
            if (v == 0) break;
        }
        try self.writeAll(tmp[i..]);
    }

    fn getWritten(self: *const BufWriter) []u8 {
        return self.buf[0..self.pos];
    }
};

fn writeShapeTypeElem(w: *BufWriter, d0: usize, d1: usize, elem_str: []const u8) !void {
    try w.writeAll("tensor<");
    try w.writeUsize(d0);
    if (d1 != 0) {
        try w.writeByte('x');
        try w.writeUsize(d1);
    }
    try w.writeByte('x');
    try w.writeAll(elem_str);
    try w.writeByte('>');
}

fn writeShapeTypeElem3D(w: *BufWriter, b: usize, d0: usize, d1: usize, elem_str: []const u8) !void {
    try w.writeAll("tensor<");
    try w.writeUsize(b);
    try w.writeByte('x');
    try w.writeUsize(d0);
    try w.writeByte('x');
    try w.writeUsize(d1);
    try w.writeByte('x');
    try w.writeAll(elem_str);
    try w.writeByte('>');
}

fn writeShapeType(w: *BufWriter, d0: usize, d1: usize) !void {
    try writeShapeTypeElem(w, d0, d1, "f32");
}

/// Format a self-contained StableHLO MLIR module for `key` into `buf`.
pub fn emitStableHlo(buf: []u8, key: ExecKey) ![]u8 {
    var w_val = BufWriter{ .buf = buf };
    const w = &w_val;

    switch (key.kind) {
        .unary => {
            const op_name = switch (@as(UnaryOp, @enumFromInt(key.op))) {
                .exp => "stablehlo.exponential",
                .log => "stablehlo.log",
                .sin => "stablehlo.sine",
                .cos => "stablehlo.cosine",
                .tanh => "stablehlo.tanh",
                .sqrt => "stablehlo.sqrt",
            };
            try w.writeAll("module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(") -> ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(" {\n    %0 = ");
            try w.writeAll(op_name);
            try w.writeAll(" %a : ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n    return %0 : ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n  }\n}\n");
        },
        .binary => {
            const op_name = binaryOpName(key.op) orelse return error.InvalidOp;
            try w.writeAll("module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(", %b: ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(") -> ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(" {\n    %0 = ");
            try w.writeAll(op_name);
            try w.writeAll(" %a, %b : ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n    return %0 : ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n  }\n}\n");
        },
        .binary_scalar => {
            const op_name = binaryOpName(key.op) orelse return error.InvalidOp;
            const swap = (key.flags & 1) != 0;
            try w.writeAll("module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(", %s: tensor<f32>) -> ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(" {\n    %sb = stablehlo.broadcast_in_dim %s, dims = [] : (tensor<f32>) -> ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n    %0 = ");
            try w.writeAll(op_name);
            try w.writeAll(if (swap) " %sb, %a : " else " %a, %sb : ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n    return %0 : ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n  }\n}\n");
        },
        .reduce => {
            const rop: ReduceOp = @enumFromInt(key.op);
            const init_lit = switch (rop) {
                .sum => "0.000000e+00",
                .min => "0x7F800000", // +Inf f32
                .max => "0xFF800000", // -Inf f32
            };
            const comb = switch (rop) {
                .sum => "stablehlo.add",
                .min => "stablehlo.minimum",
                .max => "stablehlo.maximum",
            };
            try w.writeAll("module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(") -> tensor<f32> {\n    %cst = stablehlo.constant dense<");
            try w.writeAll(init_lit);
            try w.writeAll("> : tensor<f32>\n    %0 = \"stablehlo.reduce\"(%a, %cst) ({\n    ^bb0(%x: tensor<f32>, %y: tensor<f32>):\n      %r = ");
            try w.writeAll(comb);
            try w.writeAll(" %x, %y : tensor<f32>\n      \"stablehlo.return\"(%r) : (tensor<f32>) -> ()\n");
            if (key.d1 == 0) {
                try w.writeAll("    }) {dimensions = array<i64: 0>} : (");
            } else {
                try w.writeAll("    }) {dimensions = array<i64: 0, 1>} : (");
            }
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(", tensor<f32>) -> tensor<f32>\n    return %0 : tensor<f32>\n  }\n}\n");
        },
        .matmul => {
            const m = key.d0;
            const n = key.d1;
            const k = key.d2;
            const trans_a = (key.flags & 1) != 0;
            const trans_b = (key.flags & 2) != 0;
            const a_r = if (trans_a) k else m;
            const a_c = if (trans_a) m else k;
            const b_r = if (trans_b) n else k;
            const b_c = if (trans_b) k else n;
            const elem_str: []const u8 = switch (key.op) {
                1 => "f16",
                2 => "bf16",
                else => "f32",
            };
            try w.writeAll("module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeTypeElem(w, a_r, a_c, elem_str);
            try w.writeAll(", %b: ");
            try writeShapeTypeElem(w, b_r, b_c, elem_str);
            try w.writeAll(") -> ");
            try writeShapeTypeElem(w, m, n, elem_str);
            try w.writeAll(" {\n    %0 = stablehlo.dot_general %a, %b, contracting_dims = [");
            try w.writeByte(if (trans_a) '0' else '1');
            try w.writeAll("] x [");
            try w.writeByte(if (trans_b) '1' else '0');
            if (key.op == 0) {
                try w.writeAll("], precision = [HIGH, HIGH] : (");
            } else {
                try w.writeAll("] : (");
            }
            try writeShapeTypeElem(w, a_r, a_c, elem_str);
            try w.writeAll(", ");
            try writeShapeTypeElem(w, b_r, b_c, elem_str);
            try w.writeAll(") -> ");
            try writeShapeTypeElem(w, m, n, elem_str);
            try w.writeAll("\n    return %0 : ");
            try writeShapeTypeElem(w, m, n, elem_str);
            try w.writeAll("\n  }\n}\n");
        },
        .reduce_rows => {
            const rop: ReduceOp = @enumFromInt(key.op);
            const adt = (key.flags >> 2) & 3;
            const a_elem: []const u8 = if (adt == 2) "bf16" else if (adt == 1) "f16" else "f32";
            const init_lit = switch (rop) {
                .sum => "0.000000e+00",
                .min => "0x7F800000",
                .max => "0xFF800000",
            };
            const comb = switch (rop) {
                .sum => "stablehlo.add",
                .min => "stablehlo.minimum",
                .max => "stablehlo.maximum",
            };
            try w.writeAll(if (adt != 0) "module @kiwi {\n  func.func public @main(%raw_a: " else "module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeTypeElem(w, key.d0, key.d1, a_elem);
            try w.writeAll(") -> ");
            try writeShapeType(w, key.d0, 0);
            try w.writeAll(" {\n");
            if (adt != 0) {
                try w.writeAll("    %a = stablehlo.convert %raw_a : (");
                try writeShapeTypeElem(w, key.d0, key.d1, a_elem);
                try w.writeAll(") -> ");
                try writeShapeType(w, key.d0, key.d1);
                try w.writeByte('\n');
            }
            try w.writeAll("    %cst = stablehlo.constant dense<");
            try w.writeAll(init_lit);
            try w.writeAll("> : tensor<f32>\n    %0 = \"stablehlo.reduce\"(%a, %cst) ({\n    ^bb0(%x: tensor<f32>, %y: tensor<f32>):\n      %r = ");
            try w.writeAll(comb);
            try w.writeAll(" %x, %y : tensor<f32>\n      \"stablehlo.return\"(%r) : (tensor<f32>) -> ()\n    }) {dimensions = array<i64: 1>} : (");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(", tensor<f32>) -> ");
            try writeShapeType(w, key.d0, 0);
            try w.writeAll("\n    return %0 : ");
            try writeShapeType(w, key.d0, 0);
            try w.writeAll("\n  }\n}\n");
        },
        .argmax_rows => {
            const desc = (key.flags & 1) != 0;
            const adt = (key.flags >> 2) & 3;
            const a_elem: []const u8 = if (adt == 2) "bf16" else if (adt == 1) "f16" else "f32";
            const init_lit = if (desc) "0xFF800000" else "0x7F800000";
            const cmp_dir = if (desc) "GT" else "LT";
            try w.writeAll(if (adt != 0) "module @kiwi {\n  func.func public @main(%raw_a: " else "module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeTypeElem(w, key.d0, key.d1, a_elem);
            try w.writeAll(") -> tensor<");
            try w.writeUsize(key.d0);
            try w.writeAll("xi32> {\n");
            if (adt != 0) {
                try w.writeAll("    %a = stablehlo.convert %raw_a : (");
                try writeShapeTypeElem(w, key.d0, key.d1, a_elem);
                try w.writeAll(") -> ");
                try writeShapeType(w, key.d0, key.d1);
                try w.writeByte('\n');
            }
            try w.writeAll("    %idx = stablehlo.iota dim = 1 : tensor<");
            try w.writeUsize(key.d0);
            try w.writeByte('x');
            try w.writeUsize(key.d1);
            try w.writeAll("xi32>\n    %iv = stablehlo.constant dense<");
            try w.writeAll(init_lit);
            try w.writeAll("> : tensor<f32>\n    %ii = stablehlo.constant dense<0> : tensor<i32>\n    %0:2 = \"stablehlo.reduce\"(%a, %idx, %iv, %ii) ({\n    ^bb0(%av: tensor<f32>, %ai: tensor<i32>, %bv: tensor<f32>, %bi: tensor<i32>):\n      %gt = stablehlo.compare ");
            try w.writeAll(cmp_dir);
            try w.writeAll(", %av, %bv, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n      %eq = stablehlo.compare EQ, %av, %bv, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>\n      %lti = stablehlo.compare LT, %ai, %bi, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>\n      %tie = stablehlo.and %eq, %lti : tensor<i1>\n      %pick = stablehlo.or %gt, %tie : tensor<i1>\n      %rv = stablehlo.select %pick, %av, %bv : tensor<i1>, tensor<f32>\n      %ri = stablehlo.select %pick, %ai, %bi : tensor<i1>, tensor<i32>\n      \"stablehlo.return\"(%rv, %ri) : (tensor<f32>, tensor<i32>) -> ()\n    }) {dimensions = array<i64: 1>} : (");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(", tensor<");
            try w.writeUsize(key.d0);
            try w.writeByte('x');
            try w.writeUsize(key.d1);
            try w.writeAll("xi32>, tensor<f32>, tensor<i32>) -> (");
            try writeShapeType(w, key.d0, 0);
            try w.writeAll(", tensor<");
            try w.writeUsize(key.d0);
            try w.writeAll("xi32>)\n    return %0#1 : tensor<");
            try w.writeUsize(key.d0);
            try w.writeAll("xi32>\n  }\n}\n");
        },
        .broadcast2d => {
            const op_name = binaryOpName(key.op) orelse return error.InvalidOp;
            const by_row = (key.flags & 1) != 0;
            const swap = (key.flags & 2) != 0;
            const adt = (key.flags >> 2) & 3;
            const vdt = (key.flags >> 4) & 3;
            const a_elem: []const u8 = if (adt == 2) "bf16" else if (adt == 1) "f16" else "f32";
            const v_elem: []const u8 = if (vdt == 2) "bf16" else if (vdt == 1) "f16" else "f32";
            const v_len = if (by_row) key.d1 else key.d0;
            try w.writeAll(if (adt != 0) "module @kiwi {\n  func.func public @main(%raw_a: " else "module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeTypeElem(w, key.d0, key.d1, a_elem);
            try w.writeAll(if (vdt != 0) ", %raw_v: " else ", %v: ");
            try writeShapeTypeElem(w, v_len, 0, v_elem);
            try w.writeAll(") -> ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll(" {\n");
            if (adt != 0) {
                try w.writeAll("    %a = stablehlo.convert %raw_a : (");
                try writeShapeTypeElem(w, key.d0, key.d1, a_elem);
                try w.writeAll(") -> ");
                try writeShapeType(w, key.d0, key.d1);
                try w.writeByte('\n');
            }
            if (vdt != 0) {
                try w.writeAll("    %v = stablehlo.convert %raw_v : (");
                try writeShapeTypeElem(w, v_len, 0, v_elem);
                try w.writeAll(") -> ");
                try writeShapeType(w, v_len, 0);
                try w.writeByte('\n');
            }
            try w.writeAll("    %vb = stablehlo.broadcast_in_dim %v, dims = [");
            try w.writeByte(if (by_row) '1' else '0');
            try w.writeAll("] : (");
            try writeShapeType(w, v_len, 0);
            try w.writeAll(") -> ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n    %0 = ");
            try w.writeAll(op_name);
            try w.writeAll(if (swap) " %vb, %a : " else " %a, %vb : ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n    return %0 : ");
            try writeShapeType(w, key.d0, key.d1);
            try w.writeAll("\n  }\n}\n");
        },
        .matmul_batched => {
            const batch = key.d3;
            const m = key.d0;
            const n = key.d1;
            const k = key.d2;
            const trans_a = (key.flags & 1) != 0;
            const trans_b = (key.flags & 2) != 0;
            const a_r = if (trans_a) k else m;
            const a_c = if (trans_a) m else k;
            const b_r = if (trans_b) n else k;
            const b_c = if (trans_b) k else n;
            const elem_str: []const u8 = switch (key.op) {
                1 => "f16",
                2 => "bf16",
                else => "f32",
            };
            // Accept 2D-flattened (batch*r, c) inputs & produce (batch*m, n) output so chained row/fused ops hit the resident TPU buffer directly!
            try w.writeAll("module @kiwi {\n  func.func public @main(%a: ");
            try writeShapeTypeElem(w, batch * a_r, a_c, elem_str);
            try w.writeAll(", %b: ");
            try writeShapeTypeElem(w, batch * b_r, b_c, elem_str);
            try w.writeAll(") -> ");
            try writeShapeTypeElem(w, batch * m, n, elem_str);
            try w.writeAll(" {\n    %a3 = stablehlo.reshape %a : (");
            try writeShapeTypeElem(w, batch * a_r, a_c, elem_str);
            try w.writeAll(") -> ");
            try writeShapeTypeElem3D(w, batch, a_r, a_c, elem_str);
            try w.writeAll("\n    %b3 = stablehlo.reshape %b : (");
            try writeShapeTypeElem(w, batch * b_r, b_c, elem_str);
            try w.writeAll(") -> ");
            try writeShapeTypeElem3D(w, batch, b_r, b_c, elem_str);
            try w.writeAll("\n    %c3 = stablehlo.dot_general %a3, %b3, batching_dims = [0] x [0], contracting_dims = [");
            try w.writeByte(if (trans_a) '1' else '2');
            try w.writeAll("] x [");
            try w.writeByte(if (trans_b) '2' else '1');
            if (key.op == 0) {
                try w.writeAll("], precision = [HIGH, HIGH] : (");
            } else {
                try w.writeAll("] : (");
            }
            try writeShapeTypeElem3D(w, batch, a_r, a_c, elem_str);
            try w.writeAll(", ");
            try writeShapeTypeElem3D(w, batch, b_r, b_c, elem_str);
            try w.writeAll(") -> ");
            try writeShapeTypeElem3D(w, batch, m, n, elem_str);
            try w.writeAll("\n    %0 = stablehlo.reshape %c3 : (");
            try writeShapeTypeElem3D(w, batch, m, n, elem_str);
            try w.writeAll(") -> ");
            try writeShapeTypeElem(w, batch * m, n, elem_str);
            try w.writeAll("\n    return %0 : ");
            try writeShapeTypeElem(w, batch * m, n, elem_str);
            try w.writeAll("\n  }\n}\n");
        },
    }

    return w.getWritten();
}

fn binaryOpName(op: u8) ?[]const u8 {
    return switch (op) {
        0 => "stablehlo.add",
        1 => "stablehlo.subtract",
        2 => "stablehlo.multiply",
        3 => "stablehlo.divide",
        4 => "stablehlo.minimum",
        5 => "stablehlo.maximum",
        else => null,
    };
}

/// Emits ONE self-contained StableHLO MLIR module for a fused `FusedPlan` DAG (+ optional reduction),
/// letting OpenXLA fuse every elementwise op + reduction into a single VMEM-resident TPU program!
pub fn emitFusedStableHlo(
    buf: []u8,
    plan: *const fusion_mod.FusedPlan,
    scalar_mask: u8,
    bcast_axis0_mask: u8,
    dtype_bits: u16,
    d0: usize,
    d1: usize,
) ![]u8 {
    var w_val = BufWriter{ .buf = buf };
    const w = &w_val;

    try w.writeAll("module @kiwi {\n  func.func public @main(");
    var first_arg = true;
    var num_packed_scalars: usize = plan.num_consts;
    for (0..plan.num_inputs) |ii| {
        if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
            num_packed_scalars += 1;
            continue;
        }
        if (!first_arg) try w.writeAll(", ");
        first_arg = false;
        const dt_code: u16 = (dtype_bits >> @intCast(ii * 2)) & 3;
        const elem_str: []const u8 = if (dt_code == 2) "bf16" else if (dt_code == 1) "f16" else "f32";
        try w.writeAll(if (dt_code != 0) "%raw_in" else "%in");
        try w.writeUsize(ii);
        try w.writeAll(": ");
        const in_d1: usize = if ((bcast_axis0_mask & (@as(u8, 1) << @intCast(ii))) != 0) 0 else d1;
        try writeShapeTypeElem(w, d0, in_d1, elem_str);
    }
    if (num_packed_scalars == 1) {
        if (!first_arg) try w.writeAll(", ");
        try w.writeAll("%kpack: tensor<f32>");
    } else if (num_packed_scalars > 1) {
        if (!first_arg) try w.writeAll(", ");
        try w.writeAll("%kpack: tensor<");
        try w.writeUsize(num_packed_scalars);
        try w.writeAll("xf32>");
    }
    try w.writeAll(") -> ");
    const out_elem_str: []const u8 = if (plan.reduce == .none and plan.out_dtype == .f16)
        "f16"
    else if (plan.reduce == .none and plan.out_dtype == .bf16)
        "bf16"
    else
        "f32";
    if (plan.reduce == .none) {
        try writeShapeTypeElem(w, d0, d1, out_elem_str);
    } else {
        try w.writeAll("tensor<f32>");
    }
    try w.writeAll(" {\n");
    if (dtype_bits != 0) {
        for (0..plan.num_inputs) |ii| {
            if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) continue;
            const dt_code: u16 = (dtype_bits >> @intCast(ii * 2)) & 3;
            if (dt_code == 0) continue;
            const elem_str: []const u8 = if (dt_code == 2) "bf16" else "f16";
            const in_d1: usize = if ((bcast_axis0_mask & (@as(u8, 1) << @intCast(ii))) != 0) 0 else d1;
            try w.writeAll("    %in");
            try w.writeUsize(ii);
            try w.writeAll(" = stablehlo.convert %raw_in");
            try w.writeUsize(ii);
            try w.writeAll(" : (");
            try writeShapeTypeElem(w, d0, in_d1, elem_str);
            try w.writeAll(") -> ");
            try writeShapeType(w, d0, in_d1);
            try w.writeByte('\n');
        }
    }

    if (num_packed_scalars > 0) {
        var kslot: usize = 0;
        for (0..plan.num_inputs) |ii| {
            if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) == 0) continue;
            if (num_packed_scalars == 1) {
                try w.writeAll("    %in");
                try w.writeUsize(ii);
                try w.writeAll(" = stablehlo.reshape %kpack : (tensor<f32>) -> tensor<f32>\n");
            } else {
                try w.writeAll("    %ks");
                try w.writeUsize(kslot);
                try w.writeAll(" = \"stablehlo.slice\"(%kpack) {limit_indices = array<i64: ");
                try w.writeUsize(kslot + 1);
                try w.writeAll(">, start_indices = array<i64: ");
                try w.writeUsize(kslot);
                try w.writeAll(">, strides = array<i64: 1>} : (tensor<");
                try w.writeUsize(num_packed_scalars);
                try w.writeAll("xf32>) -> tensor<1xf32>\n    %in");
                try w.writeUsize(ii);
                try w.writeAll(" = stablehlo.reshape %ks");
                try w.writeUsize(kslot);
                try w.writeAll(" : (tensor<1xf32>) -> tensor<f32>\n");
            }
            kslot += 1;
        }
        for (0..plan.num_consts) |ci| {
            if (num_packed_scalars == 1) {
                try w.writeAll("    %c");
                try w.writeUsize(ci);
                try w.writeAll(" = stablehlo.reshape %kpack : (tensor<f32>) -> tensor<f32>\n");
            } else {
                try w.writeAll("    %ks");
                try w.writeUsize(kslot);
                try w.writeAll(" = \"stablehlo.slice\"(%kpack) {limit_indices = array<i64: ");
                try w.writeUsize(kslot + 1);
                try w.writeAll(">, start_indices = array<i64: ");
                try w.writeUsize(kslot);
                try w.writeAll(">, strides = array<i64: 1>} : (tensor<");
                try w.writeUsize(num_packed_scalars);
                try w.writeAll("xf32>) -> tensor<1xf32>\n    %c");
                try w.writeUsize(ci);
                try w.writeAll(" = stablehlo.reshape %ks");
                try w.writeUsize(kslot);
                try w.writeAll(" : (tensor<1xf32>) -> tensor<f32>\n");
            }
            kslot += 1;
        }
    }

    for (0..plan.node_count) |ni| {
        const node = plan.nodes[ni];
        if (node.op == .fill) {
            try w.writeAll("    %nan");
            try w.writeUsize(ni);
            try w.writeAll(" = stablehlo.compare NE, %v");
            try w.writeUsize(node.b);
            try w.writeAll(", %v");
            try w.writeUsize(node.b);
            try w.writeAll(", FLOAT : (");
            try writeShapeType(w, d0, d1);
            try w.writeAll(", ");
            try writeShapeType(w, d0, d1);
            try w.writeAll(") -> ");
            try writeShapeTypeElem(w, d0, d1, "i1");
            try w.writeAll("\n    %v");
            try w.writeUsize(ni);
            try w.writeAll(" = stablehlo.select %nan");
            try w.writeUsize(ni);
            try w.writeAll(", %v");
            try w.writeUsize(node.a);
            try w.writeAll(", %v");
            try w.writeUsize(node.b);
            try w.writeAll(" : ");
            try writeShapeTypeElem(w, d0, d1, "i1");
            try w.writeAll(", ");
            try writeShapeType(w, d0, d1);
            try w.writeByte('\n');
            continue;
        }
        try w.writeAll("    %v");
        try w.writeUsize(ni);
        try w.writeAll(" = ");
        switch (node.op) {
            .const_f64 => {
                try w.writeAll("stablehlo.broadcast_in_dim %c");
                try w.writeUsize(node.a);
                try w.writeAll(", dims = [] : (tensor<f32>) -> ");
                try writeShapeType(w, d0, d1);
            },
            .input => {
                const ii = node.a;
                if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                    try w.writeAll("stablehlo.broadcast_in_dim %in");
                    try w.writeUsize(ii);
                    try w.writeAll(", dims = [] : (tensor<f32>) -> ");
                    try writeShapeType(w, d0, d1);
                } else if ((bcast_axis0_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                    try w.writeAll("stablehlo.broadcast_in_dim %in");
                    try w.writeUsize(ii);
                    try w.writeAll(", dims = [0] : (");
                    try writeShapeType(w, d0, 0);
                    try w.writeAll(") -> ");
                    try writeShapeType(w, d0, d1);
                } else {
                    // Identity copy via add with nothing? No, emit direct reference using stablehlo.copy or alias!
                    // StableHLO has no bare alias op, so use zero-cost `stablehlo.reshape` (no-op in XLA!).
                    try w.writeAll("stablehlo.reshape %in");
                    try w.writeUsize(ii);
                    try w.writeAll(" : (");
                    try writeShapeType(w, d0, d1);
                    try w.writeAll(") -> ");
                    try writeShapeType(w, d0, d1);
                }
            },
            .add, .sub, .mul, .div, .min, .max => {
                const op_name: []const u8 = switch (node.op) {
                    .add => "stablehlo.add",
                    .sub => "stablehlo.subtract",
                    .mul => "stablehlo.multiply",
                    .div => "stablehlo.divide",
                    .min => "stablehlo.minimum",
                    .max => "stablehlo.maximum",
                    else => unreachable,
                };
                try w.writeAll(op_name);
                try w.writeAll(" %v");
                try w.writeUsize(node.a);
                try w.writeAll(", %v");
                try w.writeUsize(node.b);
                try w.writeAll(" : ");
                try writeShapeType(w, d0, d1);
            },
            .neg, .exp, .log, .sin, .cos, .tanh, .sqrt => {
                const op_name: []const u8 = switch (node.op) {
                    .neg => "stablehlo.negate",
                    .exp => "stablehlo.exponential",
                    .log => "stablehlo.log",
                    .sin => "stablehlo.sine",
                    .cos => "stablehlo.cosine",
                    .tanh => "stablehlo.tanh",
                    .sqrt => "stablehlo.sqrt",
                    else => unreachable,
                };
                try w.writeAll(op_name);
                try w.writeAll(" %v");
                try w.writeUsize(node.a);
                try w.writeAll(" : ");
                try writeShapeType(w, d0, d1);
            },
            .fill => unreachable,
            else => unreachable,
        }
        try w.writeByte('\n');
    }

    const root_ni = plan.node_count - 1;
    if (plan.reduce == .none) {
        if (plan.out_dtype == .f16 or plan.out_dtype == .bf16) {
            try w.writeAll("    %out_c = stablehlo.convert %v");
            try w.writeUsize(root_ni);
            try w.writeAll(" : (");
            try writeShapeType(w, d0, d1);
            try w.writeAll(") -> ");
            try writeShapeTypeElem(w, d0, d1, out_elem_str);
            try w.writeAll("\n    return %out_c : ");
            try writeShapeTypeElem(w, d0, d1, out_elem_str);
            try w.writeAll("\n  }\n}\n");
            return w.getWritten();
        }
        try w.writeAll("    return %v");
        try w.writeUsize(root_ni);
        try w.writeAll(" : ");
        try writeShapeType(w, d0, d1);
        try w.writeAll("\n  }\n}\n");
        return w.getWritten();
    }

    const init_lit = switch (plan.reduce) {
        .sum => "0.000000e+00",
        .min => "0x7F800000",
        .max => "0xFF800000",
        .none => unreachable,
    };
    const comb = switch (plan.reduce) {
        .sum => "stablehlo.add",
        .min => "stablehlo.minimum",
        .max => "stablehlo.maximum",
        .none => unreachable,
    };
    try w.writeAll("    %cst = stablehlo.constant dense<");
    try w.writeAll(init_lit);
    try w.writeAll("> : tensor<f32>\n    %res = \"stablehlo.reduce\"(%v");
    try w.writeUsize(root_ni);
    try w.writeAll(", %cst) ({\n    ^bb0(%x: tensor<f32>, %y: tensor<f32>):\n      %r = ");
    try w.writeAll(comb);
    try w.writeAll(" %x, %y : tensor<f32>\n      \"stablehlo.return\"(%r) : (tensor<f32>) -> ()\n    }) {dimensions = array<i64: ");
    try w.writeAll(if (d1 == 0) "0" else "0, 1");
    try w.writeAll(">} : (");
    try writeShapeType(w, d0, d1);
    try w.writeAll(", tensor<f32>) -> tensor<f32>\n    return %res : tensor<f32>\n  }\n}\n");
    return w.getWritten();
}

// =============================================================================
// Runtime PJRT TPU Context (x86_64-linux only)
// =============================================================================

const ResidencyEntry = struct {
    buf: *PJRT_Buffer,
    bytes: usize,
    d0: usize,
    d1: usize,
    owner: *TpuContext,
};

var g_residency_lock: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
var g_residency: std.AutoHashMapUnmanaged(*const DenseHeader, ResidencyEntry) = .{};

fn lockResidency() void {
    while (g_residency_lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn unlockResidency() void {
    g_residency_lock.store(false, .release);
}

fn tpuSyncHook(dense: *const DenseHeader) void {
    if (comptime !is_tpu_host) return;
    lockResidency();
    const entry_opt = g_residency.get(dense);
    unlockResidency();
    if (entry_opt) |e| {
        const dst_ptr: [*]u8 = @constCast(dense.rawBytesConst() + heap_mod.dense_payload_offset);
        _ = e.owner.copyToHost(e.buf, dst_ptr, e.bytes, e.d1 != 0);
    }
    @constCast(&dense.header.flags).gpu_dirty = false;
}

fn tpuDropHook(dense: *const DenseHeader) void {
    if (comptime !is_tpu_host) return;
    lockResidency();
    const removed = g_residency.fetchRemove(dense);
    unlockResidency();
    @constCast(&dense.header.flags).gpu_cached = false;
    @constCast(&dense.header.flags).gpu_dirty = false;
    if (removed) |kv| {
        kv.value.owner.destroyBuffer(kv.value.buf);
    }
}

fn denseShape2D(dense: *const DenseHeader, n: usize) struct { d0: usize, d1: usize } {
    if (dense.header.rank == 2) {
        var s_buf: [1]usize = undefined;
        const dims = dense.dimsSlice(&s_buf);
        if (dims.len == 2 and dims[0] * dims[1] == n) {
            return .{ .d0 = dims[0], .d1 = dims[1] };
        }
    }
    return .{ .d0 = n, .d1 = 0 };
}

extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;

fn tpuHardwarePresent() bool {
    if (comptime !is_tpu_host) return false;
    if (std.c.getenv("KIWI_TPU")) |v| {
        if (v[0] == '0' and v[1] == 0) return false;
    }
    if (std.c.getenv("TPU_LIBRARY_PATH") != null) return true;
    if (std.c.getenv("PJRT_TPU_PATH") != null) return true;
    if (std.c.getenv("COLAB_TPU_ADDR") != null) return true;
    if (std.c.getenv("TPU_NAME") != null) return true;
    if (access("/dev/accel0", 0) == 0) return true;
    if (access("/dev/vfio/0", 0) == 0) return true;
    return false;
}

pub const TpuContext = struct {
    allocator: std.mem.Allocator,
    lib_handle: ?*anyopaque = null,
    api: *const PJRT_Api = undefined,
    client: *PJRT_Client = undefined,
    device: *PJRT_Device = undefined,
    num_devices: usize = 1,
    exec_cache: std.AutoHashMapUnmanaged(ExecKey, *PJRT_LoadedExecutable) = .{},
    fused_exec_cache: std.AutoHashMapUnmanaged(FusedTpuKey, *PJRT_LoadedExecutable) = .{},
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    matmul_min_ops: usize = default_matmul_min_ops,
    unary_min_len: usize = default_unary_min_len,

    pub fn backendLabel(_: *const TpuContext) []const u8 {
        return "tpu";
    }

    pub fn matmulMinOps(self: *const TpuContext, comptime T: type) usize {
        if (T == f64) return std.math.maxInt(usize); // TPU MXU is f32/bf16; keep f64 on CPU BLAS
        return self.matmul_min_ops;
    }

    pub fn init(allocator: std.mem.Allocator) ?*TpuContext {
        if (comptime !is_tpu_host) return null;
        if (!tpuHardwarePresent()) return null;

        const handle = openLibTpu() orelse return null;
        const sym = std.c.dlsym(handle, "GetPjrtApi") orelse {
            _ = std.c.dlclose(handle);
            return null;
        };
        const get_api: GetPjrtApiFn = @ptrCast(@alignCast(sym));
        const api = get_api() orelse {
            _ = std.c.dlclose(handle);
            return null;
        };

        // Required core PJRT function pointers.
        if (api.PJRT_Client_Create == null or
            api.PJRT_Client_Destroy == null or
            api.PJRT_Client_AddressableDevices == null or
            api.PJRT_Client_Compile == null or
            api.PJRT_Client_BufferFromHostBuffer == null or
            api.PJRT_LoadedExecutable_Execute == null or
            api.PJRT_LoadedExecutable_Destroy == null or
            api.PJRT_Buffer_Destroy == null or
            api.PJRT_Buffer_ToHostBuffer == null or
            api.PJRT_Event_Await == null or
            api.PJRT_Event_Destroy == null)
        {
            _ = std.c.dlclose(handle);
            return null;
        }

        // One-time plugin init (ignore error if already initialized in this process).
        if (api.PJRT_Plugin_Initialize) |init_fn| {
            var init_args = PJRT_Plugin_Initialize_Args{};
            if (init_fn(&init_args)) |err| destroyError(api, err);
        }

        var create_args = PJRT_Client_Create_Args{};
        if (api.PJRT_Client_Create.?(&create_args)) |err| {
            destroyError(api, err);
            // Never dlclose(libtpu.so): PJRT_Plugin_Initialize starts background threads.
            return null;
        }
        const client = create_args.client orelse return null;

        var dev_args = PJRT_Client_AddressableDevices_Args{ .client = client };
        if (api.PJRT_Client_AddressableDevices.?(&dev_args)) |err| {
            destroyError(api, err);
            var dargs = PJRT_Client_Destroy_Args{ .client = client };
            if (api.PJRT_Client_Destroy.?(&dargs)) |e2| destroyError(api, e2);
            return null;
        }
        if (dev_args.num_addressable_devices == 0 or dev_args.addressable_devices == null) {
            var dargs = PJRT_Client_Destroy_Args{ .client = client };
            if (api.PJRT_Client_Destroy.?(&dargs)) |e2| destroyError(api, e2);
            return null;
        }
        const device = dev_args.addressable_devices.?[0] orelse {
            var dargs = PJRT_Client_Destroy_Args{ .client = client };
            if (api.PJRT_Client_Destroy.?(&dargs)) |e2| destroyError(api, e2);
            return null;
        };

        const ctx = allocator.create(TpuContext) catch {
            var dargs = PJRT_Client_Destroy_Args{ .client = client };
            if (api.PJRT_Client_Destroy.?(&dargs)) |e2| destroyError(api, e2);
            return null;
        };
        ctx.* = .{
            .allocator = allocator,
            .lib_handle = handle,
            .api = api,
            .client = client,
            .device = device,
            .num_devices = dev_args.num_addressable_devices,
        };
        ctx.populateDeviceName();
        heap_mod.gpu_sync_fn = &tpuSyncHook;
        heap_mod.gpu_drop_fn = &tpuDropHook;
        return ctx;
    }

    fn openLibTpu() ?*anyopaque {
        const flags: std.c.RTLD = .{ .NOW = true, .GLOBAL = true };
        if (std.c.getenv("TPU_LIBRARY_PATH")) |p| {
            if (std.c.dlopen(p, flags)) |h| return h;
        }
        if (std.c.getenv("PJRT_TPU_PATH")) |p| {
            if (std.c.dlopen(p, flags)) |h| return h;
        }
        const candidates = [_][*:0]const u8{
            "libtpu.so",
            "/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so",
            "/usr/local/lib/python3.12/dist-packages/libtpu/libtpu.so",
            "/usr/local/lib/python3.11/dist-packages/libtpu/libtpu.so",
            "/usr/local/lib/python3.10/dist-packages/libtpu/libtpu.so",
            "/usr/local/lib/python3.12/site-packages/libtpu/libtpu.so",
            "/usr/local/lib/python3.11/site-packages/libtpu/libtpu.so",
        };
        for (candidates) |cand| {
            if (std.c.dlopen(cand, flags)) |h| return h;
        }
        return null;
    }

    fn populateDeviceName(self: *TpuContext) void {
        var kind: []const u8 = "Cloud TPU";
        if (self.api.PJRT_Device_GetDescription) |get_desc| {
            if (self.api.PJRT_DeviceDescription_Kind) |get_kind| {
                var da = PJRT_Device_GetDescription_Args{ .device = self.device };
                if (get_desc(&da)) |err| {
                    destroyError(self.api, err);
                } else if (da.device_description) |desc| {
                    var ka = PJRT_DeviceDescription_Kind_Args{ .device_description = desc };
                    if (get_kind(&ka)) |err| {
                        destroyError(self.api, err);
                    } else if (ka.device_kind) |kp| {
                        if (ka.device_kind_size > 0) kind = kp[0..ka.device_kind_size];
                    }
                }
            }
        }
        var nw = BufWriter{ .buf = &self.name_buf };
        nw.writeAll(kind) catch {};
        nw.writeAll(" x") catch {};
        nw.writeUsize(self.num_devices) catch {};
        self.name_len = nw.pos;
    }

    pub fn deviceName(self: *const TpuContext) []const u8 {
        if (self.name_len > 0) return self.name_buf[0..self.name_len];
        return "Cloud TPU";
    }

    pub fn deinit(self: *TpuContext) void {
        if (comptime !is_tpu_host) return;
        // Drop any resident buffers owned by this context.
        lockResidency();
        var to_remove: [64]*const DenseHeader = undefined;
        while (true) {
            var count: usize = 0;
            var it = g_residency.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.owner == self) {
                    to_remove[count] = kv.key_ptr.*;
                    count += 1;
                    if (count == to_remove.len) break;
                }
            }
            if (count == 0) break;
            for (to_remove[0..count]) |k| {
                if (g_residency.fetchRemove(k)) |removed| {
                    @constCast(&k.header.flags).gpu_cached = false;
                    @constCast(&k.header.flags).gpu_dirty = false;
                    self.destroyBuffer(removed.value.buf);
                }
            }
        }
        if (g_residency.count() == 0) {
            g_residency.deinit(std.heap.c_allocator);
            g_residency = .{};
        }
        unlockResidency();

        var exec_it = self.exec_cache.valueIterator();
        while (exec_it.next()) |exec_ptr| {
            var args = PJRT_LoadedExecutable_Destroy_Args{ .executable = exec_ptr.* };
            if (self.api.PJRT_LoadedExecutable_Destroy.?(&args)) |err| destroyError(self.api, err);
        }
        self.exec_cache.deinit(self.allocator);

        var fexec_it = self.fused_exec_cache.valueIterator();
        while (fexec_it.next()) |exec_ptr| {
            var args = PJRT_LoadedExecutable_Destroy_Args{ .executable = exec_ptr.* };
            if (self.api.PJRT_LoadedExecutable_Destroy.?(&args)) |err| destroyError(self.api, err);
        }
        self.fused_exec_cache.deinit(self.allocator);

        var cargs = PJRT_Client_Destroy_Args{ .client = self.client };
        if (self.api.PJRT_Client_Destroy.?(&cargs)) |err| destroyError(self.api, err);

        // Note: intentionally keep libtpu.so mapped (XLA background threads may outlive client destroy).
        self.allocator.destroy(self);
    }

    fn destroyError(api: *const PJRT_Api, err: *PJRT_Error) void {
        if (std.c.getenv("KIWI_TPU_DEBUG") != null) {
            if (api.PJRT_Error_Message) |msg_fn| {
                var ma = PJRT_Error_Message_Args{ .error_ptr = err };
                msg_fn(&ma);
                if (ma.message) |mp| {
                    _ = std.c.write(2, "[kiwi-tpu] ", 11);
                    _ = std.c.write(2, mp, ma.message_size);
                    _ = std.c.write(2, "\n", 1);
                }
            }
        }
        if (api.PJRT_Error_Destroy) |f| {
            var args = PJRT_Error_Destroy_Args{ .error_ptr = err };
            f(&args);
        }
    }

    fn awaitAndDestroyEvent(self: *TpuContext, ev: ?*PJRT_Event) bool {
        const e = ev orelse return true;
        var ok = true;
        var await_args = PJRT_Event_Await_Args{ .event = e };
        if (self.api.PJRT_Event_Await.?(&await_args)) |err| {
            destroyError(self.api, err);
            ok = false;
        }
        var destroy_args = PJRT_Event_Destroy_Args{ .event = e };
        if (self.api.PJRT_Event_Destroy.?(&destroy_args)) |err| destroyError(self.api, err);
        return ok;
    }

    fn destroyBuffer(self: *TpuContext, buf: *PJRT_Buffer) void {
        var args = PJRT_Buffer_Destroy_Args{ .buffer = buf };
        if (self.api.PJRT_Buffer_Destroy.?(&args)) |err| destroyError(self.api, err);
    }

    fn copyToHost(self: *TpuContext, buf: *PJRT_Buffer, dst: [*]u8, bytes: usize, is_2d: bool) bool {
        // Request explicit row-major host layout for 2D buffers (minor_to_major = [1, 0])
        // so XLA unpacks TPU tiled/column-major device layouts into contiguous C order.
        const m2m_2d = [_]i64{ 1, 0 };
        var layout = PJRT_Buffer_MemoryLayout{
            .tiled = .{
                .minor_to_major = &m2m_2d,
                .minor_to_major_size = m2m_2d.len,
            },
            .type = 0,
        };
        var args = PJRT_Buffer_ToHostBuffer_Args{
            .src = buf,
            .host_layout = if (is_2d) &layout else null,
            .dst = dst,
            .dst_size = bytes,
        };
        if (self.api.PJRT_Buffer_ToHostBuffer.?(&args)) |err| {
            destroyError(self.api, err);
            return false;
        }
        return self.awaitAndDestroyEvent(args.event);
    }

    fn uploadBufferTyped(self: *TpuContext, buf_type: c_int, data: *const anyopaque, dims: []const i64) ?*PJRT_Buffer {
        var args = PJRT_Client_BufferFromHostBuffer_Args{
            .client = self.client,
            .data = data,
            .type = buf_type,
            .dims = if (dims.len > 0) dims.ptr else null,
            .num_dims = dims.len,
            .host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
            .device = self.device,
        };
        if (self.api.PJRT_Client_BufferFromHostBuffer.?(&args)) |err| {
            destroyError(self.api, err);
            return null;
        }
        if (!self.awaitAndDestroyEvent(args.done_with_host_buffer)) {
            if (args.buffer) |b| self.destroyBuffer(b);
            return null;
        }
        return args.buffer;
    }

    fn uploadBuffer(self: *TpuContext, data: *const anyopaque, dims: []const i64) ?*PJRT_Buffer {
        return self.uploadBufferTyped(PJRT_Buffer_Type_F32, data, dims);
    }

    fn ensureResidentTyped(self: *TpuContext, buf_type: c_int, elem_bytes: usize, dense: *const DenseHeader, d0: usize, d1: usize) ?*PJRT_Buffer {
        const bytes = dense.len * elem_bytes;
        if (dense.header.flags.gpu_cached) {
            lockResidency();
            const existing = g_residency.get(dense);
            unlockResidency();
            if (existing) |e| {
                if (e.owner == self and e.d0 == d0 and e.d1 == d1 and e.bytes == bytes) return e.buf;
                // Shape view mismatch (e.g. 1D vs 2D): sync host and re-upload cleanly.
                if (dense.header.flags.gpu_dirty) tpuSyncHook(dense);
            }
        }
        var dims_buf: [2]i64 = .{ @intCast(d0), @intCast(d1) };
        const dims: []const i64 = if (d1 == 0) dims_buf[0..1] else dims_buf[0..2];
        const src_ptr: [*]const u8 = dense.rawBytesConst() + heap_mod.dense_payload_offset;
        const buf = self.uploadBufferTyped(buf_type, src_ptr, dims) orelse return null;

        lockResidency();
        const prev = g_residency.fetchPut(std.heap.c_allocator, dense, .{
            .buf = buf,
            .bytes = bytes,
            .d0 = d0,
            .d1 = d1,
            .owner = self,
        }) catch {
            unlockResidency();
            self.destroyBuffer(buf);
            return null;
        };
        unlockResidency();
        if (prev) |p| p.value.owner.destroyBuffer(p.value.buf);
        @constCast(&dense.header.flags).gpu_cached = true;
        return buf;
    }

    fn ensureResident(self: *TpuContext, dense: *const DenseHeader, d0: usize, d1: usize) ?*PJRT_Buffer {
        return self.ensureResidentTyped(PJRT_Buffer_Type_F32, @sizeOf(f32), dense, d0, d1);
    }

    fn attachResidentOutput(self: *TpuContext, out: *DenseHeader, buf: *PJRT_Buffer, bytes: usize, d0: usize, d1: usize) bool {
        lockResidency();
        const prev = g_residency.fetchPut(std.heap.c_allocator, out, .{
            .buf = buf,
            .bytes = bytes,
            .d0 = d0,
            .d1 = d1,
            .owner = self,
        }) catch {
            unlockResidency();
            self.destroyBuffer(buf);
            return false;
        };
        unlockResidency();
        if (prev) |p| p.value.owner.destroyBuffer(p.value.buf);
        out.header.flags.gpu_cached = true;
        out.header.flags.gpu_dirty = true;
        return true;
    }

    fn getOrCompile(self: *TpuContext, key: ExecKey) ?*PJRT_LoadedExecutable {
        if (self.exec_cache.get(key)) |cached| return cached;

        var mlir_buf: [1024]u8 = undefined;
        const mlir = emitStableHlo(&mlir_buf, key) catch return null;
        const fmt = "mlir";
        const program = PJRT_Program{
            .code = mlir.ptr,
            .code_size = mlir.len,
            .format = fmt.ptr,
            .format_size = fmt.len,
        };
        var args = PJRT_Client_Compile_Args{
            .client = self.client,
            .program = &program,
            .compile_options = &minimal_compile_options,
            .compile_options_size = minimal_compile_options.len,
        };
        if (self.api.PJRT_Client_Compile.?(&args)) |err| {
            destroyError(self.api, err);
            return null;
        }
        const exec = args.executable orelse return null;
        self.exec_cache.put(self.allocator, key, exec) catch {
            var dargs = PJRT_LoadedExecutable_Destroy_Args{ .executable = exec };
            if (self.api.PJRT_LoadedExecutable_Destroy.?(&dargs)) |err| destroyError(self.api, err);
            return null;
        };
        return exec;
    }

    fn executeOne(self: *TpuContext, exec: *PJRT_LoadedExecutable, inputs: []const ?*PJRT_Buffer) ?*PJRT_Buffer {
        var opts = PJRT_ExecuteOptions{};
        const arg_lists = [_]?[*]const ?*PJRT_Buffer{inputs.ptr};
        var out_bufs = [_]?*PJRT_Buffer{null};
        const out_lists = [_]?[*]?*PJRT_Buffer{&out_bufs};
        var done_events = [_]?*PJRT_Event{null};

        var args = PJRT_LoadedExecutable_Execute_Args{
            .executable = exec,
            .options = &opts,
            .argument_lists = &arg_lists,
            .num_devices = 1,
            .num_args = inputs.len,
            .output_lists = &out_lists,
            .device_complete_events = &done_events,
            .execute_device = self.device,
        };
        if (self.api.PJRT_LoadedExecutable_Execute.?(&args)) |err| {
            destroyError(self.api, err);
            return null;
        }
        // Destroy event handle without stalling the host (PJRT pipelines device execution).
        if (done_events[0]) |ev| {
            var dargs = PJRT_Event_Destroy_Args{ .event = ev };
            if (self.api.PJRT_Event_Destroy.?(&dargs)) |err| destroyError(self.api, err);
        }
        return out_bufs[0];
    }

    pub fn unaryF32Resident(self: *TpuContext, op: UnaryOp, a_dense: *const DenseHeader, out_dense: *DenseHeader, n: usize) bool {
        if (comptime !is_tpu_host) return false;
        const sh = denseShape2D(a_dense, n);
        const exec = self.getOrCompile(.{ .kind = .unary, .op = @intFromEnum(op), .flags = 0, .d0 = sh.d0, .d1 = sh.d1, .d2 = 0 }) orelse return false;
        const a_buf = self.ensureResident(a_dense, sh.d0, sh.d1) orelse return false;
        const out_buf = self.executeOne(exec, &.{a_buf}) orelse return false;
        return self.attachResidentOutput(out_dense, out_buf, n * @sizeOf(f32), sh.d0, sh.d1);
    }

    pub fn binaryF32Resident(self: *TpuContext, op: u8, a_dense: *const DenseHeader, b_dense: *const DenseHeader, out_dense: *DenseHeader, n: usize) bool {
        if (comptime !is_tpu_host) return false;
        const sh = denseShape2D(a_dense, n);
        const exec = self.getOrCompile(.{ .kind = .binary, .op = op, .flags = 0, .d0 = sh.d0, .d1 = sh.d1, .d2 = 0 }) orelse return false;
        const a_buf = self.ensureResident(a_dense, sh.d0, sh.d1) orelse return false;
        const b_buf = self.ensureResident(b_dense, sh.d0, sh.d1) orelse return false;
        const out_buf = self.executeOne(exec, &.{ a_buf, b_buf }) orelse return false;
        return self.attachResidentOutput(out_dense, out_buf, n * @sizeOf(f32), sh.d0, sh.d1);
    }

    pub fn binaryScalarF32Resident(self: *TpuContext, op: u8, a_dense: *const DenseHeader, scalar: f32, swap: bool, out_dense: *DenseHeader, n: usize) bool {
        if (comptime !is_tpu_host) return false;
        const sh = denseShape2D(a_dense, n);
        const exec = self.getOrCompile(.{ .kind = .binary_scalar, .op = op, .flags = @intFromBool(swap), .d0 = sh.d0, .d1 = sh.d1, .d2 = 0 }) orelse return false;
        const a_buf = self.ensureResident(a_dense, sh.d0, sh.d1) orelse return false;
        var s_val: f32 = scalar;
        const s_buf = self.uploadBuffer(&s_val, &.{}) orelse return false;
        defer self.destroyBuffer(s_buf);
        const out_buf = self.executeOne(exec, &.{ a_buf, s_buf }) orelse return false;
        return self.attachResidentOutput(out_dense, out_buf, n * @sizeOf(f32), sh.d0, sh.d1);
    }

    pub fn reduceF32Resident(self: *TpuContext, rop: ReduceOp, a_dense: *const DenseHeader, n: usize) ?f32 {
        if (comptime !is_tpu_host) return null;
        if (n == 0) return null;
        const sh = denseShape2D(a_dense, n);
        const exec = self.getOrCompile(.{ .kind = .reduce, .op = @intFromEnum(rop), .flags = 0, .d0 = sh.d0, .d1 = sh.d1, .d2 = 0 }) orelse return null;
        const a_buf = self.ensureResident(a_dense, sh.d0, sh.d1) orelse return null;
        const out_buf = self.executeOne(exec, &.{a_buf}) orelse return null;
        defer self.destroyBuffer(out_buf);
        var host_val: f32 = 0;
        if (!self.copyToHost(out_buf, std.mem.asBytes(&host_val).ptr, @sizeOf(f32), false)) return null;
        return host_val;
    }

    pub fn matmulResident(
        self: *TpuContext,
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
        if (comptime !is_tpu_host or (T != f32 and T != f16 and T != u16)) return false;
        const op_code: u8 = if (comptime T == f16) 1 else if (comptime T == u16) 2 else 0;
        const buf_type: c_int = if (comptime T == f16) PJRT_Buffer_Type_F16 else if (comptime T == u16) PJRT_Buffer_Type_BF16 else PJRT_Buffer_Type_F32;
        const a_r = if (trans_a) k else m;
        const a_c = if (trans_a) m else k;
        const b_r = if (trans_b) n else k;
        const b_c = if (trans_b) k else n;
        const flags: u8 = @as(u8, @intFromBool(trans_a)) | (@as(u8, @intFromBool(trans_b)) << 1);
        const exec = self.getOrCompile(.{ .kind = .matmul, .op = op_code, .flags = flags, .d0 = m, .d1 = n, .d2 = k }) orelse return false;
        const a_buf = self.ensureResidentTyped(buf_type, @sizeOf(T), a_dense, a_r, a_c) orelse return false;
        const b_buf = self.ensureResidentTyped(buf_type, @sizeOf(T), b_dense, b_r, b_c) orelse return false;
        const out_buf = self.executeOne(exec, &.{ a_buf, b_buf }) orelse return false;
        return self.attachResidentOutput(out_dense, out_buf, m * n * @sizeOf(T), m, n);
    }

    pub fn matmulBatchedResident(
        self: *TpuContext,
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
        if (comptime !is_tpu_host or (T != f32 and T != f16 and T != u16)) return false;
        const op_code: u8 = if (comptime T == f16) 1 else if (comptime T == u16) 2 else 0;
        const buf_type: c_int = if (comptime T == f16) PJRT_Buffer_Type_F16 else if (comptime T == u16) PJRT_Buffer_Type_BF16 else PJRT_Buffer_Type_F32;
        const a_r = if (trans_a) k else m;
        const a_c = if (trans_a) m else k;
        const b_r = if (trans_b) n else k;
        const b_c = if (trans_b) k else n;
        const flags: u8 = @as(u8, @intFromBool(trans_a)) | (@as(u8, @intFromBool(trans_b)) << 1);
        const exec = self.getOrCompile(.{ .kind = .matmul_batched, .op = op_code, .flags = flags, .d0 = m, .d1 = n, .d2 = k, .d3 = batch }) orelse return false;
        const a_buf = self.ensureResidentTyped(buf_type, @sizeOf(T), a_dense, batch * a_r, a_c) orelse return false;
        const b_buf = self.ensureResidentTyped(buf_type, @sizeOf(T), b_dense, batch * b_r, b_c) orelse return false;
        const out_buf = self.executeOne(exec, &.{ a_buf, b_buf }) orelse return false;
        return self.attachResidentOutput(out_dense, out_buf, batch * m * n * @sizeOf(T), batch * m, n);
    }

    inline fn tpuDtCode(dt: heap_mod.DType) ?u8 {
        return switch (dt) {
            .f32 => 0,
            .f16 => 1,
            .bf16 => 2,
            else => null,
        };
    }

    fn ensureResidentAnyFloat(self: *TpuContext, dense: *const DenseHeader, d0: usize, d1: usize) ?*PJRT_Buffer {
        return switch (dense.header.dtype) {
            .f16 => self.ensureResidentTyped(PJRT_Buffer_Type_F16, 2, dense, d0, d1),
            .bf16 => self.ensureResidentTyped(PJRT_Buffer_Type_BF16, 2, dense, d0, d1),
            .f32 => self.ensureResident(dense, d0, d1),
            else => null,
        };
    }

    pub fn reduceRowsF32Resident(
        self: *TpuContext,
        rop: ReduceOp,
        a_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
    ) bool {
        if (comptime !is_tpu_host) return false;
        if (rows == 0 or cols == 0) return false;
        const adt = tpuDtCode(a_dense.header.dtype) orelse return false;
        const exec = self.getOrCompile(.{ .kind = .reduce_rows, .op = @intFromEnum(rop), .flags = adt << 2, .d0 = rows, .d1 = cols, .d2 = 0 }) orelse return false;
        const a_buf = self.ensureResidentAnyFloat(a_dense, rows, cols) orelse return false;
        const out_buf = self.executeOne(exec, &.{a_buf}) orelse return false;
        return self.attachResidentOutput(out_dense, out_buf, rows * @sizeOf(f32), rows, 0);
    }

    pub fn argmaxRowsF32Resident(
        self: *TpuContext,
        descending: bool,
        a_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
    ) bool {
        if (comptime !is_tpu_host) return false;
        if (rows == 0 or cols == 0) return false;
        const adt = tpuDtCode(a_dense.header.dtype) orelse return false;
        const exec = self.getOrCompile(.{ .kind = .argmax_rows, .op = 0, .flags = @as(u8, @intFromBool(descending)) | (adt << 2), .d0 = rows, .d1 = cols, .d2 = 0 }) orelse return false;
        const a_buf = self.ensureResidentAnyFloat(a_dense, rows, cols) orelse return false;
        const out_buf = self.executeOne(exec, &.{a_buf}) orelse return false;
        return self.attachResidentOutput(out_dense, out_buf, rows * @sizeOf(i32), rows, 0);
    }

    pub fn broadcast2DF32Resident(
        self: *TpuContext,
        op: u8,
        a_dense: *const DenseHeader,
        v_dense: *const DenseHeader,
        out_dense: *DenseHeader,
        rows: usize,
        cols: usize,
        by_row: bool,
        swap: bool,
    ) bool {
        if (comptime !is_tpu_host) return false;
        if (rows == 0 or cols == 0) return false;
        const adt = tpuDtCode(a_dense.header.dtype) orelse return false;
        const vdt = tpuDtCode(v_dense.header.dtype) orelse return false;
        const flags: u8 = @as(u8, @intFromBool(by_row)) | (@as(u8, @intFromBool(swap)) << 1) | (adt << 2) | (vdt << 4);
        const v_len = if (by_row) cols else rows;
        const exec = self.getOrCompile(.{ .kind = .broadcast2d, .op = op, .flags = flags, .d0 = rows, .d1 = cols, .d2 = 0 }) orelse return false;
        const a_buf = self.ensureResidentAnyFloat(a_dense, rows, cols) orelse return false;
        const v_buf = self.ensureResidentAnyFloat(v_dense, v_len, 0) orelse return false;
        const out_buf = self.executeOne(exec, &.{ a_buf, v_buf }) orelse return false;
        return self.attachResidentOutput(out_dense, out_buf, rows * cols * @sizeOf(f32), rows, cols);
    }

    fn getOrCompileFused(
        self: *TpuContext,
        plan: *const fusion_mod.FusedPlan,
        scalar_mask: u8,
        bcast_axis0_mask: u8,
        dtype_bits: u16,
        d0: usize,
        d1: usize,
    ) ?*PJRT_LoadedExecutable {
        const key = FusedTpuKey{
            .hash = plan.hash,
            .scalar_mask = scalar_mask,
            .bcast_axis0_mask = bcast_axis0_mask,
            .dtype_bits = dtype_bits,
            .d0 = d0,
            .d1 = d1,
        };
        if (self.fused_exec_cache.get(key)) |cached| return cached;

        var mlir_buf: [4096]u8 = undefined;
        const mlir = emitFusedStableHlo(&mlir_buf, plan, scalar_mask, bcast_axis0_mask, dtype_bits, d0, d1) catch return null;
        const fmt = "mlir";
        const program = PJRT_Program{
            .code = mlir.ptr,
            .code_size = mlir.len,
            .format = fmt.ptr,
            .format_size = fmt.len,
        };
        var args = PJRT_Client_Compile_Args{
            .client = self.client,
            .program = &program,
            .compile_options = &minimal_compile_options,
            .compile_options_size = minimal_compile_options.len,
        };
        if (self.api.PJRT_Client_Compile.?(&args)) |err| {
            destroyError(self.api, err);
            return null;
        }
        const exec = args.executable orelse return null;
        self.fused_exec_cache.put(self.allocator, key, exec) catch {
            var dargs = PJRT_LoadedExecutable_Destroy_Args{ .executable = exec };
            if (self.api.PJRT_LoadedExecutable_Destroy.?(&dargs)) |err| destroyError(self.api, err);
            return null;
        };
        return exec;
    }

    pub fn evalFusedF32Resident(
        self: *TpuContext,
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
        if (comptime !is_tpu_host) return .none;
        if (n == 0) return .none;
        const d0 = if (cols > 0 and rows * cols == n) rows else n;
        const d1 = if (cols > 0 and rows * cols == n) cols else 0;
        const dtype_bits = fusion_mod.packInputDTypeBits(plan.num_inputs, denses);
        const exec = self.getOrCompileFused(plan, scalar_mask, bcast_axis0_mask, dtype_bits, d0, d1) orelse return .none;

        var arg_bufs: [fusion_mod.max_inputs + 1]?*PJRT_Buffer = @splat(null);
        var packed_buf: ?*PJRT_Buffer = null;
        defer if (packed_buf) |b| self.destroyBuffer(b);

        var packed_vals: [fusion_mod.max_inputs + fusion_mod.max_nodes]f32 = undefined;
        var packed_len: usize = 0;

        var argc: usize = 0;
        for (0..plan.num_inputs) |ii| {
            if ((scalar_mask & (@as(u8, 1) << @intCast(ii))) != 0) {
                packed_vals[packed_len] = @floatCast(scalars[ii]);
                packed_len += 1;
                continue;
            }
            const d = denses[ii] orelse return .none;
            const in_d1: usize = if ((bcast_axis0_mask & (@as(u8, 1) << @intCast(ii))) != 0) 0 else d1;
            arg_bufs[argc] = switch (d.header.dtype) {
                .f16 => self.ensureResidentTyped(PJRT_Buffer_Type_F16, 2, d, d0, in_d1),
                .bf16 => self.ensureResidentTyped(PJRT_Buffer_Type_BF16, 2, d, d0, in_d1),
                else => self.ensureResident(d, d0, in_d1),
            } orelse return .none;
            argc += 1;
        }
        for (0..plan.num_consts) |ci| {
            packed_vals[packed_len] = @floatCast(plan.consts[ci]);
            packed_len += 1;
        }
        if (packed_len == 1) {
            const kb = self.uploadBuffer(&packed_vals[0], &.{}) orelse return .none;
            packed_buf = kb;
            arg_bufs[argc] = kb;
            argc += 1;
        } else if (packed_len > 1) {
            const dims = [_]i64{@intCast(packed_len)};
            const kb = self.uploadBuffer(@ptrCast(&packed_vals), &dims) orelse return .none;
            packed_buf = kb;
            arg_bufs[argc] = kb;
            argc += 1;
        }

        const out_buf = self.executeOne(exec, arg_bufs[0..argc]) orelse return .none;
        if (plan.reduce == .none) {
            const od = out_dense orelse {
                self.destroyBuffer(out_buf);
                return .none;
            };
            if (!self.attachResidentOutput(od, out_buf, n * plan.out_dtype.elemBytes(), d0, d1)) return .none;
            return .array;
        }
        defer self.destroyBuffer(out_buf);
        var res: f32 = 0.0;
        if (!self.copyToHost(out_buf, @ptrCast(&res), @sizeOf(f32), false)) return .none;
        return .{ .scalar = res };
    }
};

// =============================================================================
// Portable Unit Tests (run on macOS, Linux, BSD — verifies ABI + StableHLO IR)
// =============================================================================

test "PJRT ABI layout and StableHLO emitter" {
    // Verify core PJRT_Api pointer table offsets match clang on openxla/xla pjrt_c_api.h.
    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 0), @offsetOf(PJRT_Api, "struct_size"));
        try std.testing.expectEqual(@as(usize, 16), @offsetOf(PJRT_Api, "pjrt_api_version"));
        try std.testing.expectEqual(@as(usize, 40), @offsetOf(PJRT_Api, "PJRT_Error_Destroy"));
        try std.testing.expectEqual(@as(usize, 64), @offsetOf(PJRT_Api, "PJRT_Plugin_Initialize"));
        try std.testing.expectEqual(@as(usize, 120), @offsetOf(PJRT_Api, "PJRT_Client_Create"));
        try std.testing.expectEqual(@as(usize, 200), @offsetOf(PJRT_Api, "PJRT_Client_Compile"));
        try std.testing.expectEqual(@as(usize, 216), @offsetOf(PJRT_Api, "PJRT_Client_BufferFromHostBuffer"));
        try std.testing.expectEqual(@as(usize, 248), @offsetOf(PJRT_Api, "PJRT_DeviceDescription_Kind"));
        try std.testing.expectEqual(@as(usize, 272), @offsetOf(PJRT_Api, "PJRT_Device_GetDescription"));
        try std.testing.expectEqual(@as(usize, 440), @offsetOf(PJRT_Api, "PJRT_LoadedExecutable_Destroy"));
        try std.testing.expectEqual(@as(usize, 480), @offsetOf(PJRT_Api, "PJRT_LoadedExecutable_Execute"));
        try std.testing.expectEqual(@as(usize, 504), @offsetOf(PJRT_Api, "PJRT_Buffer_Destroy"));
        try std.testing.expectEqual(@as(usize, 600), @offsetOf(PJRT_Api, "PJRT_Buffer_ToHostBuffer"));

        try std.testing.expectEqual(@as(usize, 88), structSize(PJRT_Client_Create_Args, "kv_try_get_user_arg"));
        try std.testing.expectEqual(@as(usize, 56), structSize(PJRT_Client_Compile_Args, "executable"));
        try std.testing.expectEqual(@as(usize, 120), structSize(PJRT_Client_BufferFromHostBuffer_Args, "buffer"));
        try std.testing.expectEqual(@as(usize, 160), structSize(PJRT_ExecuteOptions, "num_custom_options"));
        try std.testing.expectEqual(@as(usize, 80), structSize(PJRT_LoadedExecutable_Execute_Args, "execute_device"));
        try std.testing.expectEqual(@as(usize, 56), structSize(PJRT_Buffer_MemoryLayout_Tiled, "num_tiles"));
        try std.testing.expectEqual(@as(usize, 76), structSize(PJRT_Buffer_MemoryLayout, "type"));
        try std.testing.expectEqual(@as(usize, 56), structSize(PJRT_Buffer_ToHostBuffer_Args, "event"));
    }

    // Verify 6-byte CompileOptionsProto encoding.
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x1a, 0x04, 0x20, 0x01, 0x28, 0x01 }, &minimal_compile_options);

    // Verify StableHLO matmul MLIR output (normal + transposed).
    var buf: [1024]u8 = undefined;
    const mm = try emitStableHlo(&buf, .{ .kind = .matmul, .op = 0, .flags = 0, .d0 = 4096, .d1 = 1024, .d2 = 785 });
    try std.testing.expect(std.mem.indexOf(u8, mm, "tensor<4096x785xf32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, mm, "tensor<785x1024xf32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, mm, "contracting_dims = [1] x [0]") != null);

    const mm_nt = try emitStableHlo(&buf, .{ .kind = .matmul, .op = 0, .flags = 2, .d0 = 64, .d1 = 32, .d2 = 128 });
    try std.testing.expect(std.mem.indexOf(u8, mm_nt, "tensor<32x128xf32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, mm_nt, "contracting_dims = [1] x [1]") != null);

    // Verify unary, binary_scalar, and 2D reduce MLIR output.
    const un = try emitStableHlo(&buf, .{ .kind = .unary, .op = @intFromEnum(UnaryOp.tanh), .flags = 0, .d0 = 4096, .d1 = 1024, .d2 = 0 });
    try std.testing.expect(std.mem.indexOf(u8, un, "stablehlo.tanh %a : tensor<4096x1024xf32>") != null);

    const bs = try emitStableHlo(&buf, .{ .kind = .binary_scalar, .op = 2, .flags = 1, .d0 = 1024, .d1 = 0, .d2 = 0 });
    try std.testing.expect(std.mem.indexOf(u8, bs, "stablehlo.broadcast_in_dim %s, dims = []") != null);
    try std.testing.expect(std.mem.indexOf(u8, bs, "stablehlo.multiply %sb, %a") != null);

    const rd = try emitStableHlo(&buf, .{ .kind = .reduce, .op = @intFromEnum(ReduceOp.sum), .flags = 0, .d0 = 4096, .d1 = 10, .d2 = 0 });
    try std.testing.expect(std.mem.indexOf(u8, rd, "dimensions = array<i64: 0, 1>") != null);

    // Verify 2D row reduction, row argmax, and 2D row/col broadcast MLIR output.
    var big_buf: [2048]u8 = undefined;
    const rr = try emitStableHlo(&big_buf, .{ .kind = .reduce_rows, .op = @intFromEnum(ReduceOp.max), .flags = 0, .d0 = 4096, .d1 = 10, .d2 = 0 });
    try std.testing.expect(std.mem.indexOf(u8, rr, "dimensions = array<i64: 1>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rr, ") -> tensor<4096xf32>") != null);

    const ar = try emitStableHlo(&big_buf, .{ .kind = .argmax_rows, .op = 0, .flags = 1, .d0 = 2000, .d1 = 10000, .d2 = 0 });
    try std.testing.expect(std.mem.indexOf(u8, ar, "stablehlo.iota dim = 1 : tensor<2000x10000xi32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, ar, "return %0#1 : tensor<2000xi32>") != null);

    const br = try emitStableHlo(&big_buf, .{ .kind = .broadcast2d, .op = 0, .flags = 1, .d0 = 4096, .d1 = 1024, .d2 = 0 });
    try std.testing.expect(std.mem.indexOf(u8, br, "stablehlo.broadcast_in_dim %v, dims = [1]") != null);
    const bc = try emitStableHlo(&big_buf, .{ .kind = .broadcast2d, .op = 1, .flags = 0, .d0 = 4096, .d1 = 10, .d2 = 0 });
    try std.testing.expect(std.mem.indexOf(u8, bc, "stablehlo.broadcast_in_dim %v, dims = [0]") != null);

    // Verify native f16 / bf16 single-pass MXU matmul MLIR output.
    const mm_f16 = try emitStableHlo(&big_buf, .{ .kind = .matmul, .op = 1, .flags = 0, .d0 = 2048, .d1 = 2048, .d2 = 2048 });
    try std.testing.expect(std.mem.indexOf(u8, mm_f16, "tensor<2048x2048xf16>") != null);
    try std.testing.expect(std.mem.indexOf(u8, mm_f16, "precision = [HIGH, HIGH]") == null);

    const mm_bf16 = try emitStableHlo(&big_buf, .{ .kind = .matmul, .op = 2, .flags = 0, .d0 = 4096, .d1 = 1024, .d2 = 1024 });
    try std.testing.expect(std.mem.indexOf(u8, mm_bf16, "tensor<4096x1024xbf16>") != null);
    try std.testing.expect(std.mem.indexOf(u8, mm_bf16, "precision = [HIGH, HIGH]") == null);

    // Verify batched 3D StableHLO dot_general (trans_b=true, e.g. Q @ K^T in attention).
    const mm_b3d = try emitStableHlo(&big_buf, .{ .kind = .matmul_batched, .op = 0, .flags = 2, .d0 = 128, .d1 = 128, .d2 = 64, .d3 = 8 });
    try std.testing.expect(std.mem.indexOf(u8, mm_b3d, "batching_dims = [0] x [0], contracting_dims = [2] x [2]") != null);
    try std.testing.expect(std.mem.indexOf(u8, mm_b3d, "tensor<8x128x128xf32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, mm_b3d, ") -> tensor<1024x128xf32>") != null);

    // Verify fused StableHLO DAG emission for `+/tanh exp (0.5*x)+y` and 2D `exp z - |/ 'z`.
    var fplan = fusion_mod.FusedPlan{
        .node_count = 7,
        .num_inputs = 2,
        .num_consts = 1,
        .reduce = .sum,
    };
    fplan.nodes[0] = .{ .op = .input, .a = 0, .b = 0 }; // y
    fplan.nodes[1] = .{ .op = .input, .a = 1, .b = 0 }; // x
    fplan.nodes[2] = .{ .op = .const_f64, .a = 0, .b = 0 }; // 0.5
    fplan.nodes[3] = .{ .op = .mul, .a = 2, .b = 1 };
    fplan.nodes[4] = .{ .op = .add, .a = 3, .b = 0 };
    fplan.nodes[5] = .{ .op = .exp, .a = 4, .b = 0 };
    fplan.nodes[6] = .{ .op = .tanh, .a = 5, .b = 0 };
    fplan.consts[0] = 0.5;
    fplan.computeHash();

    var fused_buf: [4096]u8 = undefined;
    const fused_mlir = try emitFusedStableHlo(&fused_buf, &fplan, 0, 0, 0, 10_000_000, 0);
    try std.testing.expect(std.mem.indexOf(u8, fused_mlir, "stablehlo.multiply") != null);
    try std.testing.expect(std.mem.indexOf(u8, fused_mlir, "stablehlo.exponential") != null);
    try std.testing.expect(std.mem.indexOf(u8, fused_mlir, "stablehlo.tanh") != null);
    try std.testing.expect(std.mem.indexOf(u8, fused_mlir, "\"stablehlo.reduce\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, fused_mlir, "%kpack: tensor<f32>") != null);

    // Multi-scalar + const packing: 1 scalar input (`in0`) + 1 const -> single `tensor<2xf32>` `%kpack` upload!
    const packed_mlir = try emitFusedStableHlo(&fused_buf, &fplan, 1, 0, 0, 10_000_000, 0);
    try std.testing.expect(std.mem.indexOf(u8, packed_mlir, "%kpack: tensor<2xf32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, packed_mlir, "\"stablehlo.slice\"(%kpack)") != null);

    // 2D leading-axis broadcast: `exp z - m` where in0 is (rows,) and in1 is (rows, cols)
    var bplan = fusion_mod.FusedPlan{
        .node_count = 4,
        .num_inputs = 2,
        .num_consts = 0,
        .reduce = .none,
    };
    bplan.nodes[0] = .{ .op = .input, .a = 0, .b = 0 };
    bplan.nodes[1] = .{ .op = .input, .a = 1, .b = 0 };
    bplan.nodes[2] = .{ .op = .sub, .a = 1, .b = 0 };
    bplan.nodes[3] = .{ .op = .exp, .a = 2, .b = 0 };
    const bcast_mlir = try emitFusedStableHlo(&fused_buf, &bplan, 0, 1, 0, 2000, 10000);
    try std.testing.expect(std.mem.indexOf(u8, bcast_mlir, "stablehlo.broadcast_in_dim %in0, dims = [0]") != null);
    try std.testing.expect(std.mem.indexOf(u8, bcast_mlir, "stablehlo.subtract %v1, %v0 : tensor<2000x10000xf32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bcast_mlir, "stablehlo.exponential %v2 : tensor<2000x10000xf32>") != null);

    // Mixed f16 + bf16 inputs convert in-VMEM via `stablehlo.convert`, plus epilogue `out_dtype = .bf16` & 2D bf16 row ops
    const mixed_mlir = try emitFusedStableHlo(&fused_buf, &bplan, 0, 0, 1 | (2 << 2), 2000, 10000);
    try std.testing.expect(std.mem.indexOf(u8, mixed_mlir, "%raw_in0: tensor<2000x10000xf16>") != null);
    try std.testing.expect(std.mem.indexOf(u8, mixed_mlir, "%raw_in1: tensor<2000x10000xbf16>") != null);
    try std.testing.expect(std.mem.indexOf(u8, mixed_mlir, "stablehlo.convert %raw_in1") != null);

    var out_bf_plan = bplan;
    out_bf_plan.out_dtype = .bf16;
    out_bf_plan.computeHash();
    const out_bf_mlir = try emitFusedStableHlo(&fused_buf, &out_bf_plan, 0, 0, 2, 2000, 10000);
    try std.testing.expect(std.mem.indexOf(u8, out_bf_mlir, ") -> tensor<2000x10000xbf16>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_bf_mlir, "%out_c = stablehlo.convert %v3 : (tensor<2000x10000xf32>) -> tensor<2000x10000xbf16>") != null);

    const rr_bf16 = try emitStableHlo(&big_buf, .{ .kind = .reduce_rows, .op = @intFromEnum(ReduceOp.sum), .flags = 2 << 2, .d0 = 1024, .d1 = 512, .d2 = 0 });
    try std.testing.expect(std.mem.indexOf(u8, rr_bf16, "%raw_a: tensor<1024x512xbf16>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rr_bf16, "%a = stablehlo.convert %raw_a") != null);
}
