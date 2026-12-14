const std = @import("std");
const builtin = @import("builtin");
const value_mod = @import("value.zig");
const Value = value_mod.Value;
const Code = @import("compile.zig").Code;
const KError = value_mod.KError;

const is_apple_page_align: bool = switch (builtin.os.tag) {
    .macos, .ios, .tvos, .visionos => builtin.cpu.arch == .aarch64 or builtin.cpu.arch == .x86_64,
    else => false,
};
pub const page_align_bytes: usize = 16384;
pub const page_align_threshold: usize = 65536;
const page_alignment: std.mem.Alignment = std.mem.Alignment.fromByteUnits(page_align_bytes);

fn freeDenseBuffer(backing: std.mem.Allocator, slice: []align(dense_align_bytes) u8) void {
    if (comptime is_apple_page_align) {
        if (slice.len >= page_align_threshold) {
            if (gpu_unmap_fn) |f| f(slice.ptr);
            const aligned: []align(page_align_bytes) u8 = @alignCast(slice);
            backing.free(aligned);
            return;
        }
    }
    backing.free(slice);
}

pub const max_rank: usize = 8;
pub const immortal_ref_count: u32 = std.math.maxInt(u32);

/// Alignment for dense array allocations: 32 bytes on 64-bit (AVX2/NEON),
/// 16 bytes on 32-bit (Wasm SIMD128 / RV32).
pub const dense_align_bytes: usize = if (@sizeOf(usize) == 8) 32 else 16;
pub const dense_alignment: std.mem.Alignment = std.mem.Alignment.fromByteUnits(dense_align_bytes);
/// Payload always starts at byte offset 32 on both 32-bit and 64-bit targets.
pub const dense_payload_offset: usize = 32;

pub const DType = enum(u8) {
    bit,
    u8,
    i8,
    i16,
    i32,
    i64,
    f16,
    bf16,
    f32,
    f64,
    sym,
    val,

    pub fn ElemType(comptime self: DType) type {
        return switch (self) {
            .bit => u64, // packed 64-bit bit-words
            .u8 => u8,
            .i8 => i8,
            .i16 => i16,
            .i32 => i32,
            .i64 => i64,
            .f16 => f16,
            .bf16 => u16, // IEEE-754 bfloat16 (upper 16 bits of f32)
            .f32 => f32,
            .f64 => f64,
            .sym => u32,
            .val => Value,
        };
    }

    pub inline fn elemBytes(self: DType) usize {
        return switch (self) {
            .bit => @sizeOf(u64),
            .u8 => @sizeOf(u8),
            .i8 => @sizeOf(i8),
            .i16 => @sizeOf(i16),
            .i32 => @sizeOf(i32),
            .i64 => @sizeOf(i64),
            .f16 => @sizeOf(f16),
            .bf16 => @sizeOf(u16),
            .f32 => @sizeOf(f32),
            .f64 => @sizeOf(f64),
            .sym => @sizeOf(u32),
            .val => @sizeOf(Value),
        };
    }

    pub inline fn bitWordCount(elem_len: usize) usize {
        if (elem_len == 0) return 0;
        return (elem_len - 1) / 64 + 1;
    }

    pub fn payloadBytes(self: DType, elem_len: usize) KError!usize {
        if (self == .bit) {
            return std.math.mul(usize, bitWordCount(elem_len), @sizeOf(u64)) catch return error.OutOfMemory;
        }
        return std.math.mul(usize, elem_len, self.elemBytes()) catch return error.OutOfMemory;
    }

    pub inline fn capacityElems(self: DType, cap_bytes: usize) usize {
        if (self == .bit) return (cap_bytes / @sizeOf(u64)) * 64;
        return cap_bytes / self.elemBytes();
    }

    pub inline fn isSignedInt(self: DType) bool {
        return switch (self) {
            .i8, .i16, .i32, .i64 => true,
            else => false,
        };
    }

    pub inline fn isFloat(self: DType) bool {
        return self == .f16 or self == .bf16 or self == .f32 or self == .f64;
    }

    pub inline fn isHalfFloat(self: DType) bool {
        return self == .f16 or self == .bf16;
    }

    pub inline fn isNumeric(self: DType) bool {
        return switch (self) {
            .bit, .i8, .i16, .i32, .i64, .f16, .bf16, .f32, .f64 => true,
            else => false,
        };
    }
};

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040); // preserve quiet NaN
    const rounded = u +% 0x7FFF +% ((u >> 16) & 1); // IEEE round-to-nearest-even
    return @intCast(rounded >> 16);
}

pub const HeapKind = enum(u8) {
    boxed_int,
    dense_array,
    strided_view,
    range_array,
    string_array,
    dict,
    table,
    closure,
};

pub const is_cuda_host: bool = builtin.os.tag == .linux and builtin.cpu.arch != .wasm32;
pub const is_metal_host: bool = switch (builtin.os.tag) {
    .macos, .ios, .tvos, .visionos => builtin.cpu.arch == .aarch64 or builtin.cpu.arch == .x86_64,
    else => false,
};
pub const is_gpu_host: bool = is_cuda_host or is_metal_host;

pub const GpuSyncFn = *const fn (*const DenseHeader) void;
pub const GpuDropFn = *const fn (*const DenseHeader) void;
pub const GpuUnmapFn = *const fn ([*]u8) void;
pub const GpuPeekFn = *const fn (*const DenseHeader, usize, []u8) bool;
pub var gpu_sync_fn: ?GpuSyncFn = null;
pub var gpu_drop_fn: ?GpuDropFn = null;
pub var gpu_unmap_fn: ?GpuUnmapFn = null;
pub var gpu_peek_fn: ?GpuPeekFn = null;

pub const ArrayFlags = packed struct(u8) {
    asc: bool = false,
    dsc: bool = false,
    no_nulls: bool = false,
    gpu_cached: bool = false,
    gpu_dirty: bool = false,
    has_prototype: bool = false,
    _reserved: u2 = 0,
};

/// 8-byte common header at offset 0 of every heap-allocated Kiwi object.
/// Explicitly 8-byte aligned so `@fieldParentPtr("header", hdr)` is always aligned
/// on both 64-bit native and 32-bit wasm/embedded targets.
pub const ObjHeader = struct {
    ref_count: u32 align(8),
    kind: HeapKind,
    dtype: DType,
    rank: u8 = 1,
    flags: ArrayFlags = .{},

    pub inline fn init(kind: HeapKind, dtype: DType) ObjHeader {
        return .{
            .ref_count = 1,
            .kind = kind,
            .dtype = dtype,
        };
    }

    pub inline fn initImmortal(kind: HeapKind, dtype: DType) ObjHeader {
        return .{
            .ref_count = immortal_ref_count,
            .kind = kind,
            .dtype = dtype,
        };
    }

    /// Only typed empty lists own a prototype, outside the logical element slice.
    pub fn prototype(self: *const ObjHeader) ?Value {
        if (!self.flags.has_prototype) return null;
        const dense: *const DenseHeader = @fieldParentPtr("header", self);
        std.debug.assert(self.kind == .dense_array and self.dtype == .val and dense.len == 0);
        const ptr: *const Value = @ptrCast(@alignCast(dense.rawBytesConst() + dense_payload_offset));
        return ptr.*;
    }

    pub inline fn isImmortal(self: *const ObjHeader) bool {
        return self.ref_count == immortal_ref_count;
    }

    pub inline fn isUnique(self: *const ObjHeader) bool {
        return self.ref_count == 1;
    }
};

pub const BoxedInt = struct {
    header: ObjHeader align(8),
    value: i64,
};

/// Allocated only for dense arrays with `rank >= 2` (rank-1 vectors have `shape == null`).
pub const ShapeMeta = struct {
    dims: [max_rank]usize,
};

/// Single-allocation dense array header (32 bytes on 64-bit, payload always at byte +32).
pub const DenseHeader = struct {
    header: ObjHeader,
    len: usize,
    cap_bytes: usize,
    shape: ?*ShapeMeta,

    pub inline fn allocTotalBytes(cap_bytes: usize) usize {
        return dense_payload_offset + cap_bytes;
    }

    pub inline fn rawBytes(self: *DenseHeader) [*]align(dense_align_bytes) u8 {
        return @ptrCast(@alignCast(self));
    }

    pub inline fn rawBytesConst(self: *const DenseHeader) [*]align(dense_align_bytes) const u8 {
        return @ptrCast(@alignCast(self));
    }

    pub inline fn payloadMut(self: *DenseHeader, comptime dt: DType) []dt.ElemType() {
        std.debug.assert(self.header.dtype == dt);
        self.prepareHostWrite();
        const T = dt.ElemType();
        const count = if (dt == .bit) DType.bitWordCount(self.len) else self.len;
        const ptr: [*]T = @ptrCast(@alignCast(self.rawBytes() + dense_payload_offset));
        return ptr[0..count];
    }

    /// Host writes invalidate the cached device copy. Keep the callbacks
    /// off the common CPU-only path, including in typed payload accessors.
    pub inline fn prepareHostWrite(self: *DenseHeader) void {
        if (comptime is_gpu_host) {
            if (self.header.flags.gpu_cached) self.invalidateDevice();
        }
    }

    noinline fn invalidateDevice(self: *DenseHeader) void {
        self.syncToHost();
        if (gpu_drop_fn) |f| f(self);
    }

    /// Synchronize a raw buffer read without requesting a fictitious element type.
    pub inline fn syncToHost(self: *const DenseHeader) void {
        if (comptime is_gpu_host) {
            if (self.header.flags.gpu_dirty) self.readDevice();
        }
    }

    noinline fn readDevice(self: *const DenseHeader) void {
        if (gpu_sync_fn) |f| f(self);
    }

    pub inline fn payloadConst(self: *const DenseHeader, comptime dt: DType) []const dt.ElemType() {
        std.debug.assert(self.header.dtype == dt);
        self.syncToHost();
        const T = dt.ElemType();
        const count = if (dt == .bit) DType.bitWordCount(self.len) else self.len;
        const ptr: [*]const T = @ptrCast(@alignCast(self.rawBytesConst() + dense_payload_offset));
        return ptr[0..count];
    }

    pub inline fn payloadCapacityMut(self: *DenseHeader, comptime dt: DType) []dt.ElemType() {
        std.debug.assert(self.header.dtype == dt);
        self.prepareHostWrite();
        const T = dt.ElemType();
        const count = self.cap_bytes / @sizeOf(T);
        const ptr: [*]T = @ptrCast(@alignCast(self.rawBytes() + dense_payload_offset));
        return ptr[0..count];
    }

    pub inline fn dimsSlice(self: *const DenseHeader, scratch: *[1]usize) []const usize {
        if (self.header.rank == 1) {
            scratch[0] = self.len;
            return scratch[0..1];
        }
        return self.shape.?.dims[0..self.header.rank];
    }
};

/// Flat strided view over a `DenseHeader` (never nested!). Signed strides
/// support slicing, stepped slicing, 1D/N-D reverse, transpose, and contiguous reshape.
pub const StridedView = struct {
    header: ObjHeader align(8),
    base: *DenseHeader,
    elem_offset: usize,
    len: usize,
    shape: [max_rank]usize,
    strides: [max_rank]isize,

    pub inline fn dims(self: *const StridedView) []const usize {
        return self.shape[0..self.header.rank];
    }

    pub inline fn strideSlice(self: *const StridedView) []const isize {
        return self.strides[0..self.header.rank];
    }

    /// True iff elements in logical row-major order occupy a single forward
    /// contiguous span `base[elem_offset .. elem_offset + len]`.
    pub fn isContiguous(self: *const StridedView) bool {
        if (self.len <= 1) return true;
        var expected: isize = 1;
        var axis: usize = self.header.rank;
        while (axis > 0) {
            axis -= 1;
            const dim = self.shape[axis];
            if (dim <= 1) continue;
            if (self.strides[axis] != expected) return false;
            expected *= @intCast(dim);
        }
        return true;
    }
};

/// O(1) arithmetic progression (`!n`, `|!n`, sliced ranges).
pub const RangeArray = struct {
    header: ObjHeader align(8),
    start: i64,
    step: i64,
    len: usize,

    // The integer null is the smallest i64. A valid progression can
    // contain it only at an endpoint (or everywhere for a zero step).
    pub fn hasIntNull(self: *const RangeArray) bool {
        if (self.len == 0 or self.header.dtype != .i64) return false;
        return self.start == value_mod.int_null or (self.step < 0 and
            @as(i128, self.start) + @as(i128, self.len - 1) * self.step == value_mod.int_null);
    }
};

pub var empty_string_offsets = [1]u32{0};

/// Arrow-layout UTF-8 / byte-slice column (`offsets: u32[len + 1]`, `bytes: u8[total_bytes]`).
/// Eliminates per-row `DenseHeader(.u8)` allocations while preserving 100% K list-of-strings
/// semantics (`@col == \`A`, `#col == len`, `col[i]` yields `.u8` string) and zero-copy Arrow `"u"` export.
pub const StringArray = struct {
    header: ObjHeader align(8),
    len: usize,
    offsets: []u32,
    bytes: []u8,

    pub inline fn sliceAt(self: *const StringArray, idx: usize) []const u8 {
        std.debug.assert(idx < self.len);
        return self.bytes[self.offsets[idx]..self.offsets[idx + 1]];
    }
};

pub const AdverbKind = enum(u8) {
    over, // /
    scan, // \
    each, // '
    each_right, // /:
    each_left, // \:
    each_prior, // ':
};

pub const DictObj = struct {
    header: ObjHeader align(8),
    keys: Value,
    values: Value,
};

pub const TableObj = struct {
    header: ObjHeader align(8),
    columns: Value,
    values: Value,
};

pub const ClosurePayload = union(enum) {
    bytecode: struct {
        code: *Code,
        upvalues: []Value,
    },
    projection: struct {
        callee: Value,
        args: []Value,
    },
    derived: struct {
        base: Value,
        adverb: AdverbKind,
    },
    composition: struct {
        f: Value,
        g: Value,
    },
    forced_monad: struct {
        verb: value_mod.BuiltinId,
    },
    native: struct {
        fn_ptr: *const anyopaque,
        user_ctx: ?*anyopaque,
        arity: u8,
    },
};

pub const ClosureObj = struct {
    header: ObjHeader align(8),
    payload: ClosurePayload,
};

comptime {
    if (@sizeOf(ObjHeader) != 8) @compileError("ObjHeader must be 8 bytes");
    if (@sizeOf(DenseHeader) > dense_payload_offset) @compileError("DenseHeader exceeds 32-byte payload offset");
    if (@sizeOf(usize) == 8 and @sizeOf(DenseHeader) != 32) @compileError("DenseHeader must be 32 bytes on 64-bit");
    if (dense_payload_offset % dense_align_bytes != 0) @compileError("dense_payload_offset must be SIMD-aligned");
}

const FreeNode = struct {
    next: ?*FreeNode,
};

/// Single-threaded intrusive free-list pool for fixed-size Kiwi heap headers
/// (`ClosureObj`, `StridedView`, `RangeArray`, `DictObj`, `TableObj`).
/// Disabled when `enabled == false` (e.g. `budget_bytes == 0` in leak/OOM tests).
fn ObjectPool(comptime T: type, comptime max_count: usize) type {
    comptime {
        if (@sizeOf(T) < @sizeOf(FreeNode) or @alignOf(T) < @alignOf(FreeNode)) {
            @compileError("ObjectPool type too small or under-aligned for intrusive FreeNode");
        }
    }
    return struct {
        const Self = @This();
        head: ?*FreeNode = null,
        count: usize = 0,

        pub inline fn alloc(self: *Self, backing: std.mem.Allocator) KError!*T {
            if (self.head) |node| {
                self.head = node.next;
                self.count -= 1;
                return @ptrCast(@alignCast(node));
            }
            return backing.create(T);
        }

        pub inline fn free(self: *Self, backing: std.mem.Allocator, ptr: *T, enabled: bool) void {
            if (enabled and self.count < max_count) {
                const node: *FreeNode = @ptrCast(@alignCast(ptr));
                node.next = self.head;
                self.head = node;
                self.count += 1;
                return;
            }
            backing.destroy(ptr);
        }

        fn drain(self: *Self, backing: std.mem.Allocator) void {
            var cur = self.head;
            while (cur) |node| {
                const next = node.next;
                const obj: *T = @ptrCast(@alignCast(node));
                backing.destroy(obj);
                cur = next;
            }
            self.head = null;
            self.count = 0;
        }
    };
}

/// Power-of-two byte-capped intrusive free-list cache for dense array blocks (64 B up to 64 MiB).
/// Eliminates both small-block `malloc`/`free` churn (64 B..8 KiB) and OS `mmap`/`munmap`
/// page-fault churn (16 KiB..64 MiB) in tight loops. Disabled when `budget_bytes == 0`.
pub const LargeBufferPool = struct {
    pub const min_bin_shift: u6 = 6; // 64 B
    pub const max_bin_shift: u6 = 26; // 64 MiB
    pub const bin_count: usize = (max_bin_shift - min_bin_shift) + 1;

    heads: [bin_count]?*FreeNode = @splat(null),
    bin_lens: [bin_count]u32 = @splat(0),
    pooled_bytes: usize = 0,
    budget_bytes: usize = 0,

    pub fn init(budget_bytes: usize) LargeBufferPool {
        return .{ .budget_bytes = budget_bytes };
    }

    inline fn maxPerBin(idx: usize) u32 {
        // Small bins (64 B..4 KiB): allow deep reuse for string/cell loops; large bins (>= 8 KiB): cap at 4.
        return if (idx + min_bin_shift <= 12) 8192 else 4;
    }

    pub inline fn binIndex(total_bytes: usize) ?usize {
        if (total_bytes < (@as(usize, 1) << min_bin_shift)) return null;
        if (total_bytes > (@as(usize, 1) << max_bin_shift)) return null;
        if (!std.math.isPowerOfTwo(total_bytes)) return null;
        const shift: usize = @ctz(total_bytes);
        return shift - min_bin_shift;
    }

    pub inline fn take(self: *LargeBufferPool, total_bytes: usize) ?[]align(dense_align_bytes) u8 {
        if (self.budget_bytes == 0) return null;
        const idx = binIndex(total_bytes) orelse return null;
        const node = self.heads[idx] orelse return null;
        self.heads[idx] = node.next;
        self.bin_lens[idx] -= 1;
        self.pooled_bytes -= total_bytes;
        const ptr: [*]align(dense_align_bytes) u8 = @ptrCast(@alignCast(node));
        return ptr[0..total_bytes];
    }

    pub inline fn put(self: *LargeBufferPool, buf: []align(dense_align_bytes) u8) bool {
        if (self.budget_bytes == 0) return false;
        const idx = binIndex(buf.len) orelse return false;
        if (self.bin_lens[idx] >= maxPerBin(idx)) return false;
        const next_pooled = std.math.add(usize, self.pooled_bytes, buf.len) catch return false;
        if (next_pooled > self.budget_bytes) return false;
        const node: *FreeNode = @ptrCast(@alignCast(buf.ptr));
        node.next = self.heads[idx];
        self.heads[idx] = node;
        self.bin_lens[idx] += 1;
        self.pooled_bytes = next_pooled;
        return true;
    }

    pub fn drain(self: *LargeBufferPool, backing: std.mem.Allocator) void {
        for (0..bin_count) |idx| {
            const total_bytes = @as(usize, 1) << @intCast(min_bin_shift + idx);
            var cur = self.heads[idx];
            while (cur) |node| {
                const next = node.next;
                const ptr: [*]align(dense_align_bytes) u8 = @ptrCast(@alignCast(node));
                self.pooled_bytes -= total_bytes;
                freeDenseBuffer(backing, ptr[0..total_bytes]);
                cur = next;
            }
            self.heads[idx] = null;
            self.bin_lens[idx] = 0;
        }
        std.debug.assert(self.pooled_bytes == 0);
    }
};

/// Rounds a dense total allocation size (`dense_payload_offset + min_payload_bytes`)
/// up to a pooled size class (64 B..64 MiB, with 1.5*2^k half-steps >= 1 MiB) or
/// 256 KiB page-aligned chunks above 64 MiB to eliminate multi-column RSS bloat.
pub fn roundedDenseTotalBytes(min_payload_bytes: usize) KError!usize {
    const needed = std.math.add(usize, dense_payload_offset, min_payload_bytes) catch return error.OutOfMemory;
    if (needed <= 64) return 64;
    if (needed > (@as(usize, 1) << LargeBufferPool.max_bin_shift)) {
        return std.mem.alignForward(usize, needed, 256 * 1024);
    }
    return std.math.ceilPowerOfTwo(usize, needed) catch return error.OutOfMemory;
}

/// Core heap manager for reference-counted Kiwi objects.
pub const Heap = struct {
    backing: std.mem.Allocator,
    pool: LargeBufferPool,
    shape_pool: ObjectPool(ShapeMeta, 512) = .{},
    strided_pool: ObjectPool(StridedView, 512) = .{},
    range_pool: ObjectPool(RangeArray, 256) = .{},
    string_pool: ObjectPool(StringArray, 256) = .{},
    dict_pool: ObjectPool(DictObj, 128) = .{},
    table_pool: ObjectPool(TableObj, 64) = .{},
    closure_pool: ObjectPool(ClosureObj, 256) = .{},

    pub fn init(backing: std.mem.Allocator, pool_budget_bytes: usize) Heap {
        return .{
            .backing = backing,
            .pool = LargeBufferPool.init(pool_budget_bytes),
        };
    }

    pub fn deinit(self: *Heap) void {
        self.pool.drain(self.backing);
        self.shape_pool.drain(self.backing);
        self.strided_pool.drain(self.backing);
        self.range_pool.drain(self.backing);
        self.string_pool.drain(self.backing);
        self.dict_pool.drain(self.backing);
        self.table_pool.drain(self.backing);
        self.closure_pool.drain(self.backing);
    }

    inline fn poolEnabled(self: *const Heap) bool {
        return self.pool.budget_bytes != 0;
    }

    pub fn intValue(self: *Heap, v: i64) KError!Value {
        if (Value.fitsInlineInt(v)) return Value.inlineInt(v);
        const box = try self.backing.create(BoxedInt);
        box.* = .{
            .header = ObjHeader.init(.boxed_int, .i64),
            .value = v,
        };
        return Value.boxedInt(box);
    }

    pub fn allocDense(self: *Heap, dtype: DType, elem_len: usize, dims: ?[]const usize) KError!*DenseHeader {
        const rank: u8 = if (dims) |d| blk: {
            if (d.len == 0 or d.len > max_rank) return error.Rank;
            var prod: usize = 1;
            for (d) |axis| prod = std.math.mul(usize, prod, axis) catch return error.OutOfMemory;
            if (prod != elem_len) return error.Length;
            break :blk @intCast(d.len);
        } else 1;

        const min_payload = try dtype.payloadBytes(elem_len);
        const total_bytes = try roundedDenseTotalBytes(min_payload);
        const cap_bytes = total_bytes - dense_payload_offset;

        var shape_ptr: ?*ShapeMeta = null;
        if (rank >= 2) {
            const meta = try self.shape_pool.alloc(self.backing);
            meta.dims = @splat(0);
            @memcpy(meta.dims[0..rank], dims.?);
            shape_ptr = meta;
        }
        errdefer if (shape_ptr) |m| self.shape_pool.free(self.backing, m, self.poolEnabled());

        const raw: []align(dense_align_bytes) u8 = self.pool.take(total_bytes) orelse blk: {
            if (comptime is_apple_page_align) {
                if (total_bytes >= page_align_threshold) {
                    const p = try self.backing.alignedAlloc(u8, page_alignment, total_bytes);
                    break :blk p;
                }
            }
            break :blk try self.backing.alignedAlloc(u8, dense_alignment, total_bytes);
        };

        const hdr: *DenseHeader = @ptrCast(raw.ptr);
        hdr.* = .{
            .header = .{
                .ref_count = 1,
                .kind = .dense_array,
                .dtype = dtype,
                .rank = rank,
            },
            .len = elem_len,
            .cap_bytes = cap_bytes,
            .shape = shape_ptr,
        };
        if (dtype == .bit) {
            const words = hdr.payloadMut(.bit);
            @memset(words, 0);
        }
        return hdr;
    }

    pub fn allocStrided(
        self: *Heap,
        base: *DenseHeader,
        elem_offset: usize,
        len: usize,
        dims: []const usize,
        strides: []const isize,
    ) KError!*StridedView {
        if (dims.len == 0 or dims.len > max_rank or dims.len != strides.len) return error.Rank;
        const view = try self.strided_pool.alloc(self.backing);
        self.retainHeader(&base.header);
        view.* = .{
            .header = .{
                .ref_count = 1,
                .kind = .strided_view,
                .dtype = base.header.dtype,
                .rank = @intCast(dims.len),
            },
            .base = base,
            .elem_offset = elem_offset,
            .len = len,
            .shape = @splat(0),
            .strides = @splat(0),
        };
        @memcpy(view.shape[0..dims.len], dims);
        @memcpy(view.strides[0..strides.len], strides);
        return view;
    }

    pub fn allocRange(self: *Heap, start: i64, step: i64, len: usize) KError!*RangeArray {
        const dt: DType = if (rangeFitsI32(start, step, len)) .i32 else .i64;
        const r = try self.range_pool.alloc(self.backing);
        r.* = .{
            .header = ObjHeader.init(.range_array, dt),
            .start = start,
            .step = step,
            .len = len,
        };
        return r;
    }

    pub fn allocStringArray(self: *Heap, len: usize, total_bytes: usize) KError!*StringArray {
        if (total_bytes > std.math.maxInt(u32)) return error.OutOfMemory;
        const sa = try self.string_pool.alloc(self.backing);
        errdefer self.string_pool.free(self.backing, sa, self.poolEnabled());
        const offs: []u32 = if (len == 0)
            &empty_string_offsets
        else
            try self.backing.alloc(u32, std.math.add(usize, len, 1) catch return error.OutOfMemory);
        errdefer if (len != 0) self.backing.free(offs);
        const data: []u8 = if (len == 0 or total_bytes == 0)
            &.{}
        else
            try self.backing.alloc(u8, total_bytes);
        if (len != 0) {
            offs[0] = 0;
            offs[len] = @intCast(total_bytes);
        }
        sa.* = .{
            .header = ObjHeader.init(.string_array, .val),
            .len = len,
            .offsets = offs,
            .bytes = data,
        };
        return sa;
    }

    pub fn allocDict(self: *Heap, keys: Value, values: Value) KError!*DictObj {
        const d = try self.dict_pool.alloc(self.backing);
        d.* = .{
            .header = ObjHeader.init(.dict, .val),
            .keys = self.retain(keys),
            .values = self.retain(values),
        };
        return d;
    }

    pub fn allocTable(self: *Heap, columns: Value, values: Value) KError!*TableObj {
        const t = try self.table_pool.alloc(self.backing);
        t.* = .{
            .header = ObjHeader.init(.table, .val),
            .columns = self.retain(columns),
            .values = self.retain(values),
        };
        return t;
    }

    pub fn allocClosureBytecode(self: *Heap, code: *Code, upvalues: []const Value) KError!*ClosureObj {
        const c = try self.closure_pool.alloc(self.backing);
        errdefer self.closure_pool.free(self.backing, c, self.poolEnabled());
        const dup: []Value = if (upvalues.len == 0) &.{} else try self.backing.alloc(Value, upvalues.len);
        for (upvalues, 0..) |v, i| dup[i] = self.retain(v);
        c.* = .{
            .header = ObjHeader.init(.closure, .val),
            .payload = .{ .bytecode = .{ .code = code.retain(), .upvalues = dup } },
        };
        return c;
    }

    pub fn allocClosureProjection(self: *Heap, callee: Value, args: []const Value) KError!*ClosureObj {
        const c = try self.closure_pool.alloc(self.backing);
        errdefer self.closure_pool.free(self.backing, c, self.poolEnabled());
        const dup: []Value = if (args.len == 0) &.{} else try self.backing.alloc(Value, args.len);
        for (args, 0..) |v, i| dup[i] = self.retain(v);
        c.* = .{
            .header = ObjHeader.init(.closure, .val),
            .payload = .{ .projection = .{ .callee = self.retain(callee), .args = dup } },
        };
        return c;
    }

    pub fn allocClosureDerived(self: *Heap, base: Value, adverb: AdverbKind) KError!*ClosureObj {
        const c = try self.closure_pool.alloc(self.backing);
        c.* = .{
            .header = ObjHeader.init(.closure, .val),
            .payload = .{ .derived = .{ .base = self.retain(base), .adverb = adverb } },
        };
        return c;
    }

    pub fn allocClosureForcedMonad(self: *Heap, verb: value_mod.BuiltinId) KError!*ClosureObj {
        const c = try self.closure_pool.alloc(self.backing);
        c.* = .{
            .header = ObjHeader.init(.closure, .val),
            .payload = .{ .forced_monad = .{ .verb = verb } },
        };
        return c;
    }

    pub fn allocClosureComposition(self: *Heap, f: Value, g: Value) KError!*ClosureObj {
        const c = try self.closure_pool.alloc(self.backing);
        c.* = .{
            .header = ObjHeader.init(.closure, .val),
            .payload = .{ .composition = .{ .f = self.retain(f), .g = self.retain(g) } },
        };
        return c;
    }

    pub fn allocClosureNative(self: *Heap, fn_ptr: *const anyopaque, user_ctx: ?*anyopaque, arity: u8) KError!*ClosureObj {
        const c = try self.closure_pool.alloc(self.backing);
        c.* = .{
            .header = ObjHeader.init(.closure, .val),
            .payload = .{ .native = .{ .fn_ptr = fn_ptr, .user_ctx = user_ctx, .arity = arity } },
        };
        return c;
    }

    pub noinline fn retain(self: *Heap, v: Value) Value {
        if (v.isHeap()) self.retainHeader(v.asHeapHeader());
        return v;
    }

    pub inline fn retainHeader(self: *Heap, hdr: *ObjHeader) void {
        _ = self;
        if (hdr.isImmortal()) return;
        std.debug.assert(hdr.ref_count > 0);
        hdr.ref_count += 1;
    }

    pub noinline fn release(self: *Heap, v: Value) void {
        if (v.isHeap()) self.releaseHeader(v.asHeapHeader());
    }

    pub fn releaseHeader(self: *Heap, hdr: *ObjHeader) void {
        if (hdr.isImmortal()) return;
        std.debug.assert(hdr.ref_count > 0);
        hdr.ref_count -= 1;
        if (hdr.ref_count == 0) self.destroyHeader(hdr);
    }

    fn destroyHeader(self: *Heap, hdr: *ObjHeader) void {
        switch (hdr.kind) {
            .boxed_int => {
                const box: *BoxedInt = @fieldParentPtr("header", hdr);
                self.backing.destroy(box);
            },
            .dense_array => {
                const dense: *DenseHeader = @fieldParentPtr("header", hdr);
                if (comptime is_gpu_host) {
                    if (dense.header.flags.gpu_cached) {
                        if (gpu_drop_fn) |f| f(dense);
                    }
                }
                if (hdr.dtype == .val) {
                    if (hdr.prototype()) |p| self.release(p);
                    for (dense.payloadConst(.val)) |elem| self.release(elem);
                }
                if (dense.shape) |meta| self.shape_pool.free(self.backing, meta, self.poolEnabled());
                const total_bytes = DenseHeader.allocTotalBytes(dense.cap_bytes);
                const slice = dense.rawBytes()[0..total_bytes];
                if (!self.pool.put(slice)) {
                    freeDenseBuffer(self.backing, slice);
                }
            },
            .strided_view => {
                const view: *StridedView = @fieldParentPtr("header", hdr);
                self.releaseHeader(&view.base.header);
                self.strided_pool.free(self.backing, view, self.poolEnabled());
            },
            .range_array => {
                const r: *RangeArray = @fieldParentPtr("header", hdr);
                self.range_pool.free(self.backing, r, self.poolEnabled());
            },
            .string_array => {
                const sa: *StringArray = @fieldParentPtr("header", hdr);
                if (sa.bytes.len != 0) self.backing.free(sa.bytes);
                if (sa.len != 0) self.backing.free(sa.offsets);
                self.string_pool.free(self.backing, sa, self.poolEnabled());
            },
            .dict => {
                const d: *DictObj = @fieldParentPtr("header", hdr);
                self.release(d.keys);
                self.release(d.values);
                self.dict_pool.free(self.backing, d, self.poolEnabled());
            },
            .table => {
                const t: *TableObj = @fieldParentPtr("header", hdr);
                self.release(t.columns);
                self.release(t.values);
                self.table_pool.free(self.backing, t, self.poolEnabled());
            },
            .closure => {
                const c: *ClosureObj = @fieldParentPtr("header", hdr);
                switch (c.payload) {
                    .bytecode => |bc| {
                        bc.code.release(self);
                        for (bc.upvalues) |v| self.release(v);
                        if (bc.upvalues.len != 0) self.backing.free(bc.upvalues);
                    },
                    .projection => |p| {
                        self.release(p.callee);
                        for (p.args) |v| self.release(v);
                        if (p.args.len != 0) self.backing.free(p.args);
                    },
                    .derived => |d| self.release(d.base),
                    .composition => |comp| {
                        self.release(comp.f);
                        self.release(comp.g);
                    },
                    .forced_monad, .native => {},
                }
                self.closure_pool.free(self.backing, c, self.poolEnabled());
            },
        }
    }
};

pub fn rangeFitsI32(start: i64, step: i64, len: usize) bool {
    if (len == 0) return true;
    if (start < std.math.minInt(i32) or start > std.math.maxInt(i32)) return false;
    const span = @as(i128, @intCast(len - 1)) * @as(i128, step);
    const last = @as(i128, start) + span;
    return last >= std.math.minInt(i32) and last <= std.math.maxInt(i32);
}

test "LargeBufferPool reuses power-of-two blocks across dtypes and enforces budget" {
    var heap = Heap.init(std.testing.allocator, 64 * 1024);
    defer heap.deinit();

    // 4096 i32s = 16384 B + 32 B header -> rounds to 32768 B (pooled)
    const a = try heap.allocDense(.i32, 4096, null);
    const addr_a = @intFromPtr(a);
    heap.releaseHeader(&a.header);
    try std.testing.expectEqual(@as(usize, 32768), heap.pool.pooled_bytes);

    // Reusing the exact same pooled block for a different dtype (2048 f64s)
    const b = try heap.allocDense(.f64, 2048, null);
    try std.testing.expectEqual(addr_a, @intFromPtr(b));
    try std.testing.expectEqual(@as(usize, 0), heap.pool.pooled_bytes);

    // Three 32 KiB blocks released: only 2 fit in 64 KiB budget, 3rd frees immediately
    const c = try heap.allocDense(.i32, 4096, null);
    const d = try heap.allocDense(.i32, 4096, null);
    heap.releaseHeader(&b.header);
    heap.releaseHeader(&c.header);
    heap.releaseHeader(&d.header);
    try std.testing.expectEqual(@as(usize, 64 * 1024), heap.pool.pooled_bytes);
}

test "Small 64B dense pool and ObjectPool free-lists reuse headers with zero leaks" {
    var heap = Heap.init(std.testing.allocator, 64 * 1024);
    defer heap.deinit();

    const s1 = try heap.allocDense(.u8, 5, null);
    const addr_s1 = @intFromPtr(s1);
    heap.releaseHeader(&s1.header);
    try std.testing.expectEqual(@as(usize, 64), heap.pool.pooled_bytes);

    const s2 = try heap.allocDense(.i32, 4, null);
    try std.testing.expectEqual(addr_s1, @intFromPtr(s2));
    heap.releaseHeader(&s2.header);

    const r1 = try heap.allocRange(0, 1, 100);
    const addr_r1 = @intFromPtr(r1);
    heap.releaseHeader(&r1.header);
    const r2 = try heap.allocRange(5, 2, 50);
    try std.testing.expectEqual(addr_r1, @intFromPtr(r2));
    heap.releaseHeader(&r2.header);

    const c1 = try heap.allocClosureForcedMonad(.add);
    const addr_c1 = @intFromPtr(c1);
    heap.releaseHeader(&c1.header);
    const c2 = try heap.allocClosureForcedMonad(.mul);
    try std.testing.expectEqual(addr_c1, @intFromPtr(c2));
    heap.releaseHeader(&c2.header);
}
