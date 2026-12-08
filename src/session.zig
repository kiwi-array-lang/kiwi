const std = @import("std");
const builtin = @import("builtin");
const lexer = @import("lexer.zig");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const kernels = @import("kernels.zig");
const blas_mod = @import("blas.zig");
const morsel_mod = @import("morsel.zig");
const gpu_mod = @import("gpu.zig");
const compile_mod = @import("compile.zig");
const vm_mod = @import("vm.zig");
const verbs_mod = @import("verbs.zig");
const table_mod = @import("table.zig");
const render_mod = @import("render.zig");
const ipc_mod = @import("ipc.zig");
const parquet_mod = @import("parquet.zig");
const join_mod = @import("join.zig");
const accounting = @import("accounting_allocator.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const Heap = heap_mod.Heap;
const DenseHeader = heap_mod.DenseHeader;
const SymbolTable = compile_mod.SymbolTable;
const Vm = vm_mod.Vm;
const NativeFn = vm_mod.NativeFn;
const MorselPool = morsel_mod.MorselPool;

pub const SessionOptions = struct {
    pool_budget_bytes: usize = 0, // 0 disables large buffer pool (best for leak/OOM tests)
    max_workers: usize = 0, // 0 = serial, >1 = futex MorselPool
    max_steps: u64 = 0, // 0 = unlimited
    gpu_mode: gpu_mod.GpuMode = .off,
};

/// Top-level Kiwi runtime session owning heap, interned symbols, VM, and native extensions.
/// Note: Keep `Session` heap-pinned or pass `*Session` once initialized because `vm.heap` &
/// `vm.symbols` point into `Session`.
pub const Session = struct {
    allocator: std.mem.Allocator,
    heap: Heap,
    symbols: SymbolTable,
    pool: ?*MorselPool = null,
    vm: Vm,

    /// Heap-allocates and initializes a `Session` with all core K verbs, adverbs,
    /// dicts/tables, and pure-Zig math/CSV/JSON/civil-date natives wired.
    pub fn create(allocator: std.mem.Allocator, opts: SessionOptions) KError!*Session {
        const self = try allocator.create(Session);
        errdefer allocator.destroy(self);

        self.allocator = allocator;
        self.heap = Heap.init(allocator, opts.pool_budget_bytes);
        errdefer self.heap.deinit();

        self.symbols = try SymbolTable.init(allocator);
        errdefer self.symbols.deinit();

        self.pool = if (opts.max_workers > 1 and morsel_mod.supported)
            MorselPool.init(allocator, opts.max_workers) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.Internal,
            }
        else
            null;
        errdefer if (self.pool) |p| p.deinit(allocator);

        self.vm = try Vm.init(allocator, &self.heap, &self.symbols);
        errdefer self.vm.deinit();
        self.vm.pool = self.pool;
        self.vm.gpu_mode = opts.gpu_mode;
        self.vm.max_steps = opts.max_steps;

        try self.registerCoreNatives();
        return self;
    }

    pub fn destroy(self: *Session) void {
        const alloc = self.allocator;
        self.vm.deinit();
        if (self.pool) |p| p.deinit(alloc);
        self.symbols.deinit();
        self.heap.deinit();
        alloc.destroy(self);
    }

    /// Registers a native Zig/C extension function by global K name (no core enum edits!).
    pub fn registerNative(self: *Session, name: []const u8, fn_ptr: NativeFn, user_ctx: ?*anyopaque, arity: u8) KError!void {
        const sym_id = try self.symbols.intern(name);
        const clos = try self.heap.allocClosureNative(@ptrCast(fn_ptr), user_ctx, arity);
        const val = Value.closurePtr(&clos.header);
        defer self.heap.release(val);
        try self.vm.setGlobal(sym_id, val);
    }

    /// Evaluates K source code and returns an owned `Value` (caller must call `session.heap.release(v)`).
    pub fn eval(self: *Session, src: []const u8) KError!Value {
        return self.vm.evalSource(src);
    }

    /// Evaluates K source code and returns canonical formatted K string (caller frees slice).
    pub fn evalRender(self: *Session, allocator: std.mem.Allocator, src: []const u8) KError![]u8 {
        const val = try self.eval(src);
        defer self.heap.release(val);
        return render_mod.formatValue(allocator, &self.heap, &self.symbols, val);
    }

    pub fn formatValue(self: *Session, allocator: std.mem.Allocator, val: Value) KError![]u8 {
        return render_mod.formatValue(allocator, &self.heap, &self.symbols, val);
    }

    fn registerCoreNatives(self: *Session) KError!void {
        try self.registerNative("exp", nativeExp, null, 1);
        try self.registerNative("log", nativeLog, null, 1);
        try self.registerNative("sin", nativeSin, null, 1);
        try self.registerNative("cos", nativeCos, null, 1);
        try self.registerNative("tanh", nativeTanh, null, 1);
        try self.registerNative("sqrt", nativeSqrt, null, 1);
        self.vm.default_math_fns = .{
            @ptrCast(&nativeExp),
            @ptrCast(&nativeLog),
            @ptrCast(&nativeSin),
            @ptrCast(&nativeCos),
            @ptrCast(&nativeTanh),
            @ptrCast(&nativeSqrt),
        };
        try self.registerNative("matmul", nativeMatmul, null, 2);
        try self.registerNative("reshape", nativeReshape, null, 2);
        try self.registerNative("date", nativeCivilDate, null, 3);
        try self.registerNative("fromcsv", nativeFromCsv, null, 1);
        try self.registerNative("tocsv", nativeToCsv, null, 1);
        try self.registerNative("fromjson", nativeFromJson, null, 1);
        try self.registerNative("tojson", nativeToJson, null, 1);
        try self.registerNative("fromipc", nativeFromIpc, @ptrCast(self), 1);
        try self.registerNative("toipc", nativeToIpc, @ptrCast(self), 1);
        try self.registerNative("fromparquet", nativeFromParquet, @ptrCast(self), 1);
        try self.registerNative("lj", nativeLeftJoin, @ptrCast(self), 3);
        try self.registerNative("ij", nativeInnerJoin, @ptrCast(self), 3);
        try self.registerNative("aj", nativeAsofJoin, @ptrCast(self), 3);
        try self.registerNative("wj", nativeWindowJoin, @ptrCast(self), 4);
        try self.registerNative("wj1", nativeWindowJoin1, @ptrCast(self), 4);
        try self.registerNative("gb", nativeGroupBy, @ptrCast(self), 3);
        if (comptime builtin.os.tag != .freestanding) {
            try self.registerNative("read", nativeRead, null, 1);
            try self.registerNative("write", nativeWrite, null, 2);
            try self.registerNative("readparquet", nativeReadParquet, @ptrCast(self), 1);
            try self.registerNative("pqmeta", nativePqMeta, @ptrCast(self), 1);
        }
    }
};

// ---------------------------------------------------------------------------
// Core Pure-Zig Native Extensions (Math, BLAS Matmul, Civil Dates, CSV, JSON)
// ---------------------------------------------------------------------------

fn toBlasUnaryOp(comptime op: gpu_mod.UnaryOp) blas_mod.UnaryMathOp {
    return switch (op) {
        .exp => .exp,
        .log => .log,
        .sin => .sin,
        .cos => .cos,
        .tanh => .tanh,
        .sqrt => .sqrt,
    };
}

fn applyUnaryMathSlice(
    comptime T: type,
    comptime f: fn (f64) f64,
    comptime blas_op: blas_mod.UnaryMathOp,
    pool: ?*MorselPool,
    src: []const T,
    dst: []T,
) void {
    if (comptime morsel_mod.supported) {
        const min_par: usize = if (comptime blas_mod.is_apple_native) 65_536 else 16_384;
        if (pool) |p| {
            if (src.len >= min_par) {
                const Ctx = struct { src: []const T, dst: []T };
                const worker = struct {
                    fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                        const s = c.src[r.start..r.end];
                        const d = c.dst[r.start..r.end];
                        if (blas_mod.unaryMath(T, blas_op, s, d)) return;
                        for (s, d) |v, *out_v| out_v.* = if (T == f32) @floatCast(f(v)) else f(v);
                    }
                }.run;
                const grain: usize = @max(@as(usize, 4096), (src.len + 15) / 16);
                _ = p.run(src.len, grain, 8, Ctx{ .src = src, .dst = dst }, worker);
                return;
            }
        }
    }
    if (blas_mod.unaryMath(T, blas_op, src, dst)) return;
    for (src, dst) |v, *d| d.* = if (T == f32) @floatCast(f(v)) else f(v);
}

fn unaryFloatNative(comptime f: fn (f64) f64, comptime gpu_op: gpu_mod.UnaryOp, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1) return error.Arity;
    const x = args[0];
    if (!table_mod.isArray(x)) {
        const v: f64 = switch (x.tag()) {
            .float, .float32 => x.asFloat(),
            .int => @floatFromInt(x.asInt()),
            .bool => if (x.asBool()) 1.0 else 0.0,
            else => return error.Type,
        };
        return if (x.tag() == .float32) Value.float32(@floatCast(f(v))) else Value.float(f(v));
    }
    const hdr = x.asObj();
    if (!hdr.dtype.isNumeric()) return error.Type;
    const len = array_mod.arrayLen(hdr);
    var scratch: [1]usize = undefined;
    const dims = array_mod.arrayDims(hdr, &scratch);
    const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;
    const blas_op = comptime toBlasUnaryOp(gpu_op);

    // Preserve `.f32` dtype with COW in-place reuse + Accelerate vForce / direct Metal dispatch
    if (hdr.dtype == .f32) {
        const can_reuse = hdr.kind == .dense_array and hdr.ref_count == 1;
        const out: *DenseHeader = if (can_reuse) blk: {
            vm.heap.retainHeader(hdr);
            break :blk @fieldParentPtr("header", hdr);
        } else try vm.heap.allocDense(.f32, len, out_dims);
        errdefer vm.heap.releaseHeader(&out.header);

        // Resident async fast path (CUDA/TPU/Metal): dispatch BEFORE calling `payloadConst`/`payloadMut`
        // so chained GPU ops (`tanh exp x`) stay in one stream / command buffer without host sync!
        if (comptime gpu_mod.is_gpu_host) {
            if (hdr.kind == .dense_array and (hdr.flags.gpu_cached or (len >= 65_536 and (vm.gpu_mode == .metal or len >= gpu_mod.default_unary_min_len)))) {
                if (vm.ensureGpu()) |g| {
                    if (hdr.flags.gpu_cached or len >= g.unary_min_len) {
                        const ad: *const DenseHeader = @fieldParentPtr("header", hdr);
                        if (g.unaryF32Resident(gpu_op, ad, out, len)) {
                            return Value.obj(&out.header);
                        }
                    }
                }
            }
        }

        const dst = out.payloadMut(.f32);
        if (array_mod.contiguousSlice(.f32, hdr)) |src| {
            if (len >= 65_536 and (vm.gpu_mode == .metal or len >= gpu_mod.default_unary_min_len)) {
                if (vm.ensureGpu()) |g| {
                    if (len >= g.unary_min_len) {
                        const a_nc: ?gpu_mod.NoCopySpan = if (hdr.kind == .dense_array) blk: {
                            const ad: *const DenseHeader = @fieldParentPtr("header", hdr);
                            break :blk .{
                                .base = @constCast(ad.rawBytesConst()),
                                .total_bytes = DenseHeader.allocTotalBytes(ad.cap_bytes),
                                .offset = heap_mod.dense_payload_offset,
                            };
                        } else null;
                        const out_nc: gpu_mod.NoCopySpan = .{
                            .base = out.rawBytes(),
                            .total_bytes = DenseHeader.allocTotalBytes(out.cap_bytes),
                            .offset = heap_mod.dense_payload_offset,
                        };
                        if (g.unaryF32NoCopy(gpu_op, src, dst, a_nc, out_nc)) {
                            return Value.obj(&out.header);
                        }
                    }
                }
            }
            applyUnaryMathSlice(f32, f, blas_op, vm.pool, src, dst);
            return Value.obj(&out.header);
        }
        for (0..len) |i| {
            const e = try array_mod.getElement(vm.heap, hdr, i);
            defer vm.heap.release(e);
            dst[i] = @floatCast(f(e.asFloat()));
        }
        return Value.obj(&out.header);
    }

    const can_reuse_f64 = hdr.kind == .dense_array and hdr.dtype == .f64 and hdr.ref_count == 1;
    const out: *DenseHeader = if (can_reuse_f64) blk: {
        vm.heap.retainHeader(hdr);
        break :blk @fieldParentPtr("header", hdr);
    } else try vm.heap.allocDense(.f64, len, out_dims);
    errdefer vm.heap.releaseHeader(&out.header);
    const dst = out.payloadMut(.f64);
    if (array_mod.contiguousSlice(.f64, hdr)) |src| {
        applyUnaryMathSlice(f64, f, blas_op, vm.pool, src, dst);
        return Value.obj(&out.header);
    }
    for (0..len) |i| {
        const e = try array_mod.getElement(vm.heap, hdr, i);
        defer vm.heap.release(e);
        const v: f64 = if (e.isInt()) @floatFromInt(e.asInt()) else if (e.isBool()) (if (e.asBool()) 1.0 else 0.0) else e.asFloat();
        dst[i] = f(v);
    }
    return Value.obj(&out.header);
}

fn fnExp(x: f64) f64 {
    return @exp(x);
}
fn fnLog(x: f64) f64 {
    return @log(x);
}
fn fnSin(x: f64) f64 {
    return @sin(x);
}
fn fnCos(x: f64) f64 {
    return @cos(x);
}
fn fnTanh(x: f64) f64 {
    return std.math.tanh(x);
}
fn fnSqrt(x: f64) f64 {
    return if (x < 0) value_mod.floatNull() else @sqrt(x);
}

fn nativeExp(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(fnExp, .exp, vm, args);
}
fn nativeLog(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(fnLog, .log, vm, args);
}
fn nativeSin(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(fnSin, .sin, vm, args);
}
fn nativeCos(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(fnCos, .cos, vm, args);
}
fn nativeTanh(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(fnTanh, .tanh, vm, args);
}
fn nativeSqrt(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(fnSqrt, .sqrt, vm, args);
}

fn isObjGpuCached(hdr: *const heap_mod.ObjHeader) bool {
    if (hdr.flags.gpu_cached) return true;
    if (hdr.kind == .strided_view) {
        const view: *const heap_mod.StridedView = @fieldParentPtr("header", hdr);
        return view.base.header.flags.gpu_cached;
    }
    return false;
}

fn nativeMatmul(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 2) return error.Arity;
    if (!table_mod.isArray(args[0]) or !table_mod.isArray(args[1])) return error.Type;
    const lh = args[0].asObj();
    const rh = args[1].asObj();
    const min_dim: usize = if (vm.gpu_mode == .metal) 128 else if (gpu_mod.is_cuda) 512 else 1536;
    const any_cached = isObjGpuCached(lh) or isObjGpuCached(rh);
    const gpu = if (any_cached or array_mod.arrayLen(lh) >= min_dim or (lh.rank >= 2 and array_mod.arrayLen(lh) >= min_dim * min_dim)) vm.ensureGpu() else vm.gpu;
    if (try kernels.tryMatmulRowLists(vm.heap, gpu, vm.pool, lh, rh)) |mat_val| return mat_val;
    return kernels.matmul2DWithGpu(vm.heap, gpu, vm.pool, lh, rh);
}

/// Zero-copy N-D tensor reshape: `reshape[8 128 64; x]` -> flat rank-N view/array with identical element count.
fn nativeReshape(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 2) return error.Arity;
    if (!table_mod.isArray(args[1])) return error.Type;
    var dims: [heap_mod.max_rank]usize = undefined;
    var ndims: usize = 0;
    if (args[0].isInt()) {
        const d = args[0].asInt();
        if (d < 0) return error.Domain;
        dims[0] = @intCast(d);
        ndims = 1;
    } else if (table_mod.isArray(args[0])) {
        const sh = args[0].asObj();
        if (!sh.dtype.isSignedInt() and sh.dtype != .bit) return error.Type;
        const n = array_mod.arrayLen(sh);
        if (n == 0 or n > heap_mod.max_rank) return error.Rank;
        ndims = n;
        for (0..n) |i| {
            const elem = try array_mod.getElement(vm.heap, sh, i);
            defer vm.heap.release(elem);
            if (!elem.isInt()) return error.Type;
            const d = elem.asInt();
            if (d < 0) return error.Domain;
            dims[i] = @intCast(d);
        }
    } else {
        return error.Type;
    }
    return array_mod.reshape(vm.heap, @constCast(args[1].asObj()), dims[0..ndims]);
}

/// Howard Hinnant proleptic Gregorian civil date -> days since 2000-01-01 (K epoch).
fn nativeCivilDate(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 3) return error.Arity;
    if (!args[0].isInt() or !args[1].isInt() or !args[2].isInt()) return error.Type;
    var y = args[0].asInt();
    const m = args[1].asInt();
    const d = args[2].asInt();
    if (m < 1 or m > 12 or d < 1 or d > 31) return error.Domain;
    if (m <= 2) y -= 1;
    const era = @divFloor(y, 400);
    const yoe: i64 = y - era * 400;
    const doy: i64 = @divFloor(153 * (m + (if (m > 2) @as(i64, -3) else @as(i64, 9))) + 2, 5) + d - 1;
    const doe: i64 = yoe * 365 + @divFloor(yoe, 4) - @divFloor(yoe, 100) + doy;
    const days_unix = era * 146097 + doe - 719468;
    const days_k2000 = days_unix - 10957; // 2000-01-01 = 0
    return vm.heap.intValue(days_k2000);
}

/// Native file/stdin reader: `read "path"` (or `read "-"` for stdin) -> `u8` byte/string vector.
fn nativeRead(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (comptime builtin.os.tag == .freestanding) return error.Unsupported;
    if (args.len != 1) return error.Arity;
    var single_char: [1]u8 = undefined;
    var dense_path: ?*DenseHeader = null;
    defer if (dense_path) |d| vm.heap.releaseHeader(&d.header);
    const path: []const u8 = if (args[0].isChar()) blk: {
        single_char[0] = args[0].asChar();
        break :blk &single_char;
    } else if (table_mod.isArray(args[0]) and args[0].asObj().dtype == .u8) blk: {
        const d = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
        dense_path = d;
        break :blk d.payloadConst(.u8);
    } else return error.Type;
    if (path.len == 0) return error.Domain;

    if (std.mem.eql(u8, path, "-")) {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(vm.allocator);
        const chunk = try vm.allocator.alloc(u8, 262144);
        defer vm.allocator.free(chunk);
        while (true) {
            const n = std.c.read(std.c.STDIN_FILENO, chunk.ptr, chunk.len);
            if (n < 0) return error.Internal;
            if (n == 0) break;
            try buf.appendSlice(vm.allocator, chunk[0..@intCast(n)]);
        }
        return array_mod.fromSlice(vm.heap, .u8, buf.items);
    } else {
        const path_z = try vm.allocator.alloc(u8, path.len + 1);
        defer vm.allocator.free(path_z);
        @memcpy(path_z[0..path.len], path);
        path_z[path.len] = 0;
        const f = std.c.fopen(@ptrCast(path_z.ptr), "rb") orelse return error.Domain;
        defer _ = std.c.fclose(f);

        // Fast path for seekable regular files: allocate exact target DenseHeader(.u8) once and fread directly!
        const stdio_seek = struct {
            extern "c" fn fseek(stream: *std.c.FILE, offset: c_long, whence: c_int) c_int;
            extern "c" fn ftell(stream: *std.c.FILE) c_long;
        };
        if (stdio_seek.fseek(f, 0, std.c.SEEK.END) == 0) {
            const end_pos = stdio_seek.ftell(f);
            if (end_pos >= 0 and stdio_seek.fseek(f, 0, std.c.SEEK.SET) == 0) {
                const sz: usize = @intCast(end_pos);
                const out = try array_mod.initDense(vm.heap, .u8, sz);
                errdefer vm.heap.release(out);
                const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
                const dst = dense.payloadMut(.u8);
                var got: usize = 0;
                while (got < sz) {
                    const n = std.c.fread(dst.ptr + got, 1, sz - got, f);
                    if (n == 0) break;
                    got += n;
                }
                dense.len = got;
                return out;
            }
            _ = stdio_seek.fseek(f, 0, std.c.SEEK.SET);
        }

        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(vm.allocator);
        const chunk = try vm.allocator.alloc(u8, 262144);
        defer vm.allocator.free(chunk);
        while (true) {
            const n = std.c.fread(chunk.ptr, 1, chunk.len, f);
            if (n == 0) break;
            try buf.appendSlice(vm.allocator, chunk[0..n]);
        }
        return array_mod.fromSlice(vm.heap, .u8, buf.items);
    }
}

/// Native file/stdout writer: `write["path"; bytes]` (or `write["-"; bytes]` for stdout) -> byte count.
fn nativeWrite(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (comptime builtin.os.tag == .freestanding) return error.Unsupported;
    if (args.len != 2) return error.Arity;
    var single_path: [1]u8 = undefined;
    var dense_path: ?*DenseHeader = null;
    defer if (dense_path) |d| vm.heap.releaseHeader(&d.header);
    const path: []const u8 = if (args[0].isChar()) blk: {
        single_path[0] = args[0].asChar();
        break :blk &single_path;
    } else if (table_mod.isArray(args[0]) and args[0].asObj().dtype == .u8) blk: {
        const d = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
        dense_path = d;
        break :blk d.payloadConst(.u8);
    } else return error.Type;
    if (path.len == 0) return error.Domain;

    var single_data: [1]u8 = undefined;
    var dense_data: ?*DenseHeader = null;
    defer if (dense_data) |d| vm.heap.releaseHeader(&d.header);
    const data: []const u8 = if (args[1].isChar()) blk: {
        single_data[0] = args[1].asChar();
        break :blk &single_data;
    } else if (table_mod.isArray(args[1]) and args[1].asObj().dtype == .u8) blk: {
        const d = try array_mod.ensureDense(vm.heap, @constCast(args[1].asObj()));
        dense_data = d;
        break :blk d.payloadConst(.u8);
    } else return error.Type;

    if (std.mem.eql(u8, path, "-")) {
        var off: usize = 0;
        while (off < data.len) {
            const n = std.c.write(std.c.STDOUT_FILENO, data.ptr + off, data.len - off);
            if (n <= 0) return error.Internal;
            off += @intCast(n);
        }
    } else {
        const path_z = try vm.allocator.alloc(u8, path.len + 1);
        defer vm.allocator.free(path_z);
        @memcpy(path_z[0..path.len], path);
        path_z[path.len] = 0;
        const f = std.c.fopen(@ptrCast(path_z.ptr), "wb") orelse return error.Domain;
        defer _ = std.c.fclose(f);
        if (data.len > 0) {
            const written = std.c.fwrite(data.ptr, 1, data.len, f);
            if (written != data.len) return error.Internal;
        }
    }
    return vm.heap.intValue(@intCast(data.len));
}

const CsvCellSpan = struct {
    start: usize,
    end: usize,
    quoted: bool,
};

fn nextCsvRow(
    alloc: std.mem.Allocator,
    text: []const u8,
    pos: *usize,
    out_cells: *std.ArrayListUnmanaged(CsvCellSpan),
) KError!bool {
    out_cells.clearRetainingCapacity();
    while (pos.* < text.len and (text[pos.*] == '\r' or text[pos.*] == '\n')) : (pos.* += 1) {}
    if (pos.* >= text.len) return false;

    while (true) {
        if (pos.* < text.len and text[pos.*] == '"') {
            pos.* += 1;
            const start = pos.*;
            while (pos.* < text.len) {
                if (text[pos.*] == '"') {
                    if (pos.* + 1 < text.len and text[pos.* + 1] == '"') {
                        pos.* += 2;
                        continue;
                    }
                    break;
                }
                pos.* += 1;
            }
            const end = pos.*;
            if (pos.* < text.len and text[pos.*] == '"') pos.* += 1;
            try out_cells.append(alloc, .{ .start = start, .end = end, .quoted = true });
            while (pos.* < text.len and (text[pos.*] == ' ' or text[pos.*] == '\t')) : (pos.* += 1) {}
            if (pos.* < text.len and text[pos.*] == ',') {
                pos.* += 1;
                continue;
            }
        } else {
            const start = pos.*;
            while (pos.* < text.len and text[pos.*] != ',' and text[pos.*] != '\n' and text[pos.*] != '\r') : (pos.* += 1) {}
            const end = pos.*;
            try out_cells.append(alloc, .{ .start = start, .end = end, .quoted = false });
            if (pos.* < text.len and text[pos.*] == ',') {
                pos.* += 1;
                continue;
            }
        }
        if (pos.* < text.len and text[pos.*] == '\r') pos.* += 1;
        if (pos.* < text.len and text[pos.*] == '\n') pos.* += 1;
        return true;
    }
}

fn unescapeCsvField(alloc: std.mem.Allocator, raw: []const u8, quoted: bool, scratch: *std.ArrayListUnmanaged(u8)) KError![]const u8 {
    if (!quoted) return std.mem.trim(u8, raw, " \t");
    if (std.mem.indexOf(u8, raw, "\"\"") == null) return raw;
    scratch.clearRetainingCapacity();
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '"' and i + 1 < raw.len and raw[i + 1] == '"') {
            try scratch.append(alloc, '"');
            i += 2;
        } else {
            try scratch.append(alloc, raw[i]);
            i += 1;
        }
    }
    return scratch.items;
}

const CsvColKind = enum(u8) { empty, int, float, str };

/// Pure-Zig zero-dep RFC-4180 CSV parser: `fromcsv "a,b\n1,2\n3,4"` -> `TableObj` with directly typed columns.
fn nativeFromCsv(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1 or !table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
    const heap = vm.heap;
    const alloc = vm.allocator;
    const dense = try array_mod.ensureDense(heap, @constCast(args[0].asObj()));
    defer heap.releaseHeader(&dense.header);
    const text = std.mem.trimEnd(u8, dense.payloadConst(.u8), "\r\n");
    if (text.len == 0) return error.Domain;

    var pos: usize = 0;
    var row_cells: std.ArrayListUnmanaged(CsvCellSpan) = .empty;
    defer row_cells.deinit(alloc);
    var scratch: std.ArrayListUnmanaged(u8) = .empty;
    defer scratch.deinit(alloc);

    if (!try nextCsvRow(alloc, text, &pos, &row_cells)) return error.Domain;
    const ncols = row_cells.items.len;
    if (ncols == 0) return error.Domain;

    var col_names: std.ArrayListUnmanaged(u32) = .empty;
    defer col_names.deinit(alloc);
    try col_names.ensureTotalCapacity(alloc, ncols);
    for (row_cells.items) |span| {
        const name = try @call(.never_inline, unescapeCsvField, .{ alloc, text[span.start..span.end], span.quoted, &scratch });
        col_names.appendAssumeCapacity(try vm.symbols.intern(name));
    }

    // Pass 1: parse all row cell spans and infer each column's tightest dtype in one flat buffer.
    var kinds = try alloc.alloc(CsvColKind, ncols);
    defer alloc.free(kinds);
    @memset(kinds, .empty);
    var fits_i32 = try alloc.alloc(bool, ncols);
    defer alloc.free(fits_i32);
    @memset(fits_i32, true);

    var all_cells: std.ArrayListUnmanaged(CsvCellSpan) = .empty;
    defer all_cells.deinit(alloc);
    var nrows: usize = 0;

    while (try nextCsvRow(alloc, text, &pos, &row_cells)) {
        nrows += 1;
        for (0..ncols) |c| {
            const span: CsvCellSpan = if (c < row_cells.items.len)
                row_cells.items[c]
            else
                .{ .start = 0, .end = 0, .quoted = false };
            try all_cells.append(alloc, span);
            if (kinds[c] == .str) continue;
            const field = try @call(.never_inline, unescapeCsvField, .{ alloc, text[span.start..span.end], span.quoted, &scratch });
            if (field.len == 0) {
                fits_i32[c] = false;
                continue;
            }
            if (span.quoted) {
                kinds[c] = .str;
                continue;
            }
            if (kinds[c] == .empty or kinds[c] == .int) {
                if (std.fmt.parseInt(i64, field, 10)) |iv| {
                    kinds[c] = .int;
                    if (iv < std.math.minInt(i32) + 1 or iv > std.math.maxInt(i32)) fits_i32[c] = false;
                    continue;
                } else |_| {}
            }
            if (std.fmt.parseFloat(f64, field)) |_| {
                kinds[c] = .float;
            } else |_| {
                kinds[c] = .str;
            }
        }
    }

    // Pass 2: directly build typed dense columns (zero per-cell Value boxing for numeric columns!).
    const keys = try array_mod.fromSlice(heap, .sym, col_names.items);
    defer heap.release(keys);
    const vals = try array_mod.initDense(heap, .val, ncols);
    defer heap.release(vals);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    for (0..ncols) |c| {
        switch (kinds[c]) {
            .int => {
                if (fits_i32[c]) {
                    const col = try array_mod.initDense(heap, .i32, nrows);
                    errdefer heap.release(col);
                    const dst = @as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.i32);
                    for (0..nrows) |r| {
                        const sp = all_cells.items[r * ncols + c];
                        const field = try unescapeCsvField(alloc, text[sp.start..sp.end], sp.quoted, &scratch);
                        dst[r] = if (field.len == 0) std.math.minInt(i32) else @intCast(std.fmt.parseInt(i64, field, 10) catch 0);
                    }
                    vslots[c] = col;
                } else {
                    const col = try array_mod.initDense(heap, .i64, nrows);
                    errdefer heap.release(col);
                    const dst = @as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.i64);
                    for (0..nrows) |r| {
                        const sp = all_cells.items[r * ncols + c];
                        const field = try unescapeCsvField(alloc, text[sp.start..sp.end], sp.quoted, &scratch);
                        dst[r] = if (field.len == 0) value_mod.int_null else (std.fmt.parseInt(i64, field, 10) catch value_mod.int_null);
                    }
                    vslots[c] = col;
                }
            },
            .float => {
                const col = try array_mod.initDense(heap, .f64, nrows);
                errdefer heap.release(col);
                const dst = @as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.f64);
                for (0..nrows) |r| {
                    const sp = all_cells.items[r * ncols + c];
                    const field = try unescapeCsvField(alloc, text[sp.start..sp.end], sp.quoted, &scratch);
                    dst[r] = if (field.len == 0) value_mod.floatNull() else (std.fmt.parseFloat(f64, field) catch value_mod.floatNull());
                }
                vslots[c] = col;
            },
            .empty, .str => {
                const col = try array_mod.initDense(heap, .val, nrows);
                errdefer heap.release(col);
                const dst = @as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.val);
                @memset(dst, Value.nil());
                for (0..nrows) |r| {
                    const sp = all_cells.items[r * ncols + c];
                    const field = try unescapeCsvField(alloc, text[sp.start..sp.end], sp.quoted, &scratch);
                    dst[r] = try array_mod.fromSlice(heap, .u8, field);
                }
                vslots[c] = col;
            },
        }
    }

    const tbl = try heap.allocTable(keys, vals);
    return Value.obj(&tbl.header);
}

fn writeCsvField(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), bytes: []const u8) KError!void {
    var needs_quote = false;
    for (bytes) |b| {
        if (b == ',' or b == '"' or b == '\n' or b == '\r') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) {
        try out.appendSlice(alloc, bytes);
        return;
    }
    try out.append(alloc, '"');
    for (bytes) |b| {
        if (b == '"') try out.append(alloc, '"');
        try out.append(alloc, b);
    }
    try out.append(alloc, '"');
}

/// Pure-Zig zero-dep RFC-4180 CSV serializer: `tocsv[table]` -> `u8` string.
fn nativeToCsv(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1 or !args[0].isObj()) return error.Type;
    const heap = vm.heap;
    const alloc = vm.allocator;
    const hdr = args[0].asObj();
    var owned_tbl: ?Value = null;
    defer if (owned_tbl) |v| heap.release(v);

    const tbl: *const heap_mod.TableObj = switch (hdr.kind) {
        .table => @fieldParentPtr("header", hdr),
        .dict => blk: {
            const tv = try table_mod.dictToTable(heap, @fieldParentPtr("header", hdr));
            owned_tbl = tv;
            break :blk @fieldParentPtr("header", tv.asObj());
        },
        else => return error.Type,
    };

    const kh = tbl.columns.asObj();
    const vh = tbl.values.asObj();
    const ncols = array_mod.arrayLen(kh);
    const nrows = table_mod.tableRowCount(tbl);

    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(alloc);

    for (0..ncols) |c| {
        if (c > 0) try out.append(alloc, ',');
        const k = try array_mod.getElement(heap, kh, c);
        defer heap.release(k);
        if (k.isSym()) {
            try writeCsvField(alloc, &out, vm.symbols.nameOf(k.asSym()));
        } else {
            const ks = try render_mod.formatValue(alloc, heap, vm.symbols, k);
            defer alloc.free(ks);
            try writeCsvField(alloc, &out, ks);
        }
    }
    try out.append(alloc, '\n');

    var cols = try alloc.alloc(Value, ncols);
    defer {
        for (cols) |cv| heap.release(cv);
        alloc.free(cols);
    }
    @memset(cols, Value.nil());
    for (0..ncols) |c| {
        cols[c] = try array_mod.getElement(heap, vh, c);
    }

    var num_buf: [64]u8 = undefined;
    for (0..nrows) |r| {
        for (0..ncols) |c| {
            if (c > 0) try out.append(alloc, ',');
            const cell = try array_mod.getElement(heap, cols[c].asObj(), r);
            defer heap.release(cell);
            switch (cell.tag()) {
                .nil => {},
                .bool => try out.append(alloc, if (cell.asBool()) '1' else '0'),
                .char => try writeCsvField(alloc, &out, &.{cell.asChar()}),
                .sym => try writeCsvField(alloc, &out, vm.symbols.nameOf(cell.asSym())),
                .int => {
                    const iv = cell.asInt();
                    if (iv != value_mod.int_null) {
                        const s = std.fmt.bufPrint(&num_buf, "{d}", .{iv}) catch unreachable;
                        try out.appendSlice(alloc, s);
                    }
                },
                .float, .float32 => {
                    const fv = cell.asFloat();
                    if (std.math.isFinite(fv)) {
                        const s = std.fmt.bufPrint(&num_buf, "{d}", .{fv}) catch unreachable;
                        try out.appendSlice(alloc, s);
                    }
                },
                .obj => {
                    const ch = cell.asObj();
                    if (ch.dtype == .u8 and (ch.kind == .dense_array or ch.kind == .strided_view)) {
                        const cd = try array_mod.ensureDense(heap, @constCast(ch));
                        defer heap.releaseHeader(&cd.header);
                        try writeCsvField(alloc, &out, cd.payloadConst(.u8));
                    } else {
                        const s = try render_mod.formatValue(alloc, heap, vm.symbols, cell);
                        defer alloc.free(s);
                        try writeCsvField(alloc, &out, s);
                    }
                },
                else => {},
            }
        }
        try out.append(alloc, '\n');
    }
    return array_mod.fromSlice(heap, .u8, out.items);
}

/// Pure-Zig zero-dep JSON serializer: `tojson[val]` -> `u8` JSON string (reuses `` `j@x ``).
fn nativeToJson(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1) return error.Arity;
    return verbs_mod.encodeJsonValue(vm, args[0]);
}

/// Pure-Zig zero-dep Arrow IPC (Feather v2 file & stream) reader: `fromipc bytes` -> `TableObj`.
fn nativeFromIpc(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1 or !table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    const dense = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
    defer vm.heap.releaseHeader(&dense.header);
    return @call(.never_inline, ipc_mod.decodeIpc, .{ sess, dense.payloadConst(.u8) });
}

/// Pure-Zig zero-dep Arrow IPC stream writer: `toipc table` -> `u8` bytes.
fn nativeToIpc(ctx: ?*anyopaque, _: *Vm, args: []const Value) KError!Value {
    if (args.len != 1) return error.Arity;
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    return @call(.never_inline, ipc_mod.encodeIpcStream, .{ sess, args[0] });
}

/// Extracts a list of column-name slices from a K symbol, symbol vector, string, or list of strings/symbols.
fn extractColNames(
    alloc: std.mem.Allocator,
    vm: *Vm,
    val: Value,
    owned_bufs: *std.ArrayListUnmanaged([]u8),
) KError![]const []const u8 {
    var names: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer names.deinit(alloc);
    if (val.isSym()) {
        try names.append(alloc, vm.symbols.nameOf(val.asSym()));
        return names.toOwnedSlice(alloc);
    }
    if (table_mod.isArray(val)) {
        const hdr = val.asObj();
        const len = array_mod.arrayLen(hdr);
        if (hdr.dtype == .sym) {
            try names.ensureTotalCapacity(alloc, len);
            for (0..len) |i| {
                const e = try array_mod.getElement(vm.heap, hdr, i);
                defer vm.heap.release(e);
                names.appendAssumeCapacity(vm.symbols.nameOf(e.asSym()));
            }
            return names.toOwnedSlice(alloc);
        }
        if (hdr.dtype == .u8) {
            const d = try array_mod.ensureDense(vm.heap, @constCast(hdr));
            defer vm.heap.releaseHeader(&d.header);
            const copy = try alloc.dupe(u8, d.payloadConst(.u8));
            errdefer alloc.free(copy);
            try owned_bufs.append(alloc, copy);
            try names.append(alloc, copy);
            return names.toOwnedSlice(alloc);
        }
        if (hdr.dtype == .val) {
            try names.ensureTotalCapacity(alloc, len);
            for (0..len) |i| {
                const e = try array_mod.getElement(vm.heap, hdr, i);
                defer vm.heap.release(e);
                if (e.isSym()) {
                    names.appendAssumeCapacity(vm.symbols.nameOf(e.asSym()));
                } else if (table_mod.isArray(e) and e.asObj().dtype == .u8) {
                    const d = try array_mod.ensureDense(vm.heap, @constCast(e.asObj()));
                    defer vm.heap.releaseHeader(&d.header);
                    const copy = try alloc.dupe(u8, d.payloadConst(.u8));
                    errdefer alloc.free(copy);
                    try owned_bufs.append(alloc, copy);
                    names.appendAssumeCapacity(copy);
                } else return error.Type;
            }
            return names.toOwnedSlice(alloc);
        }
    }
    return error.Type;
}

noinline fn parsePredOp(vm: *Vm, v: Value) KError!parquet_mod.PredOp {
    var name_buf: [8]u8 = undefined;
    var name: []const u8 = &.{};
    if (v.isSym()) {
        name = vm.symbols.nameOf(v.asSym());
    } else if (v.isChar()) {
        name_buf[0] = v.asChar();
        name = name_buf[0..1];
    } else if (table_mod.isArray(v) and v.asObj().dtype == .u8) {
        const d = try array_mod.ensureDense(vm.heap, @constCast(v.asObj()));
        defer vm.heap.releaseHeader(&d.header);
        const s = d.payloadConst(.u8);
        if (s.len > name_buf.len) return error.Domain;
        @memcpy(name_buf[0..s.len], s);
        name = name_buf[0..s.len];
    } else return error.Type;

    if (std.mem.eql(u8, name, "eq") or std.mem.eql(u8, name, "=") or std.mem.eql(u8, name, "==")) return .eq;
    if (std.mem.eql(u8, name, "lt") or std.mem.eql(u8, name, "<")) return .lt;
    if (std.mem.eql(u8, name, "le") or std.mem.eql(u8, name, "<=")) return .le;
    if (std.mem.eql(u8, name, "gt") or std.mem.eql(u8, name, ">")) return .gt;
    if (std.mem.eql(u8, name, "ge") or std.mem.eql(u8, name, ">=")) return .ge;
    return error.Domain;
}

noinline fn parseOnePredicate(
    alloc: std.mem.Allocator,
    vm: *Vm,
    triple: Value,
    owned_bufs: *std.ArrayListUnmanaged([]u8),
    owned_vals: *std.ArrayListUnmanaged(Value),
) KError!parquet_mod.Predicate {
    if (!table_mod.isArray(triple) or triple.asObj().dtype != .val or array_mod.arrayLen(triple.asObj()) != 3) {
        return error.Type;
    }
    const hdr = triple.asObj();
    const c_val = try array_mod.getElement(vm.heap, hdr, 0);
    defer vm.heap.release(c_val);
    const op_val = try array_mod.getElement(vm.heap, hdr, 1);
    defer vm.heap.release(op_val);
    const rhs_val = try array_mod.getElement(vm.heap, hdr, 2);
    errdefer vm.heap.release(rhs_val);

    var col_name: []const u8 = &.{};
    if (c_val.isSym()) {
        col_name = vm.symbols.nameOf(c_val.asSym());
    } else if (table_mod.isArray(c_val) and c_val.asObj().dtype == .u8) {
        const d = try array_mod.ensureDense(vm.heap, @constCast(c_val.asObj()));
        defer vm.heap.releaseHeader(&d.header);
        const copy = try alloc.dupe(u8, d.payloadConst(.u8));
        errdefer alloc.free(copy);
        try owned_bufs.append(alloc, copy);
        col_name = copy;
    } else return error.Type;

    const op = try parsePredOp(vm, op_val);

    // Ensure string predicate values are dense `.u8` so `rowGroupMatches` can inspect them zero-copy
    const stored_val: Value = if (table_mod.isArray(rhs_val) and rhs_val.asObj().dtype == .u8) blk: {
        const d = try array_mod.ensureDense(vm.heap, @constCast(rhs_val.asObj()));
        vm.heap.release(rhs_val);
        break :blk Value.obj(&d.header);
    } else rhs_val;
    errdefer vm.heap.release(stored_val);
    try owned_vals.append(alloc, stored_val);

    return .{ .col = col_name, .op = op, .val = stored_val };
}

noinline fn extractPredicates(
    alloc: std.mem.Allocator,
    vm: *Vm,
    v: Value,
    owned_bufs: *std.ArrayListUnmanaged([]u8),
    owned_vals: *std.ArrayListUnmanaged(Value),
) KError![]parquet_mod.Predicate {
    if (v.isNil()) return alloc.alloc(parquet_mod.Predicate, 0);
    if (!table_mod.isArray(v) or v.asObj().dtype != .val) return error.Type;
    const hdr = v.asObj();
    const len = array_mod.arrayLen(hdr);
    if (len == 0) return alloc.alloc(parquet_mod.Predicate, 0);

    // Detect single triple `(col; op; val)` vs list of triples `((c1; op1; v1); ...)`
    const e0 = try array_mod.getElement(vm.heap, hdr, 0);
    defer vm.heap.release(e0);
    const is_single_triple = (len == 3) and (e0.isSym() or (table_mod.isArray(e0) and e0.asObj().dtype == .u8));
    if (is_single_triple) {
        const out = try alloc.alloc(parquet_mod.Predicate, 1);
        errdefer alloc.free(out);
        out[0] = try parseOnePredicate(alloc, vm, v, owned_bufs, owned_vals);
        return out;
    }

    const out = try alloc.alloc(parquet_mod.Predicate, len);
    errdefer alloc.free(out);
    for (0..len) |i| {
        const item = try array_mod.getElement(vm.heap, hdr, i);
        defer vm.heap.release(item);
        out[i] = try parseOnePredicate(alloc, vm, item, owned_bufs, owned_vals);
    }
    return out;
}

noinline fn extractPaths(
    alloc: std.mem.Allocator,
    vm: *Vm,
    v: Value,
    owned_bufs: *std.ArrayListUnmanaged([]u8),
) KError![]const []const u8 {
    if (!table_mod.isArray(v)) return error.Type;
    const hdr = v.asObj();
    if (hdr.dtype == .u8) {
        const d = try array_mod.ensureDense(vm.heap, @constCast(hdr));
        defer vm.heap.releaseHeader(&d.header);
        const copy = try alloc.dupe(u8, d.payloadConst(.u8));
        errdefer alloc.free(copy);
        try owned_bufs.append(alloc, copy);
        const out = try alloc.alloc([]const u8, 1);
        out[0] = copy;
        return out;
    }
    if (hdr.dtype == .val) {
        const len = array_mod.arrayLen(hdr);
        if (len == 0) return error.Domain;
        const out = try alloc.alloc([]const u8, len);
        errdefer alloc.free(out);
        for (0..len) |i| {
            const e = try array_mod.getElement(vm.heap, hdr, i);
            defer vm.heap.release(e);
            if (!table_mod.isArray(e) or e.asObj().dtype != .u8) return error.Type;
            const d = try array_mod.ensureDense(vm.heap, @constCast(e.asObj()));
            defer vm.heap.releaseHeader(&d.header);
            const copy = try alloc.dupe(u8, d.payloadConst(.u8));
            errdefer alloc.free(copy);
            try owned_bufs.append(alloc, copy);
            out[i] = copy;
        }
        return out;
    }
    return error.Type;
}

/// Pure-Zig zero-dep Apache Parquet reader:
/// - `fromparquet bytes` -> all columns
/// - `fromparquet[cols; bytes]` -> projected columns only (`cols` = symbol/syms/string/strings or `()` for all)
/// - `fromparquet[cols; bytes; preds]` -> projected columns + row-group pruning
fn nativeFromParquet(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len == 1) {
        if (!table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
        const dense = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
        defer vm.heap.releaseHeader(&dense.header);
        return @call(.never_inline, parquet_mod.decodeParquet, .{ sess, dense.payloadConst(.u8), null, &.{} });
    }
    if (args.len == 2 or args.len == 3) {
        if (!table_mod.isArray(args[1]) or args[1].asObj().dtype != .u8) return error.Type;
        var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (owned_bufs.items) |b| vm.allocator.free(b);
            owned_bufs.deinit(vm.allocator);
        }
        var owned_vals: std.ArrayListUnmanaged(Value) = .empty;
        defer {
            for (owned_vals.items) |val| vm.heap.release(val);
            owned_vals.deinit(vm.allocator);
        }
        const cols_opt: ?[]const []const u8 = if (args[0].isNil() or (table_mod.isArray(args[0]) and args[0].asObj().dtype == .val and array_mod.arrayLen(args[0].asObj()) == 0))
            null
        else
            try extractColNames(vm.allocator, vm, args[0], &owned_bufs);
        defer if (cols_opt) |c| vm.allocator.free(c);

        const preds = if (args.len == 3)
            try extractPredicates(vm.allocator, vm, args[2], &owned_bufs, &owned_vals)
        else
            try vm.allocator.alloc(parquet_mod.Predicate, 0);
        defer vm.allocator.free(preds);

        const dense = try array_mod.ensureDense(vm.heap, @constCast(args[1].asObj()));
        defer vm.heap.releaseHeader(&dense.header);
        return @call(.never_inline, parquet_mod.decodeParquet, .{ sess, dense.payloadConst(.u8), cols_opt, preds });
    }
    return error.Arity;
}

/// Direct `pread` Apache Parquet file reader (single file, glob pattern, or list of file paths):
/// - `readparquet["path"]` / `readparquet["dir/*.parquet"]` / `readparquet[("a.pq";"b.pq")]` -> all columns
/// - `readparquet[path; cols]` -> projected columns only (`cols` = `()` for all)
/// - `readparquet[path; cols; preds]` -> projected columns + row-group statistics pruning before `pread`
fn nativeReadParquet(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (comptime builtin.os.tag == .freestanding) return error.Unsupported;
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len < 1 or args.len > 3) return error.Arity;

    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| vm.allocator.free(b);
        owned_bufs.deinit(vm.allocator);
    }
    var owned_vals: std.ArrayListUnmanaged(Value) = .empty;
    defer {
        for (owned_vals.items) |val| vm.heap.release(val);
        owned_vals.deinit(vm.allocator);
    }

    const paths = try extractPaths(vm.allocator, vm, args[0], &owned_bufs);
    defer vm.allocator.free(paths);

    const cols_opt: ?[]const []const u8 = if (args.len >= 2 and !(args[1].isNil() or (table_mod.isArray(args[1]) and args[1].asObj().dtype == .val and array_mod.arrayLen(args[1].asObj()) == 0)))
        try extractColNames(vm.allocator, vm, args[1], &owned_bufs)
    else
        null;
    defer if (cols_opt) |c| vm.allocator.free(c);

    const preds = if (args.len == 3)
        try extractPredicates(vm.allocator, vm, args[2], &owned_bufs, &owned_vals)
    else
        try vm.allocator.alloc(parquet_mod.Predicate, 0);
    defer vm.allocator.free(preds);

    return @call(.never_inline, parquet_mod.decodeParquetFiles, .{ sess, paths, cols_opt, preds });
}

/// Footer-only Parquet metadata inspector: `pqmeta["path"]` -> Table(`rg `col `rows `nulls `min `max).
fn nativePqMeta(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (comptime builtin.os.tag == .freestanding) return error.Unsupported;
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len != 1) return error.Arity;
    if (!table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
    const path_d = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
    defer vm.heap.releaseHeader(&path_d.header);
    return @call(.never_inline, parquet_mod.decodeParquetMetaFile, .{ sess, path_d.payloadConst(.u8) });
}

fn nativeJoinDispatch(ctx: ?*anyopaque, vm: *Vm, args: []const Value, mode: enum { lj, ij, aj }) KError!Value {
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len != 3) return error.Arity;
    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| vm.allocator.free(b);
        owned_bufs.deinit(vm.allocator);
    }
    const keys = try extractColNames(vm.allocator, vm, args[0], &owned_bufs);
    defer vm.allocator.free(keys);
    return switch (mode) {
        .lj => @call(.never_inline, join_mod.evalEquiJoin, .{ sess, .left, keys, args[1], args[2] }),
        .ij => @call(.never_inline, join_mod.evalEquiJoin, .{ sess, .inner, keys, args[1], args[2] }),
        .aj => @call(.never_inline, join_mod.evalAsofJoin, .{ sess, keys, args[1], args[2] }),
    };
}

fn nativeLeftJoin(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return nativeJoinDispatch(ctx, vm, args, .lj);
}

fn nativeInnerJoin(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return nativeJoinDispatch(ctx, vm, args, .ij);
}

fn nativeAsofJoin(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return nativeJoinDispatch(ctx, vm, args, .aj);
}

fn nativeWindowJoinDispatch(ctx: ?*anyopaque, vm: *Vm, args: []const Value, include_prevailing: bool) KError!Value {
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len != 4) return error.Arity;
    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| vm.allocator.free(b);
        owned_bufs.deinit(vm.allocator);
    }
    const keys = try extractColNames(vm.allocator, vm, args[1], &owned_bufs);
    defer vm.allocator.free(keys);
    return @call(.never_inline, join_mod.evalWindowJoin, .{ sess, include_prevailing, args[0], keys, args[2], args[3] });
}

fn nativeWindowJoin(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return nativeWindowJoinDispatch(ctx, vm, args, true);
}

fn nativeWindowJoin1(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return nativeWindowJoinDispatch(ctx, vm, args, false);
}

fn nativeGroupBy(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len != 3) return error.Arity;
    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| vm.allocator.free(b);
        owned_bufs.deinit(vm.allocator);
    }
    const keys: []const []const u8 = if (table_mod.isArray(args[0]) and array_mod.arrayLen(args[0].asObj()) == 0)
        &.{}
    else
        try extractColNames(vm.allocator, vm, args[0], &owned_bufs);
    defer if (keys.len > 0) vm.allocator.free(keys);
    return @call(.never_inline, join_mod.evalGroupBy, .{ sess, keys, args[1], args[2] });
}

/// Pure-Zig zero-dep JSON parser using `std.json` -> K scalars, arrays, and dicts!
fn nativeFromJson(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1 or !table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
    const dense = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
    defer vm.heap.releaseHeader(&dense.header);

    const parsed = std.json.parseFromSlice(std.json.Value, vm.allocator, dense.payloadConst(.u8), .{}) catch return error.Parse;
    defer parsed.deinit();
    return jsonToKiwi(vm, parsed.value);
}

fn jsonToKiwi(vm: *Vm, jv: std.json.Value) KError!Value {
    const heap = vm.heap;
    return switch (jv) {
        .null => Value.nil(),
        .bool => |b| Value.fromBool(b),
        .integer => |i| heap.intValue(i),
        .float => |f| Value.float(f),
        .number_string => |s| Value.float(std.fmt.parseFloat(f64, s) catch return error.Parse),
        .string => |s| array_mod.fromSlice(heap, .u8, s),
        .array => |arr| blk: {
            const out = try array_mod.initDense(heap, .val, arr.items.len);
            errdefer heap.release(out);
            const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
            @memset(slots, Value.nil());
            for (arr.items, 0..) |it, i| slots[i] = try jsonToKiwi(vm, it);
            break :blk table_mod.tightenList(heap, out);
        },
        .object => |obj| blk: {
            const n = obj.count();
            const keys = try array_mod.initDense(heap, .sym, n);
            errdefer heap.release(keys);
            const vals = try array_mod.initDense(heap, .val, n);
            errdefer heap.release(vals);
            const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
            const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
            @memset(vslots, Value.nil());
            var it = obj.iterator();
            var i: usize = 0;
            while (it.next()) |entry| : (i += 1) {
                kslots[i] = try vm.symbols.intern(entry.key_ptr.*);
                vslots[i] = try jsonToKiwi(vm, entry.value_ptr.*);
            }
            const tight_v = try table_mod.tightenList(heap, vals);
            errdefer heap.release(tight_v);
            const d = try heap.allocDict(keys, tight_v);
            heap.release(keys);
            heap.release(tight_v);
            break :blk Value.obj(&d.header);
        },
    };
}

// ---------------------------------------------------------------------------
// Milestone 4 End-to-End Tests (Verbs, Adverbs, Dicts, Tables, Natives, OOM)
// ---------------------------------------------------------------------------

test "Session executes core K verbs, adverbs, dicts, tables, amend, CSV, JSON, and dates with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{});
        defer s.destroy();

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            .{ .expr = "1+2", .expected = "3" },
            .{ .expr = "+/1 2 3*4 5 6", .expected = "32" },
            .{ .expr = "+\\1 2 3 4", .expected = "1 3 6 10" },
            .{ .expr = "!5", .expected = "0 1 2 3 4" },
            .{ .expr = "&00110011b", .expected = "2 3 6 7" },
            .{ .expr = "|1 2 3 4", .expected = "4 3 2 1" },
            .{ .expr = "<5 7 0 12", .expected = "2 0 1 3" },
            .{ .expr = ">5 7 0 12", .expected = "3 1 0 2" },
            .{ .expr = "~1 0 1", .expected = "010b" },
            .{ .expr = "`I$\"23\"", .expected = "23" },
            .{ .expr = "`i$\"23\"", .expected = "50 51" },
            .{ .expr = "\"abracadabra\"^\"bc\"", .expected = "\"araadara\"" },
            .{ .expr = "1 3 2 5 1 2 3^1 3 5", .expected = "2 2" },
            .{ .expr = "?\"mississippi\"", .expected = "\"misp\"" },
            .{ .expr = "+':4 8 16", .expected = "4 12 24" },
            .{ .expr = "-':4 8 16", .expected = "4 4 8" },
            .{ .expr = "2+/:0 1 2", .expected = "2 3 4" },
            .{ .expr = "\",\"/(\"a\";\"bb\";\"c\")", .expected = "\"a,bb,c\"" },
            .{ .expr = "@[1 2 3;1;:;9]", .expected = "1 9 3" },
            .{ .expr = "@[1 2 3;1;+;10]", .expected = "1 12 3" },
            .{ .expr = "d:`a`b!1 2; d[`b]", .expected = "2" },
            .{ .expr = "t:+`a`b!(1 2 3;4 5 6); +/t[`b]", .expected = "15" },
            .{ .expr = "t:+`a`b!(1 2 3;4 5 6); #t", .expected = "3" },
            .{ .expr = "date[2000;1;1]", .expected = "0" },
            .{ .expr = "t:fromcsv \"x,y\\n1,10\\n2,20\\n3,30\"; +/t[`y]", .expected = "60" },
            .{ .expr = "t:fromcsv \"name,val\\n\\\"a,b\\\",1.5\\n\\\"c\\\"\\\"d\\\",\\n\"; (t[`name][0]~\"a,b\")&(t[`name][1]~\"c\\\"d\")&1=+/^t[`val]", .expected = "1b" },
            .{ .expr = "t:fromcsv \"k,v\\n\\\"a,b\\\",10\\nx,20\\n\"; t2:fromcsv tocsv t; (30=+/t2[`v])&(t2[`k][0]~\"a,b\")", .expected = "1b" },
            .{ .expr = "j:fromjson \"{\\\"a\\\":[1,2,3]}\"; +/j[`a]", .expected = "6" },
            .{ .expr = "j:fromjson tojson `a`b!(1 2;\"hi\"); (3=+/j[`a])&(j[`b]~\"hi\")", .expected = "1b" },
            .{ .expr = "s:\"this  is  spaced\"; s@&0=0&':s=\" \"", .expected = "\"this is spaced\"" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }

        // Native file read/write round-trip (`write` -> `read` -> `fromcsv` -> `tocsv`)
        if (comptime builtin.os.tag != .freestanding) {
            const tmp_path = "/tmp/kiwi_v2_io_roundtrip_test.csv";
            defer _ = std.c.unlink(tmp_path);
            const got_io = try s.evalRender(
                acct.allocator(),
                "t:+`sym`px`qty!(`a`b;10.5 20.0;2 3); n:write[\"" ++ tmp_path ++ "\";tocsv t]; t2:fromcsv read \"" ++ tmp_path ++ "\"; (+/t2[`px]*t2[`qty];n>0)",
            );
            defer acct.allocator().free(got_io);
            try std.testing.expectEqualStrings("(81.0;1b)", got_io);
        }
    }
    try acct.expectZeroLeaks();
}

fn sessionOomScenario(allocator: std.mem.Allocator) !void {
    const s = try Session.create(allocator, .{});
    defer s.destroy();
    const out = try s.evalRender(allocator, "t:+`a`b!(1 2 3;4 5 6); +/t[`b]");
    defer allocator.free(out);
}

test "OOM fault injection across Session + verbs + tables + render leaks zero bytes" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, sessionOomScenario, .{});
}

test "SIMD floor and integer mod/divFloor match exact K semantics across edge cases" {
    const AccountingAllocator = @import("accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0 });
        defer s.destroy();

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            // SIMD f64 floor: normal i32-range, negative fractions, tail lanes
            .{ .expr = "_(-3.1 -2.0 -0.01 0.0 0.99 1.0 2.9 100.5 999.9)", .expected = "-4 -2 -1 0 0 1 2 100 999" },
            // Fallback to i64 on NaN/Inf and >i32 floats
            .{ .expr = "_(1.5 2.5 3.5 4.5 0n 0w -0w 3000000000.9 -3000000000.1)", .expected = "1 2 3 4 0N 0N 0N 3000000000 -3000000001" },
            // Lowercase byte vector
            .{ .expr = "_\"Hello, KIWI-123!\"", .expected = "\"hello, kiwi-123!\"" },
            // Power-of-2 mod (positive & negative dividends)
            .{ .expr = "64!(-65 -64 -1 0 1 63 64 65 129)", .expected = "63 0 63 0 1 63 0 1 1" },
            // General non-power-of-2 SIMD reciprocal mod (positive & negative, exact multiples)
            .{ .expr = "7!(-15 -14 -7 -1 0 1 6 7 8 14 15)", .expected = "6 0 0 6 0 1 6 0 1 0 1" },
            .{ .expr = "10007!(-20014 -10007 -1 0 1 10006 10007 10008 20014)", .expected = "0 0 10006 0 1 10006 0 1 0" },
            // Negative divisor: floor division (power-of-2 and general)
            .{ .expr = "(-64)!(-65 -64 -1 0 1 63 64 65 129)", .expected = "-2 -1 -1 0 0 0 1 1 2" },
            .{ .expr = "(-7)!(-15 -14 -7 -1 0 1 6 7 8 14 15)", .expected = "-3 -2 -1 -1 0 0 0 1 1 2 2" },
            // i64 path preserving 0N
            .{ .expr = "64!(0N 10000000000 -1 64 65)", .expected = "0N 0 63 0 1" },
            .{ .expr = "7!(0N 10000000000 -1 7 8)", .expected = "0N 4 6 0 1" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }
    }
    try acct.expectZeroLeaks();
}

test "rank-2 dense matrices support idiomatic K row indexing, reductions, argmax, and row/col broadcast" {
    const AccountingAllocator = @import("accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .gpu_mode = .off });
        defer s.destroy();

        // Inject a 2x3 f32 dense matrix: [[1, 5, 2], [4, 4, 3]]
        const dims = [_]usize{ 2, 3 };
        const m_dense = try s.heap.allocDense(.f32, 6, &dims);
        @memcpy(m_dense.payloadMut(.f32), &[_]f32{ 1.0, 5.0, 2.0, 4.0, 4.0, 3.0 });
        try s.vm.setGlobal(try s.symbols.intern("M"), Value.obj(&m_dense.header));
        s.heap.releaseHeader(&m_dense.header);

        const b_dense = try s.heap.allocDense(.f32, 3, null);
        @memcpy(b_dense.payloadMut(.f32), &[_]f32{ 10.0, 20.0, 30.0 });
        try s.vm.setGlobal(try s.symbols.intern("B"), Value.obj(&b_dense.header));
        s.heap.releaseHeader(&b_dense.header);

        const r_dense = try s.heap.allocDense(.f32, 2, null);
        @memcpy(r_dense.payloadMut(.f32), &[_]f32{ 100.0, 200.0 });
        try s.vm.setGlobal(try s.symbols.intern("R"), Value.obj(&r_dense.header));
        s.heap.releaseHeader(&r_dense.header);

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            .{ .expr = "#M", .expected = "2" },
            .{ .expr = "M[0]", .expected = "1.0 5.0 2.0" },
            .{ .expr = "M[1]", .expected = "4.0 4.0 3.0" },
            .{ .expr = "M[-1]", .expected = "4.0 4.0 3.0" },
            .{ .expr = "M[1;2]", .expected = "3.0" },
            .{ .expr = "*M", .expected = "1.0 5.0 2.0" },
            .{ .expr = "+/ 'M", .expected = "8.0 11.0" },
            .{ .expr = "|/ 'M", .expected = "5.0 4.0" },
            .{ .expr = "&/ 'M", .expected = "1.0 3.0" },
            .{ .expr = "+/ '+M", .expected = "5.0 9.0 5.0" },
            .{ .expr = "(*>)'M", .expected = "1 0" }, // row 1 tie (4,4) picks first index 0
            .{ .expr = "{*>x}'M", .expected = "1 0" },
            .{ .expr = "(*<)'M", .expected = "0 2" },
            .{ .expr = "{*<x}'M", .expected = "0 2" },
            .{ .expr = "(M +\\: B)[0]", .expected = "11.0 25.0 32.0" },
            .{ .expr = "(M +\\: B)[1]", .expected = "14.0 24.0 33.0" },
            .{ .expr = "(B -/: M)[0]", .expected = "9.0 15.0 28.0" },
            .{ .expr = "(M + R)[0]", .expected = "101.0 105.0 102.0" },
            .{ .expr = "(M + R)[1]", .expected = "204.0 204.0 203.0" },
            .{ .expr = "(M - |/ 'M)[0]", .expected = "-4.0 0.0 -3.0" },
            .{ .expr = "M[1 0][0]", .expected = "4.0 4.0 3.0" },
            // Softmax row sums must equal 1.0
            .{ .expr = "e:exp M - |/ 'M; p:e % +/ 'e; +/ 'p", .expected = "1.0 1.0" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }
    }
    try acct.expectZeroLeaks();
}

test "f16 and bf16 storage dtypes, casts, arithmetic promotion, and 2D matmul leak zero bytes" {
    const AccountingAllocator = @import("accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .gpu_mode = .off });
        defer s.destroy();

        const dims = [_]usize{ 2, 3 };
        const a = try s.heap.allocDense(.f32, 6, &dims);
        @memcpy(a.payloadMut(.f32), &[_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 });
        try s.vm.setGlobal(try s.symbols.intern("A"), Value.obj(&a.header));
        s.heap.releaseHeader(&a.header);

        const b_dims = [_]usize{ 3, 2 };
        const b = try s.heap.allocDense(.f32, 6, &b_dims);
        @memcpy(b.payloadMut(.f32), &[_]f32{ 1.0, 0.5, 2.0, 1.0, 3.0, 1.5 });
        try s.vm.setGlobal(try s.symbols.intern("B"), Value.obj(&b.header));
        s.heap.releaseHeader(&b.header);

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            .{ .expr = "af:`f16$A; bf:`f16$B; +/af", .expected = "21.0" },
            .{ .expr = "cf:matmul[af;bf]; cf[0]", .expected = "14.0 7.0" },
            .{ .expr = "cf[1]", .expected = "32.0 16.0" },
            .{ .expr = "+/ 'cf", .expected = "21.0 48.0" },
            .{ .expr = "(*>)'cf", .expected = "0 0" },
            .{ .expr = "ab:`bf16$A; bb:`bf16$B; cb:matmul[ab;bb]; cb[0]", .expected = "14.0 7.0" },
            .{ .expr = "cb[1]", .expected = "32.0 16.0" },
            .{ .expr = "(ab+1.0)[0]", .expected = "2.0 3.0 4.0" },
            .{ .expr = "(`f32$af)[1]", .expected = "4.0 5.0 6.0" },
        };
        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }
        // Verify scalar float ops on f16/bf16 stay in f32 (not f64)
        const v_half_sc = try s.eval("0.5 * af");
        defer s.heap.release(v_half_sc);
        try std.testing.expectEqual(heap_mod.DType.f32, v_half_sc.asObj().dtype);
        const v_bf_sc = try s.eval("0.5 * ab");
        defer s.heap.release(v_bf_sc);
        try std.testing.expectEqual(heap_mod.DType.f32, v_bf_sc.asObj().dtype);
    }
    try acct.expectZeroLeaks();
}

test "bounded 1-level AST fusion preserves exact K semantics, shadowing guards, dtypes, and zero leaks" {
    const AccountingAllocator = @import("accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .gpu_mode = .off });
        defer s.destroy();

        // 1. Verify compiler emits `.fast_fused` for multi-op chains and keeps bare `+/x*y` on `.fast_dot`.
        const c_fused = try compile_mod.compileSource(acct.allocator(), &s.heap, &s.symbols, "+/tanh exp (0.5*x)+y");
        defer {
            c_fused.deinit(acct.allocator(), &s.heap);
            acct.allocator().destroy(c_fused);
        }
        try std.testing.expectEqual(@as(usize, 1), c_fused.fused_plans.len);
        try std.testing.expectEqual(@as(u8, 2), c_fused.fused_plans[0].num_inputs);
        try std.testing.expectEqual(@as(u8, 7), c_fused.fused_plans[0].node_count);

        const c_dot = try compile_mod.compileSource(acct.allocator(), &s.heap, &s.symbols, "+/x*y");
        defer {
            c_dot.deinit(acct.allocator(), &s.heap);
            acct.allocator().destroy(c_dot);
        }
        try std.testing.expectEqual(@as(usize, 0), c_dot.fused_plans.len);

        // 2. Inject f32, f64, f16, bf16, and 2D arrays and test fused execution + exact fallback.
        const x_f32 = try s.heap.allocDense(.f32, 4, null);
        @memcpy(x_f32.payloadMut(.f32), &[_]f32{ 0.5, 1.0, -0.5, 2.0 });
        try s.vm.setGlobal(try s.symbols.intern("xf"), Value.obj(&x_f32.header));
        s.heap.releaseHeader(&x_f32.header);

        const y_f32 = try s.heap.allocDense(.f32, 4, null);
        @memcpy(y_f32.payloadMut(.f32), &[_]f32{ 1.0, -0.5, 0.25, 0.5 });
        try s.vm.setGlobal(try s.symbols.intern("yf"), Value.obj(&y_f32.header));
        s.heap.releaseHeader(&y_f32.header);

        // Check fused `f32` stays `.f32` on array output
        const v_arr = try s.eval("(0.5*xf)+yf");
        defer s.heap.release(v_arr);
        try std.testing.expectEqual(heap_mod.DType.f32, v_arr.asObj().dtype);

        // Check fused scalar variable + deduplicated inputs
        const v_bin = try s.eval("+/((0.5*xf)+yf)*(xf-yf)");
        defer s.heap.release(v_bin);
        // Manual oracle:
        // i=0: (0.25+1.0)*(0.5-1.0) = 1.25*(-0.5) = -0.625
        // i=1: (0.5-0.5)*(1.0+0.5) = 0.0
        // i=2: (-0.25+0.25)*(-0.5-0.25) = 0.0
        // i=3: (1.0+0.5)*(2.0-0.5) = 1.5*1.5 = 2.25 => sum = 1.625
        try std.testing.expectApproxEqAbs(@as(f64, 1.625), v_bin.asFloat(), 1e-5);

        // Check integer fallback preserves exact integer arithmetic (NOT converted to float!)
        const got_int = try s.evalRender(acct.allocator(), "+/(2*1 2 3)+4 5 6");
        defer acct.allocator().free(got_int);
        try std.testing.expectEqualStrings("27", got_int);

        // Check 2D column-broadcast fusion `exp M - |/ 'M`
        const dims = [_]usize{ 2, 3 };
        const m_dense = try s.heap.allocDense(.f32, 6, &dims);
        @memcpy(m_dense.payloadMut(.f32), &[_]f32{ 1.0, 2.0, 3.0, 4.0, 4.0, 2.0 });
        try s.vm.setGlobal(try s.symbols.intern("FM"), Value.obj(&m_dense.header));
        s.heap.releaseHeader(&m_dense.header);
        const got_sm = try s.evalRender(acct.allocator(), "e:exp FM - |/ 'FM; p:e % +/ 'e; +/ 'p");
        defer acct.allocator().free(got_sm);
        try std.testing.expectEqualStrings("1.0 1.0", got_sm);

        // Check global math shadowing guard: redefining `exp` MUST bypass built-in fused exp!
        const got_shadow = try s.evalRender(acct.allocator(), "exp:{x+10.0}; +/exp xf");
        defer acct.allocator().free(got_shadow);
        // sum(xf) = 3.0, + 4*10.0 = 43.0
        try std.testing.expectEqualStrings("43.0", got_shadow);
    }
    try acct.expectZeroLeaks();
}

test "Stage 1 query kernels: O(N) top-k, wordwise bit NOT, masked sum/dot, parallel & hash group-by match oracle with zero leaks" {
    const AccountingAllocator = @import("accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 4, .gpu_mode = .off });
        defer s.destroy();

        // 1. Top-K edge cases: ties, NaN, -0.0, +0.0, +/-Inf, i32/i64/f64, negative k, k > #x
        const checks = [_][]const u8{
            "x:0n -0.0 0.0 1.5 9.5 9.5 -10.0 0w -0w 3.0 2.0 9.5 0n 1.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0 16.0 17.0 18.0 19.0 20.0 21.0 22.0 23.0 24.0 25.0 26.0 27.0 28.0 29.0; ((5#>x)~(>x)[!5]) & ((5#<x)~(<x)[!5]) & ((-3#>x)~(-3#(>x))) & ((0#>x)~(0#(>x)))",
            "xi:(!200)%7; ((10#>xi)~(>xi)[!10]) & ((10#<xi)~(<xi)[!10])",
            // Wordwise ~mask across 64-bit word boundary (130 bits)
            "b:(!130)>65; (~b)~(0=b)",
            // Masked sum & masked dot at 0%, sparse, 50%, 100% selectivity (both x[&m] and x@&m)
            "xf:1.5+!130; yf:2.0+!130; m0:(!130)<0; ms:(!130)<5; m50:(!130)<65; m1:(!130)<200; (0.0=+/xf[&m0]) & ((+/xf[&ms])=(+/xf@&ms)) & (1e-9>(((+/(xf[&m50])*yf[&m50])-(+/(xf@&m50)*yf@&m50))|(-((+/(xf[&m50])*yf[&m50])-(+/(xf@&m50)*yf@&m50))))) & (1e-9>(((+/(xf[&m1])*yf[&m1])-(+/xf*yf))|(-((+/(xf[&m1])*yf[&m1])-(+/xf*yf)))))",
            // High-cardinality / wide-span hash fallback for #'=k and +/'v@=k
            "kw:0 100000 50000 100000 0 0N 0N 50000; vw:1.0 2.5 3.0 4.5 5.0 6.0 7.0 8.0; dg:=kw; ((#'=kw)~(#'dg)) & ((+/'vw@=kw)~(+/'vw@dg)) & ((&/'vw@=kw)~(&/'vw@dg)) & ((|/'vw@=kw)~(|/'vw@dg))",
            // Skewed small-span (>4096 rows) 4-bank direct group-by preserving exact first-seen key order
            "ks:((5000#1),(5000#3),(5000#0),(5000#2)); vs:0.5+!20000; d:=ks; r1:+/'vs@=ks; r2:+/'vs@d; diff:(.r1)-(.r2); ((#'=ks)~(#'d)) & ((!r1)~(!r2)) & (1e-6>+/diff|-diff)",
        };
        for (checks) |expr| {
            const r = try s.eval(expr);
            defer s.heap.release(r);
            try std.testing.expect(r.isBool() and r.asBool());
        }
    }
    try acct.expectZeroLeaks();
}
