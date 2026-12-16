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
const parquet_writer_mod = @import("parquet_writer.zig");
const safetensors_mod = @import("safetensors.zig");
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

    pub fn formatResult(self: *Session, allocator: std.mem.Allocator, val: Value) KError![]u8 {
        if (self.vm.display_tables and table_mod.isTable(val))
            return @import("table_display.zig").format(allocator, &self.vm, val, self.vm.displaySize());
        return self.formatValue(allocator, val);
    }

    /// Legacy display hosts have one text field. Include emitted lines even
    /// when a trailing semicolon suppresses the final value.
    pub fn formatTranscript(self: *Session, allocator: std.mem.Allocator, result: ?Value) KError![]u8 {
        const lines = self.vm.trace_output.items;
        if (result) |v| {
            const text = try self.formatResult(allocator, v);
            if (lines.len == 0) return text;
            defer allocator.free(text);
            return std.mem.concat(allocator, u8, &.{ lines, text });
        }
        return allocator.dupe(u8, std.mem.trimEnd(u8, lines, "\n"));
    }

    fn registerCoreNatives(self: *Session) KError!void {
        try self.registerNative("show", nativeShow, null, 1);
        try self.registerNative("exp", nativeExp, null, 1);
        try self.registerNative("log", nativeLog, null, 1);
        try self.registerNative("sin", nativeSin, null, 1);
        try self.registerNative("cos", nativeCos, null, 1);
        try self.registerNative("tanh", nativeTanh, null, 1);
        self.vm.default_math_fns = .{
            @ptrCast(&nativeExp),
            @ptrCast(&nativeLog),
            @ptrCast(&nativeSin),
            @ptrCast(&nativeCos),
            @ptrCast(&nativeTanh),
        };
        try self.registerNative("matmul", nativeMatmul, null, 2);
        try self.registerNative("ema", nativeEma, null, 2);
        try self.registerNative("date", nativeCivilDate, null, 3);
        try self.registerNative("fromcsv", nativeFromCsv, null, 1);
        try self.registerNative("tocsv", nativeToCsv, null, 1);
        try self.registerNative("fromjson", nativeFromJson, null, 1);
        try self.registerNative("tojson", nativeToJson, null, 1);
        try self.registerNative("fromipc", nativeFromIpc, @ptrCast(self), 1);
        try self.registerNative("toipc", nativeToIpc, @ptrCast(self), 1);
        try self.registerNative("fromparquet", nativeFromParquet, @ptrCast(self), 1);
        try self.registerNative("toparquet", nativeToParquet, @ptrCast(self), 1);
        try self.registerNative("fromsafetensors", nativeFromSafetensors, @ptrCast(self), 1);
        try self.registerNative("lj", nativeLeftJoin, @ptrCast(self), 3);
        try self.registerNative("ij", nativeInnerJoin, @ptrCast(self), 3);
        try self.registerNative("aj", nativeAsofJoin, @ptrCast(self), 3);
        try self.registerNative("wj", nativeWindowJoin, @ptrCast(self), 4);
        try self.registerNative("wj1", nativeWindowJoin1, @ptrCast(self), 4);
        if (comptime builtin.os.tag != .freestanding) {
            try self.registerNative("read", nativeRead, null, 1);
            try self.registerNative("write", nativeWrite, null, 2);
            self.vm.projected_reduction = projectedReduction;
            try self.registerNative("readparquet", nativeReadParquet, @ptrCast(self), 1);
            try self.registerNative("pqmeta", nativePqMeta, @ptrCast(self), 1);
            try self.registerNative("readsafetensors", nativeReadSafetensors, @ptrCast(self), 1);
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
fn nativeShow(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1) return error.Arity;
    if (table_mod.isTable(args[0])) {
        const display = @import("table_display.zig");
        const text = try display.format(vm.allocator, vm, args[0], vm.displaySize());
        defer vm.allocator.free(text);
        try vm.trace_output.ensureUnusedCapacity(vm.allocator, text.len + 1);
        vm.trace_output.appendSliceAssumeCapacity(text);
        vm.trace_output.appendAssumeCapacity('\n');
    } else {
        try @import("render.zig").appendLine(vm.allocator, &vm.trace_output, vm.heap, vm.symbols, args[0]);
    }
    vm.flushTrace();
    return Value.nil();
}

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
                var str_bytes: std.ArrayListUnmanaged(u8) = .empty;
                defer str_bytes.deinit(alloc);
                const offs = try alloc.alloc(u32, nrows + 1);
                defer alloc.free(offs);
                offs[0] = 0;
                for (0..nrows) |r| {
                    const sp = all_cells.items[r * ncols + c];
                    const field = try unescapeCsvField(alloc, text[sp.start..sp.end], sp.quoted, &scratch);
                    try str_bytes.appendSlice(alloc, field);
                    if (str_bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                    offs[r + 1] = @intCast(str_bytes.items.len);
                }
                const sa = try heap.allocStringArray(nrows, str_bytes.items.len);
                if (nrows > 0) @memcpy(sa.offsets, offs);
                if (str_bytes.items.len > 0) @memcpy(sa.bytes, str_bytes.items);
                vslots[c] = Value.obj(&sa.header);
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
            const col_hdr = cols[c].asObj();
            if (col_hdr.kind == .string_array) {
                const sa: *const heap_mod.StringArray = @fieldParentPtr("header", col_hdr);
                try writeCsvField(alloc, &out, sa.sliceAt(r));
                continue;
            }
            const cell = try array_mod.getElement(heap, col_hdr, r);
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

fn nativeToParquet(ctx: ?*anyopaque, _: *Vm, args: []const Value) KError!Value {
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    return @call(.never_inline, parquet_writer_mod.encodeTable, .{ sess, args });
}

/// Extracts a list of column-name slices from a K symbol, symbol vector, string, or list of strings/symbols.
noinline fn extractColNames(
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

const ExtractedSymSpec = struct {
    spec: parquet_mod.SymSpec = .{},
    owned_slice: ?[]const []const u8 = null,
};

noinline fn extractSymSpec(
    alloc: std.mem.Allocator,
    vm: *Vm,
    v: Value,
    owned_bufs: *std.ArrayListUnmanaged([]u8),
) KError!ExtractedSymSpec {
    if (v.isNil()) return .{};
    // 2 requests symbol columns with companion null masks.
    if (v.isInt() and v.asInt() == 2) return .{ .spec = .{ .all = true, .null_masks = true } };
    if (v.isBool()) return .{ .spec = .{ .all = v.asBool() } };
    if (v.isSym() and std.mem.eql(u8, vm.symbols.nameOf(v.asSym()), "all")) {
        return .{ .spec = .{ .all = true } };
    }
    if (table_mod.isArray(v) and v.asObj().dtype == .val and array_mod.arrayLen(v.asObj()) == 0) {
        return .{};
    }
    const cols = try extractColNames(alloc, vm, v, owned_bufs);
    return .{ .spec = .{ .cols = cols }, .owned_slice = cols };
}

/// Pure-Zig zero-dep Apache Parquet reader:
/// - `fromparquet bytes` -> all columns
/// - `fromparquet[cols; bytes]` -> projected columns only (`cols` = symbol/syms/string/strings or `()` for all)
/// - `fromparquet[cols; bytes; preds]` -> projected columns + row-group pruning
/// - `fromparquet[cols; bytes; preds; sym_cols]` -> opt-in `.sym` interning for string columns (`1b`/`\`all` or col names). Mode 2 adds a packed <name>_is_null column per symbol column.
noinline fn extractRgFilter(alloc: std.mem.Allocator, heap: *Heap, arg: Value) KError!?[]usize {
    if (arg.isNil()) return null;
    if (arg.isInt()) {
        const iv = arg.asInt();
        if (iv < 0) return error.Domain;
        const out = try alloc.alloc(usize, 1);
        out[0] = @intCast(iv);
        return out;
    }
    if (!table_mod.isArray(arg)) return error.Type;
    const hdr = arg.asObj();
    const len = array_mod.arrayLen(hdr);
    if (hdr.dtype == .val and len == 0) return null; // `()` means all row groups
    if (!hdr.dtype.isSignedInt() or hdr.rank != 1) return error.Type;
    const out = try alloc.alloc(usize, len);
    errdefer alloc.free(out);
    for (0..len) |i| {
        const ev = try array_mod.getElement(heap, hdr, i);
        const iv = ev.asInt();
        if (iv < 0) return error.Domain;
        out[i] = @intCast(iv);
    }
    return out;
}

fn nativeFromParquet(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len == 1) {
        if (!table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
        const dense = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
        defer vm.heap.releaseHeader(&dense.header);
        return @call(.never_inline, parquet_mod.decodeParquet, .{ sess, dense.payloadConst(.u8), null, &.{}, parquet_mod.SymSpec{} });
    }
    if (args.len >= 2 and args.len <= 5) {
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

        const preds = if (args.len >= 3 and !(args[2].isNil() or (table_mod.isArray(args[2]) and args[2].asObj().dtype == .val and array_mod.arrayLen(args[2].asObj()) == 0)))
            try extractPredicates(vm.allocator, vm, args[2], &owned_bufs, &owned_vals)
        else
            try vm.allocator.alloc(parquet_mod.Predicate, 0);
        defer vm.allocator.free(preds);

        const sym_res: ExtractedSymSpec = if (args.len >= 4)
            try extractSymSpec(vm.allocator, vm, args[3], &owned_bufs)
        else
            .{};
        defer if (sym_res.owned_slice) |s| vm.allocator.free(s);

        const rgs_opt: ?[]usize = if (args.len == 5)
            try extractRgFilter(vm.allocator, vm.heap, args[4])
        else
            null;
        defer if (rgs_opt) |r| vm.allocator.free(r);

        const dense = try array_mod.ensureDense(vm.heap, @constCast(args[1].asObj()));
        defer vm.heap.releaseHeader(&dense.header);
        return @call(.never_inline, parquet_mod.decodeParquetWindow, .{ sess, dense.payloadConst(.u8), cols_opt, preds, sym_res.spec, rgs_opt });
    }
    return error.Arity;
}

fn projectedReduction(vm: *Vm, callee: Value, args: []const Value, op: compile_mod.ReductionOp, param: ?Value, threshold: ?Value) KError!?Value {
    if (comptime builtin.os.tag == .freestanding) return null;
    if (callee.tag() != .closure) return null;
    const c: *heap_mod.ClosureObj = @fieldParentPtr("header", callee.asHeapHeader());
    if (c.payload != .native or c.payload.native.fn_ptr != @as(*const anyopaque, @ptrCast(&nativeReadParquet))) return null;
    const mode: parquet_mod.ScanMode = switch (op) {
        .counts => .auto_counts,
        .sum => .auto_sum,
        .min, .max => .{ .extreme = op == .max },
        .stats, .selected_stats, .selected_scalar => .{ .fields = .{ .list = compile_mod.Fields.fromParam(param.?), .selected = op.selected(), .above = if (threshold) |v| v.asInt() else null } },
        .paired => .{ .paired = if (param.?.isInt()) @floatFromInt(param.?.asInt()) else param.?.asFloat() },
        else => .{ .predicate = .{ .op = op, .limit = if (param) |v| v.asInt() else 0 } },
    };
    return try parquetFileCall(c.payload.native.user_ctx, vm, args, mode);
}

/// Direct `pread` Apache Parquet file reader (single file, glob pattern, or list of file paths):
/// - `readparquet["path"]` / `readparquet["dir/*.parquet"]` / `readparquet[("a.pq";"b.pq")]` -> all columns
/// - `readparquet[path; cols]` -> projected columns only (`cols` = `()` for all)
/// - `readparquet[path; cols; preds]` -> projected columns + row-group statistics pruning before `pread`
/// - `readparquet[path; cols; preds; sym_cols]` -> opt-in `.sym` interning for string columns (`1b`/`\`all` or col names). Mode 2 adds a packed <name>_is_null column per symbol column.
/// - `readparquet[path; cols; preds; sym_cols; rgs]` -> global surviving row-group window (scalar int or int vector/range)
fn nativeReadParquet(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return parquetFileCall(ctx, vm, args, .table);
}

noinline fn parquetFileCall(ctx: ?*anyopaque, vm: *Vm, args: []const Value, mode: parquet_mod.ScanMode) KError!Value {
    if (comptime builtin.os.tag == .freestanding) return error.Unsupported;
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len == 0 or args.len > 5) return error.Arity;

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

    if (mode == .paired) return parquet_mod.scanFiles(sess, paths, cols_opt, &.{}, .{}, null, mode);
    if (mode != .table and (cols_opt == null or cols_opt.?.len != 1)) return error.Domain;
    const preds = if (args.len >= 3 and !(args[2].isNil() or (table_mod.isArray(args[2]) and args[2].asObj().dtype == .val and array_mod.arrayLen(args[2].asObj()) == 0)))
        try extractPredicates(vm.allocator, vm, args[2], &owned_bufs, &owned_vals)
    else
        try vm.allocator.alloc(parquet_mod.Predicate, 0);
    defer vm.allocator.free(preds);

    const sym_res: ExtractedSymSpec = if (args.len >= 4)
        try extractSymSpec(vm.allocator, vm, args[3], &owned_bufs)
    else
        .{};
    defer if (sym_res.owned_slice) |s| vm.allocator.free(s);

    const rgs_opt: ?[]usize = if (args.len == 5)
        try extractRgFilter(vm.allocator, vm.heap, args[args.len - 1])
    else
        null;
    defer if (rgs_opt) |r| vm.allocator.free(r);

    if (mode != .table) return parquet_mod.scanFiles(sess, paths, cols_opt, preds, sym_res.spec, rgs_opt, mode);
    return @call(.never_inline, parquet_mod.decodeParquetFiles, .{ sess, paths, cols_opt, preds, sym_res.spec, rgs_opt });
}

/// Vectorized, parallel-prefix, and per-group streaming Exponential Moving Average (`ema`):
/// - `ema[alpha; x]` (1D numeric vector): 2-pass parallel-prefix linear recurrence across `MorselPool`
///   with clean null (`0n`/`0N`) carry-forward and early underflow termination.
/// - `ema[alpha; M]` (2D `[S, T]` numeric matrix): runs `S` row EWMAs in parallel across `MorselPool`.
/// - `ema[alpha; g; x]` (3-arg partitioned streaming EWMA): computes per-group EWMA over interleaved
///   rows (e.g. `ema[0.05; t[`sym]; t[`px]]`) in one $O(N)$ pass with zero group materialization!
noinline fn nativeEma(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 2 and args.len != 3) return error.Arity;
    const alpha: f64 = if (args[0].isFloat())
        args[0].asFloat()
    else if (args[0].isInt() and args[0].asInt() != value_mod.int_null)
        @floatFromInt(args[0].asInt())
    else
        return error.Type;
    if (std.math.isNan(alpha) or !std.math.isFinite(alpha)) return error.Domain;

    if (args.len == 3) return evalPartitionedEma(vm, alpha, args[1], args[2]);

    const x_val = args[1];
    if (!table_mod.isArray(x_val)) return error.Type;
    const xh = x_val.asObj();
    if (!xh.dtype.isNumeric()) return error.Type;
    if (xh.rank > 2) return error.Rank;

    const use_f32 = (xh.dtype == .f32 or xh.dtype == .f16 or xh.dtype == .bf16);
    var s_buf: [1]usize = undefined;
    const dims = array_mod.arrayDims(xh, &s_buf);
    const total = array_mod.arrayLen(xh);
    const shape_opt: ?[]const usize = if (xh.rank == 2) dims else null;
    const out_dt: heap_mod.DType = if (use_f32) .f32 else .f64;
    const out = try vm.heap.allocDense(out_dt, total, shape_opt);
    errdefer vm.heap.releaseHeader(&out.header);
    if (total == 0) return Value.obj(&out.header);

    const xd = try array_mod.ensureDense(vm.heap, @constCast(xh));
    defer vm.heap.releaseHeader(&xd.header);
    xd.syncToHost();

    try runEmaDense(vm.pool, alpha, xd, out, use_f32, if (xh.rank == 2) dims[0] else 1, if (xh.rank == 2) dims[1] else total);
    return Value.obj(&out.header);
}

noinline fn readDenseElemAsF64(d: *const DenseHeader, idx: usize) f64 {
    return switch (d.header.dtype) {
        .bit => if (array_mod.bitGet(d.payloadConst(.bit), idx)) 1.0 else 0.0,
        .i8 => @floatFromInt(d.payloadConst(.i8)[idx]),
        .i16 => @floatFromInt(d.payloadConst(.i16)[idx]),
        .i32 => @floatFromInt(d.payloadConst(.i32)[idx]),
        .i64 => blk: {
            const v = d.payloadConst(.i64)[idx];
            break :blk if (v == value_mod.int_null) std.math.nan(f64) else @floatFromInt(v);
        },
        .f16 => @floatCast(d.payloadConst(.f16)[idx]),
        .bf16 => @floatCast(heap_mod.bf16ToF32(d.payloadConst(.bf16)[idx])),
        .f32 => @floatCast(d.payloadConst(.f32)[idx]),
        .f64 => d.payloadConst(.f64)[idx],
        else => unreachable,
    };
}

inline fn writeEmaOut(out_d: *DenseHeader, use_f32: bool, idx: usize, v: f64) void {
    if (use_f32) out_d.payloadMut(.f32)[idx] = @floatCast(v) else out_d.payloadMut(.f64)[idx] = v;
}

inline fn readEmaOut(out_d: *const DenseHeader, use_f32: bool, idx: usize) f64 {
    return if (use_f32) @as(f64, out_d.payloadConst(.f32)[idx]) else out_d.payloadConst(.f64)[idx];
}

noinline fn emaSerialRow(alpha: f64, src_d: *const DenseHeader, out_d: *DenseHeader, use_f32: bool, offset: usize, len: usize) void {
    const b: f64 = 1.0 - alpha;
    if (!use_f32 and src_d.header.dtype == .f64) {
        const src = src_d.payloadConst(.f64)[offset .. offset + len];
        const out = out_d.payloadMut(.f64)[offset .. offset + len];
        var acc: f64 = std.math.nan(f64);
        var started = false;
        for (src, out) |x, *o| {
            if (!std.math.isNan(x)) {
                acc = if (started) @mulAdd(f64, alpha, x, b * acc) else blk: {
                    started = true;
                    break :blk x;
                };
            }
            o.* = acc;
        }
        return;
    }
    if (use_f32 and src_d.header.dtype == .f32) {
        const src = src_d.payloadConst(.f32)[offset .. offset + len];
        const out = out_d.payloadMut(.f32)[offset .. offset + len];
        var acc: f64 = std.math.nan(f64);
        var started = false;
        for (src, out) |x32, *o| {
            const x: f64 = x32;
            if (!std.math.isNan(x)) {
                acc = if (started) @mulAdd(f64, alpha, x, b * acc) else blk: {
                    started = true;
                    break :blk x;
                };
            }
            o.* = @floatCast(acc);
        }
        return;
    }
    var acc: f64 = std.math.nan(f64);
    var started = false;
    for (0..len) |i| {
        const x = readDenseElemAsF64(src_d, offset + i);
        if (!std.math.isNan(x)) {
            acc = if (started) @mulAdd(f64, alpha, x, b * acc) else blk: {
                started = true;
                break :blk x;
            };
        }
        writeEmaOut(out_d, use_f32, offset + i, acc);
    }
}

noinline fn runEmaDense(
    pool: ?*MorselPool,
    alpha: f64,
    src_d: *const DenseHeader,
    out_d: *DenseHeader,
    use_f32: bool,
    rows: usize,
    cols: usize,
) KError!void {
    if (cols == 0 or rows == 0) return;
    if (rows >= 2) {
        if ((comptime morsel_mod.supported) and pool != null and rows * cols >= 65_536) {
            const Ctx = struct { alpha: f64, src_d: *const DenseHeader, out_d: *DenseHeader, use_f32: bool, cols: usize };
            const worker = struct {
                fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                    for (r.start..r.end) |row| emaSerialRow(c.alpha, c.src_d, c.out_d, c.use_f32, row * c.cols, c.cols);
                }
            }.run;
            _ = pool.?.run(rows, 1, 8, Ctx{ .alpha = alpha, .src_d = src_d, .out_d = out_d, .use_f32 = use_f32, .cols = cols }, worker);
            return;
        }
        for (0..rows) |row| emaSerialRow(alpha, src_d, out_d, use_f32, row * cols, cols);
        return;
    }

    // 1D parallel-prefix linear recurrence solver across MorselPool (`cols >= 262_144`, `0 < alpha < 1`)
    if ((comptime morsel_mod.supported) and pool != null and cols >= 262_144 and alpha > 0.0 and alpha < 1.0) {
        const p = pool.?;
        const num_chunks: usize = @min(@as(usize, 16), @max(@as(usize, 2), (p.bg_count + 1) * 2));
        const chunk_sz: usize = (cols + num_chunks - 1) / num_chunks;
        const actual_chunks: usize = (cols + chunk_sz - 1) / chunk_sz;

        const ChunkSummary = struct {
            first_idx: usize = std.math.maxInt(usize),
            first_x: f64 = 0.0,
            valid_count: usize = 0,
            end_u: f64 = 0.0,
            has_null: bool = false,
            in_have_prior: bool = false,
            in_carry: f64 = std.math.nan(f64),
        };
        var summaries: [16]ChunkSummary = @splat(.{});
        const b: f64 = 1.0 - alpha;

        const PassCtx = struct {
            alpha: f64,
            b: f64,
            src_d: *const DenseHeader,
            out_d: *DenseHeader,
            use_f32: bool,
            cols: usize,
            chunk_sz: usize,
            summaries: *[16]ChunkSummary,
        };
        const pctx = PassCtx{
            .alpha = alpha,
            .b = b,
            .src_d = src_d,
            .out_d = out_d,
            .use_f32 = use_f32,
            .cols = cols,
            .chunk_sz = chunk_sz,
            .summaries = &summaries,
        };

        const pass1 = struct {
            fn run(c: PassCtx, _: usize, r: morsel_mod.Range) void {
                for (r.start..r.end) |ci| {
                    const s = ci * c.chunk_sz;
                    const e = @min(s + c.chunk_sz, c.cols);
                    var sum = ChunkSummary{};
                    var u: f64 = 0.0;
                    if (!c.use_f32 and c.src_d.header.dtype == .f64) {
                        const src = c.src_d.payloadConst(.f64);
                        const dst = c.out_d.payloadMut(.f64);
                        for (s..e) |i| {
                            const x = src[i];
                            if (!std.math.isNan(x)) {
                                if (sum.valid_count == 0) {
                                    sum.first_idx = i;
                                    sum.first_x = x;
                                }
                                u = @mulAdd(f64, c.alpha, x, c.b * u);
                                sum.valid_count += 1;
                                dst[i] = u;
                            } else {
                                sum.has_null = true;
                                dst[i] = if (sum.valid_count == 0) std.math.nan(f64) else u;
                            }
                        }
                    } else if (c.use_f32 and c.src_d.header.dtype == .f32) {
                        const src = c.src_d.payloadConst(.f32);
                        const dst = c.out_d.payloadMut(.f32);
                        for (s..e) |i| {
                            const x: f64 = src[i];
                            if (!std.math.isNan(x)) {
                                if (sum.valid_count == 0) {
                                    sum.first_idx = i;
                                    sum.first_x = x;
                                }
                                u = @mulAdd(f64, c.alpha, x, c.b * u);
                                sum.valid_count += 1;
                                dst[i] = @floatCast(u);
                            } else {
                                sum.has_null = true;
                                dst[i] = if (sum.valid_count == 0) std.math.nan(f32) else @floatCast(u);
                            }
                        }
                    } else {
                        for (s..e) |i| {
                            const x = readDenseElemAsF64(c.src_d, i);
                            if (!std.math.isNan(x)) {
                                if (sum.valid_count == 0) {
                                    sum.first_idx = i;
                                    sum.first_x = x;
                                }
                                u = @mulAdd(f64, c.alpha, x, c.b * u);
                                sum.valid_count += 1;
                                writeEmaOut(c.out_d, c.use_f32, i, u);
                            } else {
                                sum.has_null = true;
                                writeEmaOut(c.out_d, c.use_f32, i, if (sum.valid_count == 0) std.math.nan(f64) else u);
                            }
                        }
                    }
                    sum.end_u = u;
                    c.summaries[ci] = sum;
                }
            }
        }.run;
        _ = p.run(actual_chunks, 1, 8, pctx, pass1);

        var have_prior = false;
        var carry: f64 = std.math.nan(f64);
        for (0..actual_chunks) |ci| {
            summaries[ci].in_have_prior = have_prior;
            summaries[ci].in_carry = carry;
            if (summaries[ci].valid_count > 0) {
                const base_c = if (have_prior) carry else summaries[ci].first_x;
                carry = summaries[ci].end_u + base_c * std.math.pow(f64, b, @floatFromInt(summaries[ci].valid_count));
                have_prior = true;
            }
        }

        const pass2 = struct {
            fn run(c: PassCtx, _: usize, r: morsel_mod.Range) void {
                for (r.start..r.end) |ci| {
                    const sum = c.summaries[ci];
                    if (!sum.in_have_prior and sum.valid_count == 0) continue;
                    const s = ci * c.chunk_sz;
                    const e = @min(s + c.chunk_sz, c.cols);
                    if (!sum.has_null) {
                        var c_val: f64 = if (sum.in_have_prior) sum.in_carry else sum.first_x;
                        var decay: f64 = 1.0;
                        for (s..e) |i| {
                            c_val *= c.b;
                            decay *= c.b;
                            const u_val = readEmaOut(c.out_d, c.use_f32, i);
                            writeEmaOut(c.out_d, c.use_f32, i, u_val + c_val);
                            if (decay <= 1e-17 and @abs(c_val) <= 1e-17 * @abs(u_val)) break;
                        }
                    } else {
                        if (sum.in_have_prior) {
                            const lead_end = @min(sum.first_idx, e);
                            for (s..lead_end) |i| writeEmaOut(c.out_d, c.use_f32, i, sum.in_carry);
                        }
                        if (sum.valid_count > 0) {
                            var c_val: f64 = if (sum.in_have_prior) sum.in_carry else sum.first_x;
                            for (sum.first_idx..e) |i| {
                                const x = readDenseElemAsF64(c.src_d, i);
                                if (!std.math.isNan(x)) c_val *= c.b;
                                writeEmaOut(c.out_d, c.use_f32, i, readEmaOut(c.out_d, c.use_f32, i) + c_val);
                            }
                        }
                    }
                }
            }
        }.run;
        _ = p.run(actual_chunks, 1, 8, pctx, pass2);
        return;
    }

    emaSerialRow(alpha, src_d, out_d, use_f32, 0, cols);
}

noinline fn evalPartitionedEma(vm: *Vm, alpha: f64, g_val: Value, x_val: Value) KError!Value {
    if (!table_mod.isArray(g_val) or !table_mod.isArray(x_val)) return error.Type;
    const gh = g_val.asObj();
    const xh = x_val.asObj();
    if (gh.rank != 1 or xh.rank != 1) return error.Rank;
    if (!xh.dtype.isNumeric()) return error.Type;
    const n = array_mod.arrayLen(xh);
    if (array_mod.arrayLen(gh) != n) return error.Length;

    const use_f32 = (xh.dtype == .f32 or xh.dtype == .f16 or xh.dtype == .bf16);
    const out_dt: heap_mod.DType = if (use_f32) .f32 else .f64;
    const out = try vm.heap.allocDense(out_dt, n, null);
    errdefer vm.heap.releaseHeader(&out.header);
    if (n == 0) return Value.obj(&out.header);

    var gd_owned: ?*DenseHeader = null;
    defer if (gd_owned) |d| vm.heap.releaseHeader(&d.header);
    const gh_eff: *const heap_mod.ObjHeader = if (gh.kind == .string_array) gh else blk: {
        const gd = try array_mod.ensureDense(vm.heap, @constCast(gh));
        gd_owned = gd;
        break :blk &gd.header;
    };
    const xd = try array_mod.ensureDense(vm.heap, @constCast(xh));
    defer vm.heap.releaseHeader(&xd.header);
    xd.syncToHost();

    try runPartitionedEma(vm.allocator, alpha, gh_eff, xd, out, use_f32, n);
    return Value.obj(&out.header);
}

noinline fn readGroupIntKey(gd: *const DenseHeader, i: usize) i64 {
    return switch (gd.header.dtype) {
        .i8 => gd.payloadConst(.i8)[i],
        .i16 => gd.payloadConst(.i16)[i],
        .i32 => gd.payloadConst(.i32)[i],
        .i64 => gd.payloadConst(.i64)[i],
        else => unreachable,
    };
}

noinline fn runPartitionedEma(
    alloc: std.mem.Allocator,
    alpha: f64,
    gh: *const heap_mod.ObjHeader,
    xd: *const DenseHeader,
    out_d: *DenseHeader,
    use_f32: bool,
    n: usize,
) KError!void {
    const b: f64 = 1.0 - alpha;

    if (gh.kind == .string_array) {
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", gh);
        const cap = std.math.ceilPowerOfTwo(usize, @max(@as(usize, 16), n * 2)) catch return error.OutOfMemory;
        const mask = cap - 1;
        const skeys = alloc.alloc([]const u8, cap) catch return error.OutOfMemory;
        defer alloc.free(skeys);
        const used = alloc.alloc(bool, cap) catch return error.OutOfMemory;
        defer alloc.free(used);
        @memset(used, false);
        const vals = alloc.alloc(f64, cap) catch return error.OutOfMemory;
        defer alloc.free(vals);
        for (0..n) |i| {
            const sbytes = sa.sliceAt(i);
            const h = std.hash.Wyhash.hash(0, sbytes);
            var idx = @as(usize, @truncate(h)) & mask;
            while (used[idx] and !std.mem.eql(u8, skeys[idx], sbytes)) idx = (idx + 1) & mask;
            if (!used[idx]) {
                used[idx] = true;
                skeys[idx] = sbytes;
                vals[idx] = std.math.nan(f64);
            }
            const x = readDenseElemAsF64(xd, i);
            if (!std.math.isNan(x)) vals[idx] = if (std.math.isNan(vals[idx])) x else @mulAdd(f64, alpha, x, b * vals[idx]);
            writeEmaOut(out_d, use_f32, i, vals[idx]);
        }
        return;
    }

    const gd: *const DenseHeader = @fieldParentPtr("header", gh);

    // Fast L2-resident direct array path for `.sym` and bounded-span integer group keys (`span <= 262_144`)
    if (gd.header.dtype == .sym) {
        const syms = gd.payloadConst(.sym);
        var max_id: u32 = 0;
        for (syms) |s| max_id = @max(max_id, s);
        if (max_id < 262_144) {
            const state = alloc.alloc(f64, @as(usize, max_id) + 1) catch return error.OutOfMemory;
            defer alloc.free(state);
            @memset(state, std.math.nan(f64));
            if (!use_f32 and xd.header.dtype == .f64) {
                const xs = xd.payloadConst(.f64);
                const dst = out_d.payloadMut(.f64);
                for (0..n) |i| {
                    const slot = &state[syms[i]];
                    const x = xs[i];
                    if (!std.math.isNan(x)) slot.* = if (std.math.isNan(slot.*)) x else @mulAdd(f64, alpha, x, b * slot.*);
                    dst[i] = slot.*;
                }
            } else {
                for (0..n) |i| {
                    const slot = &state[syms[i]];
                    const x = readDenseElemAsF64(xd, i);
                    if (!std.math.isNan(x)) slot.* = if (std.math.isNan(slot.*)) x else @mulAdd(f64, alpha, x, b * slot.*);
                    writeEmaOut(out_d, use_f32, i, slot.*);
                }
            }
            return;
        }
    } else if (gd.header.dtype.isSignedInt()) {
        var min_k: i64 = std.math.maxInt(i64);
        var max_k: i64 = std.math.minInt(i64);
        var any_valid = false;
        for (0..n) |i| {
            const k = readGroupIntKey(gd, i);
            if (gd.header.dtype == .i64 and k == value_mod.int_null) continue;
            any_valid = true;
            min_k = @min(min_k, k);
            max_k = @max(max_k, k);
        }
        if (!any_valid) {
            for (0..n) |i| writeEmaOut(out_d, use_f32, i, std.math.nan(f64));
            return;
        }
        const span_u128: u128 = @intCast(@as(i128, max_k) - @as(i128, min_k) + 1);
        if (span_u128 <= 262_144) {
            const span: usize = @intCast(span_u128);
            var null_state: f64 = std.math.nan(f64);
            const state = alloc.alloc(f64, span) catch return error.OutOfMemory;
            defer alloc.free(state);
            @memset(state, std.math.nan(f64));
            for (0..n) |i| {
                const k = readGroupIntKey(gd, i);
                const slot: *f64 = if (gd.header.dtype == .i64 and k == value_mod.int_null)
                    &null_state
                else
                    &state[@intCast(k - min_k)];
                const x = readDenseElemAsF64(xd, i);
                if (!std.math.isNan(x)) slot.* = if (std.math.isNan(slot.*)) x else @mulAdd(f64, alpha, x, b * slot.*);
                writeEmaOut(out_d, use_f32, i, slot.*);
            }
            return;
        }
    }

    if (gd.header.dtype == .sym or gd.header.dtype.isSignedInt()) {
        const cap = std.math.ceilPowerOfTwo(usize, @max(@as(usize, 16), n * 2)) catch return error.OutOfMemory;
        const mask = cap - 1;
        const keys = alloc.alloc(u64, cap) catch return error.OutOfMemory;
        defer alloc.free(keys);
        const used = alloc.alloc(bool, cap) catch return error.OutOfMemory;
        defer alloc.free(used);
        @memset(used, false);
        const vals = alloc.alloc(f64, cap) catch return error.OutOfMemory;
        defer alloc.free(vals);
        for (0..n) |i| {
            const key: u64 = if (gd.header.dtype == .sym) gd.payloadConst(.sym)[i] else @bitCast(readGroupIntKey(gd, i));
            var idx = @as(usize, @truncate((key *% 0x9e3779b97f4a7c15) >> 32)) & mask;
            while (used[idx] and keys[idx] != key) idx = (idx + 1) & mask;
            if (!used[idx]) {
                used[idx] = true;
                keys[idx] = key;
                vals[idx] = std.math.nan(f64);
            }
            const x = readDenseElemAsF64(xd, i);
            if (!std.math.isNan(x)) vals[idx] = if (std.math.isNan(vals[idx])) x else @mulAdd(f64, alpha, x, b * vals[idx]);
            writeEmaOut(out_d, use_f32, i, vals[idx]);
        }
        return;
    }

    if (gd.header.dtype == .val) {
        const cap = std.math.ceilPowerOfTwo(usize, @max(@as(usize, 16), n * 2)) catch return error.OutOfMemory;
        const mask = cap - 1;
        const skeys = alloc.alloc([]const u8, cap) catch return error.OutOfMemory;
        defer alloc.free(skeys);
        const used = alloc.alloc(bool, cap) catch return error.OutOfMemory;
        defer alloc.free(used);
        @memset(used, false);
        const vals = alloc.alloc(f64, cap) catch return error.OutOfMemory;
        defer alloc.free(vals);
        const gslots = gd.payloadConst(.val);
        for (gslots, 0..) |gv, i| {
            if (!table_mod.isArray(gv) or gv.asObj().dtype != .u8 or gv.asObj().kind != .dense_array) return error.Type;
            const sbytes = @as(*const DenseHeader, @fieldParentPtr("header", gv.asObj())).payloadConst(.u8);
            const h = std.hash.Wyhash.hash(0, sbytes);
            var idx = @as(usize, @truncate(h)) & mask;
            while (used[idx] and !std.mem.eql(u8, skeys[idx], sbytes)) idx = (idx + 1) & mask;
            if (!used[idx]) {
                used[idx] = true;
                skeys[idx] = sbytes;
                vals[idx] = std.math.nan(f64);
            }
            const x = readDenseElemAsF64(xd, i);
            if (!std.math.isNan(x)) vals[idx] = if (std.math.isNan(vals[idx])) x else @mulAdd(f64, alpha, x, b * vals[idx]);
            writeEmaOut(out_d, use_f32, i, vals[idx]);
        }
        return;
    }

    return error.Type;
}

/// Pure-Zig zero-dep HuggingFace `.safetensors` decoder:
/// - `fromsafetensors bytes` -> dict of all tensors
/// - `fromsafetensors[names; bytes]` -> dict of projected tensors only
fn nativeFromSafetensors(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len == 1) {
        if (!table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
        const dense = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
        defer vm.heap.releaseHeader(&dense.header);
        return safetensors_mod.decodeSafetensors(sess, dense.payloadConst(.u8), null);
    }
    if (args.len == 2) {
        if (!table_mod.isArray(args[1]) or args[1].asObj().dtype != .u8) return error.Type;
        var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (owned_bufs.items) |b| vm.allocator.free(b);
            owned_bufs.deinit(vm.allocator);
        }
        const names_opt: ?[]const []const u8 = if (args[0].isNil() or (table_mod.isArray(args[0]) and args[0].asObj().dtype == .val and array_mod.arrayLen(args[0].asObj()) == 0))
            null
        else
            try extractColNames(vm.allocator, vm, args[0], &owned_bufs);
        defer if (names_opt) |c| vm.allocator.free(c);

        const dense = try array_mod.ensureDense(vm.heap, @constCast(args[1].asObj()));
        defer vm.heap.releaseHeader(&dense.header);
        return safetensors_mod.decodeSafetensors(sess, dense.payloadConst(.u8), names_opt);
    }
    return error.Arity;
}

/// Header-only + parallel `pread` `.safetensors` file loader into 16 KB page-aligned `DenseHeader`s:
/// - `readsafetensors["model.safetensors"]` -> dict of all tensors
/// - `readsafetensors["model.safetensors"; names]` -> dict of projected tensors only
fn nativeReadSafetensors(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (comptime builtin.os.tag == .freestanding) return error.Unsupported;
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len < 1 or args.len > 2) return error.Arity;
    if (!table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;

    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| vm.allocator.free(b);
        owned_bufs.deinit(vm.allocator);
    }
    const names_opt: ?[]const []const u8 = if (args.len == 2 and !(args[1].isNil() or (table_mod.isArray(args[1]) and args[1].asObj().dtype == .val and array_mod.arrayLen(args[1].asObj()) == 0)))
        try extractColNames(vm.allocator, vm, args[1], &owned_bufs)
    else
        null;
    defer if (names_opt) |c| vm.allocator.free(c);

    const path_d = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
    defer vm.heap.releaseHeader(&path_d.header);
    return safetensors_mod.readSafetensorsFile(sess, path_d.payloadConst(.u8), names_opt);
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

test "uniform table and dict structural, pervasive, and adverb semantics leak zero bytes" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0 });
        defer s.destroy();

        const setup =
            "t:+`a`b!(1 2 3 4;10 20 30 40);" ++
            "t2:+`a`b!(5 6;50 60);" ++
            "t3:+`c`d!(100 200 300 400;1 2 3 4);" ++
            "d:`a`b`c!10 20 30;" ++
            "d2:`b`c`d!1 2 3;" ++
            "r:`a`b!9 90;";
        const init_out = try s.evalRender(acct.allocator(), setup);
        acct.allocator().free(init_out);

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            // Take / drop on tables & dicts
            .{ .expr = "2#t", .expected = "+`a`b!(1 2;10 20)" },
            .{ .expr = "-2#t", .expected = "+`a`b!(3 4;30 40)" },
            .{ .expr = "0#t", .expected = "+`a`b!(!0;!0)" },
            .{ .expr = "6#t", .expected = "+`a`b!(1 2 3 4 1 2;10 20 30 40 10 20)" },
            .{ .expr = "`b`a#t", .expected = "+`b`a!(10 20 30 40;1 2 3 4)" },
            .{ .expr = "(,`a)#t", .expected = "+(,`a)!,1 2 3 4" },
            .{ .expr = "2#d", .expected = "`a`b!10 20" },
            .{ .expr = "-2#d", .expected = "`b`c!20 30" },
            .{ .expr = "0#d", .expected = "(0#`)!!0" },
            .{ .expr = "5#d", .expected = "`a`b`c`a`b!10 20 30 10 20" },
            .{ .expr = "`a`c#d", .expected = "`a`c!10 30" },
            .{ .expr = "2_t", .expected = "+`a`b!(3 4;30 40)" },
            .{ .expr = "-2_t", .expected = "+`a`b!(1 2;10 20)" },
            .{ .expr = "t_1", .expected = "+`a`b!(1 3 4;10 30 40)" },
            .{ .expr = "`a_t", .expected = "+(,`b)!,10 20 30 40" },
            .{ .expr = "t_`a", .expected = "+(,`b)!,10 20 30 40" },
            .{ .expr = "1_d", .expected = "`b`c!20 30" },
            .{ .expr = "-1_d", .expected = "`a`b!10 20" },
            .{ .expr = "d_`b", .expected = "`a`c!10 30" },
            .{ .expr = "`b_d", .expected = "`a`c!10 30" },
            // Reverse, grade, concat, horizontal join, type
            .{ .expr = "|t", .expected = "+`a`b!(4 3 2 1;40 30 20 10)" },
            .{ .expr = "<t", .expected = "0 1 2 3" },
            .{ .expr = ">t", .expected = "3 2 1 0" },
            .{ .expr = "<+`k`v!(2 1 1 2;30 20 10 5)", .expected = "2 1 3 0" },
            .{ .expr = "t,r", .expected = "+`a`b!(1 2 3 4 9;10 20 30 40 90)" },
            .{ .expr = "t,'t3", .expected = "+`a`b`c`d!(1 2 3 4;10 20 30 40;100 200 300 400;1 2 3 4)" },
            .{ .expr = "@t", .expected = "`M" },
            // Adverbs on tables & dicts
            .{ .expr = "#'t", .expected = "2 2 2 2" },
            .{ .expr = "{(x`a)+x`b}'t", .expected = "11 22 33 44" },
            .{ .expr = "+/t", .expected = "`a`b!10 100" },
            .{ .expr = "+\\t", .expected = "+`a`b!(1 3 6 10;10 30 60 100)" },
            .{ .expr = "-':t", .expected = "+`a`b!(1 1 1 1;10 10 10 10)" },
            .{ .expr = "-':d", .expected = "`a`b`c!10 10 10" },
            // Pervasive unary & binary ops on tables & dicts
            .{ .expr = "-t", .expected = "+`a`b!(-1 -2 -3 -4;-10 -20 -30 -40)" },
            .{ .expr = "t+1", .expected = "+`a`b!(2 3 4 5;11 21 31 41)" },
            .{ .expr = "t+t", .expected = "+`a`b!(2 4 6 8;20 40 60 80)" },
            .{ .expr = "t=2", .expected = "+`a`b!(0100b;0000b)" },
            .{ .expr = "~t", .expected = "+`a`b!(0000b;0000b)" },
            .{ .expr = "^t", .expected = "+`a`b!(0000b;0000b)" },
            .{ .expr = "d+1", .expected = "`a`b`c!11 21 31" },
            .{ .expr = "d+d", .expected = "`a`b`c!20 40 60" },
            .{ .expr = "d+d2", .expected = "`a`b`c`d!10 21 32 3" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }
    }
    try acct.expectZeroLeaks();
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
            .{ .expr = "af:`f16$A; bf:`f16$B; +/af", .expected = "5.0 7.0 9.0" },
            .{ .expr = "+/+/af", .expected = "21.0" },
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

test "direct group counts narrow at signed boundaries and preserve bucket order" {
    const s = try Session.create(std.testing.allocator, .{ .max_workers = 4 });
    defer s.destroy();
    inline for (.{ 127, 128, 32767, 32768 }, .{ heap_mod.DType.i8, heap_mod.DType.i16, heap_mod.DType.i16, heap_mod.DType.i32 }) |count, dt| {
        const expr = std.fmt.comptimePrint("k:({d}#0),!40000;.(#'=k)", .{count - 1});
        const r = try s.eval(expr);
        defer s.heap.release(r);
        try std.testing.expectEqual(dt, r.asObj().dtype);
        const dense: *DenseHeader = @fieldParentPtr("header", r.asObj());
        const counts = dense.payloadConst(dt);
        try std.testing.expectEqual(40000, counts.len);
        try std.testing.expectEqual(count, counts[0]);
        for (counts[1..]) |x| try std.testing.expectEqual(1, x);
    }
    const unique = try s.eval("k:40000!7919*!40000;d:#'=k;((!d)~k)&((.d)~40000#1)");
    defer s.heap.release(unique);
    try std.testing.expect(unique.isBool() and unique.asBool());
    const ok = try s.eval("k:(8193#0),(!50000),41807#0;v:100000#1.0;d:=k;((#'=k)~(#'d))&((+/'v@=k)~(+/'v@d))");
    defer s.heap.release(ok);
    try std.testing.expect(ok.isBool() and ok.asBool());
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
            // Rehash twice, then revisit every group. Compare fused aggregates to actual buckets.
            "k:0.5+4096!!8192; v:!8192; d:=k; ((?k)~(!d)) & ((#'=k)~(#'d)) & ((+/'v@=k)~(+/'v@d)) & ((k?k)~(4096!!8192))",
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

test "contiguous 2D matrix flip pack and parallel/partitioned ema match exact K oracle with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 4, .gpu_mode = .off });
        defer s.destroy();

        // 1. Contiguous [N, D] rank-2 DenseHeader pack from `+(c1; c2; c3)` and `+.+tbl` -> direct BLAS matmul
        const m_val = try s.eval("t:+`f1`f2`f3!(1.0 2.0 3.0 4.0; 10.0 20.0 30.0 40.0; 0.5 1.5 2.5 3.5); +. +t");
        defer s.heap.release(m_val);
        try std.testing.expectEqual(heap_mod.HeapKind.dense_array, m_val.asObj().kind);
        try std.testing.expectEqual(@as(u8, 2), m_val.asObj().rank);
        try std.testing.expectEqual(heap_mod.DType.f64, m_val.asObj().dtype);

        const mm_got = try s.evalRender(acct.allocator(), "X:+. +t; W:+(1.0 0.1 2.0; 0.0 1.0 -1.0); +/+/matmul[X;W]");
        defer acct.allocator().free(mm_got);
        // X row sums with W cols: col0 = 1*f1 + 0.1*f2 + 2*f3 = (1+1+1)+(2+2+3)+(3+3+5)+(4+4+7) = 3+7+11+15 = 36
        // col1 = 0*f1 + 1*f2 - 1*f3 = (10-0.5)+(20-1.5)+(30-2.5)+(40-3.5) = 9.5+18.5+27.5+36.5 = 92 => total = 128.0
        try std.testing.expectEqualStrings("128.0", mm_got);

        // Mixed int + float flip promotes cleanly to rank-2 f64
        const mix_val = try s.eval("+(1 2 3; 0.5 1.5 2.5)");
        defer s.heap.release(mix_val);
        try std.testing.expectEqual(@as(u8, 2), mix_val.asObj().rank);
        try std.testing.expectEqual(heap_mod.DType.f64, mix_val.asObj().dtype);

        // 2. 1D `ema` with leading & interior nulls + curried `ema[0.25]` + 2D `[S, T]` + 3-arg partitioned `ema`
        const ema_checks = [_][]const u8{
            "e:ema[0.25; 0n 10.0 20.0 0n 30.0]; (^e[0]) & (e[1]=10.0) & (e[2]=12.5) & (e[3]=12.5) & (e[4]=16.875)",
            // 1D exact match against K scan `\`
            "x:1.0 + 7!!50; (1e-12 > |/ (ema[0.2;x] - {(y*0.2)+x*0.8}\\x) | -((ema[0.2;x] - {(y*0.2)+x*0.8}\\x)))",
            // 2D matrix `ema` and curried `ema[0.2]'M` match row-by-row
            "M:2 8 # 1.0 + !16; e2:ema[0.25;M]; ec:ema[0.25]'M; 1e-12 > |/+/ (e2 - ec) | -(e2 - ec)",
            // 3-arg partitioned per-symbol `ema[0.5; sym; px]` over interleaved ticks
            "g:`a`b`a`b`a; p:10.0 100.0 20.0 200.0 0n; ep:ema[0.5;g;p]; ep ~ 10.0 100.0 15.0 150.0 15.0",
            // 3-arg partitioned per-string `ema`
            "gs:(\"aa\";\"bb\";\"aa\";\"bb\"); ps:10.0 100.0 20.0 200.0; ema[0.5;gs;ps] ~ 10.0 100.0 15.0 150.0",
        };
        for (ema_checks) |expr| {
            const r = try s.eval(expr);
            defer s.heap.release(r);
            try std.testing.expect(r.isBool() and r.asBool());
        }

        // 3. Large 300,000-element parallel-prefix 1D `ema` (with interior nulls across chunk boundaries) vs serial `Session`
        const s_ser = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 0, .gpu_mode = .off });
        defer s_ser.destroy();
        const big_expr = "x:`f$1 + 19!!300000; x[0 1 100000 100001 250000]:0n; e:ema[0.05;x]; (2=+/^e) * +/0.0^e";
        const par_v = try s.eval(big_expr);
        defer s.heap.release(par_v);
        const ser_v = try s_ser.eval(big_expr);
        defer s_ser.heap.release(ser_v);
        try std.testing.expectApproxEqRel(ser_v.asFloat(), par_v.asFloat(), 1e-12);
    }
    try acct.expectZeroLeaks();
}

test "integer fusion fallback reuses dead buffers and preserves repeated inputs" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .gpu_mode = .off });
    defer s.destroy();
    s.heap.release(try s.eval("x:100000 100001 100002 100003"));

    const cases = [_]struct { expr: []const u8, expected: []const u8, max_allocs: usize }{
        .{ .expr = "((x+10)*2)-5+x", .expected = "100015 100016 100017 100018", .max_allocs = 2 },
        .{ .expr = "((x@0 1 2 3)+10)*2", .expected = "200020 200022 200024 200026", .max_allocs = 1 },
    };
    for (cases) |c| {
        const code = try compile_mod.compileSource(std.testing.allocator, &s.heap, &s.symbols, c.expr);
        defer code.release(&s.heap);
        try std.testing.expectEqual(1, code.fused_plans.len);
        const before = acct.stats.alloc_count;
        const result = try s.vm.runCode(code, &.{}, &.{});
        defer s.heap.release(result);
        try std.testing.expect(acct.stats.alloc_count - before <= c.max_allocs);
        const text = try s.formatValue(std.testing.allocator, result);
        defer std.testing.allocator.free(text);
        try std.testing.expectEqualStrings(c.expected, text);
    }
    const original = try s.evalRender(std.testing.allocator, "x");
    defer std.testing.allocator.free(original);
    try std.testing.expectEqualStrings("100000 100001 100002 100003", original);
}

fn analyticsOom(allocator: std.mem.Allocator, expr: []const u8) !void {
    const s = try Session.create(allocator, .{});
    defer s.destroy();
    const out = try s.eval(expr);
    defer s.heap.release(out);
    try std.testing.expect(table_mod.isTable(out));
}

test "allocation failure cleanup for join overlays, grouped aggregates and IPC round trips" {
    const cases = [_][]const u8{
        "l:+`k`v!(100000 100001 100002;200000 200001 200002);r:+`k`v`w!(100001 100002;300000 300001;2 3);lj[`k;l;r]",
        "l:+`k`v!(1.0 2.0 3.0;|!3);r:+`k`w!(2.0 1.0 2.0;!3);lj[`k;l;r]",
        "t:+`k`v!(1 2 1 3;3 4 3 5);g:=t;h:t?t;!g",
        "x:!16;k:+`a`b`c!(2!x;3!x;5!x);v:x+100000;s:+/'v@=k;!s",
        "x:1.0+!4;k:+`a`b!(1 1 2 2;3 3 4 4);a:#'=k;b:+/'x@=k;c:|/'x@=k;!c",
        "t:+`k`v!(1 2 1 3;3 4 3 5);g:=t;v:1.0+!4;n:#?t;!((#?)'v@g)",
        "t:+`k`v!(1 2 1 3;3 4 3 5);g:=t;x:1.0+!4;m:x>2;a:#'g;b:+/'m@g;!+/'x@g",
        "t:+`k`v!(`a`b`a;1.0 0n 3.0);fromipc toipc t",
    };
    for (cases) |expr| try std.testing.checkAllAllocationFailures(std.testing.allocator, analyticsOom, .{expr});
}

test "optimized opcodes agree with materialized intermediates at mask and SIMD boundaries" {
    const alloc = std.testing.allocator;
    const cases = [_]struct { op: compile_mod.Opcode, fast: []const u8, reference: []const u8 }{
        .{ .op = .fast_fused, .fast = "(x+2)*x", .reference = "z*x" },
        .{ .op = .fast_topk_asc, .fast = "3#<k", .reference = "3#d" },
        .{ .op = .fast_classify, .fast = "(?k)?k", .reference = "keys:?k;keys?k" },
        .{ .op = .fast_classify, .fast = "(?t)?t", .reference = "keys:?t;keys?t" },
        .{ .op = .fast_group_sum, .fast = "+/'x@=k", .reference = "+/'x@g" },
        .{ .op = .fast_cardinality, .fast = "#?k", .reference = "tmp:?k;#tmp" },
        .{ .op = .fast_index_distinct, .fast = "(#?)'x@g", .reference = "tmp:x@g;{u:?x;#u}'tmp" },
        .{ .op = .fast_index_sum, .fast = "+/'x@g", .reference = "tmp:x@g;+/'tmp" },
        .{ .op = .fast_index_sum, .fast = "+/'m@g", .reference = "tmp:m@g;+/'tmp" },
        .{ .op = .fast_index_min, .fast = "&/'x@g", .reference = "tmp:x@g;&/'tmp" },
        .{ .op = .fast_index_max, .fast = "|/'x@g", .reference = "tmp:x@g;|/'tmp" },
        .{ .op = .fast_where_index, .fast = "y[&m]", .reference = "y[i]" },
        .{ .op = .fast_masked_sum, .fast = "+/x[&m]", .reference = "+/x[i]" },
        .{ .op = .fast_masked_dot, .fast = "+/x[&m]*y[&m]", .reference = "+/p" },
        .{ .op = .fast_where_project, .fast = "t[&m][`v]", .reference = "u[`v]" },
        .{ .op = .fast_where_project_sum, .fast = "+/t[&m][`v]", .reference = "+/u[`v]" },
    };
    for ([_]usize{ 7, 31, 32, 63, 64, 65, 255, 256, 257 }) |n| {
        const s = try Session.create(alloc, .{});
        defer s.destroy();
        var buf: [256]u8 = undefined;
        s.heap.release(try s.eval(try std.fmt.bufPrint(&buf, "n:{d};x:1.0+!n;y:|x;k:5!!n;t:+`k`v!(k;x);g:=k;d:<k;z:x+2;a:((`n;#;`v);(`s;+/;`v))", .{n})));
        for ([_][]const u8{ "k<0", "k<2", "k<5" }) |mask| {
            s.heap.release(try s.eval(try std.fmt.bufPrint(&buf, "m:{s};i:&m;u:t[i];p:x[i]*y[i]", .{mask})));
            for (cases) |c| {
                if (@import("builtin").mode == .small and (c.op == .fast_cardinality or std.mem.startsWith(u8, @tagName(c.op), "fast_index_"))) continue;
                const code = try compile_mod.compileSource(alloc, &s.heap, &s.symbols, c.fast);
                defer code.release(&s.heap);
                for (code.instructions.items(.inst)) |inst| {
                    if (inst.op == c.op) break;
                } else return error.MissingFastOpcode;
                const actual = try s.vm.runCode(code, &.{}, &.{});
                defer s.heap.release(actual);
                const expected = try s.eval(c.reference);
                defer s.heap.release(expected);
                const same = try verbs_mod.evalDyad(&s.vm, .tilde, actual, expected);
                if (!same.isBool() or !same.asBool()) {
                    std.debug.print("Mismatch {s} vs {s}, n={d}, mask={s}\n", .{ c.fast, c.reference, n, mask });
                    return error.FastPathMismatch;
                }
            }
        }
    }
}

fn evalRenderOom(allocator: std.mem.Allocator, source: []const u8) !void {
    const s = try Session.create(allocator, .{});
    defer s.destroy();
    const text = try s.evalRender(allocator, source);
    defer allocator.free(text);
}

test "trace rendering cleans up partial output on allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, evalRenderOom, .{@as([]const u8, "+/ \\!100")});
}

test "random sampling releases shuffle storage and gathered results on allocation failure" {
    for ([_][]const u8{ "-5?10", "-5?1000000000", "-3?\"abc\"", "3?10 20 30", "?5" }) |source|
        try std.testing.checkAllAllocationFailures(std.testing.allocator, evalRenderOom, .{source});
}

test "empty prototypes survive shape transforms and partial allocation failures" {
    const alloc = std.testing.allocator;
    for ([_][]const u8{
        "0 3#(1;2 3)", "2 0#(1;2 3)", "2 3#(0 3#!0)", "*/0#,2 3", "=!0", "0 3#`a`b", "101b", "101B", "0x4142",
    }) |source| try std.testing.checkAllAllocationFailures(alloc, evalRenderOom, .{source});
}

test "zero extents preserve rank, dtype family and dimensions across views and scans" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{ "!0", "0.0" }) |source| {
        for ([_]usize{ 0, 1, 3, 17 }) |n| {
            var buf: [96]u8 = undefined;
            s.heap.release(try s.eval(try std.fmt.bufPrint(&buf, "a:0 {d}#{s}", .{ n, source })));
            for ([_][]const u8{ "a", "++a", "||a", "0#a", "a[!0]", "+\\a", "1+\\a", "a+1" }) |expr| {
                const v = try s.eval(expr);
                defer s.heap.release(v);
                var scratch: [1]usize = undefined;
                const h = v.asObj();
                try std.testing.expectEqualSlices(usize, &.{ 0, n }, array_mod.arrayDims(h, &scratch));
                try std.testing.expect(if (source[0] == '!') h.dtype.isSignedInt() else h.dtype.isFloat());
            }
        }
    }
}

test "language overloads release intermediate values on allocation failure" {
    for ([_][]const u8{
        "<`z`a`a",               "0^(0N;0 0N)",        "0^2 2#0N 1 2 3", "{x>1}#`a`b`c!1 2 3",
        "(,`b)_ `a`b!2 3#!6",    "(9 8!0 1),'8 9!3 4", "(1+2*)3",        "2':(1;2;`a)",
        "1 2 3'0 3 4",           "sin!5",              "+55",            "(,5)#!3",
        "4 0N#!10",              "5!1.5 -2.5",         "3{+/x}':!5",     "(2<+/)3 3",
        ",//(,1;,,2)",           ",':!3",              ":':!3",          ".[(1 2;3 4 5);(;0);+;10]",
        "b:1 2 3;{b[1]::4}[];b", "(0N;1.0)",           "!!0",            "1_(`a;\"b\";\"c\")",
        "\"ABC\"?65 67",
    }) |source| try std.testing.checkAllAllocationFailures(std.testing.allocator, evalRenderOom, .{source});
}

test "null take preserves collections and enlists atoms before chunking" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    for ([_]struct { []const u8, []const u8 }{
        .{ "0N#\"abc\"", "\"abc\"" },
        .{ "0N#5", ",5" },
        .{ "2 0N#9", "(!0\n ,9)" },
        .{ "0N 2#8", ",,8" },
    }) |case| {
        const got = try s.evalRender(alloc, case[0]);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(case[1], got);
        try std.testing.checkAllAllocationFailures(alloc, evalRenderOom, .{case[0]});
    }
}

test "typed empty results remain usable after grouping, indexing, take and concatenation" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "(!0)!\\:2", "!0" },
        .{ "*()", "\"\"" },
        .{ "(1 2;3)@4", "0N 0N" },
        .{ "*/0 3#`a`b", "```" },
        .{ "(0 3#!0)@0", "0N 0N 0N" },
        .{ "(0 2#`a`b)@1", "``" },
        .{ "0 3#(1;2 3)", "0#,(0N;0N 0N;0N)" },
        .{ "0 0 2#1", "0#,0#,0N 0N" },
        .{ "0 0#\"ab\"", "()" },
        .{ "(0#,1 2)~0#,1 2 3", "0b" },
        .{ "(0#,1 2),,3 4", ",3 4" },
        .{ "7+0#,2 3", "0#,0N 0N" },
        .{ "*/0 3#0.", "1.0 1.0 1.0" },
        .{ "t:+`a`b!(1 2;3. 4.);t[!0]", "+`a`b!(!0;0#0n)" },
        .{ "0#t", "+`a`b!(!0;0#0n)" },
        .{ "=0#`", "(0#`)!0#,!0" },
        .{ "(0N 2)+1", "0N 3" },
        .{ "(0N 2)+1.", "0n 3.0" },
        .{ "(0N 2)*2", "0N 4" },
        .{ "0N+1.", "0n" },
        .{ "1%0N", "0n" },
        .{ "(0N 2)+0N", "0N 0N" },
        .{ "(0N 1)%2", "0n 0.5" },
        .{ "(|0N 2 3)+3 4 5", "6 6 0N" },
        .{ "(2 2#0N 1 2 3)+1 2", "(0N 2\n 4 5)" },
        .{ "+/0N 1", "0N" },
        .{ "+\\1 0N 3", "1 0N 0N" },
    };
    for (cases) |c| {
        const text = try s.evalRender(alloc, c[0]);
        defer alloc.free(text);
        try std.testing.expectEqualStrings(c[1], text);
    }
}

test "range endpoints containing integer null agree with dense arithmetic" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    const setup = try s.eval("x:(-9223372036854775807)-!2;y:-0W 0N");
    s.heap.release(setup);
    for ([_][]const u8{
        "(+/x)~+/y",
        "(+\\x)~+\\y",
        "(1+x)~1+y",
        "(x+!2)~y+!2",
        "(2+|x)~2+|y",
        "((|x)?y)~(|y)?y",
    }) |expr| {
        const rendered = try s.evalRender(alloc, expr);
        defer alloc.free(rendered);
        try std.testing.expectEqualStrings("1b", rendered);
    }
}

fn nestedClosureOom(allocator: std.mem.Allocator) !void {
    const s = try Session.create(allocator, .{});
    defer s.destroy();
    const closure = try s.eval("make:{[a]{x+a}};make 10");
    defer s.heap.release(closure);
    const result = try s.vm.callValue(closure, &.{Value.inlineInt(5)});
    defer s.heap.release(result);
    try std.testing.expectEqual(15, result.asInt());
}

test "escaped closures keep their code until the last owner releases it" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, nestedClosureOom, .{});
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    const s = try Session.create(acct.allocator(), .{});
    defer s.destroy();
    s.heap.release(try s.eval("make:{[a]{x+a}};f:make 10;g:make 20;make:0"));
    const redefine = "g:{x+1};g 41";
    s.heap.release(try s.eval(redefine));
    const live = acct.stats.live_bytes;
    for (0..64) |_| s.heap.release(try s.eval(redefine));
    try std.testing.expectEqual(live, acct.stats.live_bytes);
    // A definition can escape even if a later instruction fails.
    if (s.eval("h:{x+3};1 2+1 2 3")) |v| {
        s.heap.release(v);
        return error.ExpectedFailure;
    } else |err| try std.testing.expectEqual(error.Length, err);
    const result = try s.eval("f[h 2]");
    defer s.heap.release(result);
    try std.testing.expectEqual(15, result.asInt());
}

test "error coordinates survive nested closures and reset with the next input" {
    if (!@import("ast.zig").locations) {
        const bare = try Session.create(std.testing.allocator, .{});
        defer bare.destroy();
        try std.testing.expectError(error.Parse, bare.eval("  (1"));
        try std.testing.expectError(error.Name, bare.eval("f:{x+missing};f 2"));
        try std.testing.expectEqual(null, bare.vm.errorLocation());
        return;
    }
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    try std.testing.expectError(error.Parse, s.eval("  (1"));
    try std.testing.expectEqual(5, s.vm.location.?.column);
    try std.testing.expectError(error.Length, s.eval("x:42\n1 2+3 4 5"));
    try std.testing.expectEqual(2, s.vm.location.?.line);
    try std.testing.expectEqual(4, s.vm.location.?.column);
    const src = try std.testing.allocator.dupe(u8, "a:{x}\nf:{[x]{[y]x+y+missing}};g:f 1;");
    defer std.testing.allocator.free(src);
    s.heap.release(try s.eval(src));
    @memset(src, 0);
    try std.testing.expectError(error.Name, s.eval("g 2"));
    try std.testing.expectEqual(2, s.vm.location.?.line);
    try std.testing.expectEqual(15, s.vm.location.?.column);
    s.heap.release(try s.eval("42"));
    try std.testing.expect(s.vm.location == null);
}

test "reverse dot agrees with materialized products at vector boundaries" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    for ([_]usize{ 1, 7, 8, 15, 16, 17, 31, 32, 33, 255, 256, 257, 513 }) |n| {
        for ([_][]const u8{ "", "e" }) |suffix| {
            var buf: [128]u8 = undefined;
            const expr = try std.fmt.bufPrint(&buf, "x:0.5{s}+!{d};y:1.5{s}+!{d};p:x*|y;(+/x*|y)~+/p", .{ suffix, n, suffix, n });
            const rendered = try s.evalRender(alloc, expr);
            defer alloc.free(rendered);
            try std.testing.expectEqualStrings("1b", rendered);
        }
    }
}

test "distinct preserves first occurrences and does not mutate shared input" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, evalRenderOom, .{@as([]const u8, "#?0.01*1025!!5000")});
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "x:0.5+!5000;y:?x;y:y+1;x~0.5+!5000",
        "x:0.5+!5000;(?((5000#0.5),x))~x",
        "x:0.5+!5000;(?x,0.5)~x",
        "x:0.5+!5000;(?|x)~|x",
        "x:0.5+!5000;(?x,x)~x",
        "x:0.01*64!!10000;(?x)~0.01*!64",
        "x:0.01*1023!!10000;(?x)~0.01*!1023",
        "x:0.01*1025!!10000;(?x)~0.01*!1025",
        "x:0.01*!1535;(?((5000#0.0),x,x))~x",
    }) |source| {
        const result = try s.evalRender(std.testing.allocator, source);
        defer std.testing.allocator.free(result);
        try std.testing.expectEqualStrings("1b", result);
    }
}

test "global names across the u16 symbol boundary survive separate evaluations" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s = try Session.create(arena.allocator(), .{ .gpu_mode = .off });
    defer s.destroy();

    // Reserve real data symbols up to the last direct global operand.
    var buf: [16]u8 = undefined;
    while (s.symbols.names.items.len < std.math.maxInt(u16)) {
        const name = try std.fmt.bufPrint(&buf, "data{d}", .{s.symbols.names.items.len});
        _ = try s.symbols.intern(name);
    }
    try std.testing.expectEqual(65535, try s.symbols.intern("boundary"));
    try std.testing.expectEqual(65536, try s.symbols.intern("fresh"));
    s.heap.release(try s.eval("boundary:9;fresh:1 2 3;reader:{fresh[x]+boundary}"));
    s.heap.release(try s.eval("fresh[1]:30;fresh+:1"));
    const got = try s.eval("reader 1");
    defer s.heap.release(got);
    try std.testing.expectEqual(40, got.asInt());
    try std.testing.expectError(error.Name, s.eval("neverdefined"));
}

test "all-true table masks share the input and partial masks still gather" {
    const s = try Session.create(std.testing.allocator, .{ .gpu_mode = .off });
    defer s.destroy();
    const t = try s.eval("t:+`a`b!(!65;!65);t");
    defer s.heap.release(t);
    const same = try s.eval("m:65>!65;u:t[&m];u");
    defer s.heap.release(same);
    try std.testing.expect(t.asObj() == same.asObj());
    const partial = try s.eval("m:64>!65;#t[&m]");
    defer s.heap.release(partial);
    try std.testing.expectEqual(64, partial.asInt());
    try std.testing.expectError(error.Index, s.eval("m:66>!66;t[&m]"));
}

test "symbol equality packs exact masks in both directions across word boundaries" {
    const s = try Session.create(std.testing.allocator, .{ .gpu_mode = .off });
    defer s.destroy();
    for ([_]usize{ 1, 15, 16, 63, 64, 65, 127, 128, 129 }) |n| {
        var buf: [128]u8 = undefined;
        s.heap.release(try s.eval(try std.fmt.bufPrint(&buf, "v:{d}#`a``b", .{n})));
        const cases = [_]struct { expr: []const u8, residue: usize, reverse: bool = false }{
            .{ .expr = "v=`a", .residue = 0 },
            .{ .expr = "`a=v", .residue = 0 },
            .{ .expr = "v=`", .residue = 1 },
            .{ .expr = "`=v", .residue = 1 },
            .{ .expr = "v=`absent", .residue = 3 },
            .{ .expr = "(|v)=`a", .residue = 0, .reverse = true },
        };
        for (cases) |case| {
            const result = try s.eval(case.expr);
            defer s.heap.release(result);
            const words = array_mod.contiguousSlice(.bit, result.asObj()).?;
            for (words, 0..) |word, wi| {
                var expected: u64 = 0;
                for (wi * 64..@min(wi * 64 + 64, n)) |i| {
                    const index = if (case.reverse) n - 1 - i else i;
                    if (index % 3 == case.residue) expected |= @as(u64, 1) << @intCast(i % 64);
                }
                try std.testing.expectEqual(expected, word);
            }
        }
    }
}

test "distinct counts match explicit unique across key layouts and masks" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "v:!0;0~#?v",
        "v:0n 0n 0.0 -0.0 3.14;3~#?v",
        "v:0N 0N 1 2 1;3~#?v",
        "v:`a`c`a`b;f:#?;(f v)~3",
        "v:65#1b;1~#?v",
        "v:(64#1b),0b;10b~?v",
        "v:(64#0b),1b;01b~?v",
        "v:0#1b;()~?v",
        "v:101b;g:=0 1 1;((#?)'v@g)~0 1!1 2",
        "v:1,0 1;u:?v;(#u)~#?v",
        "v:(1 2;3 4;1 2);2~#?v",
        "v:3 2#1 2 3 4 1 2;2~#?v",
        "v:5000#1234567;1~#?v",
        "v:(5000#1234567),!100000;100001~#?v",
        "x:!200000;t:+`a`b!((100000!x)-50000;0*x);100000~#?t",
        "((?t)?t)~100000!x",
        "x:!100000;t:+`a`b!((257!x)-128;(263!x)-131);67591~#?t",
        "((?t)?t)~67591!x",
        "q:+`a`b!(0 2147483647 0 1;0 2 0 1);3~#?q",
        "g:=0 1 0 1 1;v:`a`a`a`b`b;(.((#?)'v@g))~1 2",
        "v:1.0 0n 1.0 0n 1.0;tmp:v@g;((#?)'v@g)~{u:?x;#u}'tmp",
        "v:1.0 2.0;tmp:v@g;((#?)'v@g)~{u:?x;#u}'tmp",
        "v:1 2 2 3 2;m:00000b;p:&m;g:=0 1 0 1 1@p;y:v[p];0~#(#?)'y@g",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        if (!val.isBool() or !val.asBool()) {
            std.debug.print("failed {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
}

test "compact group probes resolve fingerprint collisions and grow without reordering" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        // Both i32 keys hash to 0xb02db807 in the low word of hashU64.
        "k:+(,`key)!,791553839 521886439 791553839;((?k)?k)~0 1 0",
        "v:1 2 3;(.+/'v@=k)~4 2",
        "i:!524300;k:+(,`key)!,((1009*i),0 1009);d:(?k)?k;((524300#d)~i)&((-2#d)~0 1)",
        "k:+(,`key)!,1 2 1 2;v:127 -128 127 -128;(.+/'v@=k)~254 -256",
        "v:32767 -32768 32767 -32768;(.+/'v@=k)~65534 -65536",
    }) |expr| {
        const result = try s.eval(expr);
        defer s.heap.release(result);
        try std.testing.expect(result.isBool() and result.asBool());
    }
}

test "grouped flag sums preserve empty matches and ignore bits past the slice" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_]usize{ 1, 63, 64, 65, 127, 129, 1025 }) |n| {
        var buf: [256]u8 = undefined;
        const expr = try std.fmt.bufPrint(&buf, "i:!{d};k:+`a`b!(3!i;7!i);g:=k;m:0=3!i;v:{d}#2048#1b;z:i<0", .{ n, n });
        s.heap.release(try s.eval(expr));
        for ([_][]const u8{ "(+/'m@=k)~(+/'m@g)", "(+/'v@=k)~(#'g)", "(+/'z@=k)~(+/'z@g)" }) |check| {
            const result = try s.eval(check);
            defer s.heap.release(result);
            try std.testing.expect(result.isBool() and result.asBool());
        }
    }
}

test "gb is available as an ordinary variable" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    try std.testing.expectError(error.Name, s.eval("gb"));
    s.heap.release(try s.eval("gb:42;gb"));
}

test "numeric classification preserves first occurrences across grids and fallback" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "a:3 2 3 2 3;b:9 8 9 8 9;c:0 0 1 0 0;k:+`a`b`c!(a;b;c);((?k)?k)~0 1 2 1 0",
        "k:+`a`b`c!(a;100000*b;c);((?k)?k)~0 1 2 1 0",
        "k:+`a`b`c!(100000*a;100000*b;c);((?k)?k)~0 1 2 1 0",
        "k:+`a`b`c!(a;b;0*c);((?k)?k)~0 1 0 1 0",
        "k:+`a`b`c!(0*a;0*b;0*c);((?k)?k)~0 0 0 0 0",
        "x:!257;v:x-130;k:+`a`b`c!(2!x;3!x;0*x);g:=k;s:+/'v@=k;l:&/'v@=k;h:|/'v@=k;(s~+/'v@g)&(l~&/'v@g)&(h~|/'v@g)",
        "k:(7!x)-4;g:=k;s:+/'v@=k;l:&/'v@=k;h:|/'v@=k;(s~+/'v@g)&(l~&/'v@g)&(h~|/'v@g)",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        try std.testing.expect(val.isBool() and val.asBool());
    }
}

test "adjacent table reductions reuse only the same source and release IDs on error" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    s.heap.release(try s.eval("k:+`a`b!(1 1 2 2;2 2 1 1);p:+`a`b!(1 2 1 2;2 1 2 1);v:1 2 4 8"));
    for ([_][]const u8{
        "n:#'=k;b:+/'v@=k;l:&/'v@=k;h:|/'v@=k;((.n)~2 2)&((.b)~3 12)&((.l)~1 4)&((.h)~2 8)",
        "n:#'=k;b:+/'v@=p;(.b)~5 10",
        "n:#'=k;k:p;b:+/'v@=k;(.b)~5 10",
        "a:#'=k;b:+/'v@=k;(!a)~!b",
        "f:{[x;y] n:#'=x;b:+/'y@=x;.b};(f[k;v])~5 10",
        "aa:#'=k;bb:+/'v@=k;cc:#'=v;(.cc)~1 1 1 1",
        "z:0#k;aa:#'=z;bb:#'=z;0~#bb",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        try std.testing.expect(val.isBool() and val.asBool());
    }
    try std.testing.expectError(error.Name, s.eval("n:#'=k;b:+/'missing@=k"));
    const code = try compile_mod.compileSource(std.testing.allocator, &s.heap, &s.symbols, "a:#'=k;b:+/'v@=k;c:|/'v@=k");
    defer code.release(&s.heap);
    var kept: usize = 0;
    for (code.move_flags) |flags| kept += @intFromBool(flags & compile_mod.MoveFlags.keep_groups != 0);
    try std.testing.expectEqual(@as(usize, if (@import("builtin").mode == .small) 0 else 2), kept);
}

test "saved indices preserve gather semantics and reductions" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "g:=0 1 1 0;v:0n 3.0 0n 2.0;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "(&/'v@g)~(&/'tmp)",
        "(|/'v@g)~(|/'tmp)",
        "v:0N 3 2 0N;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "v:9223372036854775807 1 1 1;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "v:10b;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "v:2.1 3.1;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "v:1.0+!4;tmp:v@.g;(+/'v@.g)~(+/'tmp)",
        "i:0 1 2;tmp:v@i;(+/'v@i)~(+/'tmp)",
        "i:(0 1;2 3);tmp:v@i;(+/'v@i)~(+/'tmp)",
        "g:=0#i;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "z:(1 2;3;4 5 6);(#'z)~2 1 3",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        if (!val.isBool() or !val.asBool()) {
            std.debug.print("failed {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
}

test "first occurrence, lookup and classification of compound keys" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "t:+`a`b!(2 1 2 2;7 8 7 9);g:=t;(!g)~?t",
        "(.g)~(0 2;,1;,3)",
        "(g[t[0]])~0 2",
        "(g[!g])~.g",
        "v:1 2 3 4;(+/'v@=t)~(+/'v@g)",
        "(&/'v@=t)~(&/'v@g)",
        "(|/'v@=t)~(|/'v@g)",
        "y:+`a`b!(2 1 2;7.1 8.0 7.1);0~y?y[0]",
        "y:+`a`b!(\"xyx\";2 1 2);((?y)?y)~0 1 0",

        "(t?t)~0 1 0 3",
        "((?t)?t)~0 1 0 2",
        "(t?(`b`a!7 2))~0",
        "(t?3 5)~0N",
        "(t?+`b`a!(7 7 8;2 4 1))~0 0N 1",
        "(#'=t)~(#'g)",
        "(.#'=t)~2 1 1",
        "(.+/'1 2 3 4@=t)~4 2 4",
        "u:0#t;(!=u)~?u",
        "0~#(?u)?u",
        "d:`a`b`c!2 1 2;(d?d)~`a`b`c!`a`b`a",
        "m:3 2#2 7 1 8 2 7;((?m)?m)~0 1 0",
        "a:1000003!7919*!70000;u:?a;(u?a)~(?a)?a",
        "a:0n 0.0 -0.0 0n 3.14;u:?a;(u?a)~(?a)?a",
        "a:17557!!70000;u:?a;(u?a)~(?a)?a",
        "x:+(`a`b`a;1 2 1);((?x)?x)~0 1 0",
        "x:+`a`b!(0n 0n 0.0 -0.0;1 1 2 2);((?x)?x)~0 0 1 1",
        "x:+`a`b!(`b`a`b;101b);((?x)?x)~0 1 0",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        if (!val.isBool() or !val.asBool()) {
            std.debug.print("failed {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
}

test "exact numeric take shares storage and mutations stay independent" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{ .pool_budget_bytes = 0 });
    defer s.destroy();
    const matrix = try s.eval("x:1 2 3 4;r:2 2#x;r");
    defer s.heap.release(matrix);
    try std.testing.expectEqual(.strided_view, matrix.asObj().kind);
    const out = try s.evalRender(alloc, "x[0]:9;r[0;1]:8;(r[0;0];x[1];r[0;1];x[0])");
    defer alloc.free(out);
    try std.testing.expectEqualStrings("1 2 8 9", out);
    const cycled = try s.evalRender(alloc, "r:2 2#1 2 3;r[1;1]");
    defer alloc.free(cycled);
    try std.testing.expectEqualStrings("1", cycled);
    const flat = try s.eval("v:3 2#,/2 3#1 2 3 4 5 6;v");
    defer s.heap.release(flat);
    try std.testing.expectEqual(.strided_view, flat.asObj().kind);
    const check = try s.evalRender(alloc, "v[2;1]");
    defer alloc.free(check);
    try std.testing.expectEqualStrings("6", check);
}

test "removed names are free for ordinary functions" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    try std.testing.expectError(error.Name, s.eval("sqrt[4]"));
    try std.testing.expectError(error.Name, s.eval("reshape[2 2;!4]"));
    const out = try s.evalRender(std.testing.allocator, "sqrt:{x+1};reshape:{x-y};(sqrt[4];reshape[8;1])");
    defer std.testing.allocator.free(out);
    try std.testing.expectEqualStrings("5 7", out);
}
