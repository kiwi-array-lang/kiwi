const std = @import("std");
const builtin = @import("builtin");
const lexer = @import("lexer.zig");
const ast_mod = @import("ast.zig");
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
    pub noinline fn create(allocator: std.mem.Allocator, opts: SessionOptions) KError!*Session {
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

    pub noinline fn destroy(self: *Session) void {
        const alloc = self.allocator;
        self.vm.deinit();
        if (self.pool) |p| p.deinit(alloc);
        self.symbols.deinit();
        self.heap.deinit();
        alloc.destroy(self);
    }

    /// Registers a native Zig/C extension function by global K name (no core enum edits!).
    pub noinline fn registerNative(self: *Session, name: []const u8, fn_ptr: NativeFn, user_ctx: ?*anyopaque, arity: u8) KError!void {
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
    pub noinline fn evalRender(self: *Session, allocator: std.mem.Allocator, src: []const u8) KError![]u8 {
        const val = try self.eval(src);
        defer self.heap.release(val);
        return render_mod.formatValue(allocator, &self.heap, &self.symbols, val);
    }

    pub fn formatValue(self: *Session, allocator: std.mem.Allocator, val: Value) KError![]u8 {
        return render_mod.formatValue(allocator, &self.heap, &self.symbols, val);
    }

    pub noinline fn formatResult(self: *Session, allocator: std.mem.Allocator, val: Value) KError![]u8 {
        if (self.vm.display_tables and table_mod.isTable(val))
            return @import("table_display.zig").format(allocator, &self.vm, val, self.vm.displaySize());
        return self.formatValue(allocator, val);
    }

    /// Legacy display hosts have one text field. Include emitted lines even
    /// when a trailing semicolon suppresses the final value.
    pub noinline fn formatTranscript(self: *Session, allocator: std.mem.Allocator, result: ?Value) KError![]u8 {
        const lines = self.vm.trace_output.items;
        if (result) |v| {
            const text = try self.formatResult(allocator, v);
            if (lines.len == 0) return text;
            defer allocator.free(text);
            return std.mem.concat(allocator, u8, &.{ lines, text });
        }
        return allocator.dupe(u8, std.mem.trimEnd(u8, lines, "\n"));
    }

    noinline fn registerCoreNatives(self: *Session) KError!void {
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

fn toBlasUnaryOp(op: gpu_mod.UnaryOp) blas_mod.UnaryMathOp {
    return switch (op) {
        .exp => .exp,
        .log => .log,
        .sin => .sin,
        .cos => .cos,
        .tanh => .tanh,
        .sqrt => .sqrt,
    };
}

inline fn evalUnaryScalarF64(op: gpu_mod.UnaryOp, x: f64) f64 {
    return switch (op) {
        .exp => @exp(x),
        .log => @log(x),
        .sin => @sin(x),
        .cos => @cos(x),
        .tanh => std.math.tanh(x),
        .sqrt => @sqrt(x),
    };
}

noinline fn evalUnaryFallbackSlice(comptime T: type, op: gpu_mod.UnaryOp, src: []const T, dst: []T) void {
    switch (op) {
        inline else => |cop| {
            for (src, dst) |v, *d| {
                const r = evalUnaryScalarF64(cop, v);
                d.* = if (T == f32) @floatCast(r) else r;
            }
        },
    }
}

noinline fn applyUnaryMathSlice(
    comptime T: type,
    op: gpu_mod.UnaryOp,
    pool: ?*MorselPool,
    src: []const T,
    dst: []T,
) void {
    const blas_op = toBlasUnaryOp(op);
    if (comptime morsel_mod.supported) {
        const min_par: usize = if (comptime blas_mod.is_apple_native) 65_536 else 16_384;
        if (pool) |p| {
            if (src.len >= min_par) {
                const Ctx = struct { src: []const T, dst: []T, op: gpu_mod.UnaryOp, blas_op: blas_mod.UnaryMathOp };
                const worker = struct {
                    fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                        const s = c.src[r.start..r.end];
                        const d = c.dst[r.start..r.end];
                        if (blas_mod.unaryMath(T, c.blas_op, s, d)) return;
                        evalUnaryFallbackSlice(T, c.op, s, d);
                    }
                }.run;
                const grain: usize = @max(@as(usize, 4096), (src.len + 15) / 16);
                _ = p.run(src.len, grain, 8, Ctx{ .src = src, .dst = dst, .op = op, .blas_op = blas_op }, worker);
                return;
            }
        }
    }
    if (blas_mod.unaryMath(T, blas_op, src, dst)) return;
    evalUnaryFallbackSlice(T, op, src, dst);
}

noinline fn unaryFloatNative(gpu_op: gpu_mod.UnaryOp, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1) return error.Arity;
    const x = args[0];
    if (!table_mod.isArray(x)) {
        const v: f64 = switch (x.tag()) {
            .float, .float32 => x.asFloat(),
            .int => @floatFromInt(x.asInt()),
            .bool => if (x.asBool()) 1.0 else 0.0,
            else => return error.Type,
        };
        const r = evalUnaryScalarF64(gpu_op, v);
        return if (x.tag() == .float32) Value.float32(@floatCast(r)) else Value.float(r);
    }
    const hdr = x.asObj();
    if (!hdr.dtype.isNumeric()) return error.Type;
    const len = array_mod.arrayLen(hdr);
    var scratch: [1]usize = undefined;
    const dims = array_mod.arrayDims(hdr, &scratch);
    const out_dims: ?[]const usize = if (dims.len >= 2) dims else null;

    // Preserve `.f32` dtype with COW in-place reuse + Accelerate vForce / direct Metal dispatch
    if (hdr.dtype == .f32) {
        const can_reuse = hdr.kind == .dense_array and hdr.ref_count == 1;
        const out: *DenseHeader = if (can_reuse) blk: {
            vm.heap.retainHeader(hdr);
            break :blk @fieldParentPtr("header", hdr);
        } else try vm.heap.allocDense(.f32, len, out_dims);
        errdefer vm.heap.releaseHeader(&out.header);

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
            applyUnaryMathSlice(f32, gpu_op, vm.pool, src, dst);
            return Value.obj(&out.header);
        }
        for (0..len) |i| {
            const e = try array_mod.getElement(vm.heap, hdr, i);
            defer vm.heap.release(e);
            dst[i] = @floatCast(evalUnaryScalarF64(gpu_op, e.asFloat()));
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
        applyUnaryMathSlice(f64, gpu_op, vm.pool, src, dst);
        return Value.obj(&out.header);
    }
    for (0..len) |i| {
        const e = try array_mod.getElement(vm.heap, hdr, i);
        defer vm.heap.release(e);
        const v: f64 = if (e.isInt()) @floatFromInt(e.asInt()) else if (e.isBool()) (if (e.asBool()) 1.0 else 0.0) else e.asFloat();
        dst[i] = evalUnaryScalarF64(gpu_op, v);
    }
    return Value.obj(&out.header);
}

fn nativeExp(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(.exp, vm, args);
}
fn nativeLog(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(.log, vm, args);
}
fn nativeSin(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(.sin, vm, args);
}
fn nativeCos(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(.cos, vm, args);
}
fn nativeTanh(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return unaryFloatNative(.tanh, vm, args);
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

noinline fn nextCsvRow(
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

noinline fn unescapeCsvField(alloc: std.mem.Allocator, raw: []const u8, quoted: bool, scratch: *std.ArrayListUnmanaged(u8)) KError![]const u8 {
    if (!quoted) return std.mem.trim(u8, raw, " \t");
    if (std.mem.indexOf(u8, raw, "\"\"") == null) return raw;
    scratch.clearRetainingCapacity();
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '"' and i + 1 < raw.len and raw[i + 1] == '"') {
            try render_mod.putByte(scratch, alloc, '"');
            i += 2;
        } else {
            try render_mod.putByte(scratch, alloc, raw[i]);
            i += 1;
        }
    }
    return scratch.items;
}

const CsvColKind = enum(u8) { empty, int, float, str };

/// Pure-Zig zero-dep RFC-4180 CSV parser: `fromcsv "a,b\n1,2\n3,4"` -> `TableObj` with directly typed columns.
noinline fn nativeFromCsv(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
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
                if (ast_mod.parseI64Dec(field)) |iv| {
                    kinds[c] = .int;
                    if (iv < std.math.minInt(i32) + 1 or iv > std.math.maxInt(i32)) fits_i32[c] = false;
                    continue;
                }
            }
            if (ast_mod.parseF64(field)) |_| {
                kinds[c] = .float;
            } else {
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
            .int, .float => {
                const is_i32 = kinds[c] == .int and fits_i32[c];
                const dt: heap_mod.DType = if (kinds[c] == .float) .f64 else if (is_i32) .i32 else .i64;
                const col = try array_mod.initDense(heap, dt, nrows);
                errdefer heap.release(col);
                const cd: *DenseHeader = @fieldParentPtr("header", col.asObj());
                for (0..nrows) |r| {
                    const sp = all_cells.items[r * ncols + c];
                    const field = try @call(.never_inline, unescapeCsvField, .{ alloc, text[sp.start..sp.end], sp.quoted, &scratch });
                    if (kinds[c] == .float) {
                        cd.payloadMut(.f64)[r] = if (field.len == 0) value_mod.floatNull() else (ast_mod.parseF64(field) orelse value_mod.floatNull());
                    } else {
                        const iv = if (field.len == 0) value_mod.int_null else (ast_mod.parseI64Dec(field) orelse if (is_i32) @as(i64, 0) else value_mod.int_null);
                        if (is_i32) cd.payloadMut(.i32)[r] = if (field.len == 0) std.math.minInt(i32) else @intCast(iv) else cd.payloadMut(.i64)[r] = iv;
                    }
                }
                vslots[c] = col;
            },
            .empty, .str => {
                var str_bytes: std.ArrayListUnmanaged(u8) = .empty;
                defer str_bytes.deinit(alloc);
                const sa = try heap.allocStringArray(nrows, 0);
                errdefer heap.releaseHeader(&sa.header);
                if (nrows > 0) sa.offsets[0] = 0;
                for (0..nrows) |r| {
                    const sp = all_cells.items[r * ncols + c];
                    const field = try @call(.never_inline, unescapeCsvField, .{ alloc, text[sp.start..sp.end], sp.quoted, &scratch });
                    try render_mod.putBytes(&str_bytes, alloc, field);
                    if (str_bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                    sa.offsets[r + 1] = @intCast(str_bytes.items.len);
                }
                if (str_bytes.items.len > 0) sa.bytes = try str_bytes.toOwnedSlice(heap.backing);
                vslots[c] = Value.obj(&sa.header);
            },
        }
    }

    const tbl = try heap.allocTable(keys, vals);
    return Value.obj(&tbl.header);
}

noinline fn writeCsvField(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), bytes: []const u8) KError!void {
    var needs_quote = false;
    for (bytes) |b| {
        if (b == ',' or b == '"' or b == '\n' or b == '\r') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) {
        try render_mod.putBytes(out, alloc, bytes);
        return;
    }
    try render_mod.putByte(out, alloc, '"');
    for (bytes) |b| {
        if (b == '"') try render_mod.putByte(out, alloc, '"');
        try render_mod.putByte(out, alloc, b);
    }
    try render_mod.putByte(out, alloc, '"');
}

/// Pure-Zig zero-dep RFC-4180 CSV serializer: `tocsv[table]` -> `u8` string.
noinline fn nativeToCsv(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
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
        if (c > 0) try render_mod.putByte(&out, alloc, ',');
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
    try render_mod.putByte(&out, alloc, '\n');

    var cols = try alloc.alloc(Value, ncols);
    defer {
        for (cols) |cv| heap.release(cv);
        alloc.free(cols);
    }
    @memset(cols, Value.nil());
    for (0..ncols) |c| {
        cols[c] = try array_mod.getElement(heap, vh, c);
    }

    for (0..nrows) |r| {
        for (0..ncols) |c| {
            if (c > 0) try render_mod.putByte(&out, alloc, ',');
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
                .bool => try render_mod.putByte(&out, alloc, if (cell.asBool()) '1' else '0'),
                .char => try writeCsvField(alloc, &out, &.{cell.asChar()}),
                .sym => try writeCsvField(alloc, &out, vm.symbols.nameOf(cell.asSym())),
                .int => {
                    const iv = cell.asInt();
                    if (iv != value_mod.int_null) try render_mod.putDecimal(&out, alloc, iv);
                },
                .float, .float32 => {
                    const fv = cell.asFloat();
                    if (std.math.isFinite(fv)) try render_mod.putPlainFloat(&out, alloc, fv);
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
        try render_mod.putByte(&out, alloc, '\n');
    }
    return array_mod.fromSlice(heap, .u8, out.items);
}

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

const ParquetCallOpts = struct {
    owned_bufs: std.ArrayListUnmanaged([]u8) = .empty,
    owned_vals: std.ArrayListUnmanaged(Value) = .empty,
    cols_opt: ?[]const []const u8 = null,
    preds: []parquet_mod.Predicate = &.{},
    sym_res: ExtractedSymSpec = .{},
    rgs_opt: ?[]usize = null,

    noinline fn deinit(self: *ParquetCallOpts, vm: *Vm) void {
        if (self.rgs_opt) |r| vm.allocator.free(r);
        if (self.sym_res.owned_slice) |s| vm.allocator.free(s);
        if (self.preds.len > 0) vm.allocator.free(self.preds);
        if (self.cols_opt) |c| vm.allocator.free(c);
        for (self.owned_vals.items) |val| vm.heap.release(val);
        self.owned_vals.deinit(vm.allocator);
        for (self.owned_bufs.items) |b| vm.allocator.free(b);
        self.owned_bufs.deinit(vm.allocator);
    }

    fn isEmptyOpt(v: Value) bool {
        return v.isNil() or (table_mod.isArray(v) and v.asObj().dtype == .val and array_mod.arrayLen(v.asObj()) == 0);
    }

    noinline fn parseTail(self: *ParquetCallOpts, vm: *Vm, preds_opt: ?Value, sym_opt: ?Value, rg_opt: ?Value) KError!void {
        if (preds_opt) |pv| {
            if (!isEmptyOpt(pv)) self.preds = try extractPredicates(vm.allocator, vm, pv, &self.owned_bufs, &self.owned_vals);
        }
        if (sym_opt) |sv| self.sym_res = try extractSymSpec(vm.allocator, vm, sv, &self.owned_bufs);
        if (rg_opt) |rv| self.rgs_opt = try extractRgFilter(vm.allocator, vm.heap, rv);
    }
};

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
        var opts: ParquetCallOpts = .{};
        defer opts.deinit(vm);
        if (!ParquetCallOpts.isEmptyOpt(args[0])) {
            opts.cols_opt = try extractColNames(vm.allocator, vm, args[0], &opts.owned_bufs);
        }
        try opts.parseTail(
            vm,
            if (args.len >= 3) args[2] else null,
            if (args.len >= 4) args[3] else null,
            if (args.len == 5) args[4] else null,
        );
        const dense = try array_mod.ensureDense(vm.heap, @constCast(args[1].asObj()));
        defer vm.heap.releaseHeader(&dense.header);
        return @call(.never_inline, parquet_mod.decodeParquetWindow, .{ sess, dense.payloadConst(.u8), opts.cols_opt, opts.preds, opts.sym_res.spec, opts.rgs_opt });
    }
    return error.Arity;
}

noinline fn projectedReduction(vm: *Vm, callee: Value, args: []const Value, op: compile_mod.ReductionOp, param: ?Value, threshold: ?Value) KError!?Value {
    if (comptime builtin.os.tag == .freestanding) return null;
    if (callee.tag() != .closure) return null;
    const c: *heap_mod.ClosureObj = @fieldParentPtr("header", callee.asHeapHeader());
    if (c.payload != .native or c.payload.native.fn_ptr != @as(*const anyopaque, @ptrCast(&nativeReadParquet))) return null;
    const mode: parquet_mod.ScanMode = switch (op) {
        .counts => .auto_counts,
        .sum => .auto_sum,
        .min, .max => .{ .extreme = op == .max },
        .stats, .selected_stats, .selected_scalar => .{ .fields = .{ .list = compile_mod.Fields.fromParam(param.?), .selected = op.selected(), .above = if (threshold) |v| v.asInt() else null } },
        .lengths => .lengths,
        .contains => blk: {
            const literal = array_mod.contiguousSlice(.u8, param.?.asObj()) orelse return null;
            if (literal.len == 0) return null;
            break :blk .{ .contains = literal };
        },
        .grouped_sum => .grouped_sum,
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

    var opts: ParquetCallOpts = .{};
    defer opts.deinit(vm);
    const paths = try extractPaths(vm.allocator, vm, args[0], &opts.owned_bufs);
    defer vm.allocator.free(paths);

    if (args.len >= 2 and !ParquetCallOpts.isEmptyOpt(args[1])) {
        opts.cols_opt = try extractColNames(vm.allocator, vm, args[1], &opts.owned_bufs);
    }
    if (mode == .paired or mode == .grouped_sum) return parquet_mod.scanFiles(sess, paths, opts.cols_opt, &.{}, .{}, null, mode);
    if (mode != .table and (opts.cols_opt == null or opts.cols_opt.?.len != 1)) return error.Domain;

    try opts.parseTail(
        vm,
        if (args.len >= 3) args[2] else null,
        if (args.len >= 4) args[3] else null,
        if (args.len == 5) args[4] else null,
    );
    if (mode != .table) return parquet_mod.scanFiles(sess, paths, opts.cols_opt, opts.preds, opts.sym_res.spec, opts.rgs_opt, mode);
    return @call(.never_inline, parquet_mod.decodeParquetFiles, .{ sess, paths, opts.cols_opt, opts.preds, opts.sym_res.spec, opts.rgs_opt });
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

    if (gh.kind == .string_array or gh.dtype == .val) {
        const is_sa = gh.kind == .string_array;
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
            const sbytes: []const u8 = if (is_sa)
                @as(*const heap_mod.StringArray, @fieldParentPtr("header", gh)).sliceAt(i)
            else blk: {
                const gv = @as(*const DenseHeader, @fieldParentPtr("header", gh)).payloadConst(.val)[i];
                if (!table_mod.isArray(gv) or gv.asObj().dtype != .u8 or gv.asObj().kind != .dense_array) return error.Type;
                break :blk @as(*const DenseHeader, @fieldParentPtr("header", gv.asObj())).payloadConst(.u8);
            };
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

    return error.Type;
}

noinline fn evalSafetensorsDispatch(ctx: ?*anyopaque, vm: *Vm, args: []const Value, from_file: bool) KError!Value {
    if (from_file and comptime builtin.os.tag == .freestanding) return error.Unsupported;
    const sess: *Session = @ptrCast(@alignCast(ctx orelse return error.Internal));
    if (args.len < 1 or args.len > 2) return error.Arity;
    const src_arg = if (!from_file and args.len == 2) args[1] else args[0];
    if (!table_mod.isArray(src_arg) or src_arg.asObj().dtype != .u8) return error.Type;

    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| vm.allocator.free(b);
        owned_bufs.deinit(vm.allocator);
    }
    const names_opt: ?[]const []const u8 = if (args.len == 2) blk: {
        const na = if (from_file) args[1] else args[0];
        break :blk if (ParquetCallOpts.isEmptyOpt(na)) null else try extractColNames(vm.allocator, vm, na, &owned_bufs);
    } else null;
    defer if (names_opt) |c| vm.allocator.free(c);

    const src_d = try array_mod.ensureDense(vm.heap, @constCast(src_arg.asObj()));
    defer vm.heap.releaseHeader(&src_d.header);
    if (from_file) {
        if (comptime builtin.os.tag == .freestanding) unreachable;
        return safetensors_mod.readSafetensorsFile(sess, src_d.payloadConst(.u8), names_opt);
    }
    return safetensors_mod.decodeSafetensors(sess, src_d.payloadConst(.u8), names_opt);
}

fn nativeFromSafetensors(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return evalSafetensorsDispatch(ctx, vm, args, false);
}

fn nativeReadSafetensors(ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    return evalSafetensorsDispatch(ctx, vm, args, true);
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

noinline fn nativeJoinDispatch(ctx: ?*anyopaque, vm: *Vm, args: []const Value, mode: enum { lj, ij, aj }) KError!Value {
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

fn nativeFromJson(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1 or !table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
    const dense = try array_mod.ensureDense(vm.heap, @constCast(args[0].asObj()));
    defer vm.heap.releaseHeader(&dense.header);

    // Failed documents must not permanently intern their keys.
    const symbols = vm.symbols;
    const mark = symbols.names.items.len;
    errdefer symbols.rollback(mark);
    return try decodeJson(vm, dense.payloadConst(.u8));
}

// A string or key vector is always reachable through the value stack or
// a finished container. Borrow it only for this decode. A hit returns an
// owned reference, so normal copy-on-write rules still apply.
const JsonCache = struct {
    misses: u8 = 0,
    strings: [8]?*DenseHeader = @splat(null),
    keys: [8]?*DenseHeader = @splat(null),

    noinline fn copy(self: *JsonCache, heap: *Heap, comptime dt: heap_mod.DType, items: []const dt.ElemType()) KError!Value {
        // Bound comparisons even on long, mostly identical text.
        if (items.len > 64) return array_mod.fromSlice(heap, dt, items);
        const slots = if (dt == .sym) &self.keys else &self.strings;
        const first = if (items.len == 0) 0 else items[0];
        const slot = &slots[(3 * items.len +% first) % slots.len];
        if (slot.*) |d| {
            if (std.mem.eql(dt.ElemType(), d.payloadConst(dt), items)) {
                if (dt == .u8) self.misses = 0;
                return heap.retain(Value.obj(&d.header));
            }
        }
        const v = try array_mod.fromSlice(heap, dt, items);
        if (dt == .u8) self.misses += 1;
        slot.* = @fieldParentPtr("header", v.asObj());
        return v;
    }
};

const JsonFrame = struct {
    object: bool,
    values: usize,
    keys: usize,
    seen: std.AutoHashMapUnmanaged(u64, void) = .empty,

    noinline fn checkKey(self: *JsonFrame, a: std.mem.Allocator, keys: []const u32, id: u32) KError!void {
        // Keep small records allocation-free without quadratic work on wide objects.
        if (keys.len < 12) {
            for (keys) |key| if (key == id) return error.Parse;
            return;
        }
        if (keys.len == 12) {
            for (keys) |key| try self.seen.put(a, key, {});
        }
        try self.seen.put(a, id, {});
        if (self.seen.count() == keys.len) return error.Parse;
    }

    noinline fn finish(f: *JsonFrame, heap: *Heap, cache: *JsonCache, items: []const Value, keys: []const u32) KError!Value {
        const list = try table_mod.packAtoms(heap, items) orelse try array_mod.fromSlice(heap, .val, items);
        if (!f.object) return list;
        defer heap.release(list);
        const names = try cache.copy(heap, .sym, keys);
        defer heap.release(names);
        const dict = try heap.allocDict(names, list);
        return Value.obj(&dict.header);
    }
};

// Each entry in values owns one reference until its container is built.
const JsonScratch = struct {
    frames: std.ArrayList(JsonFrame) = .empty,
    keys: std.ArrayList(u32) = .empty,
    values: std.ArrayList(Value) = .empty,
    // Reassemble escaped strings only. Other tokens borrow the input.
    text: std.ArrayList(u8) = .empty,
    cache: JsonCache = .{},

    noinline fn deinit(self: *JsonScratch, vm: *Vm) void {
        const a = vm.allocator;
        for (self.frames.items) |*f| f.seen.deinit(a);
        self.frames.deinit(a);
        self.keys.deinit(a);
        for (self.values.items) |v| vm.heap.release(v);
        self.values.deinit(a);
        self.text.deinit(a);
    }
};

fn decodeJson(vm: *Vm, input: []const u8) KError!Value {
    const a = vm.allocator;
    const heap = vm.heap;
    var scanner = std.json.Scanner.initCompleteInput(a, input);
    defer scanner.deinit();
    var scratch: JsonScratch = .{};
    defer scratch.deinit(vm);
    const frames = &scratch.frames;
    const values = &scratch.values;
    const keys = &scratch.keys;
    const text = &scratch.text;
    while (true) {
        var token = scanner.next() catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.Parse;
        defer if (token == .string) text.clearRetainingCapacity();
        switch (token) {
            .partial_string => |s| {
                try appendJsonText(a, text, s);
                continue;
            },
            inline .partial_string_escaped_1, .partial_string_escaped_2, .partial_string_escaped_3, .partial_string_escaped_4 => |bytes| {
                try appendJsonText(a, text, &bytes);
                continue;
            },
            .string => |s| if (text.items.len != 0) {
                try appendJsonText(a, text, s);
                token = .{ .string = text.items };
            },
            .end_of_document => return values.pop() orelse error.Parse,
            .array_end, .object_end => {
                var f = frames.pop().?;
                defer f.seen.deinit(a);
                const items = values.items[f.values..];
                const result = try f.finish(heap, &scratch.cache, items, keys.items[f.keys..]);
                for (items) |v| heap.release(v);
                values.shrinkRetainingCapacity(f.values);
                keys.shrinkRetainingCapacity(f.keys);
                values.appendAssumeCapacity(result);
                continue;
            },
            else => {},
        }
        if (frames.items.len > 256) return error.Parse;
        if (frames.items.len != 0) {
            const f = &frames.items[frames.items.len - 1];
            if (f.object and keys.items.len - f.keys == values.items.len - f.values) {
                if (token != .string) return error.Parse;
                const id = try vm.symbols.intern(token.string);
                try f.checkKey(a, keys.items[f.keys..], id);
                try keys.append(a, id);
                continue;
            }
        }
        // Reserve even for empty containers so closing one cannot fail to push.
        try values.ensureUnusedCapacity(a, 1);
        const value = switch (token) {
            .array_begin, .object_begin => {
                try frames.append(a, .{ .object = token == .object_begin, .values = values.items.len, .keys = keys.items.len });
                continue;
            },
            .null => Value.nil(),
            .true, .false => Value.fromBool(token == .true),
            // Stop probing when consecutive misses suggest high cardinality.
            .string => |str| if (scratch.cache.misses >= 16)
                try array_mod.fromSlice(heap, .u8, str)
            else
                try scratch.cache.copy(heap, .u8, str),
            .number => |s| try jsonNumber(heap, s),
            else => unreachable,
        };
        values.appendAssumeCapacity(value);
    }
}

// Scanner validated the grammar. Zig classifies -0 as floating point.
// Integer overflow follows the same float fallback as std.json.Value.
inline fn jsonNumber(heap: *Heap, s: []const u8) KError!Value {
    if (std.json.isNumberFormattedLikeAnInteger(s)) {
        if (s.len <= 9 and s[0] != '-') {
            var n: i32 = 0;
            for (s) |c| n = n * 10 + (c - '0');
            return heap.intValue(n);
        }
        if (std.fmt.parseInt(i64, s, 10)) |n| return heap.intValue(n) else |_| {}
    }
    return Value.float(std.fmt.parseFloat(f64, s) catch return error.Parse);
}

noinline fn appendJsonText(a: std.mem.Allocator, text: *std.ArrayList(u8), bytes: []const u8) KError!void {
    try text.appendSlice(a, bytes);
}
