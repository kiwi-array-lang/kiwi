const std = @import("std");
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
const table_mod = @import("table.zig");
const render_mod = @import("render.zig");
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
        try self.registerNative("fromjson", nativeFromJson, null, 1);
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

/// Pure-Zig zero-dep CSV parser: `fromcsv "a,b\n1,2\n3,4"` -> `TableObj` with auto-typed columns!
fn nativeFromCsv(_: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value {
    if (args.len != 1 or !table_mod.isArray(args[0]) or args[0].asObj().dtype != .u8) return error.Type;
    const heap = vm.heap;
    const dense = try array_mod.ensureDense(heap, @constCast(args[0].asObj()));
    defer heap.releaseHeader(&dense.header);
    const text = std.mem.trim(u8, dense.payloadConst(.u8), "\r\n");
    if (text.len == 0) return error.Domain;

    var line_it = std.mem.splitScalar(u8, text, '\n');
    const header_line = std.mem.trimEnd(u8, line_it.next() orelse return error.Domain, "\r");
    var col_names: std.ArrayListUnmanaged(u32) = .empty;
    defer col_names.deinit(vm.allocator);

    var hdr_it = std.mem.splitScalar(u8, header_line, ',');
    while (hdr_it.next()) |raw_col| {
        const name = std.mem.trim(u8, raw_col, " \t\"");
        try col_names.append(vm.allocator, try vm.symbols.intern(name));
    }
    const ncols = col_names.items.len;
    if (ncols == 0) return error.Domain;

    var cols = try vm.allocator.alloc(std.ArrayListUnmanaged(Value), ncols);
    defer {
        for (cols) |*c| {
            for (c.items) |v| heap.release(v);
            c.deinit(vm.allocator);
        }
        vm.allocator.free(cols);
    }
    for (cols) |*c| c.* = .empty;

    while (line_it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0) continue;
        var cell_it = std.mem.splitScalar(u8, line, ',');
        for (0..ncols) |c| {
            const raw_cell = std.mem.trim(u8, cell_it.next() orelse "", " \t");
            const val: Value = if (std.fmt.parseInt(i64, raw_cell, 10)) |iv|
                try heap.intValue(iv)
            else |_| if (std.fmt.parseFloat(f64, raw_cell)) |fv|
                Value.float(fv)
            else |_|
                try array_mod.fromSlice(heap, .u8, std.mem.trim(u8, raw_cell, "\""));
            try cols[c].append(vm.allocator, val);
        }
    }

    const keys = try array_mod.fromSlice(heap, .sym, col_names.items);
    defer heap.release(keys);
    const vals = try array_mod.initDense(heap, .val, ncols);
    defer heap.release(vals);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());
    for (0..ncols) |c| {
        const col_list = try array_mod.initDense(heap, .val, cols[c].items.len);
        const cslots = @as(*DenseHeader, @fieldParentPtr("header", col_list.asObj())).payloadMut(.val);
        for (cols[c].items, cslots) |v, *d| d.* = heap.retain(v);
        vslots[c] = try table_mod.tightenList(heap, col_list);
    }
    const tbl = try heap.allocTable(keys, vals);
    return Value.obj(&tbl.header);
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
            .{ .expr = "j:fromjson \"{\\\"a\\\":[1,2,3]}\"; +/j[`a]", .expected = "6" },
            .{ .expr = "s:\"this  is  spaced\"; s@&0=0&':s=\" \"", .expected = "\"this is spaced\"" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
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
