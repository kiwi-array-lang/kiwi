const std = @import("std");
const kiwi = @import("kiwi");

const c_alloc = std.heap.c_allocator;
const vegalite_mime: []const u8 = "application/vnd.vegalite.v5+json";

const BridgeHandle = struct {
    allocator: std.mem.Allocator,
    session: *kiwi.Session,
    text_buf: std.ArrayListUnmanaged(u8) = .empty,
    display_buf: std.ArrayListUnmanaged(u8) = .empty,
    info_buf: [256]u8 = undefined,
    /// Retains the materialized dense array returned by the most recent `kiwi_get_array`
    /// when a global was a lazy view/range, keeping its borrowed `data` pointer valid.
    pinned_view: ?*kiwi.ObjHeader = null,

    fn releasePinned(self: *BridgeHandle) void {
        if (self.pinned_view) |hdr| {
            self.session.heap.releaseHeader(hdr);
            self.pinned_view = null;
        }
    }

    fn deinit(self: *BridgeHandle) void {
        self.releasePinned();
        self.text_buf.deinit(self.allocator);
        self.display_buf.deinit(self.allocator);
        self.session.destroy();
    }
};

pub const CKiwiResult = extern struct {
    status: c_int = 0,
    echoed: bool = false,
    text: ?[*]const u8 = null,
    text_len: usize = 0,
    display_mime: ?[*]const u8 = null,
    display_mime_len: usize = 0,
    display_data: ?[*]const u8 = null,
    display_data_len: usize = 0,
};

pub const CKiwiArrayView = extern struct {
    dtype: c_int = 0,
    data: ?*const anyopaque = null,
    len: usize = 0,
    ndim: usize = 0,
    dims: [8]i64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
};

pub const CKiwiTok = extern struct {
    kind: u32 = 0,
    start: u32 = 0,
    end: u32 = 0,
};

fn errorToStatus(err: kiwi.KError) c_int {
    return switch (err) {
        error.Parse => 1,
        error.Type => 2,
        error.Name => 3,
        error.Domain => 4,
        error.Arity, error.Rank => 5,
        error.Unsupported => 6,
        error.Length => 7,
        error.Index => 8,
        error.Internal => 10,
        error.OutOfMemory => 11,
    };
}

pub export fn kiwi_status_name(status: c_int) [*:0]const u8 {
    return switch (status) {
        0 => "ok",
        1 => "parse",
        2 => "type",
        3 => "name",
        4 => "domain",
        5 => "rank",
        6 => "nyi",
        7 => "length",
        8 => "index",
        9 => "device",
        11 => "oom",
        else => "error",
    };
}

pub export fn kiwi_create(device: c_int) ?*anyopaque {
    const gpu_mode: kiwi.GpuMode = switch (device) {
        1 => .off, // KIWI_DEVICE_CPU
        2 => .metal, // KIWI_DEVICE_GPU (Metal on Apple, CUDA on Linux)
        else => .auto, // KIWI_DEVICE_AUTO
    };
    const h = c_alloc.create(BridgeHandle) catch return null;
    const s = kiwi.Session.create(c_alloc, .{
        .pool_budget_bytes = 64 * 1024 * 1024,
        .max_workers = 0,
        .gpu_mode = gpu_mode,
    }) catch {
        c_alloc.destroy(h);
        return null;
    };
    h.* = .{
        .allocator = c_alloc,
        .session = s,
    };
    return @ptrCast(h);
}

pub export fn kiwi_destroy(raw: ?*anyopaque) void {
    const ptr = raw orelse return;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    const alloc = h.allocator;
    h.deinit();
    alloc.destroy(h);
}

/// Evaluates UTF-8 K source. Writes borrowed views (valid until next `kiwi_eval` / `kiwi_destroy`)
/// into `out` if non-NULL, reusing session-owned buffers with zero per-call FFI heap frees.
pub export fn kiwi_eval(
    raw: ?*anyopaque,
    src_ptr: ?[*]const u8,
    src_len: usize,
    out: ?*CKiwiResult,
) c_int {
    if (out) |o| o.* = .{};
    const ptr = raw orelse {
        if (out) |o| o.status = 10;
        return 10;
    };
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    h.releasePinned();
    h.text_buf.clearRetainingCapacity();
    h.display_buf.clearRetainingCapacity();

    const raw_src: []const u8 = if (src_ptr) |p| p[0..src_len] else &.{};
    const trimmed = std.mem.trim(u8, raw_src, " \t\r\n");
    if (trimmed.len == 0 or (trimmed[0] == '/' and std.mem.indexOfScalar(u8, trimmed, '\n') == null)) {
        return 0;
    }

    const val = h.session.eval(trimmed) catch |err| {
        const st = errorToStatus(err);
        if (out) |o| o.status = st;
        return st;
    };
    defer h.session.heap.release(val);

    const echoed = !val.isNil() and kiwi.repl_eval.lineShouldEcho(h.allocator, trimmed);
    if (!echoed) return 0;

    // Render into session-owned reusable buffer (null-terminated for C convenience).
    const rendered = h.session.formatValue(h.allocator, val) catch |err| {
        const st = errorToStatus(err);
        if (out) |o| o.status = st;
        return st;
    };
    defer h.allocator.free(rendered);

    h.text_buf.ensureTotalCapacity(h.allocator, rendered.len + 1) catch {
        if (out) |o| o.status = 11;
        return 11;
    };
    h.text_buf.appendSliceAssumeCapacity(rendered);
    h.text_buf.appendAssumeCapacity(0);

    var res = CKiwiResult{
        .status = 0,
        .echoed = true,
        .text = h.text_buf.items.ptr,
        .text_len = rendered.len,
    };

    // Detect Vega-Lite JSON spec strings produced by `` `j@dict `` for rich display bundles.
    if (val.isObj()) {
        const hdr = val.asObj();
        if ((hdr.kind == .dense_array or hdr.kind == .strided_view) and hdr.dtype == .u8) {
            if (kiwi.array.ensureDense(&h.session.heap, @constCast(hdr))) |dense| {
                defer h.session.heap.releaseHeader(&dense.header);
                const bytes = dense.payloadConst(.u8);
                if (bytes.len > 2 and bytes[0] == '{' and std.mem.indexOf(u8, bytes, "vega-lite") != null) {
                    if (h.display_buf.ensureTotalCapacity(h.allocator, bytes.len + 1)) |_| {
                        h.display_buf.appendSliceAssumeCapacity(bytes);
                        h.display_buf.appendAssumeCapacity(0);
                        res.display_mime = vegalite_mime.ptr;
                        res.display_mime_len = vegalite_mime.len;
                        res.display_data = h.display_buf.items.ptr;
                        res.display_data_len = bytes.len;
                    } else |_| {}
                }
            } else |_| {}
        }
    }

    if (out) |o| o.* = res;
    return 0;
}

fn parseDims(dims_ptr: ?[*]const i64, ndim: usize, out_dims: *[8]usize) kiwi.KError!usize {
    if (ndim > 8) return error.Rank;
    if (ndim == 0) return 1;
    const raw = dims_ptr orelse return error.Domain;
    var total: usize = 1;
    for (0..ndim) |i| {
        if (raw[i] < 0) return error.Domain;
        const d: usize = @intCast(raw[i]);
        total = std.math.mul(usize, total, d) catch return error.OutOfMemory;
        out_dims[i] = d;
    }
    return total;
}

/// Polymorphic typed array setter supporting bool(0), u8(1), i32(2), i64(3), f32(4), f64(5), i8(6), i16(7).
pub export fn kiwi_set_array(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    c_dtype: c_int,
    data_ptr: ?*const anyopaque,
    dims_ptr: ?[*]const i64,
    ndim: usize,
) c_int {
    const ptr = raw orelse return 10;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    if (name_ptr == null or name_len == 0) return 3;
    if (ndim > 0 and dims_ptr == null) return 4;

    var dims_buf: [8]usize = undefined;
    const total = parseDims(dims_ptr, ndim, &dims_buf) catch |err| return errorToStatus(err);
    if (total > 0 and data_ptr == null) return 4;

    const sym_id = h.session.symbols.intern(name_ptr.?[0..name_len]) catch |err| return errorToStatus(err);
    h.releasePinned();

    if (ndim == 0) {
        const v: kiwi.Value = switch (c_dtype) {
            0 => kiwi.Value.fromBool(@as(*const bool, @ptrCast(@alignCast(data_ptr.?))).*),
            1 => kiwi.Value.char(@as(*const u8, @ptrCast(@alignCast(data_ptr.?))).*),
            2 => kiwi.Value.inlineInt(@as(*const i32, @ptrCast(@alignCast(data_ptr.?))).*),
            3 => h.session.heap.intValue(@as(*const i64, @ptrCast(@alignCast(data_ptr.?))).*) catch |err| return errorToStatus(err),
            4 => kiwi.Value.float(@floatCast(@as(*const f32, @ptrCast(@alignCast(data_ptr.?))).*)),
            5 => kiwi.Value.float(@as(*const f64, @ptrCast(@alignCast(data_ptr.?))).*),
            6 => kiwi.Value.inlineInt(@as(*const i8, @ptrCast(@alignCast(data_ptr.?))).*),
            7 => kiwi.Value.inlineInt(@as(*const i16, @ptrCast(@alignCast(data_ptr.?))).*),
            else => return 2,
        };
        defer h.session.heap.release(v);
        h.session.vm.setGlobal(sym_id, v) catch |err| return errorToStatus(err);
        return 0;
    }

    const dtype: kiwi.DType = switch (c_dtype) {
        0 => .bit,
        1 => .u8,
        2 => .i32,
        3 => .i64,
        4 => .f32,
        5 => .f64,
        6 => .i8,
        7 => .i16,
        8 => .f16,
        9 => .bf16,
        else => return 2,
    };

    const shape_opt: ?[]const usize = if (ndim >= 2) dims_buf[0..ndim] else null;
    const arr = h.session.heap.allocDense(dtype, total, shape_opt) catch |err| return errorToStatus(err);
    errdefer h.session.heap.releaseHeader(&arr.header);

    if (total > 0) {
        switch (dtype) {
            .bit => {
                const src: [*]const bool = @ptrCast(@alignCast(data_ptr.?));
                const dst = arr.payloadMut(.bit);
                @memset(dst, 0);
                for (0..total) |i| {
                    if (src[i]) dst[i >> 6] |= (@as(u64, 1) << @intCast(i & 63));
                }
            },
            .u8 => @memcpy(arr.payloadMut(.u8), @as([*]const u8, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            .i8 => @memcpy(arr.payloadMut(.i8), @as([*]const i8, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            .i16 => @memcpy(arr.payloadMut(.i16), @as([*]const i16, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            .i32 => @memcpy(arr.payloadMut(.i32), @as([*]const i32, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            .i64 => @memcpy(arr.payloadMut(.i64), @as([*]const i64, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            .f16 => @memcpy(arr.payloadMut(.f16), @as([*]const f16, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            .bf16 => @memcpy(arr.payloadMut(.bf16), @as([*]const u16, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            .f32 => @memcpy(arr.payloadMut(.f32), @as([*]const f32, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            .f64 => @memcpy(arr.payloadMut(.f64), @as([*]const f64, @ptrCast(@alignCast(data_ptr.?)))[0..total]),
            else => unreachable,
        }
    }

    const val = kiwi.Value.obj(&arr.header);
    defer h.session.heap.release(val);
    h.session.vm.setGlobal(sym_id, val) catch |err| return errorToStatus(err);
    return 0;
}

/// Zero-copy borrowed view of a global dense array (materializes lazy views/ranges into
/// a session-pinned dense buffer, and syncs GPU-dirty CUDA buffers automatically).
pub export fn kiwi_get_array(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    out: ?*CKiwiArrayView,
) c_int {
    if (out) |o| o.* = .{};
    const ptr = raw orelse return 10;
    const dst_view = out orelse return 4;
    if (name_ptr == null or name_len == 0) return 3;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    const sym_id = h.session.symbols.lookup(name_ptr.?[0..name_len]) orelse return 3;
    if (sym_id >= h.session.vm.globals.items.len) return 3;
    const val = h.session.vm.globals.items[sym_id];
    if (val.isNil() or !val.isObj()) return 2;

    const hdr = val.asObj();
    if (hdr.kind != .dense_array and hdr.kind != .strided_view and hdr.kind != .range_array) return 2;
    const c_dtype: c_int = switch (hdr.dtype) {
        .u8 => 1,
        .i32 => 2,
        .i64 => 3,
        .f32 => 4,
        .f64 => 5,
        .i8 => 6,
        .i16 => 7,
        .f16 => 8,
        .bf16 => 9,
        else => return 2,
    };

    const dense = kiwi.array.ensureDense(&h.session.heap, @constCast(hdr)) catch |err| return errorToStatus(err);
    h.releasePinned();
    h.pinned_view = &dense.header;

    const data_ptr: ?*const anyopaque = if (dense.len == 0) null else switch (dense.header.dtype) {
        .u8 => @ptrCast(dense.payloadConst(.u8).ptr),
        .i8 => @ptrCast(dense.payloadConst(.i8).ptr),
        .i16 => @ptrCast(dense.payloadConst(.i16).ptr),
        .i32 => @ptrCast(dense.payloadConst(.i32).ptr),
        .i64 => @ptrCast(dense.payloadConst(.i64).ptr),
        .f16 => @ptrCast(dense.payloadConst(.f16).ptr),
        .bf16 => @ptrCast(dense.payloadConst(.bf16).ptr),
        .f32 => @ptrCast(dense.payloadConst(.f32).ptr),
        .f64 => @ptrCast(dense.payloadConst(.f64).ptr),
        else => return 2,
    };

    var dims_buf: [1]usize = undefined;
    const dims = dense.dimsSlice(&dims_buf);
    var view = CKiwiArrayView{
        .dtype = c_dtype,
        .data = data_ptr,
        .len = dense.len,
        .ndim = @min(dims.len, 8),
    };
    for (0..view.ndim) |i| {
        view.dims[i] = @intCast(dims[i]);
    }
    dst_view.* = view;
    return 0;
}

/// Returns a NUL-terminated session-owned runtime summary string (no free needed).
pub export fn kiwi_runtime_info(raw: ?*anyopaque, out_len: ?*usize) [*:0]const u8 {
    const ptr = raw orelse {
        if (out_len) |l| l.* = 0;
        return "";
    };
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    const blas_name = kiwi.blas.backendName();
    const msg = if (h.session.vm.ensureGpu()) |g|
        std.fmt.bufPrint(h.info_buf[0 .. h.info_buf.len - 1], "kiwi-zig-v2 blas={s} gpu={s}({s})", .{ blas_name, g.backendLabel(), g.deviceName() }) catch "kiwi-zig-v2"
    else
        std.fmt.bufPrint(h.info_buf[0 .. h.info_buf.len - 1], "kiwi-zig-v2 blas={s} gpu=off", .{blas_name}) catch "kiwi-zig-v2";
    h.info_buf[msg.len] = 0;
    if (out_len) |l| l.* = msg.len;
    return @ptrCast(&h.info_buf);
}

fn emitCommentInGap(src: []const u8, gap_start: usize, gap_end: usize, out_tokens: ?[*]CKiwiTok, out_cap: usize, total: *usize) void {
    var i = gap_start;
    while (i < gap_end) {
        if (src[i] == '/' and (i == 0 or src[i - 1] == ' ' or src[i - 1] == '\t' or src[i - 1] == '\n' or src[i - 1] == '\r')) {
            var end = i;
            while (end < gap_end and src[end] != '\n' and src[end] != '\r') : (end += 1) {}
            if (out_tokens) |dst| {
                if (total.* < out_cap) {
                    dst[total.*] = .{ .kind = 7, .start = @intCast(i), .end = @intCast(end) };
                }
            }
            total.* += 1;
            i = end;
        } else {
            i += 1;
        }
    }
}

/// Stateless syntax tokenizer returning total token count needed (always writes up to `out_cap`,
/// so callers with a pre-sized buffer lex in a single FFI call and only retry if ret > out_cap).
pub export fn kiwi_tokenize(
    src_ptr: ?[*]const u8,
    src_len: usize,
    out_tokens: ?[*]CKiwiTok,
    out_capacity: usize,
) usize {
    const raw = if (src_ptr) |p| p[0..src_len] else return 0;
    if (raw.len == 0) return 0;

    const toks = kiwi.lexer.tokenize(c_alloc, raw) catch return 0;
    defer c_alloc.free(toks);

    var total: usize = 0;
    var cursor: usize = 0;

    for (toks) |t| {
        const t_start: usize = t.start;
        const t_end: usize = t_start + t.len;
        if (t_start > cursor) {
            emitCommentInGap(raw, cursor, @min(t_start, raw.len), out_tokens, out_capacity, &total);
        }
        if (t.kind != .eof and t.kind != .newline) {
            const kind: u32 = switch (t.kind) {
                .int_lit, .float_lit, .bool_lit, .bytes_lit => 1,
                .string_lit => 2,
                .sym_lit => 3,
                .ident => 4,
                .verb, .double_colon => 5,
                .adverb_over, .adverb_scan, .adverb_each, .adverb_each_right, .adverb_each_left, .adverb_each_prior => 6,
                .lbrace, .rbrace => 9,
                .lparen, .rparen, .lbracket, .rbracket, .semicolon => 8,
                else => 0,
            };
            if (out_tokens) |dst| {
                if (total < out_capacity) {
                    dst[total] = .{ .kind = kind, .start = @intCast(t_start), .end = @intCast(t_end) };
                }
            }
            total += 1;
        }
        if (t_end > cursor) cursor = @min(t_end, raw.len);
    }
    if (cursor < raw.len) {
        emitCommentInGap(raw, cursor, raw.len, out_tokens, out_capacity, &total);
    }
    return total;
}
