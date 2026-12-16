const std = @import("std");
pub const kiwi_locations = @import("kiwi_options").locations;
const kiwi = @import("kiwi");

const wasm_alloc = std.heap.wasm_allocator;

// ---------------------------------------------------------------------------
// 1. Browser Shell Wasm ABI (`experimental/kiwi-zig-vm-wasm-webgpu-new`)
// ---------------------------------------------------------------------------

var g_session: ?*kiwi.Session = null;
var g_pinned_view: ?*kiwi.ObjHeader = null;
var g_last_val: kiwi.Value = kiwi.Value.nil();
var g_last_echo: bool = false;
var g_last_help: bool = false;
var g_last_rendered: []u8 = &.{};
var g_last_err: []const u8 = &.{};
var g_last_display_mime: []const u8 = &.{};
var g_last_display_data: []u8 = &.{};

// Fixed scratch arena for JS input strings and syntax token arrays (`kiwi_reset_input_arena`)
var g_input_arena_buf: [256 * 1024]u8 = undefined;
var g_input_arena_off: usize = 0;

fn releasePinnedSlot(sess: *kiwi.Session, slot: *?*kiwi.ObjHeader) void {
    if (slot.*) |hdr| {
        sess.heap.releaseHeader(hdr);
        slot.* = null;
    }
}

fn clearLastOutputs() void {
    if (g_session) |s| {
        releasePinnedSlot(s, &g_pinned_view);
        s.heap.release(g_last_val);
        s.vm.trace_output.clearRetainingCapacity();
    }
    g_last_val = kiwi.Value.nil();
    g_last_echo = false;
    g_last_help = false;
    if (g_last_rendered.len != 0) {
        wasm_alloc.free(g_last_rendered);
        g_last_rendered = &.{};
    }
    if (g_last_display_data.len != 0) {
        wasm_alloc.free(g_last_display_data);
        g_last_display_data = &.{};
    }
    g_last_display_mime = &.{};
    g_last_err = &.{};
}

pub export fn kiwi_init(_device: i32) i32 {
    _ = _device;
    kiwi_deinit();
    g_session = kiwi.Session.create(wasm_alloc, .{ .pool_budget_bytes = 4 * 1024 * 1024 }) catch {
        g_last_err = "OutOfMemory";
        return -1;
    };
    g_input_arena_off = 0;
    return 0;
}

pub export fn kiwi_deinit() void {
    clearLastOutputs();
    if (g_session) |s| {
        s.destroy();
        g_session = null;
    }
    g_input_arena_off = 0;
}

pub export fn kiwi_reset_input_arena() void {
    g_input_arena_off = 0;
}

pub export fn kiwi_alloc_bytes(size: usize, align_bytes: usize) usize {
    const a: usize = if (align_bytes == 0) 1 else align_bytes;
    const aligned = std.mem.alignForward(usize, g_input_arena_off, a);
    if (aligned + size <= g_input_arena_buf.len) {
        g_input_arena_off = aligned + size;
        return @intFromPtr(&g_input_arena_buf[aligned]);
    }
    const slice = wasm_alloc.alloc(u8, size) catch return 0;
    return @intFromPtr(slice.ptr);
}

/// Browser-only opt-in. Other Wasm clients retain canonical result text.
pub export fn kiwi_set_display_size(width: usize, height: usize) void {
    const s = g_session orelse return;
    s.vm.display_tables = width != 0 and height != 0;
    s.vm.display_size = if (s.vm.display_tables) .{ .width = width, .height = height } else null;
}

pub export fn kiwi_eval(src_ptr: [*]const u8, src_len: usize) i32 {
    return kiwi_eval_tagged(src_ptr, src_len, 0);
}

pub export fn kiwi_eval_tagged(src_ptr: [*]const u8, src_len: usize, source_id: u32) i32 {
    const s = g_session orelse {
        if (kiwi_init(0) != 0) return -1;
        return kiwi_eval_tagged(src_ptr, src_len, source_id);
    };
    clearLastOutputs();

    const raw = src_ptr[0..src_len];
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0 or (trimmed[0] == '/' and std.mem.indexOfScalar(u8, trimmed, '\n') == null)) {
        g_last_echo = false;
        return 0;
    }
    if (std.mem.eql(u8, trimmed, "\\h")) {
        g_last_help = true;
        g_last_echo = true;
        return 0;
    }

    const val = s.vm.evalTagged(raw, source_id) catch |err| {
        g_last_err = @errorName(err);
        return -1;
    };
    g_last_val = val;
    g_last_echo = !val.isNil() and kiwi.repl_eval.lineShouldEcho(wasm_alloc, trimmed);

    // Detect Vega-Lite JSON spec strings produced by `` `j@dict `` for live chart rendering
    if (g_last_echo and s.vm.trace_output.items.len == 0 and val.isObj()) {
        const hdr = val.asObj();
        if ((hdr.kind == .dense_array or hdr.kind == .strided_view) and hdr.dtype == .u8) {
            if (kiwi.array.ensureDense(&s.heap, @constCast(hdr))) |dense| {
                defer s.heap.releaseHeader(&dense.header);
                const bytes = dense.payloadConst(.u8);
                if (std.mem.indexOf(u8, bytes, "vega-lite") != null and bytes.len > 2 and bytes[0] == '{') {
                    if (wasm_alloc.dupe(u8, bytes)) |copy| {
                        g_last_display_data = copy;
                        g_last_display_mime = "application/vnd.vegalite.v5+json";
                    } else |_| {}
                }
            } else |_| {}
        }
    }
    return 0;
}

pub export fn kiwi_last_echo_value() i32 {
    if (g_session) |s| if (s.vm.trace_output.items.len != 0) return 1;
    return if (g_last_echo) 1 else 0;
}

/// Returns `0` so `kiwi_wasm_runtime.js` renders all values via `kiwi_render_last_value()`.
pub export fn kiwi_last_kind() i32 {
    return 0;
}

pub export fn kiwi_render_last_value() i32 {
    const s = g_session orelse {
        g_last_err = "NotInitialized";
        return -1;
    };
    if (g_last_rendered.len != 0) {
        wasm_alloc.free(g_last_rendered);
        g_last_rendered = &.{};
    }
    if (g_last_help) {
        g_last_rendered = wasm_alloc.dupe(u8, kiwi.repl_eval.repl_refcard) catch {
            g_last_err = "OutOfMemory";
            return -1;
        };
        return 0;
    }
    if (g_last_display_mime.len != 0) {
        g_last_rendered = wasm_alloc.dupe(u8, "<vega-lite>") catch {
            g_last_err = "OutOfMemory";
            return -1;
        };
        return 0;
    }
    g_last_rendered = s.formatTranscript(wasm_alloc, if (g_last_echo or s.vm.trace_output.items.len == 0) g_last_val else null) catch |err| {
        g_last_err = @errorName(err);
        return -1;
    };
    return 0;
}

pub export fn kiwi_last_rendered_ptr() usize {
    return if (g_last_rendered.len == 0) 0 else @intFromPtr(g_last_rendered.ptr);
}

pub export fn kiwi_last_rendered_len() usize {
    return g_last_rendered.len;
}

fn lastLocation() kiwi.ast.Location {
    if (g_last_err.len == 0) return .{ .line = 0, .column = 0 };
    if (g_session) |s| if (s.vm.errorLocation()) |loc| return loc;
    return .{ .line = 0, .column = 0 };
}

pub export fn kiwi_error_line() u32 {
    return lastLocation().line;
}

pub export fn kiwi_error_byte_column() u32 {
    return lastLocation().column;
}

pub export fn kiwi_error_source_id() u32 {
    return lastLocation().source_id;
}

pub export fn kiwi_last_error_ptr() usize {
    return if (g_last_err.len == 0) 0 else @intFromPtr(g_last_err.ptr);
}

pub export fn kiwi_last_error_len() usize {
    return g_last_err.len;
}

pub export fn kiwi_last_display_mime_ptr() usize {
    return if (g_last_display_mime.len == 0) 0 else @intFromPtr(g_last_display_mime.ptr);
}

pub export fn kiwi_last_display_mime_len() usize {
    return g_last_display_mime.len;
}

pub export fn kiwi_last_display_data_ptr() usize {
    return if (g_last_display_data.len == 0) 0 else @intFromPtr(g_last_display_data.ptr);
}

pub export fn kiwi_last_display_data_len() usize {
    return g_last_display_data.len;
}

/// Syntax highlighter backed directly by `kiwi.lexer.syntaxTokenize` for the web REPL transcript.
/// Kind IDs match `web/index.html`: 1=number, 2=string, 3=symbol, 4=ident, 5=verb, 6=adverb, 7=comment, 8=punct, 9=lambda.
pub export fn kiwi_syntax_tokenize(src_ptr: [*]const u8, src_len: usize, out_ptr: usize, cap: u32) u32 {
    const dst: ?[*]kiwi.lexer.SyntaxToken = if (out_ptr == 0 or cap == 0) null else @ptrFromInt(out_ptr);
    const total = kiwi.lexer.syntaxTokenize(wasm_alloc, src_ptr[0..src_len], dst, cap);
    return if (dst == null) @intCast(total) else @intCast(@min(total, cap));
}

// ---------------------------------------------------------------------------
// 2. Multi-Session Handle API (for direct JS / embedder consumers)
// ---------------------------------------------------------------------------

const WasmHandle = struct {
    budget: kiwi.AccountingAllocator = .init(wasm_alloc),
    session: *kiwi.Session,
    pinned_view: ?*kiwi.ObjHeader = null,
    last_out: []u8 = &.{},
    last_err: []const u8 = &.{},
};

pub export fn kiwi_alloc(len: usize) ?[*]u8 {
    if (len == 0) return null;
    const slice = wasm_alloc.alloc(u8, len) catch return null;
    return slice.ptr;
}

pub export fn kiwi_free(ptr: ?[*]u8, len: usize) void {
    const p = ptr orelse return;
    if (len == 0) return;
    wasm_alloc.free(p[0..len]);
}

fn createWasmSession(limit: ?usize) ?*anyopaque {
    const handle = wasm_alloc.create(WasmHandle) catch return null;
    handle.* = .{ .session = undefined };
    const alloc = if (limit) |max_bytes| blk: {
        handle.budget = .initWithLimit(wasm_alloc, max_bytes);
        break :blk handle.budget.allocator();
    } else wasm_alloc;
    const s = kiwi.Session.create(alloc, .{
        .pool_budget_bytes = if (limit != null) 0 else 4 * 1024 * 1024,
    }) catch {
        wasm_alloc.destroy(handle);
        return null;
    };
    handle.session = s;
    return @ptrCast(handle);
}

pub export fn kiwi_session_new() ?*anyopaque {
    return createWasmSession(null);
}

pub export fn kiwi_session_new_limited(max_bytes: usize) ?*anyopaque {
    return createWasmSession(max_bytes);
}

pub export fn kiwi_session_free(raw: ?*anyopaque) void {
    const ptr = raw orelse return;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    releasePinnedSlot(handle.session, &handle.pinned_view);
    if (handle.last_out.len != 0) wasm_alloc.free(handle.last_out);
    handle.session.destroy();
    wasm_alloc.destroy(handle);
}

pub export fn kiwi_session_eval(raw: ?*anyopaque, src_ptr: [*]const u8, src_len: usize) i32 {
    return kiwi_session_eval_tagged(raw, src_ptr, src_len, 0);
}

pub export fn kiwi_session_eval_tagged(raw: ?*anyopaque, src_ptr: [*]const u8, src_len: usize, source_id: u32) i32 {
    const ptr = raw orelse return -1;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    releasePinnedSlot(handle.session, &handle.pinned_view);
    if (handle.last_out.len != 0) {
        wasm_alloc.free(handle.last_out);
        handle.last_out = &.{};
    }
    handle.last_err = &.{};

    const outcome = kiwi.repl_eval.evalLineTagged(wasm_alloc, handle.session, src_ptr[0..src_len], source_id) catch {
        handle.last_err = "OutOfMemory";
        return -@as(i32, @intCast(handle.last_err.len + 1));
    };
    switch (outcome) {
        .empty, .quit => return 0,
        .ok => |text| {
            handle.last_out = text;
            return @intCast(text.len);
        },
        .err => |name| {
            handle.last_err = name;
            return -@as(i32, @intCast(name.len + 1));
        },
    }
}

pub export fn kiwi_trace_ptr(raw: ?*anyopaque) usize {
    const target = resolveWasmSession(raw) orelse return 0;
    const lines = target.sess.vm.trace_output.items;
    return if (lines.len == 0) 0 else @intFromPtr(lines.ptr);
}

pub export fn kiwi_trace_len(raw: ?*anyopaque) usize {
    const target = resolveWasmSession(raw) orelse return 0;
    return target.sess.vm.trace_output.items.len;
}

fn sessionLastLocation(raw: ?*anyopaque) kiwi.ast.Location {
    const ptr = raw orelse return .{ .line = 0, .column = 0 };
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    if (handle.last_err.len == 0) return .{ .line = 0, .column = 0 };
    if (handle.session.vm.errorLocation()) |loc| return loc;
    return .{ .line = 0, .column = 0 };
}

pub export fn kiwi_session_error_line(raw: ?*anyopaque) u32 {
    return sessionLastLocation(raw).line;
}

pub export fn kiwi_session_error_byte_column(raw: ?*anyopaque) u32 {
    return sessionLastLocation(raw).column;
}

pub export fn kiwi_session_error_source_id(raw: ?*anyopaque) u32 {
    return sessionLastLocation(raw).source_id;
}

pub export fn kiwi_session_memory_live(raw: ?*anyopaque) usize {
    const ptr = raw orelse return 0;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    if (handle.budget.max_live_bytes == null) return 0;
    return handle.budget.snapshot().live_bytes;
}

pub export fn kiwi_session_memory_peak(raw: ?*anyopaque) usize {
    const ptr = raw orelse return 0;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    if (handle.budget.max_live_bytes == null) return 0;
    return handle.budget.snapshot().peak_bytes;
}

pub export fn kiwi_session_memory_rejected(raw: ?*anyopaque) usize {
    const ptr = raw orelse return 0;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    if (handle.budget.max_live_bytes == null) return 0;
    return handle.budget.snapshot().oom_reject_count;
}

pub export fn kiwi_result_ptr(raw: ?*anyopaque) [*]const u8 {
    const ptr = raw orelse return "".ptr;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    if (handle.last_err.len != 0) return handle.last_err.ptr;
    return handle.last_out.ptr;
}

pub export fn kiwi_result_len(raw: ?*anyopaque) usize {
    const ptr = raw orelse return 0;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    if (handle.last_err.len != 0) return handle.last_err.len;
    return handle.last_out.len;
}

// ---------------------------------------------------------------------------
// 3. Zero-Copy Wasm Binary & Typed-Array ABI (Browser / WebGPU / Node / Edge)
//    Accepts `raw = null` (0 in JS) for singleton `kiwi_init` session or a
//    `kiwi_session_new` handle pointer.
// ---------------------------------------------------------------------------

/// 48-byte (`12 x u32`) zero-copy view descriptor in 32-bit Wasm linear memory.
pub const WasmArrayView = extern struct {
    dtype: u32 = 0, // kiwi_dtype_t (0=bool/bit, 1=u8, 2=i32, 3=i64, 4=f32, 5=f64, 6=i8, 7=i16, 8=f16, 9=bf16)
    data_ptr: u32 = 0, // byte offset in wasm.memory.buffer
    len: u32 = 0, // logical element count
    ndim: u32 = 0, // rank (1..8)
    dims: [8]u32 = @splat(0),
};

const ResolvedWasmSession = struct {
    sess: *kiwi.Session,
    pin: *?*kiwi.ObjHeader,
};

fn resolveWasmSession(raw: ?*anyopaque) ?ResolvedWasmSession {
    if (raw) |p| {
        const h: *WasmHandle = @ptrCast(@alignCast(p));
        return .{ .sess = h.session, .pin = &h.pinned_view };
    }
    if (g_session == null) {
        if (kiwi_init(0) != 0) return null;
    }
    return .{ .sess = g_session.?, .pin = &g_pinned_view };
}

// Optional host entropy without adding imports to freestanding modules.
pub export fn kiwi_session_seed(raw: ?*anyopaque, seed: u64) void {
    const target = resolveWasmSession(raw) orelse return;
    target.sess.vm.prng = .init(seed);
}

fn cDtypeToKiwi(c_dtype: i32) ?kiwi.DType {
    return switch (c_dtype) {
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
        else => null,
    };
}

fn parseWasmDims(dims_ptr: ?[*]const u32, ndim: usize, out_dims: *[8]usize) ?usize {
    if (ndim == 0 or ndim > 8) return null;
    const raw = dims_ptr orelse return null;
    var total: usize = 1;
    for (0..ndim) |i| {
        const d: usize = raw[i];
        total = std.math.mul(usize, total, d) catch return null;
        out_dims[i] = d;
    }
    return total;
}

/// Pre-allocates an uninitialized dense global array/buffer (`u8` for Parquet/IPC/safetensors bytes,
/// `f32`/`f64`/`i32`/... for typed tensors) in Wasm linear memory, binds it to `name`, and returns
/// the direct payload byte offset (`0` on error) so JS writes into `wasm.memory.buffer` with zero extra copy.
pub export fn kiwi_wasm_alloc_global(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    c_dtype: i32,
    dims_ptr: ?[*]const u32,
    ndim: usize,
) usize {
    const rs = resolveWasmSession(raw) orelse return 0;
    if (name_ptr == null or name_len == 0) return 0;
    const dt = cDtypeToKiwi(c_dtype) orelse return 0;
    var dims_buf: [8]usize = undefined;
    const total = parseWasmDims(dims_ptr, ndim, &dims_buf) orelse return 0;

    const sym_id = rs.sess.symbols.intern(name_ptr.?[0..name_len]) catch return 0;
    releasePinnedSlot(rs.sess, rs.pin);

    const shape_opt: ?[]const usize = if (ndim >= 2) dims_buf[0..ndim] else null;
    const arr = rs.sess.heap.allocDense(dt, total, shape_opt) catch return 0;
    const val = kiwi.Value.obj(&arr.header);
    defer rs.sess.heap.release(val);
    rs.sess.vm.setGlobal(sym_id, val) catch return 0;
    return @intFromPtr(arr.rawBytes() + kiwi.heap.dense_payload_offset);
}

/// Copies a JS typed array (`u32` dims) or scalar (`ndim == 0`) from linear memory into global `name`.
pub export fn kiwi_wasm_set_array(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    c_dtype: i32,
    data_ptr: ?[*]const u8,
    dims_ptr: ?[*]const u32,
    ndim: usize,
) i32 {
    const rs = resolveWasmSession(raw) orelse return 10;
    if (name_ptr == null or name_len == 0) return 3;
    const sym_id = rs.sess.symbols.intern(name_ptr.?[0..name_len]) catch return 11;
    releasePinnedSlot(rs.sess, rs.pin);

    if (ndim == 0) {
        const dp = data_ptr orelse return 4;
        const v: kiwi.Value = switch (c_dtype) {
            0 => kiwi.Value.fromBool(dp[0] != 0),
            1 => kiwi.Value.char(dp[0]),
            2 => kiwi.Value.inlineInt(@as(*align(1) const i32, @ptrCast(dp)).*),
            3 => rs.sess.heap.intValue(@as(*align(1) const i64, @ptrCast(dp)).*) catch return 11,
            4 => kiwi.Value.float32(@as(*align(1) const f32, @ptrCast(dp)).*),
            5 => kiwi.Value.float(@as(*align(1) const f64, @ptrCast(dp)).*),
            6 => kiwi.Value.inlineInt(@as(i8, @bitCast(dp[0]))),
            7 => kiwi.Value.inlineInt(@as(*align(1) const i16, @ptrCast(dp)).*),
            else => return 2,
        };
        defer rs.sess.heap.release(v);
        rs.sess.vm.setGlobal(sym_id, v) catch return 11;
        return 0;
    }

    const dt = cDtypeToKiwi(c_dtype) orelse return 2;
    var dims_buf: [8]usize = undefined;
    const total = parseWasmDims(dims_ptr, ndim, &dims_buf) orelse return 5;
    if (total > 0 and data_ptr == null) return 4;

    const shape_opt: ?[]const usize = if (ndim >= 2) dims_buf[0..ndim] else null;
    const arr = rs.sess.heap.allocDense(dt, total, shape_opt) catch return 11;
    errdefer rs.sess.heap.releaseHeader(&arr.header);

    if (total > 0) {
        if (dt == .bit) {
            const dst = arr.payloadMut(.bit);
            @memset(dst, 0);
            for (data_ptr.?[0..total], 0..) |b, i| {
                if (b != 0) dst[i >> 6] |= (@as(u64, 1) << @intCast(i & 63));
            }
        } else {
            const nbytes = total * dt.elemBytes();
            @memcpy((arr.rawBytes() + kiwi.heap.dense_payload_offset)[0..nbytes], data_ptr.?[0..nbytes]);
        }
    }
    const val = kiwi.Value.obj(&arr.header);
    defer rs.sess.heap.release(val);
    rs.sess.vm.setGlobal(sym_id, val) catch return 11;
    return 0;
}

/// Zero-copy view of a dense numeric/byte/bit global array in Wasm linear memory.
/// Materializes lazy views/ranges into a session-pinned dense buffer valid until the next eval/mutation.
pub export fn kiwi_wasm_get_array(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    out_view: ?*WasmArrayView,
) i32 {
    if (out_view) |o| o.* = .{};
    const rs = resolveWasmSession(raw) orelse return 10;
    const dst = out_view orelse return 4;
    if (name_ptr == null or name_len == 0) return 3;
    const sym_id = rs.sess.symbols.lookup(name_ptr.?[0..name_len]) orelse return 3;
    if (sym_id >= rs.sess.vm.globals.items.len) return 3;
    const val = rs.sess.vm.globals.items[sym_id];
    if (val.isNil() or !val.isObj()) return 2;

    const hdr = val.asObj();
    if (hdr.kind != .dense_array and hdr.kind != .strided_view and hdr.kind != .range_array) return 2;
    const c_dtype: u32 = switch (hdr.dtype) {
        .bit => 0,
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

    const dense = kiwi.array.ensureDense(&rs.sess.heap, @constCast(hdr)) catch return 11;
    releasePinnedSlot(rs.sess, rs.pin);
    rs.pin.* = &dense.header;

    var dims_buf: [1]usize = undefined;
    const dims = dense.dimsSlice(&dims_buf);
    var view = WasmArrayView{
        .dtype = c_dtype,
        .data_ptr = if (dense.len == 0) 0 else @intCast(@intFromPtr(dense.rawBytesConst() + kiwi.heap.dense_payload_offset)),
        .len = @intCast(dense.len),
        .ndim = @intCast(@min(dims.len, 8)),
    };
    for (0..view.ndim) |i| view.dims[i] = @intCast(dims[i]);
    dst.* = view;
    return 0;
}
