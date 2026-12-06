const std = @import("std");
const kiwi = @import("kiwi");

const wasm_alloc = std.heap.wasm_allocator;

// ---------------------------------------------------------------------------
// 1. Browser Shell Wasm ABI (`experimental/kiwi-zig-vm-wasm-webgpu-new`)
// ---------------------------------------------------------------------------

var g_session: ?*kiwi.Session = null;
var g_last_val: kiwi.Value = kiwi.Value.nil();
var g_last_echo: bool = false;
var g_last_rendered: []u8 = &.{};
var g_last_err: []const u8 = &.{};
var g_last_display_mime: []const u8 = &.{};
var g_last_display_data: []u8 = &.{};

// Fixed scratch arena for JS input strings and syntax token arrays (`kiwi_reset_input_arena`)
var g_input_arena_buf: [256 * 1024]u8 = undefined;
var g_input_arena_off: usize = 0;

fn clearLastOutputs() void {
    if (g_session) |s| {
        s.heap.release(g_last_val);
    }
    g_last_val = kiwi.Value.nil();
    g_last_echo = false;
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

pub export fn kiwi_eval(src_ptr: [*]const u8, src_len: usize) i32 {
    const s = g_session orelse {
        if (kiwi_init(0) != 0) return -1;
        return kiwi_eval(src_ptr, src_len);
    };
    clearLastOutputs();

    const raw = src_ptr[0..src_len];
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0 or (trimmed[0] == '/' and std.mem.indexOfScalar(u8, trimmed, '\n') == null)) {
        g_last_echo = false;
        return 0;
    }

    const val = s.eval(trimmed) catch |err| {
        g_last_err = @errorName(err);
        return -1;
    };
    g_last_val = val;
    g_last_echo = !val.isNil() and kiwi.repl_eval.lineShouldEcho(wasm_alloc, trimmed);

    // Detect Vega-Lite JSON spec strings produced by `` `j@dict `` for live chart rendering
    if (g_last_echo and val.isObj()) {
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
    return if (g_last_echo) 1 else 0;
}

/// Returns `0` so `kiwi_wasm_runtime.js` renders all values canonically via `kiwi_render_last_value()`.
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
    if (g_last_display_mime.len != 0) {
        g_last_rendered = wasm_alloc.dupe(u8, "<vega-lite>") catch {
            g_last_err = "OutOfMemory";
            return -1;
        };
        return 0;
    }
    g_last_rendered = s.formatValue(wasm_alloc, g_last_val) catch |err| {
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

const SyntaxToken = extern struct {
    kind: u32,
    start: u32,
    end: u32,
};

/// Syntax highlighter backed directly by `kiwi.lexer` for the web REPL transcript.
/// Kind IDs match `web/index.html`: 1=number, 2=string, 3=symbol, 4=ident, 5=verb, 6=adverb, 7=comment, 8=punct, 9=lambda.
pub export fn kiwi_syntax_tokenize(src_ptr: [*]const u8, src_len: usize, out_ptr: usize, cap: u32) u32 {
    const src = src_ptr[0..src_len];
    const toks = kiwi.lexer.tokenize(wasm_alloc, src) catch return 0;
    defer wasm_alloc.free(toks);

    // Count non-eof/non-newline tokens
    var total: u32 = 0;
    for (toks) |t| {
        if (t.kind != .eof and t.kind != .newline) total += 1;
    }
    if (out_ptr == 0 or cap == 0) return total;

    const dst: [*]SyntaxToken = @ptrFromInt(out_ptr);
    var written: u32 = 0;
    for (toks) |t| {
        if (t.kind == .eof or t.kind == .newline) continue;
        if (written >= cap) break;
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
        dst[written] = .{
            .kind = kind,
            .start = t.start,
            .end = t.start + t.len,
        };
        written += 1;
    }
    return written;
}

// ---------------------------------------------------------------------------
// 2. Multi-Session Handle API (for direct JS / embedder consumers)
// ---------------------------------------------------------------------------

const WasmHandle = struct {
    session: *kiwi.Session,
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

pub export fn kiwi_session_new() ?*anyopaque {
    const handle = wasm_alloc.create(WasmHandle) catch return null;
    const s = kiwi.Session.create(wasm_alloc, .{ .pool_budget_bytes = 4 * 1024 * 1024 }) catch {
        wasm_alloc.destroy(handle);
        return null;
    };
    handle.* = .{ .session = s };
    return @ptrCast(handle);
}

pub export fn kiwi_session_free(raw: ?*anyopaque) void {
    const ptr = raw orelse return;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    if (handle.last_out.len != 0) wasm_alloc.free(handle.last_out);
    handle.session.destroy();
    wasm_alloc.destroy(handle);
}

pub export fn kiwi_session_eval(raw: ?*anyopaque, src_ptr: [*]const u8, src_len: usize) i32 {
    const ptr = raw orelse return -1;
    const handle: *WasmHandle = @ptrCast(@alignCast(ptr));
    if (handle.last_out.len != 0) {
        wasm_alloc.free(handle.last_out);
        handle.last_out = &.{};
    }
    handle.last_err = &.{};

    const outcome = kiwi.repl_eval.evalLine(wasm_alloc, handle.session, src_ptr[0..src_len]) catch {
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
