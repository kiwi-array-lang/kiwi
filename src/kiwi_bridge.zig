const std = @import("std");
pub const kiwi_locations = @import("kiwi_options").locations;
const kiwi = @import("kiwi");

// Include the streaming writer in the normal bridge and Python wheel.
comptime {
    _ = kiwi.parquet_writer;
}

const c_alloc = std.heap.c_allocator;
const vegalite_mime: []const u8 = "application/vnd.vegalite.v5+json";
const html_mime: []const u8 = "text/html";

const BridgeHandle = struct {
    budget: kiwi.AccountingAllocator = .init(c_alloc),
    allocator: std.mem.Allocator,
    session: *kiwi.Session,
    ref_count: std.atomic.Value(usize) = .init(1),
    text_buf: std.ArrayListUnmanaged(u8) = .empty,
    display_buf: std.ArrayListUnmanaged(u8) = .empty,
    info_buf: [256]u8 = undefined,
    /// Retains the materialized dense array returned by the most recent `kiwi_get_array`
    /// when a global was a lazy view/range, keeping its borrowed `data` pointer valid.
    pinned_view: ?*kiwi.ObjHeader = null,

    fn retain(self: *BridgeHandle) void {
        _ = self.ref_count.fetchAdd(1, .monotonic);
    }

    fn release(self: *BridgeHandle) void {
        if (self.ref_count.fetchSub(1, .acq_rel) == 1) {
            const alloc = self.allocator;
            self.releasePinned();
            self.text_buf.deinit(alloc);
            self.display_buf.deinit(alloc);
            self.session.destroy();
            c_alloc.destroy(self);
        }
    }

    fn ownerHooks(self: *BridgeHandle) kiwi.arrow.OwnerHooks {
        return .{
            .ctx = @ptrCast(self),
            .retain = retainOpaque,
            .release = releaseOpaque,
        };
    }

    fn retainOpaque(ctx: *anyopaque) void {
        const h: *BridgeHandle = @ptrCast(@alignCast(ctx));
        h.retain();
    }

    fn releaseOpaque(ctx: *anyopaque) void {
        const h: *BridgeHandle = @ptrCast(@alignCast(ctx));
        h.release();
    }

    fn releasePinned(self: *BridgeHandle) void {
        if (self.pinned_view) |hdr| {
            self.session.heap.releaseHeader(hdr);
            self.pinned_view = null;
        }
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

pub const CKiwiTok = kiwi.lexer.SyntaxToken;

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
        error.Cancelled => 12,
    };
}

/// Returns zero when the previous evaluation has no source location.
pub export fn kiwi_error_location(raw: ?*anyopaque, line: *u32, column: *u32) c_int {
    const h: *BridgeHandle = @ptrCast(@alignCast(raw orelse return 0));
    const loc = h.session.vm.errorLocation() orelse return 0;
    line.* = loc.line;
    column.* = loc.column;
    return 1;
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
        12 => "cancelled",
        else => "error",
    };
}

pub export fn kiwi_create(device: c_int) ?*anyopaque {
    return createSession(device, null);
}

/// Serial CPU execution keeps decoder scratch on the session allocator.
pub export fn kiwi_create_limited(max_bytes: usize) ?*anyopaque {
    return createSession(1, max_bytes);
}

pub export fn kiwi_memory_usage(raw: ?*anyopaque, live: *usize, peak: *usize, rejected: *usize) c_int {
    const h: *BridgeHandle = @ptrCast(@alignCast(raw orelse return 0));
    if (h.budget.max_live_bytes == null) return 0;
    const stats = h.budget.snapshot();
    live.* = stats.live_bytes;
    peak.* = stats.peak_bytes;
    rejected.* = stats.oom_reject_count;
    return 1;
}

fn createSession(device: c_int, limit: ?usize) ?*anyopaque {
    const gpu_mode: kiwi.GpuMode = switch (device) {
        1 => .off, // KIWI_DEVICE_CPU
        2 => .metal, // KIWI_DEVICE_GPU (Metal on Apple, CUDA on Linux)
        else => .auto, // KIWI_DEVICE_AUTO
    };
    const h = c_alloc.create(BridgeHandle) catch return null;
    h.* = .{ .allocator = c_alloc, .session = undefined };
    if (limit) |max_bytes| {
        h.budget = .initWithLimit(c_alloc, max_bytes);
        // Avoid retaining large freed scans in the macOS malloc cache.
        if (@import("builtin").os.tag == .macos) h.budget.page_threshold = 1 << 20;
        h.allocator = h.budget.allocator();
    }
    h.session = kiwi.Session.create(h.allocator, .{
        .pool_budget_bytes = if (limit == null) 64 * 1024 * 1024 else 0,
        .max_workers = if (limit == null) kiwi.morsel.defaultWorkerCount() else 0,
        .gpu_mode = gpu_mode,
    }) catch {
        c_alloc.destroy(h);
        return null;
    };
    return @ptrCast(h);
}

pub export fn kiwi_set_cancelled(raw: ?*anyopaque, flag: bool) void {
    const h: *BridgeHandle = @ptrCast(@alignCast(raw orelse return));
    h.session.vm.cancelled.store(flag, .monotonic);
}

pub export fn kiwi_destroy(raw: ?*anyopaque) void {
    const ptr = raw orelse return;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    h.releasePinned();
    h.release();
}

fn appendHtmlEscaped(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), bytes: []const u8) !void {
    for (bytes) |b| {
        switch (b) {
            '&' => try kiwi.render.putBytes(out, alloc, "&amp;"),
            '<' => try kiwi.render.putBytes(out, alloc, "&lt;"),
            '>' => try kiwi.render.putBytes(out, alloc, "&gt;"),
            '"' => try kiwi.render.putBytes(out, alloc, "&quot;"),
            else => try kiwi.render.putByte(out, alloc, b),
        }
    }
}

fn renderTableHtml(h: *BridgeHandle, tbl: *const kiwi.heap.TableObj) !void {
    @branchHint(.cold);
    const alloc = h.allocator;
    const heap = &h.session.heap;
    const kh = tbl.columns.asObj();
    const vh = tbl.values.asObj();
    const ncols = kiwi.array.arrayLen(kh);
    const nrows = kiwi.table.tableRowCount(tbl);
    const max_rows: usize = @min(nrows, 50);

    try kiwi.render.putBytes(&h.display_buf, alloc, "<table style=\"border-collapse:collapse;font-family:ui-monospace,monospace;font-size:12px\"><thead><tr>");
    for (0..ncols) |c| {
        try kiwi.render.putBytes(&h.display_buf, alloc, "<th style=\"border-bottom:1px solid #888;padding:3px 8px;text-align:left\">");
        const k = try kiwi.array.getElement(heap, kh, c);
        defer heap.release(k);
        if (k.isSym()) {
            try appendHtmlEscaped(alloc, &h.display_buf, h.session.symbols.nameOf(k.asSym()));
        } else {
            const ks = try h.session.formatValue(alloc, k);
            defer alloc.free(ks);
            try appendHtmlEscaped(alloc, &h.display_buf, ks);
        }
        try kiwi.render.putBytes(&h.display_buf, alloc, "</th>");
    }
    try kiwi.render.putBytes(&h.display_buf, alloc, "</tr></thead><tbody>");

    const cols = kiwi.array.contiguousSlice(.val, vh).?;
    for (0..max_rows) |r| {
        try kiwi.render.putBytes(&h.display_buf, alloc, "<tr>");
        for (0..ncols) |c| {
            try kiwi.render.putBytes(&h.display_buf, alloc, "<td style=\"padding:2px 8px\">");
            const col_hdr = cols[c].asObj();
            if (col_hdr.kind == .string_array) {
                const sa: *const kiwi.StringArray = @fieldParentPtr("header", col_hdr);
                try appendHtmlEscaped(alloc, &h.display_buf, sa.sliceAt(r));
                try kiwi.render.putBytes(&h.display_buf, alloc, "</td>");
                continue;
            }
            const cell = try kiwi.array.getElement(heap, col_hdr, r);
            defer heap.release(cell);
            if (cell.isObj() and cell.asObj().dtype == .u8 and (cell.asObj().kind == .dense_array or cell.asObj().kind == .strided_view)) {
                const cd = try kiwi.array.ensureDense(heap, @constCast(cell.asObj()));
                defer heap.releaseHeader(&cd.header);
                try appendHtmlEscaped(alloc, &h.display_buf, cd.payloadConst(.u8));
            } else if (cell.isSym()) {
                try appendHtmlEscaped(alloc, &h.display_buf, h.session.symbols.nameOf(cell.asSym()));
            } else {
                const cs = try h.session.formatValue(alloc, cell);
                defer alloc.free(cs);
                try appendHtmlEscaped(alloc, &h.display_buf, cs);
            }
            try kiwi.render.putBytes(&h.display_buf, alloc, "</td>");
        }
        try kiwi.render.putBytes(&h.display_buf, alloc, "</tr>");
    }
    try kiwi.render.putBytes(&h.display_buf, alloc, "</tbody></table>");
    if (nrows > max_rows) {
        try kiwi.render.putBytes(&h.display_buf, alloc, "<div style=\"font-size:11px;opacity:0.7;margin-top:4px\">showing ");
        try kiwi.render.putDecimal(&h.display_buf, alloc, @intCast(max_rows));
        try kiwi.render.putBytes(&h.display_buf, alloc, " of ");
        try kiwi.render.putDecimal(&h.display_buf, alloc, @intCast(nrows));
        try kiwi.render.putBytes(&h.display_buf, alloc, " rows &times; ");
        try kiwi.render.putDecimal(&h.display_buf, alloc, @intCast(ncols));
        try kiwi.render.putBytes(&h.display_buf, alloc, " cols</div>");
    }
    try kiwi.render.putByte(&h.display_buf, alloc, 0);
}

/// Evaluates UTF-8 K source. Writes borrowed views (valid until next `kiwi_eval` / `kiwi_destroy`)
/// into `out` if non-NULL, reusing session-owned buffers with zero per-call FFI heap frees.
pub export fn kiwi_eval(raw: ?*anyopaque, src: ?[*]const u8, len: usize, out: ?*CKiwiResult) c_int {
    return kiwi_eval_tagged(raw, src, len, out, 0);
}

pub export fn kiwi_error_source_id(raw: ?*anyopaque) u32 {
    const h: *BridgeHandle = @ptrCast(@alignCast(raw orelse return 0));
    const loc = h.session.vm.errorLocation() orelse return 0;
    return loc.source_id;
}

// On failure a completed trace is still useful. Reuse its final newline
// as the C terminator so an allocation failure cannot hide earlier output.
fn evalFailure(h: *BridgeHandle, out: ?*CKiwiResult, err: kiwi.KError) c_int {
    const status = errorToStatus(err);
    if (out) |o| {
        o.status = status;
        const lines = h.session.vm.trace_output.items;
        if (lines.len != 0) {
            lines[lines.len - 1] = 0;
            o.echoed = true;
            o.text = lines.ptr;
            o.text_len = lines.len - 1;
        }
    }
    return status;
}

pub export fn kiwi_eval_tagged(
    raw: ?*anyopaque,
    src_ptr: ?[*]const u8,
    src_len: usize,
    out: ?*CKiwiResult,
    source_id: u32,
) c_int {
    if (out) |o| o.* = .{};
    const ptr = raw orelse {
        if (out) |o| o.status = 10;
        return 10;
    };
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    h.releasePinned();
    h.session.vm.trace_output.clearRetainingCapacity();
    h.text_buf.clearRetainingCapacity();
    h.display_buf.clearRetainingCapacity();

    if (kiwi.ast.locations) h.session.vm.location = null;
    const raw_src: []const u8 = if (src_ptr) |p| p[0..src_len] else &.{};
    const trimmed = std.mem.trim(u8, raw_src, " \t\r\n");
    if (trimmed.len == 0 or (trimmed[0] == '/' and std.mem.indexOfScalar(u8, trimmed, '\n') == null)) {
        return 0;
    }

    const val = h.session.vm.evalTagged(raw_src, source_id) catch |err| return evalFailure(h, out, err);
    defer h.session.heap.release(val);

    const echoed = !val.isNil() and kiwi.repl_eval.lineShouldEcho(h.allocator, trimmed);
    const traced = h.session.vm.trace_output.items.len != 0;
    if (!echoed and !traced) return 0;

    // Render into session-owned reusable buffer (null-terminated for C convenience).
    const rendered = h.session.formatTranscript(h.allocator, if (echoed) val else null) catch |err| return evalFailure(h, out, err);
    defer h.allocator.free(rendered);

    h.text_buf.ensureTotalCapacity(h.allocator, rendered.len + 1) catch |err| return evalFailure(h, out, err);
    h.text_buf.appendSliceAssumeCapacity(rendered);
    h.text_buf.appendAssumeCapacity(0);

    var res = CKiwiResult{
        .status = 0,
        .echoed = true,
        .text = h.text_buf.items.ptr,
        .text_len = rendered.len,
    };

    // Detect Vega-Lite JSON spec strings produced by `` `j@dict `` or TableObj for rich display bundles.
    if (!traced and val.isObj()) {
        const hdr = val.asObj();
        if (hdr.kind == .table) {
            const tbl: *const kiwi.heap.TableObj = @fieldParentPtr("header", hdr);
            if (renderTableHtml(h, tbl)) |_| {
                if (h.display_buf.items.len > 1) {
                    res.display_mime = html_mime.ptr;
                    res.display_mime_len = html_mime.len;
                    res.display_data = h.display_buf.items.ptr;
                    res.display_data_len = h.display_buf.items.len - 1;
                }
            } else |_| {
                h.display_buf.clearRetainingCapacity();
            }
        } else if ((hdr.kind == .dense_array or hdr.kind == .strided_view) and hdr.dtype == .u8) {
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
        if (dtype == .bit) {
            const src: [*]const bool = @ptrCast(@alignCast(data_ptr.?));
            const dst = arr.payloadMut(.bit);
            @memset(dst, 0);
            for (0..total) |i| {
                if (src[i]) dst[i >> 6] |= (@as(u64, 1) << @intCast(i & 63));
            }
        } else {
            const nbytes = total * dtype.elemBytes();
            const src: [*]const u8 = @ptrCast(data_ptr.?);
            const dst = arr.rawBytes() + kiwi.heap.dense_payload_offset;
            @memcpy(dst[0..nbytes], src[0..nbytes]);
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

/// Imports an Apache Arrow C Data Interface array or struct (table) into a Kiwi global.
pub export fn kiwi_import_arrow(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    schema_ptr: ?*const kiwi.arrow.ArrowSchema,
    array_ptr: ?*const kiwi.arrow.ArrowArray,
) c_int {
    const ptr = raw orelse return 10;
    if (name_ptr == null or name_len == 0) return 3;
    const schema = schema_ptr orelse return 4;
    const array = array_ptr orelse return 4;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    const sym_id = h.session.symbols.intern(name_ptr.?[0..name_len]) catch |err| return errorToStatus(err);
    h.releasePinned();
    const val = kiwi.arrow.importArray(h.session, schema, array) catch |err| return errorToStatus(err);
    defer h.session.heap.release(val);
    h.session.vm.setGlobal(sym_id, val) catch |err| return errorToStatus(err);
    return 0;
}

/// Imports an Apache Arrow C Stream Interface stream (e.g. DuckDB / Polars / PyArrow Table) into a Kiwi global.
pub export fn kiwi_import_arrow_stream(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    stream_ptr: ?*kiwi.arrow.ArrowArrayStream,
) c_int {
    const ptr = raw orelse return 10;
    if (name_ptr == null or name_len == 0) return 3;
    const stream = stream_ptr orelse return 4;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    const sym_id = h.session.symbols.intern(name_ptr.?[0..name_len]) catch |err| return errorToStatus(err);
    h.releasePinned();
    const val = kiwi.arrow.importStream(h.session, stream) catch |err| return errorToStatus(err);
    defer h.session.heap.release(val);
    h.session.vm.setGlobal(sym_id, val) catch |err| return errorToStatus(err);
    return 0;
}

/// Exports a Kiwi global array or table zero-copy via the Apache Arrow C Data Interface.
/// Exported buffers retain the underlying Kiwi session until `out_array->release` is invoked.
pub export fn kiwi_export_arrow(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    out_schema: ?*kiwi.arrow.ArrowSchema,
    out_array: ?*kiwi.arrow.ArrowArray,
) c_int {
    return exportArrow(raw, name_ptr, name_len, out_schema, out_array, false);
}

pub export fn kiwi_export_arrow_compact(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    out_schema: ?*kiwi.arrow.ArrowSchema,
    out_array: ?*kiwi.arrow.ArrowArray,
) c_int {
    return exportArrow(raw, name_ptr, name_len, out_schema, out_array, true);
}

noinline fn exportArrow(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    out_schema: ?*kiwi.arrow.ArrowSchema,
    out_array: ?*kiwi.arrow.ArrowArray,
    compact: bool,
) c_int {
    if (out_schema) |s| s.* = .{};
    if (out_array) |a| a.* = .{};
    const ptr = raw orelse return 10;
    if (name_ptr == null or name_len == 0) return 3;
    const schema_dst = out_schema orelse return 4;
    const array_dst = out_array orelse return 4;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    const sym_id = h.session.symbols.lookup(name_ptr.?[0..name_len]) orelse return 3;
    if (sym_id >= h.session.vm.globals.items.len) return 3;
    const val = h.session.vm.globals.items[sym_id];
    if (val.isNil() or !val.isObj()) return 2;

    var hooks = h.ownerHooks();
    hooks.compact_symbols = compact;
    kiwi.arrow.exportValue(h.allocator, h.session, hooks, val, null, schema_dst, array_dst) catch |err| return errorToStatus(err);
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

/// Stateless syntax tokenizer returning total token count needed (always writes up to `out_cap`,
/// so callers with a pre-sized buffer lex in a single FFI call and only retry if ret > out_cap).
pub export fn kiwi_tokenize(
    src_ptr: ?[*]const u8,
    src_len: usize,
    out_tokens: ?[*]CKiwiTok,
    out_capacity: usize,
) usize {
    const raw = if (src_ptr) |p| p[0..src_len] else return 0;
    return kiwi.lexer.syntaxTokenize(c_alloc, raw, out_tokens, out_capacity);
}

// ---------------------------------------------------------------------------
// DLPack Zero-Copy N-D Tensor Bridge (CPU, Unified Memory & CUDA/ROCm VRAM)
// ---------------------------------------------------------------------------

pub const DLDevice = extern struct {
    device_type: i32 = 1, // 1=kDLCPU, 2=kDLCUDA, 8=kDLMetal, 10=kDLROCM
    device_id: i32 = 0,
};

pub const DLDataType = extern struct {
    code: u8 = 2, // 0=kDLInt, 1=kDLUInt, 2=kDLFloat, 4=kDLBfloat, 6=kDLBool
    bits: u8 = 32,
    lanes: u16 = 1,
};

pub const DLTensor = extern struct {
    data: ?*anyopaque = null,
    device: DLDevice = .{},
    ndim: i32 = 0,
    dtype: DLDataType = .{},
    shape: ?[*]i64 = null,
    strides: ?[*]i64 = null,
    byte_offset: u64 = 0,
};

pub const DLManagedTensor = extern struct {
    dl_tensor: DLTensor = .{},
    manager_ctx: ?*anyopaque = null,
    deleter: ?*const fn (*DLManagedTensor) callconv(.c) void = null,
};

const DLPackExportBox = struct {
    managed: DLManagedTensor,
    shape: [8]i64,
    handle: *BridgeHandle,
    dense: *kiwi.DenseHeader,
};

fn releaseDLPackExport(m_ptr: *DLManagedTensor) callconv(.c) void {
    const ctx_ptr = m_ptr.manager_ctx orelse return;
    const box: *DLPackExportBox = @ptrCast(@alignCast(ctx_ptr));
    m_ptr.manager_ctx = null;
    const h = box.handle;
    const alloc = h.allocator;
    h.session.heap.releaseHeader(&box.dense.header);
    alloc.destroy(box);
    h.release();
}

pub export fn kiwi_export_dlpack(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    allow_gpu: c_int,
    out_managed: ?*?*DLManagedTensor,
) c_int {
    if (out_managed) |om| om.* = null;
    const ptr = raw orelse return 10;
    const dst_out = out_managed orelse return 4;
    if (name_ptr == null or name_len == 0) return 3;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    const sym_id = h.session.symbols.lookup(name_ptr.?[0..name_len]) orelse return 3;
    if (sym_id >= h.session.vm.globals.items.len) return 3;
    const val = h.session.vm.globals.items[sym_id];
    if (val.isNil() or !val.isObj()) return 2;

    const hdr = val.asObj();
    if (hdr.kind != .dense_array and hdr.kind != .strided_view and hdr.kind != .range_array) return 2;
    const dl_dtype: DLDataType = switch (hdr.dtype) {
        .i8 => .{ .code = 0, .bits = 8, .lanes = 1 },
        .i16 => .{ .code = 0, .bits = 16, .lanes = 1 },
        .i32 => .{ .code = 0, .bits = 32, .lanes = 1 },
        .i64 => .{ .code = 0, .bits = 64, .lanes = 1 },
        .u8 => .{ .code = 1, .bits = 8, .lanes = 1 },
        .f16 => .{ .code = 2, .bits = 16, .lanes = 1 },
        .f32 => .{ .code = 2, .bits = 32, .lanes = 1 },
        .f64 => .{ .code = 2, .bits = 64, .lanes = 1 },
        .bf16 => .{ .code = 4, .bits = 16, .lanes = 1 },
        else => return 2,
    };

    const dense = kiwi.array.ensureDense(&h.session.heap, @constCast(hdr)) catch |err| return errorToStatus(err);
    const box = h.allocator.create(DLPackExportBox) catch {
        h.session.heap.releaseHeader(&dense.header);
        return 11;
    };
    h.retain();

    var data_ptr: ?*anyopaque = null;
    var device = DLDevice{ .device_type = 1, .device_id = 0 };
    if ((comptime kiwi.heap.is_cuda_host) and allow_gpu != 0 and dense.header.flags.gpu_cached) {
        if (kiwi.gpu_cuda.exportResidentDevicePtr(dense)) |info| {
            data_ptr = if (dense.len == 0) null else @ptrFromInt(@as(usize, @intCast(info.dptr)));
            device = .{ .device_type = info.dl_device_type, .device_id = 0 };
        }
    }
    if (device.device_type == 1) {
        dense.syncToHost();
        data_ptr = if (dense.len == 0) null else @ptrCast(@constCast(dense.rawBytesConst() + kiwi.heap.dense_payload_offset));
    }

    var dims_scratch: [1]usize = undefined;
    const dims = dense.dimsSlice(&dims_scratch);
    const ndim: usize = @min(dims.len, 8);
    box.* = .{
        .managed = .{},
        .shape = @splat(0),
        .handle = h,
        .dense = dense,
    };
    for (0..ndim) |i| box.shape[i] = @intCast(dims[i]);
    box.managed = .{
        .dl_tensor = .{
            .data = data_ptr,
            .device = device,
            .ndim = @intCast(ndim),
            .dtype = dl_dtype,
            .shape = &box.shape,
            .strides = null,
            .byte_offset = 0,
        },
        .manager_ctx = @ptrCast(box),
        .deleter = releaseDLPackExport,
    };
    dst_out.* = &box.managed;
    return 0;
}

fn dlDataTypeToKiwi(dt: DLDataType) ?kiwi.DType {
    if (dt.lanes != 1) return null;
    return switch (dt.code) {
        0 => switch (dt.bits) {
            8 => .i8,
            16 => .i16,
            32 => .i32,
            64 => .i64,
            else => null,
        },
        1 => if (dt.bits == 8) .u8 else null,
        2 => switch (dt.bits) {
            16 => .f16,
            32 => .f32,
            64 => .f64,
            else => null,
        },
        4 => if (dt.bits == 16) .bf16 else null,
        6 => if (dt.bits == 8) .bit else null,
        else => null,
    };
}

pub export fn kiwi_import_dlpack(
    raw: ?*anyopaque,
    name_ptr: ?[*]const u8,
    name_len: usize,
    managed_opt: ?*DLManagedTensor,
) c_int {
    const ptr = raw orelse return 10;
    const managed = managed_opt orelse return 4;
    if (name_ptr == null or name_len == 0) return 3;
    const h: *BridgeHandle = @ptrCast(@alignCast(ptr));
    const t = managed.dl_tensor;
    if (t.ndim < 0 or t.ndim > 8) return 5;
    const kdt = dlDataTypeToKiwi(t.dtype) orelse return 2;

    const dev_type = t.device.device_type;
    const is_host_ptr = (dev_type == 1 or dev_type == 3 or dev_type == 8 or dev_type == 11);
    const is_vram_ptr = (comptime kiwi.heap.is_cuda_host) and (dev_type == 2 or dev_type == 10);
    if (!is_host_ptr and !is_vram_ptr) return 9;

    const ndim: usize = @intCast(t.ndim);
    var dims_buf: [8]usize = undefined;
    const total = parseDims(t.shape, ndim, &dims_buf) catch |err| return errorToStatus(err);
    if (total > 0 and t.data == null) return 4;

    var is_compact = true;
    if (ndim > 0 and t.strides != null and total > 1) {
        const st = t.strides.?;
        var expected: i64 = 1;
        var ax = ndim;
        while (ax > 0) {
            ax -= 1;
            const d = dims_buf[ax];
            if (d <= 1) continue;
            if (st[ax] < 0) return 6;
            if (st[ax] != expected) is_compact = false;
            expected *= @intCast(d);
        }
    }
    if (is_vram_ptr and (!is_compact or kdt == .bit or ndim == 0)) return 6;

    const sym_id = h.session.symbols.intern(name_ptr.?[0..name_len]) catch |err| return errorToStatus(err);
    h.releasePinned();

    const base_addr: usize = if (t.data) |dp| @intFromPtr(dp) + @as(usize, @intCast(t.byte_offset)) else 0;

    if (ndim == 0) {
        const sp: [*]const u8 = @ptrFromInt(base_addr);
        const v: kiwi.Value = switch (kdt) {
            .bit => kiwi.Value.fromBool(sp[0] != 0),
            .u8 => kiwi.Value.char(sp[0]),
            .i8 => kiwi.Value.inlineInt(@as(i8, @bitCast(sp[0]))),
            .i16 => kiwi.Value.inlineInt(@as(*align(1) const i16, @ptrCast(sp)).*),
            .i32 => kiwi.Value.inlineInt(@as(*align(1) const i32, @ptrCast(sp)).*),
            .i64 => h.session.heap.intValue(@as(*align(1) const i64, @ptrCast(sp)).*) catch |err| return errorToStatus(err),
            .f16 => kiwi.Value.float32(@floatCast(@as(*align(1) const f16, @ptrCast(sp)).*)),
            .bf16 => kiwi.Value.float32(kiwi.heap.bf16ToF32(@as(*align(1) const u16, @ptrCast(sp)).*)),
            .f32 => kiwi.Value.float32(@as(*align(1) const f32, @ptrCast(sp)).*),
            .f64 => kiwi.Value.float(@as(*align(1) const f64, @ptrCast(sp)).*),
            else => return 2,
        };
        defer h.session.heap.release(v);
        h.session.vm.setGlobal(sym_id, v) catch |err| return errorToStatus(err);
        if (managed.deleter) |del| del(managed);
        return 0;
    }

    const shape_opt: ?[]const usize = if (ndim >= 2) dims_buf[0..ndim] else null;
    const arr = h.session.heap.allocDense(kdt, total, shape_opt) catch |err| return errorToStatus(err);
    errdefer h.session.heap.releaseHeader(&arr.header);

    if (total > 0) {
        if (comptime kiwi.heap.is_cuda_host) {
            if (is_vram_ptr) {
                const g = h.session.vm.ensureGpu() orelse {
                    h.session.heap.releaseHeader(&arr.header);
                    return 9;
                };
                const ok_vram = if (comptime kiwi.gpu.is_tpu) switch (g.backend) {
                    .cuda => |c_ctx| kiwi.gpu_cuda.importFromDevicePtr(c_ctx, arr, @intCast(base_addr), total * kdt.elemBytes(), dev_type == 10),
                    .tpu => false,
                } else kiwi.gpu_cuda.importFromDevicePtr(g, arr, @intCast(base_addr), total * kdt.elemBytes(), dev_type == 10);
                if (!ok_vram) {
                    h.session.heap.releaseHeader(&arr.header);
                    return 9;
                }
            }
        }
        if (is_host_ptr) {
            const src_bytes: [*]const u8 = @ptrFromInt(base_addr);
            if (kdt == .bit) {
                const dst = arr.payloadMut(.bit);
                @memset(dst, 0);
                if (is_compact) {
                    for (src_bytes[0..total], 0..) |b, i| {
                        if (b != 0) dst[i >> 6] |= (@as(u64, 1) << @intCast(i & 63));
                    }
                } else {
                    const st = t.strides.?;
                    var coord: [8]usize = @splat(0);
                    for (0..total) |i| {
                        var off: usize = 0;
                        for (0..ndim) |ax| off += coord[ax] * @as(usize, @intCast(st[ax]));
                        if (src_bytes[off] != 0) dst[i >> 6] |= (@as(u64, 1) << @intCast(i & 63));
                        var ax = ndim;
                        while (ax > 0) {
                            ax -= 1;
                            coord[ax] += 1;
                            if (coord[ax] < dims_buf[ax]) break;
                            coord[ax] = 0;
                        }
                    }
                }
            } else {
                const eb = kdt.elemBytes();
                const dst_bytes = arr.rawBytes() + kiwi.heap.dense_payload_offset;
                if (is_compact) {
                    @memcpy(dst_bytes[0 .. total * eb], src_bytes[0 .. total * eb]);
                } else {
                    const st = t.strides.?;
                    var coord: [8]usize = @splat(0);
                    for (0..total) |i| {
                        var elem_off: usize = 0;
                        for (0..ndim) |ax| elem_off += coord[ax] * @as(usize, @intCast(st[ax]));
                        @memcpy(dst_bytes[i * eb .. (i + 1) * eb], src_bytes[elem_off * eb .. (elem_off + 1) * eb]);
                        var ax = ndim;
                        while (ax > 0) {
                            ax -= 1;
                            coord[ax] += 1;
                            if (coord[ax] < dims_buf[ax]) break;
                            coord[ax] = 0;
                        }
                    }
                }
            }
        }
    }

    const val = kiwi.Value.obj(&arr.header);
    defer h.session.heap.release(val);
    h.session.vm.setGlobal(sym_id, val) catch |err| return errorToStatus(err);
    if (managed.deleter) |del| del(managed);
    return 0;
}
