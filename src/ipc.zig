const std = @import("std");
const builtin = @import("builtin");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const table_mod = @import("table.zig");
const session_mod = @import("session.zig");
const arrow_mod = @import("arrow.zig");
const accounting = @import("accounting_allocator.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const DType = heap_mod.DType;
const Heap = heap_mod.Heap;
const DenseHeader = heap_mod.DenseHeader;
const TableObj = heap_mod.TableObj;
const Session = session_mod.Session;

// ---------------------------------------------------------------------------
// Minimal Zero-Dep FlatBuffer Reader & Compression Helpers (ZSTD + LZ4 Frame)
// ---------------------------------------------------------------------------

inline fn readLe(comptime T: type, bytes: []const u8, off: usize) KError!T {
    const n = @sizeOf(T);
    if (off + n > bytes.len) return error.Parse;
    return std.mem.readInt(T, bytes[off..][0..n], .little);
}

const FbTable = struct {
    buf: []const u8,
    pos: usize,

    fn fromRoot(buf: []const u8) KError!FbTable {
        const root = try readLe(u32, buf, 0);
        if (root >= buf.len) return error.Parse;
        return .{ .buf = buf, .pos = root };
    }

    fn fieldOffset(self: FbTable, slot: usize) KError!?usize {
        const vtable_rel = try readLe(i32, self.buf, self.pos);
        const vtable_i = @as(i64, @intCast(self.pos)) - @as(i64, vtable_rel);
        if (vtable_i < 0) return error.Parse;
        const vtable: usize = @intCast(vtable_i);
        const vtable_len = try readLe(u16, self.buf, vtable);
        const entry_off = 4 + slot * 2;
        if (entry_off + 2 > vtable_len) return null;
        const rel = try readLe(u16, self.buf, vtable + entry_off);
        if (rel == 0) return null;
        const abs = self.pos + rel;
        if (abs >= self.buf.len) return error.Parse;
        return abs;
    }

    fn readScalar(self: FbTable, comptime T: type, slot: usize, default: T) KError!T {
        const off = (try self.fieldOffset(slot)) orelse return default;
        if (comptime T == bool) return (try readLe(u8, self.buf, off)) != 0;
        return readLe(T, self.buf, off);
    }

    fn readTable(self: FbTable, slot: usize) KError!?FbTable {
        const off = (try self.fieldOffset(slot)) orelse return null;
        const rel = try readLe(u32, self.buf, off);
        const target = off + rel;
        if (target >= self.buf.len) return error.Parse;
        return .{ .buf = self.buf, .pos = target };
    }

    fn readString(self: FbTable, slot: usize) KError![]const u8 {
        const off = (try self.fieldOffset(slot)) orelse return "";
        const rel = try readLe(u32, self.buf, off);
        const target = off + rel;
        const len = try readLe(u32, self.buf, target);
        const start = target + 4;
        if (start + len > self.buf.len) return error.Parse;
        return self.buf[start .. start + len];
    }

    const VecHeader = struct {
        len: usize,
        data_pos: usize,
    };

    fn readVector(self: FbTable, slot: usize) KError!?VecHeader {
        const off = (try self.fieldOffset(slot)) orelse return null;
        const rel = try readLe(u32, self.buf, off);
        const target = off + rel;
        const len = try readLe(u32, self.buf, target);
        return .{ .len = len, .data_pos = target + 4 };
    }

    fn readVectorTable(self: FbTable, vec: VecHeader, idx: usize) KError!FbTable {
        const elem_off = vec.data_pos + idx * 4;
        const rel = try readLe(u32, self.buf, elem_off);
        const target = elem_off + rel;
        if (target >= self.buf.len) return error.Parse;
        return .{ .buf = self.buf, .pos = target };
    }
};

// Runtime zero-dep `dlopen("libzstd")` fast path (same pattern as `blas.zig`), with automatic
// pure-Zig `std.compress.zstd` fallback on Wasm or systems without `libzstd`.
const ZstdDecompressFn = *const fn (*anyopaque, usize, *const anyopaque, usize) callconv(.c) usize;
const ZstdGetFrameSizeFn = *const fn (*const anyopaque, usize) callconv(.c) u64;
const ZstdIsErrorFn = *const fn (usize) callconv(.c) c_uint;

const ZstdSyms = struct {
    decompress: ?ZstdDecompressFn = null,
    get_frame_size: ?ZstdGetFrameSizeFn = null,
    is_error: ?ZstdIsErrorFn = null,
};

var zstd_init_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=loading, 2=ready
var zstd_cached: ZstdSyms = .{};

fn loadZstd() *const ZstdSyms {
    if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return &zstd_cached;
    if (zstd_init_state.load(.acquire) == 2) return &zstd_cached;
    if (zstd_init_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        const candidates: []const [*:0]const u8 = if (comptime builtin.os.tag == .macos) &.{
            "/opt/homebrew/lib/libzstd.1.dylib",
            "/usr/local/lib/libzstd.1.dylib",
            "libzstd.1.dylib",
            "libzstd.dylib",
        } else &.{
            "libzstd.so.1",
            "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
            "/usr/lib/aarch64-linux-gnu/libzstd.so.1",
            "/usr/lib64/libzstd.so.1",
            "libzstd.so",
        };
        for (candidates) |path| {
            if (std.c.dlopen(path, .{ .LAZY = true })) |h| {
                const dec = std.c.dlsym(h, "ZSTD_decompress");
                const gfs = std.c.dlsym(h, "ZSTD_getFrameContentSize");
                const ise = std.c.dlsym(h, "ZSTD_isError");
                if (dec != null and gfs != null and ise != null) {
                    zstd_cached = .{
                        .decompress = @ptrCast(@alignCast(dec.?)),
                        .get_frame_size = @ptrCast(@alignCast(gfs.?)),
                        .is_error = @ptrCast(@alignCast(ise.?)),
                    };
                    break;
                }
            }
        }
        zstd_init_state.store(2, .release);
        return &zstd_cached;
    }
    while (zstd_init_state.load(.acquire) != 2) std.atomic.spinLoopHint();
    return &zstd_cached;
}

fn decompressZstdFallback(alloc: std.mem.Allocator, src: []const u8, known_len: ?usize) KError![]u8 {
    @branchHint(.cold);
    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    if (known_len) |kl| out.ensureTotalCapacity(kl) catch {};
    var in: std.Io.Reader = .fixed(src);
    var dec: std.compress.zstd.Decompress = .init(&in, &.{}, .{});
    _ = dec.reader.streamRemaining(&out.writer) catch return error.Parse;
    return out.toOwnedSlice() catch return error.OutOfMemory;
}

pub fn decompressZstdKnown(alloc: std.mem.Allocator, src: []const u8, known_len: ?usize) KError![]u8 {
    if (src.len == 0) return alloc.alloc(u8, 0);
    if (comptime builtin.os.tag != .freestanding and builtin.os.tag != .windows) {
        const syms = loadZstd();
        if (syms.decompress) |zdec| {
            const gfs = syms.get_frame_size.?;
            const is_err = syms.is_error.?;
            const frame_sz = gfs(src.ptr, src.len);
            const target_opt: ?usize = if (frame_sz < std.math.maxInt(u64) - 2)
                @intCast(frame_sz)
            else
                known_len;
            if (target_opt) |cap| {
                const out = try alloc.alloc(u8, cap);
                errdefer alloc.free(out);
                const ret = zdec(out.ptr, cap, src.ptr, src.len);
                if (is_err(ret) == 0) {
                    if (ret == cap) return out;
                    const shrunk = try alloc.realloc(out, ret);
                    return shrunk;
                }
                alloc.free(out);
            }
        }
    }
    return @call(.never_inline, decompressZstdFallback, .{ alloc, src, known_len });
}

pub fn decompressZstd(alloc: std.mem.Allocator, src: []const u8) KError![]u8 {
    return decompressZstdKnown(alloc, src, null);
}

/// Pure-Zig zero-dep LZ4 Frame decompressor (used by Arrow IPC `LZ4_FRAME` body compression).
pub fn decompressLz4Frame(alloc: std.mem.Allocator, src: []const u8) KError![]u8 {
    if (src.len < 7) return error.Parse;
    if (try readLe(u32, src, 0) != 0x184D2204) return error.Parse;
    const flg = src[4];
    const has_content_size = (flg & 0x08) != 0;
    const has_block_checksum = (flg & 0x10) != 0;
    const has_dict_id = (flg & 0x01) != 0;
    var pos: usize = 6;
    if (has_content_size) pos += 8;
    if (has_dict_id) pos += 4;
    pos += 1; // header checksum byte
    if (pos > src.len) return error.Parse;

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(alloc);

    while (pos + 4 <= src.len) {
        const blk_hdr = try readLe(u32, src, pos);
        pos += 4;
        if (blk_hdr == 0) break; // EndMark
        const is_uncompressed = (blk_hdr & 0x80000000) != 0;
        const blk_size: usize = blk_hdr & 0x7FFFFFFF;
        if (pos + blk_size > src.len) return error.Parse;
        const blk = src[pos .. pos + blk_size];
        pos += blk_size;
        if (has_block_checksum) pos += 4;

        if (is_uncompressed) {
            try out.appendSlice(alloc, blk);
        } else {
            var bi: usize = 0;
            while (bi < blk.len) {
                const token = blk[bi];
                bi += 1;
                var lit_len: usize = token >> 4;
                if (lit_len == 15) {
                    while (bi < blk.len) {
                        const add = blk[bi];
                        bi += 1;
                        lit_len += add;
                        if (add != 255) break;
                    }
                }
                if (bi + lit_len > blk.len) return error.Parse;
                try out.appendSlice(alloc, blk[bi .. bi + lit_len]);
                bi += lit_len;
                if (bi >= blk.len) break;
                if (bi + 2 > blk.len) return error.Parse;
                const match_off: usize = @as(usize, blk[bi]) | (@as(usize, blk[bi + 1]) << 8);
                bi += 2;
                if (match_off == 0 or match_off > out.items.len) return error.Parse;
                var match_len: usize = (token & 0x0F) + 4;
                if ((token & 0x0F) == 15) {
                    while (bi < blk.len) {
                        const add = blk[bi];
                        bi += 1;
                        match_len += add;
                        if (add != 255) break;
                    }
                }
                try out.ensureUnusedCapacity(alloc, match_len);
                for (0..match_len) |_| {
                    const b = out.items[out.items.len - match_off];
                    out.appendAssumeCapacity(b);
                }
            }
        }
    }
    return out.toOwnedSlice(alloc);
}

// ---------------------------------------------------------------------------
// Arrow IPC Reader (`fromipc`: auto-detects ARROW1 File/Feather v2 & Stream)
// ---------------------------------------------------------------------------

const IpcFieldKind = enum {
    null_type,
    bool_type,
    i8_t,
    i16_t,
    i32_t,
    i64_t,
    u8_t,
    u16_t,
    u32_t,
    u64_t,
    f16_t,
    f32_t,
    f64_t,
    date32_t,
    date64_t,
    time32_t,
    time64_t,
    utf8_t,
    large_utf8_t,
    utf8_view_t,
};

const IpcField = struct {
    name: []const u8,
    kind: IpcFieldKind,
    has_dict: bool = false,
    dict_id: i64 = 0,
    dict_idx_kind: IpcFieldKind = .i32_t,
};

fn parseIntKind(tbl: FbTable) KError!IpcFieldKind {
    const bw = try tbl.readScalar(i32, 0, 32);
    const signed = try tbl.readScalar(bool, 1, true);
    return switch (bw) {
        8 => if (signed) .i8_t else .u8_t,
        16 => if (signed) .i16_t else .u16_t,
        32 => if (signed) .i32_t else .u32_t,
        64 => if (signed) .i64_t else .u64_t,
        else => error.Unsupported,
    };
}

fn parseField(ft: FbTable) KError!IpcField {
    const name = try ft.readString(0);
    const type_type = try ft.readScalar(u8, 2, 0);
    const type_tbl = try ft.readTable(3);

    const kind: IpcFieldKind = switch (type_type) {
        1 => .null_type,
        2 => try parseIntKind(type_tbl orelse return error.Parse),
        3 => blk: {
            const p = try (type_tbl orelse return error.Parse).readScalar(i16, 0, 1);
            break :blk switch (p) {
                0 => .f16_t,
                1 => .f32_t,
                2 => .f64_t,
                else => return error.Unsupported,
            };
        },
        4, 5 => .utf8_t,
        6 => .bool_type,
        8 => blk: {
            const u = try (type_tbl orelse return error.Parse).readScalar(i16, 0, 0);
            break :blk if (u == 0) .date32_t else .date64_t;
        },
        9 => blk: {
            const bw = try (type_tbl orelse return error.Parse).readScalar(i32, 1, 32);
            break :blk if (bw == 32) .time32_t else .time64_t;
        },
        10, 18 => .time64_t,
        19, 20 => .large_utf8_t,
        23, 24 => .utf8_view_t,
        else => return error.Unsupported,
    };

    var out = IpcField{ .name = name, .kind = kind };
    if (try ft.readTable(4)) |dict_tbl| {
        out.has_dict = true;
        out.dict_id = try dict_tbl.readScalar(i64, 0, 0);
        if (try dict_tbl.readTable(1)) |idx_t| {
            out.dict_idx_kind = try parseIntKind(idx_t);
        }
    }
    return out;
}

const IpcBufferDesc = struct {
    offset: usize,
    length: usize,
};

const IpcNodeDesc = struct {
    length: usize,
    null_count: usize,
};

noinline fn decodeBodyBuffer(
    alloc: std.mem.Allocator,
    body: []const u8,
    desc: IpcBufferDesc,
    codec: ?i8,
    owned_list: *std.ArrayListUnmanaged([]u8),
) KError![]const u8 {
    if (desc.length == 0) return &.{};
    if (desc.offset + desc.length > body.len) return error.Parse;
    const raw = body[desc.offset .. desc.offset + desc.length];
    const c = codec orelse return raw;
    if (raw.len < 8) return error.Parse;
    const uncomp_len = try readLe(i64, raw, 0);
    if (uncomp_len == -1) return raw[8..]; // explicitly uncompressed
    const payload = raw[8..];
    const dec = switch (c) {
        0 => try decompressLz4Frame(alloc, payload),
        1 => try decompressZstdKnown(alloc, payload, if (uncomp_len >= 0) @intCast(uncomp_len) else null),
        else => return error.Unsupported,
    };
    errdefer alloc.free(dec);
    try owned_list.append(alloc, dec);
    return dec;
}

fn kindToArrowFmt(k: IpcFieldKind) [*:0]const u8 {
    return switch (k) {
        .null_type => "n",
        .bool_type => "b",
        .i8_t => "c",
        .i16_t => "s",
        .i32_t => "i",
        .i64_t => "l",
        .u8_t => "C",
        .u16_t => "S",
        .u32_t => "I",
        .u64_t => "L",
        .f16_t => "e",
        .f32_t => "f",
        .f64_t => "g",
        .date32_t => "tdD",
        .date64_t => "tdm",
        .time32_t => "tts",
        .time64_t => "tsn:",
        .utf8_t => "u",
        .large_utf8_t => "U",
        .utf8_view_t => "vu",
    };
}

fn decodeColumnFromBatch(
    alloc: std.mem.Allocator,
    session: *Session,
    field: IpcField,
    node: IpcNodeDesc,
    buf_descs: []const IpcBufferDesc,
    buf_idx: *usize,
    var_counts: []const i64,
    var_idx: *usize,
    body: []const u8,
    codec: ?i8,
) KError!Value {
    var owned: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned.items) |b| alloc.free(b);
        owned.deinit(alloc);
    }

    // Build an ArrowSchema + ArrowArray pointing into decoded buffers and reuse `arrow_mod.importArray`!
    var ptrs: std.ArrayListUnmanaged(?*const anyopaque) = .empty;
    defer ptrs.deinit(alloc);

    if (field.kind == .null_type) {
        // 0 buffers in Arrow IPC for Null type
    } else if (field.kind == .utf8_t or field.kind == .large_utf8_t) {
        if (buf_idx.* + 3 > buf_descs.len) return error.Parse;
        for (0..3) |k| {
            const b = try decodeBodyBuffer(alloc, body, buf_descs[buf_idx.* + k], codec, &owned);
            try ptrs.append(alloc, if (b.len > 0) @ptrCast(b.ptr) else null);
        }
        buf_idx.* += 3;
    } else if (field.kind == .utf8_view_t) {
        const extra: usize = if (var_idx.* < var_counts.len) blk: {
            const c = var_counts[var_idx.*];
            var_idx.* += 1;
            break :blk if (c > 0) @intCast(c) else 0;
        } else 0;
        const total_bufs = 2 + extra;
        if (buf_idx.* + total_bufs > buf_descs.len) return error.Parse;
        for (0..total_bufs) |k| {
            const b = try decodeBodyBuffer(alloc, body, buf_descs[buf_idx.* + k], codec, &owned);
            try ptrs.append(alloc, if (b.len > 0) @ptrCast(b.ptr) else null);
        }
        buf_idx.* += total_bufs;
    } else {
        if (buf_idx.* + 2 > buf_descs.len) return error.Parse;
        for (0..2) |k| {
            const b = try decodeBodyBuffer(alloc, body, buf_descs[buf_idx.* + k], codec, &owned);
            try ptrs.append(alloc, if (b.len > 0) @ptrCast(b.ptr) else null);
        }
        buf_idx.* += 2;
    }

    const sc = arrow_mod.ArrowSchema{ .format = kindToArrowFmt(field.kind), .name = "" };
    const ar = arrow_mod.ArrowArray{
        .length = @intCast(node.length),
        .null_count = @intCast(node.null_count),
        .offset = 0,
        .n_buffers = @intCast(ptrs.items.len),
        .n_children = 0,
        .buffers = if (ptrs.items.len > 0) ptrs.items.ptr else null,
    };
    return arrow_mod.importArray(session, &sc, &ar);
}

fn readIdxByKind(fmt: []const u8, data_ptr: [*]const u8, pos: usize) KError!usize {
    const v: i64 = if (std.mem.eql(u8, fmt, "c"))
        @as([*]const i8, @ptrCast(data_ptr))[pos]
    else if (std.mem.eql(u8, fmt, "C"))
        data_ptr[pos]
    else if (std.mem.eql(u8, fmt, "s"))
        @as([*]const i16, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "S"))
        @as([*]const u16, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "i"))
        @as([*]const i32, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "I"))
        @as([*]const u32, @ptrCast(@alignCast(data_ptr)))[pos]
    else if (std.mem.eql(u8, fmt, "l"))
        @as([*]const i64, @ptrCast(@alignCast(data_ptr)))[pos]
    else
        return error.Unsupported;
    if (v < 0) return error.Domain;
    return @intCast(v);
}

noinline fn parseRecordBatchMeta(
    alloc: std.mem.Allocator,
    rb: FbTable,
    nodes_out: *std.ArrayListUnmanaged(IpcNodeDesc),
    bufs_out: *std.ArrayListUnmanaged(IpcBufferDesc),
    var_out: *std.ArrayListUnmanaged(i64),
) KError!?i8 {
    nodes_out.clearRetainingCapacity();
    bufs_out.clearRetainingCapacity();
    var_out.clearRetainingCapacity();

    if (try rb.readVector(1)) |nv| {
        try nodes_out.ensureTotalCapacity(alloc, nv.len);
        for (0..nv.len) |i| {
            const p = nv.data_pos + i * 16;
            const len = try readLe(i64, rb.buf, p);
            const nc = try readLe(i64, rb.buf, p + 8);
            if (len < 0 or nc < 0) return error.Parse;
            nodes_out.appendAssumeCapacity(.{ .length = @intCast(len), .null_count = @intCast(nc) });
        }
    }
    if (try rb.readVector(2)) |bv| {
        try bufs_out.ensureTotalCapacity(alloc, bv.len);
        for (0..bv.len) |i| {
            const p = bv.data_pos + i * 16;
            const off = try readLe(i64, rb.buf, p);
            const len = try readLe(i64, rb.buf, p + 8);
            if (off < 0 or len < 0) return error.Parse;
            bufs_out.appendAssumeCapacity(.{ .offset = @intCast(off), .length = @intCast(len) });
        }
    }
    if (try rb.readVector(4)) |vv| {
        try var_out.ensureTotalCapacity(alloc, vv.len);
        for (0..vv.len) |i| {
            var_out.appendAssumeCapacity(try readLe(i64, rb.buf, vv.data_pos + i * 8));
        }
    }
    if (try rb.readTable(3)) |comp| {
        const codec = try comp.readScalar(i8, 0, 0);
        return codec;
    }
    return null;
}

const BatchRef = struct {
    meta: []const u8,
    body: []const u8,
    row_offset: usize,
    num_rows: usize,
};

fn fieldTargetDType(f: IpcField, has_nulls: bool) DType {
    if (f.has_dict) return .sym;
    return switch (f.kind) {
        .bool_type => .bit,
        .i8_t => if (has_nulls) .i64 else .i8,
        .i16_t => if (has_nulls) .i64 else .i16,
        .i32_t, .date32_t, .time32_t => if (has_nulls) .i64 else .i32,
        .u8_t => if (has_nulls) .i64 else .u8,
        .i64_t, .date64_t, .time64_t, .u16_t, .u32_t, .u64_t => .i64,
        .f16_t => .f16,
        .f32_t => .f32,
        .f64_t => .f64,
        .utf8_t, .large_utf8_t, .utf8_view_t, .null_type => .val,
    };
}

noinline fn parseSchemaFields(alloc: std.mem.Allocator, sch: FbTable, fields: *std.ArrayListUnmanaged(IpcField)) KError!void {
    const fv = (try sch.readVector(1)) orelse return error.Parse;
    fields.clearRetainingCapacity();
    try fields.ensureTotalCapacity(alloc, fv.len);
    for (0..fv.len) |i| {
        const ft = try sch.readVectorTable(fv, i);
        fields.appendAssumeCapacity(try parseField(ft));
    }
}

noinline fn decodeDictBatch(
    alloc: std.mem.Allocator,
    session: *Session,
    msg: FbTable,
    body: []const u8,
    fields: []const IpcField,
    dict_map: *std.AutoHashMapUnmanaged(i64, []u32),
) KError!void {
    const heap = &session.heap;
    const db = (try msg.readTable(2)) orelse return error.Parse;
    const dict_id = try db.readScalar(i64, 0, 0);
    const rb = (try db.readTable(1)) orelse return error.Parse;
    const is_delta = try db.readScalar(bool, 2, false);

    var nodes: std.ArrayListUnmanaged(IpcNodeDesc) = .empty;
    defer nodes.deinit(alloc);
    var bufs: std.ArrayListUnmanaged(IpcBufferDesc) = .empty;
    defer bufs.deinit(alloc);
    var var_counts: std.ArrayListUnmanaged(i64) = .empty;
    defer var_counts.deinit(alloc);
    const codec = try parseRecordBatchMeta(alloc, rb, &nodes, &bufs, &var_counts);
    if (nodes.items.len < 1) return error.Parse;

    var val_kind: IpcFieldKind = .utf8_t;
    for (fields) |f| {
        if (f.has_dict and f.dict_id == dict_id) {
            val_kind = f.kind;
            break;
        }
    }
    var bi: usize = 0;
    var vi: usize = 0;
    const val_arr = try decodeColumnFromBatch(
        alloc,
        session,
        .{ .name = "", .kind = val_kind },
        nodes.items[0],
        bufs.items,
        &bi,
        var_counts.items,
        &vi,
        body,
        codec,
    );
    defer heap.release(val_arr);
    const n = array_mod.arrayLen(val_arr.asObj());
    const prev = if (is_delta) dict_map.get(dict_id) else null;
    const base_len: usize = if (prev) |p| p.len else 0;
    const syms = try alloc.alloc(u32, base_len + n);
    errdefer alloc.free(syms);
    if (prev) |p| @memcpy(syms[0..base_len], p);
    for (0..n) |i| {
        const e = try array_mod.getElement(heap, val_arr.asObj(), i);
        defer heap.release(e);
        if (table_mod.isArray(e) and e.asObj().dtype == .u8) {
            const ed = try array_mod.ensureDense(heap, @constCast(e.asObj()));
            defer heap.releaseHeader(&ed.header);
            syms[base_len + i] = try session.symbols.intern(ed.payloadConst(.u8));
        } else if (e.isChar()) {
            const c = [_]u8{e.asChar()};
            syms[base_len + i] = try session.symbols.intern(&c);
        } else {
            syms[base_len + i] = try session.symbols.intern("");
        }
    }
    if (dict_map.fetchRemove(dict_id)) |old| alloc.free(old.value);
    try dict_map.put(alloc, dict_id, syms);
}

noinline fn collectMessageMeta(
    alloc: std.mem.Allocator,
    session: *Session,
    meta: []const u8,
    body: []const u8,
    fields: *std.ArrayListUnmanaged(IpcField),
    dict_map: *std.AutoHashMapUnmanaged(i64, []u32),
    batches: *std.ArrayListUnmanaged(BatchRef),
    col_has_nulls: *std.ArrayListUnmanaged(bool),
    total_rows: *usize,
) KError!void {
    const msg = try FbTable.fromRoot(meta);
    const hdr_type = try msg.readScalar(u8, 1, 0);
    switch (hdr_type) {
        1 => { // Schema
            const sch = (try msg.readTable(2)) orelse return error.Parse;
            try parseSchemaFields(alloc, sch, fields);
            col_has_nulls.clearRetainingCapacity();
            try col_has_nulls.appendNTimes(alloc, false, fields.items.len);
        },
        2 => try decodeDictBatch(alloc, session, msg, body, fields.items, dict_map),
        3 => { // RecordBatch (record slice + scan null counts without touching body bytes)
            if (fields.items.len == 0) return error.Parse;
            const rb = (try msg.readTable(2)) orelse return error.Parse;
            const len_i = try rb.readScalar(i64, 0, 0);
            if (len_i < 0) return error.Parse;
            const nrows: usize = @intCast(len_i);
            if (try rb.readVector(1)) |nv| {
                const lim = @min(nv.len, col_has_nulls.items.len);
                for (0..lim) |ci| {
                    const nc = try readLe(i64, rb.buf, nv.data_pos + ci * 16 + 8);
                    if (nc > 0) col_has_nulls.items[ci] = true;
                }
            }
            try batches.append(alloc, .{
                .meta = meta,
                .body = body,
                .row_offset = total_rows.*,
                .num_rows = nrows,
            });
            total_rows.* += nrows;
        },
        else => {},
    }
}

fn collectFileBlock(
    alloc: std.mem.Allocator,
    session: *Session,
    bytes: []const u8,
    blk_pos: usize,
    fields: *std.ArrayListUnmanaged(IpcField),
    dict_map: *std.AutoHashMapUnmanaged(i64, []u32),
    batches: *std.ArrayListUnmanaged(BatchRef),
    col_has_nulls: *std.ArrayListUnmanaged(bool),
    total_rows: *usize,
) KError!void {
    const off_i = try readLe(i64, bytes, blk_pos);
    const meta_len_i = try readLe(i32, bytes, blk_pos + 8);
    const body_len_i = try readLe(i64, bytes, blk_pos + 16);
    if (off_i < 0 or meta_len_i <= 0 or body_len_i < 0) return error.Parse;
    var p: usize = @intCast(off_i);
    const meta_end = p + @as(usize, @intCast(meta_len_i));
    const body_len: usize = @intCast(body_len_i);
    if (meta_end + body_len > bytes.len) return error.Parse;

    const w0 = try readLe(u32, bytes, p);
    p += 4;
    var fb_len: u32 = w0;
    if (w0 == 0xFFFFFFFF) {
        fb_len = try readLe(u32, bytes, p);
        p += 4;
    }
    if (p + fb_len > meta_end) return error.Parse;
    const meta = bytes[p .. p + fb_len];
    const body = bytes[meta_end .. meta_end + body_len];
    try collectMessageMeta(alloc, session, meta, body, fields, dict_map, batches, col_has_nulls, total_rows);
}

const DecodeColMode = enum { all, non_heap, heap_only };

noinline fn writeFixedColInto(
    dst: *DenseHeader,
    f: IpcField,
    node: IpcNodeDesc,
    val_b: []const u8,
    data_b: []const u8,
    row_off: usize,
    dict_map: *const std.AutoHashMapUnmanaged(i64, []u32),
    empty_sym: u32,
) KError!void {
    const n = node.length;
    if (n == 0) return;
    const has_valid = val_b.len > 0 and node.null_count > 0;
    const dt = dst.header.dtype;

    if (f.has_dict) {
        const lut = dict_map.get(f.dict_id) orelse return error.Parse;
        const out = dst.payloadMut(.sym)[row_off .. row_off + n];
        const fmt = std.mem.span(kindToArrowFmt(f.dict_idx_kind));
        for (0..n) |i| {
            const valid = !has_valid or ((val_b[i >> 3] >> @intCast(i & 7)) & 1) != 0;
            if (!valid) {
                out[i] = empty_sym;
            } else {
                const di = try readIdxByKind(fmt, data_b.ptr, i);
                if (di >= lut.len) return error.Index;
                out[i] = lut[di];
            }
        }
        return;
    }

    // Fast bulk @memcpy path on little-endian when batch has no nulls and exact matching dtype
    if (!has_valid and comptime builtin.cpu.arch.endian() == .little) {
        const can_memcpy = (f.kind == .i8_t and dt == .i8) or
            (f.kind == .i16_t and dt == .i16) or
            ((f.kind == .i32_t or f.kind == .time32_t) and dt == .i32) or
            (f.kind == .u8_t and dt == .u8) or
            ((f.kind == .i64_t or f.kind == .time64_t) and dt == .i64) or
            (f.kind == .f16_t and dt == .f16) or
            (f.kind == .f32_t and dt == .f32) or
            (f.kind == .f64_t and dt == .f64);
        if (can_memcpy) {
            const eb = dt.elemBytes();
            const nbytes = n * eb;
            if (nbytes > data_b.len) return error.Parse;
            const dst_bytes = (dst.rawBytes() + heap_mod.dense_payload_offset)[row_off * eb .. (row_off + n) * eb];
            @memcpy(dst_bytes, data_b[0..nbytes]);
            return;
        }
        if (f.kind == .bool_type and (row_off & 63) == 0) {
            const copy_bytes = (n + 7) / 8;
            if (copy_bytes > data_b.len) return error.Parse;
            const bdst = std.mem.sliceAsBytes(dst.payloadMut(.bit)[row_off >> 6 ..]);
            @memcpy(bdst[0..copy_bytes], data_b[0..copy_bytes]);
            const tail: u6 = @intCast(n & 7);
            if (tail != 0) bdst[copy_bytes - 1] &= (@as(u8, 1) << @intCast(tail)) - 1;
            return;
        }
    }

    switch (f.kind) {
        .bool_type => {
            if ((n + 7) / 8 > data_b.len) return error.Parse;
            const bdst = dst.payloadMut(.bit);
            for (0..n) |i| {
                const valid = !has_valid or ((val_b[i >> 3] >> @intCast(i & 7)) & 1) != 0;
                if (valid and ((data_b[i >> 3] >> @intCast(i & 7)) & 1) != 0) {
                    const r = row_off + i;
                    bdst[r >> 6] |= (@as(u64, 1) << @intCast(r & 63));
                }
            }
        },
        .i8_t, .u8_t, .i16_t, .u16_t, .i32_t, .u32_t, .i64_t, .u64_t, .date32_t, .date64_t, .time32_t, .time64_t => {
            for (0..n) |i| {
                const valid = !has_valid or ((val_b[i >> 3] >> @intCast(i & 7)) & 1) != 0;
                const r = row_off + i;
                if (!valid) {
                    if (dt == .i64) dst.payloadMut(.i64)[r] = value_mod.int_null;
                    continue;
                }
                const v: i64 = switch (f.kind) {
                    .i8_t => @as(i8, @bitCast(data_b[i])),
                    .u8_t => data_b[i],
                    .i16_t => std.mem.readInt(i16, data_b[i * 2 ..][0..2], .little),
                    .u16_t => std.mem.readInt(u16, data_b[i * 2 ..][0..2], .little),
                    .i32_t, .time32_t => std.mem.readInt(i32, data_b[i * 4 ..][0..4], .little),
                    .date32_t => @as(i64, std.mem.readInt(i32, data_b[i * 4 ..][0..4], .little)) - arrow_mod.unix_to_k2000_days,
                    .u32_t => std.mem.readInt(u32, data_b[i * 4 ..][0..4], .little),
                    .i64_t, .time64_t => std.mem.readInt(i64, data_b[i * 8 ..][0..8], .little),
                    .date64_t => @divFloor(std.mem.readInt(i64, data_b[i * 8 ..][0..8], .little), 86_400_000) - arrow_mod.unix_to_k2000_days,
                    .u64_t => @bitCast(std.mem.readInt(u64, data_b[i * 8 ..][0..8], .little)),
                    else => unreachable,
                };
                switch (dt) {
                    .i8 => dst.payloadMut(.i8)[r] = @intCast(v),
                    .u8 => dst.payloadMut(.u8)[r] = @intCast(v),
                    .i16 => dst.payloadMut(.i16)[r] = @intCast(v),
                    .i32 => dst.payloadMut(.i32)[r] = @intCast(v),
                    .i64 => dst.payloadMut(.i64)[r] = v,
                    else => return error.Type,
                }
            }
        },
        .f16_t => {
            const out = dst.payloadMut(.f16)[row_off .. row_off + n];
            for (0..n) |i| {
                const valid = !has_valid or ((val_b[i >> 3] >> @intCast(i & 7)) & 1) != 0;
                out[i] = if (valid) @bitCast(std.mem.readInt(u16, data_b[i * 2 ..][0..2], .little)) else std.math.nan(f16);
            }
        },
        .f32_t => {
            const out = dst.payloadMut(.f32)[row_off .. row_off + n];
            for (0..n) |i| {
                const valid = !has_valid or ((val_b[i >> 3] >> @intCast(i & 7)) & 1) != 0;
                out[i] = if (valid) @bitCast(std.mem.readInt(u32, data_b[i * 4 ..][0..4], .little)) else std.math.nan(f32);
            }
        },
        .f64_t => {
            const out = dst.payloadMut(.f64)[row_off .. row_off + n];
            for (0..n) |i| {
                const valid = !has_valid or ((val_b[i >> 3] >> @intCast(i & 7)) & 1) != 0;
                out[i] = if (valid) @bitCast(std.mem.readInt(u64, data_b[i * 8 ..][0..8], .little)) else std.math.nan(f64);
            }
        },
        else => return error.Unsupported,
    }
}

noinline fn decodeBatchInto(
    alloc: std.mem.Allocator,
    session_opt: ?*Session,
    empty_sym: u32,
    fields: []const IpcField,
    dict_map: *std.AutoHashMapUnmanaged(i64, []u32),
    batch: BatchRef,
    vslots: []Value,
    mode: DecodeColMode,
    bit_on_main: bool,
) KError!void {
    const msg = try FbTable.fromRoot(batch.meta);
    const rb = (try msg.readTable(2)) orelse return error.Parse;

    var nodes: std.ArrayListUnmanaged(IpcNodeDesc) = .empty;
    defer nodes.deinit(alloc);
    var bufs: std.ArrayListUnmanaged(IpcBufferDesc) = .empty;
    defer bufs.deinit(alloc);
    var var_counts: std.ArrayListUnmanaged(i64) = .empty;
    defer var_counts.deinit(alloc);
    const codec = try parseRecordBatchMeta(alloc, rb, &nodes, &bufs, &var_counts);
    if (nodes.items.len < fields.len) return error.Parse;

    var owned: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned.items) |b| alloc.free(b);
        owned.deinit(alloc);
    }

    var bi: usize = 0;
    var vi: usize = 0;
    for (fields, 0..) |f, ci| {
        const dt = vslots[ci].asObj().dtype;
        const is_heap_col = (dt == .val) or (dt == .bit and bit_on_main);
        const buf_step: usize = if (f.has_dict) 2 else switch (f.kind) {
            .null_type => 0,
            .utf8_t, .large_utf8_t => 3,
            .utf8_view_t => blk: {
                const extra: usize = if (vi < var_counts.items.len and var_counts.items[vi] > 0) @intCast(var_counts.items[vi]) else 0;
                break :blk 2 + extra;
            },
            else => 2,
        };
        const var_step: usize = if (!f.has_dict and f.kind == .utf8_view_t and vi < var_counts.items.len) 1 else 0;

        if ((mode == .non_heap and is_heap_col) or (mode == .heap_only and !is_heap_col)) {
            bi += buf_step;
            vi += var_step;
            continue;
        }

        if (dt == .val) {
            const sess = session_opt orelse return error.Internal;
            const batch_col = try decodeColumnFromBatch(alloc, sess, f, nodes.items[ci], bufs.items, &bi, var_counts.items, &vi, batch.body, codec);
            defer sess.heap.release(batch_col);
            const src_d: *DenseHeader = @fieldParentPtr("header", batch_col.asObj());
            const dst_d: *DenseHeader = @fieldParentPtr("header", vslots[ci].asObj());
            const src_vals = src_d.payloadMut(.val);
            const dst_vals = dst_d.payloadMut(.val)[batch.row_offset .. batch.row_offset + src_vals.len];
            // Transfer ownership from temporary batch array directly into pre-allocated target column
            @memcpy(dst_vals, src_vals);
            @memset(src_vals, Value.nil());
        } else {
            if (bi + 2 > bufs.items.len) return error.Parse;
            const val_b = try decodeBodyBuffer(alloc, batch.body, bufs.items[bi], codec, &owned);
            const data_b = try decodeBodyBuffer(alloc, batch.body, bufs.items[bi + 1], codec, &owned);
            bi += 2;
            const dst_d: *DenseHeader = @fieldParentPtr("header", vslots[ci].asObj());
            try writeFixedColInto(dst_d, f, nodes.items[ci], val_b, data_b, batch.row_offset, dict_map, empty_sym);
            for (owned.items) |b| alloc.free(b);
            owned.clearRetainingCapacity();
        }
    }
}

/// Decodes an Arrow IPC File (Feather v2 `ARROW1`) or Arrow IPC Stream (`0xFFFFFFFF`) into a Kiwi `TableObj`.
/// Pre-allocates flat columns in O(N) (zero multi-batch O(N^2) concatenation) and decodes RecordBatches in parallel.
pub fn decodeIpc(session: *Session, bytes: []const u8) KError!Value {
    const alloc = session.allocator;
    const heap = &session.heap;
    if (bytes.len < 8) return error.Parse;

    var fields: std.ArrayListUnmanaged(IpcField) = .empty;
    defer fields.deinit(alloc);
    var dict_map: std.AutoHashMapUnmanaged(i64, []u32) = .empty;
    defer {
        var it = dict_map.valueIterator();
        while (it.next()) |sl| alloc.free(sl.*);
        dict_map.deinit(alloc);
    }
    var batches: std.ArrayListUnmanaged(BatchRef) = .empty;
    defer batches.deinit(alloc);
    var col_has_nulls: std.ArrayListUnmanaged(bool) = .empty;
    defer col_has_nulls.deinit(alloc);
    var total_rows: usize = 0;

    const is_file = bytes.len >= 16 and std.mem.eql(u8, bytes[0..6], "ARROW1") and
        std.mem.eql(u8, bytes[bytes.len - 6 ..], "ARROW1");

    if (is_file) {
        const footer_len = try readLe(i32, bytes, bytes.len - 10);
        if (footer_len <= 0 or @as(usize, @intCast(footer_len)) + 10 + 8 > bytes.len) return error.Parse;
        const footer_start = bytes.len - 10 - @as(usize, @intCast(footer_len));
        const footer_bytes = bytes[footer_start .. bytes.len - 10];
        const footer = try FbTable.fromRoot(footer_bytes);
        const sch = (try footer.readTable(1)) orelse return error.Parse;
        try parseSchemaFields(alloc, sch, &fields);
        try col_has_nulls.appendNTimes(alloc, false, fields.items.len);

        if (try footer.readVector(2)) |dvec| {
            for (0..dvec.len) |i| {
                try collectFileBlock(alloc, session, bytes, footer_start + dvec.data_pos + i * 24, &fields, &dict_map, &batches, &col_has_nulls, &total_rows);
            }
        }
        if (try footer.readVector(3)) |rvec| {
            try batches.ensureTotalCapacity(alloc, rvec.len);
            for (0..rvec.len) |i| {
                try collectFileBlock(alloc, session, bytes, footer_start + rvec.data_pos + i * 24, &fields, &dict_map, &batches, &col_has_nulls, &total_rows);
            }
        }
    } else {
        var pos: usize = 0;
        while (pos + 4 <= bytes.len) {
            const w0 = try readLe(u32, bytes, pos);
            pos += 4;
            var meta_len: u32 = w0;
            if (w0 == 0xFFFFFFFF) {
                if (pos + 4 > bytes.len) break;
                meta_len = try readLe(u32, bytes, pos);
                pos += 4;
            }
            if (meta_len == 0) break;
            if (pos + meta_len > bytes.len) return error.Parse;
            const meta = bytes[pos .. pos + meta_len];
            pos += meta_len;

            const msg = try FbTable.fromRoot(meta);
            const body_len_i = try msg.readScalar(i64, 3, 0);
            if (body_len_i < 0) return error.Parse;
            const body_len: usize = @intCast(body_len_i);
            if (pos + body_len > bytes.len) return error.Parse;
            const body = bytes[pos .. pos + body_len];
            pos += body_len;

            try collectMessageMeta(alloc, session, meta, body, &fields, &dict_map, &batches, &col_has_nulls, &total_rows);
        }
    }

    const ncols = fields.items.len;
    const keys = try array_mod.initDense(heap, .sym, ncols);
    defer heap.release(keys);
    const vals = try array_mod.initDense(heap, .val, ncols);
    defer heap.release(vals);
    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    var has_heap_cols = false;
    var bit_on_main = false;
    for (batches.items) |b| {
        if ((b.row_offset & 63) != 0) {
            bit_on_main = true;
            break;
        }
    }

    for (fields.items, 0..) |f, c| {
        kslots[c] = try session.symbols.intern(f.name);
        const dt = fieldTargetDType(f, col_has_nulls.items[c]);
        const col = try array_mod.initDense(heap, dt, total_rows);
        if (dt == .val) {
            @memset(@as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.val), Value.nil());
            has_heap_cols = true;
        } else if (dt == .bit) {
            @memset(@as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.bit), 0);
            if (bit_on_main) has_heap_cols = true;
        }
        vslots[c] = col;
    }

    const empty_sym = try session.symbols.intern("");

    if (comptime builtin.os.tag != .freestanding and builtin.os.tag != .windows) {
        if (batches.items.len >= 2 and total_rows >= 32_768) {
            const IpcPool = struct {
                fields: []const IpcField,
                dict_map: *std.AutoHashMapUnmanaged(i64, []u32),
                batches: []const BatchRef,
                vslots: []Value,
                empty_sym: u32,
                bit_on_main: bool,
                next_batch: std.atomic.Value(usize) = .init(0),
                first_err: std.atomic.Value(u8) = .init(0),
                err_val: KError = error.Parse,

                fn entry(raw_ptr: ?*anyopaque) callconv(.c) ?*anyopaque {
                    const self: *@This() = @ptrCast(@alignCast(raw_ptr.?));
                    self.drain();
                    return null;
                }

                fn drain(self: *@This()) void {
                    while (true) {
                        if (self.first_err.load(.monotonic) != 0) return;
                        const bi = self.next_batch.fetchAdd(1, .monotonic);
                        if (bi >= self.batches.len) return;
                        decodeBatchInto(
                            std.heap.c_allocator,
                            null,
                            self.empty_sym,
                            self.fields,
                            self.dict_map,
                            self.batches[bi],
                            self.vslots,
                            .non_heap,
                            self.bit_on_main,
                        ) catch |e| {
                            if (self.first_err.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) self.err_val = e;
                            return;
                        };
                    }
                }
            };

            var pool = IpcPool{
                .fields = fields.items,
                .dict_map = &dict_map,
                .batches = batches.items,
                .vslots = vslots,
                .empty_sym = empty_sym,
                .bit_on_main = bit_on_main,
            };
            const max_workers: usize = @min(
                if (!has_heap_cols) batches.items.len - 1 else batches.items.len,
                10,
            );
            var tids: [10]std.c.pthread_t = undefined;
            var started: [10]bool = @splat(false);
            for (0..max_workers) |t| {
                if (std.c.pthread_create(&tids[t], null, IpcPool.entry, &pool) == .SUCCESS) {
                    started[t] = true;
                }
            }

            var main_err: ?KError = null;
            if (has_heap_cols) {
                for (batches.items) |b| {
                    decodeBatchInto(alloc, session, empty_sym, fields.items, &dict_map, b, vslots, .heap_only, bit_on_main) catch |e| {
                        main_err = e;
                        break;
                    };
                }
            }
            if (main_err == null) pool.drain();

            for (0..max_workers) |t| {
                if (started[t]) _ = std.c.pthread_join(tids[t], null);
            }
            if (main_err) |e| return e;
            if (pool.first_err.load(.acquire) != 0) return pool.err_val;

            const tbl = try heap.allocTable(keys, vals);
            return Value.obj(&tbl.header);
        }
    }

    for (batches.items) |b| {
        try decodeBatchInto(alloc, session, empty_sym, fields.items, &dict_map, b, vslots, .all, bit_on_main);
    }

    const tbl = try heap.allocTable(keys, vals);
    return Value.obj(&tbl.header);
}

// ---------------------------------------------------------------------------
// Arrow IPC Stream Writer (`toipc`: readable by PyArrow, Polars, DuckDB, & `fromipc`)
// ---------------------------------------------------------------------------

const FbWriter = struct {
    alloc: std.mem.Allocator,
    buf: std.ArrayListUnmanaged(u8) = .empty,

    fn deinit(self: *FbWriter) void {
        self.buf.deinit(self.alloc);
    }

    fn reset(self: *FbWriter) void {
        self.buf.clearRetainingCapacity();
    }

    noinline fn alignTo(self: *FbWriter, a: usize) KError!void {
        while (self.buf.items.len % a != 0) try self.buf.append(self.alloc, 0);
    }

    noinline fn appendBytes(self: *FbWriter, a: usize, bytes: []const u8) KError!usize {
        try self.alignTo(a);
        const pos = self.buf.items.len;
        try self.buf.appendSlice(self.alloc, bytes);
        return pos;
    }

    fn appendInt(self: *FbWriter, comptime T: type, v: T) KError!usize {
        var raw: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &raw, v, .little);
        return self.appendBytes(@alignOf(T), &raw);
    }

    fn writeIntAt(self: *FbWriter, comptime T: type, pos: usize, v: T) void {
        std.mem.writeInt(T, self.buf.items[pos..][0..@sizeOf(T)], v, .little);
    }

    noinline fn writeString(self: *FbWriter, s: []const u8) KError!usize {
        try self.alignTo(4);
        const pos = self.buf.items.len;
        _ = try self.appendInt(u32, @intCast(s.len));
        try self.buf.appendSlice(self.alloc, s);
        try self.buf.append(self.alloc, 0);
        try self.alignTo(4);
        return pos;
    }

    noinline fn writeVTable(self: *FbWriter, obj_size: u16, field_offs: []const u16) KError!usize {
        try self.alignTo(2);
        const vt_pos = self.buf.items.len;
        const vt_len: u16 = @intCast(4 + field_offs.len * 2);
        _ = try self.appendInt(u16, vt_len);
        _ = try self.appendInt(u16, obj_size);
        for (field_offs) |fo| _ = try self.appendInt(u16, fo);
        return vt_pos;
    }

    noinline fn finishMessage(self: *FbWriter, root_pos: usize, out: *std.ArrayListUnmanaged(u8)) KError!void {
        self.writeIntAt(u32, 0, @intCast(root_pos));
        try self.alignTo(8);
        var hdr: [8]u8 = undefined;
        std.mem.writeInt(u32, hdr[0..4], 0xFFFFFFFF, .little);
        std.mem.writeInt(u32, hdr[4..8], @intCast(self.buf.items.len), .little);
        try out.appendSlice(self.alloc, &hdr);
        try out.appendSlice(self.alloc, self.buf.items);
    }
};

noinline fn writeTypeTable(w: *FbWriter, dt: DType) KError!struct { type_id: u8, off: usize } {
    switch (dt) {
        .bit => {
            const vt = try w.writeVTable(4, &.{});
            const pos = try w.appendInt(i32, @intCast(@as(i64, @intCast(w.buf.items.len)) - @as(i64, @intCast(vt))));
            return .{ .type_id = 6, .off = pos };
        },
        .i8, .i16, .i32, .i64, .u8 => {
            const bw: i32 = switch (dt) {
                .i8, .u8 => 8,
                .i16 => 16,
                .i32 => 32,
                .i64 => 64,
                else => unreachable,
            };
            const is_signed: u8 = if (dt == .u8) 0 else 1;
            const vt = try w.writeVTable(12, &.{ 4, 8 });
            try w.alignTo(4);
            const pos = w.buf.items.len;
            _ = try w.appendInt(i32, @intCast(@as(i64, @intCast(pos)) - @as(i64, @intCast(vt))));
            _ = try w.appendInt(i32, bw);
            try w.buf.append(w.alloc, is_signed);
            try w.alignTo(4);
            return .{ .type_id = 2, .off = pos };
        },
        .f16, .f32, .f64 => {
            const prec: i16 = switch (dt) {
                .f16 => 0,
                .f32 => 1,
                .f64 => 2,
                else => unreachable,
            };
            const vt = try w.writeVTable(8, &.{4});
            try w.alignTo(4);
            const pos = w.buf.items.len;
            _ = try w.appendInt(i32, @intCast(@as(i64, @intCast(pos)) - @as(i64, @intCast(vt))));
            _ = try w.appendInt(i16, prec);
            try w.alignTo(4);
            return .{ .type_id = 3, .off = pos };
        },
        .sym, .val => { // Export symbols & string lists as UTF-8 (`u`, Type=5) for universal compatibility!
            const vt = try w.writeVTable(4, &.{});
            const pos = try w.appendInt(i32, @intCast(@as(i64, @intCast(w.buf.items.len)) - @as(i64, @intCast(vt))));
            return .{ .type_id = 5, .off = pos };
        },
        else => return error.Unsupported,
    }
}

/// Encodes a Kiwi `TableObj` (or `DictObj` of equal-length columns) as an Arrow IPC Stream (`u8` bytes).
pub fn encodeIpcStream(session: *Session, val: Value) KError!Value {
    const alloc = session.allocator;
    const heap = &session.heap;
    if (!val.isObj()) return error.Type;
    const hdr = val.asObj();

    var owned_tbl: ?Value = null;
    defer if (owned_tbl) |v| heap.release(v);
    const tbl: *const TableObj = switch (hdr.kind) {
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

    // Materialize dense column handles
    var cols = try alloc.alloc(*DenseHeader, ncols);
    defer {
        for (cols) |c| heap.releaseHeader(&c.header);
        alloc.free(cols);
    }
    var col_filled: usize = 0;
    errdefer for (cols[0..col_filled]) |c| heap.releaseHeader(&c.header);

    var col_names = try alloc.alloc([]const u8, ncols);
    defer alloc.free(col_names);

    for (0..ncols) |c| {
        const k = try array_mod.getElement(heap, kh, c);
        defer heap.release(k);
        col_names[c] = if (k.isSym()) session.symbols.nameOf(k.asSym()) else "";
        const cv = try array_mod.getElement(heap, vh, c);
        defer heap.release(cv);
        if (!table_mod.isArray(cv)) return error.Type;
        cols[c] = try array_mod.ensureDense(heap, @constCast(cv.asObj()));
        col_filled += 1;
    }

    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(alloc);
    var w = FbWriter{ .alloc = alloc };
    defer w.deinit();

    // 1. Emit Schema IPC Message (top-down so every FlatBuffer uoffset_t points strictly forward!)
    _ = try w.appendInt(u32, 0); // root offset placeholder

    // Message(version=V5(4), header_type=Schema(1), header=sch_pos, bodyLength=0)
    const msg1_vt = try w.writeVTable(24, &.{ 4, 6, 8, 16 });
    try w.alignTo(8);
    const msg1_pos = w.buf.items.len;
    _ = try w.appendInt(i32, @intCast(@as(i64, @intCast(msg1_pos)) - @as(i64, @intCast(msg1_vt))));
    _ = try w.appendInt(i16, 4); // MetadataVersion.V5
    try w.buf.append(w.alloc, 1); // MessageHeader.Schema
    try w.buf.append(w.alloc, 0);
    const msg1_hdr_slot = try w.appendInt(u32, 0);
    _ = try w.appendInt(u32, 0);
    _ = try w.appendInt(i64, 0); // bodyLength = 0

    // Schema(endianness=Little(0), fields=fvec_pos)
    const sch_vt = try w.writeVTable(12, &.{ 4, 8 });
    try w.alignTo(4);
    const sch_pos = w.buf.items.len;
    w.writeIntAt(u32, msg1_hdr_slot, @intCast(sch_pos - msg1_hdr_slot));
    _ = try w.appendInt(i32, @intCast(@as(i64, @intCast(sch_pos)) - @as(i64, @intCast(sch_vt))));
    _ = try w.appendInt(i16, 0); // endianness = Little
    try w.alignTo(4);
    const sch_fvec_slot = try w.appendInt(u32, 0);

    // Fields vector
    try w.alignTo(4);
    const fvec_pos = w.buf.items.len;
    w.writeIntAt(u32, sch_fvec_slot, @intCast(fvec_pos - sch_fvec_slot));
    _ = try w.appendInt(u32, @intCast(ncols));
    var fvec_slots = try alloc.alloc(usize, ncols);
    defer alloc.free(fvec_slots);
    for (0..ncols) |c| fvec_slots[c] = try w.appendInt(u32, 0);

    // Each Field table + its name string, Type table, and empty children vector
    const field_vt = try w.writeVTable(20, &.{ 4, 8, 9, 12, 0, 16 });
    for (0..ncols) |c| {
        try w.alignTo(4);
        const fpos = w.buf.items.len;
        w.writeIntAt(u32, fvec_slots[c], @intCast(fpos - fvec_slots[c]));
        _ = try w.appendInt(i32, @intCast(@as(i64, @intCast(fpos)) - @as(i64, @intCast(field_vt))));
        const name_slot = try w.appendInt(u32, 0);
        try w.buf.append(w.alloc, 1); // nullable = true
        const type_id_pos = w.buf.items.len;
        try w.buf.append(w.alloc, 0); // type_id placeholder
        try w.alignTo(4);
        const type_slot = try w.appendInt(u32, 0);
        const child_slot = try w.appendInt(u32, 0);

        const name_off = try w.writeString(col_names[c]);
        w.writeIntAt(u32, name_slot, @intCast(name_off - name_slot));

        const tt = try writeTypeTable(&w, cols[c].header.dtype);
        w.buf.items[type_id_pos] = tt.type_id;
        w.writeIntAt(u32, type_slot, @intCast(tt.off - type_slot));

        const empty_children_off = try w.appendInt(u32, 0);
        w.writeIntAt(u32, child_slot, @intCast(empty_children_off - child_slot));
    }
    try w.finishMessage(msg1_pos, &out);

    // 2. Build RecordBatch body buffers & descriptors
    var node_descs = try alloc.alloc(IpcNodeDesc, ncols);
    defer alloc.free(node_descs);
    var buf_descs: std.ArrayListUnmanaged(IpcBufferDesc) = .empty;
    defer buf_descs.deinit(alloc);
    try buf_descs.ensureTotalCapacity(alloc, ncols * 3);

    var has_var_cols = false;
    for (cols) |dense| {
        if (dense.header.dtype == .sym or dense.header.dtype == .val) {
            has_var_cols = true;
            break;
        }
    }

    const countColNulls = struct {
        fn run(dense: *const DenseHeader, nrows_n: usize) usize {
            var nc: usize = 0;
            switch (dense.header.dtype) {
                .i64 => {
                    for (dense.payloadConst(.i64)[0..nrows_n]) |v| {
                        if (v == value_mod.int_null) nc += 1;
                    }
                },
                .f16 => {
                    for (dense.payloadConst(.f16)[0..nrows_n]) |v| {
                        if (std.math.isNan(v)) nc += 1;
                    }
                },
                .f32 => {
                    for (dense.payloadConst(.f32)[0..nrows_n]) |v| {
                        if (std.math.isNan(v)) nc += 1;
                    }
                },
                .f64 => {
                    for (dense.payloadConst(.f64)[0..nrows_n]) |v| {
                        if (std.math.isNan(v)) nc += 1;
                    }
                },
                else => {},
            }
            return nc;
        }
    }.run;

    const fillValidityBitmap = struct {
        fn run(dense: *const DenseHeader, nrows_n: usize, vslice: []u8) void {
            @branchHint(.cold);
            @memset(vslice, 0);
            const dt = dense.header.dtype;
            for (0..nrows_n) |i| {
                const is_n = switch (dt) {
                    .i64 => dense.payloadConst(.i64)[i] == value_mod.int_null,
                    .f16 => std.math.isNan(dense.payloadConst(.f16)[i]),
                    .f32 => std.math.isNan(dense.payloadConst(.f32)[i]),
                    .f64 => std.math.isNan(dense.payloadConst(.f64)[i]),
                    else => false,
                };
                if (!is_n) vslice[i >> 3] |= (@as(u8, 1) << @intCast(i & 7));
            }
        }
    }.run;

    var body: std.ArrayListUnmanaged(u8) = .empty;
    defer body.deinit(alloc);
    var body_len_final: usize = 0;

    if (!has_var_cols) {
        // Single-copy fast path for numeric/bool tables: compute exact offsets first, then copy directly into final DenseHeader(.u8)!
        var body_off: usize = 0;
        for (0..ncols) |c| {
            const dense = cols[c];
            const dt = dense.header.dtype;
            if (dense.header.flags.gpu_dirty) _ = dense.payloadConst(.u8);
            const nc = @call(.never_inline, countColNulls, .{ dense, nrows });
            body_off = std.mem.alignForward(usize, body_off, 8);
            if (nc > 0) {
                const nbytes = (nrows + 7) / 8;
                try buf_descs.append(alloc, .{ .offset = body_off, .length = nbytes });
                body_off = std.mem.alignForward(usize, body_off + nbytes, 8);
            } else {
                try buf_descs.append(alloc, .{ .offset = body_off, .length = 0 });
            }
            const d_bytes = if (dt == .bit) (nrows + 7) / 8 else nrows * dt.elemBytes();
            try buf_descs.append(alloc, .{ .offset = body_off, .length = d_bytes });
            body_off = std.mem.alignForward(usize, body_off + d_bytes, 8);
            node_descs[c] = .{ .length = nrows, .null_count = nc };
        }
        body_len_final = body_off;
    } else {
        @branchHint(.cold);
        // Pre-reserve estimated body capacity to avoid repeated reallocs
        var est_body: usize = 0;
        for (cols) |dense| {
            const dt = dense.header.dtype;
            if (dt == .sym or dt == .val) {
                est_body += (nrows + 1) * 4 + nrows * 8 + 64;
            } else {
                const d_bytes = if (dt == .bit) (nrows + 7) / 8 else nrows * dt.elemBytes();
                est_body += d_bytes + 32;
            }
        }
        try body.ensureTotalCapacity(alloc, est_body);

        const padBody8 = struct {
            fn run(a: std.mem.Allocator, b: *std.ArrayListUnmanaged(u8)) KError!void {
                while (b.items.len % 8 != 0) try b.append(a, 0);
            }
        }.run;

        for (0..ncols) |c| {
            const dense = cols[c];
            const dt = dense.header.dtype;
            if (dense.header.flags.gpu_dirty) _ = dense.payloadConst(.u8);

            if (dt == .sym or dt == .val) {
                try buf_descs.append(alloc, .{ .offset = body.items.len, .length = 0 });
                var str_bytes: std.ArrayListUnmanaged(u8) = .empty;
                defer str_bytes.deinit(alloc);
                try padBody8(alloc, &body);
                const off_start = body.items.len;
                var cur_off: i32 = 0;
                var raw4: [4]u8 = undefined;
                std.mem.writeInt(i32, &raw4, 0, .little);
                try body.appendSlice(alloc, &raw4);

                for (0..nrows) |r| {
                    if (dt == .sym) {
                        const s = session.symbols.nameOf(dense.payloadConst(.sym)[r]);
                        try str_bytes.appendSlice(alloc, s);
                        cur_off += @intCast(s.len);
                    } else {
                        const v = dense.payloadConst(.val)[r];
                        if (v.isChar()) {
                            try str_bytes.append(alloc, v.asChar());
                            cur_off += 1;
                        } else if (!v.isNil() and table_mod.isArray(v) and v.asObj().dtype == .u8) {
                            const sd = try array_mod.ensureDense(heap, @constCast(v.asObj()));
                            defer heap.releaseHeader(&sd.header);
                            const bs = sd.payloadConst(.u8);
                            try str_bytes.appendSlice(alloc, bs);
                            cur_off += @intCast(bs.len);
                        }
                    }
                    std.mem.writeInt(i32, &raw4, cur_off, .little);
                    try body.appendSlice(alloc, &raw4);
                }
                const off_len = body.items.len - off_start;
                try buf_descs.append(alloc, .{ .offset = off_start, .length = off_len });

                try padBody8(alloc, &body);
                const data_start = body.items.len;
                try body.appendSlice(alloc, str_bytes.items);
                try buf_descs.append(alloc, .{ .offset = data_start, .length = str_bytes.items.len });
                try padBody8(alloc, &body);
                node_descs[c] = .{ .length = nrows, .null_count = 0 };
            } else {
                const nc = @call(.never_inline, countColNulls, .{ dense, nrows });
                try padBody8(alloc, &body);
                if (nc > 0) {
                    const v_start = body.items.len;
                    const nbytes = (nrows + 7) / 8;
                    try body.appendNTimes(alloc, 0, nbytes);
                    @call(.never_inline, fillValidityBitmap, .{ dense, nrows, body.items[v_start .. v_start + nbytes] });
                    try buf_descs.append(alloc, .{ .offset = v_start, .length = nbytes });
                } else {
                    try buf_descs.append(alloc, .{ .offset = body.items.len, .length = 0 });
                }

                try padBody8(alloc, &body);
                const d_start = body.items.len;
                const d_bytes = if (dt == .bit) (nrows + 7) / 8 else nrows * dt.elemBytes();
                const src_raw = (dense.rawBytesConst() + heap_mod.dense_payload_offset)[0..d_bytes];
                try body.appendSlice(alloc, src_raw);
                try buf_descs.append(alloc, .{ .offset = d_start, .length = d_bytes });
                try padBody8(alloc, &body);
                node_descs[c] = .{ .length = nrows, .null_count = nc };
            }
        }
        body_len_final = body.items.len;
    }

    // 3. Emit RecordBatch IPC Message header (top-down so every uoffset_t is strictly forward!)
    w.reset();
    _ = try w.appendInt(u32, 0);

    const msg2_vt = try w.writeVTable(24, &.{ 4, 6, 8, 16 });
    try w.alignTo(8);
    const msg2_pos = w.buf.items.len;
    _ = try w.appendInt(i32, @intCast(@as(i64, @intCast(msg2_pos)) - @as(i64, @intCast(msg2_vt))));
    _ = try w.appendInt(i16, 4); // V5
    try w.buf.append(w.alloc, 3); // RecordBatch
    try w.buf.append(w.alloc, 0);
    const msg2_hdr_slot = try w.appendInt(u32, 0);
    _ = try w.appendInt(u32, 0);
    _ = try w.appendInt(i64, @intCast(body_len_final));

    // RecordBatch(length: i64 @8, nodes: u32 @16, buffers: u32 @20)
    const rb_vt = try w.writeVTable(24, &.{ 8, 16, 20 });
    try w.alignTo(8);
    const rb_pos = w.buf.items.len;
    w.writeIntAt(u32, msg2_hdr_slot, @intCast(rb_pos - msg2_hdr_slot));
    _ = try w.appendInt(i32, @intCast(@as(i64, @intCast(rb_pos)) - @as(i64, @intCast(rb_vt))));
    _ = try w.appendInt(u32, 0);
    _ = try w.appendInt(i64, @intCast(nrows));
    const rb_nvec_slot = try w.appendInt(u32, 0);
    const rb_bvec_slot = try w.appendInt(u32, 0);

    while ((w.buf.items.len + 4) % 8 != 0) try w.buf.append(alloc, 0);
    const nvec_real = w.buf.items.len;
    w.writeIntAt(u32, rb_nvec_slot, @intCast(nvec_real - rb_nvec_slot));
    _ = try w.appendInt(u32, @intCast(node_descs.len));
    for (node_descs) |nd| {
        _ = try w.appendInt(i64, @intCast(nd.length));
        _ = try w.appendInt(i64, @intCast(nd.null_count));
    }

    while ((w.buf.items.len + 4) % 8 != 0) try w.buf.append(alloc, 0);
    const bvec_real = w.buf.items.len;
    w.writeIntAt(u32, rb_bvec_slot, @intCast(bvec_real - rb_bvec_slot));
    _ = try w.appendInt(u32, @intCast(buf_descs.items.len));
    for (buf_descs.items) |bd| {
        _ = try w.appendInt(i64, @intCast(bd.offset));
        _ = try w.appendInt(i64, @intCast(bd.length));
    }

    try w.finishMessage(msg2_pos, &out);

    // 4. Allocate exact final DenseHeader(.u8) once and copy headers + body + 8-byte EOS directly!
    const total_bytes = out.items.len + body_len_final + 8;
    const res = try array_mod.initDense(heap, .u8, total_bytes);
    errdefer heap.release(res);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", res.asObj())).payloadMut(.u8);
    @memcpy(dst[0..out.items.len], out.items);
    const body_dst = dst[out.items.len .. out.items.len + body_len_final];

    if (!has_var_cols) {
        for (0..ncols) |c| {
            const dense = cols[c];
            const v_desc = buf_descs.items[c * 2];
            const d_desc = buf_descs.items[c * 2 + 1];
            if (v_desc.length > 0) {
                @call(.never_inline, fillValidityBitmap, .{ dense, nrows, body_dst[v_desc.offset .. v_desc.offset + v_desc.length] });
                const v_end = v_desc.offset + v_desc.length;
                if (v_end < d_desc.offset) @memset(body_dst[v_end..d_desc.offset], 0);
            }
            const src_raw = (dense.rawBytesConst() + heap_mod.dense_payload_offset)[0..d_desc.length];
            @memcpy(body_dst[d_desc.offset .. d_desc.offset + d_desc.length], src_raw);
            const d_end = d_desc.offset + d_desc.length;
            const d_pad_end = std.mem.alignForward(usize, d_end, 8);
            if (d_end < d_pad_end) @memset(body_dst[d_end..d_pad_end], 0);
        }
    } else {
        @memcpy(body_dst, body.items);
    }

    const eos_dst = dst[out.items.len + body_len_final .. total_bytes];
    std.mem.writeInt(u32, eos_dst[0..4], 0xFFFFFFFF, .little);
    std.mem.writeInt(u32, eos_dst[4..8], 0, .little);
    return res;
}

// ---------------------------------------------------------------------------
// Zero-Leak Unit Test (toipc -> fromipc round-trip)
// ---------------------------------------------------------------------------

test "Arrow IPC stream encoder and decoder round-trip tables with nulls, strings, and symbols with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0 });
        defer s.destroy();

        const tbl = try s.eval("+`sym`px`qty`ok!(`AAPL`MSFT`AAPL;10.5 0n 20.0;2 0N 3;101b)");
        defer s.heap.release(tbl);

        const ipc_bytes = try encodeIpcStream(s, tbl);
        defer s.heap.release(ipc_bytes);
        const dense = try array_mod.ensureDense(&s.heap, @constCast(ipc_bytes.asObj()));
        defer s.heap.releaseHeader(&dense.header);

        const dec = try decodeIpc(s, dense.payloadConst(.u8));
        defer s.heap.release(dec);
        try s.vm.setGlobal(try s.symbols.intern("t2"), dec);

        const check = try s.evalRender(
            acct.allocator(),
            "(3=#t2)&(t2[`sym][1]~\"MSFT\")&(010b~^t2[`px])&(010b~^t2[`qty])&(101b~t2[`ok])&(81.0=+/0^t2[`px]*0^t2[`qty])",
        );
        defer acct.allocator().free(check);
        try std.testing.expectEqualStrings("1b", check);
    }
    try acct.expectZeroLeaks();
}
