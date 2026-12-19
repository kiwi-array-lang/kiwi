//! Streaming and in-memory flat Parquet writer.
//! Descriptors and Arrow views are borrowed; only the compact footer and
//! reusable column scratch survive between calls.
const std = @import("std");
const builtin = @import("builtin");
const pages = @import("parquet_plain.zig");
const arrow = @import("arrow.zig");
const ipc = @import("ipc.zig");
const array_mod = @import("array.zig");
const heap_mod = @import("heap.zig");
const table_mod = @import("table.zig");
const value_mod = @import("value.zig");
const session_mod = @import("session.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const TableObj = heap_mod.TableObj;
const DictObj = heap_mod.DictObj;
const Session = session_mod.Session;

const has_posix = builtin.os.tag != .freestanding and builtin.cpu.arch != .wasm32;
const Bytes = std.ArrayList(u8);
const Compress = *const fn ([*]u8, usize, [*]const u8, usize, c_int) callconv(.c) usize;

const Field = extern struct {
    name: [*:0]const u8,
    kind: u32,

    fn physical(f: Field) u32 {
        return if (f.kind == 10) 2 else f.kind;
    }
};

// Compact Thrift. Field headers consist of the ID delta and wire type.
// Share the small metadata encoders across the schema, pages and footer
// to keep the bridge within its binary size budget.
const Compact = struct {
    buf: Bytes = .empty,

    noinline fn byte(c: *Compact, alloc: std.mem.Allocator, b: u8) !void {
        try c.buf.append(alloc, b);
    }
    noinline fn bytes(c: *Compact, alloc: std.mem.Allocator, data: []const u8) !void {
        try c.buf.appendSlice(alloc, data);
    }
    noinline fn uint(c: *Compact, alloc: std.mem.Allocator, value: u64) !void {
        var n = value;
        while (n >= 128) : (n >>= 7) try c.byte(alloc, @as(u8, @truncate(n)) | 128);
        try c.byte(alloc, @intCast(n));
    }
    noinline fn number(c: *Compact, alloc: std.mem.Allocator, header: u8, n: u64) !void {
        if (n > std.math.maxInt(i64) or (header & 15 == 5 and n > std.math.maxInt(i32))) return error.Overflow;
        try c.byte(alloc, header);
        try c.uint(alloc, n << 1);
    }
    noinline fn binary(c: *Compact, alloc: std.mem.Allocator, header: u8, data: []const u8) !void {
        try c.byte(alloc, header);
        try c.uint(alloc, data.len);
        try c.bytes(alloc, data);
    }
    noinline fn list(c: *Compact, alloc: std.mem.Allocator, header: u8, wire: u8, len: usize) !void {
        try c.byte(alloc, header);
        try c.byte(alloc, @as(u8, @intCast(@min(len, 15))) << 4 | wire);
        if (len >= 15) try c.uint(alloc, len);
    }
    noinline fn schema(c: *Compact, alloc: std.mem.Allocator, fields: []const Field) !void {
        try c.number(alloc, 0x15, 1);
        try c.list(alloc, 0x19, 12, fields.len + 1);
        try c.binary(alloc, 0x48, "schema");
        try c.number(alloc, 0x15, fields.len);
        try c.byte(alloc, 0);
        for (fields) |f| {
            const name = std.mem.span(f.name);
            if (name.len == 0 or name.len > 65535) return error.Invalid;
            try c.number(alloc, 0x15, f.physical());
            try c.number(alloc, 0x25, 1); // OPTIONAL
            try c.binary(alloc, 0x18, name);
            switch (f.kind) {
                0, 2, 5 => {},
                6 => try c.number(alloc, 0x25, 0), // UTF8
                // LogicalType.TIMESTAMP(false, MICROS)
                10 => try c.bytes(alloc, &.{ 0x6c, 0x8c, 0x12, 0x1c, 0x2c, 0, 0, 0, 0 }),
                else => return error.Invalid,
            }
            try c.byte(alloc, 0);
        }
    }
};

// PLAIN, legacy dictionary, RLE, delta binary, modern dictionary, byte-stream split.
const allowed_encodings = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 8) | (1 << 9);
const Chunk = extern struct {
    start: u64,
    length: u64,
    raw: u64,
    prefix: u64,
    nulls: i64,
    min: ?[*]const u8,
    min_len: usize,
    max: ?[*]const u8,
    max_len: usize,
    encodings: u32,
    codec: u32,
};

const Writer = struct {
    alloc: std.mem.Allocator,
    fd: c_int = -1,
    out: ?*Bytes = null,
    fields: []const Field,
    compress: ?Compress,
    codec: u32,
    offset: u64 = 0,
    rows: u64 = 0,
    groups: usize = 0,
    col: usize = 0,
    batch: usize = 0,
    raw_size: u64 = 0,
    closed: bool = false,
    footer: Compact = .{},
    metadata: Compact = .{},
    header: Compact = .{},
    raw: Bytes = .empty,
    dict: Bytes = .empty,
    compressed: Bytes = .empty,

    noinline fn deinitBuffers(w: *Writer) void {
        const bufs = [_]*Bytes{ &w.raw, &w.dict, &w.compressed, &w.header.buf, &w.footer.buf, &w.metadata.buf };
        for (bufs) |b| b.deinit(w.alloc);
    }

    noinline fn write(w: *Writer, data: []const u8) !void {
        if (w.out) |buf| {
            try buf.appendSlice(w.alloc, data);
            w.offset += data.len;
            return;
        }
        if (comptime has_posix) {
            var left = data;
            while (left.len != 0) {
                const n = std.c.write(w.fd, left.ptr, left.len);
                if (n <= 0) {
                    if (n < 0 and std.c.errno(n) == .INTR) continue;
                    return error.Io;
                }
                left = left[@intCast(n)..];
                w.offset += @intCast(n);
            }
        } else {
            return error.Io;
        }
    }

    noinline fn begin(w: *Writer, n: usize) !Field {
        if (w.closed or n == 0 or n > std.math.maxInt(i32)) return error.Invalid;
        if (w.col == 0) {
            w.batch = n;
            w.raw_size = 0;
            try w.metadata.list(w.alloc, 0x19, 12, w.fields.len);
        } else if (w.batch != n) return error.Invalid;
        return w.fields[w.col];
    }

    noinline fn record(w: *Writer, info: Chunk) !void {
        const f = w.fields[w.col];
        const c = &w.metadata;
        const a = w.alloc;
        const offset = w.offset - info.length;
        try c.number(a, 0x26, offset);
        try c.byte(a, 0x1c);
        try c.number(a, 0x15, f.physical());
        try c.list(a, 0x19, 5, @popCount(info.encodings));
        for ([_]u8{ 0, 2, 3, 5, 8, 9 }) |v| if (info.encodings & (@as(u32, 1) << @intCast(v)) != 0) try c.uint(a, v * 2);
        try c.list(a, 0x19, 8, 1);
        const name = std.mem.span(f.name);
        try c.uint(a, name.len);
        try c.bytes(a, name);
        try c.number(a, 0x15, info.codec);
        try c.number(a, 0x16, w.batch);
        try c.number(a, 0x16, info.raw);
        try c.number(a, 0x16, info.length);
        try c.number(a, 0x26, offset + info.prefix);
        if (info.prefix != 0) try c.number(a, 0x26, offset);
        try c.byte(a, if (info.prefix != 0) 0x1c else 0x3c);
        if (info.nulls >= 0) try c.number(a, 0x36, @intCast(info.nulls));
        if (info.min != null and info.max != null and @max(info.min_len, info.max_len) <= 4096) {
            try c.binary(a, if (info.nulls >= 0) 0x28 else 0x58, info.max.?[0..info.max_len]);
            try c.binary(a, 0x18, info.min.?[0..info.min_len]);
        }
        try c.bytes(a, &.{ 0, 0, 0 });
        w.raw_size = try std.math.add(u64, w.raw_size, info.raw);
        w.col += 1;
        if (w.col == w.fields.len) {
            try c.number(a, 0x16, w.raw_size);
            try c.number(a, 0x16, w.batch);
            try c.byte(a, 0);
            w.col = 0;
            w.rows += w.batch;
            w.groups += 1;
        }
        if (c.buf.items.len > 64 << 20) return error.Overflow;
    }

    noinline fn page(w: *Writer, raw: []const u8, count: usize, dictionary: bool, encoding: u8) !usize {
        var data = raw;
        if (w.compress) |compress| {
            try w.compressed.resize(w.alloc, raw.len + raw.len / @as(usize, if (w.codec == 1) 6 else 128) + 1024);
            const dst = w.compressed.items;
            const size = compress(dst.ptr, dst.len, raw.ptr, raw.len, 3);
            if (size == 0 or size > dst.len) return error.Codec;
            data = dst[0..size];
        }
        const h = &w.header;
        const a = w.alloc;
        h.buf.clearRetainingCapacity();
        try h.number(a, 0x15, if (dictionary) 2 else 0);
        try h.number(a, 0x15, raw.len);
        try h.number(a, 0x15, data.len);
        try h.byte(a, if (dictionary) 0x4c else 0x2c);
        try h.number(a, 0x15, count);
        try h.number(a, 0x15, encoding);
        if (!dictionary) {
            try h.number(a, 0x15, 3);
            try h.number(a, 0x15, 3);
        }
        try h.bytes(a, &.{ 0, 0 });
        try w.write(h.buf.items);
        try w.write(data);
        return h.buf.items.len + raw.len;
    }

    noinline fn column(w: *Writer, s: *const arrow.ArrowSchema, a: *const arrow.ArrowArray, mask: ?*const arrow.ArrowArray) !void {
        if (a.length <= 0 or a.length > 1000000) return error.Invalid;
        const n: usize = @intCast(a.length);
        const f = try w.begin(n);
        const typ = f.physical();
        var stats: [3]usize = undefined;
        try w.raw.resize(w.alloc, n * @as(usize, if (typ == 6) 32 else 9) + 16);
        const raw = while (true) {
            const buf = w.raw.items;
            const used = pages.plain(s, a, mask, typ, buf.ptr, buf.len, &stats);
            if (used == 0) return error.Invalid;
            if (used <= buf.len) break buf[0..used];
            try w.raw.resize(w.alloc, used);
        };
        var info: Chunk = .{
            .start = w.offset,
            .length = 0,
            .raw = 0,
            .prefix = 0,
            .nulls = @intCast(stats[0]),
            .min = null,
            .min_len = 0,
            .max = null,
            .max_len = 0,
            .encodings = (1 << 0) | (1 << 3),
            .codec = w.codec,
        };
        const valid = n - stats[0];
        if (typ == 0 and valid != 0) {
            info.min = if (stats[1] != 0) "\x00" else "\x01";
            info.max = if (stats[2] != 0) "\x01" else "\x00";
            info.min_len = 1;
            info.max_len = 1;
        } else if (stats[1] != 0) {
            const lo = pages.item(raw.ptr, stats[1], typ);
            const hi = pages.item(raw.ptr, stats[2], typ);
            info.min = lo.ptr;
            info.max = hi.ptr;
            info.min_len = lo.len;
            info.max_len = hi.len;
        }
        var data: []const u8 = raw;
        var encoding: u8 = 0;
        const trend = typ == 2 and valid >= 32 and pages.trend(raw[raw.len - 8 * valid ..]);
        if ((typ == 6 or (typ == 5 and valid >= 1024) or (typ == 2 and !trend)) and valid >= 32 and
            // A large Arrow dictionary usually indicates a high-cardinality
            // column. Avoid building a second dictionary just to discard it.
            (a.dictionary == null or a.dictionary.?.length <= @as(i64, @intCast(@min(valid / 2, 65536)))))
        {
            // Compressed doubles may need a full byte-stream split after
            // a failed dictionary probe. Reserve once and touch only the
            // compact prefix if the dictionary succeeds.
            const scratch = pages.dictionaryCapacity(raw.len, valid, typ);
            const split_size = if (typ == 5 and w.compress != null) raw.len else 0;
            try w.dict.resize(w.alloc, @max(scratch, split_size));
            const dst = w.dict.items;
            var parts: [2]usize = undefined;
            const used = pages.dictionary(raw.ptr, raw.len, valid, typ, dst.ptr, dst.len, w.codec == 6, &parts);
            if (used != 0) {
                info.raw = try w.page(dst[0..parts[1]], parts[0], true, 0);
                info.prefix = w.offset - info.start;
                data = dst[parts[1]..used];
                encoding = 8;
                info.encodings |= 1 << 8;
            }
        }
        if (encoding == 0 and valid >= 32 and
            (trend or (typ == 5 and w.compress != null and pages.diverse(raw[raw.len - 8 * valid ..]))))
        {
            const levels = raw.len - 8 * valid;
            // Budget roughly 16 bits per delta across the page, including
            // room for a ten-byte minimum and four widths per block.
            const capacity = if (typ == 2) @min(raw.len, levels + 16 + 270 * ((valid + 126) / 128)) else raw.len;
            try w.dict.resize(w.alloc, capacity);
            const dst = w.dict.items;
            @memcpy(dst[0..levels], raw[0..levels]);
            if (typ == 2) {
                if (pages.delta(raw[levels..], dst[levels..])) |size| {
                    encoding = 5;
                    data = dst[0 .. levels + size];
                }
            } else {
                pages.split(raw[levels..], dst[levels..]);
                encoding = 9;
                data = dst;
            }
            if (encoding != 0) info.encodings = (1 << 3) | (@as(u32, 1) << @intCast(encoding));
        }
        info.raw += try w.page(data, n, false, encoding);
        info.length = w.offset - info.start;
        try w.record(info);
    }

    noinline fn copy(w: *Writer, fd: c_int, rows: usize, chunk: Chunk) !void {
        if (comptime !has_posix) return error.Io;
        _ = try w.begin(rows);
        if (fd == w.fd or chunk.codec != 6 or chunk.encodings == 0 or
            chunk.encodings & ~@as(u32, allowed_encodings) != 0 or chunk.prefix >= chunk.length or
            chunk.start > std.math.maxInt(i64) or chunk.length > std.math.maxInt(i64) - chunk.start or
            chunk.nulls < -1 or chunk.nulls > @as(i64, @intCast(rows))) return error.Invalid;
        try w.raw.resize(w.alloc, @intCast(@min(chunk.length, 1 << 20)));
        var pos: u64 = 0;
        while (pos < chunk.length) {
            const data = w.raw.items[0..@intCast(@min(chunk.length - pos, w.raw.items.len))];
            const got = std.c.pread(fd, data.ptr, data.len, @intCast(chunk.start + pos));
            if (got <= 0) {
                if (got < 0 and std.c.errno(got) == .INTR) continue;
                return error.Io;
            }
            try w.write(data[0..@intCast(got)]);
            pos += @intCast(got);
        }
        try w.record(chunk);
    }

    noinline fn finish(w: *Writer) !void {
        if (w.closed or w.col != 0) return error.Invalid;
        w.closed = true;
        const c = &w.footer;
        const a = w.alloc;
        try c.number(a, 0x16, w.rows);
        try c.list(a, 0x19, 12, w.groups);
        const start = w.offset;
        try w.write(c.buf.items);
        try w.write(w.metadata.buf.items);
        // Modern min_value/max_value statistics require an explicit
        // type-defined order for each leaf. The schema is flat.
        c.buf.clearRetainingCapacity();
        try c.binary(a, 0x28, "Kiwi");
        try c.list(a, 0x19, 12, w.fields.len);
        for (w.fields) |_| try c.bytes(a, &.{ 0x1c, 0, 0 });
        try c.byte(a, 0);
        try w.write(c.buf.items);
        var length: [4]u8 = undefined;
        std.mem.writeInt(u32, &length, std.math.cast(u32, w.offset - start) orelse return error.Overflow, .little);
        try w.write(&length);
        try w.write("PAR1");
    }
};

// ---------------------------------------------------------------------------
// Optional dynamically loaded native compressors for `toparquet[t; opts]`
// ---------------------------------------------------------------------------

const NativeCodec = struct {
    const SnappyCompressFn = *const fn ([*]const u8, usize, [*]u8, *usize) callconv(.c) c_int;
    const Lz4CompressFn = *const fn ([*]const u8, [*]u8, c_int, c_int) callconv(.c) c_int;
    const AppleCompressFn = *const fn ([*]u8, usize, [*]const u8, usize, ?*anyopaque, c_int) callconv(.c) usize;

    var snappy_compress: ?SnappyCompressFn = null;
    var snappy_probed: bool = false;

    var lz4_compress: ?Lz4CompressFn = null;
    var apple_lz4_encode: ?AppleCompressFn = null;
    var lz4_probed: bool = false;

    fn snappyAdapter(dst: [*]u8, dst_cap: usize, src: [*]const u8, src_len: usize, _: c_int) callconv(.c) usize {
        const comp = snappy_compress orelse return 0;
        var out_len: usize = dst_cap;
        return if (comp(src, src_len, dst, &out_len) == 0) out_len else 0;
    }

    fn lz4Adapter(dst: [*]u8, dst_cap: usize, src: [*]const u8, src_len: usize, _: c_int) callconv(.c) usize {
        if (lz4_compress) |comp| {
            if (src_len > std.math.maxInt(c_int) or dst_cap > std.math.maxInt(c_int)) return 0;
            const rc = comp(src, dst, @intCast(src_len), @intCast(dst_cap));
            return if (rc > 0) @intCast(rc) else 0;
        }
        if (comptime builtin.os.tag.isDarwin()) {
            if (apple_lz4_encode) |enc| {
                return enc(dst, dst_cap, src, src_len, null, 0x101); // COMPRESSION_LZ4_RAW
            }
        }
        return 0;
    }

    fn dlopenFirst(names: []const [*:0]const u8) ?*anyopaque {
        if (comptime !has_posix) return null;
        for (names) |name| {
            if (std.c.dlopen(name, .{ .LAZY = true })) |h| return h;
        }
        return null;
    }

    noinline fn resolve(codec_id: u32) ?Compress {
        if (comptime !has_posix) return null;
        switch (codec_id) {
            6 => return if (ipc.hasNativeZstdCompress()) ipc.zstdCompressAdapter else null,
            1 => { // SNAPPY
                if (!snappy_probed) {
                    snappy_probed = true;
                    const names: []const [*:0]const u8 = if (comptime builtin.os.tag.isDarwin())
                        &.{ "libsnappy.1.dylib", "libsnappy.dylib", "/opt/homebrew/lib/libsnappy.dylib", "/usr/local/lib/libsnappy.dylib" }
                    else
                        &.{ "libsnappy.so.1", "libsnappy.so" };
                    if (dlopenFirst(names)) |h| {
                        if (std.c.dlsym(h, "snappy_compress")) |sym| snappy_compress = @ptrCast(@alignCast(sym));
                    }
                }
                return if (snappy_compress != null) snappyAdapter else null;
            },
            7 => { // LZ4_RAW
                if (!lz4_probed) {
                    lz4_probed = true;
                    const names: []const [*:0]const u8 = if (comptime builtin.os.tag.isDarwin())
                        &.{ "liblz4.1.dylib", "liblz4.dylib", "/opt/homebrew/lib/liblz4.dylib", "/usr/local/lib/liblz4.dylib" }
                    else
                        &.{ "liblz4.so.1", "liblz4.so" };
                    if (dlopenFirst(names)) |h| {
                        if (std.c.dlsym(h, "LZ4_compress_default")) |sym| lz4_compress = @ptrCast(@alignCast(sym));
                    }
                    if (comptime builtin.os.tag.isDarwin()) {
                        if (lz4_compress == null) {
                            if (std.c.dlopen("/usr/lib/libcompression.dylib", .{ .LAZY = true })) |ch| {
                                if (std.c.dlsym(ch, "compression_encode_buffer")) |sym| apple_lz4_encode = @ptrCast(@alignCast(sym));
                            }
                        }
                    }
                }
                return if (lz4_compress != null or apple_lz4_encode != null) lz4Adapter else null;
            },
            else => return null,
        }
    }
};

noinline fn parseCodecSym(name: []const u8) KError!u32 {
    if (std.mem.eql(u8, name, "none") or std.mem.eql(u8, name, "uncompressed")) return 0;
    if (std.mem.eql(u8, name, "snappy")) return 1;
    if (std.mem.eql(u8, name, "zstd")) return 6;
    if (std.mem.eql(u8, name, "lz4") or std.mem.eql(u8, name, "lz4_raw")) return 7;
    return error.Domain;
}

noinline fn columnFieldKind(heap: *heap_mod.Heap, cv: Value) KError!u32 {
    if (!cv.isObj()) return error.Type;
    const hdr = cv.asObj();
    if (hdr.kind == .string_array) return 6;
    if (hdr.kind != .dense_array and hdr.kind != .strided_view and hdr.kind != .range_array) return error.Type;
    return switch (hdr.dtype) {
        .bit => 0,
        .u8, .i8, .i16, .i32, .i64 => 2,
        .f16, .f32, .f64 => 5,
        .sym => 6,
        .val => blk: {
            const d = try array_mod.ensureDense(heap, @constCast(hdr));
            defer heap.releaseHeader(&d.header);
            for (d.payloadConst(.val)) |v| {
                if (v.isNil() or v.isChar()) continue;
                if (!table_mod.isArray(v) or v.asObj().dtype != .u8) return error.Type;
            }
            break :blk 6;
        },
        else => error.Type,
    };
}

noinline fn submitColumn(w: *Writer, s: *const arrow.ArrowSchema, a: *const arrow.ArrowArray) KError!void {
    w.column(s, a, null) catch |err| return mapWriterErr(err);
}

noinline fn writeKiwiColumn(
    w: *Writer,
    alloc: std.mem.Allocator,
    session: *Session,
    val: Value,
) KError!void {
    const heap = &session.heap;
    const hdr = val.asObj();
    const empty_b = struct {
        const b: [1]u8 = .{0};
    };

    if (hdr.kind == .string_array) {
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", hdr);
        if (sa.bytes.len > std.math.maxInt(i32)) return error.OutOfMemory;
        var bufs: [3]?*const anyopaque = .{ null, sa.offsets.ptr, if (sa.bytes.len > 0) sa.bytes.ptr else &empty_b.b };
        const s = arrow.ArrowSchema{ .format = "u", .name = "" };
        const a = arrow.ArrowArray{ .length = @intCast(sa.len), .n_buffers = 3, .buffers = &bufs };
        return submitColumn(w, &s, &a);
    }

    const dense = try array_mod.ensureDense(heap, @constCast(hdr));
    defer heap.releaseHeader(&dense.header);
    const len = dense.len;

    if (dense.header.dtype == .val) {
        const packed_utf8 = try arrow.packUtf8List(alloc, heap, dense.payloadConst(.val));
        defer {
            alloc.free(packed_utf8.offs);
            alloc.free(packed_utf8.data);
        }
        var bufs: [3]?*const anyopaque = .{ null, packed_utf8.offs.ptr, packed_utf8.data.ptr };
        const s = arrow.ArrowSchema{ .format = "u", .name = "" };
        const a = arrow.ArrowArray{ .length = @intCast(len), .n_buffers = 3, .buffers = &bufs };
        return submitColumn(w, &s, &a);
    }

    if (dense.header.dtype == .sym) {
        const built = try arrow.buildCompactSymDict(alloc, dense.payloadConst(.sym), session.symbols.names.items, true);
        defer built.deinit(alloc);
        var dbufs: [3]?*const anyopaque = .{ null, built.d_offs.ptr, built.d_data.ptr };
        var da = arrow.ArrowArray{ .length = @intCast(built.dict_count), .n_buffers = 3, .buffers = &dbufs };
        var ds = arrow.ArrowSchema{ .format = "u", .name = "" };
        var abufs: [2]?*const anyopaque = .{ null, built.indices.ptr };
        const s = arrow.ArrowSchema{ .format = "I", .name = "", .dictionary = &ds };
        const a = arrow.ArrowArray{ .length = @intCast(len), .n_buffers = 2, .buffers = &abufs, .dictionary = &da };
        return submitColumn(w, &s, &a);
    }

    const fmt: [*:0]const u8 = switch (dense.header.dtype) {
        .bit => "b",
        .u8 => "C",
        .i8 => "c",
        .i16 => "s",
        .i32 => "i",
        .i64 => "l",
        .f16 => "e",
        .f32 => "f",
        .f64 => "g",
        else => return error.Type,
    };
    dense.syncToHost();
    const nc = arrow.countColNulls(dense, len);
    var validity: []u8 = &.{};
    defer if (validity.len > 0) alloc.free(validity);
    if (nc > 0) {
        validity = alloc.alloc(u8, (len + 7) / 8) catch return error.OutOfMemory;
        arrow.fillValidityBitmap(dense, len, validity);
    }
    var bufs: [2]?*const anyopaque = .{
        if (validity.len > 0) validity.ptr else null,
        @ptrCast(dense.rawBytesConst() + heap_mod.dense_payload_offset),
    };
    const s = arrow.ArrowSchema{ .format = fmt, .name = "" };
    const a = arrow.ArrowArray{ .length = @intCast(len), .null_count = @intCast(nc), .n_buffers = 2, .buffers = &bufs };
    return submitColumn(w, &s, &a);
}

/// Kiwi `toparquet[t]` or `toparquet[t; opts]` builtin.
/// `opts` may be a codec symbol (`none, `zstd, `snappy, `lz4) or a symbol-keyed
/// dictionary supporting `codec` and `rowgroups` (1..1,000,000).
pub noinline fn encodeTable(session: *Session, args: []const Value) KError!Value {
    if (args.len < 1 or args.len > 2) return error.Arity;
    const alloc = session.allocator;
    const heap = &session.heap;

    var codec_id: u32 = 0;
    var row_group_size: usize = 1_000_000;

    if (args.len == 2) {
        const opt = args[1];
        if (opt.isSym()) {
            codec_id = try parseCodecSym(session.symbols.nameOf(opt.asSym()));
        } else if (opt.isObj() and opt.asObj().kind == .dict) {
            const d: *const DictObj = @fieldParentPtr("header", opt.asObj());
            const kh = d.keys.asObj();
            const vh = d.values.asObj();
            const nopts = array_mod.arrayLen(kh);
            for (0..nopts) |i| {
                const k = try array_mod.getElement(heap, kh, i);
                defer heap.release(k);
                if (!k.isSym()) return error.Type;
                const kname = session.symbols.nameOf(k.asSym());
                const v = try array_mod.getElement(heap, vh, i);
                defer heap.release(v);
                if (std.mem.eql(u8, kname, "codec")) {
                    if (!v.isSym()) return error.Type;
                    codec_id = try parseCodecSym(session.symbols.nameOf(v.asSym()));
                } else if (std.mem.eql(u8, kname, "rowgroups")) {
                    if (!v.isInt()) return error.Type;
                    const n_i64 = v.asInt();
                    if (n_i64 <= 0 or n_i64 > 1_000_000) return error.Domain;
                    row_group_size = @intCast(n_i64);
                } else {
                    return error.Domain;
                }
            }
        } else {
            return error.Type;
        }
    }

    const compress_fn: ?Compress = if (codec_id == 0)
        null
    else
        NativeCodec.resolve(codec_id) orelse return error.Unsupported;

    const tbl_arg = args[0];
    if (!tbl_arg.isObj()) return error.Type;
    const hdr = tbl_arg.asObj();
    var owned_tbl: ?Value = null;
    defer if (owned_tbl) |v| heap.release(v);
    const tbl: *const TableObj = if (hdr.kind == .table)
        @fieldParentPtr("header", hdr)
    else if (hdr.kind == .dict) blk: {
        const tv = try table_mod.dictToTable(heap, @fieldParentPtr("header", hdr));
        owned_tbl = tv;
        break :blk @fieldParentPtr("header", tv.asObj());
    } else return error.Type;

    const kh = tbl.columns.asObj();
    const vh = tbl.values.asObj();
    const ncols = array_mod.arrayLen(kh);
    if (ncols == 0 or ncols > 65535) return error.Domain;
    const nrows = table_mod.tableRowCount(tbl);

    const names_z = try alloc.alloc([:0]u8, ncols);
    var names_init: usize = 0;
    defer {
        for (names_z[0..names_init]) |nz| alloc.free(nz);
        alloc.free(names_z);
    }
    const fields = try alloc.alloc(Field, ncols);
    defer alloc.free(fields);
    const cols = try alloc.alloc(Value, ncols);
    var cols_init: usize = 0;
    defer {
        for (cols[0..cols_init]) |cv| heap.release(cv);
        alloc.free(cols);
    }

    for (0..ncols) |c| {
        const k = try array_mod.getElement(heap, kh, c);
        defer heap.release(k);
        if (!k.isSym()) return error.Type;
        const cname = session.symbols.nameOf(k.asSym());
        if (cname.len == 0 or cname.len > 65535) return error.Domain;
        const nz = try alloc.allocSentinel(u8, cname.len, 0);
        @memcpy(nz, cname);
        names_z[c] = nz;
        names_init += 1;

        const cv = try array_mod.getElement(heap, vh, c);
        cols[c] = cv;
        cols_init += 1;

        fields[c] = .{ .name = names_z[c].ptr, .kind = try columnFieldKind(heap, cv) };
    }

    var out_buf: Bytes = .empty;
    defer out_buf.deinit(alloc);

    var w: Writer = .{
        .alloc = alloc,
        .out = &out_buf,
        .fields = fields,
        .compress = compress_fn,
        .codec = codec_id,
    };
    defer w.deinitBuffers();

    w.footer.schema(alloc, fields) catch |err| return mapWriterErr(err);
    w.write("PAR1") catch |err| return mapWriterErr(err);

    var start: usize = 0;
    while (start < nrows) {
        const count = @min(row_group_size, nrows - start);
        const full_slice = (start == 0 and count == nrows);
        for (0..ncols) |c| {
            var slice_val = cols[c];
            var owned_slice = false;
            if (!full_slice) {
                slice_val = try array_mod.sliceAxis0(heap, cols[c].asObj(), start, count, 1);
                owned_slice = true;
            }
            defer if (owned_slice) heap.release(slice_val);
            try writeKiwiColumn(&w, alloc, session, slice_val);
        }
        start += count;
    }

    w.finish() catch |err| return mapWriterErr(err);

    const out_arr = try heap.allocDense(.u8, out_buf.items.len, null);
    if (out_buf.items.len > 0) {
        @memcpy(out_arr.payloadMut(.u8), out_buf.items);
    }
    return Value.obj(&out_arr.header);
}

noinline fn mapWriterErr(err: anyerror) KError {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Invalid, error.Overflow => error.Domain,
        else => error.Internal,
    };
}

// ---------------------------------------------------------------------------
// C ABI Streaming Parquet Writer (native host bridge only)
// ---------------------------------------------------------------------------

const c_alloc = if (has_posix) std.heap.c_allocator else unreachable;

pub fn exportCAbi() void {
    if (has_posix) {
        @export(&kiwi_parquet_create, .{ .name = "kiwi_parquet_create" });
        @export(&kiwi_parquet_create_codec, .{ .name = "kiwi_parquet_create_codec" });
        @export(&kiwi_parquet_column, .{ .name = "kiwi_parquet_column" });
        @export(&kiwi_parquet_copy, .{ .name = "kiwi_parquet_copy" });
        @export(&kiwi_parquet_finish, .{ .name = "kiwi_parquet_finish" });
        @export(&kiwi_parquet_destroy, .{ .name = "kiwi_parquet_destroy" });
    }
}

fn kiwi_parquet_create(fd: c_int, fields: [*]const Field, n: usize, compress: ?Compress) callconv(.c) ?*Writer {
    return kiwi_parquet_create_codec(fd, fields, n, if (compress != null) 6 else 0, compress);
}

fn kiwi_parquet_create_codec(fd: c_int, fields: [*]const Field, n: usize, codec: u32, compress: ?Compress) callconv(.c) ?*Writer {
    if ((codec == 0) != (compress == null) or (codec != 0 and codec != 1 and codec != 6 and codec != 7)) return null;
    if (fd < 0 or n == 0 or n > 65535) return null;
    const w = c_alloc.create(Writer) catch return null;
    w.* = .{ .alloc = c_alloc, .fd = fd, .fields = fields[0..n], .compress = compress, .codec = codec };
    w.footer.schema(c_alloc, w.fields) catch {
        kiwi_parquet_destroy(w);
        return null;
    };
    w.write("PAR1") catch {
        kiwi_parquet_destroy(w);
        return null;
    };
    return w;
}

noinline fn status(w: *Writer, result: anyerror!void) c_int {
    result catch |err| {
        w.closed = true;
        return switch (err) {
            error.OutOfMemory => 11,
            error.Invalid, error.Overflow => 4,
            else => 10,
        };
    };
    return 0;
}

fn kiwi_parquet_column(w: *Writer, s: *const arrow.ArrowSchema, a: *const arrow.ArrowArray, mask: ?*const arrow.ArrowArray) callconv(.c) c_int {
    return status(w, w.column(s, a, mask));
}
fn kiwi_parquet_copy(w: *Writer, fd: c_int, rows: usize, info: *const Chunk) callconv(.c) c_int {
    return status(w, w.copy(fd, rows, info.*));
}
fn kiwi_parquet_finish(w: *Writer) callconv(.c) c_int {
    return status(w, w.finish());
}
fn kiwi_parquet_destroy(w: *Writer) callconv(.c) void {
    w.deinitBuffers();
    c_alloc.destroy(w);
}

test "toparquet round-trips flat tables, nulls, empty tables, row groups, and validates options" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();

    const ok1 = try s.eval(
        "t:+`b`i`f`s`txt!(1010b; 1 0N 3 4; 1.5 0n 3.5 4.5; `a`b`a`c; (\"hi\";\"\";\"kiwi\";\"ok\")); " ++
            "raw:toparquet t; t2:fromparquet[(); raw; (); 1b]; " ++
            "(t2[`b]~t[`b]) & (t2[`i]~t[`i]) & (t2[`s]~t[`s]) & (1.5=t2[`f][0]) & (^t2[`f][1]) & (4.5=t2[`f][3])",
    );
    defer s.heap.release(ok1);
    try std.testing.expect(ok1.isBool() and ok1.asBool());

    const ok2 = try s.eval(
        "t:+`a`b!(1 2 3 4 5; 10.0 20.0 30.0 40.0 50.0); " ++
            "raw:toparquet[t; `codec`rowgroups!(`none; 2)]; t2:fromparquet raw; " ++
            "(t2[`a]~t[`a]) & (t2[`b]~t[`b])",
    );
    defer s.heap.release(ok2);
    try std.testing.expect(ok2.isBool() and ok2.asBool());

    const empty_n = try s.eval("#fromparquet[toparquet[+`a`b!(0#0; 0#0.0)]]");
    defer s.heap.release(empty_n);
    try std.testing.expectEqual(@as(i64, 0), empty_n.asInt());

    try std.testing.expectError(error.Domain, s.eval("toparquet[+`a!(,1); `bogus]"));
    try std.testing.expectError(error.Domain, s.eval("toparquet[+`a!(,1); (`badopt)!,1]"));
    try std.testing.expectError(error.Domain, s.eval("toparquet[+`a!(,1); (`rowgroups)!,0]"));
}
