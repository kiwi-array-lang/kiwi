//! Streaming flat Parquet writer. Descriptors and Arrow views are borrowed.
//! Only the compact footer and reusable column scratch survive between calls.
const std = @import("std");
const pages = @import("parquet_plain.zig");
const arrow = @import("arrow.zig");
const alloc = std.heap.c_allocator;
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

    noinline fn byte(c: *Compact, b: u8) !void {
        try c.buf.append(alloc, b);
    }
    noinline fn uint(c: *Compact, value: u64) !void {
        var n = value;
        while (n >= 128) : (n >>= 7) try c.byte(@as(u8, @truncate(n)) | 128);
        try c.byte(@intCast(n));
    }
    noinline fn number(c: *Compact, header: u8, n: u64) !void {
        if (n > std.math.maxInt(i64) or (header & 15 == 5 and n > std.math.maxInt(i32))) return error.Overflow;
        try c.byte(header);
        try c.uint(n << 1);
    }
    noinline fn binary(c: *Compact, header: u8, data: []const u8) !void {
        try c.byte(header);
        try c.uint(data.len);
        try c.buf.appendSlice(alloc, data);
    }
    noinline fn list(c: *Compact, header: u8, wire: u8, len: usize) !void {
        try c.byte(header);
        try c.byte(@as(u8, @intCast(@min(len, 15))) << 4 | wire);
        if (len >= 15) try c.uint(len);
    }
    fn schema(c: *Compact, fields: []const Field) !void {
        try c.number(0x15, 1);
        try c.list(0x19, 12, fields.len + 1);
        try c.binary(0x48, "schema");
        try c.number(0x15, fields.len);
        try c.byte(0);
        for (fields) |f| {
            const name = std.mem.span(f.name);
            if (name.len == 0 or name.len > 65535) return error.Invalid;
            try c.number(0x15, f.physical());
            try c.number(0x25, 1); // OPTIONAL
            try c.binary(0x18, name);
            switch (f.kind) {
                0, 2, 5 => {},
                6 => try c.number(0x25, 0), // UTF8
                // LogicalType.TIMESTAMP(false, MICROS)
                10 => try c.buf.appendSlice(alloc, &.{ 0x6c, 0x8c, 0x12, 0x1c, 0x2c, 0, 0, 0, 0 }),
                else => return error.Invalid,
            }
            try c.byte(0);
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
    fd: c_int,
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

    fn write(w: *Writer, data: []const u8) !void {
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
    }

    fn begin(w: *Writer, n: usize) !Field {
        if (w.closed or n == 0 or n > std.math.maxInt(i32)) return error.Invalid;
        if (w.col == 0) {
            w.batch = n;
            w.raw_size = 0;
            try w.metadata.list(0x19, 12, w.fields.len);
        } else if (w.batch != n) return error.Invalid;
        return w.fields[w.col];
    }

    fn record(w: *Writer, info: Chunk) !void {
        const f = w.fields[w.col];
        const c = &w.metadata;
        const offset = w.offset - info.length;
        try c.number(0x26, offset);
        try c.byte(0x1c);
        try c.number(0x15, f.physical());
        try c.list(0x19, 5, @popCount(info.encodings));
        for ([_]u8{ 0, 2, 3, 5, 8, 9 }) |v| if (info.encodings & (@as(u32, 1) << @intCast(v)) != 0) try c.uint(v * 2);
        try c.list(0x19, 8, 1);
        const name = std.mem.span(f.name);
        try c.uint(name.len);
        try c.buf.appendSlice(alloc, name);
        try c.number(0x15, info.codec);
        try c.number(0x16, w.batch);
        try c.number(0x16, info.raw);
        try c.number(0x16, info.length);
        try c.number(0x26, offset + info.prefix);
        if (info.prefix != 0) try c.number(0x26, offset);
        try c.byte(if (info.prefix != 0) 0x1c else 0x3c);
        if (info.nulls >= 0) try c.number(0x36, @intCast(info.nulls));
        if (info.min != null and info.max != null and @max(info.min_len, info.max_len) <= 4096) {
            try c.binary(if (info.nulls >= 0) 0x28 else 0x58, info.max.?[0..info.max_len]);
            try c.binary(0x18, info.min.?[0..info.min_len]);
        }
        try c.buf.appendSlice(alloc, &.{ 0, 0, 0 });
        w.raw_size = try std.math.add(u64, w.raw_size, info.raw);
        w.col += 1;
        if (w.col == w.fields.len) {
            try c.number(0x16, w.raw_size);
            try c.number(0x16, w.batch);
            try c.byte(0);
            w.col = 0;
            w.rows += w.batch;
            w.groups += 1;
        }
        if (c.buf.items.len > 64 << 20) return error.Overflow;
    }

    fn page(w: *Writer, raw: []const u8, count: usize, dictionary: bool, encoding: u8) !usize {
        var data = raw;
        if (w.compress) |compress| {
            try w.compressed.resize(alloc, raw.len + raw.len / @as(usize, if (w.codec == 1) 6 else 128) + 1024);
            const dst = w.compressed.items;
            const size = compress(dst.ptr, dst.len, raw.ptr, raw.len, 3);
            if (size == 0 or size > dst.len) return error.Codec;
            data = dst[0..size];
        }
        const h = &w.header;
        h.buf.clearRetainingCapacity();
        try h.number(0x15, if (dictionary) 2 else 0);
        try h.number(0x15, raw.len);
        try h.number(0x15, data.len);
        try h.byte(if (dictionary) 0x4c else 0x2c);
        try h.number(0x15, count);
        try h.number(0x15, encoding);
        if (!dictionary) {
            try h.number(0x15, 3);
            try h.number(0x15, 3);
        }
        try h.buf.appendSlice(alloc, &.{ 0, 0 });
        try w.write(h.buf.items);
        try w.write(data);
        return h.buf.items.len + raw.len;
    }

    fn column(w: *Writer, s: *const arrow.ArrowSchema, a: *const arrow.ArrowArray, mask: ?*const arrow.ArrowArray) !void {
        if (a.length <= 0 or a.length > 1000000) return error.Invalid;
        const n: usize = @intCast(a.length);
        const f = try w.begin(n);
        const typ = f.physical();
        var stats: [3]usize = undefined;
        try w.raw.resize(alloc, n * @as(usize, if (typ == 6) 32 else 9) + 16);
        const raw = while (true) {
            const buf = w.raw.items;
            const used = pages.plain(s, a, mask, typ, buf.ptr, buf.len, &stats);
            if (used == 0) return error.Invalid;
            if (used <= buf.len) break buf[0..used];
            try w.raw.resize(alloc, used);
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
            try w.dict.resize(alloc, @max(scratch, split_size));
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
            try w.dict.resize(alloc, capacity);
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

    fn copy(w: *Writer, fd: c_int, rows: usize, chunk: Chunk) !void {
        _ = try w.begin(rows);
        if (fd == w.fd or chunk.codec != 6 or chunk.encodings == 0 or
            chunk.encodings & ~@as(u32, allowed_encodings) != 0 or chunk.prefix >= chunk.length or
            chunk.start > std.math.maxInt(i64) or chunk.length > std.math.maxInt(i64) - chunk.start or
            chunk.nulls < -1 or chunk.nulls > @as(i64, @intCast(rows))) return error.Invalid;
        try w.raw.resize(alloc, @intCast(@min(chunk.length, 1 << 20)));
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

    fn finish(w: *Writer) !void {
        if (w.closed or w.col != 0) return error.Invalid;
        w.closed = true;
        const c = &w.footer;
        try c.number(0x16, w.rows);
        try c.list(0x19, 12, w.groups);
        const start = w.offset;
        try w.write(c.buf.items);
        try w.write(w.metadata.buf.items);
        // Modern min_value/max_value statistics require an explicit
        // type-defined order for each leaf. The schema is flat.
        c.buf.clearRetainingCapacity();
        try c.binary(0x28, "Kiwi");
        try c.list(0x19, 12, w.fields.len);
        for (w.fields) |_| try c.buf.appendSlice(alloc, &.{ 0x1c, 0, 0 });
        try c.byte(0);
        try w.write(c.buf.items);
        var length: [4]u8 = undefined;
        std.mem.writeInt(u32, &length, std.math.cast(u32, w.offset - start) orelse return error.Overflow, .little);
        try w.write(&length);
        try w.write("PAR1");
    }
};

export fn kiwi_parquet_create(fd: c_int, fields: [*]const Field, n: usize, compress: ?Compress) ?*Writer {
    return kiwi_parquet_create_codec(fd, fields, n, if (compress != null) 6 else 0, compress);
}

export fn kiwi_parquet_create_codec(fd: c_int, fields: [*]const Field, n: usize, codec: u32, compress: ?Compress) ?*Writer {
    if ((codec == 0) != (compress == null) or (codec != 0 and codec != 1 and codec != 6 and codec != 7)) return null;
    if (fd < 0 or n == 0 or n > 65535) return null;
    const w = alloc.create(Writer) catch return null;
    w.* = .{ .fd = fd, .fields = fields[0..n], .compress = compress, .codec = codec };
    w.footer.schema(w.fields) catch {
        kiwi_parquet_destroy(w);
        return null;
    };
    w.write("PAR1") catch {
        kiwi_parquet_destroy(w);
        return null;
    };
    return w;
}

fn status(w: *Writer, result: anyerror!void) c_int {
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

export fn kiwi_parquet_column(w: *Writer, s: *const arrow.ArrowSchema, a: *const arrow.ArrowArray, mask: ?*const arrow.ArrowArray) c_int {
    return status(w, w.column(s, a, mask));
}
export fn kiwi_parquet_copy(w: *Writer, fd: c_int, rows: usize, info: *const Chunk) c_int {
    return status(w, w.copy(fd, rows, info.*));
}
export fn kiwi_parquet_finish(w: *Writer) c_int {
    return status(w, w.finish());
}
export fn kiwi_parquet_destroy(w: *Writer) void {
    inline for (.{ &w.raw, &w.dict, &w.compressed, &w.header.buf, &w.footer.buf, &w.metadata.buf }) |b| b.deinit(alloc);
    alloc.destroy(w);
}
