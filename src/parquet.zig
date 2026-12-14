const std = @import("std");
const builtin = @import("builtin");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const session_mod = @import("session.zig");
const arrow_mod = @import("arrow.zig");
const ipc_mod = @import("ipc.zig");
const morsel_mod = @import("morsel.zig");
const compile_mod = @import("compile.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const DType = heap_mod.DType;
const Heap = heap_mod.Heap;
const DenseHeader = heap_mod.DenseHeader;
const Session = session_mod.Session;
const SymbolTable = compile_mod.SymbolTable;

pub const SymSpec = struct {
    all: bool = false,
    null_masks: bool = false,
    cols: ?[]const []const u8 = null,

    pub fn matches(self: SymSpec, col_name: []const u8) bool {
        if (self.all) return true;
        if (self.cols) |list| {
            for (list) |name| {
                if (std.mem.eql(u8, name, col_name)) return true;
            }
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// Compression Codecs: Snappy (~60 LOC), GZIP (std.compress.flate), ZSTD (std.compress.zstd)
// ---------------------------------------------------------------------------

fn readUvarint(bytes: []const u8, pos: *usize) KError!u64 {
    var result: u64 = 0;
    var shift: u6 = 0;
    while (pos.* < bytes.len) {
        const b = bytes[pos.*];
        pos.* += 1;
        result |= @as(u64, b & 0x7F) << shift;
        if ((b & 0x80) == 0) return result;
        if (shift >= 63) return error.Parse;
        shift += 7;
    }
    return error.Parse;
}

inline fn zigzagDecode(u: u64) i64 {
    return @as(i64, @bitCast(u >> 1)) ^ -@as(i64, @intCast(u & 1));
}

pub fn decompressSnappy(alloc: std.mem.Allocator, src: []const u8) KError![]u8 {
    var pos: usize = 0;
    const uncomp_len: usize = @intCast(try readUvarint(src, &pos));
    var out = try alloc.alloc(u8, uncomp_len);
    errdefer alloc.free(out);
    var out_pos: usize = 0;

    while (pos < src.len) {
        const b = src[pos];
        pos += 1;
        const tag = b & 0x03;
        if (tag == 0) {
            var lit_len: usize = @as(usize, b >> 2) + 1;
            if (lit_len > 60) {
                const extra = lit_len - 60;
                if (pos + extra > src.len) return error.Parse;
                var n: usize = 0;
                for (0..extra) |k| n |= @as(usize, src[pos + k]) << @intCast(k * 8);
                pos += extra;
                lit_len = n + 1;
            }
            if (pos + lit_len > src.len or out_pos + lit_len > uncomp_len) return error.Parse;
            // Inline short copies. Extra bytes are in bounds and overwritten
            // before they can become a back-reference or returned output.
            if (lit_len <= 16 and src.len - pos >= 16 and uncomp_len - out_pos >= 16) {
                @memcpy(out[out_pos..][0..16], src[pos..][0..16]);
            } else @memcpy(out[out_pos .. out_pos + lit_len], src[pos .. pos + lit_len]);
            pos += lit_len;
            out_pos += lit_len;
        } else {
            var copy_len: usize = 0;
            var offset: usize = 0;
            if (tag == 1) {
                if (pos >= src.len) return error.Parse;
                copy_len = @as(usize, (b >> 2) & 0x07) + 4;
                offset = (@as(usize, b & 0xE0) << 3) | @as(usize, src[pos]);
                pos += 1;
            } else if (tag == 2) {
                if (pos + 2 > src.len) return error.Parse;
                copy_len = @as(usize, b >> 2) + 1;
                offset = std.mem.readInt(u16, src[pos..][0..2], .little);
                pos += 2;
            } else {
                if (pos + 4 > src.len) return error.Parse;
                copy_len = @as(usize, b >> 2) + 1;
                offset = std.mem.readInt(u32, src[pos..][0..4], .little);
                pos += 4;
            }
            if (offset == 0 or offset > out_pos or out_pos + copy_len > uncomp_len) return error.Parse;
            // A full word must fit entirely inside the decoded prefix.
            if (offset >= 16 and copy_len <= 16 and uncomp_len - out_pos >= 16) {
                @memcpy(out[out_pos..][0..16], out[out_pos - offset ..][0..16]);
                out_pos += copy_len;
            } else if (offset == 1) {
                @memset(out[out_pos .. out_pos + copy_len], out[out_pos - 1]);
                out_pos += copy_len;
            } else {
                var rem = copy_len;
                while (rem > 0) {
                    const chunk = @min(rem, offset);
                    @memcpy(out[out_pos .. out_pos + chunk], out[out_pos - offset .. out_pos - offset + chunk]);
                    out_pos += chunk;
                    rem -= chunk;
                }
            }
        }
    }
    if (out_pos != uncomp_len) return error.Parse;
    return out;
}

fn decompressGzip(alloc: std.mem.Allocator, src: []const u8) KError![]u8 {
    @branchHint(.cold);
    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    var in: std.Io.Reader = .fixed(src);
    var dec: std.compress.flate.Decompress = .init(&in, .gzip, &.{});
    _ = dec.reader.streamRemaining(&out.writer) catch return error.Parse;
    return out.toOwnedSlice() catch return error.OutOfMemory;
}

fn decompressLz4Raw(alloc: std.mem.Allocator, src: []const u8, uncomp_len: usize) KError![]u8 {
    var out = try alloc.alloc(u8, uncomp_len);
    errdefer alloc.free(out);
    var si: usize = 0;
    var di: usize = 0;
    while (si < src.len) {
        const token = src[si];
        si += 1;
        var lit_len: usize = token >> 4;
        if (lit_len == 15) {
            while (si < src.len) {
                const add = src[si];
                si += 1;
                lit_len += add;
                if (add != 255) break;
            }
        }
        if (si + lit_len > src.len or di + lit_len > uncomp_len) return error.Parse;
        @memcpy(out[di .. di + lit_len], src[si .. si + lit_len]);
        si += lit_len;
        di += lit_len;
        if (si >= src.len) break;
        if (si + 2 > src.len) return error.Parse;
        const off: usize = std.mem.readInt(u16, src[si..][0..2], .little);
        si += 2;
        if (off == 0 or off > di) return error.Parse;
        var mlen: usize = (token & 0x0F) + 4;
        if ((token & 0x0F) == 15) {
            while (si < src.len) {
                const add = src[si];
                si += 1;
                mlen += add;
                if (add != 255) break;
            }
        }
        if (di + mlen > uncomp_len) return error.Parse;
        if (off == 1) {
            @memset(out[di .. di + mlen], out[di - 1]);
            di += mlen;
        } else {
            var rem = mlen;
            while (rem > 0) {
                const chunk = @min(rem, off);
                @memcpy(out[di .. di + chunk], out[di - off .. di - off + chunk]);
                di += chunk;
                rem -= chunk;
            }
        }
    }
    if (di != uncomp_len) return error.Parse;
    return out;
}

fn decompressPage(alloc: std.mem.Allocator, codec: i32, src: []const u8, uncomp_len: usize) KError![]u8 {
    return switch (codec) {
        0 => blk: { // UNCOMPRESSED
            const buf = try alloc.alloc(u8, src.len);
            @memcpy(buf, src);
            break :blk buf;
        },
        1 => @call(.never_inline, decompressSnappy, .{ alloc, src }),
        2 => @call(.never_inline, decompressGzip, .{ alloc, src }),
        6 => @call(.never_inline, ipc_mod.decompressZstdKnown, .{ alloc, src, uncomp_len }),
        7 => @call(.never_inline, decompressLz4Raw, .{ alloc, src, uncomp_len }),
        else => error.Unsupported,
    };
}

// ---------------------------------------------------------------------------
// Minimal Thrift Compact Protocol Reader (parquet.thrift subset)
// ---------------------------------------------------------------------------

const ThriftReader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn readByte(self: *ThriftReader) KError!u8 {
        if (self.pos >= self.buf.len) return error.Parse;
        const b = self.buf[self.pos];
        self.pos += 1;
        return b;
    }

    fn readVarU64(self: *ThriftReader) KError!u64 {
        return readUvarint(self.buf, &self.pos);
    }

    fn readI32(self: *ThriftReader) KError!i32 {
        return @truncate(zigzagDecode(try self.readVarU64()));
    }

    fn readI64(self: *ThriftReader) KError!i64 {
        return zigzagDecode(try self.readVarU64());
    }

    fn readBytes(self: *ThriftReader) KError![]const u8 {
        const len: usize = @intCast(try self.readVarU64());
        if (self.pos + len > self.buf.len) return error.Parse;
        const sl = self.buf[self.pos .. self.pos + len];
        self.pos += len;
        return sl;
    }

    const FieldHdr = struct {
        id: i16,
        wire_type: u4,
    };

    fn nextField(self: *ThriftReader, last_id: *i16) KError!?FieldHdr {
        const b = try self.readByte();
        if (b == 0) return null;
        const wire_type: u4 = @truncate(b & 0x0F);
        const delta: i16 = @intCast(b >> 4);
        const id: i16 = if (delta != 0) last_id.* + delta else @truncate(zigzagDecode(try self.readVarU64()));
        last_id.* = id;
        return .{ .id = id, .wire_type = wire_type };
    }

    fn readListHdr(self: *ThriftReader) KError!struct { elem_type: u4, len: usize } {
        const b = try self.readByte();
        const elem_type: u4 = @truncate(b & 0x0F);
        var len: usize = b >> 4;
        if (len == 15) len = @intCast(try self.readVarU64());
        return .{ .elem_type = elem_type, .len = len };
    }

    noinline fn skipValue(self: *ThriftReader, wire_type: u4) KError!void {
        switch (wire_type) {
            1, 2 => {}, // bool true/false encoded in tag
            3 => _ = try self.readByte(), // i8
            4, 5, 6 => _ = try self.readVarU64(), // i16/i32/i64 zigzag
            7 => { // double (8 bytes)
                if (self.pos + 8 > self.buf.len) return error.Parse;
                self.pos += 8;
            },
            8 => _ = try self.readBytes(),
            9, 10 => { // list / set
                const lh = try self.readListHdr();
                for (0..lh.len) |_| try self.skipValue(lh.elem_type);
            },
            11 => { // map
                const size: usize = @intCast(try self.readVarU64());
                if (size > 0) {
                    const kv = try self.readByte();
                    const kt: u4 = @truncate(kv >> 4);
                    const vt: u4 = @truncate(kv & 0x0F);
                    for (0..size) |_| {
                        try self.skipValue(kt);
                        try self.skipValue(vt);
                    }
                }
            },
            12 => { // struct
                var last: i16 = 0;
                while (try self.nextField(&last)) |f| try self.skipValue(f.wire_type);
            },
            else => return error.Parse,
        }
    }
};

// ---------------------------------------------------------------------------
// Parquet Metadata Structs
// ---------------------------------------------------------------------------

const SchemaElem = struct {
    null_sym: u32 = 0,
    phys_type: i32 = -1,
    type_length: i32 = 0,
    repetition: i32 = 0, // 0=REQUIRED, 1=OPTIONAL, 2=REPEATED
    name: []const u8 = "",
    num_children: i32 = 0,
    converted_type: i32 = -1,
    scale: i32 = 0,
    is_date: bool = false,
    is_float16: bool = false,
    is_decimal: bool = false,
};

const ColMeta = struct {
    phys_type: i32 = -1,
    codec: i32 = 0,
    num_values: i64 = 0,
    total_compressed_size: i64 = 0,
    data_page_offset: i64 = 0,
    dict_page_offset: i64 = 0,
    has_dict_offset: bool = false,
    null_count: i64 = -1,
    min_bytes: []const u8 = &.{},
    max_bytes: []const u8 = &.{},
    has_modern_minmax: bool = false,
};

pub const PredOp = enum(u8) { eq, lt, le, gt, ge };

pub const Predicate = struct {
    col: []const u8,
    op: PredOp,
    val: Value,
};

const RowGroupMeta = struct {
    columns: []ColMeta,
    num_rows: i64 = 0,
};

const PageHdr = struct {
    page_type: i32 = -1,
    uncompressed_size: i32 = 0,
    compressed_size: i32 = 0,
    num_values: i32 = 0,
    num_nulls: i32 = 0,
    encoding: i32 = 0,
    def_levels_byte_len: i32 = 0,
    rep_levels_byte_len: i32 = 0,
    v2_is_compressed: bool = true,
};

noinline fn parseSchemaElement(r: *ThriftReader) KError!SchemaElem {
    var se: SchemaElem = .{};
    var last: i16 = 0;
    while (try r.nextField(&last)) |f| {
        switch (f.id) {
            1 => se.phys_type = try r.readI32(),
            2 => se.type_length = try r.readI32(),
            3 => se.repetition = try r.readI32(),
            4 => se.name = try r.readBytes(),
            5 => se.num_children = try r.readI32(),
            6 => {
                se.converted_type = try r.readI32();
                if (se.converted_type == 5) se.is_decimal = true;
                if (se.converted_type == 6) se.is_date = true;
            },
            7 => se.scale = try r.readI32(),
            10 => { // LogicalType union struct
                var llast: i16 = 0;
                while (try r.nextField(&llast)) |lf| {
                    if (lf.id == 5) { // DECIMAL { 1: scale, 2: precision }
                        se.is_decimal = true;
                        var dlast: i16 = 0;
                        while (try r.nextField(&dlast)) |df| {
                            if (df.id == 1) se.scale = try r.readI32() else try r.skipValue(df.wire_type);
                        }
                        continue;
                    }
                    if (lf.id == 6) se.is_date = true;
                    if (lf.id == 15) se.is_float16 = true;
                    try r.skipValue(lf.wire_type);
                }
            },
            else => try r.skipValue(f.wire_type),
        }
    }
    return se;
}

noinline fn parseColMeta(r: *ThriftReader) KError!ColMeta {
    var cm: ColMeta = .{};
    var last: i16 = 0;
    while (try r.nextField(&last)) |f| {
        switch (f.id) {
            1 => cm.phys_type = try r.readI32(),
            4 => cm.codec = try r.readI32(),
            5 => cm.num_values = try r.readI64(),
            7 => cm.total_compressed_size = try r.readI64(),
            9 => cm.data_page_offset = try r.readI64(),
            11 => {
                cm.dict_page_offset = try r.readI64();
                cm.has_dict_offset = true;
            },
            12 => { // Statistics
                var legacy_min: []const u8 = &.{};
                var legacy_max: []const u8 = &.{};
                var slast: i16 = 0;
                while (try r.nextField(&slast)) |sf| {
                    switch (sf.id) {
                        1 => legacy_max = try r.readBytes(),
                        2 => legacy_min = try r.readBytes(),
                        3 => cm.null_count = try r.readI64(),
                        5 => {
                            cm.max_bytes = try r.readBytes();
                            cm.has_modern_minmax = true;
                        },
                        6 => {
                            cm.min_bytes = try r.readBytes();
                            cm.has_modern_minmax = true;
                        },
                        else => try r.skipValue(sf.wire_type),
                    }
                }
                if (!cm.has_modern_minmax and cm.phys_type >= 0 and cm.phys_type <= 5) {
                    cm.min_bytes = legacy_min;
                    cm.max_bytes = legacy_max;
                }
            },
            else => try r.skipValue(f.wire_type),
        }
    }
    return cm;
}

noinline fn parseRowGroup(alloc: std.mem.Allocator, r: *ThriftReader) KError!RowGroupMeta {
    var cols: std.ArrayListUnmanaged(ColMeta) = .empty;
    errdefer cols.deinit(alloc);
    var num_rows: i64 = 0;
    var last: i16 = 0;
    while (try r.nextField(&last)) |f| {
        switch (f.id) {
            1 => {
                const lh = try r.readListHdr();
                try cols.ensureTotalCapacity(alloc, lh.len);
                for (0..lh.len) |_| {
                    var cm: ColMeta = .{};
                    var clast: i16 = 0;
                    while (try r.nextField(&clast)) |cf| {
                        if (cf.id == 3) {
                            cm = try parseColMeta(r);
                        } else {
                            try r.skipValue(cf.wire_type);
                        }
                    }
                    cols.appendAssumeCapacity(cm);
                }
            },
            3 => num_rows = try r.readI64(),
            else => try r.skipValue(f.wire_type),
        }
    }
    return .{ .columns = try cols.toOwnedSlice(alloc), .num_rows = num_rows };
}

fn parsePageHeader(r: *ThriftReader) KError!PageHdr {
    var ph: PageHdr = .{};
    var last: i16 = 0;
    while (try r.nextField(&last)) |f| {
        switch (f.id) {
            1 => ph.page_type = try r.readI32(),
            2 => ph.uncompressed_size = try r.readI32(),
            3 => ph.compressed_size = try r.readI32(),
            5 => { // DataPageHeader v1
                var dlast: i16 = 0;
                while (try r.nextField(&dlast)) |df| {
                    switch (df.id) {
                        1 => ph.num_values = try r.readI32(),
                        2 => ph.encoding = try r.readI32(),
                        else => try r.skipValue(df.wire_type),
                    }
                }
            },
            7 => { // DictionaryPageHeader
                var dlast: i16 = 0;
                while (try r.nextField(&dlast)) |df| {
                    switch (df.id) {
                        1 => ph.num_values = try r.readI32(),
                        2 => ph.encoding = try r.readI32(),
                        else => try r.skipValue(df.wire_type),
                    }
                }
            },
            8 => { // DataPageHeaderV2
                var dlast: i16 = 0;
                while (try r.nextField(&dlast)) |df| {
                    switch (df.id) {
                        1 => ph.num_values = try r.readI32(),
                        2 => ph.num_nulls = try r.readI32(),
                        4 => ph.encoding = try r.readI32(),
                        5 => ph.def_levels_byte_len = try r.readI32(),
                        6 => ph.rep_levels_byte_len = try r.readI32(),
                        7 => ph.v2_is_compressed = (df.wire_type == 1),
                        else => try r.skipValue(df.wire_type),
                    }
                }
            },
            else => try r.skipValue(f.wire_type),
        }
    }
    return ph;
}

// ---------------------------------------------------------------------------
// RLE / Bit-Packed Hybrid & Delta Encodings
// ---------------------------------------------------------------------------

fn decodeRleBitPacked(
    src: []const u8,
    bit_width: u6,
    out: []u32,
) KError!void {
    if (out.len == 0) return;
    if (bit_width == 0) {
        @memset(out, 0);
        return;
    }
    const byte_width: usize = (@as(usize, bit_width) + 7) / 8;
    const mask: u64 = if (bit_width == 32) 0xFFFFFFFF else (@as(u64, 1) << bit_width) - 1;
    var pos: usize = 0;
    var out_i: usize = 0;

    while (out_i < out.len and pos < src.len) {
        const hdr = try readUvarint(src, &pos);
        if ((hdr & 1) == 0) {
            // RLE run
            const count: usize = @intCast(hdr >> 1);
            if (pos + byte_width > src.len) return error.Parse;
            var val: u32 = 0;
            for (0..byte_width) |b| val |= @as(u32, src[pos + b]) << @intCast(b * 8);
            pos += byte_width;
            const take = @min(count, out.len - out_i);
            @memset(out[out_i .. out_i + take], val);
            out_i += take;
        } else {
            // Bit-packed run (groups of 8 values)
            if (hdr >> 1 > (src.len - pos) / bit_width) return error.Parse;
            const groups: usize = @intCast(hdr >> 1);
            const total_vals = groups * 8;
            const total_bytes = groups * bit_width;
            var bit_pos: usize = 0;
            const take = @min(total_vals, out.len - out_i);
            const end = out_i + take;
            // Four indices start at bit 0 or 4. Even at 15 bits each
            // they fit in one word. Leave short tails to the scalar loop.
            if (bit_width <= 15) {
                while (end - out_i >= 4 and src.len - pos - (bit_pos >> 3) >= 8) {
                    const word = std.mem.readInt(u64, src[pos + (bit_pos >> 3) ..][0..8], .little) >> @intCast(bit_pos & 7);
                    inline for (0..4) |j| out[out_i + j] = @intCast((word >> @as(u6, @intCast(bit_width * j))) & mask);
                    bit_pos += @as(usize, bit_width) * 4;
                    out_i += 4;
                }
            }
            while (out_i < end) {
                const byte_i = pos + (bit_pos >> 3);
                const bit_off: u6 = @intCast(bit_pos & 7);
                const acc: u64 = if (byte_i + 8 <= src.len)
                    std.mem.readInt(u64, src[byte_i..][0..8], .little)
                else blk: {
                    var v: u64 = 0;
                    const avail = src.len - byte_i;
                    for (0..avail) |k| v |= @as(u64, src[byte_i + k]) << @intCast(k * 8);
                    break :blk v;
                };
                out[out_i] = @intCast((acc >> bit_off) & mask);
                out_i += 1;
                bit_pos += bit_width;
            }
            pos += total_bytes;
        }
    }
    if (out_i < out.len) return error.Parse;
}

fn decodeDeltaBinaryPacked(alloc: std.mem.Allocator, src: []const u8, pos: *usize) KError![]i64 {
    @branchHint(.cold);
    const block_size: usize = @intCast(try readUvarint(src, pos));
    const miniblocks: usize = @intCast(try readUvarint(src, pos));
    const total_vals: usize = @intCast(try readUvarint(src, pos));
    const first_val = zigzagDecode(try readUvarint(src, pos));
    if (miniblocks == 0 or block_size < miniblocks) return error.Parse;
    const vals_per_mini = block_size / miniblocks;

    var out = try alloc.alloc(i64, total_vals);
    errdefer alloc.free(out);
    if (total_vals == 0) return out;
    out[0] = first_val;
    var cur = first_val;
    var written: usize = 1;

    while (written < total_vals) {
        const min_delta = zigzagDecode(try readUvarint(src, pos));
        if (pos.* + miniblocks > src.len) return error.Parse;
        const bws = src[pos.* .. pos.* + miniblocks];
        pos.* += miniblocks;
        for (bws) |bw_raw| {
            const bw: u7 = @intCast(@min(bw_raw, 64));
            const byte_count = (vals_per_mini * @as(usize, bw) + 7) / 8;
            if (pos.* + byte_count > src.len) return error.Parse;
            if (written < total_vals) {
                const take = @min(vals_per_mini, total_vals - written);
                if (bw == 0) {
                    for (0..take) |_| {
                        cur +%= min_delta;
                        out[written] = cur;
                        written += 1;
                    }
                } else if (bw <= 16) {
                    // Narrow deltas fit a small rolling buffer. Consume each
                    // byte once and never read beyond a partial miniblock.
                    var bits: u32 = 0;
                    var held: u8 = 0;
                    var next = pos.*;
                    const mask = (@as(u32, 1) << @intCast(bw)) - 1;
                    for (0..take) |_| {
                        while (held < bw) : (held += 8) {
                            bits |= @as(u32, src[next]) << @intCast(held);
                            next += 1;
                        }
                        cur +%= min_delta +% @as(i64, bits & mask);
                        out[written] = cur;
                        written += 1;
                        bits >>= @intCast(bw);
                        held -= bw;
                    }
                } else {
                    const mask: u128 = if (bw == 64) std.math.maxInt(u64) else (@as(u128, 1) << bw) - 1;
                    var bit_pos: usize = 0;
                    for (0..take) |_| {
                        const bi = pos.* + (bit_pos >> 3);
                        const bo: u7 = @intCast(bit_pos & 7);
                        var acc: u128 = 0;
                        const avail = @min(@as(usize, 16), src.len - bi);
                        for (0..avail) |k| acc |= @as(u128, src[bi + k]) << @intCast(k * 8);
                        const udelta: i64 = @bitCast(@as(u64, @truncate((acc >> bo) & mask)));
                        cur = cur +% min_delta +% udelta;
                        out[written] = cur;
                        written += 1;
                        bit_pos += bw;
                    }
                }
            }
            pos.* += byte_count;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Per-Column Page Decoding into Typed Kiwi Dense Columns
// ---------------------------------------------------------------------------

/// Fast O(1) check whether a bit-width=1 RLE definition-levels stream encodes all 1s (no nulls).
fn isAllOnesRle(src: []const u8, nv: usize) bool {
    if (nv == 0) return true;
    var pos: usize = 0;
    const hdr = readUvarint(src, &pos) catch return false;
    if ((hdr & 1) != 0) return false;
    const count: usize = @intCast(hdr >> 1);
    return count >= nv and pos < src.len and src[pos] == 1;
}

const DictStorage = union(enum) {
    none: void,
    i32s: []i32,
    i64s: []i64,
    f32s: []f32,
    f64s: []f64,
    f16s: []f16,
    syms: []u32,

    fn deinit(self: *DictStorage, alloc: std.mem.Allocator) void {
        switch (self.*) {
            .none => {},
            .i32s => |s| alloc.free(s),
            .i64s => |s| alloc.free(s),
            .f32s => |s| alloc.free(s),
            .f64s => |s| alloc.free(s),
            .f16s => |s| alloc.free(s),
            .syms => |s| alloc.free(s),
        }
        self.* = .none;
    }
};

fn decimalInvScale(scale: i32) f64 {
    if (scale <= 0) return 1.0;
    var p: f64 = 1.0;
    const n: usize = @intCast(@min(scale, 38));
    for (0..n) |_| p *= 10.0;
    return 1.0 / p;
}

fn readBeSignedDecimal(bytes: []const u8) f64 {
    if (bytes.len == 0) return 0.0;
    const neg = (bytes[0] & 0x80) != 0;
    var acc: u128 = if (neg) std.math.maxInt(u128) else 0;
    for (bytes) |b| acc = (acc << 8) | b;
    const signed: i128 = @bitCast(acc);
    return @floatFromInt(signed);
}

fn readInt96Nanos(raw12: []const u8) i64 {
    const nanos_day: i64 = @bitCast(std.mem.readInt(u64, raw12[0..8], .little));
    const julian_day: i64 = std.mem.readInt(i32, raw12[8..12], .little);
    return (julian_day - 2440588) *% 86_400_000_000_000 +% nanos_day;
}

fn decodeDictPage(
    alloc: std.mem.Allocator,
    symbols: ?*SymbolTable,
    want_sym: bool,
    se: SchemaElem,
    n: usize,
    raw: []const u8,
) KError!DictStorage {
    switch (se.phys_type) {
        1 => { // INT32
            if (n * 4 > raw.len) return error.Parse;
            const buf = try alloc.alloc(i32, n);
            if (comptime builtin.cpu.arch.endian() == .little) {
                @memcpy(std.mem.sliceAsBytes(buf), raw[0 .. n * 4]);
            } else {
                for (0..n) |i| buf[i] = std.mem.readInt(i32, raw[i * 4 ..][0..4], .little);
            }
            return .{ .i32s = buf };
        },
        2 => { // INT64
            if (n * 8 > raw.len) return error.Parse;
            const buf = try alloc.alloc(i64, n);
            if (comptime builtin.cpu.arch.endian() == .little) {
                @memcpy(std.mem.sliceAsBytes(buf), raw[0 .. n * 8]);
            } else {
                for (0..n) |i| buf[i] = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
            }
            return .{ .i64s = buf };
        },
        3 => { // INT96 legacy timestamp
            if (n * 12 > raw.len) return error.Parse;
            const buf = try alloc.alloc(i64, n);
            for (0..n) |i| buf[i] = readInt96Nanos(raw[i * 12 ..][0..12]);
            return .{ .i64s = buf };
        },
        4 => { // FLOAT
            if (n * 4 > raw.len) return error.Parse;
            const buf = try alloc.alloc(f32, n);
            if (comptime builtin.cpu.arch.endian() == .little) {
                @memcpy(std.mem.sliceAsBytes(buf), raw[0 .. n * 4]);
            } else {
                for (0..n) |i| buf[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            }
            return .{ .f32s = buf };
        },
        5 => { // DOUBLE
            if (n * 8 > raw.len) return error.Parse;
            const buf = try alloc.alloc(f64, n);
            if (comptime builtin.cpu.arch.endian() == .little) {
                @memcpy(std.mem.sliceAsBytes(buf), raw[0 .. n * 8]);
            } else {
                for (0..n) |i| buf[i] = @bitCast(std.mem.readInt(u64, raw[i * 8 ..][0..8], .little));
            }
            return .{ .f64s = buf };
        },
        6 => { // BYTE_ARRAY (only `.sym` columns reach `decodeColumnChunk`; UTF-8 strings use `decodeStrColumnChunk`)
            if (!want_sym) return error.Internal;
            const st = symbols orelse return error.Internal;
            const syms = try alloc.alloc(u32, n);
            errdefer alloc.free(syms);
            var p: usize = 0;
            for (0..n) |i| {
                if (p + 4 > raw.len) return error.Parse;
                const slen = std.mem.readInt(u32, raw[p..][0..4], .little);
                p += 4;
                if (p + slen > raw.len) return error.Parse;
                syms[i] = try st.intern(raw[p .. p + slen]);
                p += slen;
            }
            return .{ .syms = syms };
        },
        7 => { // FIXED_LEN_BYTE_ARRAY: FLOAT16, DECIMAL, or `.sym` fixed bytes
            if (se.is_float16) {
                if (n * 2 > raw.len) return error.Parse;
                const buf = try alloc.alloc(f16, n);
                if (comptime builtin.cpu.arch.endian() == .little) {
                    @memcpy(std.mem.sliceAsBytes(buf), raw[0 .. n * 2]);
                } else {
                    for (0..n) |i| buf[i] = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
                }
                return .{ .f16s = buf };
            }
            if (se.type_length <= 0) return error.Parse;
            const flen: usize = @intCast(se.type_length);
            if (n * flen > raw.len) return error.Parse;
            if (se.is_decimal and flen <= 16) {
                const inv = decimalInvScale(se.scale);
                const buf = try alloc.alloc(f64, n);
                for (0..n) |i| buf[i] = readBeSignedDecimal(raw[i * flen .. (i + 1) * flen]) * inv;
                return .{ .f64s = buf };
            }
            if (!want_sym) return error.Internal;
            const st = symbols orelse return error.Internal;
            const syms = try alloc.alloc(u32, n);
            errdefer alloc.free(syms);
            for (0..n) |i| syms[i] = try st.intern(raw[i * flen .. (i + 1) * flen]);
            return .{ .syms = syms };
        },
        else => return error.Unsupported,
    }
}

fn decodeColumnChunk(
    alloc: std.mem.Allocator,
    heap: ?*Heap,
    symbols: ?*SymbolTable,
    chunk_bytes: []const u8,
    chunk_base_off: usize,
    se: SchemaElem,
    cm: ColMeta,
    total_rows_out: *Value,
    row_offset: usize,
    needs_main_retry: ?*bool,
) KError!void {
    const start_off: usize = if (cm.has_dict_offset and cm.dict_page_offset > 0 and cm.dict_page_offset < cm.data_page_offset)
        @intCast(cm.dict_page_offset)
    else
        @intCast(cm.data_page_offset);
    if (start_off < chunk_base_off or start_off - chunk_base_off >= chunk_bytes.len) return error.Parse;

    var r = ThriftReader{ .buf = chunk_bytes, .pos = start_off - chunk_base_off };
    var dict = DictStorage{ .none = {} };
    defer dict.deinit(alloc);

    const target_values: usize = @intCast(cm.num_values);
    var values_done: usize = 0;
    const is_optional = se.repetition == 1;

    while (values_done < target_values and r.pos < chunk_bytes.len) {
        const ph = try @call(.never_inline, parsePageHeader, .{&r});
        if (ph.compressed_size < 0 or ph.uncompressed_size < 0) return error.Parse;
        const comp_sz: usize = @intCast(ph.compressed_size);
        const uncomp_sz: usize = @intCast(ph.uncompressed_size);
        if (r.pos + comp_sz > chunk_bytes.len) return error.Parse;
        const raw_page = chunk_bytes[r.pos .. r.pos + comp_sz];
        r.pos += comp_sz;

        if (ph.page_type == 1) continue; // INDEX_PAGE
        if (ph.page_type == 2) { // DICTIONARY_PAGE
            const dn: usize = @intCast(ph.num_values);
            const want_sym = total_rows_out.asObj().dtype == .sym;
            if (cm.codec == 0) {
                dict.deinit(alloc);
                dict = try @call(.never_inline, decodeDictPage, .{ alloc, symbols, want_sym, se, dn, raw_page });
            } else {
                const uncomp = try @call(.never_inline, decompressPage, .{ alloc, cm.codec, raw_page, uncomp_sz });
                defer alloc.free(uncomp);
                dict.deinit(alloc);
                dict = try @call(.never_inline, decodeDictPage, .{ alloc, symbols, want_sym, se, dn, uncomp });
            }
            continue;
        }
        if (ph.page_type != 0 and ph.page_type != 3) return error.Unsupported;

        const nv: usize = @intCast(ph.num_values);
        var def_levels_opt: ?[]u32 = null;
        defer if (def_levels_opt) |dl| alloc.free(dl);
        var non_null: usize = nv;

        var owned_val_buf: ?[]u8 = null;
        defer if (owned_val_buf) |b| alloc.free(b);
        var val_bytes: []const u8 = &.{};

        if (ph.page_type == 0) { // DATA_PAGE v1
            const page_bytes: []const u8 = if (cm.codec == 0) raw_page else blk: {
                const uncomp = try @call(.never_inline, decompressPage, .{ alloc, cm.codec, raw_page, uncomp_sz });
                owned_val_buf = uncomp;
                break :blk uncomp;
            };
            var p: usize = 0;
            if (is_optional) {
                if (p + 4 > page_bytes.len) return error.Parse;
                const def_len: usize = std.mem.readInt(u32, page_bytes[p..][0..4], .little);
                p += 4;
                if (p + def_len > page_bytes.len) return error.Parse;
                const def_slice = page_bytes[p .. p + def_len];
                p += def_len;
                if (def_len > 0 and !isAllOnesRle(def_slice, nv)) {
                    const dl = try alloc.alloc(u32, nv);
                    def_levels_opt = dl;
                    @memset(dl, 1);
                    try @call(.never_inline, decodeRleBitPacked, .{ def_slice, 1, dl });
                    non_null = 0;
                    for (dl) |x| if (x != 0) {
                        non_null += 1;
                    };
                }
            }
            val_bytes = page_bytes[p..];
        } else { // DATA_PAGE_V2
            const rep_len: usize = @intCast(ph.rep_levels_byte_len);
            const def_len: usize = @intCast(ph.def_levels_byte_len);
            if (rep_len + def_len > raw_page.len) return error.Parse;
            if (is_optional and def_len > 0 and ph.num_nulls != 0) {
                const def_slice = raw_page[rep_len .. rep_len + def_len];
                if (!isAllOnesRle(def_slice, nv)) {
                    const dl = try alloc.alloc(u32, nv);
                    def_levels_opt = dl;
                    @memset(dl, 1);
                    try @call(.never_inline, decodeRleBitPacked, .{ def_slice, 1, dl });
                    non_null = 0;
                    for (dl) |x| if (x != 0) {
                        non_null += 1;
                    };
                }
            }
            const data_slice = raw_page[rep_len + def_len ..];
            if (ph.v2_is_compressed and cm.codec != 0) {
                const target_u = if (uncomp_sz >= rep_len + def_len) uncomp_sz - rep_len - def_len else uncomp_sz;
                const uncomp = try @call(.never_inline, decompressPage, .{ alloc, cm.codec, data_slice, target_u });
                owned_val_buf = uncomp;
                val_bytes = uncomp;
            } else {
                val_bytes = data_slice;
            }
        }

        // Ensure target dense column widens to i64 if an INT32 column encounters a null
        if (se.phys_type == 1 and non_null < nv and total_rows_out.asObj().dtype == .i32) {
            if (heap) |h| {
                const old_d: *DenseHeader = @fieldParentPtr("header", total_rows_out.asObj());
                const widened = try array_mod.initDense(h, .i64, old_d.len);
                const wdst = @as(*DenseHeader, @fieldParentPtr("header", widened.asObj())).payloadMut(.i64);
                const osrc = old_d.payloadConst(.i32);
                for (0..old_d.len) |i| wdst[i] = osrc[i];
                h.release(total_rows_out.*);
                total_rows_out.* = widened;
            } else {
                if (needs_main_retry) |flag| flag.* = true;
                return;
            }
        }

        const dst_dense: *DenseHeader = @fieldParentPtr("header", total_rows_out.asObj());
        const base_r = row_offset + values_done;

        // Decode page values by encoding
        if (ph.encoding == 2 or ph.encoding == 8) { // PLAIN_DICTIONARY / RLE_DICTIONARY
            const idxs = try alloc.alloc(u32, non_null);
            defer alloc.free(idxs);
            if (non_null > 0) {
                if (val_bytes.len < 1) return error.Parse;
                if (val_bytes[0] > 32) return error.Parse;
                const bw: u6 = @intCast(val_bytes[0]);
                try @call(.never_inline, decodeRleBitPacked, .{ val_bytes[1..], bw, idxs });
            }
            if (def_levels_opt == null or non_null == nv) {
                try @call(.never_inline, writeDictPageAllValid, .{ alloc, heap, dst_dense, se, &dict, base_r, idxs });
            } else {
                const def_levels = def_levels_opt.?;
                var ni: usize = 0;
                for (0..nv) |i| {
                    const r_idx = base_r + i;
                    const valid = def_levels[i] != 0;
                    const di = if (valid) blk: {
                        const x = idxs[ni];
                        ni += 1;
                        break :blk x;
                    } else 0;
                    try writeDictValue(heap, dst_dense, se, &dict, r_idx, valid, di);
                }
            }
        } else if (ph.encoding == 0) { // PLAIN
            const eff_def: ?[]const u32 = if (non_null == nv) null else def_levels_opt;
            try @call(.never_inline, decodePlainPage, .{ heap, symbols, dst_dense, se, val_bytes, eff_def, base_r, nv, non_null });
        } else if (ph.encoding == 3 and se.phys_type == 0) { // RLE booleans
            @branchHint(.cold);
            const bits = try alloc.alloc(u32, non_null);
            defer alloc.free(bits);
            if (non_null > 0) {
                var p: usize = 0;
                if (ph.page_type == 0) {
                    if (val_bytes.len < 4) return error.Parse;
                    p = 4; // RLE boolean v1 has 4-byte length prefix
                }
                try @call(.never_inline, decodeRleBitPacked, .{ val_bytes[p..], 1, bits });
            }
            const bdst = dst_dense.payloadMut(.bit);
            var ni: usize = 0;
            for (0..nv) |i| {
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    if (bits[ni] != 0) {
                        const r_idx = base_r + i;
                        bdst[r_idx >> 6] |= (@as(u64, 1) << @intCast(r_idx & 63));
                    }
                    ni += 1;
                }
            }
        } else if (ph.encoding == 5) { // DELTA_BINARY_PACKED (INT32 / INT64)
            @branchHint(.cold);
            var p: usize = 0;
            const vals = try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p });
            defer alloc.free(vals);
            var ni: usize = 0;
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    if (ni >= vals.len) return error.Parse;
                    const v = if (se.is_date) vals[ni] - arrow_mod.unix_to_k2000_days else vals[ni];
                    if (dst_dense.header.dtype == .i32) {
                        dst_dense.payloadMut(.i32)[r_idx] = @intCast(v);
                    } else if (dst_dense.header.dtype == .f64) {
                        dst_dense.payloadMut(.f64)[r_idx] = @as(f64, @floatFromInt(v)) * decimalInvScale(se.scale);
                    } else {
                        dst_dense.payloadMut(.i64)[r_idx] = v;
                    }
                    ni += 1;
                } else {
                    writeNullCell(heap, dst_dense, r_idx);
                }
            }
        } else if (ph.encoding == 6 and se.phys_type == 6) { // DELTA_LENGTH_BYTE_ARRAY (`.sym` only)
            @branchHint(.cold);
            if (dst_dense.header.dtype != .sym) return error.Internal;
            var p: usize = 0;
            const lens = try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p });
            defer alloc.free(lens);
            var ni: usize = 0;
            const st = symbols orelse return error.Internal;
            const sdst = dst_dense.payloadMut(.sym);
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    if (ni >= lens.len or lens[ni] < 0) return error.Parse;
                    const slen: usize = @intCast(lens[ni]);
                    if (p + slen > val_bytes.len) return error.Parse;
                    sdst[r_idx] = try st.intern(val_bytes[p .. p + slen]);
                    p += slen;
                    ni += 1;
                } else {
                    sdst[r_idx] = se.null_sym;
                }
            }
        } else if (ph.encoding == 7 and se.phys_type == 6) { // DELTA_BYTE_ARRAY (`.sym` only)
            @branchHint(.cold);
            if (dst_dense.header.dtype != .sym) return error.Internal;
            const st = symbols orelse return error.Internal;
            var p: usize = 0;
            const pref_lens = try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p });
            defer alloc.free(pref_lens);
            const suff_lens = try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p });
            defer alloc.free(suff_lens);
            var prev_buf: std.ArrayListUnmanaged(u8) = .empty;
            defer prev_buf.deinit(alloc);
            var ni: usize = 0;
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    if (ni >= pref_lens.len or ni >= suff_lens.len or pref_lens[ni] < 0 or suff_lens[ni] < 0) return error.Parse;
                    const plen: usize = @intCast(pref_lens[ni]);
                    const slen: usize = @intCast(suff_lens[ni]);
                    if (plen > prev_buf.items.len or p + slen > val_bytes.len) return error.Parse;
                    prev_buf.shrinkRetainingCapacity(plen);
                    try prev_buf.appendSlice(alloc, val_bytes[p .. p + slen]);
                    p += slen;
                    dst_dense.payloadMut(.sym)[r_idx] = try st.intern(prev_buf.items);
                    ni += 1;
                } else {
                    dst_dense.payloadMut(.sym)[r_idx] = se.null_sym;
                }
            }
        } else if (ph.encoding == 9 and (se.phys_type == 1 or se.phys_type == 2 or se.phys_type == 4 or se.phys_type == 5)) { // BYTE_STREAM_SPLIT
            @branchHint(.cold);
            const width: usize = if (se.phys_type == 1 or se.phys_type == 4) 4 else 8;
            if (non_null * width > val_bytes.len) return error.Parse;
            var ni: usize = 0;
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    var raw8: [8]u8 = @splat(0);
                    for (0..width) |b| raw8[b] = val_bytes[b * non_null + ni];
                    switch (se.phys_type) {
                        1 => {
                            const iv: i64 = std.mem.readInt(i32, raw8[0..4], .little);
                            const v = if (se.is_date) iv - arrow_mod.unix_to_k2000_days else iv;
                            if (dst_dense.header.dtype == .i32) dst_dense.payloadMut(.i32)[r_idx] = @intCast(v) else dst_dense.payloadMut(.i64)[r_idx] = v;
                        },
                        2 => dst_dense.payloadMut(.i64)[r_idx] = std.mem.readInt(i64, &raw8, .little),
                        4 => dst_dense.payloadMut(.f32)[r_idx] = @bitCast(std.mem.readInt(u32, raw8[0..4], .little)),
                        5 => dst_dense.payloadMut(.f64)[r_idx] = @bitCast(std.mem.readInt(u64, &raw8, .little)),
                        else => unreachable,
                    }
                    ni += 1;
                } else {
                    writeNullCell(heap, dst_dense, r_idx);
                }
            }
        } else {
            return error.Unsupported;
        }
        values_done += nv;
    }
}

fn writeNullCell(_: ?*Heap, dst: *DenseHeader, r_idx: usize) void {
    switch (dst.header.dtype) {
        .i64 => dst.payloadMut(.i64)[r_idx] = value_mod.int_null,
        .f16 => dst.payloadMut(.f16)[r_idx] = std.math.nan(f16),
        .f32 => dst.payloadMut(.f32)[r_idx] = std.math.nan(f32),
        .f64 => dst.payloadMut(.f64)[r_idx] = std.math.nan(f64),
        .sym => dst.payloadMut(.sym)[r_idx] = 0,
        else => {},
    }
}

fn writeDictPageAllValid(
    _: std.mem.Allocator,
    _: ?*Heap,
    dst: *DenseHeader,
    se: SchemaElem,
    dict: *const DictStorage,
    base_r: usize,
    idxs: []const u32,
) KError!void {
    switch (dict.*) {
        .i64s, .f64s => {
            if (dict.* == .i64s and dst.header.dtype == .f64) {
                const sl = dict.i64s;
                const inv = decimalInvScale(se.scale);
                const out = dst.payloadMut(.f64)[base_r .. base_r + idxs.len];
                for (idxs, 0..) |di, i| {
                    if (di >= sl.len) return error.Index;
                    out[i] = @as(f64, @floatFromInt(sl[di])) * inv;
                }
            } else {
                const src_u64: []const u64 = switch (dict.*) {
                    .i64s => |s| @ptrCast(s),
                    .f64s => |s| @ptrCast(s),
                    else => unreachable,
                };
                const dst_u64: []u64 = @as([*]u64, @ptrCast(@alignCast(dst.rawBytes() + heap_mod.dense_payload_offset)))[base_r .. base_r + idxs.len];
                for (idxs, 0..) |di, i| {
                    if (di >= src_u64.len) return error.Index;
                    dst_u64[i] = src_u64[di];
                }
            }
        },
        .f32s => |sl| {
            const out = dst.payloadMut(.f32)[base_r .. base_r + idxs.len];
            for (idxs, 0..) |di, i| {
                if (di >= sl.len) return error.Index;
                out[i] = sl[di];
            }
        },
        .i32s => |sl| {
            const shift: i64 = if (se.is_date) arrow_mod.unix_to_k2000_days else 0;
            if (dst.header.dtype == .i32 and shift == 0) {
                const out = dst.payloadMut(.i32)[base_r .. base_r + idxs.len];
                for (idxs, 0..) |di, i| {
                    if (di >= sl.len) return error.Index;
                    out[i] = sl[di];
                }
            } else if (dst.header.dtype == .f64) {
                const inv = decimalInvScale(se.scale);
                const out = dst.payloadMut(.f64)[base_r .. base_r + idxs.len];
                for (idxs, 0..) |di, i| {
                    if (di >= sl.len) return error.Index;
                    out[i] = @as(f64, @floatFromInt(sl[di])) * inv;
                }
            } else {
                for (idxs, 0..) |di, i| {
                    if (di >= sl.len) return error.Index;
                    const v: i64 = @as(i64, sl[di]) - shift;
                    if (dst.header.dtype == .i32) dst.payloadMut(.i32)[base_r + i] = @intCast(v) else dst.payloadMut(.i64)[base_r + i] = v;
                }
            }
        },
        .f16s => |sl| {
            const out = dst.payloadMut(.f16)[base_r .. base_r + idxs.len];
            for (idxs, 0..) |di, i| {
                if (di >= sl.len) return error.Index;
                out[i] = sl[di];
            }
        },
        .syms => |sl| {
            const out = dst.payloadMut(.sym)[base_r .. base_r + idxs.len];
            for (idxs, 0..) |di, i| {
                if (di >= sl.len) return error.Index;
                out[i] = sl[di];
            }
        },
        .none => return error.Parse,
    }
}

fn writeDictValue(
    heap: ?*Heap,
    dst: *DenseHeader,
    se: SchemaElem,
    dict: *const DictStorage,
    r_idx: usize,
    valid: bool,
    di: u32,
) KError!void {
    if (!valid) {
        if (dst.header.dtype == .sym) dst.payloadMut(.sym)[r_idx] = se.null_sym else writeNullCell(heap, dst, r_idx);
        return;
    }
    switch (dict.*) {
        .i32s => |sl| {
            if (di >= sl.len) return error.Index;
            const v: i64 = if (se.is_date) @as(i64, sl[di]) - arrow_mod.unix_to_k2000_days else sl[di];
            if (dst.header.dtype == .i32)
                dst.payloadMut(.i32)[r_idx] = @intCast(v)
            else if (dst.header.dtype == .f64)
                dst.payloadMut(.f64)[r_idx] = @as(f64, @floatFromInt(v)) * decimalInvScale(se.scale)
            else
                dst.payloadMut(.i64)[r_idx] = v;
        },
        .i64s => |sl| {
            if (di >= sl.len) return error.Index;
            if (dst.header.dtype == .f64)
                dst.payloadMut(.f64)[r_idx] = @as(f64, @floatFromInt(sl[di])) * decimalInvScale(se.scale)
            else
                dst.payloadMut(.i64)[r_idx] = sl[di];
        },
        .f32s => |sl| {
            if (di >= sl.len) return error.Index;
            dst.payloadMut(.f32)[r_idx] = sl[di];
        },
        .f64s => |sl| {
            if (di >= sl.len) return error.Index;
            dst.payloadMut(.f64)[r_idx] = sl[di];
        },
        .f16s => |sl| {
            if (di >= sl.len) return error.Index;
            dst.payloadMut(.f16)[r_idx] = sl[di];
        },
        .syms => |sl| {
            if (di >= sl.len) return error.Index;
            dst.payloadMut(.sym)[r_idx] = sl[di];
        },
        .none => return error.Parse,
    }
}

fn decodePlainPage(
    heap: ?*Heap,
    symbols: ?*SymbolTable,
    dst: *DenseHeader,
    se: SchemaElem,
    raw: []const u8,
    def_levels_opt: ?[]const u32,
    base_r: usize,
    nv: usize,
    non_null: usize,
) KError!void {
    // Fast bulk @memcpy path on little-endian when page has zero nulls
    if (def_levels_opt == null and comptime builtin.cpu.arch.endian() == .little) {
        const dt = dst.header.dtype;
        const can_memcpy = (se.phys_type == 1 and !se.is_date and dt == .i32) or
            (se.phys_type == 2 and dt == .i64) or se.phys_type == 4 or se.phys_type == 5 or
            (se.phys_type == 7 and se.is_float16);
        if (can_memcpy) {
            const eb = dt.elemBytes();
            const nbytes = nv * eb;
            if (nbytes > raw.len) return error.Parse;
            const dst_bytes = (dst.rawBytes() + heap_mod.dense_payload_offset)[base_r * eb .. (base_r + nv) * eb];
            @memcpy(dst_bytes, raw[0..nbytes]);
            return;
        }
    }

    var ni: usize = 0;
    switch (se.phys_type) {
        0 => { // BOOLEAN (LSB bit-packed)
            if ((non_null + 7) / 8 > raw.len) return error.Parse;
            const bdst = dst.payloadMut(.bit);
            for (0..nv) |i| {
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    if (((raw[ni >> 3] >> @intCast(ni & 7)) & 1) != 0) {
                        const r_idx = base_r + i;
                        bdst[r_idx >> 6] |= (@as(u64, 1) << @intCast(r_idx & 63));
                    }
                    ni += 1;
                }
            }
        },
        1 => { // INT32
            if (non_null * 4 > raw.len) return error.Parse;
            const inv = if (dst.header.dtype == .f64) decimalInvScale(se.scale) else 1.0;
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    const iv: i64 = std.mem.readInt(i32, raw[ni * 4 ..][0..4], .little);
                    const v = if (se.is_date) iv - arrow_mod.unix_to_k2000_days else iv;
                    if (dst.header.dtype == .i32)
                        dst.payloadMut(.i32)[r_idx] = @intCast(v)
                    else if (dst.header.dtype == .f64)
                        dst.payloadMut(.f64)[r_idx] = @as(f64, @floatFromInt(v)) * inv
                    else
                        dst.payloadMut(.i64)[r_idx] = v;
                    ni += 1;
                } else {
                    writeNullCell(heap, dst, r_idx);
                }
            }
        },
        2 => { // INT64
            if (non_null * 8 > raw.len) return error.Parse;
            const inv = if (dst.header.dtype == .f64) decimalInvScale(se.scale) else 1.0;
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    const iv = std.mem.readInt(i64, raw[ni * 8 ..][0..8], .little);
                    if (dst.header.dtype == .f64)
                        dst.payloadMut(.f64)[r_idx] = @as(f64, @floatFromInt(iv)) * inv
                    else
                        dst.payloadMut(.i64)[r_idx] = iv;
                    ni += 1;
                } else {
                    writeNullCell(heap, dst, r_idx);
                }
            }
        },
        3 => { // INT96 legacy timestamp
            if (non_null * 12 > raw.len) return error.Parse;
            const out = dst.payloadMut(.i64);
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    out[r_idx] = readInt96Nanos(raw[ni * 12 ..][0..12]);
                    ni += 1;
                } else {
                    out[r_idx] = value_mod.int_null;
                }
            }
        },
        4 => { // FLOAT
            if (non_null * 4 > raw.len) return error.Parse;
            const out = dst.payloadMut(.f32);
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    out[r_idx] = @bitCast(std.mem.readInt(u32, raw[ni * 4 ..][0..4], .little));
                    ni += 1;
                } else {
                    out[r_idx] = std.math.nan(f32);
                }
            }
        },
        5 => { // DOUBLE
            if (non_null * 8 > raw.len) return error.Parse;
            const out = dst.payloadMut(.f64);
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    out[r_idx] = @bitCast(std.mem.readInt(u64, raw[ni * 8 ..][0..8], .little));
                    ni += 1;
                } else {
                    out[r_idx] = std.math.nan(f64);
                }
            }
        },
        6 => { // BYTE_ARRAY (`.sym` only)
            if (dst.header.dtype != .sym) return error.Internal;
            var p: usize = 0;
            const st = symbols orelse return error.Internal;
            const sdst = dst.payloadMut(.sym);
            for (0..nv) |i| {
                const r_idx = base_r + i;
                if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                    if (p + 4 > raw.len) return error.Parse;
                    const slen = std.mem.readInt(u32, raw[p..][0..4], .little);
                    p += 4;
                    if (p + slen > raw.len) return error.Parse;
                    sdst[r_idx] = try st.intern(raw[p .. p + slen]);
                    p += slen;
                } else {
                    sdst[r_idx] = se.null_sym;
                }
            }
        },
        7 => { // FIXED_LEN_BYTE_ARRAY: FLOAT16, DECIMAL, or fixed bytes
            if (se.is_float16) {
                if (non_null * 2 > raw.len) return error.Parse;
                const out = dst.payloadMut(.f16);
                for (0..nv) |i| {
                    const r_idx = base_r + i;
                    if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                        out[r_idx] = @bitCast(std.mem.readInt(u16, raw[ni * 2 ..][0..2], .little));
                        ni += 1;
                    } else {
                        out[r_idx] = std.math.nan(f16);
                    }
                }
            } else {
                if (se.type_length <= 0) return error.Parse;
                const flen: usize = @intCast(se.type_length);
                if (non_null * flen > raw.len) return error.Parse;
                if (se.is_decimal and flen <= 16) {
                    const inv = decimalInvScale(se.scale);
                    const out = dst.payloadMut(.f64);
                    for (0..nv) |i| {
                        const r_idx = base_r + i;
                        if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                            out[r_idx] = readBeSignedDecimal(raw[ni * flen .. (ni + 1) * flen]) * inv;
                            ni += 1;
                        } else {
                            out[r_idx] = std.math.nan(f64);
                        }
                    }
                } else if (dst.header.dtype == .sym) {
                    const st = symbols orelse return error.Internal;
                    const sdst = dst.payloadMut(.sym);
                    for (0..nv) |i| {
                        const r_idx = base_r + i;
                        if (def_levels_opt == null or def_levels_opt.?[i] != 0) {
                            sdst[r_idx] = try st.intern(raw[ni * flen .. (ni + 1) * flen]);
                            ni += 1;
                        } else {
                            sdst[r_idx] = se.null_sym;
                        }
                    }
                } else return error.Internal;
            }
        },
        else => return error.Unsupported,
    }
}

const ParquetInput = union(enum) {
    mem: []const u8,
    file: struct { fd: c_int, size: usize },
};

noinline fn preadAll(fd: c_int, dst: []u8, offset: usize) KError!void {
    if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return error.Unsupported;
    var got: usize = 0;
    while (got < dst.len) {
        const n = std.c.pread(fd, dst.ptr + got, dst.len - got, @intCast(offset + got));
        if (n <= 0) return error.Parse;
        got += @intCast(n);
    }
}

const StrChunkBuf = struct {
    offs: []u32 = &.{}, // length = rg_rows + 1, offs[0] == 0
    bytes: std.ArrayListUnmanaged(u8) = .empty,

    fn deinit(self: *StrChunkBuf, alloc: std.mem.Allocator) void {
        if (self.offs.len != 0) alloc.free(self.offs);
        self.bytes.deinit(alloc);
    }
};

noinline fn decodeStrDictSlices(
    alloc: std.mem.Allocator,
    se: SchemaElem,
    n: usize,
    raw: []const u8,
) KError![][]const u8 {
    const slices = try alloc.alloc([]const u8, n);
    errdefer alloc.free(slices);
    if (se.phys_type == 6) {
        var p: usize = 0;
        for (0..n) |i| {
            if (p + 4 > raw.len) return error.Parse;
            const slen = std.mem.readInt(u32, raw[p..][0..4], .little);
            p += 4;
            if (p + slen > raw.len) return error.Parse;
            slices[i] = raw[p .. p + slen];
            p += slen;
        }
        return slices;
    }
    if (se.phys_type == 7 and se.type_length > 0) {
        const flen: usize = @intCast(se.type_length);
        if (n * flen > raw.len) return error.Parse;
        for (0..n) |i| slices[i] = raw[i * flen .. (i + 1) * flen];
        return slices;
    }
    return error.Unsupported;
}

noinline fn decodeStrColumnChunk(
    alloc: std.mem.Allocator,
    chunk_bytes: []const u8,
    chunk_base_off: usize,
    se: SchemaElem,
    cm: ColMeta,
    rg_rows: usize,
    out_buf: *StrChunkBuf,
) KError!void {
    const start_off: usize = if (cm.has_dict_offset and cm.dict_page_offset > 0 and cm.dict_page_offset < cm.data_page_offset)
        @intCast(cm.dict_page_offset)
    else
        @intCast(cm.data_page_offset);
    if (start_off < chunk_base_off or start_off - chunk_base_off >= chunk_bytes.len) return error.Parse;

    out_buf.offs = try alloc.alloc(u32, rg_rows + 1);
    out_buf.offs[0] = 0;
    const est_cap: usize = if (cm.total_compressed_size > 0)
        @min(@as(usize, @intCast(cm.total_compressed_size)) *| 2, 64 * 1024 * 1024)
    else
        rg_rows * 8;
    try out_buf.bytes.ensureTotalCapacity(alloc, est_cap);

    var r = ThriftReader{ .buf = chunk_bytes, .pos = start_off - chunk_base_off };
    var dict_owned_raw: ?[]u8 = null;
    defer if (dict_owned_raw) |b| alloc.free(b);
    var dict_slices: [][]const u8 = &.{};
    defer if (dict_slices.len != 0) alloc.free(dict_slices);

    const target_values: usize = @intCast(cm.num_values);
    if (target_values != rg_rows) return error.Parse;
    var values_done: usize = 0;
    const is_optional = se.repetition == 1;

    while (values_done < target_values and r.pos < chunk_bytes.len) {
        const ph = try @call(.never_inline, parsePageHeader, .{&r});
        if (ph.compressed_size < 0 or ph.uncompressed_size < 0) return error.Parse;
        const comp_sz: usize = @intCast(ph.compressed_size);
        const uncomp_sz: usize = @intCast(ph.uncompressed_size);
        if (r.pos + comp_sz > chunk_bytes.len) return error.Parse;
        const raw_page = chunk_bytes[r.pos .. r.pos + comp_sz];
        r.pos += comp_sz;

        if (ph.page_type == 1) continue;
        if (ph.page_type == 2) {
            const dn: usize = @intCast(ph.num_values);
            if (dict_slices.len != 0) {
                alloc.free(dict_slices);
                dict_slices = &.{};
            }
            if (dict_owned_raw) |b| {
                alloc.free(b);
                dict_owned_raw = null;
            }
            const draw: []const u8 = if (cm.codec == 0) raw_page else blk: {
                const uncomp = try @call(.never_inline, decompressPage, .{ alloc, cm.codec, raw_page, uncomp_sz });
                dict_owned_raw = uncomp;
                break :blk uncomp;
            };
            dict_slices = try decodeStrDictSlices(alloc, se, dn, draw);
            continue;
        }
        if (ph.page_type != 0 and ph.page_type != 3) return error.Unsupported;

        const nv: usize = @intCast(ph.num_values);
        if (values_done + nv > rg_rows) return error.Parse;
        var def_levels_opt: ?[]u32 = null;
        defer if (def_levels_opt) |dl| alloc.free(dl);
        var non_null: usize = nv;

        var owned_val_buf: ?[]u8 = null;
        defer if (owned_val_buf) |b| alloc.free(b);
        var val_bytes: []const u8 = &.{};

        if (ph.page_type == 0) {
            const page_bytes: []const u8 = if (cm.codec == 0) raw_page else blk: {
                const uncomp = try @call(.never_inline, decompressPage, .{ alloc, cm.codec, raw_page, uncomp_sz });
                owned_val_buf = uncomp;
                break :blk uncomp;
            };
            var p: usize = 0;
            if (is_optional) {
                if (p + 4 > page_bytes.len) return error.Parse;
                const def_len: usize = std.mem.readInt(u32, page_bytes[p..][0..4], .little);
                p += 4;
                if (p + def_len > page_bytes.len) return error.Parse;
                const def_slice = page_bytes[p .. p + def_len];
                p += def_len;
                if (def_len > 0 and !isAllOnesRle(def_slice, nv)) {
                    const dl = try alloc.alloc(u32, nv);
                    def_levels_opt = dl;
                    @memset(dl, 1);
                    try @call(.never_inline, decodeRleBitPacked, .{ def_slice, 1, dl });
                    non_null = 0;
                    for (dl) |x| if (x != 0) {
                        non_null += 1;
                    };
                }
            }
            val_bytes = page_bytes[p..];
        } else {
            const rep_len: usize = @intCast(ph.rep_levels_byte_len);
            const def_len: usize = @intCast(ph.def_levels_byte_len);
            if (rep_len + def_len > raw_page.len) return error.Parse;
            if (is_optional and def_len > 0 and ph.num_nulls != 0) {
                const def_slice = raw_page[rep_len .. rep_len + def_len];
                if (!isAllOnesRle(def_slice, nv)) {
                    const dl = try alloc.alloc(u32, nv);
                    def_levels_opt = dl;
                    @memset(dl, 1);
                    try @call(.never_inline, decodeRleBitPacked, .{ def_slice, 1, dl });
                    non_null = 0;
                    for (dl) |x| if (x != 0) {
                        non_null += 1;
                    };
                }
            }
            const data_slice = raw_page[rep_len + def_len ..];
            if (ph.v2_is_compressed and cm.codec != 0) {
                const target_u = if (uncomp_sz >= rep_len + def_len) uncomp_sz - rep_len - def_len else uncomp_sz;
                const uncomp = try @call(.never_inline, decompressPage, .{ alloc, cm.codec, data_slice, target_u });
                owned_val_buf = uncomp;
                val_bytes = uncomp;
            } else {
                val_bytes = data_slice;
            }
        }

        const all_valid = (def_levels_opt == null or non_null == nv);
        if (ph.encoding == 2 or ph.encoding == 8) {
            if (dict_slices.len == 0 and non_null > 0) return error.Parse;
            const idxs = try alloc.alloc(u32, non_null);
            defer alloc.free(idxs);
            if (non_null > 0) {
                if (val_bytes.len < 1) return error.Parse;
                if (val_bytes[0] > 32) return error.Parse;
                const bw: u6 = @intCast(val_bytes[0]);
                try @call(.never_inline, decodeRleBitPacked, .{ val_bytes[1..], bw, idxs });
            }
            if (all_valid) {
                var page_b: usize = 0;
                for (idxs) |di| {
                    if (di >= dict_slices.len) return error.Index;
                    page_b += dict_slices[di].len;
                }
                if (out_buf.bytes.items.len + page_b > std.math.maxInt(u32)) return error.OutOfMemory;
                var cur_total = out_buf.bytes.items.len;
                const dst = try out_buf.bytes.addManyAsSlice(alloc, page_b);
                var dpos: usize = 0;
                for (idxs, 0..) |di, i| {
                    const s = dict_slices[di];
                    if (s.len > 0) {
                        @memcpy(dst[dpos .. dpos + s.len], s);
                        dpos += s.len;
                        cur_total += s.len;
                    }
                    out_buf.offs[values_done + i + 1] = @intCast(cur_total);
                }
            } else {
                const dl = def_levels_opt.?;
                var ni: usize = 0;
                for (0..nv) |i| {
                    if (dl[i] != 0) {
                        const di = idxs[ni];
                        ni += 1;
                        if (di >= dict_slices.len) return error.Index;
                        try out_buf.bytes.appendSlice(alloc, dict_slices[di]);
                    }
                    if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                    out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
                }
            }
        } else if (ph.encoding == 0) {
            if (se.phys_type == 6) {
                if (all_valid) {
                    var p: usize = 0;
                    var page_b: usize = 0;
                    for (0..nv) |_| {
                        if (p + 4 > val_bytes.len) return error.Parse;
                        const slen: usize = std.mem.readInt(u32, val_bytes[p..][0..4], .little);
                        p += 4;
                        if (p + slen > val_bytes.len) return error.Parse;
                        p += slen;
                        page_b += slen;
                    }
                    if (out_buf.bytes.items.len + page_b > std.math.maxInt(u32)) return error.OutOfMemory;
                    var cur_total = out_buf.bytes.items.len;
                    const dst = try out_buf.bytes.addManyAsSlice(alloc, page_b);
                    p = 0;
                    var dpos: usize = 0;
                    for (0..nv) |i| {
                        const slen: usize = std.mem.readInt(u32, val_bytes[p..][0..4], .little);
                        p += 4;
                        if (slen > 0) {
                            @memcpy(dst[dpos .. dpos + slen], val_bytes[p .. p + slen]);
                            p += slen;
                            dpos += slen;
                            cur_total += slen;
                        }
                        out_buf.offs[values_done + i + 1] = @intCast(cur_total);
                    }
                } else {
                    const dl = def_levels_opt.?;
                    var p: usize = 0;
                    for (0..nv) |i| {
                        if (dl[i] != 0) {
                            if (p + 4 > val_bytes.len) return error.Parse;
                            const slen: usize = std.mem.readInt(u32, val_bytes[p..][0..4], .little);
                            p += 4;
                            if (p + slen > val_bytes.len) return error.Parse;
                            try out_buf.bytes.appendSlice(alloc, val_bytes[p .. p + slen]);
                            p += slen;
                        }
                        if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                        out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
                    }
                }
            } else if (se.phys_type == 7 and se.type_length > 0) {
                const flen: usize = @intCast(se.type_length);
                if (non_null * flen > val_bytes.len) return error.Parse;
                if (all_valid) {
                    const page_b = nv * flen;
                    if (out_buf.bytes.items.len + page_b > std.math.maxInt(u32)) return error.OutOfMemory;
                    var cur_total = out_buf.bytes.items.len;
                    try out_buf.bytes.appendSlice(alloc, val_bytes[0..page_b]);
                    for (0..nv) |i| {
                        cur_total += flen;
                        out_buf.offs[values_done + i + 1] = @intCast(cur_total);
                    }
                } else {
                    const dl = def_levels_opt.?;
                    var ni: usize = 0;
                    for (0..nv) |i| {
                        if (dl[i] != 0) {
                            try out_buf.bytes.appendSlice(alloc, val_bytes[ni * flen .. (ni + 1) * flen]);
                            ni += 1;
                        }
                        if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                        out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
                    }
                }
            } else return error.Unsupported;
        } else if (ph.encoding == 6 and se.phys_type == 6) {
            var p: usize = 0;
            const lens = try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p });
            defer alloc.free(lens);
            if (all_valid) {
                if (lens.len < nv) return error.Parse;
                var total_slen: usize = 0;
                for (lens[0..nv]) |lv| {
                    if (lv < 0) return error.Parse;
                    total_slen += @intCast(lv);
                }
                if (p + total_slen > val_bytes.len) return error.Parse;
                if (out_buf.bytes.items.len + total_slen > std.math.maxInt(u32)) return error.OutOfMemory;
                var cur_total = out_buf.bytes.items.len;
                try out_buf.bytes.appendSlice(alloc, val_bytes[p .. p + total_slen]);
                for (0..nv) |i| {
                    cur_total += @intCast(lens[i]);
                    out_buf.offs[values_done + i + 1] = @intCast(cur_total);
                }
            } else {
                const dl = def_levels_opt.?;
                var ni: usize = 0;
                for (0..nv) |i| {
                    if (dl[i] != 0) {
                        if (ni >= lens.len or lens[ni] < 0) return error.Parse;
                        const slen: usize = @intCast(lens[ni]);
                        if (p + slen > val_bytes.len) return error.Parse;
                        try out_buf.bytes.appendSlice(alloc, val_bytes[p .. p + slen]);
                        p += slen;
                        ni += 1;
                    }
                    if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                    out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
                }
            }
        } else if (ph.encoding == 7 and se.phys_type == 6) {
            var p: usize = 0;
            const pref_lens = try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p });
            defer alloc.free(pref_lens);
            const suff_lens = try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p });
            defer alloc.free(suff_lens);
            var prev_buf: std.ArrayListUnmanaged(u8) = .empty;
            defer prev_buf.deinit(alloc);
            var ni: usize = 0;
            for (0..nv) |i| {
                if (all_valid or def_levels_opt.?[i] != 0) {
                    if (ni >= pref_lens.len or ni >= suff_lens.len or pref_lens[ni] < 0 or suff_lens[ni] < 0) return error.Parse;
                    const plen: usize = @intCast(pref_lens[ni]);
                    const slen: usize = @intCast(suff_lens[ni]);
                    if (plen > prev_buf.items.len or p + slen > val_bytes.len) return error.Parse;
                    prev_buf.shrinkRetainingCapacity(plen);
                    try prev_buf.appendSlice(alloc, val_bytes[p .. p + slen]);
                    p += slen;
                    try out_buf.bytes.appendSlice(alloc, prev_buf.items);
                    ni += 1;
                }
                if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
            }
        } else return error.Unsupported;

        values_done += nv;
    }
}

fn decodeStrChunkFromInput(
    alloc: std.mem.Allocator,
    input: ParquetInput,
    se: SchemaElem,
    cm: ColMeta,
    rg_rows: usize,
    out_buf: *StrChunkBuf,
) KError!void {
    switch (input) {
        .mem => |bytes| return decodeStrColumnChunk(alloc, bytes, 0, se, cm, rg_rows, out_buf),
        .file => |fi| {
            const start_off: usize = if (cm.has_dict_offset and cm.dict_page_offset > 0 and cm.dict_page_offset < cm.data_page_offset)
                @intCast(cm.dict_page_offset)
            else
                @intCast(cm.data_page_offset);
            if (start_off >= fi.size) return error.Parse;
            const avail = fi.size - start_off;
            const chunk_len: usize = if (cm.total_compressed_size > 0)
                @min(@as(usize, @intCast(cm.total_compressed_size)), avail)
            else
                avail;
            const buf = try alloc.alloc(u8, chunk_len);
            defer alloc.free(buf);
            try preadAll(fi.fd, buf, start_off);
            return decodeStrColumnChunk(alloc, buf, start_off, se, cm, rg_rows, out_buf);
        },
    }
}

noinline fn stitchStrChunks(heap: *Heap, total_rows: usize, chunks: []const StrChunkBuf) KError!Value {
    var total_bytes: usize = 0;
    for (chunks) |ch| {
        total_bytes = std.math.add(usize, total_bytes, ch.bytes.items.len) catch return error.OutOfMemory;
    }
    const sa = try heap.allocStringArray(total_rows, total_bytes);
    var r_off: usize = 0;
    var b_off: usize = 0;
    sa.offsets[0] = 0;
    for (chunks) |ch| {
        const rg_rows = if (ch.offs.len > 0) ch.offs.len - 1 else 0;
        if (b_off == 0 and rg_rows > 0) {
            @memcpy(sa.offsets[r_off + 1 .. r_off + 1 + rg_rows], ch.offs[1 .. 1 + rg_rows]);
        } else {
            const base32: u32 = @intCast(b_off);
            for (0..rg_rows) |ri| sa.offsets[r_off + 1 + ri] = base32 + ch.offs[1 + ri];
        }
        if (ch.bytes.items.len > 0) {
            @memcpy(sa.bytes[b_off .. b_off + ch.bytes.items.len], ch.bytes.items);
            b_off += ch.bytes.items.len;
        }
        r_off += rg_rows;
    }
    return Value.obj(&sa.header);
}

fn decodeChunkFromInput(
    alloc: std.mem.Allocator,
    heap: ?*Heap,
    symbols: ?*SymbolTable,
    input: ParquetInput,
    se: SchemaElem,
    cm: ColMeta,
    total_rows_out: *Value,
    row_offset: usize,
    needs_main_retry: ?*bool,
) KError!void {
    switch (input) {
        .mem => |bytes| return @call(.never_inline, decodeColumnChunk, .{
            alloc, heap, symbols, bytes, 0, se, cm, total_rows_out, row_offset, needs_main_retry,
        }),
        .file => |fi| {
            const start_off: usize = if (cm.has_dict_offset and cm.dict_page_offset > 0 and cm.dict_page_offset < cm.data_page_offset)
                @intCast(cm.dict_page_offset)
            else
                @intCast(cm.data_page_offset);
            if (start_off >= fi.size) return error.Parse;
            const avail = fi.size - start_off;
            const chunk_len: usize = if (cm.total_compressed_size > 0)
                @min(@as(usize, @intCast(cm.total_compressed_size)), avail)
            else
                avail;
            const buf = try alloc.alloc(u8, chunk_len);
            defer alloc.free(buf);
            try preadAll(fi.fd, buf, start_off);
            return @call(.never_inline, decodeColumnChunk, .{
                alloc, heap, symbols, buf, start_off, se, cm, total_rows_out, row_offset, needs_main_retry,
            });
        },
    }
}

const ParsedParquet = struct {
    input: ParquetInput,
    owned_footer: ?[]u8 = null,
    leaf_cols: []SchemaElem = &.{},
    row_groups: []RowGroupMeta = &.{},
    selected_cols: []usize = &.{},
    surviving_rgs: []usize = &.{},
    owns_fd: bool = false,

    fn deinit(self: *ParsedParquet, alloc: std.mem.Allocator) void {
        if (self.surviving_rgs.len != 0) alloc.free(self.surviving_rgs);
        if (self.selected_cols.len != 0) alloc.free(self.selected_cols);
        for (self.row_groups) |rg| alloc.free(rg.columns);
        if (self.row_groups.len != 0) alloc.free(self.row_groups);
        if (self.leaf_cols.len != 0) alloc.free(self.leaf_cols);
        if (self.owned_footer) |b| alloc.free(b);
        if (comptime builtin.os.tag != .freestanding and builtin.os.tag != .windows) {
            if (self.owns_fd) {
                switch (self.input) {
                    .file => |fi| _ = std.c.close(fi.fd),
                    .mem => {},
                }
            }
        }
    }
};

noinline fn parseParquetHeader(alloc: std.mem.Allocator, input: ParquetInput, owns_fd: bool) KError!ParsedParquet {
    var plan = ParsedParquet{ .input = input, .owns_fd = owns_fd };
    errdefer plan.deinit(alloc);

    var footer_bytes: []const u8 = &.{};
    switch (input) {
        .mem => |bytes| {
            if (bytes.len < 12) return error.Parse;
            if (!std.mem.eql(u8, bytes[0..4], "PAR1") or !std.mem.eql(u8, bytes[bytes.len - 4 ..], "PAR1")) {
                return error.Parse;
            }
            const footer_len: usize = std.mem.readInt(u32, bytes[bytes.len - 8 ..][0..4], .little);
            if (footer_len + 12 > bytes.len) return error.Parse;
            footer_bytes = bytes[bytes.len - 8 - footer_len .. bytes.len - 8];
        },
        .file => |fi| {
            if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return error.Unsupported;
            var magic_head: [4]u8 = undefined;
            var tail8: [8]u8 = undefined;
            try preadAll(fi.fd, &magic_head, 0);
            try preadAll(fi.fd, &tail8, fi.size - 8);
            if (!std.mem.eql(u8, &magic_head, "PAR1") or !std.mem.eql(u8, tail8[4..8], "PAR1")) {
                return error.Parse;
            }
            const footer_len: usize = std.mem.readInt(u32, tail8[0..4], .little);
            if (footer_len + 12 > fi.size) return error.Parse;
            const fb = try alloc.alloc(u8, footer_len);
            plan.owned_footer = fb;
            try preadAll(fi.fd, fb, fi.size - 8 - footer_len);
            footer_bytes = fb;
        },
    }

    var fr = ThriftReader{ .buf = footer_bytes, .pos = 0 };
    var schema_elems: std.ArrayListUnmanaged(SchemaElem) = .empty;
    defer schema_elems.deinit(alloc);
    var row_groups: std.ArrayListUnmanaged(RowGroupMeta) = .empty;
    errdefer {
        for (row_groups.items) |rg| alloc.free(rg.columns);
        row_groups.deinit(alloc);
    }

    var flast: i16 = 0;
    while (try fr.nextField(&flast)) |f| {
        switch (f.id) {
            2 => {
                const lh = try fr.readListHdr();
                try schema_elems.ensureTotalCapacity(alloc, lh.len);
                for (0..lh.len) |_| schema_elems.appendAssumeCapacity(try parseSchemaElement(&fr));
            },
            4 => {
                const lh = try fr.readListHdr();
                try row_groups.ensureTotalCapacity(alloc, lh.len);
                for (0..lh.len) |_| row_groups.appendAssumeCapacity(try parseRowGroup(alloc, &fr));
            },
            else => try fr.skipValue(f.wire_type),
        }
    }

    if (schema_elems.items.len < 1) return error.Parse;
    var leaf_cols: std.ArrayListUnmanaged(SchemaElem) = .empty;
    errdefer leaf_cols.deinit(alloc);
    for (schema_elems.items[1..]) |se| {
        if (se.repetition == 2 or se.num_children > 0) return error.Unsupported;
        try leaf_cols.append(alloc, se);
    }
    for (row_groups.items) |rg| {
        if (rg.columns.len != leaf_cols.items.len or rg.num_rows < 0) return error.Parse;
    }

    plan.leaf_cols = try leaf_cols.toOwnedSlice(alloc);
    plan.row_groups = try row_groups.toOwnedSlice(alloc);
    return plan;
}

noinline fn decodeStatValue(heap: *Heap, se: SchemaElem, raw: []const u8) KError!Value {
    if (raw.len == 0) return Value.nil();
    return switch (se.phys_type) {
        0 => if (raw.len >= 1) Value.fromBool(raw[0] != 0) else Value.nil(),
        1 => if (raw.len == 4) blk: {
            const v: i32 = @bitCast(std.mem.readInt(u32, raw[0..4], .little));
            if (se.is_decimal and se.scale > 0) break :blk Value.float(@as(f64, @floatFromInt(v)) * decimalInvScale(se.scale));
            const iv: i64 = if (se.is_date) @as(i64, v) - arrow_mod.unix_to_k2000_days else @as(i64, v);
            break :blk try heap.intValue(iv);
        } else Value.nil(),
        2 => if (raw.len == 8) blk: {
            const v: i64 = @bitCast(std.mem.readInt(u64, raw[0..8], .little));
            break :blk if (se.is_decimal and se.scale > 0) Value.float(@as(f64, @floatFromInt(v)) * decimalInvScale(se.scale)) else try heap.intValue(v);
        } else Value.nil(),
        4 => if (raw.len == 4) Value.float(@floatCast(@as(f32, @bitCast(std.mem.readInt(u32, raw[0..4], .little))))) else Value.nil(),
        5 => if (raw.len == 8) Value.float(@bitCast(std.mem.readInt(u64, raw[0..8], .little))) else Value.nil(),
        6 => try array_mod.fromSlice(heap, .u8, raw),
        7 => if (se.is_decimal and se.type_length > 0 and se.type_length <= 16 and raw.len == @as(usize, @intCast(se.type_length)))
            Value.float(readBeSignedDecimal(raw) * decimalInvScale(se.scale))
        else
            try array_mod.fromSlice(heap, .u8, raw),
        else => Value.nil(),
    };
}

fn statAsI64(se: SchemaElem, raw: []const u8) ?i64 {
    return switch (se.phys_type) {
        0 => if (raw.len >= 1) @intFromBool(raw[0] != 0) else null,
        1 => if (raw.len == 4 and !(se.is_decimal and se.scale > 0)) blk: {
            const v: i64 = @as(i32, @bitCast(std.mem.readInt(u32, raw[0..4], .little)));
            break :blk if (se.is_date) v - arrow_mod.unix_to_k2000_days else v;
        } else null,
        2 => if (raw.len == 8 and !(se.is_decimal and se.scale > 0)) @bitCast(std.mem.readInt(u64, raw[0..8], .little)) else null,
        else => null,
    };
}

fn statAsF64(se: SchemaElem, raw: []const u8) ?f64 {
    return switch (se.phys_type) {
        1 => if (raw.len == 4) blk: {
            const raw_v: i64 = @as(i32, @bitCast(std.mem.readInt(u32, raw[0..4], .little)));
            const v: i64 = if (se.is_date) raw_v - arrow_mod.unix_to_k2000_days else raw_v;
            break :blk @as(f64, @floatFromInt(v)) * (if (se.is_decimal and se.scale > 0) decimalInvScale(se.scale) else 1.0);
        } else null,
        2 => if (raw.len == 8) @as(f64, @floatFromInt(@as(i64, @bitCast(std.mem.readInt(u64, raw[0..8], .little))))) * (if (se.is_decimal and se.scale > 0) decimalInvScale(se.scale) else 1.0) else null,
        4 => if (raw.len == 4) @as(f64, @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, raw[0..4], .little))))) else null,
        5 => if (raw.len == 8) @bitCast(std.mem.readInt(u64, raw[0..8], .little)) else null,
        7 => if (se.is_decimal and se.type_length > 0 and se.type_length <= 16 and raw.len == @as(usize, @intCast(se.type_length)))
            readBeSignedDecimal(raw) * decimalInvScale(se.scale)
        else
            null,
        else => null,
    };
}

inline fn pruneRange(comptime T: type, op: PredOp, lo: T, hi: T, v: T) bool {
    return switch (op) {
        .eq => v < lo or v > hi,
        .lt => lo >= v,
        .le => lo > v,
        .gt => hi <= v,
        .ge => hi < v,
    };
}

noinline fn rowGroupMatches(leaf_cols: []const SchemaElem, rg: RowGroupMeta, pred_cols: []const usize, preds: []const Predicate) bool {
    for (preds, pred_cols) |p, ci| {
        const se = leaf_cols[ci];
        const cm = rg.columns[ci];
        // All-null row group cannot match any non-null comparison
        if (cm.null_count >= 0 and cm.null_count == rg.num_rows and !p.val.isNil()) {
            const is_null_sc = (p.val.isInt() and p.val.asInt() == value_mod.int_null) or (p.val.isFloat() and std.math.isNan(p.val.asFloat()));
            if (!is_null_sc) return false;
        }
        if (cm.min_bytes.len == 0 or cm.max_bytes.len == 0) continue;

        if (statAsI64(se, cm.min_bytes)) |lo_i| {
            if (statAsI64(se, cm.max_bytes)) |hi_i| {
                if (p.val.isInt()) {
                    const v = p.val.asInt();
                    if (v != value_mod.int_null and pruneRange(i64, p.op, lo_i, hi_i, v)) return false;
                    continue;
                }
                if (p.val.isBool()) {
                    if (pruneRange(i64, p.op, lo_i, hi_i, @intFromBool(p.val.asBool()))) return false;
                    continue;
                }
            }
        }
        if (statAsF64(se, cm.min_bytes)) |lo_f| {
            if (statAsF64(se, cm.max_bytes)) |hi_f| {
                if (!std.math.isNan(lo_f) and !std.math.isNan(hi_f)) {
                    const vf: ?f64 = if (p.val.isFloat()) p.val.asFloat() else if (p.val.isInt() and p.val.asInt() != value_mod.int_null) @floatFromInt(p.val.asInt()) else null;
                    if (vf) |v| {
                        if (!std.math.isNan(v) and pruneRange(f64, p.op, lo_f, hi_f, v)) return false;
                        continue;
                    }
                }
            }
        }
        if (se.phys_type == 6 and cm.has_modern_minmax and p.val.isObj() and p.val.asObj().kind == .dense_array and p.val.asObj().dtype == .u8) {
            const pv = @as(*const DenseHeader, @fieldParentPtr("header", p.val.asObj())).payloadConst(.u8);
            const cmin = std.mem.order(u8, cm.min_bytes, pv);
            const cmax = std.mem.order(u8, cm.max_bytes, pv);
            const pruned = switch (p.op) {
                .eq => cmin == .gt or cmax == .lt,
                .lt => cmin != .lt,
                .le => cmin == .gt,
                .gt => cmax != .gt,
                .ge => cmax == .lt,
            };
            if (pruned) return false;
        }
    }
    return true;
}

noinline fn schemaToKiwiDType(se: SchemaElem) KError!DType {
    return switch (se.phys_type) {
        0 => .bit,
        1 => if (se.is_decimal and se.scale > 0) .f64 else .i32,
        2 => if (se.is_decimal and se.scale > 0) .f64 else .i64,
        3 => .i64,
        4 => .f32,
        5 => .f64,
        6 => .val,
        7 => if (se.is_float16) .f16 else if (se.is_decimal and se.type_length > 0 and se.type_length <= 16) .f64 else .val,
        else => error.Unsupported,
    };
}

noinline fn globMatch(pat: []const u8, name: []const u8) bool {
    var pi: usize = 0;
    var ni: usize = 0;
    var star_p: ?usize = null;
    var star_n: usize = 0;
    while (ni < name.len) {
        if (pi < pat.len and (pat[pi] == '?' or pat[pi] == name[ni])) {
            pi += 1;
            ni += 1;
        } else if (pi < pat.len and pat[pi] == '*') {
            star_p = pi;
            star_n = ni;
            pi += 1;
        } else if (star_p) |sp| {
            pi = sp + 1;
            star_n += 1;
            ni = star_n;
        } else {
            return false;
        }
    }
    while (pi < pat.len and pat[pi] == '*') pi += 1;
    return pi == pat.len;
}

noinline fn expandGlobPath(alloc: std.mem.Allocator, pattern: []const u8, out: *std.ArrayListUnmanaged([]u8)) KError!void {
    if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return error.Unsupported;
    if (std.mem.indexOfAny(u8, pattern, "*?") == null) {
        try out.append(alloc, try alloc.dupe(u8, pattern));
        return;
    }
    const slash = std.mem.lastIndexOfScalar(u8, pattern, '/');
    const dir_slice: []const u8 = if (slash) |s| (if (s == 0) "/" else pattern[0..s]) else ".";
    const file_pat: []const u8 = if (slash) |s| pattern[s + 1 ..] else pattern;

    const dir_z = try alloc.alloc(u8, dir_slice.len + 1);
    defer alloc.free(dir_z);
    @memcpy(dir_z[0..dir_slice.len], dir_slice);
    dir_z[dir_slice.len] = 0;

    const dp = std.c.opendir(@ptrCast(dir_z.ptr)) orelse return error.Domain;
    defer _ = std.c.closedir(dp);

    const start_len = out.items.len;
    while (std.c.readdir(dp)) |ent| {
        const ename = std.mem.sliceTo(&ent.name, 0);
        if (std.mem.eql(u8, ename, ".") or std.mem.eql(u8, ename, "..")) continue;
        if (!globMatch(file_pat, ename)) continue;
        const full = if (slash) |s| blk: {
            const prefix = pattern[0 .. s + 1];
            const buf = try alloc.alloc(u8, prefix.len + ename.len);
            @memcpy(buf[0..prefix.len], prefix);
            @memcpy(buf[prefix.len..], ename);
            break :blk buf;
        } else try alloc.dupe(u8, ename);
        try out.append(alloc, full);
    }
    if (out.items.len == start_len) return error.Domain;
    // Sort matched paths lexicographically (deterministic multi-file order)
    var i: usize = start_len + 1;
    while (i < out.items.len) : (i += 1) {
        const key = out.items[i];
        var j = i;
        while (j > start_len and std.mem.order(u8, out.items[j - 1], key) == .gt) : (j -= 1) {
            out.items[j] = out.items[j - 1];
        }
        out.items[j] = key;
    }
}

/// Reads ONLY the Parquet footer(s) (`pread`, supporting single path or `*`/`?` glob) and returns a metadata Table
/// with columns `` `rg `col `rows `nulls `min `max `` for every `(global_rg, column)` chunk.
pub noinline fn decodeParquetMetaFile(session: *Session, path: []const u8) KError!Value {
    if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return error.Unsupported;
    const alloc = session.allocator;
    const heap = &session.heap;

    var resolved: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (resolved.items) |p| alloc.free(p);
        resolved.deinit(alloc);
    }
    try expandGlobPath(alloc, path, &resolved);
    if (resolved.items.len == 0) return error.Domain;

    var plans: std.ArrayListUnmanaged(ParsedParquet) = .empty;
    defer {
        for (plans.items) |*pl| pl.deinit(alloc);
        plans.deinit(alloc);
    }
    try plans.ensureTotalCapacity(alloc, resolved.items.len);

    var total: usize = 0;
    for (resolved.items) |rp| {
        try session.vm.checkCancelled();
        const path_z = try alloc.alloc(u8, rp.len + 1);
        defer alloc.free(path_z);
        @memcpy(path_z[0..rp.len], rp);
        path_z[rp.len] = 0;
        const fd = std.c.open(@ptrCast(path_z.ptr), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.Domain;
        const sz_i = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (sz_i < 12) {
            _ = std.c.close(fd);
            return error.Parse;
        }
        const pl = try parseParquetHeader(alloc, .{ .file = .{ .fd = fd, .size = @intCast(sz_i) } }, true);
        total += pl.row_groups.len * pl.leaf_cols.len;
        plans.appendAssumeCapacity(pl);
    }

    const keys = try array_mod.initDense(heap, .sym, 6);
    defer heap.release(keys);
    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
    const col_names = [_][]const u8{ "rg", "col", "rows", "nulls", "min", "max" };
    for (col_names, 0..) |cn, i| kslots[i] = try session.symbols.intern(cn);

    const vals = try array_mod.initDense(heap, .val, 6);
    defer heap.release(vals);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    vslots[0] = try array_mod.initDense(heap, .i32, total);
    vslots[1] = try array_mod.initDense(heap, .sym, total);
    vslots[2] = try array_mod.initDense(heap, .i64, total);
    vslots[3] = try array_mod.initDense(heap, .i64, total);
    vslots[4] = try array_mod.initDense(heap, .val, total);
    vslots[5] = try array_mod.initDense(heap, .val, total);

    const rg_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[0].asObj())).payloadMut(.i32);
    const col_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[1].asObj())).payloadMut(.sym);
    const rows_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[2].asObj())).payloadMut(.i64);
    const nulls_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[3].asObj())).payloadMut(.i64);
    const min_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[4].asObj())).payloadMut(.val);
    const max_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[5].asObj())).payloadMut(.val);
    @memset(min_dst, Value.nil());
    @memset(max_dst, Value.nil());

    var idx: usize = 0;
    var global_rg: i32 = 0;
    for (plans.items) |pl| {
        const n_col = pl.leaf_cols.len;
        const col_syms = try alloc.alloc(u32, n_col);
        defer alloc.free(col_syms);
        for (pl.leaf_cols, 0..) |se, ci| col_syms[ci] = try session.symbols.intern(se.name);

        for (pl.row_groups) |rg| {
            try session.vm.checkCancelled();
            for (pl.leaf_cols, 0..) |se, ci| {
                const cm = rg.columns[ci];
                rg_dst[idx] = global_rg;
                col_dst[idx] = col_syms[ci];
                rows_dst[idx] = rg.num_rows;
                nulls_dst[idx] = if (cm.null_count >= 0) cm.null_count else value_mod.int_null;
                min_dst[idx] = try decodeStatValue(heap, se, cm.min_bytes);
                max_dst[idx] = try decodeStatValue(heap, se, cm.max_bytes);
                idx += 1;
            }
            global_rg += 1;
        }
    }

    const tbl = try heap.allocTable(keys, vals);
    return Value.obj(&tbl.header);
}

/// Decodes a flat columnar Apache Parquet buffer (`PAR1...PAR1`) into a Kiwi `TableObj`.
/// Optional `cols_filter` projects only the requested column names in requested order.
/// Optional `preds` prunes non-matching row groups before decoding.
pub fn decodeParquet(session: *Session, bytes: []const u8, cols_filter: ?[]const []const u8, preds: []const Predicate, sym_spec: SymSpec) KError!Value {
    return decodeParquetWindow(session, bytes, cols_filter, preds, sym_spec, null);
}

pub fn decodeParquetWindow(session: *Session, bytes: []const u8, cols_filter: ?[]const []const u8, preds: []const Predicate, sym_spec: SymSpec, rg_filter: ?[]const usize) KError!Value {
    const alloc = session.allocator;
    var plan = try parseParquetHeader(alloc, .{ .mem = bytes }, false);
    defer plan.deinit(alloc);
    return decodeParquetPlans(session, (&plan)[0..1], cols_filter, preds, sym_spec, rg_filter);
}

/// Decodes one or more Apache Parquet files (supporting glob wildcards `*`/`?`) using thread-safe POSIX `pread`:
/// reads only footers, prunes non-matching row groups via column statistics (and optional `rg_filter` windowing)
/// before `pread`, pre-allocates one flat table across selected surviving row groups, and decodes in parallel.
pub noinline fn decodeParquetFiles(session: *Session, raw_paths: []const []const u8, cols_filter: ?[]const []const u8, preds: []const Predicate, sym_spec: SymSpec, rg_filter: ?[]const usize) KError!Value {
    if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return error.Unsupported;
    if (raw_paths.len == 0) return error.Domain;
    const alloc = session.allocator;

    var resolved: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (resolved.items) |p| alloc.free(p);
        resolved.deinit(alloc);
    }
    for (raw_paths) |rp| try expandGlobPath(alloc, rp, &resolved);
    if (resolved.items.len == 0) return error.Domain;

    var plans: std.ArrayListUnmanaged(ParsedParquet) = .empty;
    defer {
        for (plans.items) |*pl| pl.deinit(alloc);
        plans.deinit(alloc);
    }
    try plans.ensureTotalCapacity(alloc, resolved.items.len);

    for (resolved.items) |path| {
        try session.vm.checkCancelled();
        const path_z = try alloc.alloc(u8, path.len + 1);
        defer alloc.free(path_z);
        @memcpy(path_z[0..path.len], path);
        path_z[path.len] = 0;
        const fd = std.c.open(@ptrCast(path_z.ptr), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.Domain;
        const sz_i = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (sz_i < 12) {
            _ = std.c.close(fd);
            return error.Parse;
        }
        plans.appendAssumeCapacity(try parseParquetHeader(alloc, .{ .file = .{ .fd = fd, .size = @intCast(sz_i) } }, true));
    }

    return decodeParquetPlans(session, plans.items, cols_filter, preds, sym_spec, rg_filter);
}

// A private marker lives only between page decode and table construction.
// Preserve the original symbol payload convention even in masked mode.
const null_symbol = std.math.maxInt(u32);

fn finishTable(heap: *Heap, keys: Value, vals: Value, columns: []Value, ncols: usize) KError!Value {
    if (columns.len > ncols) {
        var next = ncols;
        for (columns[0..ncols]) |col| {
            if (col.asObj().dtype != .sym) continue;
            const ids = @as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.sym);
            const bits = @as(*DenseHeader, @fieldParentPtr("header", columns[next].asObj())).payloadMut(.bit);
            @memset(bits, 0);
            for (ids, 0..) |*id, i| {
                if (id.* == null_symbol) {
                    bits[i >> 6] |= @as(u64, 1) << @intCast(i & 63);
                    id.* = 0;
                }
            }
            next += 1;
        }
    }
    const tbl = try heap.allocTable(keys, vals);
    return Value.obj(&tbl.header);
}

noinline fn decodeParquetPlans(session: *Session, plans: []ParsedParquet, cols_filter: ?[]const []const u8, preds: []const Predicate, sym_spec: SymSpec, rg_filter: ?[]const usize) KError!Value {
    const alloc = session.allocator;
    const heap = &session.heap;
    if (plans.len == 0 or (sym_spec.null_masks and !sym_spec.all)) return error.Domain;

    // Resolve projected column indices and surviving (unpruned) row groups per file
    const first_leaf = plans[0].leaf_cols;
    const ncols: usize = if (cols_filter) |wants| wants.len else first_leaf.len;
    var total_rows: usize = 0;
    var total_rgs: usize = 0;
    var global_surv_idx: usize = 0;

    for (plans, 0..) |*pl, fi| {
        if (sym_spec.null_masks) {
            for (pl.leaf_cols) |*se| se.null_sym = null_symbol;
        }
        const sel = try alloc.alloc(usize, ncols);
        pl.selected_cols = sel;
        if (cols_filter) |wants| {
            for (wants, 0..) |wname, oi| {
                var found: ?usize = null;
                for (pl.leaf_cols, 0..) |se, ci| {
                    if (std.mem.eql(u8, se.name, wname)) {
                        found = ci;
                        break;
                    }
                }
                sel[oi] = found orelse return error.Domain;
            }
        } else {
            if (fi == 0) {
                for (0..ncols) |ci| sel[ci] = ci;
            } else {
                for (0..ncols) |oi| {
                    const target_name = first_leaf[oi].name;
                    var found: ?usize = null;
                    for (pl.leaf_cols, 0..) |se, ci| {
                        if (std.mem.eql(u8, se.name, target_name)) {
                            found = ci;
                            break;
                        }
                    }
                    sel[oi] = found orelse return error.Domain;
                }
            }
        }

        // Resolve predicate column indices for this file
        const pred_cols = try alloc.alloc(usize, preds.len);
        defer alloc.free(pred_cols);
        for (preds, 0..) |p, pi| {
            var found: ?usize = null;
            for (pl.leaf_cols, 0..) |se, ci| {
                if (std.mem.eql(u8, se.name, p.col)) {
                    found = ci;
                    break;
                }
            }
            pred_cols[pi] = found orelse return error.Domain;
        }

        var surv: std.ArrayListUnmanaged(usize) = .empty;
        errdefer surv.deinit(alloc);
        for (pl.row_groups, 0..) |rg, rgi| {
            try session.vm.checkCancelled();
            if (preds.len == 0 or rowGroupMatches(pl.leaf_cols, rg, pred_cols, preds)) {
                const cur_surv = global_surv_idx;
                global_surv_idx += 1;
                if (rg_filter) |want_rgs| {
                    var wanted = false;
                    for (want_rgs) |w| {
                        if (w == cur_surv) {
                            wanted = true;
                            break;
                        }
                    }
                    if (!wanted) continue;
                }
                try surv.append(alloc, rgi);
                total_rows += @intCast(rg.num_rows);
            }
        }
        total_rgs += surv.items.len;
        pl.surviving_rgs = try surv.toOwnedSlice(alloc);
    }

    var width = ncols;
    if (sym_spec.null_masks) {
        for (plans[0].selected_cols) |fc| {
            if (try schemaToKiwiDType(first_leaf[fc]) == .val) width += 1;
        }
    }
    const keys = try array_mod.initDense(heap, .sym, width);
    defer heap.release(keys);
    const vals = try array_mod.initDense(heap, .val, width);
    defer heap.release(vals);
    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    const col_str_base = try alloc.alloc(usize, ncols);
    defer alloc.free(col_str_base);
    @memset(col_str_base, std.math.maxInt(usize));
    var num_str_cols: usize = 0;

    for (0..ncols) |out_c| {
        const se0 = plans[0].leaf_cols[plans[0].selected_cols[out_c]];
        kslots[out_c] = try session.symbols.intern(se0.name);
        const base_dt = try schemaToKiwiDType(se0);
        // Verify compatible output dtype across multi-file inputs
        for (plans[1..]) |pl| {
            const sei = pl.leaf_cols[pl.selected_cols[out_c]];
            if (try schemaToKiwiDType(sei) != base_dt) return error.Type;
        }
        const dt: DType = if (base_dt == .val and sym_spec.matches(se0.name)) .sym else base_dt;
        if (dt == .val) {
            const empty_sa = try heap.allocStringArray(0, 0);
            vslots[out_c] = Value.obj(&empty_sa.header);
            if (total_rows > 0) {
                col_str_base[out_c] = num_str_cols * total_rgs;
                num_str_cols += 1;
            }
        } else {
            const col = try array_mod.initDense(heap, dt, total_rows);
            if (dt == .bit) {
                @memset(@as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.bit), 0);
            }
            vslots[out_c] = col;
        }
    }

    if (width > ncols) {
        var next = ncols;
        for (vslots[0..ncols], 0..) |col, i| {
            if (col.asObj().dtype != .sym) continue;
            const name = try std.fmt.allocPrint(alloc, "{s}_is_null", .{session.symbols.nameOf(kslots[i])});
            defer alloc.free(name);
            const id = try session.symbols.intern(name);
            if (std.mem.indexOfScalar(u32, kslots[0..next], id) != null) return error.Domain;
            kslots[next] = id;
            vslots[next] = try array_mod.initDense(heap, .bit, total_rows);
            next += 1;
        }
    }

    if (total_rows == 0) {
        return finishTable(heap, keys, vals, vslots, ncols);
    }

    if (comptime morsel_mod.supported) {
        if (session.pool) |mpool| {
            if (total_rows >= 32_768 and (ncols >= 2 or total_rgs >= 2)) {
                const str_chunks_par: []StrChunkBuf = if (num_str_cols > 0)
                    try std.heap.c_allocator.alloc(StrChunkBuf, num_str_cols * total_rgs)
                else
                    &.{};
                for (str_chunks_par) |*sc| sc.* = .{};
                defer if (str_chunks_par.len > 0) {
                    for (str_chunks_par) |*sc| sc.deinit(std.heap.c_allocator);
                    std.heap.c_allocator.free(str_chunks_par);
                };

                const ParTask = struct {
                    out_c: usize,
                    file_idx: usize, // std.math.maxInt(usize) => whole column across all files & RGs (for .bit)
                    rg_idx: usize,
                    row_offset: usize,
                    str_slot: usize, // std.math.maxInt(usize) => non-string task
                };
                const ParCtx = struct {
                    alloc: std.mem.Allocator,
                    heap: *Heap,
                    symbols: *SymbolTable,
                    plans: []const ParsedParquet,
                    vslots: []Value,
                    tasks: []const ParTask,
                    str_chunks: []StrChunkBuf,
                    main_cols: []const usize,
                    retries: []std.atomic.Value(u8),
                    first_err: std.atomic.Value(u8) = .init(0),
                    err_val: KError = error.Parse,
                    main_err: ?KError = null,

                    fn runTask(raw: *anyopaque, _: usize, range: morsel_mod.Range) void {
                        const self: *@This() = @ptrCast(@alignCast(raw));
                        for (range.start..range.end) |idx| {
                            if (self.first_err.load(.monotonic) != 0) return;
                            const t = self.tasks[idx];
                            if (t.str_slot != std.math.maxInt(usize)) {
                                const pl = self.plans[t.file_idx];
                                const fc = pl.selected_cols[t.out_c];
                                const rg = pl.row_groups[t.rg_idx];
                                decodeStrChunkFromInput(std.heap.c_allocator, pl.input, pl.leaf_cols[fc], rg.columns[fc], @intCast(rg.num_rows), &self.str_chunks[t.str_slot]) catch |e| {
                                    if (self.first_err.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) self.err_val = e;
                                    return;
                                };
                                continue;
                            }
                            if (self.retries[t.out_c].load(.acquire) != 0) continue;
                            var local_retry = false;
                            if (t.file_idx == std.math.maxInt(usize)) {
                                var off: usize = 0;
                                for (self.plans) |pl| {
                                    const fc = pl.selected_cols[t.out_c];
                                    for (pl.surviving_rgs) |rgi| {
                                        decodeChunkFromInput(std.heap.c_allocator, null, null, pl.input, pl.leaf_cols[fc], pl.row_groups[rgi].columns[fc], &self.vslots[t.out_c], off, &local_retry) catch |e| {
                                            if (self.first_err.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) self.err_val = e;
                                            return;
                                        };
                                        if (local_retry) {
                                            self.retries[t.out_c].store(1, .release);
                                            break;
                                        }
                                        off += @intCast(pl.row_groups[rgi].num_rows);
                                    }
                                    if (local_retry) break;
                                }
                            } else {
                                const pl = self.plans[t.file_idx];
                                const fc = pl.selected_cols[t.out_c];
                                decodeChunkFromInput(std.heap.c_allocator, null, null, pl.input, pl.leaf_cols[fc], pl.row_groups[t.rg_idx].columns[fc], &self.vslots[t.out_c], t.row_offset, &local_retry) catch |e| {
                                    if (self.first_err.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) self.err_val = e;
                                    return;
                                };
                                if (local_retry) self.retries[t.out_c].store(1, .release);
                            }
                        }
                    }

                    fn runMain(raw: *anyopaque) void {
                        const self: *@This() = @ptrCast(@alignCast(raw));
                        for (self.main_cols) |out_c| {
                            var off: usize = 0;
                            for (self.plans) |pl| {
                                const fc = pl.selected_cols[out_c];
                                for (pl.surviving_rgs) |rgi| {
                                    decodeChunkFromInput(self.alloc, self.heap, self.symbols, pl.input, pl.leaf_cols[fc], pl.row_groups[rgi].columns[fc], &self.vslots[out_c], off, null) catch |e| {
                                        if (self.main_err == null) self.main_err = e;
                                        self.first_err.store(1, .release);
                                        break;
                                    };
                                    off += @intCast(pl.row_groups[rgi].num_rows);
                                }
                                if (self.main_err != null) break;
                            }
                        }
                    }
                };

                var tasks: std.ArrayListUnmanaged(ParTask) = .empty;
                defer tasks.deinit(alloc);
                var main_cols: std.ArrayListUnmanaged(usize) = .empty;
                defer main_cols.deinit(alloc);

                for (0..ncols) |out_c| {
                    const dt = vslots[out_c].asObj().dtype;
                    if (dt == .sym) {
                        try main_cols.append(alloc, out_c);
                    } else if (dt == .val) {
                        const sbase = col_str_base[out_c];
                        var off: usize = 0;
                        var rg_seq: usize = 0;
                        for (plans, 0..) |pl, fi| {
                            for (pl.surviving_rgs) |rgi| {
                                try tasks.append(alloc, .{
                                    .out_c = out_c,
                                    .file_idx = fi,
                                    .rg_idx = rgi,
                                    .row_offset = off,
                                    .str_slot = sbase + rg_seq,
                                });
                                off += @intCast(pl.row_groups[rgi].num_rows);
                                rg_seq += 1;
                            }
                        }
                    } else if (dt == .bit) {
                        try tasks.append(alloc, .{ .out_c = out_c, .file_idx = std.math.maxInt(usize), .rg_idx = 0, .row_offset = 0, .str_slot = std.math.maxInt(usize) });
                    } else {
                        var off: usize = 0;
                        for (plans, 0..) |pl, fi| {
                            for (pl.surviving_rgs) |rgi| {
                                try tasks.append(alloc, .{ .out_c = out_c, .file_idx = fi, .rg_idx = rgi, .row_offset = off, .str_slot = std.math.maxInt(usize) });
                                off += @intCast(pl.row_groups[rgi].num_rows);
                            }
                        }
                    }
                }

                if (tasks.items.len >= 2 or (tasks.items.len >= 1 and main_cols.items.len >= 1)) {
                    const retries = try alloc.alloc(std.atomic.Value(u8), ncols);
                    defer alloc.free(retries);
                    for (retries) |*r| r.* = .init(0);

                    var ctx = ParCtx{
                        .alloc = alloc,
                        .heap = heap,
                        .symbols = &session.symbols,
                        .plans = plans,
                        .vslots = vslots,
                        .tasks = tasks.items,
                        .str_chunks = str_chunks_par,
                        .main_cols = main_cols.items,
                        .retries = retries,
                    };
                    const has_main = main_cols.items.len > 0;
                    _ = mpool.runErasedWithMain(
                        tasks.items.len,
                        1,
                        morsel_mod.default_max_workers,
                        @ptrCast(&ctx),
                        ParCtx.runTask,
                        if (has_main) @ptrCast(&ctx) else null,
                        if (has_main) ParCtx.runMain else null,
                    );
                    if (ctx.main_err) |e| return e;
                    if (ctx.first_err.load(.acquire) != 0) return ctx.err_val;

                    for (0..ncols) |out_c| {
                        const sbase = col_str_base[out_c];
                        if (sbase != std.math.maxInt(usize)) {
                            const sa_val = try stitchStrChunks(heap, total_rows, str_chunks_par[sbase .. sbase + total_rgs]);
                            heap.release(vslots[out_c]);
                            vslots[out_c] = sa_val;
                        } else if (retries[out_c].load(.acquire) != 0) {
                            const old_d: *DenseHeader = @fieldParentPtr("header", vslots[out_c].asObj());
                            const widened = try array_mod.initDense(heap, .i64, old_d.len);
                            heap.release(vslots[out_c]);
                            vslots[out_c] = widened;
                            var off: usize = 0;
                            for (plans) |pl| {
                                const fc = pl.selected_cols[out_c];
                                for (pl.surviving_rgs) |rgi| {
                                    try decodeChunkFromInput(alloc, heap, &session.symbols, pl.input, pl.leaf_cols[fc], pl.row_groups[rgi].columns[fc], &vslots[out_c], off, null);
                                    off += @intCast(pl.row_groups[rgi].num_rows);
                                }
                            }
                        }
                    }

                    return finishTable(heap, keys, vals, vslots, ncols);
                }
            }
        }
    }

    const str_chunks_ser: []StrChunkBuf = if (num_str_cols > 0) try alloc.alloc(StrChunkBuf, num_str_cols * total_rgs) else &.{};
    for (str_chunks_ser) |*sc| sc.* = .{};
    defer if (str_chunks_ser.len > 0) {
        for (str_chunks_ser) |*sc| sc.deinit(alloc);
        alloc.free(str_chunks_ser);
    };

    var row_offset: usize = 0;
    var rg_seq_ser: usize = 0;
    for (plans) |pl| {
        for (pl.surviving_rgs) |rgi| {
            const rg = pl.row_groups[rgi];
            for (0..ncols) |out_c| {
                try session.vm.checkCancelled();
                const fc = pl.selected_cols[out_c];
                const sbase = col_str_base[out_c];
                if (sbase != std.math.maxInt(usize)) {
                    try decodeStrChunkFromInput(alloc, pl.input, pl.leaf_cols[fc], rg.columns[fc], @intCast(rg.num_rows), &str_chunks_ser[sbase + rg_seq_ser]);
                } else {
                    try decodeChunkFromInput(alloc, heap, &session.symbols, pl.input, pl.leaf_cols[fc], rg.columns[fc], &vslots[out_c], row_offset, null);
                }
            }
            row_offset += @intCast(rg.num_rows);
            rg_seq_ser += 1;
        }
    }
    for (0..ncols) |out_c| {
        const sbase = col_str_base[out_c];
        if (sbase != std.math.maxInt(usize)) {
            const sa_val = try stitchStrChunks(heap, total_rows, str_chunks_ser[sbase .. sbase + total_rgs]);
            heap.release(vslots[out_c]);
            vslots[out_c] = sa_val;
        }
    }

    return finishTable(heap, keys, vals, vslots, ncols);
}

test "Snappy decompressor handles literals and overlapping copies with zero leaks" {
    // Snappy encoding of "aaaaabbbbb": uncomp_len=10, literal 'a' (tag=0,len=1 -> 0x00, 'a'),
    // copy1 len=4 off=1 (tag=1, len-4=0 -> 0x01, 0x01), literal 'b' (0x00, 'b'), copy1 len=4 off=1 (0x01, 0x01)
    const compressed = [_]u8{ 10, 0x00, 'a', 0x01, 0x01, 0x00, 'b', 0x01, 0x01 };
    const dec = try decompressSnappy(std.testing.allocator, &compressed);
    defer std.testing.allocator.free(dec);
    try std.testing.expectEqualStrings("aaaaabbbbb", dec);
}

test "nullable symbol pages distinguish empty text and SQL null across a bit boundary" {
    const s = try Session.create(std.testing.allocator, .{ .gpu_mode = .off });
    defer s.destroy();
    const heap = &s.heap;
    const keys = try array_mod.initDense(heap, .sym, 2);
    defer heap.release(keys);
    const names = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
    names[0] = try s.symbols.intern("label");
    names[1] = try s.symbols.intern("label_is_null");
    const vals = try array_mod.initDense(heap, .val, 2);
    defer heap.release(vals);
    const cols = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(cols, Value.nil());
    cols[0] = try array_mod.initDense(heap, .sym, 66);
    cols[1] = try array_mod.initDense(heap, .bit, 66);
    const data: *DenseHeader = @fieldParentPtr("header", cols[0].asObj());
    @memset(data.payloadMut(.sym), 0);
    const se = SchemaElem{ .phys_type = 6, .null_sym = null_symbol };
    try decodePlainPage(heap, &s.symbols, data, se, "\x00\x00\x00\x00\x01\x00\x00\x00x", &.{ 1, 0, 0, 1 }, 62, 4, 2);
    const table = try finishTable(heap, keys, vals, cols, 1);
    defer heap.release(table);
    const mask: *DenseHeader = @fieldParentPtr("header", cols[1].asObj());
    try std.testing.expectEqualSlices(u64, &.{ @as(u64, 1) << 63, 1 }, mask.payloadConst(.bit));
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, s.symbols.lookup("x").? }, data.payloadConst(.sym)[62..]);
}

test "packed runs decode across half-byte boundaries and tails" {
    var data: [65]u8 = undefined;
    for (1..33) |width| {
        @memset(&data, 0);
        data[0] = 5; // Two groups, with the last index padded.
        var expected: [15]u32 = undefined;
        for (&expected, 0..) |*value, i| {
            value.* = 0;
            for (0..width) |j| {
                const b = i * width + j;
                if ((i + j * 3) % 5 < 2) {
                    data[1 + b / 8] |= @as(u8, 1) << @intCast(b % 8);
                    value.* |= @as(u32, 1) << @intCast(j);
                }
            }
        }
        var actual: [15]u32 = undefined;
        try decodeRleBitPacked(data[0 .. 1 + 2 * width], @intCast(width), &actual);
        try std.testing.expectEqualSlices(u32, &expected, &actual);
        try std.testing.expectError(error.Parse, decodeRleBitPacked(data[0 .. 2 * width], @intCast(width), &actual));
    }
}

test "short Snappy copies overwrite speculative bytes and respect the tail" {
    const input = "\x24\x3cabcdefghijklmnop\x01\x10\x3cABCDEFGHIJKLMNOP";
    const dec = try decompressSnappy(std.testing.allocator, input);
    defer std.testing.allocator.free(dec);
    try std.testing.expectEqualStrings("abcdefghijklmnopabcdABCDEFGHIJKLMNOP", dec);
}
