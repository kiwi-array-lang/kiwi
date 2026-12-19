const std = @import("std");
const builtin = @import("builtin");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const session_mod = @import("session.zig");
const arrow_mod = @import("arrow.zig");
const ipc_mod = @import("ipc.zig");
const render_mod = @import("render.zig");
const morsel_mod = @import("morsel.zig");
const accounting = @import("accounting_allocator.zig");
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

    pub noinline fn matches(self: SymSpec, col_name: []const u8) bool {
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

noinline fn readUvarint(bytes: []const u8, pos: *usize) KError!u64 {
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
            if (tag != 3) {
                // Both short tags encode their offset width in the tag.
                // For COPY_1 ignore the high byte, which can be the next tag.
                if (src.len - pos < tag) return error.Parse;
                const word = if (src.len - pos >= 2) std.mem.readInt(u16, src[pos..][0..2], .little) else @as(u16, src[pos]);
                copy_len = if (tag == 1) ((b >> 2) & 7) + 4 else (b >> 2) + 1;
                offset = if (tag == 1) (@as(usize, b & 0xE0) << 3) | (word & 255) else word;
                pos += tag;
            } else {
                if (pos + 4 > src.len) return error.Parse;
                copy_len = @as(usize, b >> 2) + 1;
                offset = std.mem.readInt(u32, src[pos..][0..4], .little);
                pos += 4;
            }
            if (offset == 0 or offset > out_pos or out_pos + copy_len > uncomp_len) return error.Parse;
            // A full word must fit entirely inside the decoded prefix.
            if (offset >= 16 and uncomp_len - out_pos >= std.mem.alignForward(usize, copy_len, 16)) {
                // Snappy copies at most 64 bytes. Each source word is
                // already available, including overlapping back references.
                var i = out_pos;
                while (i < out_pos + copy_len) : (i += 16) {
                    @memcpy(out[i..][0..16], out[i - offset ..][0..16]);
                }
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

const ZLibStream = extern struct {
    next_in: ?[*]const u8 = null,
    avail_in: c_uint = 0,
    total_in: c_ulong = 0,
    next_out: ?[*]u8 = null,
    avail_out: c_uint = 0,
    total_out: c_ulong = 0,
    msg: ?[*:0]const u8 = null,
    state: ?*anyopaque = null,
    zalloc: ?*const anyopaque = null,
    zfree: ?*const anyopaque = null,
    opaque_ctx: ?*anyopaque = null,
    data_type: c_int = 0,
    adler: c_ulong = 0,
    reserved: c_ulong = 0,
};

const ZlibSyms = struct {
    version: ?*const fn () callconv(.c) [*:0]const u8 = null,
    init2: ?*const fn (*ZLibStream, c_int, [*:0]const u8, c_int) callconv(.c) c_int = null,
    inflate: ?*const fn (*ZLibStream, c_int) callconv(.c) c_int = null,
    end: ?*const fn (*ZLibStream) callconv(.c) c_int = null,
    reset: ?*const fn (*ZLibStream) callconv(.c) c_int = null,
};

var zlib_state: std.atomic.Value(u8) = .init(0);
var zlib_cached: ZlibSyms = .{};

fn loadZlib() *const ZlibSyms {
    if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return &zlib_cached;
    if (zlib_state.load(.acquire) == 2) return &zlib_cached;
    if (zlib_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        const candidates: []const [*:0]const u8 = if (comptime builtin.os.tag.isDarwin()) &.{
            "/usr/lib/libz.1.dylib",
            "libz.1.dylib",
            "libz.dylib",
        } else &.{
            "libz.so.1",
            "/lib/x86_64-linux-gnu/libz.so.1",
            "/usr/lib/x86_64-linux-gnu/libz.so.1",
            "/lib/aarch64-linux-gnu/libz.so.1",
            "/usr/lib/aarch64-linux-gnu/libz.so.1",
            "/usr/lib64/libz.so.1",
            "libz.so",
        };
        for (candidates) |path| {
            if (std.c.dlopen(path, .{ .LAZY = true })) |h| {
                const ver = std.c.dlsym(h, "zlibVersion");
                const ini = std.c.dlsym(h, "inflateInit2_");
                const inf = std.c.dlsym(h, "inflate");
                const end = std.c.dlsym(h, "inflateEnd");
                const rst = std.c.dlsym(h, "inflateReset");
                if (ver != null and ini != null and inf != null and end != null) {
                    zlib_cached = .{
                        .version = @ptrCast(@alignCast(ver.?)),
                        .init2 = @ptrCast(@alignCast(ini.?)),
                        .inflate = @ptrCast(@alignCast(inf.?)),
                        .end = @ptrCast(@alignCast(end.?)),
                        .reset = if (rst) |r| @ptrCast(@alignCast(r)) else null,
                    };
                    break;
                }
            }
        }
        zlib_state.store(2, .release);
        return &zlib_cached;
    }
    while (zlib_state.load(.acquire) != 2) std.atomic.spinLoopHint();
    return &zlib_cached;
}

fn decompressGzip(alloc: std.mem.Allocator, src: []const u8, uncomp_len: usize) KError![]u8 {
    @branchHint(.cold);
    if (comptime builtin.os.tag != .freestanding and builtin.os.tag != .windows) {
        return decompressGzipWith(alloc, src, uncomp_len, loadZlib());
    }
    return decompressGzipWith(alloc, src, uncomp_len, &.{});
}

fn decompressGzipWith(alloc: std.mem.Allocator, src: []const u8, uncomp_len: usize, z: *const ZlibSyms) KError![]u8 {
    if (z.init2) |init2| {
        const inf = z.inflate.?;
        const zend = z.end.?;
        const ver = z.version.?();
        const out = try alloc.alloc(u8, uncomp_len);
        errdefer alloc.free(out);
        var zs: ZLibStream = .{};
        if (init2(&zs, 15 + 32, ver, @sizeOf(ZLibStream)) != 0) return error.Parse;
        defer _ = zend(&zs);
        var in_off: usize = 0;
        var out_off: usize = 0;
        while (true) {
            zs.next_in = src.ptr + in_off;
            zs.avail_in = @intCast(@min(src.len - in_off, std.math.maxInt(c_uint)));
            zs.next_out = out.ptr + out_off;
            zs.avail_out = @intCast(@min(uncomp_len - out_off, std.math.maxInt(c_uint)));
            const prev_in = zs.avail_in;
            const prev_out = zs.avail_out;
            const rc = inf(&zs, 0); // Z_NO_FLUSH
            in_off += prev_in - zs.avail_in;
            out_off += prev_out - zs.avail_out;
            if (rc == 1) { // Z_STREAM_END (handle concatenated gzip members if any)
                if (in_off == src.len) break;
                const rst = z.reset orelse return error.Parse;
                if (rst(&zs) != 0) return error.Parse;
                continue;
            }
            if (rc != 0 or (zs.avail_in == prev_in and zs.avail_out == prev_out)) return error.Parse;
        }
        if (out_off != uncomp_len) return error.Parse;
        return out;
    } else {
        const out = try alloc.alloc(u8, uncomp_len);
        errdefer alloc.free(out);
        var written: usize = 0;
        var in: std.Io.Reader = .fixed(src);
        while (in.bufferedLen() != 0) {
            // Each member has independent history, checksum and size.
            var writer = std.Io.Writer.fixed(out[written..]);
            var dec: std.compress.flate.Decompress = .init(&in, .gzip, &.{});
            _ = dec.reader.streamRemaining(&writer) catch return error.Parse;
            const footer = dec.container_metadata.gzip;
            if (footer.count != @as(u32, @truncate(writer.end)) or
                footer.crc != std.hash.Crc32.hash(writer.buffered())) return error.Parse;
            written += writer.end;
        }
        if (src.len == 0 or written != uncomp_len) return error.Parse;
        return out;
    }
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
        // Only the logical prefix is available as match history. Extra
        // bytes in a short copy are in bounds and overwritten before use.
        if (lit_len < 16 and src.len - si >= 16 and uncomp_len - di >= 16) {
            @memcpy(out[di..][0..16], src[si..][0..16]);
        } else @memcpy(out[di .. di + lit_len], src[si .. si + lit_len]);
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
        if (off >= 8 and mlen <= 8 and uncomp_len - di >= 8) {
            @memcpy(out[di..][0..8], out[di - off ..][0..8]);
            di += mlen;
        } else if (off >= 16 and mlen <= 16 and uncomp_len - di >= 16) {
            @memcpy(out[di..][0..16], out[di - off ..][0..16]);
            di += mlen;
        } else if (off == 1) {
            @memset(out[di .. di + mlen], out[di - 1]);
            di += mlen;
        } else {
            // The whole copied prefix is valid for the next repetition.
            const start = di - off;
            var rem = mlen;
            while (rem > 0) {
                const chunk = @min(rem, di - start);
                @memcpy(out[di .. di + chunk], out[start..][0..chunk]);
                di += chunk;
                rem -= chunk;
            }
        }
    }
    if (di != uncomp_len) return error.Parse;
    return out;
}

noinline fn decompressPage(alloc: std.mem.Allocator, codec: i32, src: []const u8, uncomp_len: usize) KError![]u8 {
    return switch (codec) {
        0 => blk: { // UNCOMPRESSED
            const buf = try alloc.alloc(u8, src.len);
            @memcpy(buf, src);
            break :blk buf;
        },
        1 => @call(.never_inline, decompressSnappy, .{ alloc, src }),
        2 => @call(.never_inline, decompressGzip, .{ alloc, src, uncomp_len }),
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

    noinline fn readByte(self: *ThriftReader) KError!u8 {
        if (self.pos >= self.buf.len) return error.Parse;
        const b = self.buf[self.pos];
        self.pos += 1;
        return b;
    }

    noinline fn readVarU64(self: *ThriftReader) KError!u64 {
        return readUvarint(self.buf, &self.pos);
    }

    noinline fn readI32(self: *ThriftReader) KError!i32 {
        return @truncate(zigzagDecode(try self.readVarU64()));
    }

    noinline fn readI64(self: *ThriftReader) KError!i64 {
        return zigzagDecode(try self.readVarU64());
    }

    noinline fn readBytes(self: *ThriftReader) KError![]const u8 {
        const len = std.math.cast(usize, try self.readVarU64()) orelse return error.Parse;
        return self.take(len);
    }

    noinline fn take(self: *ThriftReader, len: usize) KError![]const u8 {
        if (len > self.buf.len - self.pos) {
            // Signal exhaustion to the windowed page-header reader.
            self.pos = self.buf.len;
            return error.Parse;
        }
        const sl = self.buf[self.pos .. self.pos + len];
        self.pos += len;
        return sl;
    }

    const FieldHdr = struct {
        id: i16,
        wire_type: u4,
    };

    noinline fn nextField(self: *ThriftReader, last_id: *i16) KError!?FieldHdr {
        const b = try self.readByte();
        if (b == 0) return null;
        const wire_type: u4 = @truncate(b & 0x0F);
        const delta: i16 = @intCast(b >> 4);
        const id: i16 = if (delta != 0) std.math.add(i16, last_id.*, delta) catch return error.Parse else @truncate(zigzagDecode(try self.readVarU64()));
        last_id.* = id;
        return .{ .id = id, .wire_type = wire_type };
    }

    noinline fn readListHdr(self: *ThriftReader) KError!struct { elem_type: u4, len: usize } {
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
            7 => _ = try self.take(8), // double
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
    total_uncompressed_size: i64 = 0,
    total_compressed_size: i64 = 0,
    data_page_offset: i64 = 0,
    dict_page_offset: i64 = 0,
    has_dict_offset: bool = false,
    null_count: i64 = -1,
    min_bytes: []const u8 = &.{},
    max_bytes: []const u8 = &.{},
    has_modern_minmax: bool = false,
    exact_max: bool = false,
    exact_min: bool = false,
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
            6 => cm.total_uncompressed_size = try r.readI64(),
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
                        7 => cm.exact_max = sf.wire_type == 1,
                        8 => cm.exact_min = sf.wire_type == 1,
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
    var cols: []ColMeta = &.{};
    errdefer if (cols.len != 0) alloc.free(cols);
    var num_rows: i64 = 0;
    var last: i16 = 0;
    while (try r.nextField(&last)) |f| {
        switch (f.id) {
            1 => {
                const lh = try r.readListHdr();
                if (cols.len != 0) alloc.free(cols);
                cols = &.{};
                cols = try alloc.alloc(ColMeta, lh.len);
                for (cols) |*dst_cm| {
                    var cm: ColMeta = .{};
                    var clast: i16 = 0;
                    while (try r.nextField(&clast)) |cf| {
                        if (cf.id == 3) {
                            cm = try parseColMeta(r);
                        } else {
                            try r.skipValue(cf.wire_type);
                        }
                    }
                    dst_cm.* = cm;
                }
            },
            3 => num_rows = try r.readI64(),
            else => try r.skipValue(f.wire_type),
        }
    }
    return .{ .columns = cols, .num_rows = num_rows };
}

noinline fn parsePageHeader(r: *ThriftReader) KError!PageHdr {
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

// A hybrid stream alternates repeated values with packed groups of eight.
// The consumer bounds the last run by the number of unpadded values.
const HybridRun = struct {
    count: usize,
    value: u32 = 0,
    literals: []const u8 = &.{},

    noinline fn next(src: []const u8, pos: *usize, width: u6) KError!HybridRun {
        if (width == 0) return .{ .count = std.math.maxInt(usize) };
        const header = try readUvarint(src, pos);
        const n = std.math.cast(usize, header >> 1) orelse return error.Parse;
        if (n == 0) return error.Parse;
        if (header & 1 == 0) {
            const size = (@as(usize, width) + 7) / 8;
            if (size > src.len - pos.*) return error.Parse;
            var val: u32 = 0;
            for (0..size) |i| val |= @as(u32, src[pos.* + i]) << @intCast(i * 8);
            pos.* += size;
            return .{ .count = n, .value = val };
        }
        if (n > (src.len - pos.*) / width or n > std.math.maxInt(usize) / 8) return error.Parse;
        const bytes = src[pos.*..][0 .. n * width];
        pos.* += bytes.len;
        return .{ .count = n * 8, .literals = bytes };
    }
};

noinline fn decodeRleBitPacked(src: []const u8, bit_width: u6, out: []u32) KError!void {
    var pos: usize = 0;
    var start: usize = 0;
    while (start < out.len) {
        const run = try HybridRun.next(src, &pos, bit_width);
        const take = @min(run.count, out.len - start);
        const dest = out[start..][0..take];
        if (run.literals.len == 0) @memset(dest, run.value) else unpackIds(run.literals, bit_width, dest);
        start += take;
    }
}

noinline fn unpackIds(src: []const u8, bit_width: u6, out: []u32) void {
    const mask: u64 = if (bit_width == 32) 0xFFFFFFFF else (@as(u64, 1) << bit_width) - 1;
    var out_i: usize = 0;
    var bit_pos: usize = 0;
    const end = out.len;
    // Four indices start at bit 0 or 4. Even at 15 bits each
    // they fit in one word. Leave short tails to the scalar loop.
    if (bit_width <= 15) {
        while (end - out_i >= 4 and src.len - (bit_pos >> 3) >= 8) {
            const word = std.mem.readInt(u64, src[(bit_pos >> 3)..][0..8], .little) >> @intCast(bit_pos & 7);
            inline for (0..4) |j| out[out_i + j] = @intCast((word >> @as(u6, @intCast(bit_width * j))) & mask);
            bit_pos += @as(usize, bit_width) * 4;
            out_i += 4;
        }
    }
    while (out_i < end) {
        const byte_i = (bit_pos >> 3);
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
}

fn decodeDeltaBinaryPacked(alloc: std.mem.Allocator, src: []const u8, pos: *usize) KError![]i64 {
    return decodeDelta(alloc, src, pos, null);
}

// When supplied, the output window must match the encoded value count.
fn decodeDelta(alloc: std.mem.Allocator, src: []const u8, pos: *usize, output: ?[]i64) KError![]i64 {
    return decodeDeltaTo(alloc, src, pos, output, null);
}

// A counts scan only needs one miniblock of scratch.
noinline fn decodeDeltaTo(alloc: std.mem.Allocator, src: []const u8, pos: *usize, output: ?[]i64, cursor: ?*NumericScan.Page) KError![]i64 {
    const block_size: usize = @intCast(try readUvarint(src, pos));
    const miniblocks: usize = @intCast(try readUvarint(src, pos));
    const total_vals: usize = @intCast(try readUvarint(src, pos));
    const first_val = zigzagDecode(try readUvarint(src, pos));
    if (miniblocks == 0 or block_size < miniblocks) return error.Parse;
    const vals_per_mini = block_size / miniblocks;
    if (vals_per_mini > std.math.maxInt(usize) / 64) return error.Parse;

    if (output) |dst| if (dst.len != total_vals) return error.Parse;
    if (cursor) |c| if (c.valid != total_vals) return error.Parse;
    const dest = output orelse try alloc.alloc(i64, if (cursor != null) @min(total_vals, vals_per_mini) else total_vals);
    errdefer if (output == null) alloc.free(dest);
    if (total_vals == 0) return dest;
    if (cursor) |c| {
        try c.insertNull(0);
        try c.integer(first_val, 1);
    } else dest[0] = first_val;
    var cur = first_val;
    var written: usize = 1;

    while (written < total_vals) {
        if (cursor) |c| try c.agg.session.vm.checkCancelled();
        const min_delta = zigzagDecode(try readUvarint(src, pos));
        if (miniblocks > src.len - pos.*) return error.Parse;
        const bws = src[pos.* .. pos.* + miniblocks];
        pos.* += miniblocks;
        for (bws) |bw_raw| {
            const bw: u7 = @intCast(@min(bw_raw, 64));
            const byte_count = (vals_per_mini * @as(usize, bw) + 7) / 8;
            if (byte_count > src.len - pos.*) return error.Parse;
            if (written < total_vals) {
                const take = @min(vals_per_mini, total_vals - written);
                // Every value in this miniblock repeats the previous key.
                if (cursor != null and bw == 0 and min_delta == 0) {
                    try cursor.?.insertNull(written);
                    try cursor.?.integer(cur, take);
                    written += take;
                    continue;
                }
                if (bw == 0 and cursor != null and cursor.?.stride(cur, min_delta, take)) {
                    cur +%= min_delta *% @as(i64, @intCast(take));
                    written += take;
                    continue;
                }
                const out = if (cursor != null) dest[0..take] else dest[written..][0..take];
                if (bw == 0) {
                    for (0..take) |i| {
                        cur +%= min_delta;
                        out[i] = cur;
                    }
                } else if (bw <= 32) {
                    // Up to 32 bits plus seven carried bits. Consume each
                    // byte once and never read beyond a partial miniblock.
                    var bits: u64 = 0;
                    var held: u8 = 0;
                    var next = pos.*;
                    const mask = (@as(u64, 1) << @intCast(bw)) - 1;
                    for (0..take) |i| {
                        while (held < bw) : (held += 8) {
                            bits |= @as(u64, src[next]) << @intCast(held);
                            next += 1;
                        }
                        cur +%= min_delta +% @as(i64, @intCast(bits & mask));
                        out[i] = cur;
                        bits >>= @intCast(bw);
                        held -= bw;
                    }
                } else {
                    const mask: u128 = if (bw == 64) std.math.maxInt(u64) else (@as(u128, 1) << bw) - 1;
                    var bit_pos: usize = 0;
                    for (0..take) |i| {
                        const bi = pos.* + (bit_pos >> 3);
                        const bo: u7 = @intCast(bit_pos & 7);
                        var acc: u128 = 0;
                        const avail = @min(@as(usize, 16), src.len - bi);
                        for (0..avail) |k| acc |= @as(u128, src[bi + k]) << @intCast(k * 8);
                        const udelta: i64 = @bitCast(@as(u64, @truncate((acc >> bo) & mask)));
                        cur = cur +% min_delta +% udelta;
                        out[i] = cur;
                        bit_pos += bw;
                    }
                }
                if (cursor) |c| try c.deltas(out, written);
                written += take;
            }
            pos.* += byte_count;
        }
    }
    if (cursor != null) {
        alloc.free(dest);
        return &.{};
    }
    return dest;
}

// ---------------------------------------------------------------------------
// Per-Column Page Decoding into Typed Kiwi Dense Columns
// ---------------------------------------------------------------------------

// V1 compresses the whole page. V2 stores levels before the compressed
// values. Keep both borrowed slices alive until the column consumes them.
const DataPage = struct {
    values: []const u8 = &.{},
    decoded: ?[]u8 = null,
    bitmap: ?[]const u8 = null,
    expanded: ?[]u32 = null,
    non_null: usize,

    noinline fn deinit(self: DataPage, alloc: std.mem.Allocator) void {
        if (self.expanded) |levels| alloc.free(levels);
        if (self.decoded) |bytes| alloc.free(bytes);
    }

    fn valid(self: *const DataPage, i: usize) bool {
        if (self.bitmap) |bits| return bits[i >> 3] & (@as(u8, 1) << @intCast(i & 7)) != 0;
        if (self.expanded) |levels| return levels[i] != 0;
        return true;
    }

    noinline fn levelsFrom(self: *DataPage, alloc: std.mem.Allocator, src: []const u8, n: usize, count_only: bool) KError!void {
        if (n == 0 or src.len == 0) return;
        // Scalar reductions only consume the compact value stream. Count
        // hybrid runs in place, ignoring padding in the last literal byte.
        var pos: usize = 0;
        var left = n;
        var present: usize = 0;
        while (left != 0) {
            const run = try HybridRun.next(src, &pos, 1);
            const take = @min(left, run.count);
            if (!count_only and (take < n or (run.literals.len == 0 and run.value != 1))) break;
            if (run.literals.len == 0) {
                if (run.value != 0) present += take;
            } else {
                const bits = run.literals;
                for (bits[0 .. take / 8]) |byte| present += @popCount(byte);
                if (take % 8 != 0) present += @popCount(bits[take / 8] & ((@as(u8, 1) << @intCast(take % 8)) - 1));
                if (!count_only and present != n) self.bitmap = bits;
            }
            left -= take;
        }
        if (left == 0) {
            self.non_null = present;
            return;
        }
        const dl = try alloc.alloc(u32, n);
        self.expanded = dl;
        try decodeRleBitPacked(src, 1, dl);
        self.non_null = 0;
        for (dl) |x| self.non_null += @intFromBool(x != 0);
    }

    noinline fn read(alloc: std.mem.Allocator, raw: []const u8, ph: PageHdr, codec: i32, optional: bool, count_only: bool) KError!DataPage {
        const n: usize = @intCast(ph.num_values);
        var page = DataPage{ .non_null = n };
        errdefer page.deinit(alloc);
        const v2 = ph.page_type == 3;
        var offset: usize = 0;
        if (v2) {
            if (ph.rep_levels_byte_len < 0 or ph.def_levels_byte_len < 0) return error.Parse;
            const rep: usize = @intCast(ph.rep_levels_byte_len);
            offset = rep + @as(usize, @intCast(ph.def_levels_byte_len));
            if (offset > raw.len or offset > ph.uncompressed_size) return error.Parse;
            if (optional and ph.num_nulls != 0) try page.levelsFrom(alloc, raw[rep..offset], n, count_only);
        }
        page.values = raw[offset..];
        if (codec != 0 and (!v2 or ph.v2_is_compressed)) {
            page.decoded = try decompressPage(alloc, codec, page.values, @as(usize, @intCast(ph.uncompressed_size)) - offset);
            page.values = page.decoded.?;
        }
        if (!v2 and optional) {
            if (page.values.len < 4) return error.Parse;
            const len = std.mem.readInt(u32, page.values[0..4], .little);
            const rest = page.values[4..];
            if (len > rest.len) return error.Parse;
            try page.levelsFrom(alloc, rest[0..len], n, count_only);
            page.values = rest[len..];
        }
        return page;
    }
};

const DictStorage = union(enum) {
    none: void,
    i32s: []i32,
    i64s: []i64,
    f32s: []f32,
    f64s: []f64,
    f16s: []f16,
    syms: []u32,

    noinline fn deinit(self: *DictStorage, alloc: std.mem.Allocator) void {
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

noinline fn decimalInvScale(scale: i32) f64 {
    if (scale <= 0) return 1.0;
    var p: f64 = 1.0;
    const n: usize = @intCast(@min(scale, 38));
    for (0..n) |_| p *= 10.0;
    return 1.0 / p;
}

noinline fn readBeSignedDecimal(bytes: []const u8) f64 {
    if (bytes.len == 0) return 0.0;
    const neg = (bytes[0] & 0x80) != 0;
    var acc: u128 = if (neg) std.math.maxInt(u128) else 0;
    for (bytes) |b| acc = (acc << 8) | b;
    const signed: i128 = @bitCast(acc);
    return @floatFromInt(signed);
}

noinline fn readInt96Nanos(raw12: []const u8) i64 {
    const nanos_day: i64 = @bitCast(std.mem.readInt(u64, raw12[0..8], .little));
    const julian_day: i64 = std.mem.readInt(i32, raw12[8..12], .little);
    return (julian_day - 2440588) *% 86_400_000_000_000 +% nanos_day;
}

noinline fn decodeDictPage(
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

// INT32 delta reconstruction wraps at the physical width before widening.
fn decodePhysicalInt(se: SchemaElem, x: i64) i64 {
    const v: i64 = if (se.phys_type == 1) @as(i32, @truncate(x)) else x;
    return if (se.is_date) v -% arrow_mod.unix_to_k2000_days else v;
}

noinline fn unsplitBytes(width: usize, src: []const u8, n: usize, offset: usize, dst: []u8) void {
    const count = dst.len / width;
    for (0..count) |i| {
        for (0..width) |j| dst[i * width + j] = src[j * n + offset + i];
    }
}

fn unsplit(comptime T: type, src: []const u8, n: usize, offset: usize, dst: []T) void {
    unsplitBytes(@sizeOf(T), src, n, offset, std.mem.sliceAsBytes(dst));
}

noinline fn projectSplit(comptime T: type, src: []const u8, page: *const DataPage, dst: []T) void {
    // Decode the packed prefix and scatter backwards over missing rows.
    var j = page.non_null;
    unsplit(T, src, j, 0, dst[0..j]);
    if (j == dst.len) return;
    var i = dst.len;
    while (i > 0) {
        i -= 1;
        if (page.valid(i)) {
            j -= 1;
            dst[i] = dst[j];
        } else dst[i] = std.math.nan(T);
    }
}

const Reduction = union(enum) { sum, stats, compare: PredOp };
const FieldScan = struct {
    list: compile_mod.Fields,
    selected: bool,
    above: ?i64,
};
pub const ScanMode = union(enum) {
    table,
    lengths,
    contains: []const u8,
    auto_counts,
    auto_sum,
    extreme: bool,
    fields: FieldScan,
    predicate: struct { op: compile_mod.ReductionOp, limit: i64 },
    paired: f64,
    grouped_sum,
    gather: struct { idx_hdr: *const heap_mod.ObjHeader, single_col: bool },
};

// Both targets consume widened keys and lengths. Only frequency counts
// allocate a group map. The scalar target ignores missing observations.
const kernels = @import("kernels.zig");

// Mirror kernels.sumSlice across arbitrary page and row-group boundaries.
// Carry the incomplete SIMD block so only the column tail is scalar.
fn ColumnSum(comptime T: type) type {
    const lanes = kernels.simdLanes(T);
    const V = @Vector(lanes, T);
    const width = 4 * lanes;
    return struct {
        acc: [4]V = @splat(@splat(0)),
        tail: [width]T = undefined,
        used: usize = 0,

        inline fn block(self: *@This(), x: []align(1) const T) void {
            inline for (0..4) |j| self.acc[j] += @as(V, x[j * lanes ..][0..lanes].*);
        }

        noinline fn push(self: *@This(), values: []align(1) const T) void {
            var rest = values;
            if (self.used != 0) {
                const n = @min(width - self.used, rest.len);
                @memcpy(self.tail[self.used..][0..n], rest[0..n]);
                self.used += n;
                if (self.used < width) return;
                self.block(&self.tail);
                self.used = 0;
                rest = rest[n..];
            }
            while (rest.len >= width) : (rest = rest[width..]) self.block(rest);
            @memcpy(self.tail[0..rest.len], rest);
            self.used = rest.len;
        }

        // Filtering before reduction changes the SIMD lane positions.
        // Compact in input order and carry the partial block across pages.
        noinline fn consume(self: *@This(), a: *NumericScan, values: []align(1) const T) void {
            const fields = a.fields orelse {
                self.push(values);
                a.count += @intCast(values.len);
                return;
            };
            var selected: [1024]T = undefined;
            var n: usize = 0;
            if (fields.above != null) {
                for (values) |x| {
                    selected[n] = x;
                    n += @intFromBool(x > a.real_limit);
                }
            } else {
                for (values) |x| {
                    selected[n] = x;
                    n += @intFromBool(!std.math.isNan(x));
                }
            }
            a.count += @intCast(n);
            if (fields.list.mask & 6 != 0) {
                var lo = a.fmin;
                var hi = a.fmax;
                for (selected[0..n]) |x| {
                    lo = @min(lo, x);
                    hi = @max(hi, x);
                }
                a.fmin = lo;
                a.fmax = hi;
            }
            if (fields.list.needsSum()) self.push(selected[0..n]);
        }

        noinline fn gather(self: *@This(), a: *NumericScan, items: []const T, ids: []const u32) KError!void {
            var values: [1024]T = undefined;
            for (ids, 0..) |id, i| {
                if (id >= items.len) return error.Index;
                values[i] = items[id];
            }
            self.consume(a, values[0..ids.len]);
        }

        noinline fn finish(self: *const @This()) T {
            const a = self.acc;
            var sum: T = @reduce(.Add, (a[0] + a[1]) + (a[2] + a[3]));
            for (self.tail[0..self.used]) |x| sum += x;
            return sum;
        }
    };
}

const OrderedCountsMap = struct {
    const empty = std.math.maxInt(u32);
    keys_list: std.ArrayListUnmanaged(u64) = .empty,
    vals_list: std.ArrayListUnmanaged(i64) = .empty,
    slots: []u32 = &.{},

    noinline fn deinit(self: *OrderedCountsMap, alloc: std.mem.Allocator) void {
        if (self.slots.len != 0) alloc.free(self.slots);
        self.keys_list.deinit(alloc);
        self.vals_list.deinit(alloc);
        self.* = .{};
    }

    inline fn keys(self: *const OrderedCountsMap) []const u64 {
        return self.keys_list.items;
    }

    inline fn values(self: *OrderedCountsMap) []i64 {
        return self.vals_list.items;
    }

    inline fn count(self: *const OrderedCountsMap) usize {
        return self.keys_list.items.len;
    }

    // Use the high log2(capacity) product bits with XXH64 prime 1. Middle
    // bits lose high-only keys. The golden-ratio multiplier also clusters
    // second-spaced nanosecond timestamps during early growth.
    inline fn bucket(key: u64, mask: usize) usize {
        const shift: u6 = @intCast(@clz(@as(u64, mask)));
        return @intCast((key *% 0x9E3779B185EBCA87) >> shift);
    }

    noinline fn grow(self: *OrderedCountsMap, alloc: std.mem.Allocator) KError!void {
        const new_cap: usize = if (self.slots.len == 0) 64 else self.slots.len * 2;
        const new_slots = try alloc.alloc(u32, new_cap);
        @memset(new_slots, empty);
        const mask = new_cap - 1;
        for (self.keys_list.items, 0..) |k, idx| {
            var s = bucket(k, mask);
            while (new_slots[s] != empty) s = (s + 1) & mask;
            new_slots[s] = @intCast(idx);
        }
        if (self.slots.len != 0) alloc.free(self.slots);
        self.slots = new_slots;
    }

    noinline fn contains(self: *const OrderedCountsMap, key: u64) bool {
        if (self.slots.len == 0) return false;
        const mask = self.slots.len - 1;
        var s = bucket(key, mask);
        while (self.slots[s] != empty) : (s = (s + 1) & mask) {
            if (self.keys_list.items[self.slots[s]] == key) return true;
        }
        return false;
    }

    noinline fn getOrPutZero(self: *OrderedCountsMap, alloc: std.mem.Allocator, key: u64, is_new: *bool) KError!usize {
        if (self.keys_list.items.len * 4 >= self.slots.len * 3) {
            try self.grow(alloc);
        }
        const mask = self.slots.len - 1;
        var s = bucket(key, mask);
        while (self.slots[s] != empty) : (s = (s + 1) & mask) {
            const idx = self.slots[s];
            if (self.keys_list.items[idx] == key) {
                is_new.* = false;
                return idx;
            }
        }
        const idx = self.keys_list.items.len;
        if (idx >= empty) return error.OutOfMemory;
        try self.keys_list.append(alloc, key);
        errdefer _ = self.keys_list.pop();
        try self.vals_list.append(alloc, 0);
        self.slots[s] = @intCast(idx);
        is_new.* = true;
        return idx;
    }
};

const FloatSum = union { single: ColumnSum(f32), double: ColumnSum(f64) };
const NumericScan = struct {
    const small_span = 2048;

    // A series of narrow, disjoint row groups can still contain only
    // unique values. Check the combined interval before choosing a map.
    const KeyRange = struct {
        lo: i64 = std.math.maxInt(i64),
        hi: i64 = std.math.minInt(i64),

        noinline fn include(self: *KeyRange, se: SchemaElem, cm: ColMeta) bool {
            if (se.phys_type != 2 or se.is_date or !cm.has_modern_minmax) return false;
            const lo = statAsI64(se, cm.min_bytes) orelse return false;
            const hi = statAsI64(se, cm.max_bytes) orelse return false;
            self.lo = @min(self.lo, lo);
            self.hi = @max(self.hi, hi);
            return lo <= hi and self.hi -| self.lo < small_span;
        }
    };

    column_sum: ?*FloatSum = null,
    sum_i32: bool = false,
    session: *Session,
    floating: bool,
    reduction: ?Reduction = null,
    filter: ?PredOp = null,
    integer: i64 = 0,
    fields: ?FieldScan = null,
    count: i64 = 0,
    imin: i64 = std.math.maxInt(i64),
    imax: i64 = std.math.minInt(i64),
    fmin: f64 = std.math.inf(f64),
    fmax: f64 = -std.math.inf(f64),
    int_limit: i64 = 0,
    real_limit: f64 = 0,
    small_base: ?i64 = null,
    groups: OrderedCountsMap = .{},
    negative_zero: ?usize = null,

    fn intKey(se: SchemaElem, x: i64) u64 {
        return @bitCast(decodePhysicalInt(se, x));
    }

    inline fn matches(cmp: PredOp, x: anytype, limit: @TypeOf(x)) @TypeOf(x == limit) {
        return switch (cmp) {
            .eq => x == limit,
            .lt => x < limit,
            .le => x <= limit,
            .gt => x > limit,
            .ge => x >= limit,
        };
    }

    noinline fn reduce(self: *NumericScan, op: Reduction, key: u64, n: usize) void {
        const len: i64 = @intCast(n);
        if (self.floating) {
            const x: f64 = @bitCast(key);
            if (std.math.isNan(x)) return;
            // Floating reductions use ColumnSum to preserve lane order.
            self.integer += if (matches(op.compare, x, self.real_limit)) len else 0;
        } else {
            const x: i64 = @bitCast(key);
            if (x == value_mod.int_null) return;
            if (self.filter) |cmp| if (!matches(cmp, x, self.int_limit)) return;
            switch (op) {
                .stats => {
                    self.integer +%= x *% len;
                    self.imin = @min(self.imin, x);
                    self.imax = @max(self.imax, x);
                    self.count += len;
                },
                .sum => self.integer +%= x *% len,
                .compare => |cmp| self.integer += if (pruneRange(i64, cmp, x, x, self.int_limit)) 0 else len,
            }
        }
    }

    // With exact integer endpoints and a known valid count, only the sum
    // needs data pages. A physical INT64 null sentinel would invalidate
    // the footer count. Floating-point columns may also contain NaNs.
    noinline fn useIntegerStats(self: *NumericScan, se: SchemaElem, cm: ColMeta) bool {
        if (self.floating or !cm.exact_min or !cm.exact_max or !cm.has_modern_minmax) return false;
        if (cm.null_count < 0 or cm.null_count >= cm.num_values or (se.converted_type >= 11 and se.converted_type <= 14)) return false;
        const lo = statAsI64(se, cm.min_bytes) orelse return false;
        const hi = statAsI64(se, cm.max_bytes) orelse return false;
        if (lo == value_mod.int_null or lo > hi) return false;
        self.imin = @min(self.imin, lo);
        self.imax = @max(self.imax, hi);
        self.count += cm.num_values - cm.null_count;
        return true;
    }

    // A comparison can count the entire group when both bounds pass.
    noinline fn exactStat(self: *NumericScan, se: SchemaElem, cm: ColMeta) bool {
        const op = self.reduction orelse return false;
        if (self.filter != null) return false;
        if (!cm.has_modern_minmax or (se.converted_type >= 11 and se.converted_type <= 14)) return false;
        if (op == .compare and !self.floating and cm.null_count >= 0 and cm.null_count <= cm.num_values) {
            const lo = statAsI64(se, cm.min_bytes) orelse return false;
            const hi = statAsI64(se, cm.max_bytes) orelse return false;
            if (lo == value_mod.int_null or lo > hi) return false;
            // Both bounds must pass, including for equality.
            const v = self.int_limit;
            if (pruneRange(i64, op.compare, lo, lo, v) or pruneRange(i64, op.compare, hi, hi, v)) return false;
            self.integer += cm.num_values - cm.null_count;
            return true;
        }
        return false;
    }

    noinline fn slot(self: *NumericScan, raw: u64) KError!usize {
        const key = if (self.floating) blk: {
            const x: f64 = @bitCast(raw);
            break :blk if (std.math.isNan(x)) value_mod.float_null_bits else if (x == 0) @as(u64, 0) else raw;
        } else raw;
        var is_new = false;
        const idx = try self.groups.getOrPutZero(self.session.allocator, key, &is_new);
        if (is_new and self.floating and key == 0 and raw != 0) self.negative_zero = idx;
        return idx;
    }

    noinline fn add(self: *NumericScan, key: u64, n: usize) KError!void {
        if (self.reduction) |op| return self.reduce(op, key, n);
        const i = try self.slot(key);
        self.groups.values()[i] += @intCast(n);
    }

    // Work in non-null ordinals. Missing values have no IDs or deltas.
    // Count all nulls together at the position of the first one.
    const Page = struct {
        agg: *NumericScan,
        se: SchemaElem,
        valid: usize,
        first_null: usize,
        nulls: usize,

        noinline fn insertNull(self: *Page, i: usize) KError!void {
            if (i >= self.first_null) {
                try self.agg.add(if (self.agg.floating) value_mod.float_null_bits else @bitCast(value_mod.int_null), self.nulls);
                self.first_null = std.math.maxInt(usize);
            }
        }

        fn integer(self: *Page, x: i64, n: usize) KError!void {
            try self.agg.add(intKey(self.se, x), n);
        }

        // A zero-width miniblock is an arithmetic progression. Fall back
        // for wraparound, missing sentinels or a threshold inside its range.
        noinline fn stride(self: *Page, prev: i64, step: i64, n: usize) bool {
            const op = self.agg.reduction orelse return false;
            if (self.se.phys_type != 2 or self.agg.filter != null) return false;
            const len: i64 = @intCast(n);
            const last = std.math.cast(i64, @as(i128, prev) + @as(i128, step) * len) orelse return false;
            const first = prev +% step;
            const lo = @min(first, last);
            const hi = @max(first, last);
            if (lo == value_mod.int_null) return false;
            switch (op) {
                .sum, .stats => {
                    self.agg.integer +%= @truncate(@divExact((@as(i128, first) + last) * len, 2));
                    if (op == .stats) {
                        self.agg.imin = @min(self.agg.imin, lo);
                        self.agg.imax = @max(self.agg.imax, hi);
                        self.agg.count += len;
                    }
                },
                .compare => |cmp| {
                    const limit = self.agg.int_limit;
                    if (pruneRange(i64, cmp, lo, hi, limit)) return true;
                    if (limit >= lo and limit <= hi) return false;
                    self.agg.integer += len;
                },
            }
            return true;
        }

        noinline fn ints(self: *Page, values: []align(1) const i64, op: Reduction) void {
            // The INT64 null sentinel cannot exceed a non-null threshold.
            // Keep the predicate in the loop so the compiler can vectorize it.
            if (op == .compare and op.compare == .gt) {
                var n: i64 = 0;
                for (values) |x| n += @intFromBool(x > self.agg.int_limit);
                self.agg.integer += n;
                return;
            }
            if (op == .sum and (self.agg.filter == null or self.agg.filter == .gt)) {
                self.agg.integer +%= kernels.sumAbove(values, if (self.agg.filter == null) value_mod.int_null else self.agg.int_limit);
            } else if (self.agg.filter != null) {
                for (values) |x| self.agg.reduce(op, @bitCast(x), 1);
            } else {
                const part = kernels.IntStats.scan(values);
                self.agg.integer +%= part.sum;
                self.agg.imin = @min(self.agg.imin, part.min);
                self.agg.imax = @max(self.agg.imax, part.max);
                self.agg.count += part.valid;
            }
        }

        noinline fn deltas(self: *Page, values: []const i64, base: usize) KError!void {
            if (self.agg.reduction) |op| {
                if (self.agg.sum_i32) {
                    var acc: i64 = 0;
                    for (values) |x| acc +%= @as(i32, @truncate(x));
                    self.agg.integer +%= acc;
                } else if ((op == .sum or op == .stats) and self.se.phys_type == 2) {
                    self.ints(values, op);
                } else for (values) |x| self.agg.reduce(op, intKey(self.se, x), 1);
                return;
            }
            var i: usize = 0;
            while (i < values.len) {
                try self.insertNull(base + i);
                var end = i + 1;
                while (end < values.len and values[end] == values[i]) end += 1;
                try self.integer(values[i], end - i);
                i = end;
            }
        }

        noinline fn floats(self: *Page, comptime T: type, bytes: []const u8, split: bool, op: Reduction) KError!void {
            const a = self.agg;
            var scratch: [512]T = undefined;
            var start: usize = 0;
            while (start < self.valid) : (start += scratch.len) {
                try a.session.vm.checkCancelled();
                const n: usize = @min(scratch.len, self.valid - start);
                const values: []align(1) const T = if (split) blk: {
                    unsplit(T, bytes, self.valid, start, scratch[0..n]);
                    break :blk scratch[0..n];
                } else std.mem.bytesAsSlice(T, bytes[start * @sizeOf(T) ..][0 .. n * @sizeOf(T)]);
                if (a.column_sum) |sum| {
                    if (T == f32) sum.single.consume(a, values) else sum.double.consume(a, values);
                    continue;
                }
                const cmp = op.compare;
                var count: i64 = 0;
                const limit = a.real_limit;
                for (values) |v| {
                    const x: f64 = v;
                    count += @intFromBool(matches(cmp, x, limit));
                }
                a.integer += count;
            }
        }

        // A narrow range avoids hashing each row. Always check offsets,
        // even with exact footer statistics. Keep the first null in order.
        noinline fn smallKeys(self: *Page, bytes: []const u8, split: bool, base: i64) KError!void {
            var slots: [small_span]u32 = @splat(std.math.maxInt(u32));
            var scratch: [512]i64 = undefined;
            var at: usize = 0;
            while (at < self.valid) {
                try self.agg.session.vm.checkCancelled();
                try self.insertNull(at);
                const n = @min(self.valid - at, self.first_null - at, if (split) scratch.len else 65536);
                const values: []align(1) const i64 = if (split) blk: {
                    unsplit(i64, bytes, self.valid, at, scratch[0..n]);
                    break :blk scratch[0..n];
                } else std.mem.bytesAsSlice(i64, bytes[at * 8 ..][0 .. n * 8]);
                for (values) |x| {
                    const offset: u64 = @bitCast(x -% base);
                    if (offset >= slots.len) {
                        try self.agg.add(@bitCast(x), 1);
                        continue;
                    }
                    const i: usize = @intCast(offset);
                    if (slots[i] == std.math.maxInt(u32)) slots[i] = @intCast(try self.agg.slot(@bitCast(x)));
                    self.agg.groups.values()[slots[i]] += 1;
                }
                at += n;
            }
        }

        noinline fn plain(self: *Page, bytes: []const u8, split: bool) KError!void {
            const width: usize = if (self.se.phys_type == 1 or self.se.phys_type == 4) 4 else 8;
            if (self.valid > bytes.len / width) return error.Parse;
            if (comptime builtin.cpu.arch.endian() == .little) {
                if (self.agg.small_base) |base| return self.smallKeys(bytes, split, base);
                if (self.agg.reduction) |op| switch (self.se.phys_type) {
                    4 => return self.floats(f32, bytes, split, op),
                    5 => return self.floats(f64, bytes, split, op),
                    else => {},
                };
                if (self.agg.sum_i32) {
                    var start: usize = 0;
                    var scratch: [512]i32 = undefined;
                    var acc: i64 = 0;
                    while (start < self.valid) : (start += scratch.len) {
                        if (start % 65536 == 0) try self.agg.session.vm.checkCancelled();
                        const n: usize = @min(scratch.len, self.valid - start);
                        const vals: []align(1) const i32 = if (split) blk: {
                            unsplit(i32, bytes, self.valid, start, scratch[0..n]);
                            break :blk scratch[0..n];
                        } else std.mem.bytesAsSlice(i32, bytes[start * 4 ..][0 .. n * 4]);
                        for (vals) |x| acc += x;
                    }
                    self.agg.integer +%= acc;
                    return;
                }
                if (self.se.phys_type == 2 and self.agg.reduction != null and (self.agg.reduction.? == .sum or self.agg.reduction.? == .stats or (self.agg.reduction.? == .compare and self.agg.reduction.?.compare == .gt))) {
                    var scratch: [512]i64 = undefined;
                    var start: usize = 0;
                    while (start < self.valid) {
                        try self.agg.session.vm.checkCancelled();
                        const n: usize = @min(if (split) scratch.len else 65536, self.valid - start);
                        const vals: []align(1) const i64 = if (split) blk: {
                            unsplit(i64, bytes, self.valid, start, scratch[0..n]);
                            break :blk scratch[0..n];
                        } else std.mem.bytesAsSlice(i64, bytes[start * 8 ..][0 .. n * 8]);
                        self.ints(vals, self.agg.reduction.?);
                        start += n;
                    }
                    return;
                }
            }
            var previous: u64 = 0;
            var count: usize = 0;
            for (0..self.valid) |i| {
                if (i % 65536 == 0) try self.agg.session.vm.checkCancelled();
                var tmp: [8]u8 = undefined;
                const src = if (split) blk: {
                    for (0..width) |j| tmp[j] = bytes[j * self.valid + i];
                    break :blk tmp[0..width];
                } else bytes[i * width ..][0..width];
                const key: u64 = switch (self.se.phys_type) {
                    1 => intKey(self.se, std.mem.readInt(i32, src[0..4], .little)),
                    4 => @bitCast(@as(f64, @as(f32, @bitCast(std.mem.readInt(u32, src[0..4], .little))))),
                    else => std.mem.readInt(u64, src[0..8], .little),
                };
                if (count != 0 and (key != previous or i == self.first_null)) {
                    try self.agg.add(previous, count);
                    count = 0;
                }
                try self.insertNull(i);
                previous = key;
                count += 1;
            }
            if (count != 0) try self.agg.add(previous, count);
        }
    };

    noinline fn consume(self: *NumericScan, page: *const DataPage, n: usize, se: SchemaElem, dict: *const DictStorage, encoding: i32) KError!void {
        if (n == 0) return;
        try self.session.vm.checkCancelled();
        var cursor = Page{ .agg = self, .se = se, .valid = page.non_null, .first_null = std.math.maxInt(usize), .nulls = n - page.non_null };
        if (self.reduction == null and cursor.nulls != 0) {
            cursor.first_null = 0;
            while (cursor.first_null < cursor.valid and page.valid(cursor.first_null)) cursor.first_null += 1;
        }
        if (self.sum_i32) self.count += @intCast(cursor.valid);
        if (cursor.valid != 0) switch (encoding) {
            0, 9 => try cursor.plain(page.values, encoding == 9),
            2, 8 => try self.dictionary(&cursor, page.values, dict),
            5 => {
                if (self.floating) return error.Parse;
                var pos: usize = 0;
                _ = try decodeDeltaTo(self.session.allocator, page.values, &pos, null, &cursor);
            },
            else => return error.Unsupported,
        };
        try cursor.insertNull(cursor.valid);
    }

    noinline fn dictKey(size: usize, dict: *const DictStorage, se: SchemaElem, id: u32) KError!u64 {
        if (id >= size) return error.Index;
        return switch (dict.*) {
            .i32s => |s| intKey(se, s[id]),
            .i64s => |s| @bitCast(s[id]),
            .f32s => |s| @bitCast(@as(f64, s[id])),
            .f64s => |s| @bitCast(s[id]),
            else => return error.Parse,
        };
    }

    noinline fn group(self: *NumericScan, ids: []u32, dict: *const DictStorage, se: SchemaElem, id: u32) KError!usize {
        if (id >= ids.len) return error.Index;
        if (ids[id] == std.math.maxInt(u32)) ids[id] = @intCast(try self.slot(try dictKey(ids.len, dict, se, id)));
        return ids[id];
    }

    noinline fn dictionary(self: *NumericScan, cursor: *Page, bytes: []const u8, dict: *const DictStorage) KError!void {
        const scalar = self.reduction != null;
        if (bytes.len == 0 or bytes[0] > 32) return error.Parse;
        const width: u6 = @intCast(bytes[0]);
        const size = switch (dict.*) {
            inline .i32s, .i64s, .f32s, .f64s => |s| s.len,
            else => return error.Parse,
        };
        // For small dictionaries, reduce each observed key once per page.
        // Keep float sums in stream order to avoid reordering cancellation.
        const histogram = scalar and !(self.floating and (self.reduction.? == .sum or self.reduction.? == .stats)) and size <= @min(65536, cursor.valid / 2);
        const ids: ?[]u32 = if (!scalar or histogram) try self.session.allocator.alloc(u32, size) else null;
        defer if (ids) |slots| self.session.allocator.free(slots);
        if (ids) |slots| @memset(slots, if (histogram) 0 else std.math.maxInt(u32));

        var pos: usize = 1;
        var done: usize = 0;
        var buf: [1024]u32 = undefined;
        while (done < cursor.valid) {
            const run = try HybridRun.next(bytes, &pos, width);
            const take = @min(run.count, cursor.valid - done);
            try cursor.insertNull(done);
            try self.session.vm.checkCancelled();
            if (run.literals.len == 0 and self.column_sum == null) {
                if (histogram) {
                    if (run.value >= size) return error.Index;
                    ids.?[run.value] += @intCast(take);
                } else if (scalar) {
                    const op = self.reduction.?;
                    self.reduce(op, try dictKey(size, dict, cursor.se, run.value), take);
                } else {
                    const index = try self.group(ids.?, dict, cursor.se, run.value);
                    self.groups.values()[index] += @intCast(take);
                }
            } else {
                var off: usize = 0;
                while (off < take) : (off += buf.len) {
                    try self.session.vm.checkCancelled();
                    const batch = buf[0..@min(take - off, buf.len)];
                    if (run.literals.len == 0) @memset(batch, run.value) else unpackIds(run.literals[off / 8 * width ..], width, batch);
                    // Immediate +/ must see the same lanes and tail as the
                    // projected column, even for long repetitions.
                    if (self.column_sum) |sum| {
                        switch (dict.*) {
                            .f32s => |items| try sum.single.gather(self, items, batch),
                            .f64s => |items| try sum.double.gather(self, items, batch),
                            else => return error.Parse,
                        }
                        continue;
                    }
                    if (histogram) {
                        for (batch) |id| {
                            if (id >= size) return error.Index;
                            ids.?[id] += 1;
                        }
                        continue;
                    }
                    if (scalar) {
                        const op = self.reduction.?;
                        for (batch) |id| self.reduce(op, try dictKey(size, dict, cursor.se, id), 1);
                    } else {
                        const slots = ids.?;
                        // Split only the batch containing the first null. The
                        // missing key must follow all earlier first occurrences.
                        var at: usize = 0;
                        while (at < batch.len) {
                            try cursor.insertNull(done + off + at);
                            const end = @min(batch.len, cursor.first_null - (done + off));
                            for (batch[at..end]) |id| {
                                const index = try self.group(slots, dict, cursor.se, id);
                                self.groups.values()[index] += 1;
                            }
                            at = end;
                        }
                    }
                }
            }
            done += take;
        }
        if (histogram) {
            for (ids.?, 0..) |n, id| if (n != 0) self.reduce(self.reduction.?, try dictKey(size, dict, cursor.se, @intCast(id)), n);
        }
    }

    noinline fn floatResult(self: *NumericScan, is_f32: bool, sum: f64, rows: usize) KError!Value {
        const heap = &self.session.heap;
        const missing = self.count != rows;
        const stats = self.fields orelse return if (is_f32) Value.float32(if (missing) std.math.nan(f32) else @floatCast(sum)) else Value.float(if (missing) std.math.nan(f64) else sum);
        const empty = stats.selected and self.count == 0;
        const all = [_]f64{
            if (!stats.selected and missing) std.math.nan(f64) else sum,
            if (!stats.selected and missing) std.math.nan(f64) else self.fmin,
            if (!stats.selected and missing) std.math.nan(f64) else self.fmax,
            if (stats.selected) @floatFromInt(self.count) else @floatFromInt(rows),
        };
        const fields = stats.list;
        if (fields.mask == 8) return @import("verbs.zig").packStats(heap, fields, .{}, if (stats.selected) @intCast(self.count) else rows);
        if (fields.len == 1) {
            const x = all[fields.order];
            return if (is_f32 and !empty) Value.float32(@floatCast(x)) else Value.float(x);
        }
        const dense = try heap.allocDense(if (is_f32 and !empty) .f32 else .f64, fields.len, null);
        for (0..fields.len) |i| {
            const x = all[fields.index(i)];
            if (is_f32 and !empty) dense.payloadMut(.f32)[i] = @floatCast(x) else dense.payloadMut(.f64)[i] = x;
        }
        return Value.obj(&dense.header);
    }

    noinline fn finishCounts(self: *NumericScan, projected: DType) KError!Value {
        const heap = &self.session.heap;
        // Match the projected column's width, including INT32 null widening.
        const dt = if (projected == .i32 and self.groups.contains(@bitCast(value_mod.int_null))) DType.i64 else projected;
        const keys = try heap.allocDense(dt, self.groups.count(), null);
        defer heap.releaseHeader(&keys.header);
        const raw = self.groups.keys();
        switch (dt) {
            .i32 => for (keys.payloadMut(.i32), raw) |*k, bits| {
                k.* = @truncate(@as(i64, @bitCast(bits)));
            },
            .f32 => for (keys.payloadMut(.f32), raw) |*k, bits| {
                k.* = @floatCast(@as(f64, @bitCast(bits)));
            },
            else => @memcpy(keys.rawBytes()[heap_mod.dense_payload_offset..][0 .. 8 * raw.len], std.mem.sliceAsBytes(raw)),
        }
        // The hash groups ±0 together. Keep the first key's sign in the result.
        if (self.negative_zero) |i| {
            if (dt == .f32) keys.payloadMut(.f32)[i] = -0.0 else keys.payloadMut(.f64)[i] = -0.0;
        }
        const counts = try @import("verbs.zig").packTightInts(heap, self.groups.values());
        defer heap.release(counts);
        return Value.obj(&(try heap.allocDict(Value.obj(&keys.header), counts)).header);
    }
};

// Only the key domain is shared. Each active row group owns its decoder
// and records new keys in encounter order. Merge in file order.
const GroupSums = struct {
    totals: [4096]f64 = @splat(0),
    seen: [4096]bool = @splat(false),
    order: [4096]u16 = undefined,
    len: usize = 0,
    failure: ?KError = null,

    inline fn add(self: *GroupSums, i: usize, amount: f64) void {
        if (!self.seen[i]) {
            self.seen[i] = true;
            self.order[self.len] = @intCast(i);
            self.len += 1;
        }
        self.totals[i] += amount;
    }
};

const GroupJob = struct {
    session: *Session,
    alloc: std.mem.Allocator,
    plan: *const ParsedParquet,
    groups: []const usize,
    parts: []GroupSums,

    fn run(j: GroupJob, _: usize, r: morsel_mod.Range) void {
        for (r.start..r.end) |i| {
            const part = &j.parts[i];
            j.decode(j.groups[i], part) catch |err| {
                part.failure = err;
            };
        }
    }

    noinline fn decode(j: GroupJob, rgi: usize, part: *GroupSums) KError!void {
        try j.session.vm.checkCancelled();
        const pl = j.plan;
        const rg = pl.row_groups[rgi];
        const n: usize = @intCast(rg.num_rows);
        var heap = Heap.init(j.alloc, 0);
        defer heap.deinit();
        var k = try array_mod.initDense(&heap, .i32, n);
        defer heap.release(k);
        var v = try array_mod.initDense(&heap, .f64, n);
        defer heap.release(v);
        var retry = false;
        for (pl.selected_cols, 0..) |fc, i| {
            try decodeChunkFromInput(j.alloc, null, null, pl, fc, rgi, if (i == 0) &k else &v, 0, &retry);
            if (retry) return error.Unsupported;
        }
        const keys = array_mod.contiguousSlice(.i32, k.asObj()).?;
        const vals = array_mod.contiguousSlice(.f64, v.asObj()).?;
        for (keys, vals) |key, amount| {
            if (key < 0 or key >= part.totals.len) return error.Unsupported;
            part.add(@intCast(key), amount);
        }
    }
};

noinline fn scanGroupedSum(session: *Session, plans: []const ParsedParquet, rows: usize) KError!?Value {
    const alloc = session.allocator;
    var largest: usize = 0;
    var count: usize = 0;
    for (plans) |pl| {
        const a = pl.selected_cols[0];
        const b = pl.selected_cols[1];
        const key = pl.leaf_cols[a];
        const val = pl.leaf_cols[b];
        if (key.phys_type != 1 or key.is_decimal or key.is_date or val.phys_type != 5 or val.is_decimal or
            key.repetition > 1 or val.repetition > 1) return null;
        for (pl.surviving_rgs) |rgi| {
            const rg = pl.row_groups[rgi];
            const cm = rg.columns[a];
            if (cm.num_values != rg.num_rows or rg.columns[b].num_values != rg.num_rows or
                cm.phys_type != 1 or rg.columns[b].phys_type != 5 or cm.null_count > 0) return null;
            largest = @max(largest, @as(usize, @intCast(rg.num_rows)));
            count += 1;
        }
    }
    if (count < 2) return null;
    const available = accounting.AccountingAllocator.remaining(alloc);
    const capacity = @max(1, available / (largest * 24 + (8 << 20)));
    const workers = if (session.pool != null and rows >= kernels.parallel_min_len) @min(capacity, session.pool.?.workerCount(), count, 8) else 1;
    // Keep the existing faster column-parallel reader for short files.
    if (workers > 1 and count < 4 and rows * 12 < available / 2) return null;
    const parts = try alloc.alloc(GroupSums, workers + 1);
    defer alloc.free(parts);
    const result = &parts[workers];
    result.* = .{};
    for (plans) |*pl| {
        var groups = pl.surviving_rgs;
        while (groups.len > 0) {
            const n = @min(groups.len, workers);
            const job = GroupJob{ .session = session, .alloc = if (workers == 1) alloc else accounting.AccountingAllocator.workerAllocator(alloc), .plan = pl, .groups = groups[0..n], .parts = parts[0..n] };
            if (workers == 1) {
                job.decode(groups[0], result) catch |err| if (err == error.Unsupported) return null else return err;
            } else {
                @memset(parts[0..n], .{});
                _ = session.pool.?.run(n, 1, n, job, GroupJob.run);
                for (parts[0..n]) |*part| {
                    if (part.failure) |err| return if (err == error.Unsupported) null else err;
                    for (part.order[0..part.len]) |i| result.add(i, part.totals[i]);
                }
            }
            groups = groups[n..];
        }
    }
    // Tiny domains use a different four-lane summation in groupNumeric.
    if (result.len <= 64) return null;
    const heap = &session.heap;
    const keys = try heap.allocDense(.i32, result.len, null);
    defer heap.releaseHeader(&keys.header);
    const values = try heap.allocDense(.f64, result.len, null);
    defer heap.releaseHeader(&values.header);
    for (result.order[0..result.len], keys.payloadMut(.i32), values.payloadMut(.f64)) |i, *key, *v| {
        key.* = i;
        v.* = result.totals[i];
    }
    return Value.obj(&(try heap.allocDict(Value.obj(&keys.header), Value.obj(&values.header))).header);
}

fn canPair(plans: []const ParsedParquet) bool {
    for (plans) |pl| {
        if (pl.selected_cols[0] == pl.selected_cols[1]) return false;
        for (pl.selected_cols) |fc| {
            const se = pl.leaf_cols[fc];
            if (se.phys_type != 5 or se.is_decimal or se.repetition > 1) return false;
        }
    }
    return true;
}

const DoubleWindow = struct {
    dict: DictStorage = .none,
    data: Value = Value.nil(),
    rest: []const f64 = &.{},

    noinline fn deinit(self: *DoubleWindow, session: *Session) void {
        self.dict.deinit(session.allocator);
        session.heap.release(self.data);
    }

    noinline fn output(self: *DoubleWindow, heap: *Heap, n: usize) KError!*Value {
        if (self.data.isNil() or array_mod.arrayLen(self.data.asObj()) < n) {
            heap.release(self.data);
            self.data = Value.nil();
            self.data = try array_mod.initDense(heap, .f64, n);
        }
        const dense: *DenseHeader = @fieldParentPtr("header", self.data.asObj());
        self.rest = dense.payloadConst(.f64)[0..n];
        return &self.data;
    }
};

// Match Kiwi's serial maskedSum, including its sparse-word and tail order.
const PairSum = struct {
    limit: f64,
    state: kernels.MaskedSumState(f64) = .{},
    x: [64]f64 = undefined,
    y: [64]f64 = undefined,
    used: usize = 0,

    noinline fn word(self: *PairSum, x: []const f64, y: []const f64) void {
        self.state.word(y, kernels.simdCompareScalarWord(f64, .more, x, self.limit));
    }

    noinline fn push(self: *PairSum, x: []const f64, y: []const f64) void {
        var i: usize = 0;
        while (i < x.len) {
            if (self.used == 0 and x.len - i >= 64) {
                self.word(x[i..][0..64], y[i..][0..64]);
                i += 64;
            } else {
                const take: usize = @min(64 - self.used, x.len - i);
                @memcpy(self.x[self.used..][0..take], x[i..][0..take]);
                @memcpy(self.y[self.used..][0..take], y[i..][0..take]);
                self.used += take;
                i += take;
                if (self.used == 64) {
                    self.word(&self.x, &self.y);
                    self.used = 0;
                }
            }
        }
    }
};

const can_gather = builtin.os.tag != .freestanding and builtin.mode != .small;

const GatherReq = struct { row: u64, dst: u32 };

const GatherCursor = struct {
    reqs: []const GatherReq,
    cur: usize = 0,
    dt: DType,
    worker_mode: bool = false,
    page_buf: Value = Value.nil(),
    out_col: *Value,

    noinline fn deinit(self: *GatherCursor, heap: *Heap) void {
        heap.release(self.page_buf);
    }

    noinline fn pageOut(self: *GatherCursor, heap: *Heap, n: usize) KError!*Value {
        @branchHint(.cold);
        const cur_dt = if (!self.page_buf.isNil()) self.page_buf.asObj().dtype else self.dt;
        if (self.page_buf.isNil() or array_mod.arrayLen(self.page_buf.asObj()) < n) {
            heap.release(self.page_buf);
            self.page_buf = Value.nil();
            self.page_buf = try array_mod.initDense(heap, cur_dt, n);
        } else if (cur_dt == .bit) {
            @memset(@as(*DenseHeader, @fieldParentPtr("header", self.page_buf.asObj())).payloadMut(.bit), 0);
        }
        return &self.page_buf;
    }

    noinline fn scatterPage(self: *GatherCursor, heap: *Heap, page_base: usize, nv: usize) KError!void {
        @branchHint(.cold);
        const src_d: *DenseHeader = @fieldParentPtr("header", self.page_buf.asObj());
        if (src_d.header.dtype == .i64 and self.out_col.asObj().dtype == .i32) {
            if (self.worker_mode) return error.Unsupported;
            const old_d: *DenseHeader = @fieldParentPtr("header", self.out_col.asObj());
            const widened = try array_mod.initDense(heap, .i64, old_d.len);
            const wdst = @as(*DenseHeader, @fieldParentPtr("header", widened.asObj())).payloadMut(.i64);
            for (old_d.payloadConst(.i32), 0..) |v, k| wdst[k] = v;
            heap.release(self.out_col.*);
            self.out_col.* = widened;
        }
        const dst_d: *DenseHeader = @fieldParentPtr("header", self.out_col.asObj());
        const dt = dst_d.header.dtype;
        const page_end: u64 = @intCast(page_base + nv);
        if (dt == .bit) {
            const sw = src_d.payloadConst(.bit);
            const dw = dst_d.payloadMut(.bit);
            while (self.cur < self.reqs.len and self.reqs[self.cur].row < page_end) : (self.cur += 1) {
                const li: usize = @intCast(self.reqs[self.cur].row - page_base);
                const di: usize = self.reqs[self.cur].dst;
                if (((sw[li >> 6] >> @intCast(li & 63)) & 1) != 0) {
                    dw[di >> 6] |= (@as(u64, 1) << @intCast(di & 63));
                }
            }
            return;
        }
        const eb = dt.elemBytes();
        const sraw = src_d.rawBytes() + heap_mod.dense_payload_offset;
        const draw = dst_d.rawBytes() + heap_mod.dense_payload_offset;
        while (self.cur < self.reqs.len and self.reqs[self.cur].row < page_end) : (self.cur += 1) {
            const li: usize = @intCast(self.reqs[self.cur].row - page_base);
            const di: usize = self.reqs[self.cur].dst;
            @memcpy(draw[di * eb ..][0..eb], sraw[li * eb ..][0..eb]);
        }
    }
};

const StrGather = struct {
    reqs: []const GatherReq,
    cur: usize = 0,
    row_offset: usize = 0,
    slots: [][]u8,

    noinline fn record(self: *StrGather, alloc: std.mem.Allocator, row: u64, s: []const u8) KError!void {
        @branchHint(.cold);
        while (self.cur < self.reqs.len and self.reqs[self.cur].row == row) : (self.cur += 1) {
            if (s.len > 0) self.slots[self.reqs[self.cur].dst] = try alloc.dupe(u8, s);
        }
    }

    noinline fn lookupRaw(se: SchemaElem, dn: usize, raw: []const u8, di: usize) KError![]const u8 {
        if (di >= dn) return error.Index;
        if (se.phys_type == 7 and se.type_length > 0) {
            const flen: usize = @intCast(se.type_length);
            if (dn * flen > raw.len) return error.Parse;
            return raw[di * flen .. (di + 1) * flen];
        }
        if (se.phys_type != 6) return error.Unsupported;
        var p: usize = 0;
        for (0..di + 1) |i| {
            if (p + 4 > raw.len) return error.Parse;
            const slen: usize = std.mem.readInt(u32, raw[p..][0..4], .little);
            p += 4;
            if (p + slen > raw.len) return error.Parse;
            if (i == di) return raw[p .. p + slen];
            p += slen;
        }
        unreachable;
    }

    noinline fn consumeDict(self: *StrGather, alloc: std.mem.Allocator, page: *const DataPage, nv: usize, page_base: usize, idxs: []const u32, se: SchemaElem, dn: usize, dict_raw: []const u8, dict_slices: []const []const u8) KError!void {
        @branchHint(.cold);
        const page_end: u64 = page_base + nv;
        if (page.non_null == nv) {
            while (self.cur < self.reqs.len and self.reqs[self.cur].row < page_end) : (self.cur += 1) {
                const di = idxs[@intCast(self.reqs[self.cur].row - page_base)];
                const s = if (dict_slices.len != 0) blk: {
                    if (di >= dict_slices.len) return error.Index;
                    break :blk dict_slices[di];
                } else try lookupRaw(se, dn, dict_raw, di);
                if (s.len > 0) self.slots[self.reqs[self.cur].dst] = try alloc.dupe(u8, s);
            }
            return;
        }
        var ni: usize = 0;
        for (0..nv) |i| {
            if (self.cur >= self.reqs.len or self.reqs[self.cur].row >= page_end) break;
            var s: []const u8 = "";
            if (page.valid(i)) {
                const di = idxs[ni];
                ni += 1;
                if (self.reqs[self.cur].row == page_base + i) {
                    s = if (dict_slices.len != 0) blk: {
                        if (di >= dict_slices.len) return error.Index;
                        break :blk dict_slices[di];
                    } else try lookupRaw(se, dn, dict_raw, di);
                } else if (di >= dn) return error.Index;
            }
            if (self.reqs[self.cur].row == page_base + i) try self.record(alloc, page_base + i, s);
        }
    }

    noinline fn consumePlain(self: *StrGather, alloc: std.mem.Allocator, page: *const DataPage, nv: usize, page_base: usize, se: SchemaElem, val_bytes: []const u8) KError!void {
        @branchHint(.cold);
        const flen: usize = if (se.phys_type == 7 and se.type_length > 0) @intCast(se.type_length) else 0;
        if (se.phys_type != 6 and flen == 0) return error.Unsupported;
        if (flen != 0 and page.non_null * flen > val_bytes.len) return error.Parse;
        const page_end: u64 = page_base + nv;
        var p: usize = 0;
        for (0..nv) |i| {
            if (self.cur >= self.reqs.len or self.reqs[self.cur].row >= page_end) break;
            var s: []const u8 = "";
            if (page.valid(i)) {
                if (flen != 0) {
                    s = val_bytes[p .. p + flen];
                    p += flen;
                } else {
                    if (p + 4 > val_bytes.len) return error.Parse;
                    const slen: usize = std.mem.readInt(u32, val_bytes[p..][0..4], .little);
                    p += 4;
                    if (p + slen > val_bytes.len) return error.Parse;
                    s = val_bytes[p .. p + slen];
                    p += slen;
                }
            }
            if (self.reqs[self.cur].row == page_base + i) try self.record(alloc, page_base + i, s);
        }
    }
};

const ChunkTarget = union(enum) { window: *DoubleWindow, column: *Value, numeric: *NumericScan, gather: *GatherCursor };

noinline fn decodeColumnChunk(
    alloc: std.mem.Allocator,
    heap: ?*Heap,
    symbols: ?*SymbolTable,
    pages: *ChunkPages,
    se: SchemaElem,
    cm: ColMeta,
    target: ChunkTarget,
    row_offset: usize,
    needs_main_retry: ?*bool,
) KError!void {
    var dict = DictStorage{ .none = {} };
    if (target == .window) dict = target.window.dict;
    defer if (target == .window) {
        target.window.dict = dict;
    } else dict.deinit(alloc);

    const target_values: usize = @intCast(cm.num_values);
    var values_done: usize = 0;
    const is_optional = se.repetition == 1;

    while (values_done < target_values) {
        if (target == .window and values_done > 0) return;
        if (comptime can_gather) if (target == .gather and (target.gather.cur >= target.gather.reqs.len or target.gather.reqs[target.gather.cur].row >= row_offset + target_values)) return;
        if (target == .numeric) try target.numeric.session.vm.checkCancelled();
        const win_cap = if (can_gather and target == .gather) @as(usize, 16 * 1024) else ChunkPages.window;
        const ph = try pages.headerMax(alloc, win_cap);
        if (ph.compressed_size < 0 or ph.uncompressed_size < 0 or ph.num_values < 0) return error.Parse;
        const comp_sz: usize = @intCast(ph.compressed_size);
        const uncomp_sz: usize = @intCast(ph.uncompressed_size);

        if (ph.page_type == 1) {
            try pages.skip(comp_sz);
            continue;
        }
        if (ph.page_type != 2) {
            if (ph.page_type != 0 and ph.page_type != 3) return error.Unsupported;
            const nv_chk: usize = @intCast(ph.num_values);
            if (nv_chk > target_values - values_done) return error.Parse;
            if (comptime can_gather) if (target == .gather and target.gather.reqs[target.gather.cur].row >= row_offset + values_done + nv_chk) {
                try pages.skip(comp_sz);
                values_done += nv_chk;
                continue;
            };
        }
        try pages.ensureMax(alloc, comp_sz, win_cap);
        const raw_page = pages.bytes[0..comp_sz];
        pages.bytes = pages.bytes[comp_sz..];

        if (ph.page_type == 2) { // DICTIONARY_PAGE
            const dn: usize = @intCast(ph.num_values);
            const want_sym = (target == .column and target.column.asObj().dtype == .sym) or (can_gather and target == .gather and target.gather.dt == .sym);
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

        const nv: usize = @intCast(ph.num_values);
        const page = try DataPage.read(alloc, raw_page, ph, cm.codec, is_optional, target == .numeric and target.numeric.reduction != null);
        defer page.deinit(alloc);
        const val_bytes = page.values;
        const non_null = page.non_null;

        if (target == .numeric) {
            try target.numeric.consume(&page, nv, se, &dict, ph.encoding);
            values_done += nv;
            continue;
        }
        const total_rows_out = if (target == .window)
            try target.window.output(heap.?, nv)
        else if (can_gather and target == .gather)
            try target.gather.pageOut(heap.?, nv)
        else
            target.column;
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
        const base_r = if (target == .gather or target == .window) 0 else row_offset + values_done;

        // Decode page values by encoding
        if (ph.encoding == 2 or ph.encoding == 8) { // PLAIN_DICTIONARY / RLE_DICTIONARY
            // Right-align u32 indices in this page's output. Each row
            // consumes zero or one index, so after each store the remaining
            // rows always have enough space for every unread index.
            const words_per_row: usize = switch (dst_dense.header.dtype) {
                .i64, .f64 => 2,
                .i32, .f32, .sym => 1,
                else => 0,
            };
            const idxs = if (words_per_row != 0) blk: {
                dst_dense.prepareHostWrite();
                const words: [*]u32 = @ptrCast(@alignCast(dst_dense.rawBytes() + heap_mod.dense_payload_offset));
                const end = (base_r + nv) * words_per_row;
                break :blk words[end - non_null .. end];
            } else try alloc.alloc(u32, non_null);
            defer if (words_per_row == 0) alloc.free(idxs);
            if (non_null > 0) {
                if (val_bytes.len < 1) return error.Parse;
                if (val_bytes[0] > 32) return error.Parse;
                const bw: u6 = @intCast(val_bytes[0]);
                try @call(.never_inline, decodeRleBitPacked, .{ val_bytes[1..], bw, idxs });
            }
            if (non_null == nv) {
                try @call(.never_inline, writeDictPageAllValid, .{ dst_dense, se, &dict, base_r, idxs });
            } else {
                var ni: usize = 0;
                for (0..nv) |i| {
                    const r_idx = base_r + i;
                    const valid = page.valid(i);
                    const di = if (valid) blk: {
                        const x = idxs[ni];
                        ni += 1;
                        break :blk x;
                    } else 0;
                    try writeDictValue(heap, dst_dense, se, &dict, r_idx, valid, di);
                }
            }
        } else if (ph.encoding == 0) { // PLAIN
            try @call(.never_inline, decodePlainPage, .{ heap, symbols, dst_dense, se, &page, base_r, nv });
        } else if (ph.encoding == 3 and se.phys_type == 0) { // RLE booleans
            @branchHint(.cold);
            const bits = try alloc.alloc(u32, non_null);
            defer alloc.free(bits);
            if (non_null > 0) {
                // Only levels lose their length prefix in DataPageV2.
                // Boolean RLE values carry it in both page versions.
                if (val_bytes.len < 4 or std.mem.readInt(u32, val_bytes[0..4], .little) != val_bytes.len - 4) return error.Parse;
                try @call(.never_inline, decodeRleBitPacked, .{ val_bytes[4..], 1, bits });
            }
            const bdst = dst_dense.payloadMut(.bit);
            var ni: usize = 0;
            for (0..nv) |i| {
                if (page.valid(i)) {
                    if (bits[ni] != 0) {
                        const r_idx = base_r + i;
                        bdst[r_idx >> 6] |= (@as(u64, 1) << @intCast(r_idx & 63));
                    }
                    ni += 1;
                }
            }
        } else if (ph.encoding == 5) { // DELTA_BINARY_PACKED (INT32 / INT64)
            var p: usize = 0;
            if (dst_dense.header.dtype == .i64 and se.phys_type == 2) {
                const out = dst_dense.payloadMut(.i64)[base_r..][0..nv];
                _ = try decodeDelta(alloc, val_bytes, &p, out[0..non_null]);
                if (non_null != nv) {
                    // Expand backwards so unread packed values stay intact.
                    var i = nv;
                    var j = non_null;
                    while (i != 0) {
                        i -= 1;
                        if (page.valid(i)) {
                            j -= 1;
                            out[i] = out[j];
                        } else out[i] = value_mod.int_null;
                    }
                }
            } else {
                const vals = try decodeDeltaBinaryPacked(alloc, val_bytes, &p);
                defer alloc.free(vals);
                var ni: usize = 0;
                for (0..nv) |i| {
                    const r_idx = base_r + i;
                    if (page.valid(i)) {
                        if (ni >= vals.len) return error.Parse;
                        const v = decodePhysicalInt(se, vals[ni]);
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
            }
        } else if ((ph.encoding == 6 or ph.encoding == 7) and se.phys_type == 6) { // DELTA_LENGTH_BYTE_ARRAY / DELTA_BYTE_ARRAY (`.sym` only)
            if (dst_dense.header.dtype != .sym) return error.Internal;
            try decodeDeltaBytePage(alloc, ph.encoding, val_bytes, &page, nv, null, 0, symbols, dst_dense.payloadMut(.sym), base_r, se.null_sym);
        } else if (ph.encoding == 9 and (se.phys_type == 1 or se.phys_type == 2 or se.phys_type == 4 or se.phys_type == 5)) { // BYTE_STREAM_SPLIT
            @branchHint(.cold);
            const width: usize = if (se.phys_type == 1 or se.phys_type == 4) 4 else 8;
            if (non_null > val_bytes.len / width) return error.Parse;
            if (se.phys_type == 4 or se.phys_type == 5) {
                if (se.phys_type == 4) projectSplit(f32, val_bytes, &page, dst_dense.payloadMut(.f32)[base_r..][0..nv]) else projectSplit(f64, val_bytes, &page, dst_dense.payloadMut(.f64)[base_r..][0..nv]);
            } else {
                var ni: usize = 0;
                for (0..nv) |i| {
                    const r_idx = base_r + i;
                    if (page.valid(i)) {
                        var raw8: [8]u8 = @splat(0);
                        for (0..width) |b| raw8[b] = val_bytes[b * non_null + ni];
                        switch (se.phys_type) {
                            1 => {
                                const iv: i64 = std.mem.readInt(i32, raw8[0..4], .little);
                                const v = if (se.is_date) iv - arrow_mod.unix_to_k2000_days else iv;
                                if (dst_dense.header.dtype == .i32) dst_dense.payloadMut(.i32)[r_idx] = @intCast(v) else dst_dense.payloadMut(.i64)[r_idx] = v;
                            },
                            2 => dst_dense.payloadMut(.i64)[r_idx] = std.mem.readInt(i64, &raw8, .little),
                            else => unreachable,
                        }
                        ni += 1;
                    } else {
                        writeNullCell(heap, dst_dense, r_idx);
                    }
                }
            }
        } else {
            return error.Unsupported;
        }
        if (comptime can_gather) if (target == .gather) try target.gather.scatterPage(heap.?, row_offset + values_done, nv);
        values_done += nv;
    }
    if ((!can_gather or target != .gather) and values_done != target_values) return error.Parse;
}

noinline fn decodeDeltaBytePage(
    alloc: std.mem.Allocator,
    encoding: i32,
    val_bytes: []const u8,
    page: *const DataPage,
    nv: usize,
    out_buf_opt: ?*StrChunkBuf,
    values_done: usize,
    symbols_opt: ?*SymbolTable,
    sdst_opt: ?[]u32,
    base_r: usize,
    null_sym: u32,
) KError!void {
    @branchHint(.cold);
    var p: usize = 0;
    const pref_lens: []i64 = if (encoding == 7) try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p }) else &.{};
    defer if (encoding == 7) alloc.free(pref_lens);
    const suff_lens = try @call(.never_inline, decodeDeltaBinaryPacked, .{ alloc, val_bytes, &p });
    defer alloc.free(suff_lens);
    var prev_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer prev_buf.deinit(alloc);
    var ni: usize = 0;
    for (0..nv) |i| {
        if (page.valid(i)) {
            if (ni >= suff_lens.len or suff_lens[ni] < 0) return error.Parse;
            const slen: usize = @intCast(suff_lens[ni]);
            if (p + slen > val_bytes.len) return error.Parse;
            const slice: []const u8 = if (encoding == 7) blk: {
                if (ni >= pref_lens.len or pref_lens[ni] < 0) return error.Parse;
                const plen: usize = @intCast(pref_lens[ni]);
                if (plen > prev_buf.items.len) return error.Parse;
                prev_buf.shrinkRetainingCapacity(plen);
                try render_mod.putBytes(&prev_buf, alloc, val_bytes[p .. p + slen]);
                break :blk prev_buf.items;
            } else val_bytes[p .. p + slen];
            p += slen;
            ni += 1;
            if (out_buf_opt) |out_buf| {
                try render_mod.putBytes(&out_buf.bytes, alloc, slice);
            } else {
                sdst_opt.?[base_r + i] = try (symbols_opt orelse return error.Internal).intern(slice);
            }
        } else if (sdst_opt) |sdst| {
            sdst[base_r + i] = null_sym;
        }
        if (out_buf_opt) |out_buf| {
            if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
            out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
        }
    }
}

noinline fn writeNullCell(_: ?*Heap, dst: *DenseHeader, r_idx: usize) void {
    switch (dst.header.dtype) {
        .i64 => dst.payloadMut(.i64)[r_idx] = value_mod.int_null,
        .f16 => dst.payloadMut(.f16)[r_idx] = std.math.nan(f16),
        .f32 => dst.payloadMut(.f32)[r_idx] = std.math.nan(f32),
        .f64 => dst.payloadMut(.f64)[r_idx] = std.math.nan(f64),
        .sym => dst.payloadMut(.sym)[r_idx] = 0,
        else => {},
    }
}

noinline fn writeDictPageAllValid(
    dst: *DenseHeader,
    se: SchemaElem,
    dict: *const DictStorage,
    base_r: usize,
    idxs: []const u32,
) KError!void {
    switch (dict.*) {
        .i64s, .f64s => {
            if (dict.* == .i64s and dst.header.dtype == .f64) {
                for (idxs, 0..) |di, i| try writeDictValue(null, dst, se, dict, base_r + i, true, di);
            } else {
                const src_u64: []const u64 = if (dict.* == .i64s) @ptrCast(dict.i64s) else @ptrCast(dict.f64s);
                const dst_u64: []u64 = @as([*]u64, @ptrCast(@alignCast(dst.rawBytes() + heap_mod.dense_payload_offset)))[base_r .. base_r + idxs.len];
                for (idxs, 0..) |di, i| {
                    if (di >= src_u64.len) return error.Index;
                    dst_u64[i] = src_u64[di];
                }
            }
        },
        .f32s, .syms, .i32s => {
            if (dict.* == .i32s and (dst.header.dtype != .i32 or se.is_date)) {
                for (idxs, 0..) |di, i| try writeDictValue(null, dst, se, dict, base_r + i, true, di);
            } else {
                const src_u32: []const u32 = switch (dict.*) {
                    .f32s => |s| @ptrCast(s),
                    .syms => |s| s,
                    .i32s => |s| @ptrCast(s),
                    else => unreachable,
                };
                const dst_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(dst.rawBytes() + heap_mod.dense_payload_offset)))[base_r .. base_r + idxs.len];
                for (idxs, 0..) |di, i| {
                    if (di >= src_u32.len) return error.Index;
                    dst_u32[i] = src_u32[di];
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
        .none => return error.Parse,
    }
}

noinline fn writeDictValue(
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

noinline fn decodePlainPage(
    heap: ?*Heap,
    symbols: ?*SymbolTable,
    dst: *DenseHeader,
    se: SchemaElem,
    page: *const DataPage,
    base_r: usize,
    nv: usize,
) KError!void {
    const raw = page.values;
    const non_null = page.non_null;
    // Fast bulk @memcpy path on little-endian when page has zero nulls
    if (non_null == nv and comptime builtin.cpu.arch.endian() == .little) {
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
                if (page.valid(i)) {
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
                if (page.valid(i)) {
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
                if (page.valid(i)) {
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
                if (page.valid(i)) {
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
                if (page.valid(i)) {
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
                if (page.valid(i)) {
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
                if (page.valid(i)) {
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
                    if (page.valid(i)) {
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
                        if (page.valid(i)) {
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
                        if (page.valid(i)) {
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

    noinline fn pages(self: ParquetInput, cm: ColMeta, scratch: *[]u8) KError!ChunkPages {
        const offset = if (cm.has_dict_offset and cm.dict_page_offset > 0 and cm.dict_page_offset < cm.data_page_offset)
            cm.dict_page_offset
        else
            cm.data_page_offset;
        const start = std.math.cast(usize, offset) orelse return error.Parse;
        const size = switch (self) {
            .mem => |bytes| bytes.len,
            .file => |fi| fi.size,
        };
        if (start >= size) return error.Parse;
        const len = if (cm.total_compressed_size > 0)
            @min(std.math.cast(usize, cm.total_compressed_size) orelse return error.Parse, size - start)
        else
            size - start;
        if (self == .mem) return .{ .bytes = self.mem[start..][0..len] };
        return .{ .fd = self.file.fd, .offset = start, .remaining = len, .scratch = scratch };
    }
};

// The current page is borrowed until the next header. Keep unread bytes
// across refills. Only an individual oversized page needs a larger window.
const ChunkPages = struct {
    bytes: []const u8 = &.{},
    fd: c_int = 0,
    offset: usize = 0,
    remaining: usize = 0,
    scratch: ?*[]u8 = null,

    // Enough for a typical 1 MiB page plus levels and the next header.
    const window = 1152 * 1024;

    noinline fn ensure(self: *ChunkPages, alloc: std.mem.Allocator, need: usize) KError!void {
        return self.ensureMax(alloc, need, window);
    }

    noinline fn ensureMax(self: *ChunkPages, alloc: std.mem.Allocator, need: usize, win_cap: usize) KError!void {
        if (need <= self.bytes.len) return;
        const available = self.bytes.len + self.remaining;
        if (need > available) return error.Parse;
        const buf = self.scratch orelse return error.Parse;
        const capacity = @min(available, @max(need, win_cap));
        const keep = self.bytes.len;
        if (buf.len < capacity) {
            // Re-read the prefix on growth to avoid holding two windows.
            alloc.free(buf.*);
            buf.* = &.{};
            buf.* = try alloc.alloc(u8, capacity);
            self.offset -= keep;
            self.remaining += keep;
            self.bytes = &.{};
        } else @memmove(buf.*[0..keep], self.bytes);
        const dst = buf.*[self.bytes.len..capacity];
        try preadAll(self.fd, dst, self.offset);
        self.offset += dst.len;
        self.remaining -= dst.len;
        self.bytes = buf.*[0..capacity];
    }

    noinline fn skip(self: *ChunkPages, count: usize) KError!void {
        if (count <= self.bytes.len) {
            self.bytes = self.bytes[count..];
            return;
        }
        const delta = count - self.bytes.len;
        if (delta > self.remaining) return error.Parse;
        self.bytes = &.{};
        self.offset += delta;
        self.remaining -= delta;
    }

    noinline fn header(self: *ChunkPages, alloc: std.mem.Allocator) KError!PageHdr {
        return self.headerMax(alloc, window);
    }

    noinline fn headerMax(self: *ChunkPages, alloc: std.mem.Allocator, win_cap: usize) KError!PageHdr {
        try self.ensureMax(alloc, 1, win_cap);
        while (true) {
            var reader = ThriftReader{ .buf = self.bytes };
            const ph = @call(.never_inline, parsePageHeader, .{&reader}) catch |err| {
                if (err != error.Parse or reader.pos != self.bytes.len or self.remaining == 0) return err;
                // Thrift headers are variable length and may straddle a window.
                try self.ensureMax(alloc, self.bytes.len + @min(@max(self.bytes.len, 64), self.remaining), win_cap);
                continue;
            };
            self.bytes = self.bytes[reader.pos..];
            return ph;
        }
    }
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

const TextScan = struct {
    session: *Session,
    target: union(enum) {
        contains: struct { literal: []const u8, bits: []u64 },
        lengths: []i32,
    },
    base: usize = 0,
    total: usize = 0,
    head: u64 = 0,
    failure: ?KError = null,

    const max_batch = 8;

    const Task = struct {
        plan: *const ParsedParquet,
        rgi: usize,
    };

    const Job = struct {
        alloc: std.mem.Allocator,
        tasks: []const Task,
        scans: []TextScan,

        noinline fn run(job: Job, _: usize, range: morsel_mod.Range) void {
            for (range.start..range.end) |i| {
                const pl = job.tasks[i].plan;
                const fc = pl.selected_cols[0];
                var buf = StrChunkBuf{ .scan = &job.scans[i] };
                decodeStrChunkFromInput(job.alloc, pl, fc, job.tasks[i].rgi, &buf) catch |err| {
                    job.scans[i].failure = err;
                };
            }
        }
    };

    // Each group owns the words that start in it. A leading partial word
    // stays local until all writers have joined, even for very short groups.
    fn decodePlans(self: *TextScan, alloc: std.mem.Allocator, plans: []const ParsedParquet, workers: usize) KError!void {
        var pi: usize = 0;
        var ri: usize = 0;
        var limit = workers;
        batch: while (true) {
            const saved_pi = pi;
            const saved_ri = ri;
            const saved_base = self.base;
            var tasks: [max_batch]Task = undefined;
            var scans: [max_batch]TextScan = undefined;
            var n: usize = 0;
            while (n < limit and pi < plans.len) {
                const pl = &plans[pi];
                if (ri >= pl.surviving_rgs.len) {
                    pi += 1;
                    ri = 0;
                    continue;
                }
                const rgi = pl.surviving_rgs[ri];
                ri += 1;
                tasks[n] = .{ .plan = pl, .rgi = rgi };
                scans[n] = .{ .session = self.session, .target = self.target, .base = self.base };
                self.base += @intCast(pl.row_groups[rgi].num_rows);
                n += 1;
            }
            if (n == 0) break;
            const job = Job{ .alloc = if (n == 1) alloc else accounting.AccountingAllocator.workerAllocator(alloc), .tasks = tasks[0..n], .scans = scans[0..n] };
            if (n == 1) {
                Job.run(job, 0, .{ .start = 0, .end = 1 });
            } else {
                _ = self.session.pool.?.run(n, 1, n, job, Job.run);
            }
            for (job.scans) |part| if (part.failure) |err| {
                // Allocation pressure may be transient across simultaneous
                // pages. Retry this batch serially before merging any totals.
                if (err == error.OutOfMemory and n > 1) {
                    pi = saved_pi;
                    ri = saved_ri;
                    self.base = saved_base;
                    limit = 1;
                    continue :batch;
                }
                return err;
            };
            for (job.scans) |part| {
                if (part.total > std.math.maxInt(i32) - self.total) return error.Unsupported;
                self.total += part.total;
                if (part.head != 0) self.target.contains.bits[part.base / 64] |= part.head;
            }
        }
    }

    fn length(self: *TextScan, row: usize, len: usize) KError!void {
        // Ordinary count-each widens the entire vector above this limit.
        // Fall back before truncating a length or changing its result type.
        if (len > std.math.maxInt(i32) - self.total) return error.Unsupported;
        self.total += len;
        self.target.lengths[self.base + row] = @intCast(len);
    }

    fn mark(self: *TextScan, row: usize) void {
        const idx = self.base + row;
        if (row < (0 -% self.base) % 64) {
            self.head |= @as(u64, 1) << @truncate(idx);
        } else array_mod.bitSet(self.target.contains.bits, idx, true);
    }
};

const StrChunkBuf = struct {
    scan: ?*TextScan = null,
    gather: ?*StrGather = null,

    offs: []u32 = &.{}, // length = rg_rows + 1, offs[0] == 0
    bytes: std.ArrayListUnmanaged(u8) = .empty,

    noinline fn deinit(self: *StrChunkBuf, alloc: std.mem.Allocator) void {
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
    pages: *ChunkPages,
    se: SchemaElem,
    cm: ColMeta,
    rg_rows: usize,
    out_buf: *StrChunkBuf,
) KError!void {
    const scan_opt = out_buf.scan;
    const gather_opt = if (comptime can_gather) out_buf.gather else null;
    var matches: []bool = &.{};
    defer alloc.free(matches);
    var scan_idxs: []u32 = &.{};
    defer if (scan_idxs.len != 0) alloc.free(scan_idxs);
    var dict_count: usize = 0;
    var any_dict_match = true;
    if (out_buf.offs.len == 0 and scan_opt == null and gather_opt == null) {
        // Parallel tasks own their row-group offsets. Serial scans supply a
        // window into the final column and append to the same byte buffer.
        out_buf.offs = try alloc.alloc(u32, rg_rows + 1);
        out_buf.offs[0] = 0;
    }
    var dict_owned_raw: ?[]u8 = null;
    defer if (dict_owned_raw) |b| alloc.free(b);
    var dict_raw_view: []const u8 = &.{};
    var dict_slices: [][]const u8 = &.{};
    defer if (dict_slices.len != 0) alloc.free(dict_slices);

    const target_values = rg_rows;
    var values_done: usize = 0;
    const is_optional = se.repetition == 1;

    while (values_done < target_values) {
        if (gather_opt) |g| if (g.cur >= g.reqs.len or g.reqs[g.cur].row >= g.row_offset + target_values) return;
        if (scan_opt) |scan| try scan.session.vm.checkCancelled();
        const win_cap = if (gather_opt != null) @as(usize, 16 * 1024) else ChunkPages.window;
        const ph = try pages.headerMax(alloc, win_cap);
        if (ph.compressed_size < 0 or ph.uncompressed_size < 0 or ph.num_values < 0) return error.Parse;
        const comp_sz: usize = @intCast(ph.compressed_size);
        const uncomp_sz: usize = @intCast(ph.uncompressed_size);

        if (ph.page_type == 1) {
            try pages.skip(comp_sz);
            continue;
        }
        if (ph.page_type != 2) {
            if (ph.page_type != 0 and ph.page_type != 3) return error.Unsupported;
            const nv_chk: usize = @intCast(ph.num_values);
            if (nv_chk > target_values - values_done) return error.Parse;
            if (gather_opt) |g| if (g.reqs[g.cur].row >= g.row_offset + values_done + nv_chk) {
                try pages.skip(comp_sz);
                values_done += nv_chk;
                continue;
            };
            if (scan_opt) |scan| if (scan.target == .contains and dict_count > 0 and !any_dict_match and (ph.encoding == 2 or ph.encoding == 8)) {
                try pages.skip(comp_sz);
                values_done += nv_chk;
                continue;
            };
        }
        try pages.ensureMax(alloc, comp_sz, win_cap);
        const raw_page = pages.bytes[0..comp_sz];
        pages.bytes = pages.bytes[comp_sz..];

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
            const is_contains = scan_opt != null and scan_opt.?.target == .contains;
            const draw: []const u8 = if (cm.codec == 0) blk: {
                // A refill can overwrite an uncompressed dictionary still used by later pages.
                if (pages.remaining == 0 or is_contains) break :blk raw_page;
                dict_owned_raw = try alloc.dupe(u8, raw_page);
                break :blk dict_owned_raw.?;
            } else blk: {
                const uncomp = try @call(.never_inline, decompressPage, .{ alloc, cm.codec, raw_page, uncomp_sz });
                dict_owned_raw = uncomp;
                break :blk uncomp;
            };
            dict_raw_view = draw;
            dict_count = dn;
            if (gather_opt) |g| if (g.reqs.len - g.cur <= 8) {
                if (se.phys_type != 6 and !(se.phys_type == 7 and se.type_length > 0)) return error.Unsupported;
                continue;
            };
            dict_slices = try decodeStrDictSlices(alloc, se, dn, draw);
            if (is_contains) {
                alloc.free(matches);
                matches = &.{};
                matches = try alloc.alloc(bool, dn);
                any_dict_match = false;
                const lit = scan_opt.?.target.contains.literal;
                for (dict_slices, matches) |word, *hit| {
                    const m = array_mod.findBytes(word, 0, lit) != null;
                    hit.* = m;
                    if (m) any_dict_match = true;
                }
                alloc.free(dict_slices);
                dict_slices = &.{};
                if (dict_owned_raw) |b| {
                    alloc.free(b);
                    dict_owned_raw = null;
                }
            }
            continue;
        }

        const nv: usize = @intCast(ph.num_values);
        const page = try DataPage.read(alloc, raw_page, ph, cm.codec, is_optional, false);
        defer page.deinit(alloc);
        const val_bytes = page.values;
        const non_null = page.non_null;

        if ((scan_opt != null or gather_opt != null) and ph.encoding != 0 and ph.encoding != 2 and ph.encoding != 8) return error.Unsupported;
        const all_valid = non_null == nv;
        if (ph.encoding == 2 or ph.encoding == 8) {
            if (dict_count == 0 and non_null > 0) return error.Parse;
            // Offsets overwrite IDs in row order. Right-aligning the IDs leaves
            // room for every null, so no unread ID can be overwritten.
            if ((scan_opt != null or gather_opt != null) and scan_idxs.len < non_null) {
                if (scan_idxs.len != 0) alloc.free(scan_idxs);
                scan_idxs = &.{};
                scan_idxs = try alloc.alloc(u32, non_null);
            }
            const idxs = if (scan_opt != null or gather_opt != null) scan_idxs[0..non_null] else out_buf.offs[values_done + nv + 1 - non_null ..][0..non_null];
            if (non_null > 0) {
                if (val_bytes.len < 1) return error.Parse;
                if (val_bytes[0] > 32) return error.Parse;
                const bw: u6 = @intCast(val_bytes[0]);
                try @call(.never_inline, decodeRleBitPacked, .{ val_bytes[1..], bw, idxs });
            }
            if (comptime can_gather) if (gather_opt) |g| {
                try g.consumeDict(alloc, &page, nv, g.row_offset + values_done, idxs, se, dict_count, dict_raw_view, dict_slices);
                values_done += nv;
                continue;
            };
            if (scan_opt) |scan| {
                if (all_valid and scan.target == .contains) {
                    for (idxs, 0..) |di, i| {
                        if (di >= dict_count) return error.Index;
                        if (matches[di]) scan.mark(values_done + i);
                    }
                } else {
                    var ni: usize = 0;
                    for (0..nv) |i| {
                        if (!page.valid(i)) continue;
                        const di = idxs[ni];
                        ni += 1;
                        if (di >= dict_count) return error.Index;
                        if (scan.target == .lengths) {
                            try scan.length(values_done + i, dict_slices[di].len);
                        } else if (matches[di]) scan.mark(values_done + i);
                    }
                }
            } else if (all_valid) {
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
                var ni: usize = 0;
                for (0..nv) |i| {
                    if (page.valid(i)) {
                        const di = idxs[ni];
                        ni += 1;
                        if (di >= dict_slices.len) return error.Index;
                        try render_mod.putBytes(&out_buf.bytes, alloc, dict_slices[di]);
                    }
                    if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                    out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
                }
            }
        } else if (ph.encoding == 0) {
            if (comptime can_gather) if (gather_opt) |g| {
                try g.consumePlain(alloc, &page, nv, g.row_offset + values_done, se, val_bytes);
                values_done += nv;
                continue;
            };
            if (se.phys_type == 6) {
                var p: usize = 0;
                for (0..nv) |i| {
                    if (page.valid(i)) {
                        if (p + 4 > val_bytes.len) return error.Parse;
                        const slen: usize = std.mem.readInt(u32, val_bytes[p..][0..4], .little);
                        p += 4;
                        if (p + slen > val_bytes.len) return error.Parse;
                        if (scan_opt) |scan| {
                            if (scan.target == .lengths) {
                                try scan.length(values_done + i, slen);
                            } else if (array_mod.findBytes(val_bytes[p .. p + slen], 0, scan.target.contains.literal) != null) scan.mark(values_done + i);
                            p += slen;
                            continue;
                        }
                        try render_mod.putBytes(&out_buf.bytes, alloc, val_bytes[p .. p + slen]);
                        p += slen;
                    }
                    if (scan_opt != null) continue;
                    if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                    out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
                }
            } else if (se.phys_type == 7 and se.type_length > 0) {
                const flen: usize = @intCast(se.type_length);
                if (non_null * flen > val_bytes.len) return error.Parse;
                var ni: usize = 0;
                for (0..nv) |i| {
                    if (page.valid(i)) {
                        try render_mod.putBytes(&out_buf.bytes, alloc, val_bytes[ni * flen .. (ni + 1) * flen]);
                        ni += 1;
                    }
                    if (out_buf.bytes.items.len > std.math.maxInt(u32)) return error.OutOfMemory;
                    out_buf.offs[values_done + i + 1] = @intCast(out_buf.bytes.items.len);
                }
            } else return error.Unsupported;
        } else if ((ph.encoding == 6 or ph.encoding == 7) and se.phys_type == 6) {
            try decodeDeltaBytePage(alloc, ph.encoding, val_bytes, &page, nv, out_buf, values_done, null, null, 0, 0);
        } else return error.Unsupported;

        values_done += nv;
    }
    if (gather_opt == null and values_done != target_values) return error.Parse;
}

noinline fn decodeStrChunkFromInput(
    alloc: std.mem.Allocator,
    pl: *const ParsedParquet,
    fc: usize,
    rgi: usize,
    out_buf: *StrChunkBuf,
) KError!void {
    const rg = pl.row_groups[rgi];
    const cm = rg.columns[fc];
    const se = pl.leaf_cols[fc];
    const input = pl.input;
    const rg_rows: usize = @intCast(rg.num_rows);
    var scratch: []u8 = &.{};
    defer alloc.free(scratch);
    var pages = try input.pages(cm, &scratch);
    return decodeStrColumnChunk(alloc, &pages, se, cm, rg_rows, out_buf);
}

noinline fn stitchStrChunks(heap: *Heap, total_rows: usize, chunks: []StrChunkBuf) KError!Value {
    const alloc = heap.backing;
    const worker = accounting.AccountingAllocator.workerAllocator(alloc);
    // A worker either uses the session allocator or falls back to the
    // stateless C allocator. Only the former can hand ownership to the heap.
    if (chunks.len == 1 and worker.vtable == alloc.vtable) {
        const sa = try heap.allocStringArray(0, 0);
        errdefer heap.releaseHeader(&sa.header);
        sa.bytes = try chunks[0].bytes.toOwnedSlice(alloc);
        sa.offsets = chunks[0].offs;
        sa.len = total_rows;
        chunks[0].offs = &.{};
        return Value.obj(&sa.header);
    }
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

noinline fn decodeChunkFromInput(
    alloc: std.mem.Allocator,
    heap: ?*Heap,
    symbols: ?*SymbolTable,
    pl: *const ParsedParquet,
    fc: usize,
    rgi: usize,
    total_rows_out: *Value,
    row_offset: usize,
    needs_main_retry: ?*bool,
) KError!void {
    var scratch: []u8 = &.{};
    defer alloc.free(scratch);
    const cm = pl.row_groups[rgi].columns[fc];
    var stream = try pl.input.pages(cm, &scratch);
    return @call(.never_inline, decodeColumnChunk, .{
        alloc, heap, symbols, &stream, pl.leaf_cols[fc], cm, ChunkTarget{ .column = total_rows_out }, row_offset, needs_main_retry,
    });
}

const ParsedParquet = struct {
    input: ParquetInput,
    owned_footer: ?[]u8 = null,
    leaf_cols: []SchemaElem = &.{},
    row_groups: []RowGroupMeta = &.{},
    selected_cols: []usize = &.{},
    surviving_rgs: []usize = &.{},
    owns_fd: bool = false,

    noinline fn deinit(self: *ParsedParquet, alloc: std.mem.Allocator) void {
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
        // Flat columns have one value (possibly null) per row.
        for (rg.columns) |cm| if (cm.num_values != rg.num_rows) return error.Parse;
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

noinline fn statAsI64(se: SchemaElem, raw: []const u8) ?i64 {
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

noinline fn statAsF64(se: SchemaElem, raw: []const u8) ?f64 {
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

noinline fn pruneRange(comptime T: type, op: PredOp, lo: T, hi: T, v: T) bool {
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
    @branchHint(.cold);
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

noinline fn openParquetPlans(session: *Session, raw_paths: []const []const u8) KError!std.ArrayListUnmanaged(ParsedParquet) {
    @branchHint(.cold);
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
    errdefer {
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
    return plans;
}

/// Reads ONLY the Parquet footer(s) (`pread`, supporting single path or `*`/`?` glob) and returns a metadata Table
/// with columns `` `rg `col `rows `nulls `min `max `` for every `(global_rg, column)` chunk.
pub noinline fn decodeParquetMetaFile(session: *Session, path: []const u8) KError!Value {
    @branchHint(.cold);
    const alloc = session.allocator;
    const heap = &session.heap;
    var plans = try openParquetPlans(session, (&path)[0..1]);
    defer {
        for (plans.items) |*pl| pl.deinit(alloc);
        plans.deinit(alloc);
    }
    var total: usize = 0;
    for (plans.items) |pl| total += pl.row_groups.len * pl.leaf_cols.len;

    const keys = try array_mod.initDense(heap, .sym, 6);
    defer heap.release(keys);
    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
    const col_names = [_][]const u8{ "rg", "col", "rows", "nulls", "min", "max" };
    for (col_names, 0..) |cn, i| kslots[i] = try session.symbols.intern(cn);

    const vals = try array_mod.initDense(heap, .val, 6);
    defer heap.release(vals);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());
    const dtypes = [_]DType{ .i32, .sym, .i64, .i64, .val, .val };
    for (dtypes, 0..) |dt, ci| {
        vslots[ci] = try array_mod.initDense(heap, dt, total);
        if (dt == .val) @memset(@as(*DenseHeader, @fieldParentPtr("header", vslots[ci].asObj())).payloadMut(.val), Value.nil());
    }

    const rg_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[0].asObj())).payloadMut(.i32);
    const col_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[1].asObj())).payloadMut(.sym);
    const rows_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[2].asObj())).payloadMut(.i64);
    const nulls_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[3].asObj())).payloadMut(.i64);
    const min_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[4].asObj())).payloadMut(.val);
    const max_dst = @as(*DenseHeader, @fieldParentPtr("header", vslots[5].asObj())).payloadMut(.val);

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

pub noinline fn decodeParquetWindow(session: *Session, bytes: []const u8, cols_filter: ?[]const []const u8, preds: []const Predicate, sym_spec: SymSpec, rg_filter: ?[]const usize) KError!Value {
    const alloc = session.allocator;
    var plan = try parseParquetHeader(alloc, .{ .mem = bytes }, false);
    defer plan.deinit(alloc);
    return decodeParquetPlans(session, (&plan)[0..1], cols_filter, preds, sym_spec, rg_filter, .table);
}

/// Decodes one or more Apache Parquet files (supporting glob wildcards `*`/`?`) using thread-safe POSIX `pread`:
/// reads only footers, prunes non-matching row groups via column statistics (and optional `rg_filter` windowing)
/// before `pread`, pre-allocates one flat table across selected surviving row groups, and decodes in parallel.
pub noinline fn decodeParquetFiles(session: *Session, raw_paths: []const []const u8, cols_filter: ?[]const []const u8, preds: []const Predicate, sym_spec: SymSpec, rg_filter: ?[]const usize) KError!Value {
    return scanFiles(session, raw_paths, cols_filter, preds, sym_spec, rg_filter, .table);
}

pub noinline fn scanFiles(session: *Session, raw_paths: []const []const u8, cols_filter: ?[]const []const u8, preds: []const Predicate, sym_spec: SymSpec, rg_filter: ?[]const usize, mode: ScanMode) KError!Value {
    const alloc = session.allocator;
    var plans = try openParquetPlans(session, raw_paths);
    defer {
        for (plans.items) |*pl| pl.deinit(alloc);
        plans.deinit(alloc);
    }
    return decodeParquetPlans(session, plans.items, cols_filter, preds, sym_spec, rg_filter, mode);
}

// A private marker lives only between page decode and table construction.
// Preserve the original symbol payload convention even in masked mode.
const null_symbol = std.math.maxInt(u32);

noinline fn finishTable(heap: *Heap, keys: Value, vals: Value, columns: []Value, ncols: usize) KError!Value {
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

noinline fn findLeafCol(leaf_cols: []const SchemaElem, target: []const u8) KError!usize {
    for (leaf_cols, 0..) |se, ci| {
        if (std.mem.eql(u8, se.name, target)) return ci;
    }
    return error.Domain;
}

const SymSliceSpan = struct {
    off: u32,
    len: u32,
    hash: u32,
};

const SymBuf = struct {
    owned_buf: ?[]u8 = null,
    buf_view: []const u8 = &.{},
    entries: []SymSliceSpan = &.{},
    entries_cap: usize = 0,
    sym_ids: []u32 = &.{},

    noinline fn freeRaw(self: *SymBuf, a: std.mem.Allocator) void {
        if (self.entries_cap != 0) {
            a.free(self.entries.ptr[0..self.entries_cap]);
            self.entries = &.{};
            self.entries_cap = 0;
        }
        if (self.owned_buf) |b| {
            a.free(b);
            self.owned_buf = null;
        }
        self.buf_view = &.{};
    }

    noinline fn deinit(self: *SymBuf, a: std.mem.Allocator) void {
        self.freeRaw(a);
        if (self.sym_ids.len != 0) {
            a.free(self.sym_ids);
            self.sym_ids = &.{};
        }
    }
};

const SymDictItem = struct {
    input: ParquetInput,
    payload_off: usize,
    comp_sz: usize,
    uncomp_sz: usize,
    num_values: usize,
    codec: i32,
    last_page: usize = 0,
    buf: SymBuf = .{},
    decoded: bool = false,
    interned: bool = false,
};

const SymPageItem = struct {
    out_c: usize,
    input: ParquetInput,
    dict_idx: usize,
    payload_off: usize,
    comp_sz: usize,
    row_offset: usize,
    ph: PageHdr,
    codec: i32,
    is_optional: bool,
    null_sym: u32,
    buf: SymBuf = .{},
};

const sym_empty_tag: u32 = 0xffff_fffe;
const sym_null_tag: u32 = 0xffff_ffff;
const sym_plain_bit: u32 = 0x8000_0000;

noinline fn readInputPageHeader(
    alloc: std.mem.Allocator,
    input: ParquetInput,
    pos: usize,
    end_pos: usize,
    hdr_len_out: *usize,
) KError!PageHdr {
    if (pos >= end_pos) return error.Parse;
    if (input == .mem) {
        var reader = ThriftReader{ .buf = input.mem[pos..end_pos] };
        const ph = try @call(.never_inline, parsePageHeader, .{&reader});
        hdr_len_out.* = reader.pos;
        return ph;
    }
    var stack_buf: [256]u8 = undefined;
    const avail = end_pos - pos;
    const first_n = @min(stack_buf.len, avail);
    try preadAll(input.file.fd, stack_buf[0..first_n], pos);
    {
        var reader = ThriftReader{ .buf = stack_buf[0..first_n] };
        if (@call(.never_inline, parsePageHeader, .{&reader})) |ph| {
            hdr_len_out.* = reader.pos;
            return ph;
        } else |err| {
            if (err != error.Parse or reader.pos != first_n or first_n == avail) return err;
        }
    }
    var cap: usize = 2048;
    while (true) {
        const try_n = @min(cap, avail);
        const hbuf = try alloc.alloc(u8, try_n);
        defer alloc.free(hbuf);
        try preadAll(input.file.fd, hbuf, pos);
        var reader = ThriftReader{ .buf = hbuf };
        if (@call(.never_inline, parsePageHeader, .{&reader})) |ph| {
            hdr_len_out.* = reader.pos;
            return ph;
        } else |err| {
            if (err != error.Parse or reader.pos != try_n or try_n == avail) return err;
        }
        cap *|= 4;
    }
}

noinline fn indexSymColumnPages(
    alloc: std.mem.Allocator,
    plans: []const ParsedParquet,
    out_c: usize,
    dicts: *std.ArrayListUnmanaged(SymDictItem),
    pages: *std.ArrayListUnmanaged(SymPageItem),
) KError!bool {
    const dicts_mark = dicts.items.len;
    const pages_mark = pages.items.len;
    errdefer {
        dicts.shrinkRetainingCapacity(dicts_mark);
        pages.shrinkRetainingCapacity(pages_mark);
    }
    var col_row_off: usize = 0;
    for (plans) |pl| {
        const fc = pl.selected_cols[out_c];
        const se = pl.leaf_cols[fc];
        if (se.phys_type != 6) {
            dicts.shrinkRetainingCapacity(dicts_mark);
            pages.shrinkRetainingCapacity(pages_mark);
            return false;
        }
        const is_optional = se.repetition == 1;
        const in_size: usize = switch (pl.input) {
            .mem => |b| b.len,
            .file => |f| f.size,
        };
        for (pl.surviving_rgs) |rgi| {
            const rg = pl.row_groups[rgi];
            const cm = rg.columns[fc];
            const rg_rows: usize = @intCast(rg.num_rows);
            if (rg_rows == 0) continue;
            const offset = if (cm.has_dict_offset and cm.dict_page_offset > 0 and cm.dict_page_offset < cm.data_page_offset)
                cm.dict_page_offset
            else
                cm.data_page_offset;
            const start = std.math.cast(usize, offset) orelse return error.Parse;
            if (start >= in_size) return error.Parse;
            const span_len = if (cm.total_compressed_size > 0)
                @min(std.math.cast(usize, cm.total_compressed_size) orelse return error.Parse, in_size - start)
            else
                in_size - start;
            const end_pos = start + span_len;

            var pos = start;
            var values_done: usize = 0;
            var cur_dict: usize = std.math.maxInt(usize);
            while (values_done < rg_rows) {
                var hdr_len: usize = 0;
                const ph = try readInputPageHeader(alloc, pl.input, pos, end_pos, &hdr_len);
                if (ph.compressed_size < 0 or ph.uncompressed_size < 0 or ph.num_values < 0) return error.Parse;
                const comp_sz: usize = @intCast(ph.compressed_size);
                const uncomp_sz: usize = @intCast(ph.uncompressed_size);
                const payload_off = pos + hdr_len;
                if (payload_off + comp_sz > end_pos) return error.Parse;
                pos = payload_off + comp_sz;

                if (ph.page_type == 1) continue;
                if (ph.page_type == 2) {
                    const dn: usize = @intCast(ph.num_values);
                    if (dn >= sym_plain_bit) return error.OutOfMemory;
                    cur_dict = dicts.items.len;
                    try dicts.append(alloc, .{
                        .input = pl.input,
                        .payload_off = payload_off,
                        .comp_sz = comp_sz,
                        .uncomp_sz = uncomp_sz,
                        .num_values = dn,
                        .codec = cm.codec,
                    });
                    continue;
                }
                if (ph.page_type != 0 and ph.page_type != 3) return error.Unsupported;
                const nv: usize = @intCast(ph.num_values);
                if (nv > rg_rows - values_done) return error.Parse;
                if (ph.encoding != 0 and ph.encoding != 2 and ph.encoding != 8) {
                    dicts.shrinkRetainingCapacity(dicts_mark);
                    pages.shrinkRetainingCapacity(pages_mark);
                    return false;
                }
                const page_idx = pages.items.len;
                if (cur_dict != std.math.maxInt(usize)) dicts.items[cur_dict].last_page = page_idx;
                try pages.append(alloc, .{
                    .out_c = out_c,
                    .input = pl.input,
                    .dict_idx = cur_dict,
                    .payload_off = payload_off,
                    .comp_sz = comp_sz,
                    .row_offset = col_row_off + values_done,
                    .ph = ph,
                    .codec = cm.codec,
                    .is_optional = is_optional,
                    .null_sym = se.null_sym,
                });
                values_done += nv;
            }
            col_row_off += rg_rows;
        }
    }
    return pages.items.len > pages_mark;
}

noinline fn readRawPageBytes(
    w_alloc: std.mem.Allocator,
    input: ParquetInput,
    payload_off: usize,
    comp_sz: usize,
    owned_out: *?[]u8,
) KError![]const u8 {
    if (input == .mem) {
        owned_out.* = null;
        return input.mem[payload_off..][0..comp_sz];
    }
    const buf = try w_alloc.alloc(u8, comp_sz);
    errdefer w_alloc.free(buf);
    try preadAll(input.file.fd, buf, payload_off);
    owned_out.* = buf;
    return buf;
}

noinline fn decodeSymDictWorker(w_alloc: std.mem.Allocator, d: *SymDictItem) KError!void {
    var owned_raw: ?[]u8 = null;
    errdefer if (owned_raw) |b| w_alloc.free(b);
    const raw = try readRawPageBytes(w_alloc, d.input, d.payload_off, d.comp_sz, &owned_raw);
    const draw: []const u8 = if (d.codec == 0) blk: {
        d.buf.owned_buf = owned_raw;
        owned_raw = null;
        break :blk raw;
    } else blk: {
        const uncomp = try @call(.never_inline, decompressPage, .{ w_alloc, d.codec, raw, d.uncomp_sz });
        if (owned_raw) |b| {
            w_alloc.free(b);
            owned_raw = null;
        }
        d.buf.owned_buf = uncomp;
        break :blk uncomp;
    };
    errdefer d.buf.freeRaw(w_alloc);
    d.buf.buf_view = draw;
    const entries = try w_alloc.alloc(SymSliceSpan, d.num_values);
    d.buf.entries = entries;
    d.buf.entries_cap = entries.len;
    var p: usize = 0;
    for (entries) |*e| {
        if (p + 4 > draw.len) return error.Parse;
        const slen = std.mem.readInt(u32, draw[p..][0..4], .little);
        p += 4;
        if (p + slen > draw.len) return error.Parse;
        e.* = .{
            .off = @intCast(p),
            .len = slen,
            .hash = if (slen == 0) 0 else SymbolTable.hashName(draw[p .. p + slen]),
        };
        p += slen;
    }
    d.decoded = true;
}

noinline fn decodeSymPageWorker(
    w_alloc: std.mem.Allocator,
    item: *SymPageItem,
    dicts: []const SymDictItem,
    vslots: []Value,
) KError!void {
    const nv: usize = @intCast(item.ph.num_values);
    if (nv == 0) return;
    const col_d: *DenseHeader = @fieldParentPtr("header", vslots[item.out_c].asObj());
    const dst = col_d.payloadMut(.sym)[item.row_offset..][0..nv];

    var owned_raw: ?[]u8 = null;
    defer if (owned_raw) |b| w_alloc.free(b);
    const raw = try readRawPageBytes(w_alloc, item.input, item.payload_off, item.comp_sz, &owned_raw);

    var page = try DataPage.read(w_alloc, raw, item.ph, item.codec, item.is_optional, false);
    defer page.deinit(w_alloc);
    const val_bytes = page.values;
    const non_null = page.non_null;

    if (item.ph.encoding == 2 or item.ph.encoding == 8) {
        const dn: usize = if (item.dict_idx != std.math.maxInt(usize)) dicts[item.dict_idx].num_values else 0;
        if (dn == 0 and non_null > 0) return error.Parse;
        const idxs = dst[nv - non_null .. nv];
        if (non_null > 0) {
            if (val_bytes.len < 1 or val_bytes[0] > 32) return error.Parse;
            const bw: u6 = @intCast(val_bytes[0]);
            try @call(.never_inline, decodeRleBitPacked, .{ val_bytes[1..], bw, idxs });
        }
        if (non_null == nv) {
            for (dst) |di| if (di >= dn) return error.Index;
        } else {
            var ni: usize = 0;
            for (0..nv) |i| {
                if (page.valid(i)) {
                    const di = idxs[ni];
                    ni += 1;
                    if (di >= dn) return error.Index;
                    dst[i] = di;
                } else {
                    dst[i] = sym_null_tag;
                }
            }
        }
        return;
    }

    // PLAIN BYTE_ARRAY page: deduplicate non-empty strings in first-seen order and pre-hash on worker.
    const entries_buf = try w_alloc.alloc(SymSliceSpan, non_null);
    errdefer w_alloc.free(entries_buf);
    var n_ent: u32 = 0;

    // Zero-initialized cache (`idx_plus1 == 0` => empty) avoids a 2 KiB static rodata template in `__const`.
    const CacheSlot = struct { hash: u32, idx_plus1: u32 };
    var cache: [256]CacheSlot = undefined;
    @memset(std.mem.sliceAsBytes(&cache), 0);

    var p: usize = 0;
    for (0..nv) |i| {
        if (!page.valid(i)) {
            dst[i] = sym_null_tag;
            continue;
        }
        if (p + 4 > val_bytes.len) return error.Parse;
        const slen = std.mem.readInt(u32, val_bytes[p..][0..4], .little);
        p += 4;
        if (p + slen > val_bytes.len) return error.Parse;
        if (slen == 0) {
            dst[i] = sym_empty_tag;
            continue;
        }
        const s = val_bytes[p .. p + slen];
        const h = SymbolTable.hashName(s);
        const cs = &cache[h & 255];
        if (cs.idx_plus1 != 0 and cs.hash == h) {
            const cidx = cs.idx_plus1 - 1;
            const prev = entries_buf[cidx];
            if (prev.len == slen and std.mem.eql(u8, val_bytes[prev.off .. prev.off + slen], s)) {
                dst[i] = sym_plain_bit | cidx;
                p += slen;
                continue;
            }
        }
        if (n_ent >= sym_plain_bit - 2) return error.OutOfMemory;
        entries_buf[n_ent] = .{ .off = @intCast(p), .len = slen, .hash = h };
        cs.* = .{ .hash = h, .idx_plus1 = n_ent + 1 };
        dst[i] = sym_plain_bit | n_ent;
        n_ent += 1;
        p += slen;
    }

    item.buf.entries = entries_buf[0..n_ent];
    item.buf.entries_cap = entries_buf.len;
    item.buf.buf_view = val_bytes;
    if (page.decoded != null) {
        item.buf.owned_buf = page.decoded;
        page.decoded = null;
    } else if (owned_raw != null) {
        item.buf.owned_buf = owned_raw;
        owned_raw = null;
    }
}

noinline fn internSymEntriesSerial(symbols: *SymbolTable, sb: *SymBuf) KError!void {
    const entries = sb.entries;
    if (entries.len > 0) {
        if (symbols.names.items.len <= 64 and entries.len > 64) {
            try symbols.reserve(symbols.names.items.len + entries.len);
        }
        for (entries, sb.sym_ids, 0..) |e, *sid, idx| {
            if (idx + 16 < entries.len) symbols.prefetchHash(entries[idx + 16].hash);
            sid.* = if (e.len == 0) 0 else try symbols.internHashed(sb.buf_view[e.off .. e.off + e.len], e.hash);
        }
    }
}

noinline fn internSymBufsParallel(
    symbols: *SymbolTable,
    mpool: *morsel_mod.MorselPool,
    max_w: usize,
    w_alloc: std.mem.Allocator,
    bufs: []*SymBuf,
    free_raw_flags: []const bool,
) KError!void {
    var total_ent: usize = 0;
    var can_pack = bufs.len <= 32;
    for (bufs) |sb| {
        if (sb.entries.len > 0) {
            sb.sym_ids = try w_alloc.alloc(u32, sb.entries.len);
            total_ent += sb.entries.len;
            if (sb.entries.len >= (1 << 27)) can_pack = false;
        }
    }
    const s_alloc = symbols.allocator;
    if (!can_pack or total_ent < 4096 or max_w <= 1 or !accounting.AccountingAllocator.isThreadSafe(s_alloc)) {
        for (bufs, free_raw_flags) |sb, fr| {
            try internSymEntriesSerial(symbols, sb);
            if (fr) sb.freeRaw(w_alloc);
        }
        return;
    }

    const S = SymbolTable.num_shards;
    var shard_cnt: [S]u32 = @splat(0);
    var non_empty: usize = 0;
    for (bufs) |sb| {
        for (sb.entries, sb.sym_ids) |e, *sid| {
            if (e.len == 0) {
                sid.* = 0;
            } else {
                shard_cnt[SymbolTable.shardIdx(e.hash)] += 1;
                non_empty += 1;
            }
        }
    }
    if (non_empty > 0) {
        const refs = try w_alloc.alloc(u32, non_empty);
        defer w_alloc.free(refs);
        var offs: [S + 1]u32 = undefined;
        var acc: u32 = 0;
        for (0..S) |b| {
            offs[b] = acc;
            acc += shard_cnt[b];
        }
        offs[S] = acc;
        var wpos: [S]u32 = offs[0..S].*;
        for (bufs, 0..) |sb, bi| {
            const hi: u32 = @as(u32, @intCast(bi)) << 27;
            for (sb.entries, 0..) |e, ei| {
                if (e.len != 0) {
                    const b = SymbolTable.shardIdx(e.hash);
                    refs[wpos[b]] = hi | @as(u32, @intCast(ei));
                    wpos[b] += 1;
                }
            }
        }

        const ShardState = struct {
            new_names: std.ArrayListUnmanaged([]const u8) = .empty,
            arena_head: ?*SymbolTable.ArenaChunk = null,
            arena_tail: ?*SymbolTable.ArenaChunk = null,
            base_id: u32 = 0,
            has_new: bool = false,

            fn freeOwned(self: *@This(), a: std.mem.Allocator) void {
                self.new_names.deinit(a);
                var c = self.arena_head;
                self.arena_head = null;
                self.arena_tail = null;
                while (c) |cur| {
                    const p = cur.prev;
                    SymbolTable.freeChunkRaw(a, cur);
                    c = p;
                }
            }
        };
        var states: [S]ShardState = @splat(.{});
        const saved_counts = symbols.counts;
        var oom = std.atomic.Value(bool).init(false);

        const Job = struct {
            phase: enum { probe, fixup } = .probe,
            symbols: *SymbolTable,
            old_names: []const []const u8,
            bufs: []*SymBuf,
            refs: []const u32,
            offs: *const [S + 1]u32,
            states: *[S]ShardState,
            oom: *std.atomic.Value(bool),

            noinline fn run(raw_ptr: *anyopaque, _: usize, r: morsel_mod.Range) void {
                const ctx: *@This() = @ptrCast(@alignCast(raw_ptr));
                const temp_bit = SymbolTable.temp_bit;
                const vacant = SymbolTable.vacant;
                if (ctx.phase == .fixup) {
                    for (r.start..r.end) |b| {
                        if (!ctx.states[b].has_new) continue;
                        const base = ctx.states[b].base_id;
                        for (ctx.symbols.shards[b]) |*sl| {
                            if (sl.id != vacant and (sl.id & temp_bit) != 0) sl.id = base + (sl.id & ~temp_bit);
                        }
                        for (ctx.refs[ctx.offs[b]..ctx.offs[b + 1]]) |pref| {
                            const p = &ctx.bufs[pref >> 27].sym_ids[pref & 0x07ff_ffff];
                            if ((p.* & temp_bit) != 0) p.* = base + (p.* & ~temp_bit);
                        }
                    }
                    return;
                }
                const a = ctx.symbols.allocator;
                for (r.start..r.end) |b| {
                    if (ctx.oom.load(.monotonic)) return;
                    const slice = ctx.refs[ctx.offs[b]..ctx.offs[b + 1]];
                    if (slice.len == 0) continue;
                    const st = &ctx.states[b];
                    if (ctx.symbols.shards[b].len == 0) {
                        ctx.symbols.resizeShard(b, 16) catch {
                            ctx.oom.store(true, .release);
                            return;
                        };
                    }
                    for (slice, 0..) |pref, k| {
                        var s = ctx.symbols.shards[b];
                        var mask = s.len - 1;
                        if (k + 16 < slice.len) {
                            const ap = slice[k + 16];
                            const ae = ctx.bufs[ap >> 27].entries[ap & 0x07ff_ffff];
                            @prefetch(&s[ae.hash & mask], .{ .rw = .read, .locality = 1, .cache = .data });
                        }
                        const sb = ctx.bufs[pref >> 27];
                        const ei = pref & 0x07ff_ffff;
                        const e = sb.entries[ei];
                        const str = sb.buf_view[e.off .. e.off + e.len];
                        var si = e.hash & mask;
                        var hit: ?u32 = null;
                        while (s[si].id != vacant) : (si = (si + 1) & mask) {
                            const sl = s[si];
                            if (sl.hash == e.hash) {
                                const cand = if ((sl.id & temp_bit) == 0) ctx.old_names[sl.id] else st.new_names.items[sl.id & ~temp_bit];
                                if (std.mem.eql(u8, cand, str)) {
                                    hit = sl.id;
                                    break;
                                }
                            }
                        }
                        if (hit) |id| {
                            sb.sym_ids[ei] = id;
                            continue;
                        }
                        if (ctx.symbols.counts[b] >= s.len - s.len / 4) {
                            ctx.symbols.resizeShard(b, s.len *| 2) catch {
                                ctx.oom.store(true, .release);
                                return;
                            };
                            s = ctx.symbols.shards[b];
                            mask = s.len - 1;
                            si = e.hash & mask;
                            while (s[si].id != vacant) si = (si + 1) & mask;
                        }
                        st.new_names.ensureUnusedCapacity(a, 1) catch {
                            ctx.oom.store(true, .release);
                            return;
                        };
                        const owned = SymbolTable.allocNameIn(&st.arena_head, &st.arena_tail, a, str) catch {
                            ctx.oom.store(true, .release);
                            return;
                        };
                        const tid = temp_bit | @as(u32, @intCast(st.new_names.items.len));
                        st.new_names.appendAssumeCapacity(owned);
                        s[si] = .{ .hash = e.hash, .id = tid };
                        ctx.symbols.counts[b] += 1;
                        sb.sym_ids[ei] = tid;
                    }
                }
            }
        };

        var job = Job{
            .symbols = symbols,
            .old_names = symbols.names.items,
            .bufs = bufs,
            .refs = refs,
            .offs = &offs,
            .states = &states,
            .oom = &oom,
        };
        _ = mpool.runErased(S, 1, @min(max_w, S), @ptrCast(&job), Job.run);

        var total_new: usize = 0;
        for (&states) |*st| total_new += st.new_names.items.len;
        const cap_ok = !oom.load(.acquire) and
            (symbols.names.items.len + total_new < SymbolTable.max_symbols) and
            (if (total_new > 0) (symbols.names.ensureTotalCapacity(s_alloc, symbols.names.items.len + total_new) != error.OutOfMemory) else true);
        if (!cap_ok) {
            for (&states, 0..) |*st, b| {
                if (st.new_names.items.len > 0) symbols.scrubTempShard(b, saved_counts[b]);
                st.freeOwned(s_alloc);
            }
            return error.OutOfMemory;
        }

        var next_id: u32 = @intCast(symbols.names.items.len);
        var any_new = false;
        for (&states) |*st| {
            st.base_id = next_id;
            const items = st.new_names.items;
            if (items.len > 0) {
                st.has_new = true;
                any_new = true;
                symbols.names.appendSliceAssumeCapacity(items);
                next_id += @intCast(items.len);
                if (st.arena_head) |ah| {
                    st.arena_tail.?.prev = symbols.arena_head;
                    symbols.arena_head = ah;
                    st.arena_head = null;
                    st.arena_tail = null;
                }
            }
            st.new_names.deinit(s_alloc);
        }
        if (any_new) {
            job.phase = .fixup;
            _ = mpool.runErased(S, 1, @min(max_w, S), @ptrCast(&job), Job.run);
        }
    }

    for (bufs, free_raw_flags) |sb, fr| {
        if (fr) sb.freeRaw(w_alloc);
    }
}

noinline fn decodeSymColsParallel(
    session: *Session,
    mpool: *morsel_mod.MorselPool,
    plans: []const ParsedParquet,
    vslots: []Value,
    ncols: usize,
    sym_done: []bool,
) KError!void {
    const alloc = session.allocator;
    const w_alloc = accounting.AccountingAllocator.workerAllocator(alloc);

    var dicts: std.ArrayListUnmanaged(SymDictItem) = .empty;
    defer {
        for (dicts.items) |*d| d.buf.deinit(w_alloc);
        dicts.deinit(alloc);
    }
    var pages: std.ArrayListUnmanaged(SymPageItem) = .empty;
    defer {
        for (pages.items) |*pg| pg.buf.deinit(w_alloc);
        pages.deinit(alloc);
    }

    // Small `.sym` columns alongside numeric columns overlap for free inside `ParCtx.runMain`
    // without extra barrier wakeups; solo `.sym` projections use a lower 256 KiB threshold.
    const min_comp_bytes: usize = if (ncols == 1) 256 * 1024 else 2 * 1024 * 1024;
    for (0..ncols) |out_c| {
        if (vslots[out_c].asObj().dtype != .sym) continue;
        var comp_sum: usize = 0;
        for (plans) |pl| {
            const fc = pl.selected_cols[out_c];
            for (pl.surviving_rgs) |rgi| {
                const sz = pl.row_groups[rgi].columns[fc].total_compressed_size;
                if (sz > 0) comp_sum +|= @intCast(sz) else comp_sum = min_comp_bytes;
            }
        }
        if (comp_sum < min_comp_bytes) continue;
        const d_hdr: *DenseHeader = @fieldParentPtr("header", vslots[out_c].asObj());
        d_hdr.prepareHostWrite();
        if (try indexSymColumnPages(alloc, plans, out_c, &dicts, &pages)) {
            sym_done[out_c] = true;
        }
    }
    if (pages.items.len < 2) {
        @memset(sym_done, false);
        return;
    }

    const max_w = @min(
        mpool.workerCount(),
        morsel_mod.default_max_workers,
        @max(1, accounting.AccountingAllocator.remaining(alloc) / (12 << 20)),
    );
    if (max_w <= 1) {
        @memset(sym_done, false);
        return;
    }

    const batch_cap: usize = 16;
    var need_dicts: [batch_cap]usize = undefined;
    var err_flag = std.atomic.Value(u8).init(0);
    var err_val: KError = error.Parse;

    const SymBatchCtx = struct {
        mode: enum { dicts, pages, remap } = .dicts,
        w_alloc: std.mem.Allocator,
        dicts: []SymDictItem,
        dict_ids: []const usize = &.{},
        batch_pages: []SymPageItem = &.{},
        vslots: []Value,
        err_flag: *std.atomic.Value(u8),
        err_val: *KError,

        noinline fn run(raw_ptr: *anyopaque, _: usize, r: morsel_mod.Range) void {
            const ctx: *@This() = @ptrCast(@alignCast(raw_ptr));
            switch (ctx.mode) {
                .dicts => for (ctx.dict_ids[r.start..r.end]) |di| {
                    if (ctx.err_flag.load(.monotonic) != 0) return;
                    decodeSymDictWorker(ctx.w_alloc, &ctx.dicts[di]) catch |e| {
                        if (ctx.err_flag.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) ctx.err_val.* = e;
                        return;
                    };
                },
                .pages => for (r.start..r.end) |bi| {
                    if (ctx.err_flag.load(.monotonic) != 0) return;
                    decodeSymPageWorker(ctx.w_alloc, &ctx.batch_pages[bi], ctx.dicts, ctx.vslots) catch |e| {
                        if (ctx.err_flag.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) ctx.err_val.* = e;
                        return;
                    };
                },
                .remap => for (r.start..r.end) |bi| {
                    const pg = &ctx.batch_pages[bi];
                    const nv: usize = @intCast(pg.ph.num_values);
                    if (nv > 0) {
                        const col_d: *DenseHeader = @fieldParentPtr("header", ctx.vslots[pg.out_c].asObj());
                        const dst = col_d.payloadMut(.sym)[pg.row_offset..][0..nv];
                        const dsyms = if (pg.dict_idx != std.math.maxInt(usize)) ctx.dicts[pg.dict_idx].buf.sym_ids else &[_]u32{};
                        const psyms = pg.buf.sym_ids;
                        const nsym = pg.null_sym;
                        for (dst) |*slot| {
                            const tag = slot.*;
                            slot.* = if (tag == sym_null_tag)
                                nsym
                            else if (tag == sym_empty_tag)
                                0
                            else if ((tag & sym_plain_bit) != 0)
                                psyms[tag & ~sym_plain_bit]
                            else
                                dsyms[tag];
                        }
                    }
                    pg.buf.deinit(ctx.w_alloc);
                },
            }
        }
    };

    var bctx = SymBatchCtx{
        .w_alloc = w_alloc,
        .dicts = dicts.items,
        .vslots = vslots,
        .err_flag = &err_flag,
        .err_val = &err_val,
    };

    var batch_start: usize = 0;
    while (batch_start < pages.items.len) {
        try session.vm.checkCancelled();
        const batch_end = @min(batch_start + batch_cap, pages.items.len);
        const batch_pages = pages.items[batch_start..batch_end];
        bctx.batch_pages = batch_pages;

        var n_need_dicts: usize = 0;
        for (batch_pages) |pg| {
            if (pg.dict_idx != std.math.maxInt(usize) and !dicts.items[pg.dict_idx].decoded) {
                var dup = false;
                for (need_dicts[0..n_need_dicts]) |existing| if (existing == pg.dict_idx) {
                    dup = true;
                    break;
                };
                if (!dup) {
                    need_dicts[n_need_dicts] = pg.dict_idx;
                    n_need_dicts += 1;
                }
            }
        }
        if (n_need_dicts > 0) {
            bctx.mode = .dicts;
            bctx.dict_ids = need_dicts[0..n_need_dicts];
            _ = mpool.runErased(n_need_dicts, 1, @min(max_w, n_need_dicts), @ptrCast(&bctx), SymBatchCtx.run);
            if (err_flag.load(.acquire) != 0) return err_val;
        }

        bctx.mode = .pages;
        _ = mpool.runErased(batch_pages.len, 1, @min(max_w, batch_pages.len), @ptrCast(&bctx), SymBatchCtx.run);
        if (err_flag.load(.acquire) != 0) return err_val;

        var bufs: [2 * batch_cap]*SymBuf = undefined;
        var free_flags: [2 * batch_cap]bool = undefined;
        var n_bufs: usize = 0;
        for (batch_pages) |*pg| {
            if (pg.dict_idx != std.math.maxInt(usize) and !dicts.items[pg.dict_idx].interned) {
                const d = &dicts.items[pg.dict_idx];
                d.interned = true;
                bufs[n_bufs] = &d.buf;
                free_flags[n_bufs] = true;
                n_bufs += 1;
            }
            if (pg.buf.entries.len > 0) {
                bufs[n_bufs] = &pg.buf;
                free_flags[n_bufs] = false;
                n_bufs += 1;
            }
        }
        if (n_bufs > 0) {
            try internSymBufsParallel(&session.symbols, mpool, max_w, w_alloc, bufs[0..n_bufs], free_flags[0..n_bufs]);
        }

        bctx.mode = .remap;
        _ = mpool.runErased(batch_pages.len, 1, @min(max_w, batch_pages.len), @ptrCast(&bctx), SymBatchCtx.run);

        for (dicts.items) |*d| {
            if (d.interned and d.last_page < batch_end) d.buf.deinit(w_alloc);
        }
        batch_start = batch_end;
    }
}

noinline fn decodeColAcrossPlans(
    alloc: std.mem.Allocator,
    heap: ?*Heap,
    symbols: ?*SymbolTable,
    plans: []const ParsedParquet,
    out_c: usize,
    target_col: *Value,
    needs_main_retry: ?*bool,
) KError!void {
    var off: usize = 0;
    for (plans) |*pl| {
        const fc = pl.selected_cols[out_c];
        for (pl.surviving_rgs) |rgi| {
            try decodeChunkFromInput(alloc, heap, symbols, pl, fc, rgi, target_col, off, needs_main_retry);
            if (needs_main_retry) |flag| {
                if (flag.*) return;
            }
            off += @intCast(pl.row_groups[rgi].num_rows);
        }
    }
}

noinline fn gatherStrSlots(
    alloc: std.mem.Allocator,
    plans: []const ParsedParquet,
    out_c: usize,
    reqs: []const GatherReq,
    slots: [][]u8,
) KError!bool {
    const k_len = reqs.len;
    var sg = StrGather{ .reqs = reqs, .slots = slots };
    for (plans) |*pl| {
        const fc = pl.selected_cols[out_c];
        for (pl.surviving_rgs) |rgi| {
            if (sg.cur >= k_len) break;
            const rg_rows: usize = @intCast(pl.row_groups[rgi].num_rows);
            if (reqs[sg.cur].row >= sg.row_offset + rg_rows) {
                sg.row_offset += rg_rows;
                continue;
            }
            var buf = StrChunkBuf{ .gather = &sg };
            defer buf.deinit(alloc);
            decodeStrChunkFromInput(alloc, pl, fc, rgi, &buf) catch |err| {
                if (err == error.Unsupported) return false;
                return err;
            };
            sg.row_offset += rg_rows;
        }
    }
    return true;
}

noinline fn finishGatheredStrCol(session: *Session, dt: DType, slots: []const []u8) KError!Value {
    const heap = &session.heap;
    const k_len = slots.len;
    if (dt == .sym) {
        const col = try array_mod.initDense(heap, .sym, k_len);
        errdefer heap.release(col);
        const syms = @as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.sym);
        for (slots, syms) |s, *sid| sid.* = if (s.len == 0) 0 else try session.symbols.intern(s);
        return col;
    }
    var total_b: usize = 0;
    for (slots) |s| total_b = std.math.add(usize, total_b, s.len) catch return error.OutOfMemory;
    const sa = try heap.allocStringArray(k_len, total_b);
    var bpos: usize = 0;
    for (slots, 0..) |s, si| {
        if (s.len > 0) {
            @memcpy(sa.bytes[bpos .. bpos + s.len], s);
            bpos += s.len;
        }
        sa.offsets[si + 1] = @intCast(bpos);
    }
    return Value.obj(&sa.header);
}

noinline fn gatherStrCol(
    session: *Session,
    plans: []const ParsedParquet,
    out_c: usize,
    dt: DType,
    reqs: []const GatherReq,
) KError!Value {
    const alloc = session.allocator;
    const heap = &session.heap;
    const k_len = reqs.len;
    if (k_len == 0) {
        return if (dt == .sym) array_mod.initDense(heap, .sym, 0) else Value.obj(&(try heap.allocStringArray(0, 0)).header);
    }
    const slots = try alloc.alloc([]u8, k_len);
    @memset(slots, &.{});
    defer {
        for (slots) |s| if (s.len > 0) alloc.free(s);
        alloc.free(slots);
    }
    if (!try gatherStrSlots(alloc, plans, out_c, reqs, slots)) return Value.nil();
    return finishGatheredStrCol(session, dt, slots);
}

noinline fn gatherNumColInto(
    alloc: std.mem.Allocator,
    page_heap: *Heap,
    worker_mode: bool,
    plans: []const ParsedParquet,
    out_c: usize,
    dt: DType,
    reqs: []const GatherReq,
    col: *Value,
) KError!bool {
    const k_len = reqs.len;
    if (k_len == 0) return true;
    var gc = GatherCursor{ .reqs = reqs, .dt = dt, .worker_mode = worker_mode, .out_col = col };
    defer gc.deinit(page_heap);
    var scratch: []u8 = &.{};
    defer alloc.free(scratch);
    var row_off: usize = 0;
    for (plans) |*pl| {
        const fc = pl.selected_cols[out_c];
        const se = pl.leaf_cols[fc];
        for (pl.surviving_rgs) |rgi| {
            if (gc.cur >= k_len) break;
            const rg = pl.row_groups[rgi];
            const rg_rows: usize = @intCast(rg.num_rows);
            if (reqs[gc.cur].row >= row_off + rg_rows) {
                row_off += rg_rows;
                continue;
            }
            const cm = rg.columns[fc];
            if (cm.phys_type != se.phys_type) return error.Parse;
            var stream = try pl.input.pages(cm, &scratch);
            decodeColumnChunk(alloc, page_heap, null, &stream, se, cm, .{ .gather = &gc }, row_off, null) catch |err| {
                if (err == error.Unsupported) return false;
                return err;
            };
            row_off += rg_rows;
        }
    }
    return true;
}

noinline fn gatherNumCol(
    session: *Session,
    plans: []const ParsedParquet,
    out_c: usize,
    dt: DType,
    reqs: []const GatherReq,
) KError!Value {
    const heap = &session.heap;
    var col = try array_mod.initDense(heap, dt, reqs.len);
    errdefer heap.release(col);
    if (!try gatherNumColInto(session.allocator, heap, false, plans, out_c, dt, reqs, &col)) {
        heap.release(col);
        return Value.nil();
    }
    return col;
}

noinline fn readGatherIndex(is_range: bool, idx_hdr: *const heap_mod.ObjHeader, idx_d: ?*const DenseHeader, i: usize) ?i64 {
    if (is_range) {
        const r: *const heap_mod.RangeArray = @fieldParentPtr("header", idx_hdr);
        return r.start + @as(i64, @intCast(i)) * r.step;
    }
    return switch (idx_d.?.header.dtype) {
        .i8 => idx_d.?.payloadConst(.i8)[i],
        .i16 => idx_d.?.payloadConst(.i16)[i],
        .i32 => idx_d.?.payloadConst(.i32)[i],
        .i64 => idx_d.?.payloadConst(.i64)[i],
        else => null,
    };
}

noinline fn sortGatherReqs(reqs: []GatherReq) void {
    @branchHint(.cold);
    var gap: usize = reqs.len >> 1;
    while (gap > 0) : (gap >>= 1) {
        var i: usize = gap;
        while (i < reqs.len) : (i += 1) {
            const tmp = reqs[i];
            var j = i;
            while (j >= gap and (reqs[j - gap].row > tmp.row or (reqs[j - gap].row == tmp.row and reqs[j - gap].dst > tmp.dst))) : (j -= gap) {
                reqs[j] = reqs[j - gap];
            }
            reqs[j] = tmp;
        }
    }
}

noinline fn gatherSelectedPlans(
    session: *Session,
    plans: []const ParsedParquet,
    ncols: usize,
    sym_spec: SymSpec,
    total_rows: usize,
    idx_hdr: *const heap_mod.ObjHeader,
    single_col: bool,
) KError!Value {
    const alloc = session.allocator;
    const heap = &session.heap;
    if (sym_spec.null_masks or total_rows < 32) return Value.nil();
    const k_len = array_mod.arrayLen(idx_hdr);
    if (k_len > total_rows / 4 or k_len > std.math.maxInt(u32)) return Value.nil();

    const first_leaf = plans[0].leaf_cols;
    const col_dts = try alloc.alloc(DType, ncols);
    defer alloc.free(col_dts);
    for (0..ncols) |out_c| {
        const se0 = first_leaf[plans[0].selected_cols[out_c]];
        const base_dt = try schemaToKiwiDType(se0);
        for (plans[1..]) |pl| {
            if (try schemaToKiwiDType(pl.leaf_cols[pl.selected_cols[out_c]]) != base_dt) return error.Type;
        }
        var dt: DType = if (base_dt == .val and sym_spec.matches(se0.name)) .sym else base_dt;
        if (dt == .i32 and se0.repetition == 1) {
            for (plans) |pl| {
                const fc = pl.selected_cols[out_c];
                for (pl.surviving_rgs) |rgi| {
                    const nc = pl.row_groups[rgi].columns[fc].null_count;
                    if (nc < 0) return Value.nil();
                    if (nc > 0) dt = .i64;
                }
            }
        }
        col_dts[out_c] = dt;
    }

    const reqs = try alloc.alloc(GatherReq, k_len);
    defer alloc.free(reqs);
    if (k_len > 0) {
        var sorted = true;
        var prev: u64 = 0;
        const is_range = idx_hdr.kind == .range_array;
        const idx_d: ?*DenseHeader = if (is_range) null else try array_mod.ensureDense(heap, @constCast(idx_hdr));
        defer if (idx_d) |d| heap.releaseHeader(&d.header);
        for (0..k_len) |i| {
            const v = readGatherIndex(is_range, idx_hdr, idx_d, i) orelse return Value.nil();
            if (v < 0 or @as(u64, @intCast(v)) >= total_rows) return Value.nil();
            const uv: u64 = @intCast(v);
            if (i > 0 and uv < prev) sorted = false;
            prev = uv;
            reqs[i] = .{ .row = uv, .dst = @intCast(i) };
        }
        if (!sorted) sortGatherReqs(reqs);
    }

    const keys = try array_mod.initDense(heap, .sym, ncols);
    defer heap.release(keys);
    const vals = try array_mod.initDense(heap, .val, ncols);
    defer heap.release(vals);
    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys.asObj())).payloadMut(.sym);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    if (comptime morsel_mod.supported) {
        if (session.pool) |mpool| {
            const max_w = @min(mpool.workerCount(), ncols, @max(1, accounting.AccountingAllocator.remaining(alloc) / (16 << 20)));
            if (max_w > 1 and ncols >= 4 and k_len > 0) {
                const w_alloc = accounting.AccountingAllocator.workerAllocator(alloc);
                const all_str = try w_alloc.alloc([]u8, ncols * k_len);
                @memset(all_str, &.{});
                defer {
                    for (all_str) |s| if (s.len > 0) w_alloc.free(s);
                    w_alloc.free(all_str);
                }
                for (0..ncols) |out_c| {
                    const se0 = first_leaf[plans[0].selected_cols[out_c]];
                    kslots[out_c] = try session.symbols.intern(se0.name);
                    const dt = col_dts[out_c];
                    if (dt != .val and dt != .sym) {
                        const col = try array_mod.initDense(heap, dt, k_len);
                        if (dt == .bit) @memset(@as(*DenseHeader, @fieldParentPtr("header", col.asObj())).payloadMut(.bit), 0);
                        vslots[out_c] = col;
                    }
                }
                var state = std.atomic.Value(u8).init(0); // 0=ok, 1=unsupported, 2=err
                var err_val: KError = error.Parse;
                const GatherJob = struct {
                    w_alloc: std.mem.Allocator,
                    plans: []const ParsedParquet,
                    col_dts: []const DType,
                    reqs: []const GatherReq,
                    vslots: []Value,
                    all_str: [][]u8,
                    state: *std.atomic.Value(u8),
                    err_val: *KError,

                    noinline fn run(raw_ptr: *anyopaque, _: usize, r: morsel_mod.Range) void {
                        const ctx: *@This() = @ptrCast(@alignCast(raw_ptr));
                        var wheap = Heap.init(ctx.w_alloc, 0);
                        defer wheap.deinit();
                        const kl = ctx.reqs.len;
                        for (r.start..r.end) |out_c| {
                            if (ctx.state.load(.monotonic) != 0) return;
                            const dt = ctx.col_dts[out_c];
                            if (dt == .val or dt == .sym) {
                                const ok = gatherStrSlots(ctx.w_alloc, ctx.plans, out_c, ctx.reqs, ctx.all_str[out_c * kl ..][0..kl]) catch |e| {
                                    if (ctx.state.cmpxchgStrong(0, 2, .acq_rel, .monotonic) == null) ctx.err_val.* = e;
                                    return;
                                };
                                if (!ok) {
                                    _ = ctx.state.cmpxchgStrong(0, 1, .acq_rel, .monotonic);
                                    return;
                                }
                            } else {
                                const ok = gatherNumColInto(ctx.w_alloc, &wheap, true, ctx.plans, out_c, dt, ctx.reqs, &ctx.vslots[out_c]) catch |e| {
                                    if (ctx.state.cmpxchgStrong(0, 2, .acq_rel, .monotonic) == null) ctx.err_val.* = e;
                                    return;
                                };
                                if (!ok) {
                                    _ = ctx.state.cmpxchgStrong(0, 1, .acq_rel, .monotonic);
                                    return;
                                }
                            }
                        }
                    }
                };
                var gjob = GatherJob{
                    .w_alloc = w_alloc,
                    .plans = plans,
                    .col_dts = col_dts,
                    .reqs = reqs,
                    .vslots = vslots,
                    .all_str = all_str,
                    .state = &state,
                    .err_val = &err_val,
                };
                _ = mpool.runErased(ncols, 1, max_w, @ptrCast(&gjob), GatherJob.run);
                try session.vm.checkCancelled();
                const st = state.load(.acquire);
                if (st == 2) return err_val;
                if (st == 1) return Value.nil();
                for (0..ncols) |out_c| {
                    const dt = col_dts[out_c];
                    if (dt == .val or dt == .sym) {
                        vslots[out_c] = try finishGatheredStrCol(session, dt, all_str[out_c * k_len ..][0..k_len]);
                    }
                }
                if (single_col) return heap.retain(vslots[0]);
                return finishTable(heap, keys, vals, vslots, ncols);
            }
        }
    }

    for (0..ncols) |out_c| {
        try session.vm.checkCancelled();
        const se0 = first_leaf[plans[0].selected_cols[out_c]];
        kslots[out_c] = try session.symbols.intern(se0.name);
        const dt = col_dts[out_c];
        const col = if (dt == .val or dt == .sym)
            try gatherStrCol(session, plans, out_c, dt, reqs)
        else
            try gatherNumCol(session, plans, out_c, dt, reqs);
        if (col.isNil()) return Value.nil();
        vslots[out_c] = col;
    }

    if (single_col) return heap.retain(vslots[0]);
    return finishTable(heap, keys, vals, vslots, ncols);
}

noinline fn decodeParquetPlans(session: *Session, plans: []ParsedParquet, cols_filter: ?[]const []const u8, preds: []const Predicate, sym_spec: SymSpec, rg_filter: ?[]const usize, mode: ScanMode) KError!Value {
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
            for (wants, 0..) |wname, oi| sel[oi] = try findLeafCol(pl.leaf_cols, wname);
        } else if (fi == 0) {
            for (0..ncols) |ci| sel[ci] = ci;
        } else {
            for (0..ncols) |oi| sel[oi] = try findLeafCol(pl.leaf_cols, first_leaf[oi].name);
        }

        // Resolve predicate column indices for this file
        const pred_cols = try alloc.alloc(usize, preds.len);
        defer alloc.free(pred_cols);
        for (preds, 0..) |p, pi| pred_cols[pi] = try findLeafCol(pl.leaf_cols, p.col);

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
                total_rows = std.math.add(usize, total_rows, std.math.cast(usize, rg.num_rows) orelse return error.Length) catch return error.Length;
            }
        }
        total_rgs += surv.items.len;
        pl.surviving_rgs = try surv.toOwnedSlice(alloc);
    }

    if (comptime builtin.os.tag != .freestanding and builtin.mode != .small) {
        if (mode == .gather) {
            return gatherSelectedPlans(session, plans, ncols, sym_spec, total_rows, mode.gather.idx_hdr, mode.gather.single_col);
        }
    }

    if ((mode == .contains or mode == .lengths) and ncols == 1 and total_rows > 0 and total_rows <= std.math.maxInt(i32)) scan: {
        const out = try array_mod.initDense(heap, if (mode == .lengths) .i32 else .bit, total_rows);
        var keep = false;
        defer if (!keep) heap.release(out);
        const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
        // Null rows consume no encoded value and keep their initial zero.
        var text = TextScan{ .session = session, .target = if (mode == .lengths) blk: {
            const lengths = dense.payloadMut(.i32);
            @memset(lengths, 0);
            break :blk .{ .lengths = lengths };
        } else blk: {
            const bits = dense.payloadMut(.bit);
            @memset(bits, 0);
            break :blk .{ .contains = .{ .literal = mode.contains, .bits = bits } };
        } };
        const workers = if (session.pool != null and total_rows >= kernels.parallel_min_len)
            @min(session.pool.?.workerCount(), TextScan.max_batch, @max(1, accounting.AccountingAllocator.remaining(alloc) / (8 << 20)))
        else
            1;
        for (plans) |*pl| {
            const se = pl.leaf_cols[pl.selected_cols[0]];
            if (se.phys_type != 6 or se.repetition > 1 or se.is_decimal or sym_spec.matches(se.name)) break :scan;
        }
        text.decodePlans(alloc, plans, workers) catch |err| {
            if (err == error.Unsupported) break :scan;
            return err;
        };
        keep = true;
        return out;
    }
    if (mode == .grouped_sum and ncols == 2 and total_rows >= 4096 and total_rows <= std.math.maxInt(i32)) {
        if (try scanGroupedSum(session, plans, total_rows)) |result| return result;
    }

    // Check every footer before consuming either stream. A pooled masked
    // sum can combine partials in a different order. If even the two
    // columns cannot fit, use the bounded serial summation order.
    if (mode == .paired and ncols == 2 and total_rows != 0 and total_rows <= std.math.maxInt(i32) and
        (session.vm.pool == null or total_rows < kernels.parallel_min_len or
            total_rows > accounting.AccountingAllocator.remaining(alloc) / 16) and canPair(plans))
    {
        var sum = PairSum{ .limit = mode.paired };
        var scratch = [2][]u8{ &.{}, &.{} };
        defer for (scratch) |buf| alloc.free(buf);
        for (plans) |pl| for (pl.surviving_rgs) |rgi| {
            const rg = pl.row_groups[rgi];
            var left: usize = @intCast(rg.num_rows);
            var windows = [2]DoubleWindow{ .{}, .{} };
            defer for (&windows) |*w| w.deinit(session);
            var streams: [2]ChunkPages = undefined;
            for (pl.selected_cols, 0..) |fc, i| {
                const cm = rg.columns[fc];
                if (cm.phys_type != 5 or pl.leaf_cols[fc].phys_type != 5 or cm.num_values != rg.num_rows) return error.Unsupported;
                streams[i] = try pl.input.pages(cm, &scratch[i]);
            }
            while (left != 0) {
                try session.vm.checkCancelled();
                for (&windows, pl.selected_cols, 0..) |*w, fc, i| {
                    if (w.rest.len != 0) continue;
                    var cm = rg.columns[fc];
                    cm.num_values = @intCast(left);
                    try decodeColumnChunk(alloc, heap, null, &streams[i], pl.leaf_cols[fc], cm, .{ .window = w }, 0, null);
                    if (w.rest.len == 0) return error.Parse;
                }
                const n = @min(windows[0].rest.len, windows[1].rest.len);
                sum.push(windows[0].rest[0..n], windows[1].rest[0..n]);
                for (&windows) |*w| w.rest = w.rest[n..];
                left -= n;
            }
        };
        if (sum.used != 0) sum.word(sum.x[0..sum.used], sum.y[0..sum.used]);
        return Value.float(sum.state.finish());
    }

    // Only trust integer endpoints when the footer proves every row
    // contributes. Otherwise preserve ordinary null and empty semantics.
    if (mode == .extreme and total_rows != 0 and total_rows <= std.math.maxInt(u32)) {
        var stats = NumericScan{ .session = session, .floating = false };
        const phys = first_leaf[plans[0].selected_cols[0]].phys_type;
        outer: for (plans) |pl| {
            const fc = pl.selected_cols[0];
            const se = pl.leaf_cols[fc];
            if (se.phys_type != phys or (phys != 1 and phys != 2) or se.is_date or se.is_decimal) break;
            for (pl.surviving_rgs) |rgi| {
                const rg = pl.row_groups[rgi];
                const cm = rg.columns[fc];
                if (cm.phys_type != phys or cm.null_count != 0 or !stats.useIntegerStats(se, cm)) break :outer;
            }
        } else return heap.intValue(if (mode.extreme) stats.imax else stats.imin);
    }

    // Prefer ordinary grouping for high cardinality, unless the projection
    // and its largest input window would already exhaust the session budget.
    const streaming = switch (mode) {
        .table, .lengths, .contains, .paired, .grouped_sum, .extreme, .gather => false,
        .auto_sum, .auto_counts, .predicate, .fields => eligible: {
            if (total_rows == 0 or total_rows > std.math.maxInt(u32)) break :eligible false;
            const phys = first_leaf[plans[0].selected_cols[0]].phys_type;
            var width: usize = if (phys == 1 or phys == 4) 4 else 8;
            var window: usize = 0;
            var compact = true;
            var keys: NumericScan.KeyRange = .{};
            for (plans) |pl| {
                const fc = pl.selected_cols[0];
                const se = pl.leaf_cols[fc];
                if (se.is_decimal or se.is_date or se.phys_type != phys) break :eligible false;
                if (mode == .predicate and mode.predicate.op != .above and se.phys_type != 2) break :eligible false;
                if (mode == .predicate and se.phys_type == 4 and @abs(mode.predicate.limit) > 16777216) break :eligible false;
                if (mode == .fields and mode.fields.above != null and se.phys_type == 4 and @abs(mode.fields.above.?) > 16777216) break :eligible false;
                if (mode == .auto_sum and se.phys_type == 1) continue;
                if ((mode == .auto_sum or mode == .fields) and (se.phys_type == 4 or se.phys_type == 5)) {
                    if (builtin.cpu.arch.endian() != .little or (session.vm.pool != null and total_rows >= kernels.parallel_min_len) or
                        (se.phys_type == 4 and session.vm.gpu_mode != .off)) break :eligible false;
                    continue;
                }
                if (se.phys_type != 1 and se.phys_type != 2 and se.phys_type != 4 and se.phys_type != 5) break :eligible false;
                if (mode == .auto_counts) for (pl.surviving_rgs) |rgi| {
                    const cm = pl.row_groups[rgi].columns[fc];
                    if (phys == 1 and cm.null_count > 0) width = 8;
                    if (!cm.has_dict_offset or cm.total_compressed_size > 2 *| cm.num_values) {
                        if (!keys.include(se, cm)) compact = false;
                    }
                    const size = std.math.cast(usize, cm.total_compressed_size) orelse ChunkPages.window;
                    window = @max(window, @min(size, ChunkPages.window));
                };
            }
            if (!compact) {
                const remaining = accounting.AccountingAllocator.remaining(alloc);
                break :eligible total_rows > (remaining -| window) / width;
            }
            break :eligible true;
        },
    };
    if (streaming) {
        if (ncols != 1) return error.Domain;
        if (total_rows > std.math.maxInt(i64)) return error.Length;
        const first = first_leaf[plans[0].selected_cols[0]];
        var agg = NumericScan{ .session = session, .floating = first.phys_type == 4 or first.phys_type == 5 };
        defer agg.groups.deinit(alloc);
        var scratch: []u8 = &.{};
        defer alloc.free(scratch);
        var sum: FloatSum = undefined;
        if (mode == .fields) {
            agg.fields = mode.fields;
            // A selected integer sum never needs a validity count.
            agg.reduction = if (!agg.floating and mode.fields.selected and mode.fields.list.mask == 1) .sum else .stats;
            if (mode.fields.above) |limit| {
                agg.filter = .gt;
                agg.int_limit = limit;
                agg.real_limit = @floatFromInt(limit);
            }
        }
        if (mode == .predicate) {
            agg.int_limit = mode.predicate.limit;
            agg.real_limit = @floatFromInt(mode.predicate.limit);
            agg.reduction = switch (mode.predicate.op) {
                .above => .{ .compare = .gt },
                .filtered, .valid => .sum,
                else => unreachable,
            };
            if (mode.predicate.op == .filtered) agg.filter = .gt;
        }
        if (mode == .auto_sum) {
            agg.sum_i32 = first.phys_type == 1;
            agg.reduction = if (agg.sum_i32) .sum else .stats;
        }
        if (agg.floating and (mode == .auto_sum or mode == .fields)) {
            sum = if (first.phys_type == 4) .{ .single = .{} } else .{ .double = .{} };
            agg.column_sum = &sum;
        }
        for (plans) |pl| {
            const fc = pl.selected_cols[0];
            const se = pl.leaf_cols[fc];
            if (se.is_decimal or (se.phys_type != 1 and se.phys_type != 2 and se.phys_type != 4 and se.phys_type != 5)) return error.Unsupported;
            if (se.phys_type != first.phys_type or se.is_date != first.is_date) return error.Type;
            for (pl.surviving_rgs) |rgi| {
                try session.vm.checkCancelled();
                const cm = pl.row_groups[rgi].columns[fc];
                if (cm.phys_type != se.phys_type) return error.Parse;
                if (cm.num_values == 0 or agg.exactStat(se, cm)) continue;
                if (agg.reduction == null) {
                    var keys: NumericScan.KeyRange = .{};
                    agg.small_base = if (keys.include(se, cm)) keys.lo else null;
                }
                const original = agg.reduction;
                defer agg.reduction = original;
                if (original != null and original.? == .stats and agg.filter == null and agg.useIntegerStats(se, cm)) {
                    if (mode == .fields and !mode.fields.list.needsSum()) continue;
                    agg.reduction = .sum;
                }
                var stream = try pl.input.pages(cm, &scratch);
                defer if (scratch.len > ChunkPages.window) {
                    alloc.free(scratch);
                    scratch = &.{};
                };
                try @call(.never_inline, decodeColumnChunk, .{ alloc, heap, null, &stream, se, cm, ChunkTarget{ .numeric = &agg }, 0, null });
            }
        }
        if (agg.column_sum) |cs| {
            return if (first.phys_type == 4) agg.floatResult(true, cs.single.finish(), total_rows) else agg.floatResult(false, cs.double.finish(), total_rows);
        }
        if (mode == .fields) {
            const rows = if (mode.fields.selected) @as(usize, @intCast(agg.count)) else total_rows;
            return @import("verbs.zig").packStats(heap, mode.fields.list, .{ .sum = agg.integer, .min = agg.imin, .max = agg.imax, .valid = agg.count }, rows);
        }
        if (mode == .auto_sum) return heap.intValue(if (agg.count == total_rows) agg.integer else value_mod.int_null);
        if (mode == .predicate) return heap.intValue(agg.integer);
        return agg.finishCounts(try schemaToKiwiDType(first));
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
            const name = try std.mem.concat(alloc, u8, &.{ session.symbols.nameOf(kslots[i]), "_is_null" });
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

    const sym_done = if (comptime morsel_mod.supported) try alloc.alloc(bool, ncols) else &[_]bool{};
    defer if (comptime morsel_mod.supported) alloc.free(sym_done);
    if (comptime morsel_mod.supported) @memset(sym_done, false);

    if (comptime morsel_mod.supported) {
        if (session.pool) |mpool| {
            if (total_rows >= 32_768 and mpool.workerCount() > 1) {
                try decodeSymColsParallel(session, mpool, plans, vslots, ncols, sym_done);
            }
            var rem_cols: usize = 0;
            for (0..ncols) |oc| {
                if (!sym_done[oc]) rem_cols += 1;
            }
            if (rem_cols == 0) {
                return finishTable(heap, keys, vals, vslots, ncols);
            }
            if (total_rows >= 32_768 and (rem_cols >= 2 or total_rgs >= 2)) {
                const worker_alloc = accounting.AccountingAllocator.workerAllocator(alloc);
                const str_chunks_par: []StrChunkBuf = if (num_str_cols > 0)
                    try worker_alloc.alloc(StrChunkBuf, num_str_cols * total_rgs)
                else
                    &.{};
                for (str_chunks_par) |*sc| sc.* = .{};
                defer if (str_chunks_par.len > 0) {
                    for (str_chunks_par) |*sc| sc.deinit(worker_alloc);
                    worker_alloc.free(str_chunks_par);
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
                                const pl = &self.plans[t.file_idx];
                                const fc = pl.selected_cols[t.out_c];
                                decodeStrChunkFromInput(accounting.AccountingAllocator.workerAllocator(self.alloc), pl, fc, t.rg_idx, &self.str_chunks[t.str_slot]) catch |e| {
                                    if (self.first_err.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) self.err_val = e;
                                    return;
                                };
                                continue;
                            }
                            if (self.retries[t.out_c].load(.acquire) != 0) continue;
                            var local_retry = false;
                            if (t.file_idx == std.math.maxInt(usize)) {
                                decodeColAcrossPlans(accounting.AccountingAllocator.workerAllocator(self.alloc), null, null, self.plans, t.out_c, &self.vslots[t.out_c], &local_retry) catch |e| {
                                    if (self.first_err.cmpxchgStrong(0, 1, .acq_rel, .monotonic) == null) self.err_val = e;
                                    return;
                                };
                                if (local_retry) self.retries[t.out_c].store(1, .release);
                            } else {
                                const pl = &self.plans[t.file_idx];
                                const fc = pl.selected_cols[t.out_c];
                                decodeChunkFromInput(accounting.AccountingAllocator.workerAllocator(self.alloc), null, null, pl, fc, t.rg_idx, &self.vslots[t.out_c], t.row_offset, &local_retry) catch |e| {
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
                            decodeColAcrossPlans(self.alloc, self.heap, self.symbols, self.plans, out_c, &self.vslots[out_c], null) catch |e| {
                                if (self.main_err == null) self.main_err = e;
                                self.first_err.store(1, .release);
                                break;
                            };
                        }
                    }
                };

                var tasks: std.ArrayListUnmanaged(ParTask) = .empty;
                defer tasks.deinit(alloc);
                var main_cols: std.ArrayListUnmanaged(usize) = .empty;
                defer main_cols.deinit(alloc);

                for (0..ncols) |out_c| {
                    if (sym_done[out_c]) continue;
                    const dt = vslots[out_c].asObj().dtype;
                    if (dt == .sym) {
                        try main_cols.append(alloc, out_c);
                    } else if (dt == .bit) {
                        try tasks.append(alloc, .{ .out_c = out_c, .file_idx = std.math.maxInt(usize), .rg_idx = 0, .row_offset = 0, .str_slot = std.math.maxInt(usize) });
                    } else {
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
                                    .str_slot = if (dt == .val) sbase + rg_seq else std.math.maxInt(usize),
                                });
                                off += @intCast(pl.row_groups[rgi].num_rows);
                                rg_seq += 1;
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
                        @min(morsel_mod.default_max_workers, @max(1, accounting.AccountingAllocator.remaining(alloc) / (8 << 20))),
                        @ptrCast(&ctx),
                        ParCtx.runTask,
                        if (has_main) @ptrCast(&ctx) else null,
                        if (has_main) ParCtx.runMain else null,
                    );
                    if (ctx.main_err) |e| return e;
                    if (ctx.first_err.load(.acquire) != 0) return ctx.err_val;

                    for (0..ncols) |out_c| {
                        if (sym_done[out_c]) continue;
                        const sbase = col_str_base[out_c];
                        if (sbase != std.math.maxInt(usize)) {
                            const sa_val = try stitchStrChunks(heap, total_rows, str_chunks_par[sbase .. sbase + total_rgs]);
                            // Drop this column's scratch before allocating the next result.
                            for (str_chunks_par[sbase .. sbase + total_rgs]) |*ch| {
                                ch.deinit(worker_alloc);
                                ch.* = .{};
                            }
                            heap.release(vslots[out_c]);
                            vslots[out_c] = sa_val;
                        } else if (retries[out_c].load(.acquire) != 0) {
                            const old_d: *DenseHeader = @fieldParentPtr("header", vslots[out_c].asObj());
                            const widened = try array_mod.initDense(heap, .i64, old_d.len);
                            heap.release(vslots[out_c]);
                            vslots[out_c] = widened;
                            try decodeColAcrossPlans(alloc, heap, &session.symbols, plans, out_c, &vslots[out_c], null);
                        }
                    }

                    return finishTable(heap, keys, vals, vslots, ncols);
                }
            }
        }
    }

    for (0..ncols) |out_c| {
        if ((comptime morsel_mod.supported) and sym_done[out_c]) continue;
        var text: ?*heap_mod.StringArray = null;
        var buf: StrChunkBuf = .{};
        defer buf.bytes.deinit(alloc);
        if (col_str_base[out_c] != std.math.maxInt(usize)) {
            // Reserve a bounded hint only. Repeated dictionary entries can
            // expand beyond the encoded size, and metadata may be missing.
            var hint: usize = 0;
            for (plans) |pl| {
                const fc = pl.selected_cols[out_c];
                for (pl.surviving_rgs) |rgi| {
                    const cm = pl.row_groups[rgi].columns[fc];
                    hint +|= std.math.cast(usize, cm.total_uncompressed_size) orelse 0;
                }
            }
            try buf.bytes.ensureTotalCapacityPrecise(alloc, @min(hint, 64 * 1024 * 1024));
            try session.vm.checkCancelled();
            const sa = try heap.allocStringArray(total_rows, 0);
            text = sa;
            heap.release(vslots[out_c]);
            vslots[out_c] = Value.obj(&sa.header);
        }
        var row_offset: usize = 0;
        for (plans) |*pl| {
            const fc = pl.selected_cols[out_c];
            for (pl.surviving_rgs) |rgi| {
                try session.vm.checkCancelled();
                const rg = pl.row_groups[rgi];
                const rows: usize = @intCast(rg.num_rows);
                if (text) |sa| {
                    buf.offs = sa.offsets[row_offset..][0 .. rows + 1];
                    try decodeStrChunkFromInput(alloc, pl, fc, rgi, &buf);
                } else {
                    try decodeChunkFromInput(alloc, heap, &session.symbols, pl, fc, rgi, &vslots[out_c], row_offset, null);
                }
                row_offset += rows;
            }
        }
        if (text) |sa| sa.bytes = try buf.bytes.toOwnedSlice(alloc);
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
    try decodePlainPage(heap, &s.symbols, data, se, &.{
        .values = "\x00\x00\x00\x00\x01\x00\x00\x00x",
        .bitmap = &.{0b1001},
        .non_null = 2,
    }, 62, 4);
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

test "Snappy COPY_1 and COPY_2 share short offsets and reject truncated tails" {
    const alloc = std.testing.allocator;
    // One literal, a two-byte offset, then a one-byte offset at end of input.
    const input = "\x0c\x0cabcd\x0e\x04\x00\x01\x04";
    const dec = try decompressSnappy(alloc, input);
    defer alloc.free(dec);
    try std.testing.expectEqualStrings("abcdabcdabcd", dec);
    try std.testing.expectError(error.Parse, decompressSnappy(alloc, input[0..8]));
    try std.testing.expectError(error.Parse, decompressSnappy(alloc, input[0..10]));
}

test "Parquet memory chunks respect declared boundaries and reject incomplete columns" {
    const alloc = std.testing.allocator;
    const input = ParquetInput{ .mem = "PAR1abcdef" };
    const cm = ColMeta{ .data_page_offset = 6, .has_dict_offset = true, .dict_page_offset = 4, .total_compressed_size = 4, .num_values = 1 };
    var scratch: []u8 = &.{};
    try std.testing.expectEqualStrings("abcd", (try input.pages(cm, &scratch)).bytes);
    try std.testing.expectError(error.Parse, input.pages(.{ .data_page_offset = -1 }, &scratch));
    var buf: StrChunkBuf = .{};
    defer buf.deinit(alloc);
    var empty: ChunkPages = .{};
    try std.testing.expectError(error.Parse, decodeStrColumnChunk(alloc, &empty, .{}, cm, 1, &buf));
}

test "single-run validity borrows only real bits and mixed runs remain valid" {
    const a = std.testing.allocator;
    var page = DataPage{ .non_null = 11 };
    defer page.deinit(a);
    try page.levelsFrom(a, &.{ 5, 0x7f, 0xfd }, 11, false);
    try std.testing.expectEqual(@as(usize, 9), page.non_null);
    try std.testing.expect(page.expanded == null);
    try std.testing.expect(!page.valid(7) and page.valid(8) and !page.valid(9) and page.valid(10));
    var mixed = DataPage{ .non_null = 11 };
    defer mixed.deinit(a);
    try mixed.levelsFrom(a, &.{ 6, 0, 3, 0xff }, 11, false);
    try std.testing.expectEqual(@as(usize, 8), mixed.non_null);
    try std.testing.expect(!mixed.valid(2) and mixed.valid(3));
    var short = DataPage{ .non_null = 11 };
    try std.testing.expectError(error.Parse, short.levelsFrom(a, &.{ 5, 0xff }, 11, false));
}

test "delta pages require the destination value count before writing" {
    var dst = [_]i64{ 41, 42 };
    var pos: usize = 0;
    try std.testing.expectError(error.Parse, decodeDelta(std.testing.allocator, &.{ 128, 1, 1, 3, 0 }, &pos, &dst));
    try std.testing.expectEqualSlices(i64, &.{ 41, 42 }, &dst);
}

test "large numeric dictionary scratch leaves room for keys and packed tail" {
    const pages = @import("parquet_plain.zig");
    const a = std.testing.allocator;
    const n: usize = 70_003;
    const raw = try a.alloc(u8, 4 + 8 * n);
    defer a.free(raw);
    @memset(raw[0..4], 0);
    for (0..n) |i| std.mem.writeInt(u64, raw[4 + i * 8 ..][0..8], i % 7, .little);
    const dst = try a.alloc(u8, pages.dictionaryCapacity(raw.len, n, 2));
    defer a.free(dst);
    var parts: [2]usize = undefined;
    const used = pages.dictionary(raw.ptr, raw.len, n, 2, dst.ptr, dst.len, false, &parts);
    try std.testing.expect(used > 0);
    try std.testing.expectEqualSlices(usize, &.{ 7, 56 }, &parts);
    try std.testing.expectEqualSlices(u8, raw[4..60], dst[0..56]);
    try std.testing.expectEqual(@as(u8, 3), dst[60]);
    const ids = try a.alloc(u32, n);
    defer a.free(ids);
    try decodeRleBitPacked(dst[61..used], 3, ids);
    for (ids, 0..) |id, i| try std.testing.expectEqual(@as(u32, @intCast(i % 7)), id);
}

test "wide delta exception changes miniblocks, including partial tails" {
    const pages = @import("parquet_plain.zig");
    var values: [385]i64 = undefined;
    var out: [385]i64 = undefined;
    var data: [850]u8 = undefined;
    for (16..33) |width| {
        for ([_]usize{ 1, 31, 32, 33, 128, 129, 351, 383 }) |jump| {
            const n = jump + 2;
            for (values[0..n], 0..) |*v, i| {
                v.* = @intCast(i * 100);
                if (i >= jump) v.* += (@as(i64, 1) << @intCast(width)) - 1;
            }
            const used = pages.delta(std.mem.sliceAsBytes(values[0..n]), &data).?;
            try std.testing.expectEqual(@as(u8, if (width == 16) 1 else 4), data[2]);
            var pos: usize = 0;
            _ = try decodeDelta(std.testing.allocator, data[0..used], &pos, out[0..n]);
            try std.testing.expectEqualSlices(i64, values[0..n], out[0..n]);
            try std.testing.expectEqual(used, pos);
            pos = 0;
            try std.testing.expectError(error.Parse, decodeDelta(std.testing.allocator, data[0 .. used - 1], &pos, out[0..n]));
        }
    }
}

test "numeric dictionary mixes repeated and literal IDs up to 14 bits" {
    const pages = @import("parquet_plain.zig");
    const a = std.testing.allocator;
    const n: usize = 131_079;
    const raw = try a.alloc(u8, 4 + 8 * n);
    defer a.free(raw);
    @memset(raw[0..4], 0);
    const dst = try a.alloc(u8, pages.dictionaryCapacity(raw.len, n, 2));
    defer a.free(dst);
    const ids = try a.alloc(u32, n);
    defer a.free(ids);
    for (0..n) |i| {
        const key: usize = if (i < 1025) 0 else if (i >= 11000) 999 else (i - 1025) % 9000;
        std.mem.writeInt(u64, raw[4 + i * 8 ..][0..8], key, .little);
    }
    var parts: [2]usize = undefined;
    const used = pages.dictionary(raw.ptr, raw.len, n, 2, dst.ptr, dst.len, false, &parts);
    try std.testing.expect(used > 0);
    try std.testing.expectEqual(@as(usize, 9000), parts[0]);
    const start = parts[1] + 4;
    try std.testing.expectEqual(@as(u8, 14), dst[start]);
    var pos: usize = start + 1;
    try std.testing.expectEqual(@as(u64, 2052), try readUvarint(dst[0..used], &pos));
    try decodeRleBitPacked(dst[start + 1 .. used], 14, ids);
    for (ids, 0..) |id, i| try std.testing.expectEqual(std.mem.readInt(u64, raw[4 + i * 8 ..][0..8], .little), id);
}

test "hybrid runs bound repeated and literal lengths before decoding" {
    var pos: usize = 0;
    const bytes = &[_]u8{ 6, 4, 3, 1, 2, 3 };
    const run = try HybridRun.next(bytes, &pos, 3);
    try std.testing.expectEqual(@as(usize, 3), run.count);
    try std.testing.expectEqual(@as(u32, 4), run.value);
    const literal = try HybridRun.next(bytes, &pos, 3);
    try std.testing.expectEqualSlices(u8, bytes[3..], literal.literals);
    try std.testing.expectEqual(bytes.len, pos);
    var out: [9]u32 = undefined;
    try std.testing.expectError(error.Parse, decodeRleBitPacked(bytes[0..5], 3, &out));
    try std.testing.expectError(error.Parse, decodeRleBitPacked(&.{ 0, 0 }, 3, &out));
    try std.testing.expectError(error.Parse, decodeRleBitPacked(&.{2}, 3, &out));
    try decodeRleBitPacked(&.{}, 0, &out);
    try std.testing.expectEqualSlices(u32, &@as([9]u32, @splat(0)), &out);
}

test "encoded counts preserve first null across mixed runs and reject invalid IDs" {
    if (comptime builtin.os.tag == .freestanding) return;
    const sess = try Session.create(std.testing.allocator, .{});
    defer sess.destroy();
    var agg = NumericScan{ .session = sess, .floating = false };
    defer agg.groups.deinit(sess.allocator);
    var entries = [_]i64{ 5, 3, 5, 8 };
    const dict = DictStorage{ .i64s = &entries };
    const se = SchemaElem{ .phys_type = 2 };
    // Three 3s followed by 5, 8, 5, 5. A null falls within the first run.
    const page = DataPage{ .values = &.{ 2, 6, 1, 3, 0x2c, 0 }, .non_null = 7, .bitmap = &.{0xfd} };
    try agg.consume(&page, 8, se, &dict, 8);
    try std.testing.expectEqualSlices(i64, &.{ 3, value_mod.int_null, 5, 8 }, std.mem.bytesAsSlice(i64, std.mem.sliceAsBytes(agg.groups.keys())));
    try std.testing.expectEqualSlices(i64, &.{ 3, 1, 3, 1 }, agg.groups.values());
    const bad = DataPage{ .values = &.{ 3, 2, 4 }, .non_null = 1 };
    try std.testing.expectError(error.Index, agg.consume(&bad, 1, se, &dict, 8));
}

test "scalar definition levels count mixed runs without allocating or counting padding" {
    var page = DataPage{ .non_null = 15 };
    try page.levelsFrom(std.testing.failing_allocator, &.{ 6, 0, 3, 0x55, 4, 1, 3, 0xfd }, 15, true);
    try std.testing.expectEqual(@as(usize, 7), page.non_null);
    try std.testing.expectError(error.Parse, page.levelsFrom(std.testing.failing_allocator, &.{ 6, 0, 3 }, 11, true));
}

test "LZ4 raw overlapping repeats and truncated matches" {
    const alloc = std.testing.allocator;
    // Two literal bytes, then 32 bytes copied from a distance of two.
    const packet = [_]u8{ 0x2f, 'a', 'b', 2, 0, 13, 0x50, '1', '2', '3', '4', '5' };
    const out = try decompressLz4Raw(alloc, &packet, 39);
    defer alloc.free(out);
    try std.testing.expectEqualStrings("ababababababababababababababababab12345", out);
    try std.testing.expectError(error.Parse, decompressLz4Raw(alloc, &packet, 38));
    try std.testing.expectError(error.Parse, decompressLz4Raw(alloc, packet[0..4], 39));
}

test "GZIP decode without libz handles concatenated members and rejects wrong lengths" {
    const a = std.testing.allocator;
    const frame = "\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\x13\xcb\xce\x2c\xcf\x54\xc8\xa6\x2d\x01\x00\x55\x12\xc7\x7f\x64\x00\x00\x00";
    var bad_crc = frame.*;
    bad_crc[frame.len - 8] ^= 1;
    try std.testing.expectError(error.Parse, decompressGzipWith(a, &bad_crc, 100, &.{}));
    const bytes = try decompressGzipWith(a, frame ++ frame, 200, &.{});
    defer a.free(bytes);
    try std.testing.expectEqual(200, bytes.len);
    for (0..40) |i| try std.testing.expectEqualStrings("kiwi ", bytes[i * 5 ..][0..5]);
    try std.testing.expectError(error.Parse, decompressGzipWith(a, frame, 99, &.{}));
    try std.testing.expectError(error.Parse, decompressGzipWith(a, frame, 101, &.{}));
    try std.testing.expectError(error.Parse, decompressGzipWith(a, frame[0..15], 100, &.{}));
}

test "ordered counts preserve insertion order and avoid long clusters for structured keys" {
    const a = std.testing.allocator;
    for (0..3) |kind| {
        var map: OrderedCountsMap = .{};
        defer map.deinit(a);
        for (0..2) |pass| {
            for (0..4096) |i| {
                const key: u64 = switch (kind) {
                    0 => @as(u64, i) << 48,
                    1 => @bitCast(@as(f64, @floatFromInt(i))),
                    else => 1_700_000_000_000_000_000 + @as(u64, i) * 1_000_000_000,
                };
                var fresh = false;
                try std.testing.expectEqual(i, try map.getOrPutZero(a, key, &fresh));
                try std.testing.expectEqual(pass == 0, fresh);
                try std.testing.expect(map.contains(key));
            }
        }
        // A structural bound avoids timing-sensitive assertions in CI.
        var run: usize = 0;
        for (map.slots) |slot| {
            run = if (slot == OrderedCountsMap.empty) 0 else run + 1;
            try std.testing.expect(run < 128);
        }
    }
}

test "RLE Boolean payload length in both Parquet page versions" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    // Compact Thrift headers for eight required values and six payload bytes.
    const v1 = [_]u8{ 0x15, 0, 0x15, 12, 0x15, 12, 0x2c, 0x15, 16, 0x15, 6, 0x15, 6, 0x15, 6, 0, 0 };
    const v2 = [_]u8{ 0x15, 6, 0x15, 12, 0x15, 12, 0x5c, 0x15, 16, 0x15, 0, 0x15, 16, 0x15, 6, 0x15, 0, 0x15, 0, 0, 0 };
    inline for (.{ v1, v2 }) |header| {
        var data = header ++ [_]u8{ 2, 0, 0, 0, 3, 0xa5 };
        var col = try array_mod.initDense(&s.heap, .bit, 8);
        defer s.heap.release(col);
        const dst: *DenseHeader = @fieldParentPtr("header", col.asObj());
        @memset(dst.payloadMut(.bit), 0);
        const se = SchemaElem{ .phys_type = 0, .repetition = 0 };
        const cm = ColMeta{ .phys_type = 0, .num_values = 8 };
        var pages = ChunkPages{ .bytes = &data };
        try decodeColumnChunk(s.allocator, &s.heap, null, &pages, se, cm, .{ .column = &col }, 0, null);
        try std.testing.expectEqual(@as(u64, 0xa5), dst.payloadConst(.bit)[0]);
        for ([_]u8{ 1, 3 }) |bad| {
            data[header.len] = bad;
            pages.bytes = &data;
            try std.testing.expectError(error.Parse, decodeColumnChunk(s.allocator, &s.heap, null, &pages, se, cm, .{ .column = &col }, 0, null));
        }
    }
}

test "Snappy word copies match bytewise expansion across overlaps and tails" {
    const alloc = std.testing.allocator;
    // Literal prefix + COPY_2 or COPY_4 + optional literal suffix. Every
    // output fits a one-byte length. Include distances just below the fast path.
    for ([_]u8{ 2, 3 }) |tag| {
        for ([_]usize{ 1, 8, 15, 16, 17, 23, 31, 32 }) |distance| {
            for (1..65) |len| {
                for ([_]usize{ 0, 7, 15 }) |tail| {
                    var src: [56]u8 = undefined;
                    var expected: [111]u8 = undefined;
                    const size = distance + len + tail;
                    src[0] = @intCast(size);
                    src[1] = @intCast((distance - 1) << 2);
                    for (0..distance) |i| expected[i] = @intCast(i + 1);
                    @memcpy(src[2..][0..distance], expected[0..distance]);
                    var pos = 2 + distance;
                    src[pos] = @as(u8, @intCast((len - 1) << 2)) | tag;
                    pos += 1;
                    std.mem.writeInt(u32, src[pos..][0..4], @intCast(distance), .little);
                    pos += if (tag == 2) @as(usize, 2) else 4;
                    for (0..len) |i| expected[distance + i] = expected[i];
                    if (tail > 0) {
                        src[pos] = @intCast((tail - 1) << 2);
                        pos += 1;
                        @memset(src[pos..][0..tail], 0xee);
                        @memset(expected[distance + len .. size], 0xee);
                        pos += tail;
                    }
                    const got = try decompressSnappy(alloc, src[0..pos]);
                    defer alloc.free(got);
                    try std.testing.expectEqualSlices(u8, expected[0..size], got);
                }
            }
        }
    }
}

fn checkStringHandoff(backing: std.mem.Allocator, groups: usize) !void {
    var acct = accounting.AccountingAllocator.init(backing);
    const alloc = acct.allocator();
    var heap = Heap.init(alloc, 0);
    defer heap.deinit();
    var chunks = [_]StrChunkBuf{ .{}, .{} };
    defer for (&chunks) |*ch| ch.deinit(alloc);
    for (chunks[0..groups]) |*ch| {
        ch.offs = try alloc.dupe(u32, &.{ 0, 0, 3 });
        try ch.bytes.appendSlice(alloc, "a\x00b");
    }
    const original = chunks[0].offs.ptr;
    const result = try stitchStrChunks(&heap, groups * 2, chunks[0..groups]);
    defer heap.release(result);
    const sa: *heap_mod.StringArray = @fieldParentPtr("header", result.asObj());
    if (groups == 1) {
        try std.testing.expect(sa.offsets.ptr == original);
        try std.testing.expectEqual(0, chunks[0].offs.len);
        try std.testing.expectEqual(0, chunks[0].bytes.capacity);
    }
    for (0..groups) |i| {
        try std.testing.expectEqualStrings("", sa.sliceAt(i * 2));
        try std.testing.expectEqualStrings("a\x00b", sa.sliceAt(i * 2 + 1));
    }
}

test "parallel text transfers one group's storage and rebases multiple groups under allocation failure" {
    for (1..3) |groups| try std.testing.checkAllAllocationFailures(std.testing.allocator, checkStringHandoff, .{groups});
}
