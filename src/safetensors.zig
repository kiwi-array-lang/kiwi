const std = @import("std");
const builtin = @import("builtin");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const compile_mod = @import("compile.zig");
const morsel_mod = @import("morsel.zig");
const render_mod = @import("render.zig");
const session_mod = @import("session.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const DType = heap_mod.DType;
const DenseHeader = heap_mod.DenseHeader;
const Session = session_mod.Session;

const max_header_bytes: usize = 100 * 1024 * 1024;

const TensorEntry = struct {
    name: []const u8,
    dtype: DType,
    disk_elem_bytes: usize,
    ndim: u8,
    dims: [heap_mod.max_rank]usize,
    elem_count: usize,
    begin: usize,
    end: usize,
};

noinline fn parseStDType(s: []const u8) ?struct { dt: DType, disk_eb: usize } {
    if (std.mem.eql(u8, s, "F32")) return .{ .dt = .f32, .disk_eb = 4 };
    if (std.mem.eql(u8, s, "F16")) return .{ .dt = .f16, .disk_eb = 2 };
    if (std.mem.eql(u8, s, "BF16")) return .{ .dt = .bf16, .disk_eb = 2 };
    if (std.mem.eql(u8, s, "F64")) return .{ .dt = .f64, .disk_eb = 8 };
    if (std.mem.eql(u8, s, "I32")) return .{ .dt = .i32, .disk_eb = 4 };
    if (std.mem.eql(u8, s, "I64")) return .{ .dt = .i64, .disk_eb = 8 };
    if (std.mem.eql(u8, s, "I16")) return .{ .dt = .i16, .disk_eb = 2 };
    if (std.mem.eql(u8, s, "I8")) return .{ .dt = .i8, .disk_eb = 1 };
    if (std.mem.eql(u8, s, "U8")) return .{ .dt = .u8, .disk_eb = 1 };
    if (std.mem.eql(u8, s, "BOOL")) return .{ .dt = .bit, .disk_eb = 1 };
    return null;
}

const StTok = union(enum) {
    object_begin,
    object_end,
    array_begin,
    array_end,
    string: []const u8,
    number: []const u8,
    scalar,
    end_of_document,
};

noinline fn nextStToken(scanner: *std.json.Scanner, arena: std.mem.Allocator, scratch: *std.ArrayListUnmanaged(u8)) KError!StTok {
    scratch.clearRetainingCapacity();
    while (true) {
        const tok = scanner.next() catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.Parse;
        switch (tok) {
            .partial_string => |s| try render_mod.putBytes(scratch, arena, s),
            inline .partial_string_escaped_1, .partial_string_escaped_2, .partial_string_escaped_3, .partial_string_escaped_4 => |b| {
                try render_mod.putBytes(scratch, arena, &b);
            },
            .string => |s| {
                if (scratch.items.len == 0) {
                    const dup = arena.dupe(u8, s) catch return error.OutOfMemory;
                    return .{ .string = dup };
                }
                try render_mod.putBytes(scratch, arena, s);
                const dup = arena.dupe(u8, scratch.items) catch return error.OutOfMemory;
                return .{ .string = dup };
            },
            .number => |s| return .{ .number = s },
            .object_begin => return .object_begin,
            .object_end => return .object_end,
            .array_begin => return .array_begin,
            .array_end => return .array_end,
            .true, .false, .null => return .scalar,
            .end_of_document => return .end_of_document,
            else => unreachable,
        }
    }
}

noinline fn skipStValue(first: StTok, scanner: *std.json.Scanner, arena: std.mem.Allocator, scratch: *std.ArrayListUnmanaged(u8)) KError!void {
    switch (first) {
        .string, .number, .scalar => return,
        .array_begin => {
            while (true) {
                const t = try nextStToken(scanner, arena, scratch);
                if (t == .array_end) return;
                try skipStValue(t, scanner, arena, scratch);
            }
        },
        .object_begin => {
            var seen = compile_mod.BorrowedNames.init(arena);
            var n_keys: u32 = 0;
            while (true) {
                const k = try nextStToken(scanner, arena, scratch);
                if (k == .object_end) return;
                if (k != .string) return error.Parse;
                if ((try seen.id(k.string)) < n_keys) return error.Parse;
                n_keys += 1;
                const v = try nextStToken(scanner, arena, scratch);
                try skipStValue(v, scanner, arena, scratch);
            }
        },
        else => return error.Parse,
    }
}

noinline fn parseStNonNegInt(tok: StTok) KError!usize {
    if (tok != .number or !std.json.isNumberFormattedLikeAnInteger(tok.number)) return error.Parse;
    const v = std.fmt.parseInt(i64, tok.number, 10) catch return error.Parse;
    if (v < 0) return error.Parse;
    return std.math.cast(usize, v) orelse error.OutOfMemory;
}

noinline fn parseTensorObject(
    name: []const u8,
    scanner: *std.json.Scanner,
    arena: std.mem.Allocator,
    scratch: *std.ArrayListUnmanaged(u8),
    data_cap: usize,
) KError!TensorEntry {
    var seen_keys = compile_mod.BorrowedNames.init(arena);
    var n_seen: u32 = 0;
    var dtype_str: ?[]const u8 = null;
    var has_shape = false;
    var shape_rank_overflow = false;
    var ndim: usize = 0;
    var dims: [heap_mod.max_rank]usize = @splat(0);
    var offsets: ?[2]usize = null;

    while (true) {
        const kt = try nextStToken(scanner, arena, scratch);
        if (kt == .object_end) break;
        if (kt != .string) return error.Parse;
        if ((try seen_keys.id(kt.string)) < n_seen) return error.Parse;
        n_seen += 1;

        const vt = try nextStToken(scanner, arena, scratch);
        if (std.mem.eql(u8, kt.string, "dtype")) {
            if (vt != .string) return error.Parse;
            dtype_str = vt.string;
        } else if (std.mem.eql(u8, kt.string, "shape")) {
            if (vt != .array_begin) return error.Parse;
            has_shape = true;
            while (true) {
                const dt = try nextStToken(scanner, arena, scratch);
                if (dt == .array_end) break;
                const d = try parseStNonNegInt(dt);
                if (ndim < heap_mod.max_rank) {
                    dims[ndim] = d;
                } else {
                    shape_rank_overflow = true;
                }
                ndim += 1;
            }
        } else if (std.mem.eql(u8, kt.string, "data_offsets")) {
            if (vt != .array_begin) return error.Parse;
            const b = try parseStNonNegInt(try nextStToken(scanner, arena, scratch));
            const e = try parseStNonNegInt(try nextStToken(scanner, arena, scratch));
            if ((try nextStToken(scanner, arena, scratch)) != .array_end) return error.Parse;
            offsets = .{ b, e };
        } else {
            try skipStValue(vt, scanner, arena, scratch);
        }
    }

    const dt_raw = dtype_str orelse return error.Parse;
    const dt_info = parseStDType(dt_raw) orelse return error.Unsupported;
    if (!has_shape) return error.Parse;
    if (shape_rank_overflow) return error.Rank;

    var elem_count: usize = 1;
    for (dims[0..ndim]) |d| {
        elem_count = std.math.mul(usize, elem_count, d) catch return error.OutOfMemory;
    }
    const offs = offsets orelse return error.Parse;
    const begin = offs[0];
    const end = offs[1];
    if (end < begin or end > data_cap) return error.Parse;
    const expected_bytes = std.math.mul(usize, elem_count, dt_info.disk_eb) catch return error.OutOfMemory;
    if (end - begin != expected_bytes) return error.Parse;

    return .{
        .name = name,
        .dtype = dt_info.dt,
        .disk_elem_bytes = dt_info.disk_eb,
        .ndim = @intCast(ndim),
        .dims = dims,
        .elem_count = elem_count,
        .begin = begin,
        .end = end,
    };
}

noinline fn collectSelectedEntries(
    arena: std.mem.Allocator,
    header_json: []const u8,
    data_cap: usize,
    names_filter: ?[]const []const u8,
) KError![]TensorEntry {
    var scanner = std.json.Scanner.initCompleteInput(arena, header_json);
    defer scanner.deinit();
    var scratch = std.ArrayListUnmanaged(u8).empty;

    if ((try nextStToken(&scanner, arena, &scratch)) != .object_begin) return error.Parse;

    var all_entries = std.ArrayListUnmanaged(TensorEntry).empty;
    var seen_names = compile_mod.BorrowedNames.init(arena);
    var entry_for_id = std.ArrayListUnmanaged(usize).empty;

    while (true) {
        const kt = try nextStToken(&scanner, arena, &scratch);
        if (kt == .object_end) break;
        if (kt != .string) return error.Parse;
        const id = try seen_names.id(kt.string);
        if (id < entry_for_id.items.len) return error.Parse;

        const vt = try nextStToken(&scanner, arena, &scratch);
        if (std.mem.eql(u8, kt.string, "__metadata__")) {
            entry_for_id.append(arena, std.math.maxInt(usize)) catch return error.OutOfMemory;
            try skipStValue(vt, &scanner, arena, &scratch);
            continue;
        }
        if (vt != .object_begin) return error.Parse;
        entry_for_id.append(arena, all_entries.items.len) catch return error.OutOfMemory;
        const entry = try parseTensorObject(kt.string, &scanner, arena, &scratch, data_cap);
        all_entries.append(arena, entry) catch return error.OutOfMemory;
    }

    if ((try nextStToken(&scanner, arena, &scratch)) != .end_of_document) return error.Parse;

    if (names_filter) |wants| {
        const out = arena.alloc(TensorEntry, wants.len) catch return error.OutOfMemory;
        for (wants, 0..) |w, oi| {
            const id = seen_names.table.lookup(w) orelse return error.Domain;
            const idx = entry_for_id.items[id];
            if (idx == std.math.maxInt(usize)) return error.Domain;
            out[oi] = all_entries.items[idx];
        }
        return out;
    }
    return all_entries.items;
}

noinline fn decodeScalarBytes(heap: *heap_mod.Heap, dt: DType, raw: []const u8) KError!Value {
    return switch (dt) {
        .bit => Value.fromBool(raw[0] != 0),
        .u8 => Value.char(raw[0]),
        .i8 => Value.inlineInt(@as(i8, @bitCast(raw[0]))),
        .i16 => Value.inlineInt(@as(i16, @bitCast(std.mem.readInt(u16, raw[0..2], .little)))),
        .i32 => Value.inlineInt(@as(i32, @bitCast(std.mem.readInt(u32, raw[0..4], .little)))),
        .i64 => heap.intValue(@as(i64, @bitCast(std.mem.readInt(u64, raw[0..8], .little)))),
        .f16 => Value.float32(@floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[0..2], .little))))),
        .bf16 => Value.float32(heap_mod.bf16ToF32(std.mem.readInt(u16, raw[0..2], .little))),
        .f32 => Value.float32(@bitCast(std.mem.readInt(u32, raw[0..4], .little))),
        .f64 => Value.float(@bitCast(std.mem.readInt(u64, raw[0..8], .little))),
        else => unreachable,
    };
}

pub noinline fn unpackBoolBytes(src: []const u8, dst: []u64) void {
    @memset(dst, 0);
    for (src, 0..) |b, bi| {
        if (b != 0) dst[bi >> 6] |= (@as(u64, 1) << @intCast(bi & 63));
    }
}

/// Decodes an in-memory `.safetensors` buffer (works on all targets including `wasm32-freestanding`)
/// into a Kiwi `DictObj` mapping tensor symbols to rank-N `DenseHeader`s (or scalars for rank-0).
pub noinline fn decodeSafetensors(session: *Session, bytes: []const u8, names_filter: ?[]const []const u8) KError!Value {
    if (bytes.len < 8) return error.Parse;
    const hdr_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
    if (hdr_len_u64 == 0 or hdr_len_u64 > max_header_bytes) return error.Parse;
    const hdr_len: usize = @intCast(hdr_len_u64);
    if (8 + hdr_len > bytes.len) return error.Parse;

    var arena_state = std.heap.ArenaAllocator.init(session.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const data_slice = bytes[8 + hdr_len ..];
    const entries = try collectSelectedEntries(arena, bytes[8 .. 8 + hdr_len], data_slice.len, names_filter);

    const heap = &session.heap;
    const keys_val = try array_mod.initDense(heap, .sym, entries.len);
    defer heap.release(keys_val);
    const vals_val = try array_mod.initDense(heap, .val, entries.len);
    defer heap.release(vals_val);

    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys_val.asObj())).payloadMut(.sym);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals_val.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    for (entries, 0..) |e, i| {
        kslots[i] = try session.symbols.intern(e.name);
        const src = data_slice[e.begin..e.end];
        if (e.ndim == 0) {
            vslots[i] = try decodeScalarBytes(heap, e.dtype, src);
            continue;
        }
        const shape_opt: ?[]const usize = if (e.ndim >= 2) e.dims[0..e.ndim] else null;
        const arr = try heap.allocDense(e.dtype, e.elem_count, shape_opt);
        vslots[i] = Value.obj(&arr.header);
        if (e.elem_count == 0) continue;
        if (e.dtype == .bit) {
            unpackBoolBytes(src, arr.payloadMut(.bit));
        } else {
            @memcpy((arr.rawBytes() + heap_mod.dense_payload_offset)[0..src.len], src);
        }
    }

    const d = try heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
}

noinline fn preadExact(fd: c_int, dst: []u8, offset: usize) KError!void {
    if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return error.Unsupported;
    var got: usize = 0;
    while (got < dst.len) {
        const n = std.c.pread(fd, dst.ptr + got, dst.len - got, @intCast(offset + got));
        if (n <= 0) return error.Parse;
        got += @intCast(n);
    }
}

/// Header-only + parallel `pread` `.safetensors` file loader (`readsafetensors["model.safetensors"]`
/// or selective `readsafetensors["model.safetensors"; `w1`w2]`):
/// - Reads ONLY the JSON header + requested tensor byte ranges (never loads skipped tensors or a 2x file buffer).
/// - Streams directly from OS page cache into 16-KB-aligned `DenseHeader` payloads across `MorselPool`
///   so Apple Metal `newBufferWithBytesNoCopy` binds loaded `f16`/`f32` weights with zero copies!
pub noinline fn readSafetensorsFile(session: *Session, path: []const u8, names_filter: ?[]const []const u8) KError!Value {
    if (comptime builtin.os.tag == .freestanding or builtin.os.tag == .windows) return error.Unsupported;
    if (path.len == 0) return error.Domain;

    var arena_state = std.heap.ArenaAllocator.init(session.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const path_z = arena.alloc(u8, path.len + 1) catch return error.OutOfMemory;
    @memcpy(path_z[0..path.len], path);
    path_z[path.len] = 0;

    const fd = std.c.open(@ptrCast(path_z.ptr), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.Domain;
    defer _ = std.c.close(fd);

    const file_sz_i = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (file_sz_i < 8) return error.Parse;
    const file_sz: usize = @intCast(file_sz_i);

    var head8: [8]u8 = undefined;
    try preadExact(fd, &head8, 0);
    const hdr_len_u64 = std.mem.readInt(u64, &head8, .little);
    if (hdr_len_u64 == 0 or hdr_len_u64 > max_header_bytes) return error.Parse;
    const hdr_len: usize = @intCast(hdr_len_u64);
    if (8 + hdr_len > file_sz) return error.Parse;

    const hdr_buf = arena.alloc(u8, hdr_len) catch return error.OutOfMemory;
    try preadExact(fd, hdr_buf, 8);

    const data_base: usize = 8 + hdr_len;
    const entries = try collectSelectedEntries(arena, hdr_buf, file_sz - data_base, names_filter);

    const heap = &session.heap;
    const keys_val = try array_mod.initDense(heap, .sym, entries.len);
    defer heap.release(keys_val);
    const vals_val = try array_mod.initDense(heap, .val, entries.len);
    defer heap.release(vals_val);

    const kslots = @as(*DenseHeader, @fieldParentPtr("header", keys_val.asObj())).payloadMut(.sym);
    const vslots = @as(*DenseHeader, @fieldParentPtr("header", vals_val.asObj())).payloadMut(.val);
    @memset(vslots, Value.nil());

    const ReadSpan = struct {
        dst: []u8,
        file_off: usize,
    };
    const stripe_bytes: usize = 4 * 1024 * 1024;
    var spans = std.ArrayListUnmanaged(ReadSpan).empty;
    var total_span_bytes: usize = 0;

    for (entries, 0..) |e, i| {
        kslots[i] = try session.symbols.intern(e.name);
        const byte_len = e.end - e.begin;
        if (e.ndim == 0) {
            var sbuf: [8]u8 = @splat(0);
            try preadExact(fd, sbuf[0..byte_len], data_base + e.begin);
            vslots[i] = try decodeScalarBytes(heap, e.dtype, sbuf[0..byte_len]);
            continue;
        }
        const shape_opt: ?[]const usize = if (e.ndim >= 2) e.dims[0..e.ndim] else null;
        const arr = try heap.allocDense(e.dtype, e.elem_count, shape_opt);
        vslots[i] = Value.obj(&arr.header);
        if (byte_len == 0) continue;

        if (e.dtype == .bit) {
            const tmp = arena.alloc(u8, byte_len) catch return error.OutOfMemory;
            try preadExact(fd, tmp, data_base + e.begin);
            unpackBoolBytes(tmp, arr.payloadMut(.bit));
        } else {
            const payload = (arr.rawBytes() + heap_mod.dense_payload_offset)[0..byte_len];
            var off: usize = 0;
            while (off < byte_len) : (off += stripe_bytes) {
                const chunk = @min(stripe_bytes, byte_len - off);
                spans.append(arena, .{
                    .dst = payload[off .. off + chunk],
                    .file_off = data_base + e.begin + off,
                }) catch return error.OutOfMemory;
            }
            total_span_bytes += byte_len;
        }
    }

    if ((comptime morsel_mod.supported) and session.pool != null and spans.items.len >= 2 and total_span_bytes >= 262_144) {
        var io_err = std.atomic.Value(bool).init(false);
        const Ctx = struct { fd: c_int, spans: []const ReadSpan, err: *std.atomic.Value(bool) };
        const worker = struct {
            fn run(c: Ctx, _: usize, r: morsel_mod.Range) void {
                for (c.spans[r.start..r.end]) |sp| {
                    if (c.err.load(.monotonic)) return;
                    preadExact(c.fd, sp.dst, sp.file_off) catch {
                        c.err.store(true, .release);
                        return;
                    };
                }
            }
        }.run;
        _ = session.pool.?.run(spans.items.len, 1, 8, Ctx{ .fd = fd, .spans = spans.items, .err = &io_err }, worker);
        if (io_err.load(.acquire)) return error.Parse;
    } else {
        for (spans.items) |sp| try preadExact(fd, sp.dst, sp.file_off);
    }

    const d = try heap.allocDict(keys_val, vals_val);
    return Value.obj(&d.header);
}
