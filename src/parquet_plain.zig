//! Encode trusted Arrow arrays from the Kiwi bridge and Python column adapter.
//! Dictionary recoding uses a temporary map capped at 65,536 keys.
const std = @import("std");
const arrow = @import("arrow.zig");
const Array = arrow.ArrowArray;
const Schema = arrow.ArrowSchema;

fn bit(bytes: [*]const u8, i: usize) bool {
    return bytes[i / 8] & (@as(u8, 1) << @intCast(i % 8)) != 0;
}

fn numeric(values: [*]const u8, i: usize, fmt: u8) u64 {
    return switch (fmt) {
        inline 'C', 'c', 's', 'i', 'l', 'e', 'f', 'g' => |code| blk: {
            const T = switch (code) {
                'C' => u8,
                'c' => i8,
                's' => i16,
                'i' => i32,
                'l' => i64,
                'e' => f16,
                'f' => f32,
                'g' => f64,
                else => unreachable,
            };
            const input: [*]align(1) const T = @ptrCast(values);
            const Wide = if (@typeInfo(T) == .float) f64 else i64;
            break :blk @bitCast(@as(Wide, input[i]));
        },
        else => unreachable,
    };
}

pub fn item(ptr: [*]const u8, pos: usize, physical: u32) []const u8 {
    if (physical != 6) return ptr[pos..][0..8];
    const len = std.mem.readInt(u32, ptr[pos..][0..4], .little);
    return ptr[pos + 4 ..][0..len];
}

extern "c" fn memcmp(a: [*]const u8, b: [*]const u8, n: usize) c_int;

fn less(ptr: [*]const u8, x: usize, y: usize, physical: u32) bool {
    if (physical == 6) {
        const a = item(ptr, x, physical);
        const b = item(ptr, y, physical);
        const cmp = memcmp(a.ptr, b.ptr, @min(a.len, b.len));
        return if (cmp == 0) a.len < b.len else cmp < 0;
    }
    const a = std.mem.readInt(i64, ptr[x..][0..8], .little);
    const b = std.mem.readInt(i64, ptr[y..][0..8], .little);
    if (physical == 5) return @as(f64, @bitCast(a)) < @as(f64, @bitCast(b));
    return a < b;
}

// Return zero for unsupported input, or required bytes on short output.
// For a string column, nulls are carried in a separate packed mask.
pub fn plain(s: *const Schema, a: *const Array, mask: ?*const Array, physical: u32, ptr: [*]u8, capacity: usize, stats: *[3]usize) usize {
    const format = std.mem.span(s.format orelse return 0);
    if (format.len != 1) return 0;
    const fmt = format[0];
    const utf8 = fmt == 'u';
    if (a.offset != 0 or a.length <= 0 or a.length > 1_000_000 or a.n_buffers != @as(i64, if (utf8) 3 else 2)) return 0;
    if (fmt != 'I' and (s.dictionary != null or a.dictionary != null)) return 0;
    const n: usize = @intCast(a.length);
    const buffers = a.buffers orelse return 0;
    const values: [*]const u8 = @ptrCast(buffers[1] orelse return 0);
    const valid: ?[*]const u8 = @ptrCast(buffers[0]);
    var missing: ?[*]const u8 = null;
    var ids: [*]align(1) const u32 = undefined;
    var offsets: [*]align(1) const u32 = undefined;
    var text: [*]const u8 = undefined;
    var count: usize = 0;
    switch (physical) {
        0 => if (fmt != 'b') return 0,
        2 => if (std.mem.indexOfScalar(u8, "Ccsil", fmt) == null) return 0,
        5 => if (std.mem.indexOfScalar(u8, "efg", fmt) == null) return 0,
        6 => {
            const dict = if (utf8) a else blk: {
                const child = s.dictionary orelse return 0;
                if (fmt != 'I' or !std.mem.eql(u8, std.mem.span(child.format orelse return 0), "u")) return 0;
                const d = a.dictionary orelse return 0;
                if (d.n_buffers != 3 or d.offset != 0 or d.length <= 0 or d.null_count != 0) return 0;
                break :blk d;
            };
            if (mask) |m| {
                if (m.offset != 0 or m.length != a.length or m.n_buffers != 2 or m.null_count != 0) return 0;
                missing = @ptrCast((m.buffers orelse return 0)[1] orelse return 0);
            }
            ids = @ptrCast(values);
            const db = dict.buffers orelse return 0;
            offsets = @ptrCast(db[1] orelse return 0);
            text = @ptrCast(db[2] orelse return 0);
            count = @intCast(dict.length);
        },
        else => return 0,
    }
    const width = (n + 7) / 8;
    var header = width * 2 + 1;
    var prefix: [4]u8 = undefined;
    var k: usize = 0;
    while (header > 127) : (header >>= 7) {
        prefix[k] = @as(u8, @truncate(header)) | 128;
        k += 1;
    }
    prefix[k] = @intCast(header);
    k += 1;
    var pos = 4 + k + width;
    if (capacity >= pos) {
        std.mem.writeInt(u32, ptr[0..4], @intCast(k + width), .little);
        @memcpy(ptr[4..][0..k], prefix[0..k]);
        @memset(ptr[4 + k .. pos], 0);
    }
    stats.* = .{ 0, 0, 0 };
    var finite = true;
    for (0..n) |i| {
        if ((valid != null and !bit(valid.?, i)) or (missing != null and bit(missing.?, i))) {
            stats[0] += 1;
            continue;
        }
        if (pos <= capacity) ptr[4 + k + i / 8] |= @as(u8, 1) << @intCast(i % 8);
        if (physical == 0) {
            const index = i - stats[0];
            if (index % 8 == 0) {
                if (pos < capacity) ptr[pos] = 0;
                pos += 1;
            }
            const value = bit(values, i);
            if (pos <= capacity and value) ptr[pos - 1] |= @as(u8, 1) << @intCast(index % 8);
            stats[if (value) 2 else 1] = 1;
            continue;
        }
        const start = pos;
        if (physical == 6) {
            const id: usize = if (utf8) i else ids[i];
            if (id >= count or offsets[id + 1] < offsets[id]) return 0;
            const len = offsets[id + 1] - offsets[id];
            if (pos + 4 + len > 256 * 1024 * 1024) return 0;
            if (pos + 4 + len <= capacity) {
                std.mem.writeInt(u32, ptr[pos..][0..4], len, .little);
                @memcpy(ptr[pos + 4 ..][0..len], text[offsets[id]..offsets[id + 1]]);
            }
            pos += 4 + len;
        } else {
            if (pos + 8 <= capacity) std.mem.writeInt(u64, ptr[pos..][0..8], numeric(values, i, fmt), .little);
            pos += 8;
        }
        if (pos <= capacity) {
            if (physical == 5 and !std.math.isFinite(@as(f64, @bitCast(std.mem.readInt(u64, ptr[start..][0..8], .little))))) finite = false;
            if (stats[1] == 0 or less(ptr, start, stats[1], physical)) stats[1] = start;
            if (stats[2] == 0 or less(ptr, stats[2], start, physical)) stats[2] = start;
        }
    }
    // Omit bounds if a double is non-finite, matching the scalar writer.
    if (!finite) {
        stats[1] = 0;
        stats[2] = 0;
    }
    return pos;
}

// Repeated numeric codes and rounded scores often compress better in
// PLAIN order. Estimate diversity cheaply from the first 128 valid values.
pub fn diverse(src: []const u8) bool {
    var seen: u64 = 0;
    for (std.mem.bytesAsSlice(u64, src[0..@min(src.len, 128 * 8)])) |v| {
        const hash = (v ^ (v >> 32)) *% 0x9e3779b97f4a7c15;
        seen |= @as(u64, 1) << @intCast(hash >> 58);
    }
    return @popCount(seen) >= 24;
}

fn putVarint(out: [*]u8, value: u64) usize {
    var n = value;
    var i: usize = 0;
    while (n >= 128) : (n >>= 7) {
        out[i] = @as(u8, @truncate(n)) | 128;
        i += 1;
    }
    out[i] = @intCast(n);
    return i + 1;
}

fn zigzag(x: i64) u64 {
    return @bitCast((x << 1) ^ (x >> 63));
}

// One miniblock per 128 deltas. Prefer PLAIN for wide deltas or
// short tails that would cost more to pad than the original page.
pub fn delta(src: []const u8, dst: []u8) ?usize {
    const values = std.mem.bytesAsSlice(i64, src);
    var last = values[0];
    var pos = putVarint(dst.ptr, 128);
    pos += putVarint(dst.ptr + pos, 1);
    pos += putVarint(dst.ptr + pos, values.len);
    pos += putVarint(dst.ptr + pos, zigzag(last));
    var start: usize = 1;
    while (start < values.len) : (start += 128) {
        const block = values[start..@min(start + 128, values.len)];
        var low: i64 = std.math.maxInt(i64);
        var high: i64 = std.math.minInt(i64);
        var diff: [128]i64 = undefined;
        for (block, 0..) |v, i| {
            const d = v -% last;
            low = @min(low, d);
            high = @max(high, d);
            diff[i] = d;
            last = v;
        }
        const span: u64 = @bitCast(high -% low);
        if (span > 65535 or pos + 11 >= dst.len) return null;
        const width: u8 = 64 - @clz(span);
        pos += putVarint(dst.ptr + pos, zigzag(low));
        dst[pos] = width;
        pos += 1;
        if (width == 0) continue;
        const end = pos + 16 * @as(usize, width);
        if (end >= dst.len) return null;
        var bits: u32 = 0;
        var used: u8 = 0;
        for (diff[0..block.len]) |d| {
            bits |= @as(u32, @intCast(d - low)) << @intCast(used);
            used += width;
            while (used >= 8) : (used -= 8) {
                dst[pos] = @truncate(bits);
                pos += 1;
                bits >>= 8;
            }
        }
        if (used != 0) {
            dst[pos] = @truncate(bits);
            pos += 1;
        }
        @memset(dst[pos..end], 0);
        pos = end;
    }
    return pos;
}

pub fn split(src: []const u8, dst: []u8) void {
    const n = src.len / 8;
    for (0..8) |lane| {
        for (0..n) |i| dst[lane * n + i] = src[8 * i + lane];
    }
}

// A bounded index avoids hashing byte slices and allocating a map per
// numeric page. Abandon near-unique samples and long probe chains early.
fn doubleDictionary(raw: []const u8, ids: []u8, dst: [*]u8) usize {
    const n = ids.len / 2;
    var count: usize = 0;
    // Compare IEEE bits, including the sign of zero. Slot zero means empty.
    if (raw.len != 8 * n) return 0;
    var slots: [16384]u16 = @splat(0);
    const limit = @min(n / 8, slots.len / 2);
    for (0..n) |i| {
        if (i == 1024 and count > 7 * i / 8) return 0;
        const key = std.mem.readInt(u64, raw[8 * i ..][0..8], .little);
        var slot: usize = @intCast((key *% 0x9e3779b97f4a7c15) >> 50);
        for (0..32) |_| {
            if (slots[slot] == 0) {
                if (count == limit) return 0;
                std.mem.writeInt(u64, dst[8 * count ..][0..8], key, .little);
                count += 1;
                slots[slot] = @intCast(count);
                break;
            }
            if (std.mem.readInt(u64, dst[8 * @as(usize, slots[slot] - 1) ..][0..8], .little) == key) break;
            slot = (slot + 1) & (slots.len - 1);
        } else return 0;
        std.mem.writeInt(u16, ids[2 * i ..][0..2], slots[slot] - 1, .little);
    }
    return count;
}

// Recode the valid values of an already checked PLAIN page. Dictionary entries
// retain first-use order. The scratch output starts with the dictionary, then
// the RLE_DICTIONARY data page including the original definition levels.
pub fn dictionary(raw: [*]const u8, size: usize, n: usize, physical: u32, dst: [*]u8, capacity: usize, info: *[2]usize) usize {
    if (size < 4 or size > 256 * 1024 * 1024 or n < 32 or n > 1000000 or capacity < size + 2 * n + 24 or (physical != 2 and physical != 5 and physical != 6)) return 0;
    const levels = 4 + @as(usize, std.mem.readInt(u32, raw[0..4], .little));
    if (levels > size) return 0;
    const ids = dst[size + 24 ..][0 .. 2 * n];
    var used: usize = 0;
    var count: usize = 0;
    if (physical == 5) {
        count = doubleDictionary(raw[levels..size], ids, dst);
        if (count == 0) return 0;
        used = 8 * count;
    } else {
        const limit: u32 = @intCast(@min(n / 2, 65536));
        var dict: std.StringHashMapUnmanaged(u16) = .empty;
        const alloc = std.heap.page_allocator;
        defer dict.deinit(alloc);
        dict.ensureTotalCapacity(alloc, limit) catch return 0;

        var start = levels;
        var previous: []const u8 = &.{};
        var last: u16 = 0;
        for (0..n) |i| {
            if (start + 4 > size) return 0;
            const len: usize = if (physical == 6) 4 + @as(usize, std.mem.readInt(u32, raw[start..][0..4], .little)) else 8;
            if (start + len > size) return 0;
            const key = raw[start..][0..len];
            const id = if (key.len == previous.len and memcmp(previous.ptr, key.ptr, key.len) == 0) last else dict.get(key) orelse blk: {
                if (dict.count() == limit) return 0;
                const index: u16 = @intCast(dict.count());
                dict.putAssumeCapacity(key, index);
                @memcpy(dst[used..][0..len], key);
                used += len;
                break :blk index;
            };
            previous = key;
            last = id;
            std.mem.writeInt(u16, ids[2 * i ..][0..2], id, .little);
            start += len;
        }
        if (start != size) return 0;
        count = dict.count();
    }
    info.* = .{ count, used };
    @memcpy(dst[used..][0..levels], raw[0..levels]);
    var pos = used + levels;
    const width: usize = if (count <= 256) 1 else 2;
    dst[pos] = @intCast(width * 8);
    pos += 1;
    const groups = (n + 7) / 8;
    var header = 2 * groups + 1;
    while (header > 127) : (header >>= 7) {
        dst[pos] = @as(u8, @truncate(header)) | 128;
        pos += 1;
    }
    dst[pos] = @intCast(header);
    pos += 1;
    // Forward copy is safe because the index scratch area starts above pos.
    for (0..n) |i| {
        dst[pos + width * i] = ids[2 * i];
        if (width == 2) dst[pos + 2 * i + 1] = ids[2 * i + 1];
    }
    @memset(dst[pos + width * n .. pos + width * 8 * groups], 0);
    return pos + width * 8 * groups;
}
