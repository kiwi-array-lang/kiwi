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
    // A single repeated definition level avoids a bitmap on disk and
    // lets readers skip expanding a page of ones. A supplied validity
    // buffer must be consulted even if the caller omits its null count.
    const all_valid = valid == null and missing == null;
    const groups = (n + 7) / 8;
    var prefix: [4]u8 = undefined;
    const k = putVarint(&prefix, if (all_valid) 2 * n else 2 * groups + 1);
    var pos = 4 + k + (if (all_valid) @as(usize, 1) else groups);
    if (capacity >= pos) {
        std.mem.writeInt(u32, ptr[0..4], @intCast(pos - 4), .little);
        @memcpy(ptr[4..][0..k], prefix[0..k]);
        @memset(ptr[4 + k .. pos], @intFromBool(all_valid));
    }
    stats.* = .{ 0, 0, 0 };
    if (all_valid and (fmt == 'l' or fmt == 'g') and comptime @import("builtin").cpu.arch.endian() == .little) {
        const end = pos + n * 8;
        if (capacity < end) return end;
        @memcpy(ptr[pos..end], values[0 .. 8 * n]);
        switch (fmt) {
            inline 'l', 'g' => |code| {
                const T = if (code == 'l') i64 else f64;
                const src = std.mem.bytesAsSlice(T, values[0 .. 8 * n]);
                var lo: usize = 0;
                var hi: usize = 0;
                for (src, 0..) |v, i| {
                    if (code == 'g' and !std.math.isFinite(v)) return end;
                    if (v < src[lo]) lo = i;
                    if (v > src[hi]) hi = i;
                }
                stats.* = .{ 0, pos + 8 * lo, pos + 8 * hi };
                return end;
            },
            else => unreachable,
        }
    }
    var finite = true;
    for (0..n) |i| {
        if ((valid != null and !bit(valid.?, i)) or (missing != null and bit(missing.?, i))) {
            stats[0] += 1;
            continue;
        }
        if (!all_valid and pos <= capacity) ptr[4 + k + i / 8] |= @as(u8, 1) << @intCast(i % 8);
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

// Parquet fixes the miniblock count for the page. Keep the compact
// one-width header for ordinary data. On the first wide residual, restart
// with four widths so an isolated jump affects only 32 values.
pub fn delta(src: []const u8, dst: []u8) ?usize {
    const values = std.mem.bytesAsSlice(i64, src);
    return packDelta(values, dst, 1) catch packDelta(values, dst, 4) catch unreachable;
}

fn packDelta(values: []align(1) const i64, dst: []u8, minis: usize) error{Wide}!?usize {
    if (values.len == 0 or dst.len < 16) return null;
    var last = values[0];
    var pos = putVarint(dst.ptr, 128);
    pos += putVarint(dst.ptr + pos, minis);
    pos += putVarint(dst.ptr + pos, values.len);
    pos += putVarint(dst.ptr + pos, zigzag(last));
    const per = 128 / minis;
    var start: usize = 1;
    while (start < values.len) : (start += 128) {
        const block = values[start..@min(start + 128, values.len)];
        var low: i64 = std.math.maxInt(i64);
        var high: [4]i64 = @splat(std.math.minInt(i64));
        var diff: [128]i64 = undefined;
        for (0..minis) |m| {
            const first = m * per;
            if (first >= block.len) break;
            for (block[first..@min(first + per, block.len)], first..) |v, i| {
                const d = v -% last;
                low = @min(low, d);
                high[m] = @max(high[m], d);
                diff[i] = d;
                last = v;
            }
        }
        if (pos + 10 + minis > dst.len) return null;
        pos += putVarint(dst.ptr + pos, zigzag(low));
        const widths = dst[pos..][0..minis];
        @memset(widths, 0);
        pos += minis;
        for (widths, 0..) |*w, m| {
            const first = m * per;
            if (first >= block.len) break;
            const span: u64 = @bitCast(high[m] -% low);
            if (span > std.math.maxInt(u32)) return null;
            if (span > 65535 and minis == 1) return error.Wide;
            const width: u8 = 64 - @clz(span);
            w.* = width;
            if (width == 0) continue;
            const end = pos + (per / 8) * width;
            if (end > dst.len) return null;
            var bits: u64 = 0;
            var used: u8 = 0;
            for (diff[first..@min(first + per, block.len)]) |d| {
                bits |= @as(u64, @intCast(d - low)) << @intCast(used);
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
    }
    return pos;
}

pub fn split(src: []const u8, dst: []u8) void {
    const n = src.len / 8;
    const V = @Vector(16, u8);
    var start: usize = 0;
    // Three even/odd partitions separate the eight byte positions.
    while (start + 16 <= n) : (start += 16) {
        var a: [8]V = undefined;
        inline for (0..8) |b| a[b] = src[8 * start + 16 * b ..][0..16].*;
        inline for (0..3) |_| {
            var next: [8]V = undefined;
            inline for (0..4) |j| {
                next[j] = @shuffle(u8, a[2 * j], a[2 * j + 1], [_]i32{ 0, 2, 4, 6, 8, 10, 12, 14, -1, -3, -5, -7, -9, -11, -13, -15 });
                next[j + 4] = @shuffle(u8, a[2 * j], a[2 * j + 1], [_]i32{ 1, 3, 5, 7, 9, 11, 13, 15, -2, -4, -6, -8, -10, -12, -14, -16 });
            }
            a = next;
        }
        inline for (0..8) |lane| dst[lane * n + start ..][0..16].* = a[lane];
    }
    for (0..8) |lane| {
        for (start..n) |i| dst[lane * n + i] = src[8 * i + lane];
    }
}

// Prefer deltas for a trend or walk, where consecutive changes vary
// less than the values themselves. A shuffled set of codes favors IDs.
pub fn trend(src: []const u8) bool {
    const values = std.mem.bytesAsSlice(i64, src[0..@min(src.len, 128 * 8)]);
    var prev = values[0];
    var lo = prev;
    var hi = prev;
    var low: i64 = std.math.maxInt(i64);
    var high: i64 = std.math.minInt(i64);
    var changes: usize = 0;
    for (values[1..]) |v| {
        lo = @min(lo, v);
        hi = @max(hi, v);
        changes += @intFromBool(v != prev);
        const d = v -% prev;
        low = @min(low, d);
        high = @max(high, d);
        prev = v;
    }
    const span: u64 = @bitCast(high -% low);
    if (span > std.math.maxInt(u32) or span > @as(u64, @bitCast(hi -% lo))) return false;
    if (span > 65535) {
        // A wide exception is cheap. Frequent wide residuals are likely
        // to exhaust the page budget, so allow a dictionary probe instead.
        var wide: usize = 0;
        for (values[1..], values[0 .. values.len - 1]) |v, p| {
            wide += @intFromBool((v -% p) - low > 65535);
        }
        if (wide > values.len / 16) return false;
    }
    // A nearly constant prefix can hide later state changes. Keep
    // deltas for ordered, closely spaced keys such as station numbers.
    if (changes <= 8 and src.len >= 1024 * 8) {
        const all = std.mem.bytesAsSlice(i64, src);
        var distance: u64 = 0;
        var previous = all[0];
        for (1..17) |i| {
            const v = all[(all.len - 1) * i / 16];
            const step = v -% previous;
            if (@abs(step) > 65535) return false;
            distance += @abs(step);
            previous = v;
        }
        // A few out-of-order keys need not spoil an overall trend.
        if (distance > 2 * @abs(previous -% all[0])) return false;
    }
    return true;
}

const max_keys: usize = 16384;

// Reuse writer scratch for a table kept at most half full.
fn slotCount(n: usize) usize {
    return std.math.ceilPowerOfTwoAssert(usize, @min(n / 4, 2 * max_keys));
}

pub fn dictionaryCapacity(size: usize, n: usize, physical: u32) usize {
    const prefix = if (physical == 6) size else size - 8 * n + @min(n, 8 * max_keys) + 2 * slotCount(n);
    return prefix + 24 + 2 * n;
}

// At 16K keys, check distant values against the existing
// dictionary. Adjacent runs can compress better as plain Zstd.
fn dispersedReuse(raw: []const u8, slots: []align(1) u16, dst: [*]const u8) bool {
    const values = std.mem.bytesAsSlice(u64, raw);
    var hits: usize = 0;
    for (0..128) |i| {
        // Sample short windows so a fixed run length cannot line up
        // every probe with the last element of a run.
        const pos = (values.len - 9) * (i / 8) / 15 + i % 8;
        if (values[pos] == values[pos + 1]) continue;
        const key = std.mem.littleToNative(u64, values[pos]);
        var slot: usize = @intCast((key *% 0x9e3779b97f4a7c15) >> 48);
        for (0..32) |_| {
            const id = slots[slot];
            if (id == 0) break;
            if (std.mem.readInt(u64, dst[8 * @as(usize, id - 1) ..][0..8], .little) == key) {
                hits += 1;
                break;
            }
            slot = (slot + 1) & (slots.len - 1);
        }
    }
    return hits >= 64;
}

// A bounded index avoids hashing byte slices and allocating a map per
// numeric page. Abandon near-unique samples and long probe chains early.
fn numericDictionary(raw: []const u8, ids: []u8, slots: []align(1) u16, dst: [*]u8) usize {
    const n = ids.len / 2;
    var count: usize = 0;
    // Compare IEEE bits, including the sign of zero. Slot zero means empty.
    if (raw.len != 8 * n) return 0;
    @memset(slots, 0);
    const shift: u6 = @intCast(@clz(@as(u64, slots.len - 1)));
    const limit = @min(n / 8, slots.len / 2);
    for (0..n) |i| {
        if (i == 1024 and count > 7 * i / 8) return 0;
        const key = std.mem.readInt(u64, raw[8 * i ..][0..8], .little);
        var slot: usize = @intCast((key *% 0x9e3779b97f4a7c15) >> shift);
        for (0..32) |_| {
            if (slots[slot] == 0) {
                if (count == limit) return 0;
                if (count == max_keys and !dispersedReuse(raw, slots, dst)) return 0;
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

fn indexWidth(ids: []const u8, count: usize, physical: u32, zstd: bool) u8 {
    if (physical == 6) return if (count <= 256) 8 else 16;
    // For skewed data, align pairs of IDs to three bytes so Zstd can
    // reuse patterns. Sample 2,048 IDs and require 90% in the first 64.
    if (zstd and count > 256 and count <= 2048 and ids.len >= 4096) {
        var small: usize = 0;
        for (std.mem.bytesAsSlice(u16, ids[0..4096])) |id|
            small += @intFromBool(std.mem.littleToNative(u16, id) < 64);
        if (small * 10 >= 9 * 2048) return 12;
    }
    return @intCast(@max(1, 64 - @clz(@as(u64, count - 1))));
}

// Recode the valid values of an already checked PLAIN page. Dictionary entries
// retain first-use order. The scratch output starts with the dictionary, then
// the RLE_DICTIONARY data page including the original definition levels.
pub fn dictionary(raw: [*]const u8, size: usize, n: usize, physical: u32, dst: [*]u8, capacity: usize, zstd: bool, info: *[2]usize) usize {
    if (size < 4 or size > 256 * 1024 * 1024 or n < 32 or n > 1000000 or (physical != 2 and physical != 5 and physical != 6)) return 0;
    const levels = 4 + @as(usize, std.mem.readInt(u32, raw[0..4], .little));
    if (levels > size) return 0;
    if (physical != 6 and size - levels != 8 * n) return 0;
    // Zstd doubles already reserve a full split buffer. Use its spare
    // space for 32K keys and 64K slots without increasing allocation.
    const wide = physical == 5 and zstd and n > 8 * max_keys and capacity >= size;
    const required = if (wide) size else dictionaryCapacity(size, n, physical);
    if (capacity < required) return 0;
    const ids = dst[required - 2 * n .. required];
    var used: usize = 0;
    var count: usize = 0;
    if (physical != 6) {
        const table_end = required - 2 * n;
        const num_slots = if (wide) @as(usize, 65536) else slotCount(n);
        const slots = std.mem.bytesAsSlice(u16, dst[table_end - 2 * num_slots .. table_end]);
        count = numericDictionary(raw[levels..size], ids, slots, dst);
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
            const len: usize = 4 + @as(usize, std.mem.readInt(u32, raw[start..][0..4], .little));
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
    const bits = indexWidth(ids, count, physical, zstd);
    dst[pos] = bits;
    pos += 1;
    // Long clustered sequences can alternate repeated IDs with literals.
    // Probe several windows so a constant prefix alone cannot trigger RLE.
    if (physical != 6 and n >= 1024) {
        const values = std.mem.bytesAsSlice(u16, ids);
        var changes: usize = 0;
        for (0..8) |window| {
            const first = (n - 128) * window / 7;
            for (values[first..][0..127], values[first + 1 ..][0..127]) |a, b|
                changes += @intFromBool(a != b);
            if (changes > 64) break;
        }
        if (changes <= 64) {
            var start: usize = 0;
            var i: usize = 0;
            while (i + 32 <= n) {
                var j = i + 1;
                while (j < n and values[j] == values[i]) j += 1;
                if (j - i < 32) {
                    // A non-final literal run must contain whole groups of eight.
                    i += 8;
                    continue;
                }
                if (i != start) pos = literals(dst, pos, ids[2 * start .. 2 * i], bits);
                pos += putVarint(dst + pos, 2 * (j - i));
                const bytes: usize = if (bits <= 8) 1 else 2;
                @memcpy(dst[pos..][0..bytes], ids[2 * i ..][0..bytes]);
                pos += bytes;
                start = j;
                i = j;
            }
            if (start == n) return pos;
            return literals(dst, pos, ids[2 * start ..], bits);
        }
    }
    return literals(dst, pos, ids, bits);
}

// Output trails the u16 IDs. Numeric groups consume 16 bytes and
// emit at most 14, leaving space for the next header. Only the last
// group can require padding, covered by dictionaryCapacity's slack.
fn literals(dst: [*]u8, offset: usize, ids: []const u8, bits: u8) usize {
    var pos = offset;
    const n = ids.len / 2;
    const groups = (n + 7) / 8;
    pos += putVarint(dst + pos, 2 * groups + 1);
    const end = pos + groups * bits;
    if (bits == 8 or bits == 16) {
        const width: usize = bits / 8;
        for (0..n) |i| {
            dst[pos + width * i] = ids[2 * i];
            if (width == 2) dst[pos + 2 * i + 1] = ids[2 * i + 1];
        }
        pos += width * n;
    } else {
        var buffer: u32 = 0;
        var held: u8 = 0;
        for (std.mem.bytesAsSlice(u16, ids)) |id| {
            buffer |= @as(u32, std.mem.littleToNative(u16, id)) << @intCast(held);
            held += bits;
            while (held >= 8) : (held -= 8) {
                dst[pos] = @truncate(buffer);
                buffer >>= 8;
                pos += 1;
            }
        }
        if (held != 0) {
            dst[pos] = @truncate(buffer);
            pos += 1;
        }
    }
    @memset(dst[pos..end], 0);
    return end;
}
