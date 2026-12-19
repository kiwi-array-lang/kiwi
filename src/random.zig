const std = @import("std");
const builtin = @import("builtin");
const array = @import("array.zig");
const value = @import("value.zig");
const Value = value.Value;
const KError = value.KError;
const Vm = @import("vm.zig").Vm;

pub const Generator = std.Random.Xoshiro256;

// Initialize on first use. Freestanding hosts can seed the session explicitly.
fn generator(vm: *Vm) *Generator {
    if (vm.prng == null) {
        var seed: u64 = 0;
        if (builtin.os.tag == .linux) {
            if (std.os.linux.getrandom(std.mem.asBytes(&seed), 8, 0) != 8)
                seed = @intFromPtr(vm);
        } else if (builtin.link_libc and @TypeOf(std.c.arc4random_buf) != void) {
            std.c.arc4random_buf(std.mem.asBytes(&seed), 8);
        }
        vm.prng = .init(seed);
    }
    return &vm.prng.?;
}

fn length(n: u64) KError!usize {
    // Leave room for the dense header and allocation rounding on both targets.
    if (n > std.math.maxInt(isize) / @sizeOf(i64)) return error.OutOfMemory;
    return @intCast(n);
}

pub fn uniform(vm: *Vm, count: i64, scale: f64) KError!Value {
    if (count < 0 or !std.math.isFinite(scale)) return error.Domain;
    const d = try vm.heap.allocDense(.f64, try length(@intCast(count)), null);
    errdefer vm.heap.releaseHeader(&d.header);
    const gen = generator(vm);
    for (d.payloadMut(.f64), 0..) |*x, i| {
        if (i & 0x3fff == 0) try vm.checkCancelled();
        x.* = @as(f64, @floatFromInt(gen.next() >> 11)) * 0x1p-53 * scale;
    }
    return Value.obj(&d.header);
}

// Partial Fisher-Yates. For a full permutation the output is the pool.
pub const U64Map = struct {
    const empty_key = std.math.maxInt(u64);
    const Slot = struct { key: u64 = empty_key, val: u64 = 0 };

    slots: []Slot = &.{},
    len: usize = 0,
    has_max: bool = false,
    max_val: u64 = 0,

    pub noinline fn deinit(self: *U64Map, alloc: std.mem.Allocator) void {
        if (self.slots.len != 0) alloc.free(self.slots);
        self.* = .{};
    }

    pub fn count(self: *const U64Map) usize {
        return self.len + @intFromBool(self.has_max);
    }

    pub noinline fn get(self: *const U64Map, key: u64) ?u64 {
        if (key == empty_key) return if (self.has_max) self.max_val else null;
        if (self.slots.len == 0) return null;
        const mask = self.slots.len - 1;
        var i: usize = @as(usize, @intCast((key *% 0x9E3779B97F4A7C15) >> 32)) & mask;
        while (self.slots[i].key != empty_key) : (i = (i + 1) & mask) {
            if (self.slots[i].key == key) return self.slots[i].val;
        }
        return null;
    }

    pub fn contains(self: *const U64Map, key: u64) bool {
        return self.get(key) != null;
    }

    noinline fn grow(self: *U64Map, alloc: std.mem.Allocator) KError!void {
        const cap = @max(@as(usize, 16), self.slots.len *| 2);
        const next = try alloc.alloc(Slot, cap);
        @memset(next, .{});
        const mask = cap - 1;
        for (self.slots) |s| if (s.key != empty_key) {
            var i: usize = @as(usize, @intCast((s.key *% 0x9E3779B97F4A7C15) >> 32)) & mask;
            while (next[i].key != empty_key) i = (i + 1) & mask;
            next[i] = s;
        };
        if (self.slots.len != 0) alloc.free(self.slots);
        self.slots = next;
    }

    pub noinline fn putAndGetPrev(self: *U64Map, alloc: std.mem.Allocator, key: u64, val: u64) KError!?u64 {
        if (key == empty_key) {
            const prev = if (self.has_max) self.max_val else null;
            self.has_max = true;
            self.max_val = val;
            return prev;
        }
        if (self.len >= self.slots.len - self.slots.len / 4) try self.grow(alloc);
        const mask = self.slots.len - 1;
        var i: usize = @as(usize, @intCast((key *% 0x9E3779B97F4A7C15) >> 32)) & mask;
        while (self.slots[i].key != empty_key) : (i = (i + 1) & mask) {
            if (self.slots[i].key == key) {
                const prev = self.slots[i].val;
                self.slots[i].val = val;
                return prev;
            }
        }
        self.slots[i] = .{ .key = key, .val = val };
        self.len += 1;
        return null;
    }

    pub fn putSet(self: *U64Map, alloc: std.mem.Allocator, key: u64) KError!void {
        _ = try self.putAndGetPrev(alloc, key, 0);
    }
};

// For sparse samples, only remember positions whose contents have changed.
fn deal(vm: *Vm, rng: std.Random, out: []i64, m: u64) KError!void {
    if (m / 4 <= out.len) {
        const pool = if (out.len == m) out else try vm.allocator.alloc(i64, try length(m));
        defer if (out.len != m) vm.allocator.free(pool);
        for (pool, 0..) |*v, i| {
            if (i & 0x3fff == 0) try vm.checkCancelled();
            v.* = @intCast(i);
        }
        for (out, 0..) |*v, i| {
            if (i & 0x3fff == 0) try vm.checkCancelled();
            const j = i + rng.uintLessThan(u64, m - i);
            std.mem.swap(i64, &pool[i], &pool[@intCast(j)]);
            v.* = pool[i];
        }
        return;
    }
    var swaps: U64Map = .{};
    defer swaps.deinit(vm.allocator);
    for (out, 0..) |*v, i| {
        if (i & 0x3fff == 0) try vm.checkCancelled();
        const j = i + rng.uintLessThan(u64, m - i);
        const replacement = swaps.get(i) orelse i;
        const prev = try swaps.putAndGetPrev(vm.allocator, j, replacement);
        v.* = @intCast(prev orelse j);
    }
}

pub fn sample(vm: *Vm, count: i64, rhs: Value) KError!Value {
    if (rhs.isFloat()) return uniform(vm, count, rhs.asFloat());
    const alpha = rhs.isChar();
    const m: u64 = if (rhs.isInt()) blk: {
        if (rhs.asInt() < 0) return error.Domain;
        break :blk @intCast(rhs.asInt());
    } else if (alpha) 26 else if (@import("table.zig").isArray(rhs))
        array.axis0Len(rhs.asObj())
    else
        return error.Type;
    const n = if (count == value.int_null) m else @abs(count);
    if (count < 0 and n > m) return error.Length;
    const d = try vm.heap.allocDense(.i64, try length(n), null);
    const indices = Value.obj(&d.header);
    defer vm.heap.release(indices);
    const out = d.payloadMut(.i64);
    const gen = generator(vm);
    const rng = gen.random();
    if (count < 0) {
        try deal(vm, rng, out, m);
    } else {
        for (out, 0..) |*v, i| {
            if (i & 0x3fff == 0) try vm.checkCancelled();
            v.* = if (m != 0) @intCast(rng.uintLessThan(u64, m)) else if (rhs.isInt()) @bitCast(gen.next()) else 0;
        }
    }
    if (rhs.isInt()) return vm.heap.retain(indices);
    if (alpha) {
        const text = try vm.heap.allocDense(.u8, out.len, null);
        for (text.payloadMut(.u8), out) |*c, index| c.* = rhs.asChar() +% @as(u8, @intCast(index));
        return Value.obj(&text.header);
    }
    return @import("verbs.zig").evalIndex(vm, rhs, &.{indices});
}
