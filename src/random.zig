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
    var swaps: std.AutoHashMapUnmanaged(u64, u64) = .empty;
    defer swaps.deinit(vm.allocator);
    for (out, 0..) |*v, i| {
        if (i & 0x3fff == 0) try vm.checkCancelled();
        const j = i + rng.uintLessThan(u64, m - i);
        const replacement = swaps.get(i) orelse i;
        const entry = try swaps.getOrPut(vm.allocator, j);
        v.* = @intCast(if (entry.found_existing) entry.value_ptr.* else j);
        entry.value_ptr.* = replacement;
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
