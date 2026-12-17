const std = @import("std");
const Heap = @import("../heap.zig").Heap;

test "LargeBufferPool reuses power-of-two blocks across dtypes and enforces budget" {
    var heap = Heap.init(std.testing.allocator, 64 * 1024);
    defer heap.deinit();

    // 4096 i32s = 16384 B + 32 B header -> rounds to 32768 B (pooled)
    const a = try heap.allocDense(.i32, 4096, null);
    const addr_a = @intFromPtr(a);
    heap.releaseHeader(&a.header);
    try std.testing.expectEqual(@as(usize, 32768), heap.pool.pooled_bytes);

    // Reusing the exact same pooled block for a different dtype (2048 f64s)
    const b = try heap.allocDense(.f64, 2048, null);
    try std.testing.expectEqual(addr_a, @intFromPtr(b));
    try std.testing.expectEqual(@as(usize, 0), heap.pool.pooled_bytes);

    // Three 32 KiB blocks released: only 2 fit in 64 KiB budget, 3rd frees immediately
    const c = try heap.allocDense(.i32, 4096, null);
    const d = try heap.allocDense(.i32, 4096, null);
    heap.releaseHeader(&b.header);
    heap.releaseHeader(&c.header);
    heap.releaseHeader(&d.header);
    try std.testing.expectEqual(@as(usize, 64 * 1024), heap.pool.pooled_bytes);
}

test "Small 64B dense pool and ObjectPool free-lists reuse headers with zero leaks" {
    var heap = Heap.init(std.testing.allocator, 64 * 1024);
    defer heap.deinit();

    const s1 = try heap.allocDense(.u8, 5, null);
    const addr_s1 = @intFromPtr(s1);
    heap.releaseHeader(&s1.header);
    try std.testing.expectEqual(@as(usize, 64), heap.pool.pooled_bytes);

    const s2 = try heap.allocDense(.i32, 4, null);
    try std.testing.expectEqual(addr_s1, @intFromPtr(s2));
    heap.releaseHeader(&s2.header);

    const r1 = try heap.allocRange(0, 1, 100);
    const addr_r1 = @intFromPtr(r1);
    heap.releaseHeader(&r1.header);
    const r2 = try heap.allocRange(5, 2, 50);
    try std.testing.expectEqual(addr_r1, @intFromPtr(r2));
    heap.releaseHeader(&r2.header);

    const c1 = try heap.allocClosureForcedMonad(.add);
    const addr_c1 = @intFromPtr(c1);
    heap.releaseHeader(&c1.header);
    const c2 = try heap.allocClosureForcedMonad(.mul);
    try std.testing.expectEqual(addr_c1, @intFromPtr(c2));
    heap.releaseHeader(&c2.header);
}
