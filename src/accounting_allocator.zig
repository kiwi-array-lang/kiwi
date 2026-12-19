const std = @import("std");

pub const Stats = struct {
    alloc_count: usize = 0,
    free_count: usize = 0,
    resize_count: usize = 0,
    remap_count: usize = 0,
    live_allocs: usize = 0,
    live_bytes: usize = 0,
    peak_bytes: usize = 0,
    total_bytes_allocated: usize = 0,
    oom_reject_count: usize = 0,
};

/// Wraps any `std.mem.Allocator` to track exact allocation counts, live/peak
/// bytes, leak assertions, and an optional hard `max_live_bytes` budget.
pub const AccountingAllocator = struct {
    child: std.mem.Allocator,
    // Parallel readers share the same ceiling. Serialize the check, child
    // operation and counters together. Snapshots are taken between jobs.
    busy: std.atomic.Value(bool) = .init(false),

    /// Configure before allocating. Crossing the boundary requires a new allocation
    /// since the length determines which allocator owns the buffer.
    page_threshold: usize = std.math.maxInt(usize),
    max_live_bytes: ?usize = null,
    stats: Stats = .{},

    fn lock(self: *AccountingAllocator) void {
        if (comptime !@import("builtin").single_threaded) {
            while (self.busy.swap(true, .acquire)) {
                while (self.busy.load(.monotonic)) std.atomic.spinLoopHint();
            }
        }
    }

    fn unlock(self: *AccountingAllocator) void {
        if (comptime !@import("builtin").single_threaded) self.busy.store(false, .release);
    }

    pub fn workerAllocator(a: std.mem.Allocator) std.mem.Allocator {
        if (comptime !@import("builtin").link_libc) return a;
        return if (a.vtable == &vtable) a else std.heap.c_allocator;
    }

    pub fn isThreadSafe(a: std.mem.Allocator) bool {
        if (a.vtable == &vtable or a.vtable == std.heap.page_allocator.vtable) return true;
        if (comptime @import("builtin").link_libc) {
            if (a.vtable == std.heap.c_allocator.vtable) return true;
        }
        return false;
    }

    pub fn init(child: std.mem.Allocator) AccountingAllocator {
        return .{ .child = child };
    }

    pub fn initWithLimit(child: std.mem.Allocator, max_live_bytes: usize) AccountingAllocator {
        return .{
            .child = child,
            .max_live_bytes = max_live_bytes,
        };
    }

    pub fn allocator(self: *AccountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    /// Unknown allocators and unrestricted sessions have no known ceiling.
    pub fn remaining(a: std.mem.Allocator) usize {
        if (a.vtable != &vtable) return std.math.maxInt(usize);
        const self: *const AccountingAllocator = @ptrCast(@alignCast(a.ptr));
        const limit = self.max_live_bytes orelse return std.math.maxInt(usize);
        return limit -| self.stats.live_bytes;
    }

    pub fn snapshot(self: *const AccountingAllocator) Stats {
        return self.stats;
    }

    pub fn resetPeak(self: *AccountingAllocator) void {
        self.stats.peak_bytes = self.stats.live_bytes;
    }

    pub fn expectZeroLeaks(self: *const AccountingAllocator) !void {
        try std.testing.expectEqual(@as(usize, 0), self.stats.live_allocs);
        try std.testing.expectEqual(@as(usize, 0), self.stats.live_bytes);
    }

    const vtable: std.mem.Allocator.VTable = .{
        .alloc = alloc,
        .resize = resize,
        .remap = remap,
        .free = free,
    };

    fn wouldExceedLimit(self: *const AccountingAllocator, added_bytes: usize) bool {
        const limit = self.max_live_bytes orelse return false;
        const projected = std.math.add(usize, self.stats.live_bytes, added_bytes) catch return true;
        return projected > limit;
    }

    fn backing(self: *AccountingAllocator, len: usize) std.mem.Allocator {
        return if (len >= self.page_threshold) std.heap.page_allocator else self.child;
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *AccountingAllocator = @ptrCast(@alignCast(ctx));
        self.lock();
        defer self.unlock();
        if (self.wouldExceedLimit(len)) {
            self.stats.oom_reject_count += 1;
            return null;
        }
        const ptr = self.backing(len).rawAlloc(len, alignment, ret_addr) orelse return null;
        self.stats.alloc_count += 1;
        self.stats.live_allocs += 1;
        self.stats.live_bytes += len;
        self.stats.total_bytes_allocated += len;
        if (self.stats.live_bytes > self.stats.peak_bytes) {
            self.stats.peak_bytes = self.stats.live_bytes;
        }
        return ptr;
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *AccountingAllocator = @ptrCast(@alignCast(ctx));
        self.lock();
        defer self.unlock();
        if (new_len > memory.len and self.wouldExceedLimit(new_len - memory.len)) {
            self.stats.oom_reject_count += 1;
            return false;
        }
        if ((memory.len >= self.page_threshold) != (new_len >= self.page_threshold)) return false;
        if (!self.backing(memory.len).rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.stats.resize_count += 1;
        if (new_len >= memory.len) {
            const delta = new_len - memory.len;
            self.stats.live_bytes += delta;
            self.stats.total_bytes_allocated += delta;
            if (self.stats.live_bytes > self.stats.peak_bytes) {
                self.stats.peak_bytes = self.stats.live_bytes;
            }
        } else {
            self.stats.live_bytes -= (memory.len - new_len);
        }
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *AccountingAllocator = @ptrCast(@alignCast(ctx));
        self.lock();
        defer self.unlock();
        if (new_len > memory.len and self.wouldExceedLimit(new_len - memory.len)) {
            self.stats.oom_reject_count += 1;
            return null;
        }
        if ((memory.len >= self.page_threshold) != (new_len >= self.page_threshold)) return null;
        const ptr = self.backing(memory.len).rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.stats.remap_count += 1;
        if (new_len >= memory.len) {
            const delta = new_len - memory.len;
            self.stats.live_bytes += delta;
            self.stats.total_bytes_allocated += delta;
            if (self.stats.live_bytes > self.stats.peak_bytes) {
                self.stats.peak_bytes = self.stats.live_bytes;
            }
        } else {
            self.stats.live_bytes -= (memory.len - new_len);
        }
        return ptr;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *AccountingAllocator = @ptrCast(@alignCast(ctx));
        self.lock();
        defer self.unlock();
        self.backing(memory.len).rawFree(memory, alignment, ret_addr);
        self.stats.free_count += 1;
        std.debug.assert(self.stats.live_allocs >= 1);
        std.debug.assert(self.stats.live_bytes >= memory.len);
        self.stats.live_allocs -= 1;
        self.stats.live_bytes -= memory.len;
    }
};

test "accounting allocator tracks live, peak, and rejects over budget" {
    var acct = AccountingAllocator.initWithLimit(std.testing.allocator, 128);
    const a = acct.allocator();

    const p1 = try a.alloc(u8, 64);
    try std.testing.expectEqual(@as(usize, 64), acct.stats.live_bytes);
    try std.testing.expectEqual(@as(usize, 64), acct.stats.peak_bytes);

    try std.testing.expectError(error.OutOfMemory, a.alloc(u8, 65));
    try std.testing.expectEqual(@as(usize, 1), acct.stats.oom_reject_count);

    const p2 = try a.alloc(u8, 64);
    try std.testing.expectEqual(@as(usize, 128), acct.stats.peak_bytes);

    a.free(p1);
    try std.testing.expectEqual(@as(usize, 64), acct.stats.live_bytes);
    a.free(p2);
    try acct.expectZeroLeaks();
}

test "large buffers return to the correct backing allocator across resize boundaries" {
    var acct = AccountingAllocator.initWithLimit(std.testing.allocator, 16384);
    acct.page_threshold = 4096;
    const a = acct.allocator();
    {
        var buf = try a.alloc(u8, 1024);
        defer a.free(buf);
        buf[0] = 42;
        try std.testing.expect(!a.resize(buf, 4096));
        try std.testing.expect(a.remap(buf, 4096) == null);
        // A cross-allocator copy needs room for both buffers, even on shrink.
        acct.max_live_bytes = 1024 + 4096 - 1;
        try std.testing.expectError(error.OutOfMemory, a.realloc(buf, 4096));
        try std.testing.expectEqual(@as(usize, 1024), acct.stats.live_bytes);
        try std.testing.expectEqual(@as(u8, 42), buf[0]);
        acct.max_live_bytes = 1024 + 4096;
        buf = try a.realloc(buf, 4096);
        try std.testing.expectEqual(@as(usize, 4096), acct.stats.live_bytes);
        try std.testing.expectEqual(@as(usize, 5120), acct.stats.peak_bytes);
        try std.testing.expectError(error.OutOfMemory, a.alloc(u8, 1025));
        try std.testing.expect(!a.resize(buf, 1024));
        try std.testing.expect(a.remap(buf, 1024) == null);
        acct.max_live_bytes = 5120 - 1;
        try std.testing.expectError(error.OutOfMemory, a.realloc(buf, 1024));
        try std.testing.expectEqual(@as(usize, 4096), acct.stats.live_bytes);
        acct.max_live_bytes = 5120;
        buf = try a.realloc(buf, 1024);
        try std.testing.expectEqual(@as(u8, 42), buf[0]);
    }
    try acct.expectZeroLeaks();
}
