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
    max_live_bytes: ?usize = null,
    stats: Stats = .{},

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

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *AccountingAllocator = @ptrCast(@alignCast(ctx));
        if (self.wouldExceedLimit(len)) {
            self.stats.oom_reject_count += 1;
            return null;
        }
        const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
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
        if (new_len > memory.len and self.wouldExceedLimit(new_len - memory.len)) {
            self.stats.oom_reject_count += 1;
            return false;
        }
        if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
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
        if (new_len > memory.len and self.wouldExceedLimit(new_len - memory.len)) {
            self.stats.oom_reject_count += 1;
            return null;
        }
        const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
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
        self.child.rawFree(memory, alignment, ret_addr);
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
