const std = @import("std");
const array = @import("../array.zig");

const Session = @import("../session.zig").Session;

test "roll bounds, distribution, permutation and sparse sampling under a memory limit" {
    var acct = @import("../accounting_allocator.zig").AccountingAllocator.init(std.testing.allocator);
    const s = try Session.create(acct.allocator(), .{});
    defer s.destroy();
    acct.max_live_bytes = acct.stats.live_bytes + 1024 * 1024;
    s.vm.prng = .init(42);
    const rolls = try s.eval("40000?4");
    defer s.heap.release(rolls);
    var bins: [4]usize = @splat(0);
    for (array.contiguousSlice(.i64, rolls.asObj()).?) |x| {
        try std.testing.expect(x >= 0 and x < 4);
        bins[@intCast(x)] += 1;
    }
    for (bins) |hits| try std.testing.expect(hits > 9300 and hits < 10700);
    const draws = try s.eval("?1000");
    defer s.heap.release(draws);
    const floats = array.contiguousSlice(.f64, draws.asObj()).?;
    try std.testing.expectEqual(1000, floats.len);
    for (floats) |x| try std.testing.expect(x >= 0 and x < 1);

    const scaled = try s.eval("1000?1.5");
    defer s.heap.release(scaled);
    for (array.contiguousSlice(.f64, scaled.asObj()).?) |x| try std.testing.expect(x >= 0 and x < 1.5);

    for ([_]i64{ 128, 200, 520, 10000000000 }) |limit| {
        var buf: [64]u8 = undefined;
        const result = try s.eval(try std.fmt.bufPrint(&buf, "-128?{d}", .{limit}));
        defer s.heap.release(result);
        const items = array.contiguousSlice(.i64, result.asObj()).?;
        try std.testing.expectEqual(128, items.len);
        for (items, 0..) |x, i| {
            try std.testing.expect(x >= 0 and x < limit);
            try std.testing.expect(std.mem.indexOfScalar(i64, items[0..i], x) == null);
        }
    }
}

test "question mark preserves collection operations, sample shape and errors" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    s.vm.prng = .init(123);
    for ([_]struct { []const u8, []const u8 }{
        .{ "0?0", "!0" },
        .{ "1?1", ",0" },
        .{ "f:?[;1];f 3", "0 0 0" },
        .{ "#5?0", "5" },
        .{ "3?\"\"", "\"   \"" },
        .{ "{x@<x}0N?\"abracadabra\"", "\"aaaaabbcdrr\"" },
        .{ "{x@<x}[-3?10 10 20]", "10 10 20" },
        .{ "{x@<x}[-26?\"a\"]", "\"abcdefghijklmnopqrstuvwxyz\"" },
        .{ "?3 3 2", "3 2" },
        .{ "3 3 2?2", "2" },
        .{ "#?-5?10", "5" },
        .{ "x:3;(?x)?x", "0N" },
        .{ "x:3;(#?)x", "3" },
    }) |case| {
        const text = try s.evalRender(alloc, case[0]);
        defer alloc.free(text);
        try std.testing.expectEqualStrings(case[1], text);
    }
    try std.testing.expectError(error.Length, s.eval("-4?3"));
    try std.testing.expectError(error.Domain, s.eval("?-1"));
    try std.testing.expectError(error.Domain, s.eval("3?-1"));
    try std.testing.expectError(error.Domain, s.eval("#?-1"));
    try std.testing.expectError(error.OutOfMemory, s.eval("?9223372036854775807"));
}

test "optimized scalar question mark advances the per-session stream exactly once" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    const reference = try Session.create(alloc, .{});
    defer reference.destroy();
    s.vm.prng = .init(7);
    reference.vm.prng = .init(7);
    for ([_][]const u8{ "#?5", "f:#?;f 5", "x:5;(?x)?x" }) |expr| {
        s.heap.release(try s.eval(expr));
        reference.heap.release(try reference.eval("?5"));
        const actual = try s.evalRender(alloc, "5?0");
        defer alloc.free(actual);
        const expected = try reference.evalRender(alloc, "5?0");
        defer alloc.free(expected);
        try std.testing.expectEqualStrings(expected, actual);
    }
}
