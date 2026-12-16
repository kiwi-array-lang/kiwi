const std = @import("std");
const ast_mod = @import("ast.zig");
const session_mod = @import("session.zig");
const render_mod = @import("render.zig");
const value_mod = @import("value.zig");

const Session = session_mod.Session;
const KError = value_mod.KError;

pub const refcard: []const u8 = @embedFile("refcard.txt");

/// Language-only reference card (omits the leading CLI usage header) for embedded and web REPLs.
pub const repl_refcard: []const u8 = blk: {
    const marker = "\n\n";
    if (std.mem.indexOf(u8, refcard, marker)) |idx| {
        break :blk std.mem.trimEnd(u8, refcard[idx + marker.len ..], "\n");
    }
    break :blk std.mem.trimEnd(u8, refcard, "\n");
};

pub const EvalOutcome = union(enum) {
    empty,
    quit,
    ok: []u8, // caller owns slice allocated with `allocator`
    err: []const u8, // static error name
};

/// Returns `false` if `line` is a pure top-level assignment (`a:1`, `a[0]:2`, `a+:1`) or ends with `;`,
/// matching Kiwi REPL / browser / Apple app transcript echo rules.
pub fn lineShouldEcho(allocator: std.mem.Allocator, raw_line: []const u8) bool {
    const trimmed = std.mem.trim(u8, raw_line, " \t\r\n");
    if (trimmed.len == 0 or trimmed[0] == '/' or trimmed[trimmed.len - 1] == ';') return false;
    var parsed = ast_mod.parse(allocator, trimmed) catch return true;
    defer parsed.deinit(allocator);
    const root_node = parsed.nodes.items[parsed.root];
    return switch (root_node) {
        .assign, .index_assign => false,
        .seq => |s| blk: {
            if (s.items_len == 0) break :blk false;
            const last = parsed.nodes.items[parsed.extraSlice(s.items_start, s.items_len)[s.items_len - 1]];
            break :blk switch (last) {
                .assign, .index_assign => false,
                else => true,
            };
        },
        else => true,
    };
}

/// Shared single-line / script evaluator used by CLI/REPL, Wasm API, and C bridge.
/// Keeps formatting, directive handling (`\\`), and suppression rules in one place.
pub fn evalLine(allocator: std.mem.Allocator, session: *Session, raw_line: []const u8) KError!EvalOutcome {
    return evalLineTagged(allocator, session, raw_line, 0);
}

pub fn evalLineTagged(allocator: std.mem.Allocator, session: *Session, raw_line: []const u8, source_id: u32) KError!EvalOutcome {
    session.vm.trace_output.clearRetainingCapacity();
    const trimmed = std.mem.trim(u8, raw_line, " \t\r\n");
    if (trimmed.len == 0) return .empty;
    if (std.mem.eql(u8, trimmed, "\\\\")) return .quit;
    if (std.mem.eql(u8, trimmed, "\\h")) return .{ .ok = try allocator.dupe(u8, repl_refcard) };
    if (trimmed[0] == '/' and std.mem.indexOfScalar(u8, trimmed, '\n') == null) return .empty;

    const suppress_output = trimmed[trimmed.len - 1] == ';';
    const val = session.vm.evalTagged(raw_line, source_id) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{ .err = @errorName(err) };
    };
    defer session.heap.release(val);

    if (suppress_output or val.isNil()) return .empty;
    const text = try render_mod.formatValue(allocator, &session.heap, &session.symbols, val);
    return .{ .ok = text };
}

test "repl_eval handles empty lines, comments, suppression, quit, values, and errors" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();

    try std.testing.expectEqual(EvalOutcome.empty, try evalLine(alloc, s, "   / comment"));
    try std.testing.expectEqual(EvalOutcome.quit, try evalLine(alloc, s, "\\\\"));
    try std.testing.expectEqual(EvalOutcome.empty, try evalLine(alloc, s, "a:42;"));

    const r1 = try evalLine(alloc, s, "a+8");
    defer alloc.free(r1.ok);
    try std.testing.expectEqualStrings("50", r1.ok);

    const r2 = try evalLine(alloc, s, "unknown_name");
    try std.testing.expectEqualStrings("Name", r2.err);

    const rh = try evalLine(alloc, s, "\\h");
    defer alloc.free(rh.ok);
    try std.testing.expect(std.mem.indexOf(u8, rh.ok, "builtins (27)") != null);
    try std.testing.expect(std.mem.indexOf(u8, rh.ok, "usage: kiwi") == null);
}

test "trace prints once per evaluation in execution order and preserves the value" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "2+ \\1 2 3", "1 2 3\n", "3 4 5" },
        .{ "2+\\1 2 3", "", "3 5 8" },
        .{ "+/ \\!5", "0 1 2 3 4\n", "10" },
        .{ "f:{x+ \\y};f[2;3]", "3\n", "5" },
        .{ "f:{a:x*x;\\a;a+1};f 4", "16\n", "17" },
        .{ "(\\1)+ \\2", "2\n1\n", "3" },
        .{ "\\1; . \"\\\\2\";3", "1\n2\n", "3" },
        .{ "a: \\!4;a[0]:42;a", "0 1 2 3\n", "42 1 2 3" },
        .{ "$[0;\\1;42]", "", "42" },
        .{ "1 2,\\:3 4", "", "(1 3 4\n 2 3 4)" },
    }) |case| {
        const result = try evalLine(alloc, s, case[0]);
        try std.testing.expect(result == .ok);
        defer alloc.free(result.ok);
        try std.testing.expectEqualStrings(case[1], s.vm.trace_output.items);
        try std.testing.expectEqualStrings(case[2], result.ok);
    }
    try std.testing.expect(try evalLine(alloc, s, "\\\"debug message\";") == .empty);
    try std.testing.expectEqualStrings("\"debug message\"\n", s.vm.trace_output.items);
    try std.testing.expect(try evalLine(alloc, s, "\\3;missing") == .err);
    try std.testing.expectEqualStrings("3\n", s.vm.trace_output.items);
    try std.testing.expect(try evalLine(alloc, s, "/ comment") == .empty);
    try std.testing.expectEqual(0, s.vm.trace_output.items.len);
}
