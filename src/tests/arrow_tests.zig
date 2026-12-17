const std = @import("std");
const accounting = @import("../accounting_allocator.zig");
const value_mod = @import("../value.zig");
const session_mod = @import("../session.zig");
const arrow = @import("../arrow.zig");

const Value = value_mod.Value;
const Session = session_mod.Session;
const ArrowSchema = arrow.ArrowSchema;
const ArrowArray = arrow.ArrowArray;
const OwnerHooks = arrow.OwnerHooks;
const Utf8ViewItem = arrow.Utf8ViewItem;
const exportValue = arrow.exportValue;
const importArray = arrow.importArray;
const releaseSchema = arrow.releaseSchema;
const releaseArray = arrow.releaseArray;

// ---------------------------------------------------------------------------
// Zero-Leak Unit Tests (Round-Trip Vectors, Tables, Nulls, Dates, Dicts, Utf8View)
// ---------------------------------------------------------------------------

test "Arrow C Data Interface round-trips numeric vectors, tables, symbols, strings, nulls, and dates with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0 });
        defer s.destroy();

        // 1. Export a Kiwi TableObj (symbols, floats with null, ints with null, strings) -> re-import into Kiwi
        const tbl = try s.eval("+`sym`px`qty`tag!(`AAPL`MSFT`AAPL;10.5 0n 20.0;2 0N 3;(\"a\";\"bb\";\"ccc\"))");
        defer s.heap.release(tbl);

        var sc: ArrowSchema = .{};
        var ar: ArrowArray = .{};
        try exportValue(acct.allocator(), s, .{}, tbl, null, &sc, &ar);
        defer releaseSchema(&sc);
        defer releaseArray(&ar);

        try std.testing.expectEqual(@as(i64, 3), ar.length);
        try std.testing.expectEqual(@as(i64, 4), ar.n_children);
        try std.testing.expectEqualStrings("+s", std.mem.span(sc.format.?));

        const reimp = try importArray(s, &sc, &ar);
        defer s.heap.release(reimp);
        try s.vm.setGlobal(try s.symbols.intern("t2"), reimp);

        const check = try s.evalRender(
            acct.allocator(),
            "(3=#t2)&(t2[`sym]~`AAPL`MSFT`AAPL)&(010b~^t2[`px])&(010b~^t2[`qty])&(t2[`tag][2]~\"ccc\")&(81.0=+/0^t2[`px]*0^t2[`qty])",
        );
        defer acct.allocator().free(check);
        try std.testing.expectEqualStrings("1b", check);

        // 2. Import Arrow date32 (`tdD`) -> K2000 date offset (-10957)
        const unix_days = [_]i32{ 10957, 10958, 10956 }; // 2000-01-01, 2000-01-02, 1999-12-31
        var d_bufs = [_]?*const anyopaque{ null, @ptrCast(&unix_days) };
        const d_schema = ArrowSchema{ .format = "tdD", .name = "dt" };
        const d_arr = ArrowArray{ .length = 3, .null_count = 0, .n_buffers = 2, .buffers = &d_bufs };
        const d_val = try importArray(s, &d_schema, &d_arr);
        defer s.heap.release(d_val);
        try s.vm.setGlobal(try s.symbols.intern("dts"), d_val);
        const d_check = try s.evalRender(acct.allocator(), "dts~(date[2000;1;1];date[2000;1;2];date[1999;12;31])");
        defer acct.allocator().free(d_check);
        try std.testing.expectEqualStrings("1b", d_check);

        // 3. Import Arrow utf8_view (`vu`: inline <=12B and out-of-line >12B)
        const long_str = "hello_from_polars_utf8_view";
        const v0: Utf8ViewItem = .{ .len = 4, .prefix = .{ 'k', 'i', 'w', 'i' }, .buf_idx = 0, .offset = 0 };
        const v1: Utf8ViewItem = .{
            .len = long_str.len,
            .prefix = .{ 'h', 'e', 'l', 'l' },
            .buf_idx = 0,
            .offset = 0,
        };
        const views = [_]Utf8ViewItem{ v0, v1 };
        var vu_bufs = [_]?*const anyopaque{ null, @ptrCast(&views), @ptrCast(long_str.ptr) };
        const vu_schema = ArrowSchema{ .format = "vu", .name = "s" };
        const vu_arr = ArrowArray{ .length = 2, .null_count = 0, .n_buffers = 3, .buffers = &vu_bufs };
        const vu_val = try importArray(s, &vu_schema, &vu_arr);
        defer s.heap.release(vu_val);
        try s.vm.setGlobal(try s.symbols.intern("vs"), vu_val);
        const vu_check = try s.evalRender(acct.allocator(), "(vs[0]~\"kiwi\")&(vs[1]~\"hello_from_polars_utf8_view\")");
        defer acct.allocator().free(vu_check);
        try std.testing.expectEqualStrings("1b", vu_check);
    }
    try acct.expectZeroLeaks();
}

fn exportOom(alloc: std.mem.Allocator, session: *Session, table: Value) !void {
    var schema: ArrowSchema = .{};
    var array: ArrowArray = .{};
    const Owner = struct {
        fn retain(ctx: *anyopaque) void {
            const count: *usize = @ptrCast(@alignCast(ctx));
            count.* += 1;
        }
        fn release(ctx: *anyopaque) void {
            const count: *usize = @ptrCast(@alignCast(ctx));
            count.* -= 1;
        }
    };
    var refs: usize = 0;
    defer std.testing.expectEqual(0, refs) catch @panic("unbalanced Arrow owner hooks");
    const hooks = OwnerHooks{ .ctx = &refs, .retain = Owner.retain, .release = Owner.release };
    try exportValue(alloc, session, hooks, table, null, &schema, &array);
    defer releaseSchema(&schema);
    defer releaseArray(&array);
    try std.testing.expectEqual(3, schema.n_children);
    try std.testing.expectEqual(3, array.length);
}

test "partial Arrow exports release numeric, UTF-8 and dictionary children on OOM" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    const table = try s.eval("+`n`s`k!(1.0 0n 3.0;(\"one\";\"two\";\"three\");`a`b`a)");
    defer s.heap.release(table);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, exportOom, .{ s, table });
}
