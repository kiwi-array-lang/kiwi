const std = @import("std");
const accounting = @import("../accounting_allocator.zig");
const array_mod = @import("../array.zig");
const Session = @import("../session.zig").Session;
const ipc = @import("../ipc.zig");
const encodeIpcStream = ipc.encodeIpcStream;
const decodeIpc = ipc.decodeIpc;

// ---------------------------------------------------------------------------
// Zero-Leak Unit Test (toipc -> fromipc round-trip)
// ---------------------------------------------------------------------------

test "Arrow IPC stream encoder and decoder round-trip tables with nulls, strings, and symbols with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0 });
        defer s.destroy();

        const tbl = try s.eval("+`sym`px`qty`ok!(`AAPL`MSFT`AAPL;10.5 0n 20.0;2 0N 3;101b)");
        defer s.heap.release(tbl);

        const ipc_bytes = try encodeIpcStream(s, tbl);
        defer s.heap.release(ipc_bytes);
        const dense = try array_mod.ensureDense(&s.heap, @constCast(ipc_bytes.asObj()));
        defer s.heap.releaseHeader(&dense.header);

        const dec = try decodeIpc(s, dense.payloadConst(.u8));
        defer s.heap.release(dec);
        try s.vm.setGlobal(try s.symbols.intern("t2"), dec);

        const check = try s.evalRender(
            acct.allocator(),
            "(3=#t2)&(t2[`sym][1]~\"MSFT\")&(010b~^t2[`px])&(010b~^t2[`qty])&(101b~t2[`ok])&(81.0=+/0^t2[`px]*0^t2[`qty])",
        );
        defer acct.allocator().free(check);
        try std.testing.expectEqualStrings("1b", check);
    }
    try acct.expectZeroLeaks();
}
