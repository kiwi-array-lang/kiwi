const std = @import("std");
const accounting = @import("../accounting_allocator.zig");
const heap_mod = @import("../heap.zig");
const array_mod = @import("../array.zig");
const compile_mod = @import("../compile.zig");
const vm_mod = @import("../vm.zig");

const Heap = heap_mod.Heap;
const SymbolTable = compile_mod.SymbolTable;
const Vm = vm_mod.Vm;

// ---------------------------------------------------------------------------
// End-to-End VM, Closure, Conditional, OOM & Fuzz Tests
// ---------------------------------------------------------------------------

test "VM executes K arithmetic, vectors, lambdas, closures, projections, cond, and adverbs with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();
        var syms = try SymbolTable.init(acct.allocator());
        defer syms.deinit();
        var vm = try Vm.init(acct.allocator(), &heap, &syms);
        defer vm.deinit();

        // Right-to-left precedence & dot product via SIMD + fast_adverb_1
        {
            const r1 = try vm.evalSource("2*5+3");
            defer heap.release(r1);
            try std.testing.expectEqual(@as(i64, 16), r1.asInt());

            const r2 = try vm.evalSource("+/1 2 3*4 5 6");
            defer heap.release(r2);
            try std.testing.expectEqual(@as(i64, 32), r2.asInt());

            const r3 = try vm.evalSource("+/101b+011b");
            defer heap.release(r3);
            try std.testing.expectEqual(@as(i64, 4), r3.asInt());
        }

        // Postfix adverbs take the full expression on their right.
        const cases = [_]struct { []const u8, i64 }{
            .{ "f:{x+y};f/!10", 45 },
            .{ "{x+y}/!10", 45 },
            .{ "f:{x+y};f/(!10)", 45 },
            .{ "{x-y}/|!11", -35 },
            .{ "+/{x+y}\\!5", 20 },
            .{ "+/{x*x}'!5", 30 },
            .{ "f:{x+y};*((f/)!10)", 10 },
        };
        for (cases) |case| {
            const result = try vm.evalSource(case[0]);
            defer heap.release(result);
            try std.testing.expectEqual(case[1], result.asInt());
        }

        // Prefix scan & range & reverse
        {
            const r = try vm.evalSource("+\\1 2 3 4");
            defer heap.release(r);
            try std.testing.expectEqual(@as(usize, 4), array_mod.arrayLen(r.asObj()));
            try std.testing.expectEqual(@as(i64, 10), (try array_mod.getElement(&heap, r.asObj(), 3)).asInt());

            const r2 = try vm.evalSource("+/|!10");
            defer heap.release(r2);
            try std.testing.expectEqual(@as(i64, 45), r2.asInt());
        }

        // Lambdas, lexical closures (upvalues), projections, and short-circuiting `$[...]`
        {
            const r = try vm.evalSource("adder:{[k] {k+x}}; inc10:adder 10; inc10 32");
            defer heap.release(r);
            try std.testing.expectEqual(@as(i64, 42), r.asInt());

            const r_proj = try vm.evalSource("f:{x-y}; sub3:f[;3]; sub3 10");
            defer heap.release(r_proj);
            try std.testing.expectEqual(@as(i64, 7), r_proj.asInt());

            const r_lproj = try vm.evalSource("add5:(5+); add5 17");
            defer heap.release(r_lproj);
            try std.testing.expectEqual(@as(i64, 22), r_lproj.asInt());

            // Short-circuit cond: untaken branch calls undefined `nope` and must NOT error!
            const r_cond = try vm.evalSource("$[1b;42;nope 1]");
            defer heap.release(r_cond);
            try std.testing.expectEqual(@as(i64, 42), r_cond.asInt());

            // Converge adverb `/` with short-circuit `$[...]`
            const r_conv = try vm.evalSource("({$[x<5;x+1;x]}/)0");
            defer heap.release(r_conv);
            try std.testing.expectEqual(@as(i64, 5), r_conv.asInt());

            // Recursive factorial
            const r_fact = try vm.evalSource("fact:{$[x<2;1;x*fact x-1]}; fact 6");
            defer heap.release(r_fact);
            try std.testing.expectEqual(@as(i64, 720), r_fact.asInt());
        }

        // Compound assign & spaced minus
        {
            const r = try vm.evalSource("a:10; a+:5; a*:2; a");
            defer heap.release(r);
            try std.testing.expectEqual(@as(i64, 30), r.asInt());

            const r_neg = try vm.evalSource("+/- 1 -2");
            defer heap.release(r_neg);
            try std.testing.expectEqual(@as(i64, 1), r_neg.asInt());
        }
    }
    try acct.expectZeroLeaks();
}

fn vmOomScenario(allocator: std.mem.Allocator) !void {
    var heap = Heap.init(allocator, 0);
    defer heap.deinit();
    var syms = try SymbolTable.init(allocator);
    defer syms.deinit();
    var vm = try Vm.init(allocator, &heap, &syms);
    defer vm.deinit();

    const r = try vm.evalSource("f:{[k] {k+x}}; g:f 10; +/g 1 2 3 4");
    defer heap.release(r);
}

test "OOM fault injection across lex -> parse -> compile -> VM leaks zero bytes" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, vmOomScenario, .{});
}

fn fuzzVmEval(_: void, smith: *std.testing.Smith) !void {
    var raw: [64]u8 = undefined;
    const n = smith.slice(&raw);
    const src = raw[0..n];

    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();
        var syms = try SymbolTable.init(acct.allocator());
        defer syms.deinit();
        var vm = try Vm.init(acct.allocator(), &heap, &syms);
        defer vm.deinit();
        vm.max_steps = 256;

        if (vm.evalSource(src)) |res| {
            heap.release(res);
        } else |_| {}
    }
    try acct.expectZeroLeaks();
}

test "fuzz lex -> parse -> compile -> VM on arbitrary bytes (no panic, step-bounded, 0 leaks)" {
    try std.testing.fuzz({}, fuzzVmEval, .{
        .corpus = &.{
            "1+2",
            "+/1 2 3*4 5 6",
            "{$[x<3;x+1;x]}/0",
            "f:{x+y}; f[;2] 5",
            "- 1 -2",
            "(((()))",
            "{[a;b] a+:b; a}[1;2]",
        },
    });
}
