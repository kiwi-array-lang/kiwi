const std = @import("std");
const builtin = @import("builtin");
const accounting = @import("../accounting_allocator.zig");
const value_mod = @import("../value.zig");
const heap_mod = @import("../heap.zig");
const array_mod = @import("../array.zig");
const compile_mod = @import("../compile.zig");
const verbs_mod = @import("../verbs.zig");
const table_mod = @import("../table.zig");
const Session = @import("../session.zig").Session;

const Value = value_mod.Value;
const DenseHeader = heap_mod.DenseHeader;

// ---------------------------------------------------------------------------
// Milestone 4 End-to-End Tests (Verbs, Adverbs, Dicts, Tables, Natives, OOM)
// ---------------------------------------------------------------------------

test "Session executes core K verbs, adverbs, dicts, tables, amend, CSV, JSON, and dates with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{});
        defer s.destroy();

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            .{ .expr = "1+2", .expected = "3" },
            .{ .expr = "+/1 2 3*4 5 6", .expected = "32" },
            .{ .expr = "+\\1 2 3 4", .expected = "1 3 6 10" },
            .{ .expr = "!5", .expected = "0 1 2 3 4" },
            .{ .expr = "&00110011b", .expected = "2 3 6 7" },
            .{ .expr = "|1 2 3 4", .expected = "4 3 2 1" },
            .{ .expr = "<5 7 0 12", .expected = "2 0 1 3" },
            .{ .expr = ">5 7 0 12", .expected = "3 1 0 2" },
            .{ .expr = "~1 0 1", .expected = "010b" },
            .{ .expr = "`I$\"23\"", .expected = "23" },
            .{ .expr = "`i$\"23\"", .expected = "50 51" },
            .{ .expr = "\"abracadabra\"^\"bc\"", .expected = "\"araadara\"" },
            .{ .expr = "1 3 2 5 1 2 3^1 3 5", .expected = "2 2" },
            .{ .expr = "?\"mississippi\"", .expected = "\"misp\"" },
            .{ .expr = "+':4 8 16", .expected = "4 12 24" },
            .{ .expr = "-':4 8 16", .expected = "4 4 8" },
            .{ .expr = "2+/:0 1 2", .expected = "2 3 4" },
            .{ .expr = "\",\"/(\"a\";\"bb\";\"c\")", .expected = "\"a,bb,c\"" },
            .{ .expr = "@[1 2 3;1;:;9]", .expected = "1 9 3" },
            .{ .expr = "@[1 2 3;1;+;10]", .expected = "1 12 3" },
            .{ .expr = "d:`a`b!1 2; d[`b]", .expected = "2" },
            .{ .expr = "t:+`a`b!(1 2 3;4 5 6); +/t[`b]", .expected = "15" },
            .{ .expr = "t:+`a`b!(1 2 3;4 5 6); #t", .expected = "3" },
            .{ .expr = "date[2000;1;1]", .expected = "0" },
            .{ .expr = "t:fromcsv \"x,y\\n1,10\\n2,20\\n3,30\"; +/t[`y]", .expected = "60" },
            .{ .expr = "t:fromcsv \"name,val\\n\\\"a,b\\\",1.5\\n\\\"c\\\"\\\"d\\\",\\n\"; (t[`name][0]~\"a,b\")&(t[`name][1]~\"c\\\"d\")&1=+/^t[`val]", .expected = "1b" },
            .{ .expr = "t:fromcsv \"k,v\\n\\\"a,b\\\",10\\nx,20\\n\"; t2:fromcsv tocsv t; (30=+/t2[`v])&(t2[`k][0]~\"a,b\")", .expected = "1b" },
            .{ .expr = "j:fromjson \"{\\\"a\\\":[1,2,3]}\"; +/j[`a]", .expected = "6" },
            .{ .expr = "j:fromjson tojson `a`b!(1 2;\"hi\"); (3=+/j[`a])&(j[`b]~\"hi\")", .expected = "1b" },
            .{ .expr = "s:\"this  is  spaced\"; s@&0=0&':s=\" \"", .expected = "\"this is spaced\"" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }

        // Native file read/write round-trip (`write` -> `read` -> `fromcsv` -> `tocsv`)
        if (comptime builtin.os.tag != .freestanding) {
            const tmp_path = "/tmp/kiwi_v2_io_roundtrip_test.csv";
            defer _ = std.c.unlink(tmp_path);
            const got_io = try s.evalRender(
                acct.allocator(),
                "t:+`sym`px`qty!(`a`b;10.5 20.0;2 3); n:write[\"" ++ tmp_path ++ "\";tocsv t]; t2:fromcsv read \"" ++ tmp_path ++ "\"; (+/t2[`px]*t2[`qty];n>0)",
            );
            defer acct.allocator().free(got_io);
            try std.testing.expectEqualStrings("(81.0;1b)", got_io);
        }
    }
    try acct.expectZeroLeaks();
}

fn sessionOomScenario(allocator: std.mem.Allocator) !void {
    const s = try Session.create(allocator, .{});
    defer s.destroy();
    const out = try s.evalRender(allocator, "t:+`a`b!(1 2 3;4 5 6); +/t[`b]");
    defer allocator.free(out);
}

test "OOM fault injection across Session + verbs + tables + render leaks zero bytes" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, sessionOomScenario, .{});
}

test "uniform table and dict structural, pervasive, and adverb semantics leak zero bytes" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0 });
        defer s.destroy();

        const setup =
            "t:+`a`b!(1 2 3 4;10 20 30 40);" ++
            "t2:+`a`b!(5 6;50 60);" ++
            "t3:+`c`d!(100 200 300 400;1 2 3 4);" ++
            "d:`a`b`c!10 20 30;" ++
            "d2:`b`c`d!1 2 3;" ++
            "r:`a`b!9 90;";
        const init_out = try s.evalRender(acct.allocator(), setup);
        acct.allocator().free(init_out);

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            // Take / drop on tables & dicts
            .{ .expr = "2#t", .expected = "+`a`b!(1 2;10 20)" },
            .{ .expr = "-2#t", .expected = "+`a`b!(3 4;30 40)" },
            .{ .expr = "0#t", .expected = "+`a`b!(!0;!0)" },
            .{ .expr = "6#t", .expected = "+`a`b!(1 2 3 4 1 2;10 20 30 40 10 20)" },
            .{ .expr = "`b`a#t", .expected = "+`b`a!(10 20 30 40;1 2 3 4)" },
            .{ .expr = "(,`a)#t", .expected = "+(,`a)!,1 2 3 4" },
            .{ .expr = "2#d", .expected = "`a`b!10 20" },
            .{ .expr = "-2#d", .expected = "`b`c!20 30" },
            .{ .expr = "0#d", .expected = "(0#`)!!0" },
            .{ .expr = "5#d", .expected = "`a`b`c`a`b!10 20 30 10 20" },
            .{ .expr = "`a`c#d", .expected = "`a`c!10 30" },
            .{ .expr = "2_t", .expected = "+`a`b!(3 4;30 40)" },
            .{ .expr = "-2_t", .expected = "+`a`b!(1 2;10 20)" },
            .{ .expr = "t_1", .expected = "+`a`b!(1 3 4;10 30 40)" },
            .{ .expr = "`a_t", .expected = "+(,`b)!,10 20 30 40" },
            .{ .expr = "t_`a", .expected = "+(,`b)!,10 20 30 40" },
            .{ .expr = "1_d", .expected = "`b`c!20 30" },
            .{ .expr = "-1_d", .expected = "`a`b!10 20" },
            .{ .expr = "d_`b", .expected = "`a`c!10 30" },
            .{ .expr = "`b_d", .expected = "`a`c!10 30" },
            // Reverse, grade, concat, horizontal join, type
            .{ .expr = "|t", .expected = "+`a`b!(4 3 2 1;40 30 20 10)" },
            .{ .expr = "<t", .expected = "0 1 2 3" },
            .{ .expr = ">t", .expected = "3 2 1 0" },
            .{ .expr = "<+`k`v!(2 1 1 2;30 20 10 5)", .expected = "2 1 3 0" },
            .{ .expr = "t,r", .expected = "+`a`b!(1 2 3 4 9;10 20 30 40 90)" },
            .{ .expr = "t,'t3", .expected = "+`a`b`c`d!(1 2 3 4;10 20 30 40;100 200 300 400;1 2 3 4)" },
            .{ .expr = "@t", .expected = "`M" },
            // Adverbs on tables & dicts
            .{ .expr = "#'t", .expected = "2 2 2 2" },
            .{ .expr = "{(x`a)+x`b}'t", .expected = "11 22 33 44" },
            .{ .expr = "+/t", .expected = "`a`b!10 100" },
            .{ .expr = "+\\t", .expected = "+`a`b!(1 3 6 10;10 30 60 100)" },
            .{ .expr = "-':t", .expected = "+`a`b!(1 1 1 1;10 10 10 10)" },
            .{ .expr = "-':d", .expected = "`a`b`c!10 10 10" },
            // Pervasive unary & binary ops on tables & dicts
            .{ .expr = "-t", .expected = "+`a`b!(-1 -2 -3 -4;-10 -20 -30 -40)" },
            .{ .expr = "t+1", .expected = "+`a`b!(2 3 4 5;11 21 31 41)" },
            .{ .expr = "t+t", .expected = "+`a`b!(2 4 6 8;20 40 60 80)" },
            .{ .expr = "t=2", .expected = "+`a`b!(0100b;0000b)" },
            .{ .expr = "~t", .expected = "+`a`b!(0000b;0000b)" },
            .{ .expr = "^t", .expected = "+`a`b!(0000b;0000b)" },
            .{ .expr = "d+1", .expected = "`a`b`c!11 21 31" },
            .{ .expr = "d+d", .expected = "`a`b`c!20 40 60" },
            .{ .expr = "d+d2", .expected = "`a`b`c`d!10 21 32 3" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }
    }
    try acct.expectZeroLeaks();
}

test "SIMD floor and integer mod/divFloor match exact K semantics across edge cases" {
    const AccountingAllocator = @import("../accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0 });
        defer s.destroy();

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            // SIMD f64 floor: normal i32-range, negative fractions, tail lanes
            .{ .expr = "_(-3.1 -2.0 -0.01 0.0 0.99 1.0 2.9 100.5 999.9)", .expected = "-4 -2 -1 0 0 1 2 100 999" },
            // Fallback to i64 on NaN/Inf and >i32 floats
            .{ .expr = "_(1.5 2.5 3.5 4.5 0n 0w -0w 3000000000.9 -3000000000.1)", .expected = "1 2 3 4 0N 0N 0N 3000000000 -3000000001" },
            // Lowercase byte vector
            .{ .expr = "_\"Hello, KIWI-123!\"", .expected = "\"hello, kiwi-123!\"" },
            // Power-of-2 mod (positive & negative dividends)
            .{ .expr = "64!(-65 -64 -1 0 1 63 64 65 129)", .expected = "63 0 63 0 1 63 0 1 1" },
            // General non-power-of-2 SIMD reciprocal mod (positive & negative, exact multiples)
            .{ .expr = "7!(-15 -14 -7 -1 0 1 6 7 8 14 15)", .expected = "6 0 0 6 0 1 6 0 1 0 1" },
            .{ .expr = "10007!(-20014 -10007 -1 0 1 10006 10007 10008 20014)", .expected = "0 0 10006 0 1 10006 0 1 0" },
            // Negative divisor: floor division (power-of-2 and general)
            .{ .expr = "(-64)!(-65 -64 -1 0 1 63 64 65 129)", .expected = "-2 -1 -1 0 0 0 1 1 2" },
            .{ .expr = "(-7)!(-15 -14 -7 -1 0 1 6 7 8 14 15)", .expected = "-3 -2 -1 -1 0 0 0 1 1 2 2" },
            // i64 path preserving 0N
            .{ .expr = "64!(0N 10000000000 -1 64 65)", .expected = "0N 0 63 0 1" },
            .{ .expr = "7!(0N 10000000000 -1 7 8)", .expected = "0N 4 6 0 1" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }
    }
    try acct.expectZeroLeaks();
}

test "rank-2 dense matrices support idiomatic K row indexing, reductions, argmax, and row/col broadcast" {
    const AccountingAllocator = @import("../accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .gpu_mode = .off });
        defer s.destroy();

        // Inject a 2x3 f32 dense matrix: [[1, 5, 2], [4, 4, 3]]
        const dims = [_]usize{ 2, 3 };
        const m_dense = try s.heap.allocDense(.f32, 6, &dims);
        @memcpy(m_dense.payloadMut(.f32), &[_]f32{ 1.0, 5.0, 2.0, 4.0, 4.0, 3.0 });
        try s.vm.setGlobal(try s.symbols.intern("M"), Value.obj(&m_dense.header));
        s.heap.releaseHeader(&m_dense.header);

        const b_dense = try s.heap.allocDense(.f32, 3, null);
        @memcpy(b_dense.payloadMut(.f32), &[_]f32{ 10.0, 20.0, 30.0 });
        try s.vm.setGlobal(try s.symbols.intern("B"), Value.obj(&b_dense.header));
        s.heap.releaseHeader(&b_dense.header);

        const r_dense = try s.heap.allocDense(.f32, 2, null);
        @memcpy(r_dense.payloadMut(.f32), &[_]f32{ 100.0, 200.0 });
        try s.vm.setGlobal(try s.symbols.intern("R"), Value.obj(&r_dense.header));
        s.heap.releaseHeader(&r_dense.header);

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            .{ .expr = "#M", .expected = "2" },
            .{ .expr = "M[0]", .expected = "1.0 5.0 2.0" },
            .{ .expr = "M[1]", .expected = "4.0 4.0 3.0" },
            .{ .expr = "M[-1]", .expected = "4.0 4.0 3.0" },
            .{ .expr = "M[1;2]", .expected = "3.0" },
            .{ .expr = "*M", .expected = "1.0 5.0 2.0" },
            .{ .expr = "+/ 'M", .expected = "8.0 11.0" },
            .{ .expr = "|/ 'M", .expected = "5.0 4.0" },
            .{ .expr = "&/ 'M", .expected = "1.0 3.0" },
            .{ .expr = "+/ '+M", .expected = "5.0 9.0 5.0" },
            .{ .expr = "(*>)'M", .expected = "1 0" }, // row 1 tie (4,4) picks first index 0
            .{ .expr = "{*>x}'M", .expected = "1 0" },
            .{ .expr = "(*<)'M", .expected = "0 2" },
            .{ .expr = "{*<x}'M", .expected = "0 2" },
            .{ .expr = "(M +\\: B)[0]", .expected = "11.0 25.0 32.0" },
            .{ .expr = "(M +\\: B)[1]", .expected = "14.0 24.0 33.0" },
            .{ .expr = "(B -/: M)[0]", .expected = "9.0 15.0 28.0" },
            .{ .expr = "(M + R)[0]", .expected = "101.0 105.0 102.0" },
            .{ .expr = "(M + R)[1]", .expected = "204.0 204.0 203.0" },
            .{ .expr = "(M - |/ 'M)[0]", .expected = "-4.0 0.0 -3.0" },
            .{ .expr = "M[1 0][0]", .expected = "4.0 4.0 3.0" },
            // Softmax row sums must equal 1.0
            .{ .expr = "e:exp M - |/ 'M; p:e % +/ 'e; +/ 'p", .expected = "1.0 1.0" },
        };

        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }
    }
    try acct.expectZeroLeaks();
}

test "f16 and bf16 storage dtypes, casts, arithmetic promotion, and 2D matmul leak zero bytes" {
    const AccountingAllocator = @import("../accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .gpu_mode = .off });
        defer s.destroy();

        const dims = [_]usize{ 2, 3 };
        const a = try s.heap.allocDense(.f32, 6, &dims);
        @memcpy(a.payloadMut(.f32), &[_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 });
        try s.vm.setGlobal(try s.symbols.intern("A"), Value.obj(&a.header));
        s.heap.releaseHeader(&a.header);

        const b_dims = [_]usize{ 3, 2 };
        const b = try s.heap.allocDense(.f32, 6, &b_dims);
        @memcpy(b.payloadMut(.f32), &[_]f32{ 1.0, 0.5, 2.0, 1.0, 3.0, 1.5 });
        try s.vm.setGlobal(try s.symbols.intern("B"), Value.obj(&b.header));
        s.heap.releaseHeader(&b.header);

        const cases = [_]struct { expr: []const u8, expected: []const u8 }{
            .{ .expr = "af:`f16$A; bf:`f16$B; +/af", .expected = "5.0 7.0 9.0" },
            .{ .expr = "+/+/af", .expected = "21.0" },
            .{ .expr = "cf:matmul[af;bf]; cf[0]", .expected = "14.0 7.0" },
            .{ .expr = "cf[1]", .expected = "32.0 16.0" },
            .{ .expr = "+/ 'cf", .expected = "21.0 48.0" },
            .{ .expr = "(*>)'cf", .expected = "0 0" },
            .{ .expr = "ab:`bf16$A; bb:`bf16$B; cb:matmul[ab;bb]; cb[0]", .expected = "14.0 7.0" },
            .{ .expr = "cb[1]", .expected = "32.0 16.0" },
            .{ .expr = "(ab+1.0)[0]", .expected = "2.0 3.0 4.0" },
            .{ .expr = "(`f32$af)[1]", .expected = "4.0 5.0 6.0" },
        };
        for (cases) |c| {
            const got = try s.evalRender(acct.allocator(), c.expr);
            defer acct.allocator().free(got);
            try std.testing.expectEqualStrings(c.expected, got);
        }
        // Verify scalar float ops on f16/bf16 stay in f32 (not f64)
        const v_half_sc = try s.eval("0.5 * af");
        defer s.heap.release(v_half_sc);
        try std.testing.expectEqual(heap_mod.DType.f32, v_half_sc.asObj().dtype);
        const v_bf_sc = try s.eval("0.5 * ab");
        defer s.heap.release(v_bf_sc);
        try std.testing.expectEqual(heap_mod.DType.f32, v_bf_sc.asObj().dtype);
    }
    try acct.expectZeroLeaks();
}

test "bounded 1-level AST fusion preserves exact K semantics, shadowing guards, dtypes, and zero leaks" {
    const AccountingAllocator = @import("../accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .gpu_mode = .off });
        defer s.destroy();

        // 1. Verify compiler emits `.fast_fused` for multi-op chains and keeps bare `+/x*y` on `.fast_dot`.
        const c_fused = try compile_mod.compileSource(acct.allocator(), &s.heap, &s.symbols, "+/tanh exp (0.5*x)+y");
        defer {
            c_fused.deinit(acct.allocator(), &s.heap);
            acct.allocator().destroy(c_fused);
        }
        try std.testing.expectEqual(@as(usize, 1), c_fused.fused_plans.len);
        try std.testing.expectEqual(@as(u8, 2), c_fused.fused_plans[0].num_inputs);
        try std.testing.expectEqual(@as(u8, 7), c_fused.fused_plans[0].node_count);

        const c_dot = try compile_mod.compileSource(acct.allocator(), &s.heap, &s.symbols, "+/x*y");
        defer {
            c_dot.deinit(acct.allocator(), &s.heap);
            acct.allocator().destroy(c_dot);
        }
        try std.testing.expectEqual(@as(usize, 0), c_dot.fused_plans.len);

        // 2. Inject f32, f64, f16, bf16, and 2D arrays and test fused execution + exact fallback.
        const x_f32 = try s.heap.allocDense(.f32, 4, null);
        @memcpy(x_f32.payloadMut(.f32), &[_]f32{ 0.5, 1.0, -0.5, 2.0 });
        try s.vm.setGlobal(try s.symbols.intern("xf"), Value.obj(&x_f32.header));
        s.heap.releaseHeader(&x_f32.header);

        const y_f32 = try s.heap.allocDense(.f32, 4, null);
        @memcpy(y_f32.payloadMut(.f32), &[_]f32{ 1.0, -0.5, 0.25, 0.5 });
        try s.vm.setGlobal(try s.symbols.intern("yf"), Value.obj(&y_f32.header));
        s.heap.releaseHeader(&y_f32.header);

        // Check fused `f32` stays `.f32` on array output
        const v_arr = try s.eval("(0.5*xf)+yf");
        defer s.heap.release(v_arr);
        try std.testing.expectEqual(heap_mod.DType.f32, v_arr.asObj().dtype);

        // Check fused scalar variable + deduplicated inputs
        const v_bin = try s.eval("+/((0.5*xf)+yf)*(xf-yf)");
        defer s.heap.release(v_bin);
        // Manual oracle:
        // i=0: (0.25+1.0)*(0.5-1.0) = 1.25*(-0.5) = -0.625
        // i=1: (0.5-0.5)*(1.0+0.5) = 0.0
        // i=2: (-0.25+0.25)*(-0.5-0.25) = 0.0
        // i=3: (1.0+0.5)*(2.0-0.5) = 1.5*1.5 = 2.25 => sum = 1.625
        try std.testing.expectApproxEqAbs(@as(f64, 1.625), v_bin.asFloat(), 1e-5);

        // Check integer fallback preserves exact integer arithmetic (NOT converted to float!)
        const got_int = try s.evalRender(acct.allocator(), "+/(2*1 2 3)+4 5 6");
        defer acct.allocator().free(got_int);
        try std.testing.expectEqualStrings("27", got_int);

        // Check 2D column-broadcast fusion `exp M - |/ 'M`
        const dims = [_]usize{ 2, 3 };
        const m_dense = try s.heap.allocDense(.f32, 6, &dims);
        @memcpy(m_dense.payloadMut(.f32), &[_]f32{ 1.0, 2.0, 3.0, 4.0, 4.0, 2.0 });
        try s.vm.setGlobal(try s.symbols.intern("FM"), Value.obj(&m_dense.header));
        s.heap.releaseHeader(&m_dense.header);
        const got_sm = try s.evalRender(acct.allocator(), "e:exp FM - |/ 'FM; p:e % +/ 'e; +/ 'p");
        defer acct.allocator().free(got_sm);
        try std.testing.expectEqualStrings("1.0 1.0", got_sm);

        // Check global math shadowing guard: redefining `exp` MUST bypass built-in fused exp!
        const got_shadow = try s.evalRender(acct.allocator(), "exp:{x+10.0}; +/exp xf");
        defer acct.allocator().free(got_shadow);
        // sum(xf) = 3.0, + 4*10.0 = 43.0
        try std.testing.expectEqualStrings("43.0", got_shadow);
    }
    try acct.expectZeroLeaks();
}

test "direct group counts narrow at signed boundaries and preserve bucket order" {
    const s = try Session.create(std.testing.allocator, .{ .max_workers = 4 });
    defer s.destroy();
    inline for (.{ 127, 128, 32767, 32768 }, .{ heap_mod.DType.i8, heap_mod.DType.i16, heap_mod.DType.i16, heap_mod.DType.i32 }) |count, dt| {
        const expr = std.fmt.comptimePrint("k:({d}#0),!40000;.(#'=k)", .{count - 1});
        const r = try s.eval(expr);
        defer s.heap.release(r);
        try std.testing.expectEqual(dt, r.asObj().dtype);
        const dense: *DenseHeader = @fieldParentPtr("header", r.asObj());
        const counts = dense.payloadConst(dt);
        try std.testing.expectEqual(40000, counts.len);
        try std.testing.expectEqual(count, counts[0]);
        for (counts[1..]) |x| try std.testing.expectEqual(1, x);
    }
    const unique = try s.eval("k:40000!7919*!40000;d:#'=k;((!d)~k)&((.d)~40000#1)");
    defer s.heap.release(unique);
    try std.testing.expect(unique.isBool() and unique.asBool());
    const ok = try s.eval("k:(8193#0),(!50000),41807#0;v:100000#1.0;d:=k;((#'=k)~(#'d))&((+/'v@=k)~(+/'v@d))");
    defer s.heap.release(ok);
    try std.testing.expect(ok.isBool() and ok.asBool());
}

test "Stage 1 query kernels: O(N) top-k, wordwise bit NOT, masked sum/dot, parallel & hash group-by match oracle with zero leaks" {
    const AccountingAllocator = @import("../accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 4, .gpu_mode = .off });
        defer s.destroy();

        // 1. Top-K edge cases: ties, NaN, -0.0, +0.0, +/-Inf, i32/i64/f64, negative k, k > #x
        const checks = [_][]const u8{
            "x:0n -0.0 0.0 1.5 9.5 9.5 -10.0 0w -0w 3.0 2.0 9.5 0n 1.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0 16.0 17.0 18.0 19.0 20.0 21.0 22.0 23.0 24.0 25.0 26.0 27.0 28.0 29.0; ((5#>x)~(>x)[!5]) & ((5#<x)~(<x)[!5]) & ((-3#>x)~(-3#(>x))) & ((0#>x)~(0#(>x)))",
            "xi:(!200)%7; ((10#>xi)~(>xi)[!10]) & ((10#<xi)~(<xi)[!10])",
            // Wordwise ~mask across 64-bit word boundary (130 bits)
            "b:(!130)>65; (~b)~(0=b)",
            // Masked sum & masked dot at 0%, sparse, 50%, 100% selectivity (both x[&m] and x@&m)
            "xf:1.5+!130; yf:2.0+!130; m0:(!130)<0; ms:(!130)<5; m50:(!130)<65; m1:(!130)<200; (0.0=+/xf[&m0]) & ((+/xf[&ms])=(+/xf@&ms)) & (1e-9>(((+/(xf[&m50])*yf[&m50])-(+/(xf@&m50)*yf@&m50))|(-((+/(xf[&m50])*yf[&m50])-(+/(xf@&m50)*yf@&m50))))) & (1e-9>(((+/(xf[&m1])*yf[&m1])-(+/xf*yf))|(-((+/(xf[&m1])*yf[&m1])-(+/xf*yf)))))",
            // High-cardinality / wide-span hash fallback for #'=k and +/'v@=k
            "kw:0 100000 50000 100000 0 0N 0N 50000; vw:1.0 2.5 3.0 4.5 5.0 6.0 7.0 8.0; dg:=kw; ((#'=kw)~(#'dg)) & ((+/'vw@=kw)~(+/'vw@dg)) & ((&/'vw@=kw)~(&/'vw@dg)) & ((|/'vw@=kw)~(|/'vw@dg))",
            // Rehash twice, then revisit every group. Compare fused aggregates to actual buckets.
            "k:0.5+4096!!8192; v:!8192; d:=k; ((?k)~(!d)) & ((#'=k)~(#'d)) & ((+/'v@=k)~(+/'v@d)) & ((k?k)~(4096!!8192))",
            // Skewed small-span (>4096 rows) 4-bank direct group-by preserving exact first-seen key order
            "ks:((5000#1),(5000#3),(5000#0),(5000#2)); vs:0.5+!20000; d:=ks; r1:+/'vs@=ks; r2:+/'vs@d; diff:(.r1)-(.r2); ((#'=ks)~(#'d)) & ((!r1)~(!r2)) & (1e-6>+/diff|-diff)",
        };
        for (checks) |expr| {
            const r = try s.eval(expr);
            defer s.heap.release(r);
            try std.testing.expect(r.isBool() and r.asBool());
        }
    }
    try acct.expectZeroLeaks();
}

test "contiguous 2D matrix flip pack and parallel/partitioned ema match exact K oracle with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 4, .gpu_mode = .off });
        defer s.destroy();

        // 1. Contiguous [N, D] rank-2 DenseHeader pack from `+(c1; c2; c3)` and `+.+tbl` -> direct BLAS matmul
        const m_val = try s.eval("t:+`f1`f2`f3!(1.0 2.0 3.0 4.0; 10.0 20.0 30.0 40.0; 0.5 1.5 2.5 3.5); +. +t");
        defer s.heap.release(m_val);
        try std.testing.expectEqual(heap_mod.HeapKind.dense_array, m_val.asObj().kind);
        try std.testing.expectEqual(@as(u8, 2), m_val.asObj().rank);
        try std.testing.expectEqual(heap_mod.DType.f64, m_val.asObj().dtype);

        const mm_got = try s.evalRender(acct.allocator(), "X:+. +t; W:+(1.0 0.1 2.0; 0.0 1.0 -1.0); +/+/matmul[X;W]");
        defer acct.allocator().free(mm_got);
        // X row sums with W cols: col0 = 1*f1 + 0.1*f2 + 2*f3 = (1+1+1)+(2+2+3)+(3+3+5)+(4+4+7) = 3+7+11+15 = 36
        // col1 = 0*f1 + 1*f2 - 1*f3 = (10-0.5)+(20-1.5)+(30-2.5)+(40-3.5) = 9.5+18.5+27.5+36.5 = 92 => total = 128.0
        try std.testing.expectEqualStrings("128.0", mm_got);

        // Mixed int + float flip promotes cleanly to rank-2 f64
        const mix_val = try s.eval("+(1 2 3; 0.5 1.5 2.5)");
        defer s.heap.release(mix_val);
        try std.testing.expectEqual(@as(u8, 2), mix_val.asObj().rank);
        try std.testing.expectEqual(heap_mod.DType.f64, mix_val.asObj().dtype);

        // 2. 1D `ema` with leading & interior nulls + curried `ema[0.25]` + 2D `[S, T]` + 3-arg partitioned `ema`
        const ema_checks = [_][]const u8{
            "e:ema[0.25; 0n 10.0 20.0 0n 30.0]; (^e[0]) & (e[1]=10.0) & (e[2]=12.5) & (e[3]=12.5) & (e[4]=16.875)",
            // 1D exact match against K scan `\`
            "x:1.0 + 7!!50; (1e-12 > |/ (ema[0.2;x] - {(y*0.2)+x*0.8}\\x) | -((ema[0.2;x] - {(y*0.2)+x*0.8}\\x)))",
            // 2D matrix `ema` and curried `ema[0.2]'M` match row-by-row
            "M:2 8 # 1.0 + !16; e2:ema[0.25;M]; ec:ema[0.25]'M; 1e-12 > |/+/ (e2 - ec) | -(e2 - ec)",
            // 3-arg partitioned per-symbol `ema[0.5; sym; px]` over interleaved ticks
            "g:`a`b`a`b`a; p:10.0 100.0 20.0 200.0 0n; ep:ema[0.5;g;p]; ep ~ 10.0 100.0 15.0 150.0 15.0",
            // 3-arg partitioned per-string `ema`
            "gs:(\"aa\";\"bb\";\"aa\";\"bb\"); ps:10.0 100.0 20.0 200.0; ema[0.5;gs;ps] ~ 10.0 100.0 15.0 150.0",
        };
        for (ema_checks) |expr| {
            const r = try s.eval(expr);
            defer s.heap.release(r);
            try std.testing.expect(r.isBool() and r.asBool());
        }

        // 3. Large 300,000-element parallel-prefix 1D `ema` (with interior nulls across chunk boundaries) vs serial `Session`
        const s_ser = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 0, .gpu_mode = .off });
        defer s_ser.destroy();
        const big_expr = "x:`f$1 + 19!!300000; x[0 1 100000 100001 250000]:0n; e:ema[0.05;x]; (2=+/^e) * +/0.0^e";
        const par_v = try s.eval(big_expr);
        defer s.heap.release(par_v);
        const ser_v = try s_ser.eval(big_expr);
        defer s_ser.heap.release(ser_v);
        try std.testing.expectApproxEqRel(ser_v.asFloat(), par_v.asFloat(), 1e-12);
    }
    try acct.expectZeroLeaks();
}

test "integer fusion fallback reuses dead buffers and preserves repeated inputs" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .gpu_mode = .off });
    defer s.destroy();
    s.heap.release(try s.eval("x:100000 100001 100002 100003"));

    const cases = [_]struct { expr: []const u8, expected: []const u8, max_allocs: usize }{
        .{ .expr = "((x+10)*2)-5+x", .expected = "100015 100016 100017 100018", .max_allocs = 2 },
        .{ .expr = "((x@0 1 2 3)+10)*2", .expected = "200020 200022 200024 200026", .max_allocs = 1 },
    };
    for (cases) |c| {
        const code = try compile_mod.compileSource(std.testing.allocator, &s.heap, &s.symbols, c.expr);
        defer code.release(&s.heap);
        try std.testing.expectEqual(1, code.fused_plans.len);
        const before = acct.stats.alloc_count;
        const result = try s.vm.runCode(code, &.{}, &.{});
        defer s.heap.release(result);
        try std.testing.expect(acct.stats.alloc_count - before <= c.max_allocs);
        const text = try s.formatValue(std.testing.allocator, result);
        defer std.testing.allocator.free(text);
        try std.testing.expectEqualStrings(c.expected, text);
    }
    const original = try s.evalRender(std.testing.allocator, "x");
    defer std.testing.allocator.free(original);
    try std.testing.expectEqualStrings("100000 100001 100002 100003", original);
}

fn analyticsOom(allocator: std.mem.Allocator, expr: []const u8) !void {
    const s = try Session.create(allocator, .{});
    defer s.destroy();
    const out = try s.eval(expr);
    defer s.heap.release(out);
    try std.testing.expect(table_mod.isTable(out));
}

test "allocation failure cleanup for join overlays, grouped aggregates and IPC round trips" {
    const cases = [_][]const u8{
        "l:+`k`v!(100000 100001 100002;200000 200001 200002);r:+`k`v`w!(100001 100002;300000 300001;2 3);lj[`k;l;r]",
        "l:+`k`v!(1.0 2.0 3.0;|!3);r:+`k`w!(2.0 1.0 2.0;!3);lj[`k;l;r]",
        "t:+`k`v!(1 2 1 3;3 4 3 5);g:=t;h:t?t;!g",
        "x:!16;k:+`a`b`c!(2!x;3!x;5!x);v:x+100000;s:+/'v@=k;!s",
        // Packed and general hash scratch must unwind separately from the result.
        "k:+`a`b!(0 100000 0;0 100000 0);g:#'=k;!g",
        "k:+`a`b!(0.0 2.5 0.0;1 2 1);g:#'=k;!g",
        "x:1.0+!4;k:+`a`b!(1 1 2 2;3 3 4 4);a:#'=k;b:+/'x@=k;c:|/'x@=k;!c",
        "t:+`k`v!(1 2 1 3;3 4 3 5);g:=t;v:1.0+!4;n:#?t;!((#?)'v@g)",
        "t:+`k`v!(1 2 1 3;3 4 3 5);g:=t;x:1.0+!4;m:x>2;a:#'g;b:+/'m@g;!+/'x@g",
        "t:+`k`v!(`a`b`a;1.0 0n 3.0);fromipc toipc t",
    };
    for (cases) |expr| try std.testing.checkAllAllocationFailures(std.testing.allocator, analyticsOom, .{expr});
}

test "optimized opcodes agree with materialized intermediates at mask and SIMD boundaries" {
    const alloc = std.testing.allocator;
    const cases = [_]struct { op: compile_mod.Opcode, fast: []const u8, reference: []const u8 }{
        .{ .op = .fast_fused, .fast = "(x+2)*x", .reference = "z*x" },
        .{ .op = .fast_topk_asc, .fast = "3#<k", .reference = "3#d" },
        .{ .op = .fast_classify, .fast = "(?k)?k", .reference = "keys:?k;keys?k" },
        .{ .op = .fast_classify, .fast = "(?t)?t", .reference = "keys:?t;keys?t" },
        .{ .op = .fast_group_sum, .fast = "+/'x@=k", .reference = "+/'x@g" },
        .{ .op = .fast_cardinality, .fast = "#?k", .reference = "tmp:?k;#tmp" },
        .{ .op = .fast_index_distinct, .fast = "(#?)'x@g", .reference = "tmp:x@g;{u:?x;#u}'tmp" },
        .{ .op = .fast_index_sum, .fast = "+/'x@g", .reference = "tmp:x@g;+/'tmp" },
        .{ .op = .fast_index_sum, .fast = "+/'m@g", .reference = "tmp:m@g;+/'tmp" },
        .{ .op = .fast_index_min, .fast = "&/'x@g", .reference = "tmp:x@g;&/'tmp" },
        .{ .op = .fast_index_max, .fast = "|/'x@g", .reference = "tmp:x@g;|/'tmp" },
        .{ .op = .fast_where_index, .fast = "y[&m]", .reference = "y[i]" },
        .{ .op = .fast_masked_sum, .fast = "+/x[&m]", .reference = "+/x[i]" },
        .{ .op = .fast_masked_dot, .fast = "+/x[&m]*y[&m]", .reference = "+/p" },
        .{ .op = .fast_where_project, .fast = "t[&m][`v]", .reference = "u[`v]" },
        .{ .op = .fast_where_project_sum, .fast = "+/t[&m][`v]", .reference = "+/u[`v]" },
    };
    for ([_]usize{ 7, 31, 32, 63, 64, 65, 255, 256, 257 }) |n| {
        const s = try Session.create(alloc, .{});
        defer s.destroy();
        var buf: [256]u8 = undefined;
        s.heap.release(try s.eval(try std.fmt.bufPrint(&buf, "n:{d};x:1.0+!n;y:|x;k:5!!n;t:+`k`v!(k;x);g:=k;d:<k;z:x+2;a:((`n;#;`v);(`s;+/;`v))", .{n})));
        for ([_][]const u8{ "k<0", "k<2", "k<5" }) |mask| {
            s.heap.release(try s.eval(try std.fmt.bufPrint(&buf, "m:{s};i:&m;u:t[i];p:x[i]*y[i]", .{mask})));
            for (cases) |c| {
                if (@import("builtin").mode == .small and (c.op == .fast_cardinality or std.mem.startsWith(u8, @tagName(c.op), "fast_index_"))) continue;
                const code = try compile_mod.compileSource(alloc, &s.heap, &s.symbols, c.fast);
                defer code.release(&s.heap);
                for (code.instructions.items(.inst)) |inst| {
                    if (inst.op == c.op) break;
                } else return error.MissingFastOpcode;
                const actual = try s.vm.runCode(code, &.{}, &.{});
                defer s.heap.release(actual);
                const expected = try s.eval(c.reference);
                defer s.heap.release(expected);
                const same = try verbs_mod.evalDyad(&s.vm, .tilde, actual, expected);
                if (!same.isBool() or !same.asBool()) {
                    std.debug.print("Mismatch {s} vs {s}, n={d}, mask={s}\n", .{ c.fast, c.reference, n, mask });
                    return error.FastPathMismatch;
                }
            }
        }
    }
}

fn evalRenderOom(allocator: std.mem.Allocator, source: []const u8) !void {
    const s = try Session.create(allocator, .{});
    defer s.destroy();
    const text = try s.evalRender(allocator, source);
    defer allocator.free(text);
}

test "trace rendering cleans up partial output on allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, evalRenderOom, .{@as([]const u8, "+/ \\!100")});
}

test "random sampling releases shuffle storage and gathered results on allocation failure" {
    for ([_][]const u8{ "-5?10", "-5?1000000000", "-3?\"abc\"", "3?10 20 30", "?5" }) |source|
        try std.testing.checkAllAllocationFailures(std.testing.allocator, evalRenderOom, .{source});
}

test "empty prototypes survive shape transforms and partial allocation failures" {
    const alloc = std.testing.allocator;
    for ([_][]const u8{
        "0 3#(1;2 3)", "2 0#(1;2 3)", "2 3#(0 3#!0)", "*/0#,2 3", "=!0", "0 3#`a`b", "101b", "101B", "0x4142",
    }) |source| try std.testing.checkAllAllocationFailures(alloc, evalRenderOom, .{source});
}

test "zero extents preserve rank, dtype family and dimensions across views and scans" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{ "!0", "0.0" }) |source| {
        for ([_]usize{ 0, 1, 3, 17 }) |n| {
            var buf: [96]u8 = undefined;
            s.heap.release(try s.eval(try std.fmt.bufPrint(&buf, "a:0 {d}#{s}", .{ n, source })));
            for ([_][]const u8{ "a", "++a", "||a", "0#a", "a[!0]", "+\\a", "1+\\a", "a+1" }) |expr| {
                const v = try s.eval(expr);
                defer s.heap.release(v);
                var scratch: [1]usize = undefined;
                const h = v.asObj();
                try std.testing.expectEqualSlices(usize, &.{ 0, n }, array_mod.arrayDims(h, &scratch));
                try std.testing.expect(if (source[0] == '!') h.dtype.isSignedInt() else h.dtype.isFloat());
            }
        }
    }
}

test "language overloads release intermediate values on allocation failure" {
    for ([_][]const u8{
        "<`z`a`a",               "0^(0N;0 0N)",        "0^2 2#0N 1 2 3", "{x>1}#`a`b`c!1 2 3",
        "(,`b)_ `a`b!2 3#!6",    "(9 8!0 1),'8 9!3 4", "(1+2*)3",        "2':(1;2;`a)",
        "1 2 3'0 3 4",           "sin!5",              "+55",            "(,5)#!3",
        "4 0N#!10",              "5!1.5 -2.5",         "3{+/x}':!5",     "(2<+/)3 3",
        ",//(,1;,,2)",           ",':!3",              ":':!3",          ".[(1 2;3 4 5);(;0);+;10]",
        "b:1 2 3;{b[1]::4}[];b", "(0N;1.0)",           "!!0",            "1_(`a;\"b\";\"c\")",
        "\"ABC\"?65 67",
    }) |source| try std.testing.checkAllAllocationFailures(std.testing.allocator, evalRenderOom, .{source});
}

test "null take preserves collections and enlists atoms before chunking" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    for ([_]struct { []const u8, []const u8 }{
        .{ "0N#\"abc\"", "\"abc\"" },
        .{ "0N#5", ",5" },
        .{ "2 0N#9", "(!0\n ,9)" },
        .{ "0N 2#8", ",,8" },
    }) |case| {
        const got = try s.evalRender(alloc, case[0]);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(case[1], got);
        try std.testing.checkAllAllocationFailures(alloc, evalRenderOom, .{case[0]});
    }
}

test "typed empty results remain usable after grouping, indexing, take and concatenation" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "(!0)!\\:2", "!0" },
        .{ "*()", "\"\"" },
        .{ "(1 2;3)@4", "0N 0N" },
        .{ "*/0 3#`a`b", "```" },
        .{ "(0 3#!0)@0", "0N 0N 0N" },
        .{ "(0 2#`a`b)@1", "``" },
        .{ "0 3#(1;2 3)", "0#,(0N;0N 0N;0N)" },
        .{ "0 0 2#1", "0#,0#,0N 0N" },
        .{ "0 0#\"ab\"", "()" },
        .{ "(0#,1 2)~0#,1 2 3", "0b" },
        .{ "(0#,1 2),,3 4", ",3 4" },
        .{ "7+0#,2 3", "0#,0N 0N" },
        .{ "*/0 3#0.", "1.0 1.0 1.0" },
        .{ "t:+`a`b!(1 2;3. 4.);t[!0]", "+`a`b!(!0;0#0n)" },
        .{ "0#t", "+`a`b!(!0;0#0n)" },
        .{ "=0#`", "(0#`)!0#,!0" },
        .{ "(0N 2)+1", "0N 3" },
        .{ "(0N 2)+1.", "0n 3.0" },
        .{ "(0N 2)*2", "0N 4" },
        .{ "0N+1.", "0n" },
        .{ "1%0N", "0n" },
        .{ "(0N 2)+0N", "0N 0N" },
        .{ "(0N 1)%2", "0n 0.5" },
        .{ "(|0N 2 3)+3 4 5", "6 6 0N" },
        .{ "(2 2#0N 1 2 3)+1 2", "(0N 2\n 4 5)" },
        .{ "+/0N 1", "0N" },
        .{ "+\\1 0N 3", "1 0N 0N" },
    };
    for (cases) |c| {
        const text = try s.evalRender(alloc, c[0]);
        defer alloc.free(text);
        try std.testing.expectEqualStrings(c[1], text);
    }
}

test "range endpoints containing integer null agree with dense arithmetic" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    const setup = try s.eval("x:(-9223372036854775807)-!2;y:-0W 0N");
    s.heap.release(setup);
    for ([_][]const u8{
        "(+/x)~+/y",
        "(+\\x)~+\\y",
        "(1+x)~1+y",
        "(x+!2)~y+!2",
        "(2+|x)~2+|y",
        "((|x)?y)~(|y)?y",
    }) |expr| {
        const rendered = try s.evalRender(alloc, expr);
        defer alloc.free(rendered);
        try std.testing.expectEqualStrings("1b", rendered);
    }
}

fn nestedClosureOom(allocator: std.mem.Allocator) !void {
    const s = try Session.create(allocator, .{});
    defer s.destroy();
    const closure = try s.eval("make:{[a]{x+a}};make 10");
    defer s.heap.release(closure);
    const result = try s.vm.callValue(closure, &.{Value.inlineInt(5)});
    defer s.heap.release(result);
    try std.testing.expectEqual(15, result.asInt());
}

test "escaped closures keep their code until the last owner releases it" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, nestedClosureOom, .{});
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    const s = try Session.create(acct.allocator(), .{});
    defer s.destroy();
    s.heap.release(try s.eval("make:{[a]{x+a}};f:make 10;g:make 20;make:0"));
    const redefine = "g:{x+1};g 41";
    s.heap.release(try s.eval(redefine));
    const live = acct.stats.live_bytes;
    for (0..64) |_| s.heap.release(try s.eval(redefine));
    try std.testing.expectEqual(live, acct.stats.live_bytes);
    // A definition can escape even if a later instruction fails.
    if (s.eval("h:{x+3};1 2+1 2 3")) |v| {
        s.heap.release(v);
        return error.ExpectedFailure;
    } else |err| try std.testing.expectEqual(error.Length, err);
    const result = try s.eval("f[h 2]");
    defer s.heap.release(result);
    try std.testing.expectEqual(15, result.asInt());
}

test "error coordinates survive nested closures and reset with the next input" {
    if (!@import("../ast.zig").locations) {
        const bare = try Session.create(std.testing.allocator, .{});
        defer bare.destroy();
        try std.testing.expectError(error.Parse, bare.eval("  (1"));
        try std.testing.expectError(error.Name, bare.eval("f:{x+missing};f 2"));
        try std.testing.expectEqual(null, bare.vm.errorLocation());
        return;
    }
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    try std.testing.expectError(error.Parse, s.eval("  (1"));
    try std.testing.expectEqual(5, s.vm.location.?.column);
    try std.testing.expectError(error.Length, s.eval("x:42\n1 2+3 4 5"));
    try std.testing.expectEqual(2, s.vm.location.?.line);
    try std.testing.expectEqual(4, s.vm.location.?.column);
    const src = try std.testing.allocator.dupe(u8, "a:{x}\nf:{[x]{[y]x+y+missing}};g:f 1;");
    defer std.testing.allocator.free(src);
    s.heap.release(try s.eval(src));
    @memset(src, 0);
    try std.testing.expectError(error.Name, s.eval("g 2"));
    try std.testing.expectEqual(2, s.vm.location.?.line);
    try std.testing.expectEqual(15, s.vm.location.?.column);
    s.heap.release(try s.eval("42"));
    try std.testing.expect(s.vm.location == null);
}

test "reverse dot agrees with materialized products at vector boundaries" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    for ([_]usize{ 1, 7, 8, 15, 16, 17, 31, 32, 33, 255, 256, 257, 513 }) |n| {
        for ([_][]const u8{ "", "e" }) |suffix| {
            var buf: [128]u8 = undefined;
            const expr = try std.fmt.bufPrint(&buf, "x:0.5{s}+!{d};y:1.5{s}+!{d};p:x*|y;(+/x*|y)~+/p", .{ suffix, n, suffix, n });
            const rendered = try s.evalRender(alloc, expr);
            defer alloc.free(rendered);
            try std.testing.expectEqualStrings("1b", rendered);
        }
    }
}

test "distinct preserves first occurrences and does not mutate shared input" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, evalRenderOom, .{@as([]const u8, "#?0.01*1025!!5000")});
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "x:0.5+!5000;y:?x;y:y+1;x~0.5+!5000",
        "x:0.5+!5000;(?((5000#0.5),x))~x",
        "x:0.5+!5000;(?x,0.5)~x",
        "x:0.5+!5000;(?|x)~|x",
        "x:0.5+!5000;(?x,x)~x",
        "x:0.01*64!!10000;(?x)~0.01*!64",
        "x:0.01*1023!!10000;(?x)~0.01*!1023",
        "x:0.01*1025!!10000;(?x)~0.01*!1025",
        "x:0.01*!1535;(?((5000#0.0),x,x))~x",
    }) |source| {
        const result = try s.evalRender(std.testing.allocator, source);
        defer std.testing.allocator.free(result);
        try std.testing.expectEqualStrings("1b", result);
    }
}

test "global names across the u16 symbol boundary survive separate evaluations" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const s = try Session.create(arena.allocator(), .{ .gpu_mode = .off });
    defer s.destroy();

    // Reserve real data symbols up to the last direct global operand.
    var buf: [16]u8 = undefined;
    while (s.symbols.names.items.len < std.math.maxInt(u16)) {
        const name = try std.fmt.bufPrint(&buf, "data{d}", .{s.symbols.names.items.len});
        _ = try s.symbols.intern(name);
    }
    try std.testing.expectEqual(65535, try s.symbols.intern("boundary"));
    try std.testing.expectEqual(65536, try s.symbols.intern("fresh"));
    s.heap.release(try s.eval("boundary:9;fresh:1 2 3;reader:{fresh[x]+boundary}"));
    s.heap.release(try s.eval("fresh[1]:30;fresh+:1"));
    const got = try s.eval("reader 1");
    defer s.heap.release(got);
    try std.testing.expectEqual(40, got.asInt());
    try std.testing.expectError(error.Name, s.eval("neverdefined"));
}

test "all-true table masks share the input and partial masks still gather" {
    const s = try Session.create(std.testing.allocator, .{ .gpu_mode = .off });
    defer s.destroy();
    const t = try s.eval("t:+`a`b!(!65;!65);t");
    defer s.heap.release(t);
    const same = try s.eval("m:65>!65;u:t[&m];u");
    defer s.heap.release(same);
    try std.testing.expect(t.asObj() == same.asObj());
    const partial = try s.eval("m:64>!65;#t[&m]");
    defer s.heap.release(partial);
    try std.testing.expectEqual(64, partial.asInt());
    try std.testing.expectError(error.Index, s.eval("m:66>!66;t[&m]"));
}

test "symbol equality packs exact masks in both directions across word boundaries" {
    const s = try Session.create(std.testing.allocator, .{ .gpu_mode = .off });
    defer s.destroy();
    for ([_]usize{ 1, 15, 16, 63, 64, 65, 127, 128, 129 }) |n| {
        var buf: [128]u8 = undefined;
        s.heap.release(try s.eval(try std.fmt.bufPrint(&buf, "v:{d}#`a``b", .{n})));
        const cases = [_]struct { expr: []const u8, residue: usize, reverse: bool = false }{
            .{ .expr = "v=`a", .residue = 0 },
            .{ .expr = "`a=v", .residue = 0 },
            .{ .expr = "v=`", .residue = 1 },
            .{ .expr = "`=v", .residue = 1 },
            .{ .expr = "v=`absent", .residue = 3 },
            .{ .expr = "(|v)=`a", .residue = 0, .reverse = true },
        };
        for (cases) |case| {
            const result = try s.eval(case.expr);
            defer s.heap.release(result);
            const words = array_mod.contiguousSlice(.bit, result.asObj()).?;
            for (words, 0..) |word, wi| {
                var expected: u64 = 0;
                for (wi * 64..@min(wi * 64 + 64, n)) |i| {
                    const index = if (case.reverse) n - 1 - i else i;
                    if (index % 3 == case.residue) expected |= @as(u64, 1) << @intCast(i % 64);
                }
                try std.testing.expectEqual(expected, word);
            }
        }
    }
}

test "distinct counts match explicit unique across key layouts and masks" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "v:!0;0~#?v",
        "v:0n 0n 0.0 -0.0 3.14;3~#?v",
        "v:0N 0N 1 2 1;3~#?v",
        "v:`a`c`a`b;f:#?;(f v)~3",
        "v:65#1b;1~#?v",
        "v:(64#1b),0b;10b~?v",
        "v:(64#0b),1b;01b~?v",
        "v:0#1b;()~?v",
        "v:101b;g:=0 1 1;((#?)'v@g)~0 1!1 2",
        "v:1,0 1;u:?v;(#u)~#?v",
        "v:(1 2;3 4;1 2);2~#?v",
        "v:3 2#1 2 3 4 1 2;2~#?v",
        "v:5000#1234567;1~#?v",
        "v:(5000#1234567),!100000;100001~#?v",
        "x:!200000;t:+`a`b!((100000!x)-50000;0*x);100000~#?t",
        "((?t)?t)~100000!x",
        "x:!100000;t:+`a`b!((257!x)-128;(263!x)-131);67591~#?t",
        "((?t)?t)~67591!x",
        "q:+`a`b!(0 2147483647 0 1;0 2 0 1);3~#?q",
        "g:=0 1 0 1 1;v:`a`a`a`b`b;(.((#?)'v@g))~1 2",
        "v:1.0 0n 1.0 0n 1.0;tmp:v@g;((#?)'v@g)~{u:?x;#u}'tmp",
        "v:1.0 2.0;tmp:v@g;((#?)'v@g)~{u:?x;#u}'tmp",
        "v:1 2 2 3 2;m:00000b;p:&m;g:=0 1 0 1 1@p;y:v[p];0~#(#?)'y@g",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        if (!val.isBool() or !val.asBool()) {
            std.debug.print("failed {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
}

test "compact group probes resolve fingerprint collisions and grow without reordering" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        // Both wide pairs have the same low 32 hash bits (0x2153ccd3).
        "k:+`a`b!(12814000089698 42067000294469 12814000089698;10 3 10);((?k)?k)~0 1 0",
        "v:1 2 3;(.+/'v@=k)~4 2",
        // Both i32 keys hash to 0xb02db807 in the low word of hashU64.
        "k:+(,`key)!,791553839 521886439 791553839;((?k)?k)~0 1 0",
        "v:1 2 3;(.+/'v@=k)~4 2",
        "i:!524300;k:+(,`key)!,((1009*i),0 1009);d:(?k)?k;((524300#d)~i)&((-2#d)~0 1)",
        // A duplicate at half capacity must retain its ID, then the
        // first new key must survive the resize that its insertion causes.
        "i:!524288;x:701*(i,0 524288 524288 0);k:+(,`a)!,x;(-4#(?k)?k)~0 524288 524288 0",
        "k:+`a`b!(x;11!x);(-4#(?k)?k)~0 524288 524288 0",
        "k:+`a`b!(1000000007*x;11!x);(-4#(?k)?k)~0 524288 524288 0",
        // Grow the two-column packed index, then probe duplicates after rehash.
        "i:!524300;x:(1009*i),0 1009;k:+`a`b!(x;11!x);d:(?k)?k;((524300#d)~i)&((-2#d)~0 1)",
        "k:+(,`key)!,1 2 1 2;v:127 -128 127 -128;(.+/'v@=k)~254 -256",
        "v:32767 -32768 32767 -32768;(.+/'v@=k)~65534 -65536",
    }) |expr| {
        const result = try s.eval(expr);
        defer s.heap.release(result);
        try std.testing.expect(result.isBool() and result.asBool());
    }
}

test "grouped flag sums preserve empty matches and ignore bits past the slice" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_]usize{ 1, 63, 64, 65, 127, 129, 1025 }) |n| {
        var buf: [256]u8 = undefined;
        const expr = try std.fmt.bufPrint(&buf, "i:!{d};k:+`a`b!(3!i;7!i);g:=k;m:0=3!i;v:{d}#2048#1b;z:i<0", .{ n, n });
        s.heap.release(try s.eval(expr));
        for ([_][]const u8{ "(+/'m@=k)~(+/'m@g)", "(+/'v@=k)~(#'g)", "(+/'z@=k)~(+/'z@g)" }) |check| {
            const result = try s.eval(check);
            defer s.heap.release(result);
            try std.testing.expect(result.isBool() and result.asBool());
        }
    }
}

test "gb is available as an ordinary variable" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    try std.testing.expectError(error.Name, s.eval("gb"));
    s.heap.release(try s.eval("gb:42;gb"));
}

test "numeric classification preserves first occurrences across grids and fallback" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "a:3 2 3 2 3;b:9 8 9 8 9;c:0 0 1 0 0;k:+`a`b`c!(a;b;c);((?k)?k)~0 1 2 1 0",
        "k:+`a`b`c!(a;100000*b;c);((?k)?k)~0 1 2 1 0",
        "k:+`a`b`c!(100000*a;100000*b;c);((?k)?k)~0 1 2 1 0",
        "k:+`a`b`c!(a;b;0*c);((?k)?k)~0 1 0 1 0",
        "k:+`a`b`c!(0*a;0*b;0*c);((?k)?k)~0 0 0 0 0",
        "x:!257;v:x-130;k:+`a`b`c!(2!x;3!x;0*x);g:=k;s:+/'v@=k;l:&/'v@=k;h:|/'v@=k;(s~+/'v@g)&(l~&/'v@g)&(h~|/'v@g)",
        "k:(7!x)-4;g:=k;s:+/'v@=k;l:&/'v@=k;h:|/'v@=k;(s~+/'v@g)&(l~&/'v@g)&(h~|/'v@g)",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        try std.testing.expect(val.isBool() and val.asBool());
    }
}

test "adjacent table reductions reuse only the same source and release IDs on error" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    s.heap.release(try s.eval("k:+`a`b!(1 1 2 2;2 2 1 1);p:+`a`b!(1 2 1 2;2 1 2 1);v:1 2 4 8"));
    for ([_][]const u8{
        "n:#'=k;b:+/'v@=k;l:&/'v@=k;h:|/'v@=k;((.n)~2 2)&((.b)~3 12)&((.l)~1 4)&((.h)~2 8)",
        "n:#'=k;b:+/'v@=p;(.b)~5 10",
        "n:#'=k;k:p;b:+/'v@=k;(.b)~5 10",
        "a:#'=k;b:+/'v@=k;(!a)~!b",
        "f:{[x;y] n:#'=x;b:+/'y@=x;.b};(f[k;v])~5 10",
        "aa:#'=k;bb:+/'v@=k;cc:#'=v;(.cc)~1 1 1 1",
        "z:0#k;aa:#'=z;bb:#'=z;0~#bb",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        try std.testing.expect(val.isBool() and val.asBool());
    }
    try std.testing.expectError(error.Name, s.eval("n:#'=k;b:+/'missing@=k"));
    const code = try compile_mod.compileSource(std.testing.allocator, &s.heap, &s.symbols, "a:#'=k;b:+/'v@=k;c:|/'v@=k");
    defer code.release(&s.heap);
    var kept: usize = 0;
    for (code.move_flags) |flags| kept += @intFromBool(flags & compile_mod.MoveFlags.keep_groups != 0);
    try std.testing.expectEqual(@as(usize, if (@import("builtin").mode == .small) 0 else 2), kept);
}

test "saved indices preserve gather semantics and reductions" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "g:=0 1 1 0;v:0n 3.0 0n 2.0;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "(&/'v@g)~(&/'tmp)",
        "(|/'v@g)~(|/'tmp)",
        "v:0N 3 2 0N;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "v:9223372036854775807 1 1 1;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "v:10b;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "v:2.1 3.1;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "v:1.0+!4;tmp:v@.g;(+/'v@.g)~(+/'tmp)",
        "i:0 1 2;tmp:v@i;(+/'v@i)~(+/'tmp)",
        "i:(0 1;2 3);tmp:v@i;(+/'v@i)~(+/'tmp)",
        "g:=0#i;tmp:v@g;(+/'v@g)~(+/'tmp)",
        "z:(1 2;3;4 5 6);(#'z)~2 1 3",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        if (!val.isBool() or !val.asBool()) {
            std.debug.print("failed {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
}

test "first occurrence, lookup and classification of compound keys" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "t:+`a`b!(2 1 2 2;7 8 7 9);g:=t;(!g)~?t",
        "(.g)~(0 2;,1;,3)",
        "(g[t[0]])~0 2",
        "(g[!g])~.g",
        "v:1 2 3 4;(+/'v@=t)~(+/'v@g)",
        "(&/'v@=t)~(&/'v@g)",
        "(|/'v@=t)~(|/'v@g)",
        "y:+`a`b!(2 1 2;7.1 8.0 7.1);0~y?y[0]",
        "y:+`a`b!(\"xyx\";2 1 2);((?y)?y)~0 1 0",

        "(t?t)~0 1 0 3",
        "((?t)?t)~0 1 0 2",
        "(t?(`b`a!7 2))~0",
        "(t?3 5)~0N",
        "(t?+`b`a!(7 7 8;2 4 1))~0 0N 1",
        "(#'=t)~(#'g)",
        "(.#'=t)~2 1 1",
        "(.+/'1 2 3 4@=t)~4 2 4",
        "u:0#t;(!=u)~?u",
        "0~#(?u)?u",
        "d:`a`b`c!2 1 2;(d?d)~`a`b`c!`a`b`a",
        "m:3 2#2 7 1 8 2 7;((?m)?m)~0 1 0",
        "a:1000003!7919*!70000;u:?a;(u?a)~(?a)?a",
        "a:0n 0.0 -0.0 0n 3.14;u:?a;(u?a)~(?a)?a",
        "a:17557!!70000;u:?a;(u?a)~(?a)?a",
        "x:+(`a`b`a;1 2 1);((?x)?x)~0 1 0",
        "x:+`a`b!(0n 0n 0.0 -0.0;1 1 2 2);((?x)?x)~0 0 1 1",
        "x:+`a`b!(`b`a`b;101b);((?x)?x)~0 1 0",
    }) |expr| {
        const val = try s.eval(expr);
        defer s.heap.release(val);
        if (!val.isBool() or !val.asBool()) {
            std.debug.print("failed {s}\n", .{expr});
            return error.TestUnexpectedResult;
        }
    }
}

test "exact numeric take shares storage and mutations stay independent" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{ .pool_budget_bytes = 0 });
    defer s.destroy();
    const matrix = try s.eval("x:1 2 3 4;r:2 2#x;r");
    defer s.heap.release(matrix);
    try std.testing.expectEqual(.strided_view, matrix.asObj().kind);
    const out = try s.evalRender(alloc, "x[0]:9;r[0;1]:8;(r[0;0];x[1];r[0;1];x[0])");
    defer alloc.free(out);
    try std.testing.expectEqualStrings("1 2 8 9", out);
    const cycled = try s.evalRender(alloc, "r:2 2#1 2 3;r[1;1]");
    defer alloc.free(cycled);
    try std.testing.expectEqualStrings("1", cycled);
    const flat = try s.eval("v:3 2#,/2 3#1 2 3 4 5 6;v");
    defer s.heap.release(flat);
    try std.testing.expectEqual(.strided_view, flat.asObj().kind);
    const check = try s.evalRender(alloc, "v[2;1]");
    defer alloc.free(check);
    try std.testing.expectEqualStrings("6", check);
}

test "removed names are free for ordinary functions" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    try std.testing.expectError(error.Name, s.eval("sqrt[4]"));
    try std.testing.expectError(error.Name, s.eval("reshape[2 2;!4]"));
    const out = try s.evalRender(std.testing.allocator, "sqrt:{x+1};reshape:{x-y};(sqrt[4];reshape[8;1])");
    defer std.testing.allocator.free(out);
    try std.testing.expectEqualStrings("5 7", out);
}

test "fromjson rejects duplicate keys and invalid escapes and preserves negative zero" {
    const a = std.testing.allocator;
    const s = try Session.create(a, .{});
    defer s.destroy();
    try std.testing.expectError(error.Parse, s.eval("fromjson \"{\\\"a\\\":1,\\\"a\\\":2}\""));
    try std.testing.expectError(error.Parse, s.eval("fromjson \"\\\"\\\\u+041\\\"\""));
    var nested: [515]u8 = @splat('[');
    nested[257] = '0';
    @memset(nested[258..], ']');
    const expr = try std.fmt.allocPrint(a, "fromjson \"{s}\"", .{nested});
    defer a.free(expr);
    try std.testing.expectError(error.Parse, s.eval(expr));
    const got = try s.evalRender(a, "fromjson \"-0\"");
    defer a.free(got);
    try std.testing.expectEqualStrings("-0.0", got);
}

test "JSON and CSV render full plain decimals at both ends of the f64 range" {
    const a = std.testing.allocator;
    const s = try Session.create(a, .{});
    defer s.destroy();
    for ([_][]const u8{
        "#tojson 1.0e300",
        "#tojson -5e-324",
        "x:,1.0e300;t:+(,`x)!,x;#tocsv t",
        "x:,-5e-324;t:+(,`x)!,x;#tocsv t",
    }, [_][]const u8{ "301", "327", "304", "330" }) |expr, expected| {
        const rendered = try s.evalRender(a, expr);
        defer a.free(rendered);
        try std.testing.expectEqualStrings(expected, rendered);
    }
}

fn decodeDocument(s: *Session, bytes: []const u8) !Value {
    const src = try array_mod.fromSlice(&s.heap, .u8, bytes);
    defer s.heap.release(src);
    try s.vm.setGlobal(try s.symbols.intern("doc"), src);
    return s.eval("fromjson doc");
}

test "fromjson decodes escaped keys and adjacent strings, keeping nested keys scoped" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    const doc = try decodeDocument(s,
        \\{"\u0061":["x\n\u00e9\u20ac\ud83d\ude00y","\t","plain"],"b":{"a":42},"c":{"a":7}}
    );
    defer s.heap.release(doc);
    try s.vm.setGlobal(try s.symbols.intern("decoded"), doc);
    const first = try s.eval("decoded[`a;0]");
    defer s.heap.release(first);
    const dense: *DenseHeader = @fieldParentPtr("header", first.asObj());
    try std.testing.expectEqualStrings("x\né€😀y", dense.payloadConst(.u8));
    const rest = try s.evalRender(std.testing.allocator, "(decoded[`a;2]~\"plain\")&(42=decoded[`b;`a])&7=decoded[`c;`a]");
    defer std.testing.allocator.free(rest);
    try std.testing.expectEqualStrings("1b", rest);
}

test "fromjson rolls back partial values and symbols on malformed documents" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "", "01", "1e", "1.", "[1,]", "true false", "\"\xff\"", "\"\\ud800\"", "\"\\udc00\"",
        \\{"freshKey":[{"deepKey":1},[]],"fresh\u004bey":0}
        ,
        \\{"freshKey":[{"deepKey":"abc"},null]} false
        ,
        \\{"freshKey":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7,"i":8,"j":9,"k":10,"l":11,"m":12,"freshKey":1}
        ,
    }) |bad| {
        try std.testing.expectError(error.Parse, decodeDocument(s, bad));
        try std.testing.expect(s.symbols.lookup("freshKey") == null);
        try std.testing.expect(s.symbols.lookup("deepKey") == null);
    }
    const good = try decodeDocument(s, "{\"freshKey\":[]}");
    defer s.heap.release(good);
    try std.testing.expect(s.symbols.lookup("freshKey") != null);
}

fn jsonDecodeOom(a: std.mem.Allocator) !void {
    const s = try Session.create(a, .{});
    defer s.destroy();
    const got = try decodeDocument(s,
        \\[{"a":["\u0041","A",{"msg":"A"},{"msg":"A"},null,true,{}],"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7,"i":8,"j":9,"k":10,"l":11,"m":[1,2.5]}]
    );
    defer s.heap.release(got);
}

test "fromjson releases partial containers and duplicate tracking on OOM" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, jsonDecodeOom, .{});
}

test "fromjson packs 100000 decimals within a 4 MiB session" {
    const n = 100_000;
    const input = try std.testing.allocator.alloc(u8, 4 * n + 1);
    defer std.testing.allocator.free(input);
    input[0] = '[';
    for (0..n) |i| @memcpy(input[i * 4 + 1 ..][0..4], "1.5,");
    input[input.len - 1] = ']';

    var acct = accounting.AccountingAllocator.initWithLimit(std.testing.allocator, 4 << 20);
    const s = try Session.create(acct.allocator(), .{});
    defer s.destroy();
    const out = try decodeDocument(s, input);
    defer s.heap.release(out);
    try std.testing.expectEqual(.f64, out.asObj().dtype);
    const dense: *DenseHeader = @fieldParentPtr("header", out.asObj());
    const values = dense.payloadConst(.f64);
    try std.testing.expectEqual(n, values.len);
    for (values) |x| try std.testing.expectEqual(1.5, x);
}

test "fromjson shared strings and object keys survive independent amendments" {
    const a = std.testing.allocator;
    const s = try Session.create(a, .{});
    defer s.destroy();
    const doc = try decodeDocument(s,
        \\[{"key":"abc"},{"key":"a\u0062c"},{"key":"abc"}]
    );
    defer s.heap.release(doc);
    try s.vm.setGlobal(try s.symbols.intern("rows"), doc);
    const got = try s.evalRender(a,
        \\x:rows[0;`key];x[0]:"z";rows[1;`key]:"new";(x~"zbc")&(rows[0;`key]~"abc")&(rows[1;`key]~"new")&rows[2;`key]~"abc"
    );
    defer a.free(got);
    try std.testing.expectEqualStrings("1b", got);
}

test "fromjson cache collisions compare whole payloads and keep key order" {
    const a = std.testing.allocator;
    const s = try Session.create(a, .{});
    defer s.destroy();
    const input =
        \\["abc","axc","ibc","abc","",{},[],{"a":1,"b":2},{"a":3,"c":4},{"b":5,"a":6},"",{}]
    ;
    const doc = try decodeDocument(s, input);
    defer s.heap.release(doc);
    try s.vm.setGlobal(try s.symbols.intern("rows"), doc);
    const encoded = try s.eval("tojson rows");
    defer s.heap.release(encoded);
    const dense: *DenseHeader = @fieldParentPtr("header", encoded.asObj());
    try std.testing.expectEqualStrings(input, dense.payloadConst(.u8));
    try std.testing.expectError(error.Parse, decodeDocument(s,
        \\[{"dup":"abc"},{"dup":"abc","d\u0075p":"abc"}]
    ));
}

test "fromjson small decimal integer boundary and numeric fallbacks" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{ "0", "9", "999999999", "1000000000", "-1" }, [_]i64{ 0, 9, 999999999, 1000000000, -1 }) |text, n| {
        const v = try decodeDocument(s, text);
        defer s.heap.release(v);
        try std.testing.expectEqual(n, v.asInt());
    }
    for ([_][]const u8{ "-0", "1.25", "1e2", "2E-1" }, [_]f64{ -0.0, 1.25, 100, 0.2 }) |text, n| {
        const v = try decodeDocument(s, text);
        defer s.heap.release(v);
        try std.testing.expectEqual(@as(u64, @bitCast(n)), @as(u64, @bitCast(v.asFloat())));
    }
}

test "fromjson long run of distinct strings followed by escaped duplicates" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    const doc = try decodeDocument(s,
        \\["a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","a","\u0061",{"x":"x"},{"x":"y"}]
    );
    defer s.heap.release(doc);
    try s.vm.setGlobal(try s.symbols.intern("rows"), doc);
    const got = try s.evalRender(std.testing.allocator,
        \\(rows[0]~rows[18])&(rows[17]~,"a")&(rows[19;`x]~,"x")&rows[20;`x]~,"y"
    );
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("1b", got);
}

test "symbol scatter agrees with scalar amend and keeps aliases on late index failure" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    const source = "a:`a`b`c;alias:a;i:&1 2 0;a[i]:`z;(alias~`a`b`c)&a~`z`z`c";
    try std.testing.checkAllAllocationFailures(alloc, evalRenderOom, .{source});
    const result = try s.evalRender(alloc, source);
    defer alloc.free(result);
    try std.testing.expectEqualStrings("1b", result);
    try std.testing.expectError(error.Index, s.eval("a[&1 0 0 1]:`x"));
    try std.testing.expectError(error.Index, s.eval("a[1 -40000]:`x"));
    const after = try s.evalRender(alloc, "(alias~`a`b`c)&a~`z`z`c");
    defer alloc.free(after);
    try std.testing.expectEqualStrings("1b", after);
    for ([_][]const u8{
        "a[i]:`d`e`f;a~`d`f`c",
        "b:0 1 2;b[i]+:2;b~2 5 2",
    }) |expr| {
        const got = try s.evalRender(alloc, expr);
        defer alloc.free(got);
        try std.testing.expectEqualStrings("1b", got);
    }
}

test "scalar text owns its bytes and split preserves singleton and trailing fields" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    for ([_][]const u8{
        "s:$`abc;s[1]:\"z\";(s~\"azc\")&\"abc\"~$`abc",
        "($`)~\"\"",
        "($1b)~,\"1\"",
        "($\"x\")~,\"x\"",
        "(\"::\"\\ \"\")~,\"\"",
        "(\"::\"\\ \"ab\")~,\"ab\"",
        "(\"::\"/(\"::\"\\ \"a::b::\"))~\"a::b::\"",
        "(\"aa\"/(\"aa\"\\ \"aaa\"))~\"aaa\"",
    }) |expr| {
        const got = try s.evalRender(alloc, expr);
        defer alloc.free(got);
        try std.testing.expectEqualStrings("1b", got);
        try std.testing.checkAllAllocationFailures(alloc, evalRenderOom, .{expr});
    }
}

test "borrowed text counts agree with materialized splits and preserve inputs" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    for ([_][]const u8{
        \\a:"|"\ "|aaaa|aaa|ab|";b:a;(({#("aa"\x)}'a)~1 3 2 1 1)&b~a
        ,
        \\a:"|"\ "a::|::b|:|";({#(":"\x)}'a)~{p:":"\x;#p}'a
        ,
        \\a:`$("|"\ "|abcd|aa|aaa|aaaa");({#("aa"\ $x)}'a)~1 1 2 2 3
        ,
        \\a:`$("|"\ "|é|abc");({#$x}'a)~0 2 3
        ,
        \\a:"|"\ "abc|def";({#(""\x)}'a)~{p:""\x;#p}'a
        ,
        \\a:"|"\ "aaa|abc";({p:"a"\x;1+#p}'a)~5 3
        ,
    }) |expr| {
        const got = try s.evalRender(alloc, expr);
        defer alloc.free(got);
        try std.testing.expectEqualStrings("1b", got);
        try std.testing.checkAllAllocationFailures(alloc, evalRenderOom, .{expr});
    }
}

test "text count each respects finite VM steps" {
    const s = try Session.create(std.testing.allocator, .{ .max_steps = 64 });
    defer s.destroy();
    try std.testing.expectError(error.Domain, s.eval("{#$x}'1000#`abc`de"));
}

test "first grade keeps lexical ties, and selected split fields own their bytes" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    for ([_][]const u8{
        "a:`z`aa`a`a`z;((*>a)~0)&(*<a)~2",
        "a:57#`z`aa`a`a`z;g:<a;h:>a;((*<a)~*g)&(*>a)~*h",
        "a:0#`z`a;g:<a;(*<a)~*g",
        "a:3 1 4;g:>a;(*>a)~*g",
        "a:`z`a`b;b:a;a[&0 2 1]:a;(b~`z`a`b)&a~`z`a`b",
        "a:`z`a`b;b:a;a[&0 2 1]:`p`q`r;(b~`z`a`b)&a~`z`q`r",
        \\a:"|"\ "a::é::x|aa||::z|x::";({("::"\x)[1]}'a)~{p:"::"\x;p[1]}'a
        ,
        \\a:`$("|"\ "a::é::x|aa||::z|x::");({`$("::"\ $x)[1]}'a)~{p:"::"\ $x;`$p[1]}'a
        ,
        \\a:"|"\ "ab/c/d|aa|//z";b:{("/"\x)[2]}'a;a:0;b~(,"d";"";,"z")
        ,
        \\a:"|"\ "aaaaa|aaa|aa";({("aa"\x)[2]}'a)~{p:"aa"\x;p[2]}'a
        ,
    }) |expr| {
        const got = try s.evalRender(alloc, expr);
        defer alloc.free(got);
        try std.testing.expectEqualStrings("1b", got);
        try std.testing.checkAllAllocationFailures(alloc, evalRenderOom, .{expr});
    }
    s.heap.release(try s.eval("a:`z`a`b"));
    try std.testing.expectError(error.Index, s.eval("a[&1 0 0 1]:`p`q"));
    const after = try s.evalRender(alloc, "a~`z`a`b");
    defer alloc.free(after);
    try std.testing.expectEqualStrings("1b", after);
}

test "symbol top-k agrees with stable full grade at ties and cutoff boundaries" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{ "`z`a`a`b`z`a", "100#`z`b`a`b`a", "40#`a", "40#`a`b`c", "0#`z`a", "1_40#`z`a`b" }) |source| {
        for ([_]u8{ '<', '>' }) |sign| {
            for ([_]usize{ 0, 1, 2, 6, 10, 31, 32, 33, 101 }) |k| {
                var buf: [160]u8 = undefined;
                const expr = try std.fmt.bufPrint(&buf, "x:{s};p:{c}x;({d}#{c}x)~{d}#p", .{ source, sign, k, sign, k });
                const result = try s.eval(expr);
                defer s.heap.release(result);
                try std.testing.expect(result.isBool() and result.asBool());
            }
        }
    }
}

test "prior comparisons pack adjacent integers across word boundaries and preserve the implicit null" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    inline for (.{ heap_mod.DType.i32, heap_mod.DType.i64 }) |dt| {
        for ([_]usize{ 1, 2, 63, 64, 65, 66, 127, 128, 129, 257 }) |n| {
            const input = try s.heap.allocDense(dt, n, null);
            defer s.heap.releaseHeader(&input.header);
            const xs = input.payloadMut(dt);
            for (xs, 0..) |*x, i| x.* = @as(i32, @intCast((i / 3) % 7)) - 3;
            if (dt == .i64) {
                xs[0] = value_mod.int_null;
                if (n > 1) xs[1] = value_mod.int_null;
                if (n > 64) {
                    xs[63] = 1 << 60;
                    xs[64] = (1 << 60) + 1;
                }
            }
            try s.vm.setGlobal(try s.symbols.intern("xs"), Value.obj(&input.header));
            for ([_][]const u8{ "=':xs", "~':xs", "<':xs", ">':xs" }) |expr| {
                const result = try s.eval(expr);
                defer s.heap.release(result);
                const words = array_mod.contiguousSlice(.bit, result.asObj()).?;
                try std.testing.expectEqual(n, array_mod.axis0Len(result.asObj()));
                for (xs, 0..) |x, i| {
                    const expected = if (i == 0) (expr[0] == '=' or expr[0] == '~') and dt == .i64 else switch (expr[0]) {
                        '<' => x < xs[i - 1],
                        '>' => x > xs[i - 1],
                        else => x == xs[i - 1],
                    };
                    try std.testing.expectEqual(expected, array_mod.bitGet(words, i));
                }
                for (n..words.len * 64) |i| try std.testing.expect(!array_mod.bitGet(words, i));
            }
        }
    }
    const symbols = try s.evalRender(std.testing.allocator, "=':``b`b`a`a`");
    defer std.testing.allocator.free(symbols);
    try std.testing.expectEqualStrings("101010b", symbols);
}

// Evaluate identical source twice in the same symbol namespace. The corpus
// must initialize its own inputs and return the input alias with the result.
fn compareDispatch(s: *Session, source: []const u8) !void {
    errdefer std.debug.print("dispatch mismatch in {s}\n", .{source});
    const fast = try s.eval(source);
    defer s.heap.release(fast);
    s.vm.force_generic = true;
    defer s.vm.force_generic = false;
    const generic = try s.eval(source);
    defer s.heap.release(generic);
    try std.testing.expect(try verbs_mod.deepMatch(&s.heap, fast, generic));
}

test "differential dispatch for text, stable grades, packed prior and reductions" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        \\a:"|"\ "|aaaa|aaa|ab|";b:a;({#("aa"\x)}'a;b)
        ,
        \\a:"|"\ "a::é::x|aa||::z|x::";b:a;({("::"\x)[1]}'a;b)
        ,
        \\a:`$("|"\ "a::é::x|aa||::z|x::");b:a;({`$("::"\ $x)[1]}'a;b)
        ,
        \\a:"|"\ "a|b|aa|";b:a;({("a"\x)[2]}'a;b)
        ,
        \\a:`$("|"\ "|aa|é");b:a;({#$x}'a;b)
        ,
        \\a:"|"\ "x|y";b:a;({#(""\x)}'a;b)
        ,
        "x:1 2 3 4;(+/x;x)",
        "x:1 2 3 4;({+/x@&x>2}x;x)",
    }) |source| try compareDispatch(s, source);
    for ([_]usize{ 0, 1, 2, 31, 32, 33, 63, 64, 65, 129 }) |n| {
        var buf: [200]u8 = undefined;
        try compareDispatch(s, try std.fmt.bufPrint(&buf, "a:{d}#`z`a`a`b`z;b:a;(*<a;*>a;1#<a;32#>a;33#<a;=':a;b)", .{n}));
        try compareDispatch(s, try std.fmt.bufPrint(&buf, "a:{d}#1 1 2 0N 0N -3;b:a;(<':a;>':a;=':a;b)", .{n}));
    }
    for ([_]bool{ false, true }) |generic| {
        s.vm.force_generic = generic;
        try std.testing.expectError(error.Index, s.eval("x:1 2 3;x[99]:4;x"));
        const intact = try s.eval("x~1 2 3");
        defer s.heap.release(intact);
        try std.testing.expect(intact.isBool() and intact.asBool());
    }
}

test "differential dispatch for grouped counts, saved groups and compound keys" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        "a",
        "b",
        "+`a`b!(a;b)",
        "a*1000000007",
        "+`a`b!(a*1000000007;b)",
    }) |keys| {
        for ([_]usize{ 1, 17, 65, 1025 }) |n| {
            var buf: [320]u8 = undefined;
            try compareDispatch(s, try std.fmt.bufPrint(&buf, "i:!{d};a:17!i;b:(#i)#`x`z`x;v:i-12;k:{s};u:k;g:=k;c:#'=k;t:+/'v@=k;l:&/'v@=k;h:|/'v@=k;(c;t;l;h;+/'v@g;u)", .{ n, keys }));
        }
    }
}

test "differential dispatch for Parquet projections and failed scans" {
    if (comptime builtin.os.tag == .freestanding) return error.SkipZigTest;
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    var buf: [180]u8 = undefined;
    const init = try s.eval(try std.fmt.bufPrint(&buf, "p:\".zig-cache/tmp/{s}/test.parquet\";t:+`k`v`s!(1 2 1 1 2;1 5 -4 7 8;`aa`b`c`aaaa`bb);write[p;toparquet t]", .{dir.sub_path}));
    s.heap.release(init);
    const mask =
        \\{1<{#("aa"\x)}'x}[readparquet[p;`s;();0b][`s]]
    ;
    for ([_][]const u8{
        mask,
        \\+/1<{#("aa"\x)}'readparquet[p;`s;();0b][`s]
        ,
        \\+/{1<#("aa"\x)}'readparquet[p;`s;();0b][`s]
        ,
        \\+/({#("aa"\x)}'readparquet[p;`s;();0b][`s])>1
        ,
        "#'readparquet[p;`s;();0b][`s]",
        "+/readparquet[p;`v][`v]",
        "|/readparquet[p;`v][`v]",
        "#'=readparquet[p;`k][`k]",
        "{+/'x[`v]@=x[`k]}[readparquet[p;`k`v]]",
    }) |expr| try compareDispatch(s, expr);
    const bad = try s.eval("write[p;\"PAR1truncatedPAR1\"]");
    s.heap.release(bad);
    for ([_]bool{ false, true }) |generic| {
        s.vm.force_generic = generic;
        try std.testing.expectError(error.Parse, s.eval(mask));
        const ok = try s.eval("+/!10");
        defer s.heap.release(ok);
        try std.testing.expectEqual(@as(i64, 45), ok.asInt());
    }
}

test "literal masks agree for immediate, resident, saved and direct calls" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    for ([_][]const u8{
        \\a:"|"\ "|aaaa|aaa|ab|";b:a;(1<{#("aa"\x)}'a;b)
        ,
        \\a:"|"\ "|aaaa|aaa|ab|";b:a;({1<#("aa"\x)}'a;{(#("aa"\x))>1}'a;{2=#("aa"\x)}'a;{2>#("aa"\x)}'a;{0<#x}'a;b)
        ,
        \\a:`$("|"\ "|aaaa|aaa|ab|a/b/c/d");b:a;({1<#("aa"\ $x)}'a;{3<#("/"\ $x)}'a;{1=#("\n"\ $x)}'a;{0<#$x}'a;b)
        ,
        \\a:fromjson "[\"http\",\"a\",\"\",\"zhttp\",\"h\"]";({1<#("http"\x)}'a;{(#("http"\x))>1}'a;{#("http"\x)}'a;{("t"\x)[1]}'a;{`$("t"\x)[0]}'a)
        ,
        \\a:"|"\ "abc|a|éé|aa";f:{1<{#("é"\x)}'x};f[a]
        ,
        \\a:"|"\ "x|y";1<{#(""\x)}'a
        ,
        \\a:"|"\ "x|y";1<{#("x"\x)}'a
        ,
        \\a:"|"\ "x|y";1<{#("x"\x)}'0#a
        ,
        \\a:"|"\ "a|b|aa|";1<{#("aa"\x)}'a
        ,
    }) |expr| try compareDispatch(s, expr);
}

test "literal masks on JSON strings preserve bytes, aliases and fallback errors" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    const mask = try s.evalRender(std.testing.allocator,
        \\u:fromjson "[\"http\",\"a\",\"\",\"zhttp\",\"h\"]";1<{#("http"\x)}'u
    );
    defer std.testing.allocator.free(mask);
    try std.testing.expectEqualStrings("10010b", mask);
    // Numeric predicate fusion must leave the entire text expression intact.
    const code = try compile_mod.compileSource(std.testing.allocator, &s.heap, &s.symbols,
        \\+/1<{#("http"\x)}'u
    );
    defer code.release(&s.heap);
    for (code.instructions.items(.inst)) |inst| {
        if (inst.op == .fast_reduce) break;
    } else return error.MissingFastOpcode;
    for ([_][]const u8{
        \\a:129#u;b:a;(1<{#("http"\x)}'a;b)
        ,
        \\+/1<{#("http"\x)}'u
        ,
        \\f:{1<{#("aa"\x)}'x};&f[fromjson "[\"aaa\",\"a\",\"aa\"]"]
        ,
        \\1<{#("é"\x)}'fromjson "[\"a\\u00e9\",\"éé\",\"e\"]"
        ,
        \\1<{#("bc"\x)}'fromjson "[\"ab\",\"cd\",\"a\\u0000bc\"]"
        ,
        \\1<{#(""\x)}'u
        ,
        \\d:"ht";1<{#(d\x)}'u
        ,
        \\1<{#("http"\u[0])}'u
        ,
    }) |expr| try compareDispatch(s, expr);
    for ([_]bool{ false, true }) |generic| {
        s.vm.force_generic = generic;
        try std.testing.expectError(error.Type, s.eval(
            \\1<{#("aa"\x)}'fromjson "[\"aaaa\",\"abc\",\"\",null]"
        ));
    }
}

test "literal masks respect finite steps" {
    const s = try Session.create(std.testing.allocator, .{ .max_steps = 64 });
    defer s.destroy();
    try std.testing.expectError(error.Domain, s.eval(
        \\1<{#("ab"\x)}'1000#fromjson "[\"abc\",\"de\"]"
    ));
}

test "repeated symbol split counts are local to the delimiter" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    try compareDispatch(s,
        \\u:4097#`aaaa`ba`ab`;({#("aa"\ $x)}'u;1<{#("ba"\ $x)}'u;{#("a"\ $x)}'u)
    );
}

test "single-key table find and joins agree on duplicates, misses and order" {
    const alloc = std.testing.allocator;
    const s = try Session.create(alloc, .{});
    defer s.destroy();
    // Wide signed keys bypass the direct lookup table. Repeated right keys
    // force the inner join to preserve a chain of matches even for symbols.
    const check =
        \\;l:+`k`v!(p;10 20 30 40);r:+`k`w!(q;11 12 13 14)
        \\a:+(,`k)!,p;b:+(,`k)!,q
        \\((a?b)~1 0 1 0N;(b?a)~1 0 0N 1;ij[`k;l;r][`w]~12 11 13 12;lj[`k;l;r][`w]~12 11 0N 12)
    ;
    inline for (.{
        "p:-100000 200000 42 -100000;q:200000 -100000 200000 900000",
        "p:`a`b`c`a;q:`b`a`b`d",
        "p:1 2 3 1;q:2 1 2 4",
        "p:1.0 2.0 3.0 1.0;q:2.0 1.0 2.0 4.0",
        \\p:"|"\ "a|b||a";q:"|"\ "b|a|b|d"
        ,
        \\p:"|"\ "é|b||é";q:fromjson "[\"b\",\"é\",\"b\",\"d\"]"
        ,
    }) |setup| {
        errdefer std.debug.print("lookup failed for {s}\n", .{setup});
        try compareDispatch(s, setup ++ check);
        const got = try s.evalRender(alloc, setup ++ check);
        defer alloc.free(got);
        try std.testing.expectEqualStrings("1111b", got);
    }
    // Exercise 1-key, 2-key, and 3-key table grouping, joins, unique, classify, grade, and vector find
    // against generic hash/radix fallbacks when LUT/bitset/packed shortcuts are disabled.
    for ([_][]const u8{
        "x:100#10 -5 10 0N 7 0N 3;(?x;#?x;(?x)?x;<x;>x;x?7 99 0N;=x)",
        "x:100#`b`a``b`c;(?x;#?x;(?x)?x;<x;>x;x?`a`z`;=x)",
        "x:100#1.5 -0.0 0.0 1.5 0n;(?x;#?x;(?x)?x;<x;>x;x?1.5 9.0;=x)",
        "l:+`a`b`v!(1 2 1 3;`x`y`x`z;10 20 30 40);r:+`a`b`w!(2 1 2 9;`y`x`y`q;1 2 3 4);(ij[`a`b;l;r];lj[`a`b;l;r];?l;#?l;=l;#'=l)",
        "t:+`a`b`c!(12#1 2 1;12#`x`y`x;12#10 20 10);(?t;#?t;=t;#'=t)",
    }) |expr| try compareDispatch(s, expr);

    // Exercise parallel radix-partitioned table classification, parallel `.sym` direct grouping,
    // wide (>65,535) bitset `?x`/`#?x`, and `.sym` ordered/compact `u?x` with worker threads and 0 leaks.
    var acct = accounting.AccountingAllocator.init(alloc);
    {
        const ps = try Session.create(acct.allocator(), .{ .max_workers = 4 });
        defer ps.destroy();
        for ([_][]const u8{
            "n:70000;i:!n;k:100000+66000!i*37;(#?k;(?k)[!8];((?k)?k)[!16])",
            "n:70000;s:n#(`$$!6000);u:?s;(#u;#'=s;(u?s)~((?s)?s))",
            "n:70000;i:!n;t:+`a`b`c!(1000000007*17!i;n#`a`b`c`d`e;3!i);(#'=t;#?t;?t;+/'i@=t)",
        }) |expr| try compareDispatch(ps, expr);
        // Also verify high-cardinality (>10,000 groups) parallel table classification directly:
        const hi = try ps.evalRender(acct.allocator(), "n:70000;i:!n;t:+`a`b!(1000000007*5003!i;7!i);(#?t)=+/0<.#'=t");
        defer acct.allocator().free(hi);
        try std.testing.expectEqualStrings("1b", hi);

        if (comptime builtin.os.tag != .freestanding and builtin.os.tag != .windows) {
            const tmp_pq = "/tmp/kiwi_v2_par_sym_unit_test.parquet";
            defer _ = std.c.unlink(tmp_pq);
            const s1 = try Session.create(acct.allocator(), .{ .max_workers = 1 });
            defer s1.destroy();
            // 40,000 rows (>= 32,768) with >256 KiB payload to exercise `decodeSymColsParallel`
            const build_pq =
                \\u:`$(("https://example.org/path/segment/item/",)'$!5000);
                \\u[0]:`;
                \\t:+(,`url)!,40000#u;
                \\write["/tmp/kiwi_v2_par_sym_unit_test.parquet";toparquet t];
            ;
            const built = try ps.eval(build_pq);
            ps.heap.release(built);

            const q = "r:readparquet[\"/tmp/kiwi_v2_par_sym_unit_test.parquet\";`url;();1b];(#r;+/r[`url]=` ;#?r[`url];(#'=r[`url])[`$\"https://example.org/path/segment/item/42\"])";
            const got_par = try ps.evalRender(acct.allocator(), q);
            defer acct.allocator().free(got_par);
            const got_ser = try s1.evalRender(acct.allocator(), q);
            defer acct.allocator().free(got_ser);
            try std.testing.expectEqualStrings(got_ser, got_par);

            // Differential tests for page-skipping indexed Parquet gather (`readparquet[...][j]`, `@ j`, projected col `[j]` & `@ j`)
            const gather_pq = "/tmp/kiwi_v2_gather_unit_test.parquet";
            defer _ = std.c.unlink(gather_pq);
            const build_gather_pq =
                \\n:40000;i:!n;
                \\u:(("https://site.test/item/",)'$500!i);
                \\u[0]:"";u[19999]:"";u[39999]:"tail";
                \\v:i*3;v[7]:0N;v[25001]:0N;
                \\b:0=(5!i);
                \\t:+`url`num`flag!(u;v;b);
                \\write["/tmp/kiwi_v2_gather_unit_test.parquet";toparquet t];
            ;
            const built_g = try ps.eval(build_gather_pq);
            ps.heap.release(built_g);

            for ([_][]const u8{
                "readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";();();1b][0 7 19999 25001 39999]",
                "(readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`url`num;();0b])@39999 7 0 7 25001",
                "readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`url;();1b][`url][39999 0 12345 19999 12345]",
                "(readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`url;();0b][`url])@25001 0 39999 42",
                "(readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`num;();1b][`num])@25001 7 0 39999",
                "(readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`flag;();1b][`flag])@!15",
                "readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";();();1b][!0]",
                "readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`url;();0b][`url][!0]",
                "readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`num;();1b][`num][-1 0 -2]",
                "(readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`num;();1b][`num])@-1 0 50000",
                "(readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`url;();0b][`url])@-1 0 50000",
                "readparquet[\"/tmp/kiwi_v2_gather_unit_test.parquet\";`num;();1b][`num][!15000]",
            }) |gexpr| try compareDispatch(ps, gexpr);
        }
    }
    try acct.expectZeroLeaks();
}
