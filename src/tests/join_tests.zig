const std = @import("std");
const Session = @import("../session.zig").Session;

// ---------------------------------------------------------------------------
// Zero-Leak Unit Tests (`lj`, `ij`, `aj`, `wj`, `wj1`)
// ---------------------------------------------------------------------------

test "lj, ij, aj, wj, and wj1 cover single/multi-key, collisions, nulls, duplicates, unsorted inputs, lambdas, and zero leaks" {
    const AccountingAllocator = @import("../accounting_allocator.zig").AccountingAllocator;
    var acct = AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .pool_budget_bytes = 0, .max_workers = 4, .gpu_mode = .off });
        defer s.destroy();

        const checks = [_][]const u8{
            // 1. lj: left-preserving, unmatched nulls, first-match-wins on right dups, colliding non-key overlay
            "L:+`k`v`c!(`a`b`c`a; 10 20 30 40; 1.0 2.0 3.0 4.0); R:+`k`c`w!(`a`b`a; 9.0 0n 8.0; 100 200 300); J:lj[`k; L; R]; (4=#J) & (J[`w]~100 200 0N 100) & (J[`c]~9.0 2.0 3.0 9.0) & (J[`v]~10 20 30 40)",
            // Floating equality, duplicate keys, lazy payloads and a gather with misses.
            "L:+`k`a`b!(0n -0.0 2.5 9.0;!4;|10 20 30 40);R:+`k`v!(0.0 0n 0n 2.5;|!4);J:lj[`k;L;R];(J[`v]~2 3 0 0N)&(J[`a]~!4)&(J[`b]~40 30 20 10)",
            // Sparse signed i32 keys exercise both hash probes and i32 overlays.
            "L:+`k`s`v!(-1000000 1000000 500000;`a`b`c;100000 200000 300000); R:+`k`s`v!(1000000 -1000000;`b`a;800000 900000); (lj[`k;L;R][`v]~900000 800000 300000) & (lj[`k`s;L;R][`v]~900000 800000 300000)",
            "T:+`k`s`v!(-1000000 1000000 -1000000;`a`b`a;10 20 30); k:T[`k`s];v:T[`v];G:+/'v@=k; ((.G)~40 20)&((!G)~?k)",
            "L:+`t`v!(100000 100002 100004;100000 200000 300000); R:+`t`v!(100001 100003;800000 900000); aj[`t;L;R][`v]~100000 800000 900000",
            // 2. ij: inner join with 1:N duplicates on right, colliding col overwritten by right, plus 1:1 LUT fast path
            "L:+`k`v`c!(1 2 3; 10 20 30; 1.0 2.0 3.0); R:+`k`c`w!(2 1 2; 22.0 11.0 23.0; 200 100 201); J:ij[`k; L; R]; (3=#J) & (J[`k]~1 2 2) & (J[`v]~10 20 20) & (J[`w]~100 200 201) & (J[`c]~11.0 22.0 23.0)",
            "L:+`k`v!(1 2 3; 10 20 30); R:+`k`w!(3 1; 300 100); J:ij[`k;L;R]; (2=#J) & (J[`k]~1 3) & (J[`w]~100 300)",
            // 3. multi-key lj & ij (date + sym)
            "L:+`d`s`x!(1 1 2;`a`b`a;10 20 30); R:+`d`s`y!(1 2;`a`a;100 200); (lj[`d`s;L;R][`y]~100 0N 200) & (ij[`d`s;L;R][`x]~10 30)",
            // 4. aj partitioned (`sym`t): prevailing <= match, last-of-tied timestamps wins, before-first-quote -> null, unsorted right!
            "TR:+`sym`t`px!(`AAPL`AAPL`MSFT`AAPL`NVDA; 100 105 102 90 100; 10.0 11.0 20.0 9.0 50.0); QT:+`sym`t`bid!(`AAPL`MSFT`AAPL`AAPL`AAPL; 100 100 95 100 104; 100.1 200.1 95.1 100.2 104.1); A:aj[`sym`t; TR; QT]; (5=#A) & (A[`t]~100 105 102 90 100) & ((100.2=A[`bid][0])&(104.1=A[`bid][1])&(200.1=A[`bid][2])&(^A[`bid][3])&(^A[`bid][4]))",
            // 5. aj unpartitioned (`t) with float timestamps and NaN
            "L:+`t`x!(1.5 2.0 0.5 0n; 1 2 3 4); R:+`t`y!(2.0 1.0 1.5; 20 10 15); A:aj[`t; L; R]; A[`y]~15 20 0N 0N",
            // 6. string-key lj & aj (Parquet/CSV string columns)
            "L:+`s`t`v!((\"aa\";\"bb\";\"aa\"); 10 20 30; 1 2 3); R:+`s`t`q!((\"aa\";\"aa\"); 5 25; 50 250); (lj[`s;L;R][`q]~50 0N 50) & (aj[`s`t;L;R][`q]~50 0N 250)",
            // 7. wj vs wj1 prevailing-quote semantics (exact kdb invariant + tied timestamps at w0 + empty window)
            "TR:+`sym`t!(`a`a`a`b; 25 20 -5 25); QT:+`sym`t`bid!(`a`a`a`a`a; 10 20 20 30 40; 100.0 200.0 205.0 300.0 400.0); W:wj[-5 10; `sym`t; TR; (QT; (`lo; &/; `bid); (`hi; |/; `bid); (`n; #; `bid))]; W1:wj1[-5 10; `sym`t; TR; (QT; (`lo; &/; `bid); (`hi; |/; `bid); (`n; #; `bid))]; (W[`n]~2 4 0 0) & (W1[`n]~3 3 0 0) & (205.0=W[`lo][0]) & (200.0=W1[`lo][0]) & (300.0=W[`hi][0]) & (100.0=W[`lo][1]) & (200.0=W1[`lo][1]) & (^W[`lo][2]) & (^W[`lo][3])",
            // 8. wj[0 0; ...] with `last matches aj identically!
            "TR:+`sym`t!(`AAPL`AAPL`MSFT`AAPL`NVDA; 100 105 102 90 100); QT:+`sym`t`bid!(`AAPL`MSFT`AAPL`AAPL`AAPL; 100 100 95 100 104; 100.1 200.1 95.1 100.2 104.1); A:aj[`sym`t; TR; QT]; W:wj[0 0; `sym`t; TR; (QT; (`last; `bid))]; (A[`bid]~W[`bid])",
            // 9. wj with explicit kdb (w_start; w_end) vectors, wavg, avg, sum, first, last, and custom K lambda `{+/x*y}`!
            "TR:+`sym`t!(`a`a; 10 20); QT:+`sym`t`sz`px!(`a`a`a`a; 5 10 15 20; 10 30 20 40; 100.0 102.0 104.0 106.0); W:wj[(0 10; 10 20); `sym`t; TR; (QT; (`ssz; +/; `sz); (`vwap; `wavg; `sz; `px); (`avgpx; `avg; `px); (`notional; {+/x*y}; `sz; `px))]; (W[`ssz]~40 90) & (101.5=W[`vwap][0]) & (101.0=W[`avgpx][0]) & (4060.0=W[`notional][0]) & (9380.0=W[`notional][1])",
            // 10. wj1 unpartitioned (`t) with float timestamps + `::` list agg + string-key wj
            "L:+`t`x!(1.5 3.0; 1 2); R:+`t`v!(1.0 2.0 3.0; 10 20 30); W:wj1[-0.5 0.5; `t; L; (R; (`s; `sum; `v); (`vs; ::; `v))]; (W[`s]~30 30) & (W[`vs][0]~10 20) & (W[`vs][1]~(,30))",
            "L:+`s`t!((\"aa\";\"bb\";\"aa\"); 10 20 30); R:+`s`t`q!((\"aa\";\"aa\";\"aa\"); 5 12 25; 50 120 250); W:wj[-5 5; `s`t; L; (R; (`qsum; +/; `q); (`qfirst; *; `q))]; (W[`qsum]~170 0 250) & (W[`qfirst]~50 0N 250)",
            // 12. reductions over saved groups `op/'v@g` + fast pointer-cached `` `$ `` cast (S2)
            "k:1 2 1 2 1; v:10.0 20.0 30.0 0n 50.0; g:=k; ((+/'(0^v)@g)~1 2!90.0 20.0) & ((|/'v@g)~1 2!50.0 0n) & ((&/'v@.g)~10.0 0n) & ((|/'v@g)~{|/x}'v@g) & ((+/'(~^v)@.g)~3 1) & ((`$(\"aa\";\"bb\";\"aa\"))~`aa`bb`aa)",
            // Masked project and sum, including short masks.
            "T:+`k`px!(1 2 3 4;10 20 30 40);m:1010b;sub:T[&m];(((T[&m])[`px])~10 30)&(((T[&m])[`k`px])~sub)&(40=+/(T[&m])[`px])",
            "S:fromcsv \"u,v\\naa,10\\nbb,20\\naa,30\\ncc,40\\n\";ms:101b;((S[`u])[&ms])~((S[0 2])[`u])",
        };
        for (checks) |expr| {
            const r = try s.eval(expr);
            defer s.heap.release(r);
            try std.testing.expect(r.isBool() and r.asBool());
        }
    }
    try acct.expectZeroLeaks();
}
