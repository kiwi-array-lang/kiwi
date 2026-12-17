const std = @import("std");
const accounting = @import("../accounting_allocator.zig");
const value_mod = @import("../value.zig");
const heap_mod = @import("../heap.zig");
const array_mod = @import("../array.zig");
const morsel_mod = @import("../morsel.zig");
const kernels = @import("../kernels.zig");

const Value = value_mod.Value;
const Heap = heap_mod.Heap;
const DType = heap_mod.DType;
const DenseHeader = heap_mod.DenseHeader;
const MorselPool = morsel_mod.MorselPool;
const BinaryOp = kernels.BinaryOp;
const KeyIndex = kernels.KeyIndex;
const parallel_min_len = kernels.parallel_min_len;
const binaryArrays = kernels.binaryArrays;
const compareArrays = kernels.compareArrays;
const reduceFlat = kernels.reduceFlat;
const gradeVector = kernels.gradeVector;
const findVector = kernels.findVector;
const whereBitMask = kernels.whereBitMask;
const matmul2D = kernels.matmul2D;
const binaryArrayScalar = kernels.binaryArrayScalar;
const compareArrayScalar = kernels.compareArrayScalar;
const scanFlat = kernels.scanFlat;
const whereIntCounts = kernels.whereIntCounts;

// ---------------------------------------------------------------------------
// Differential Oracle, Overflow Promotion, Parallelism & OOM Tests
// ---------------------------------------------------------------------------

test "binaryArrays matches scalar oracle across edge lengths, mixed widths, views, and inline overflow promotion" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        // Non-overflowing i8 + i8 must STAY .i8 (zero promotion!)
        {
            const n_small: usize = 512;
            const x = try array_mod.initDense(&heap, .i8, n_small);
            defer heap.release(x);
            const y = try array_mod.initDense(&heap, .i8, n_small);
            defer heap.release(y);
            @memset(@as(*DenseHeader, @fieldParentPtr("header", x.asObj())).payloadMut(.i8), 3);
            @memset(@as(*DenseHeader, @fieldParentPtr("header", y.asObj())).payloadMut(.i8), 4);
            const s = try binaryArrays(&heap, .add, x.asObj(), y.asObj());
            defer heap.release(s);
            try std.testing.expectEqual(DType.i8, s.asObj().dtype);
            try std.testing.expectEqual(@as(i8, 7), array_mod.contiguousSlice(.i8, s.asObj()).?[0]);
        }

        const lengths = [_]usize{ 0, 1, 2, 7, 8, 15, 16, 31, 32, 63, 64, 65, 255, 256, 257 };
        for (lengths) |n| {
            // i8 + i8 overflowing mid-array -> automatically promotes to i16!
            const a = try array_mod.initDense(&heap, .i8, n);
            defer heap.release(a);
            const b = try array_mod.initDense(&heap, .i8, n);
            defer heap.release(b);
            const da: *DenseHeader = @fieldParentPtr("header", a.asObj());
            const db: *DenseHeader = @fieldParentPtr("header", b.asObj());
            for (0..n) |i| {
                da.payloadMut(.i8)[i] = if (i + 1 == n) 100 else @intCast(@as(i32, @intCast(i % 40)) - 20);
                db.payloadMut(.i8)[i] = if (i + 1 == n) 80 else @intCast(@as(i32, @intCast((i * 3) % 40)) - 20);
            }

            const sum = try binaryArrays(&heap, .add, a.asObj(), b.asObj());
            defer heap.release(sum);
            if (n > 0) try std.testing.expectEqual(DType.i16, sum.asObj().dtype);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, sum.asObj(), i);
                defer heap.release(got);
                const expected: i64 = @as(i64, da.payloadConst(.i8)[i]) + @as(i64, db.payloadConst(.i8)[i]);
                try std.testing.expectEqual(expected, got.asInt());
            }

            // i8 * i8 overflowing i8 -> promotes to i16
            const prod = try binaryArrays(&heap, .mul, a.asObj(), b.asObj());
            defer heap.release(prod);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, prod.asObj(), i);
                defer heap.release(got);
                const expected: i64 = @as(i64, da.payloadConst(.i8)[i]) * @as(i64, db.payloadConst(.i8)[i]);
                try std.testing.expectEqual(expected, got.asInt());
            }

            // Reversed i8 + RangeArray (mixed width + reversed view + range)
            const rev_a = try array_mod.reverseAxis0(&heap, a.asObj());
            defer heap.release(rev_a);
            const iota_r = try array_mod.initIota(&heap, n);
            defer heap.release(iota_r);
            const mixed = try binaryArrays(&heap, .add, rev_a.asObj(), iota_r.asObj());
            defer heap.release(mixed);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, mixed.asObj(), i);
                defer heap.release(got);
                const expected: i64 = @as(i64, da.payloadConst(.i8)[n - 1 - i]) + @as(i64, @intCast(i));
                try std.testing.expectEqual(expected, got.asInt());
            }

            // Compare reversed i8 < iota -> packed `.bit`
            const cmp = try compareArrays(&heap, .less, rev_a.asObj(), iota_r.asObj());
            defer heap.release(cmp);
            try std.testing.expectEqual(DType.bit, cmp.asObj().dtype);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, cmp.asObj(), i);
                const expected = @as(i64, da.payloadConst(.i8)[n - 1 - i]) < @as(i64, @intCast(i));
                try std.testing.expectEqual(expected, got.asBool());
            }
        }
    }
    try acct.expectZeroLeaks();
}

test "reduceFlat, whereBitMask, gradeVector, findVector, and matmul2D match oracle" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        // RangeArray O(1) sum/min/max
        const r = try array_mod.initRange(&heap, 10, -2, 6); // 10, 8, 6, 4, 2, 0
        defer heap.release(r);
        try std.testing.expectEqual(@as(i64, 30), (try reduceFlat(&heap, null, .sum, r.asObj())).asInt());
        try std.testing.expectEqual(@as(i64, 0), (try reduceFlat(&heap, null, .min, r.asObj())).asInt());
        try std.testing.expectEqual(@as(i64, 10), (try reduceFlat(&heap, null, .max, r.asObj())).asInt());

        // i8 256-LUT grade & find
        const bytes = try array_mod.fromSlice(&heap, .i8, &.{ 5, -10, 5, 127, -128, 0 });
        defer heap.release(bytes);
        const g_asc = try gradeVector(&heap, bytes.asObj(), true);
        defer heap.release(g_asc);
        try std.testing.expectEqualSlices(i32, &.{ 4, 1, 5, 0, 2, 3 }, array_mod.contiguousSlice(.i32, g_asc.asObj()).?);

        const g_dsc = try gradeVector(&heap, bytes.asObj(), false);
        defer heap.release(g_dsc);
        try std.testing.expectEqualSlices(i32, &.{ 3, 0, 2, 5, 1, 4 }, array_mod.contiguousSlice(.i32, g_dsc.asObj()).?);

        const q = try array_mod.fromSlice(&heap, .i8, &.{ 5, -128, 99, -10 });
        defer heap.release(q);
        const found = try findVector(&heap, bytes.asObj(), q.asObj());
        defer heap.release(found);
        try std.testing.expectEqualSlices(i32, &.{ 0, 4, 6, 1 }, array_mod.contiguousSlice(.i32, found.asObj()).?);

        // Packed bit where + sum/min/max
        const mask = try array_mod.fromBoolSlice(&heap, &.{ false, true, false, true, true, false });
        defer heap.release(mask);
        const w = try whereBitMask(&heap, mask.asObj());
        defer heap.release(w);
        try std.testing.expectEqualSlices(i32, &.{ 1, 3, 4 }, array_mod.contiguousSlice(.i32, w.asObj()).?);
        try std.testing.expectEqual(@as(i64, 3), (try reduceFlat(&heap, null, .sum, mask.asObj())).asInt());
        try std.testing.expectEqual(false, (try reduceFlat(&heap, null, .min, mask.asObj())).asBool());
        try std.testing.expectEqual(true, (try reduceFlat(&heap, null, .max, mask.asObj())).asBool());

        // Zero-copy transposed 2D matmul
        const a_flat = try array_mod.fromSlice(&heap, .f64, &.{ 1, 2, 3, 4, 5, 6 });
        defer heap.release(a_flat);
        const a_mat = try array_mod.reshape(&heap, a_flat.asObj(), &.{ 2, 3 });
        defer heap.release(a_mat);
        const b_t = try array_mod.transpose2D(&heap, a_mat.asObj()); // 3 x 2 transposed view!
        defer heap.release(b_t);
        const prod = try matmul2D(&heap, a_mat.asObj(), b_t.asObj()); // (2x3) * (3x2) = [[14,32],[32,77]]
        defer heap.release(prod);
        try std.testing.expectEqualSlices(f64, &.{ 14, 32, 32, 77 }, array_mod.contiguousSlice(.f64, prod.asObj()).?);
    }
    try acct.expectZeroLeaks();
}

test "parallel MorselPool reduceFlat matches serial on large i32 and f64 arrays" {
    if (comptime !morsel_mod.supported) return;

    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();
        const pool = try MorselPool.init(std.testing.allocator, 4);
        defer pool.deinit(std.testing.allocator);

        const n: usize = parallel_min_len + 137;
        const v = try array_mod.initDense(&heap, .i32, n);
        defer heap.release(v);
        const dv: *DenseHeader = @fieldParentPtr("header", v.asObj());
        for (dv.payloadMut(.i32), 0..) |*slot, i| {
            slot.* = @as(i32, @intCast(i % 97)) - 48;
        }
        const s_sum = try reduceFlat(&heap, null, .sum, v.asObj());
        const p_sum = try reduceFlat(&heap, pool, .sum, v.asObj());
        try std.testing.expectEqual(s_sum.asInt(), p_sum.asInt());
        try std.testing.expectEqual(
            (try reduceFlat(&heap, null, .min, v.asObj())).asInt(),
            (try reduceFlat(&heap, pool, .min, v.asObj())).asInt(),
        );
        try std.testing.expectEqual(
            (try reduceFlat(&heap, null, .max, v.asObj())).asInt(),
            (try reduceFlat(&heap, pool, .max, v.asObj())).asInt(),
        );
    }
    try acct.expectZeroLeaks();
}

test "binaryArrayScalar, compareArrayScalar, and scanFlat match oracle across edge lengths and overflow" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        const lengths = [_]usize{ 0, 1, 2, 7, 16, 63, 64, 65, 130, 260 };
        for (lengths) |n| {
            const v = try array_mod.initDense(&heap, .i8, n);
            defer heap.release(v);
            const dv: *DenseHeader = @fieldParentPtr("header", v.asObj());
            for (0..n) |i| {
                dv.payloadMut(.i8)[i] = if (i + 1 == n) 100 else @intCast(@as(i32, @intCast(i % 25)) - 10);
            }

            // Scalar-array add with overflow promotion i8 -> i16
            const added = try binaryArrayScalar(&heap, .add, v.asObj(), Value.inlineInt(50), false);
            defer heap.release(added);
            if (n > 0) try std.testing.expectEqual(DType.i16, added.asObj().dtype);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, added.asObj(), i);
                defer heap.release(got);
                try std.testing.expectEqual(@as(i64, dv.payloadConst(.i8)[i]) + 50, got.asInt());
            }

            // Non-commutative scalar - array
            const subbed = try binaryArrayScalar(&heap, .sub, v.asObj(), Value.inlineInt(10), true);
            defer heap.release(subbed);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, subbed.asObj(), i);
                defer heap.release(got);
                try std.testing.expectEqual(10 - @as(i64, dv.payloadConst(.i8)[i]), got.asInt());
            }

            // Compare scalar < array (swapped to array > scalar)
            const cmp = try compareArrayScalar(&heap, null, .less, v.asObj(), Value.inlineInt(5), true);
            defer heap.release(cmp);
            try std.testing.expectEqual(DType.bit, cmp.asObj().dtype);
            for (0..n) |i| {
                const got = try array_mod.getElement(&heap, cmp.asObj(), i);
                try std.testing.expectEqual(@as(i64, 5) < @as(i64, dv.payloadConst(.i8)[i]), got.asBool());
            }

            // Prefix sum scan with mid-array overflow i8 -> i16
            const sc_add = try scanFlat(&heap, .add, v.asObj());
            defer heap.release(sc_add);
            var run_sum: i64 = 0;
            for (0..n) |i| {
                run_sum += dv.payloadConst(.i8)[i];
                const got = try array_mod.getElement(&heap, sc_add.asObj(), i);
                defer heap.release(got);
                try std.testing.expectEqual(run_sum, got.asInt());
            }

            // Prefix min & max
            const sc_min = try scanFlat(&heap, .min, v.asObj());
            defer heap.release(sc_min);
            const sc_max = try scanFlat(&heap, .max, v.asObj());
            defer heap.release(sc_max);
            var run_min: i64 = 0;
            var run_max: i64 = 0;
            for (0..n) |i| {
                const x: i64 = dv.payloadConst(.i8)[i];
                if (i == 0) {
                    run_min = x;
                    run_max = x;
                } else {
                    run_min = @min(run_min, x);
                    run_max = @max(run_max, x);
                }
                try std.testing.expectEqual(run_min, (try array_mod.getElement(&heap, sc_min.asObj(), i)).asInt());
                try std.testing.expectEqual(run_max, (try array_mod.getElement(&heap, sc_max.asObj(), i)).asInt());
            }
        }

        // Packed `.bit` prefix-AND (`.min`) and prefix-OR (`.max`) across 64-bit word boundary
        var bits_src: [130]bool = undefined;
        for (&bits_src, 0..) |*b, i| b.* = (i < 67);
        const bit_and_in = try array_mod.fromBoolSlice(&heap, &bits_src);
        defer heap.release(bit_and_in);
        const bit_and_out = try scanFlat(&heap, .min, bit_and_in.asObj());
        defer heap.release(bit_and_out);
        for (0..130) |i| {
            try std.testing.expectEqual(i < 67, (try array_mod.getElement(&heap, bit_and_out.asObj(), i)).asBool());
        }

        for (&bits_src, 0..) |*b, i| b.* = (i == 66 or i == 100);
        const bit_or_in = try array_mod.fromBoolSlice(&heap, &bits_src);
        defer heap.release(bit_or_in);
        const bit_or_out = try scanFlat(&heap, .max, bit_or_in.asObj());
        defer heap.release(bit_or_out);
        for (0..130) |i| {
            try std.testing.expectEqual(i >= 66, (try array_mod.getElement(&heap, bit_or_out.asObj(), i)).asBool());
        }

        // u8 string char compare
        const s = try array_mod.fromSlice(&heap, .u8, "banana");
        defer heap.release(s);
        const eq_a = try compareArrayScalar(&heap, null, .equal, s.asObj(), Value.char('a'), false);
        defer heap.release(eq_a);
        const w_a = try whereBitMask(&heap, eq_a.asObj());
        defer heap.release(w_a);
        try std.testing.expectEqualSlices(i32, &.{ 1, 3, 5 }, array_mod.contiguousSlice(.i32, w_a.asObj()).?);
    }
    try acct.expectZeroLeaks();
}

fn kernelOomScenario(allocator: std.mem.Allocator) !void {
    var heap = Heap.init(allocator, 0);
    defer heap.deinit();

    const a = try array_mod.fromSlice(&heap, .i8, &.{ 10, 100, -50, 120 });
    defer heap.release(a);
    const b = try array_mod.fromSlice(&heap, .i8, &.{ 20, 80, -90, 50 });
    defer heap.release(b);
    const sum = try binaryArrays(&heap, .add, a.asObj(), b.asObj());
    defer heap.release(sum);
    const sc_sum = try binaryArrayScalar(&heap, .add, a.asObj(), Value.inlineInt(50), false);
    defer heap.release(sc_sum);
    const cmp = try compareArrays(&heap, .less, a.asObj(), b.asObj());
    defer heap.release(cmp);
    const sc_cmp = try compareArrayScalar(&heap, null, .less, a.asObj(), Value.inlineInt(50), false);
    defer heap.release(sc_cmp);
    const scan = try scanFlat(&heap, .add, a.asObj());
    defer heap.release(scan);
    const w = try whereBitMask(&heap, cmp.asObj());
    defer heap.release(w);
    const g = try gradeVector(&heap, sum.asObj(), true);
    defer heap.release(g);
    const f = try findVector(&heap, sum.asObj(), sum.asObj());
    defer heap.release(f);
}

test "OOM fault injection across M2 kernels leaks zero bytes" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, kernelOomScenario, .{});
}

test "radix grade handles i32/f64 edge cases (NaN, -0.0, ties, >32 len) and whereIntCounts" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        // Float NaN / -inf / -0.0 / +0.0 / +inf / stability (len > 32 to hit radix path)
        var fvals: [40]f64 = undefined;
        for (0..40) |i| fvals[i] = @as(f64, @floatFromInt(20 - @as(i32, @intCast(i))));
        fvals[0] = std.math.nan(f64);
        fvals[5] = std.math.inf(f64);
        fvals[10] = -std.math.inf(f64);
        fvals[15] = -0.0;
        fvals[25] = 0.0;
        fvals[30] = std.math.nan(f64);
        const fv = try array_mod.fromSlice(&heap, .f64, &fvals);
        defer heap.release(fv);

        const g_asc = try gradeVector(&heap, fv.asObj(), true);
        defer heap.release(g_asc);
        const ia = array_mod.contiguousSlice(.i32, g_asc.asObj()).?;
        // NaNs first in original index order (0, 30), then -inf (10), ..., +inf (5) last
        try std.testing.expectEqual(@as(i32, 0), ia[0]);
        try std.testing.expectEqual(@as(i32, 30), ia[1]);
        try std.testing.expectEqual(@as(i32, 10), ia[2]);
        try std.testing.expectEqual(@as(i32, 5), ia[39]);
        // -0.0 (15), 0.0 (20 from 20-20), +0.0 (25) must appear in stable index order 15 < 20 < 25
        var pos15: usize = 0;
        var pos20: usize = 0;
        var pos25: usize = 0;
        for (ia, 0..) |idx, p| {
            if (idx == 15) pos15 = p;
            if (idx == 20) pos20 = p;
            if (idx == 25) pos25 = p;
        }
        try std.testing.expect(pos15 < pos20 and pos20 < pos25);

        const g_desc = try gradeVector(&heap, fv.asObj(), false);
        defer heap.release(g_desc);
        const id = array_mod.contiguousSlice(.i32, g_desc.asObj()).?;
        // +inf (5) first, -inf (10) third-to-last, NaNs last in original index order (0, 30)
        try std.testing.expectEqual(@as(i32, 5), id[0]);
        try std.testing.expectEqual(@as(i32, 10), id[37]);
        try std.testing.expectEqual(@as(i32, 0), id[38]);
        try std.testing.expectEqual(@as(i32, 30), id[39]);

        // i32 min/max + constant-byte skip
        var ivals: [40]i32 = undefined;
        for (0..40) |i| ivals[i] = @intCast(100 - @as(i32, @intCast(i)) * 3);
        ivals[3] = std.math.minInt(i32);
        ivals[7] = std.math.maxInt(i32);
        const iv = try array_mod.fromSlice(&heap, .i32, &ivals);
        defer heap.release(iv);
        const ig = try gradeVector(&heap, iv.asObj(), true);
        defer heap.release(ig);
        const igs = array_mod.contiguousSlice(.i32, ig.asObj()).?;
        try std.testing.expectEqual(@as(i32, 3), igs[0]);
        try std.testing.expectEqual(@as(i32, 7), igs[39]);

        // whereIntCounts: {0,1} fast path (with trailing zero) + general counts + negative Domain error
        const b_arr = try array_mod.fromSlice(&heap, .i8, &.{ 0, 1, 0, 1, 1, 0 });
        defer heap.release(b_arr);
        const wb = try whereIntCounts(&heap, b_arr.asObj());
        defer heap.release(wb);
        try std.testing.expectEqualSlices(i32, &.{ 1, 3, 4 }, array_mod.contiguousSlice(.i32, wb.asObj()).?);

        const c_arr = try array_mod.fromSlice(&heap, .i8, &.{ 0, 2, 0, 1, 3 });
        defer heap.release(c_arr);
        const wc = try whereIntCounts(&heap, c_arr.asObj());
        defer heap.release(wc);
        try std.testing.expectEqualSlices(i32, &.{ 1, 1, 3, 4, 4, 4 }, array_mod.contiguousSlice(.i32, wc.asObj()).?);

        const neg_arr = try array_mod.fromSlice(&heap, .i8, &.{ 1, -1, 0 });
        defer heap.release(neg_arr);
        try std.testing.expectError(error.Domain, whereIntCounts(&heap, neg_arr.asObj()));
    }
    try acct.expectZeroLeaks();
}

test "vector find canonicalizes zeros and NaN payloads, retaining first rows" {
    var heap = Heap.init(std.testing.allocator, 0);
    defer heap.deinit();
    inline for (.{ DType.f16, DType.bf16, DType.f32, DType.f64 }) |dt| {
        const T = dt.ElemType();
        const nan: T = if (dt == .bf16) 0x7fc0 else std.math.nan(T);
        const other: T = if (dt == .bf16) 0xffc1 else -nan;
        const neg_zero: T = if (dt == .bf16) 0x8000 else -0.0;
        const one: T = if (dt == .bf16) 0x3f80 else 1.0;
        const h = try array_mod.fromSlice(&heap, dt, &.{ neg_zero, nan, 0, other });
        defer heap.release(h);
        const q = try array_mod.fromSlice(&heap, dt, &.{ other, 0, one, neg_zero });
        defer heap.release(q);
        const hits = try findVector(&heap, h.asObj(), q.asObj());
        defer heap.release(hits);
        try std.testing.expectEqualSlices(i32, &.{ 1, 0, 4, 0 }, array_mod.contiguousSlice(.i32, hits.asObj()).?);
    }
}

fn checkGroupGrowth(alloc: std.mem.Allocator) !void {
    var heap = Heap.init(alloc, 0);
    defer heap.deinit();
    const dense = try heap.allocDense(.i64, 4096, null);
    defer heap.releaseHeader(&dense.header);
    for (dense.payloadMut(.i64), 0..) |*x, i| x.* = @as(i64, @intCast(i % 2048)) << 32;
    var index = try KeyIndex.init(alloc, dense, .groups);
    defer index.deinit(alloc);
    var first: [2048]u32 = undefined;
    for (0..4096) |i| {
        const id = try index.groupId(alloc, i, first[0..@min(i, first.len)]);
        try std.testing.expectEqual(i % first.len, id);
        if (i < first.len) first[i] = @intCast(i);
    }
}

test "group index retains first rows across growth and frees scratch on failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkGroupGrowth, .{});
}

test "range lookup respects direction, divisibility, empty and constant ranges" {
    var heap = Heap.init(std.testing.allocator, 0);
    defer heap.deinit();
    const q = try array_mod.fromSlice(&heap, .i32, &.{ -4, -3, 0, 3, 4, 6, 9 });
    defer heap.release(q);
    for ([_]i64{ -3, 0, 3 }) |step| {
        for ([_]usize{ 0, 1, 4 }) |n| {
            const h = try array_mod.initRange(&heap, if (step < 0) 6 else -3, step, n);
            defer heap.release(h);
            const d = try array_mod.ensureDense(&heap, h.asObj());
            defer heap.releaseHeader(&d.header);
            const a = try findVector(&heap, h.asObj(), q.asObj());
            defer heap.release(a);
            const b = try findVector(&heap, &d.header, q.asObj());
            defer heap.release(b);
            try std.testing.expectEqualSlices(i32, array_mod.contiguousSlice(.i32, b.asObj()).?, array_mod.contiguousSlice(.i32, a.asObj()).?);
        }
    }
}

test "range scan widens once when the last prefix exceeds i32" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    var heap = Heap.init(acct.allocator(), 0);
    defer heap.deinit();
    for ([_]usize{ 65536, 65537 }) |n| {
        const r = try array_mod.initIota(&heap, n);
        defer heap.release(r);
        const before = acct.stats.alloc_count;
        const scan = try scanFlat(&heap, .add, r.asObj());
        defer heap.release(scan);
        try std.testing.expectEqual(before + 1, acct.stats.alloc_count);
        try std.testing.expectEqual(if (n == 65536) DType.i32 else DType.i64, scan.asObj().dtype);
        const last = try array_mod.getElement(&heap, scan.asObj(), n - 1);
        defer heap.release(last);
        try std.testing.expectEqual(if (n == 65536) @as(i64, 2147450880) else @as(i64, 2147516416), last.asInt());
    }
}
