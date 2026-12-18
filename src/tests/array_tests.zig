const std = @import("std");
const accounting = @import("../accounting_allocator.zig");
const value_mod = @import("../value.zig");
const heap_mod = @import("../heap.zig");
const array = @import("../array.zig");

const Value = value_mod.Value;
const Heap = heap_mod.Heap;
const DType = heap_mod.DType;
const DenseHeader = heap_mod.DenseHeader;
const StridedView = heap_mod.StridedView;
const max_rank = heap_mod.max_rank;
const asArrayHeader = array.asArrayHeader;
const arrayDims = array.arrayDims;
const arrayLen = array.arrayLen;
const getElement = array.getElement;
const ensureDense = array.ensureDense;
const getDenseElement = array.getDenseElement;
const initDense = array.initDense;
const bitSet = array.bitSet;
const reshape = array.reshape;
const transpose2D = array.transpose2D;
const reverseAxis0 = array.reverseAxis0;
const sliceAxis0 = array.sliceAxis0;
const initIota = array.initIota;
const fromSlice = array.fromSlice;
const appendScalar = array.appendScalar;
const concatSameDType = array.concatSameDType;
const fromBoolSlice = array.fromBoolSlice;
const fromString = array.fromString;

// ---------------------------------------------------------------------------
// Naive Reference Oracle & Exhaustive Verification Tests
// ---------------------------------------------------------------------------

const OracleArray = struct {
    items: std.ArrayList(i64) = .empty,
    shape: [max_rank]usize = @splat(0),
    rank: u8 = 1,

    fn deinit(self: *OracleArray, allocator: std.mem.Allocator) void {
        self.items.deinit(allocator);
    }

    fn initIota(allocator: std.mem.Allocator, n: usize) !OracleArray {
        var o = OracleArray{};
        try o.items.ensureTotalCapacity(allocator, n);
        for (0..n) |i| o.items.appendAssumeCapacity(@intCast(i));
        o.shape[0] = n;
        o.rank = 1;
        return o;
    }

    fn sliceAxis0(self: *const OracleArray, allocator: std.mem.Allocator, start: usize, count: usize, step: isize) !OracleArray {
        var out = OracleArray{
            .shape = self.shape,
            .rank = self.rank,
        };
        out.shape[0] = count;
        if (count == 0) return out;
        const row_elems = self.items.items.len / self.shape[0];
        try out.items.ensureTotalCapacity(allocator, count * row_elems);
        for (0..count) |r| {
            const src_row: usize = @intCast(@as(isize, @intCast(start)) + @as(isize, @intCast(r)) * step);
            const base = src_row * row_elems;
            out.items.appendSliceAssumeCapacity(self.items.items[base .. base + row_elems]);
        }
        return out;
    }

    fn reverseAxis0(self: *const OracleArray, allocator: std.mem.Allocator) !OracleArray {
        if (self.shape[0] <= 1) {
            var copy = OracleArray{ .shape = self.shape, .rank = self.rank };
            try copy.items.appendSlice(allocator, self.items.items);
            return copy;
        }
        return self.sliceAxis0(allocator, self.shape[0] - 1, self.shape[0], -1);
    }

    fn transpose2D(self: *const OracleArray, allocator: std.mem.Allocator) !OracleArray {
        std.debug.assert(self.rank == 2);
        const rows = self.shape[0];
        const cols = self.shape[1];
        var out = OracleArray{ .rank = 2 };
        out.shape[0] = cols;
        out.shape[1] = rows;
        try out.items.ensureTotalCapacity(allocator, rows * cols);
        for (0..cols) |c| {
            for (0..rows) |r| {
                out.items.appendAssumeCapacity(self.items.items[r * cols + c]);
            }
        }
        return out;
    }

    fn reshape(self: *const OracleArray, allocator: std.mem.Allocator, new_dims: []const usize) !OracleArray {
        var out = OracleArray{ .rank = @intCast(new_dims.len) };
        @memcpy(out.shape[0..new_dims.len], new_dims);
        try out.items.appendSlice(allocator, self.items.items);
        return out;
    }
};

fn expectArrayMatchesOracle(heap: *Heap, v: Value, oracle: *const OracleArray) !void {
    const hdr = asArrayHeader(v) orelse return error.TestUnexpectedResult;
    var scratch: [1]usize = undefined;
    const dims = arrayDims(hdr, &scratch);
    try std.testing.expectEqualSlices(usize, oracle.shape[0..oracle.rank], dims);
    try std.testing.expectEqual(oracle.items.items.len, arrayLen(hdr));

    // Verify views NEVER nest (strided view always points directly to a dense_array).
    if (hdr.kind == .strided_view) {
        const view: *const StridedView = @fieldParentPtr("header", hdr);
        try std.testing.expectEqual(heap_mod.HeapKind.dense_array, view.base.header.kind);
    }

    for (oracle.items.items, 0..) |expected, i| {
        const elem = try getElement(heap, hdr, i);
        defer heap.release(elem);
        switch (hdr.dtype) {
            .bit => try std.testing.expectEqual(expected != 0, elem.asBool()),
            .u8 => try std.testing.expectEqual(@as(u8, @intCast(expected)), elem.asChar()),
            .f32 => try std.testing.expectEqual(@as(f32, @floatFromInt(expected)), elem.asFloat32()),
            .f64 => try std.testing.expectEqual(@as(f64, @floatFromInt(expected)), elem.asFloat()),
            .sym => try std.testing.expectEqual(@as(u32, @intCast(expected)), elem.asSym()),
            else => try std.testing.expectEqual(expected, elem.asInt()),
        }
    }

    // Materialized dense copy must match element-for-element too.
    const dense = try ensureDense(heap, hdr);
    defer heap.releaseHeader(&dense.header);
    try std.testing.expectEqual(oracle.items.items.len, dense.len);
    for (oracle.items.items, 0..) |expected, i| {
        const elem = try getDenseElement(heap, dense, i);
        defer heap.release(elem);
        switch (hdr.dtype) {
            .bit => try std.testing.expectEqual(expected != 0, elem.asBool()),
            .u8 => try std.testing.expectEqual(@as(u8, @intCast(expected)), elem.asChar()),
            .f32 => try std.testing.expectEqual(@as(f32, @floatFromInt(expected)), elem.asFloat32()),
            .f64 => try std.testing.expectEqual(@as(f64, @floatFromInt(expected)), elem.asFloat()),
            .sym => try std.testing.expectEqual(@as(u32, @intCast(expected)), elem.asSym()),
            else => try std.testing.expectEqual(expected, elem.asInt()),
        }
    }
}

test "unified Array view composition matches naive oracle across all 10 DTypes" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    var heap = Heap.init(acct.allocator(), 0);

    const all_dtypes = [_]DType{ .bit, .u8, .i8, .i16, .i32, .i64, .f32, .f64, .sym, .val };
    const n: usize = 24;

    for (all_dtypes) |dt| {
        var oracle = try OracleArray.initIota(std.testing.allocator, n);
        defer oracle.deinit(std.testing.allocator);
        if (dt == .bit) {
            for (oracle.items.items, 0..) |*slot, i| slot.* = @intCast(i & 1);
        }

        const base = try initDense(&heap, dt, n);
        defer heap.release(base);
        const dense: *DenseHeader = @fieldParentPtr("header", base.asObj());
        for (oracle.items.items, 0..) |v, i| {
            switch (dt) {
                .bit => bitSet(dense.payloadMut(.bit), i, v != 0),
                .u8 => dense.payloadMut(.u8)[i] = @intCast(v),
                .i8 => dense.payloadMut(.i8)[i] = @intCast(v),
                .i16 => dense.payloadMut(.i16)[i] = @intCast(v),
                .i32 => dense.payloadMut(.i32)[i] = @intCast(v),
                .i64 => dense.payloadMut(.i64)[i] = v,
                .f32 => dense.payloadMut(.f32)[i] = @floatFromInt(v),
                .f64 => dense.payloadMut(.f64)[i] = @floatFromInt(v),
                .sym => dense.payloadMut(.sym)[i] = @intCast(v),
                .val => dense.payloadMut(.val)[i] = try heap.intValue(v),
                else => unreachable,
            }
        }

        // Chain: reshape(4, 6) -> transpose(6, 4) -> reverseAxis0 -> sliceAxis0(1, 3, 2) -> reshape(12)
        const r1 = try reshape(&heap, base.asObj(), &.{ 4, 6 });
        defer heap.release(r1);
        var o1 = try oracle.reshape(std.testing.allocator, &.{ 4, 6 });
        defer o1.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, r1, &o1);

        const t1 = try transpose2D(&heap, r1.asObj());
        defer heap.release(t1);
        var o2 = try o1.transpose2D(std.testing.allocator);
        defer o2.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, t1, &o2);

        const rev = try reverseAxis0(&heap, t1.asObj());
        defer heap.release(rev);
        var o3 = try o2.reverseAxis0(std.testing.allocator);
        defer o3.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, rev, &o3);

        const sl = try sliceAxis0(&heap, rev.asObj(), 1, 3, 2);
        defer heap.release(sl);
        var o4 = try o3.sliceAxis0(std.testing.allocator, 1, 3, 2);
        defer o4.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, sl, &o4);

        // Non-contiguous reshape materializes cleanly
        const flat = try reshape(&heap, sl.asObj(), &.{12});
        defer heap.release(flat);
        var o5 = try o4.reshape(std.testing.allocator, &.{12});
        defer o5.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, flat, &o5);
    }

    heap.deinit();
    try acct.expectZeroLeaks();
}

test "range array O(1) slice, reverse, reshape, and COW append" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();

        var oracle = try OracleArray.initIota(std.testing.allocator, 10);
        defer oracle.deinit(std.testing.allocator);

        const r = try initIota(&heap, 10);
        defer heap.release(r);
        try expectArrayMatchesOracle(&heap, r, &oracle);

        const rev = try reverseAxis0(&heap, r.asObj());
        defer heap.release(rev);
        try std.testing.expectEqual(heap_mod.HeapKind.range_array, rev.asObj().kind);
        var o_rev = try oracle.reverseAxis0(std.testing.allocator);
        defer o_rev.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, rev, &o_rev);

        const sl = try sliceAxis0(&heap, rev.asObj(), 2, 4, 2);
        defer heap.release(sl);
        try std.testing.expectEqual(heap_mod.HeapKind.range_array, sl.asObj().kind);
        var o_sl = try o_rev.sliceAxis0(std.testing.allocator, 2, 4, 2);
        defer o_sl.deinit(std.testing.allocator);
        try expectArrayMatchesOracle(&heap, sl, &o_sl);

        // COW in-place append on unique dense vector stays at same address within size class
        var vec = try fromSlice(&heap, .i32, &.{ 10, 20 });
        defer heap.release(vec);
        const addr_before = @intFromPtr(vec.asObj());
        try appendScalar(&heap, &vec, Value.inlineInt(30));
        try std.testing.expectEqual(addr_before, @intFromPtr(vec.asObj()));

        // Shared reference forces COW clone on append without mutating original
        const shared = heap.retain(vec);
        defer heap.release(shared);
        try appendScalar(&heap, &vec, Value.inlineInt(40));
        try std.testing.expect(addr_before != @intFromPtr(vec.asObj()));
        try std.testing.expectEqual(@as(usize, 3), arrayLen(shared.asObj()));
        try std.testing.expectEqual(@as(usize, 4), arrayLen(vec.asObj()));

        // Self-concat `vec,vec` works safely without overlapping memcpy UB
        try concatSameDType(&heap, &vec, vec);
        try std.testing.expectEqual(@as(usize, 8), arrayLen(vec.asObj()));

        // Packed `.bit` append + concat across 64-bit word boundaries (0 -> 65 -> 130)
        var bits = try fromBoolSlice(&heap, &.{ true, false, true, true, false });
        defer heap.release(bits);
        for (5..65) |i| {
            try appendScalar(&heap, &bits, Value.fromBool((i % 3) == 0));
        }
        try concatSameDType(&heap, &bits, bits);
        try std.testing.expectEqual(@as(usize, 130), arrayLen(bits.asObj()));
        const first_half_64 = try getElement(&heap, bits.asObj(), 64);
        const second_half_64 = try getElement(&heap, bits.asObj(), 129);
        try std.testing.expectEqual(first_half_64.asBool(), second_half_64.asBool());
    }
    try acct.expectZeroLeaks();
}

fn oomStressScenario(allocator: std.mem.Allocator) !void {
    var heap = Heap.init(allocator, 0);
    defer heap.deinit();

    // Test dense + shape + strided + transpose + non-contiguous reshape + range + COW append + concat + val RC children
    var v = try fromSlice(&heap, .i32, &.{ 1, 2, 3, 4, 5, 6 });
    defer heap.release(v);

    const m = try reshape(&heap, v.asObj(), &.{ 2, 3 });
    defer heap.release(m);
    const mt = try transpose2D(&heap, m.asObj());
    defer heap.release(mt);
    const mrev = try reverseAxis0(&heap, mt.asObj());
    defer heap.release(mrev);
    const flat = try reshape(&heap, mrev.asObj(), &.{6});
    defer heap.release(flat);

    // Grow across size-class boundary
    for (0..20) |i| {
        try appendScalar(&heap, &v, Value.inlineInt(@intCast(i)));
    }
    const r = try initIota(&heap, 5);
    defer heap.release(r);
    try concatSameDType(&heap, &v, r);

    // Boxed `.val` array holding RC-managed child arrays + boxed i64
    const child = try fromString(&heap, "kiwi");
    defer heap.release(child);
    const big = try heap.intValue(value_mod.int_null);
    defer heap.release(big);
    var boxed = try fromSlice(&heap, .val, &.{ child, big });
    defer heap.release(boxed);
    try appendScalar(&heap, &boxed, child);
    try concatSameDType(&heap, &boxed, boxed);
}

test "OOM fault injection across all array and RC paths leaks zero bytes" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomStressScenario, .{});
}

fn fuzzViewSequence(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [32]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    var heap = Heap.init(acct.allocator(), 0);
    defer {
        heap.deinit();
        acct.expectZeroLeaks() catch unreachable;
    }

    const base_len: usize = 12;
    var cur = try initIota(&heap, base_len);
    defer heap.release(cur);
    var oracle = try OracleArray.initIota(std.testing.allocator, base_len);
    defer oracle.deinit(std.testing.allocator);

    for (input) |byte| {
        const op = byte % 5;
        var scratch: [1]usize = undefined;
        const dims = arrayDims(cur.asObj(), &scratch);
        switch (op) {
            0 => {
                const next = try reverseAxis0(&heap, cur.asObj());
                const next_o = try oracle.reverseAxis0(std.testing.allocator);
                heap.release(cur);
                oracle.deinit(std.testing.allocator);
                cur = next;
                oracle = next_o;
            },
            1 => {
                if (dims[0] >= 2) {
                    const start = (byte >> 3) % dims[0];
                    const rem = dims[0] - start;
                    const count = 1 + ((byte >> 5) % rem);
                    const next = try sliceAxis0(&heap, cur.asObj(), start, count, 1);
                    const next_o = try oracle.sliceAxis0(std.testing.allocator, start, count, 1);
                    heap.release(cur);
                    oracle.deinit(std.testing.allocator);
                    cur = next;
                    oracle = next_o;
                }
            },
            2 => {
                if (dims.len == 2) {
                    const next = try transpose2D(&heap, cur.asObj());
                    const next_o = try oracle.transpose2D(std.testing.allocator);
                    heap.release(cur);
                    oracle.deinit(std.testing.allocator);
                    cur = next;
                    oracle = next_o;
                }
            },
            3 => {
                const total = arrayLen(cur.asObj());
                if (total > 0 and (total % 2) == 0 and dims.len == 1) {
                    const new_dims = [_]usize{ 2, total / 2 };
                    const next = try reshape(&heap, cur.asObj(), &new_dims);
                    const next_o = try oracle.reshape(std.testing.allocator, &new_dims);
                    heap.release(cur);
                    oracle.deinit(std.testing.allocator);
                    cur = next;
                    oracle = next_o;
                }
            },
            4 => {
                const total = arrayLen(cur.asObj());
                if (dims.len != 1) {
                    const new_dims = [_]usize{total};
                    const next = try reshape(&heap, cur.asObj(), &new_dims);
                    const next_o = try oracle.reshape(std.testing.allocator, &new_dims);
                    heap.release(cur);
                    oracle.deinit(std.testing.allocator);
                    cur = next;
                    oracle = next_o;
                }
            },
            else => unreachable,
        }
        try expectArrayMatchesOracle(&heap, cur, &oracle);
    }
}

test "fuzz view algebra against naive reference oracle" {
    try std.testing.fuzz({}, fuzzViewSequence, .{
        .corpus = &.{
            &.{ 3, 2, 0, 1, 4, 0 },
            &.{ 0, 1, 0, 3, 2, 0, 1, 4 },
        },
    });
}

test "byte search matches scalar positions at vector boundaries and nonzero starts" {
    var text: [96]u8 = undefined;
    var needle: [19]u8 = @splat('a');
    for (1..needle.len + 1) |len| {
        const key = needle[0..len];
        // Many candidates pass the endpoint test but fail the interior.
        const pivot = len / 2;
        key[pivot] = 'b';
        defer key[pivot] = 'a';
        for (0..35) |pos| {
            @memset(&text, 'a');
            @memcpy(text[pos..][0..len], key);
            for ([_]usize{ 0, 1, 15, 16, 17, pos, pos + 1, text.len }) |start| {
                const expected = std.mem.indexOfPos(u8, &text, start, key);
                try std.testing.expectEqual(expected, array.findBytes(&text, start, key));
            }
            const exact = text[0 .. pos + len];
            try std.testing.expectEqual(@as(?usize, pos), array.findBytes(exact, 0, key));
            try std.testing.expectEqual(@as(?usize, null), array.findBytes(exact[0 .. exact.len - 1], 0, key));
        }
    }
}
