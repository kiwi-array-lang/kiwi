const std = @import("std");
const heap = @import("../heap.zig");
const value_mod = @import("../value.zig");

const Value = value_mod.Value;
const ValueTag = value_mod.ValueTag;
const BuiltinId = value_mod.BuiltinId;
const int_null = value_mod.int_null;
const isFloatNull = value_mod.isFloatNull;

test "Value NaN-box round-trips, tag disjointness, and contiguous isHeap" {
    const inline_samples = [_]i64{
        0,
        1,
        -1,
        42,
        -42,
        Value.min_inline_int,
        Value.max_inline_int,
        Value.min_inline_int + 1,
        Value.max_inline_int - 1,
    };
    for (inline_samples) |v| {
        const val = Value.inlineInt(v);
        try std.testing.expectEqual(ValueTag.int, val.tag());
        try std.testing.expect(!val.isHeap());
        try std.testing.expectEqual(v, val.asInt());
    }

    try std.testing.expect(!Value.fitsInlineInt(int_null));
    try std.testing.expect(!Value.fitsInlineInt(std.math.maxInt(i64)));
    try std.testing.expect(!Value.fitsInlineInt(Value.max_inline_int + 1));
    try std.testing.expect(!Value.fitsInlineInt(Value.min_inline_int - 1));

    // Booleans, chars, nil, symbols, builtins, f32 are non-heap
    const t = Value.fromBool(true);
    const f = Value.fromBool(false);
    try std.testing.expect(!t.isHeap());
    try std.testing.expect(!f.isHeap());
    try std.testing.expect(t.isBool() and t.asBool());
    try std.testing.expect(f.isBool() and !f.asBool());

    const ch = Value.char('k');
    try std.testing.expectEqual(ValueTag.char, ch.tag());
    try std.testing.expect(!ch.isHeap());
    try std.testing.expect(ch.isChar());
    try std.testing.expect(!ch.isBool());
    try std.testing.expectEqual(@as(u8, 'k'), ch.asChar());

    const nl = Value.nil();
    try std.testing.expectEqual(ValueTag.nil, nl.tag());
    try std.testing.expect(!nl.isHeap());
    try std.testing.expect(nl.isNil());
    try std.testing.expect(!nl.isBool() and !nl.isChar());

    const s = Value.sym(0xdead_beef);
    try std.testing.expectEqual(ValueTag.sym, s.tag());
    try std.testing.expect(!s.isHeap());
    try std.testing.expectEqual(@as(u32, 0xdead_beef), s.asSym());

    const b = Value.builtin(.add);
    try std.testing.expectEqual(ValueTag.builtin, b.tag());
    try std.testing.expect(!b.isHeap());
    try std.testing.expectEqual(BuiltinId.add, b.asBuiltin());

    const f32v = Value.float32(-3.25);
    try std.testing.expectEqual(ValueTag.float32, f32v.tag());
    try std.testing.expect(!f32v.isHeap());
    try std.testing.expectEqual(@as(f32, -3.25), f32v.asFloat32());
    try std.testing.expectEqual(@as(f64, -3.25), f32v.asFloat());

    // Floats including -0.0, +/-Inf, canonical NaN, and reserved-tag NaN canonicalization
    const f64_samples = [_]f64{ 0.0, -0.0, 1.5, -1e300, std.math.inf(f64), -std.math.inf(f64) };
    for (f64_samples) |x| {
        const fv = Value.float(x);
        try std.testing.expectEqual(ValueTag.float, fv.tag());
        try std.testing.expect(!fv.isHeap());
        try std.testing.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(fv.asFloat())));
    }

    // Crafted negative NaNs colliding with tag range must canonicalize cleanly to float_null_bits
    for (0..8) |offset| {
        const colliding_bits: u64 = (@as(u64, 0xfff8 + @as(u16, @intCast(offset))) << 48) | 0x1234;
        const fv = Value.float(@bitCast(colliding_bits));
        try std.testing.expectEqual(ValueTag.float, fv.tag());
        try std.testing.expect(!fv.isHeap());
        try std.testing.expect(isFloatNull(fv.asFloat()));
    }

    // Heap tags are contiguous 0xfffd..0xffff
    var boxed = heap.BoxedInt{
        .header = heap.ObjHeader.init(.boxed_int, .i64),
        .value = int_null,
    };
    const bv = Value.boxedInt(&boxed);
    try std.testing.expect(bv.isHeap());
    try std.testing.expectEqual(ValueTag.int, bv.tag());
    try std.testing.expectEqual(int_null, bv.asInt());
}
