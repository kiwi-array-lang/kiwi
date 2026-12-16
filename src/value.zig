const std = @import("std");
const heap = @import("heap.zig");

pub const KError = error{
    Parse,
    Type,
    Domain,
    Rank,
    Length,
    Index,
    Name,
    Arity,
    Unsupported,
    Internal,
    OutOfMemory,
    Cancelled,
};

pub const int_null: i64 = std.math.minInt(i64);
pub const float_null_bits: u64 = 0x7ff8_0000_0000_0000;
pub const float32_null_bits: u32 = 0x7fc0_0000;

pub inline fn floatNull() f64 {
    return @bitCast(float_null_bits);
}

pub inline fn float32Null() f32 {
    return @bitCast(float32_null_bits);
}

pub inline fn intToFloat(comptime T: type, x: i64) T {
    return if (x == int_null) std.math.nan(T) else @floatFromInt(x);
}

pub inline fn isIntNull(v: i64) bool {
    return v == int_null;
}

pub inline fn isFloatNull(v: f64) bool {
    return std.math.isNan(v);
}

pub inline fn isFloat32Null(v: f32) bool {
    return std.math.isNan(v);
}

/// Core K verbs & builtins only. Extensions register via `Session.registerNative`
/// rather than inflating the core enum.
pub const BuiltinId = enum(u8) {
    identity,
    add,
    sub,
    mul,
    div,
    pow,
    exp,
    log,
    sin,
    cos,
    tanh,
    sqrt,
    minimum,
    maximum,
    less,
    more,
    equal,
    not,
    iota,
    reverse,
    grade_up,
    grade_down,
    concat,
    count,
    take,
    drop,
    floor,
    null_fill_without,
    reshape,
    cast,
    find,
    unique,
    group,
    where,
    flip,
    split,
    join,
    contains,
    type_of,
    stringify,
    bytes,
    char,
    eval_string,
    apply,
    grad,
    valuegrad,
};

pub const ValueTag = enum(u8) {
    int,
    float,
    float32,
    bool,
    char,
    nil,
    sym,
    builtin,
    closure,
    obj,
};

/// One-word NaN-boxed runtime value.
///
/// Tag layout (top 16 bits — all negative quiet NaNs, never colliding with -Inf `0xfff0`):
/// - `0xfff8`: inline 48-bit signed int
/// - `0xfff9`: inline small immediates (bits 8..15 subtag: 0=bool, 1=char, 2=nil)
/// - `0xfffa`: inline 32-bit interned symbol ID
/// - `0xfffb`: inline 8-bit BuiltinId
/// - `0xfffc`: inline 32-bit f32
/// - `0xfffd`: heap `*Closure`       \
/// - `0xfffe`: heap `*BoxedInt`       |-- contiguous heap tags (`(tag -% 0xfffd) < 3`)
/// - `0xffff`: heap `*ObjHeader`     /
/// - everything else: IEEE-754 f64 (any NaN in `0xfff8..0xffff` canonicalized to `float_null_bits`)
pub const Value = struct {
    raw: u64,

    pub const payload_bits = 48;
    pub const payload_mask: u64 = (@as(u64, 1) << payload_bits) - 1;
    pub const tag_shift = payload_bits;
    pub const tag_mask: u64 = 0xffff << tag_shift;

    const tag_base: u16 = 0xfff8;
    const tag_count: u16 = 8;
    const heap_tag_base: u16 = 0xfffd;
    const heap_tag_count: u16 = 3;

    pub const int_tag: u64 = @as(u64, 0xfff8) << tag_shift;
    pub const bool_tag: u64 = @as(u64, 0xfff9) << tag_shift;
    pub const imm_subtag_shift: u6 = 8;
    pub const imm_subtag_mask: u64 = 0xff << imm_subtag_shift;
    pub const imm_bool_subtag: u64 = 0 << imm_subtag_shift;
    pub const imm_char_subtag: u64 = 1 << imm_subtag_shift;
    pub const imm_nil_subtag: u64 = 2 << imm_subtag_shift;
    pub const sym_tag: u64 = @as(u64, 0xfffa) << tag_shift;
    pub const builtin_tag: u64 = @as(u64, 0xfffb) << tag_shift;
    pub const float32_tag: u64 = @as(u64, 0xfffc) << tag_shift;
    pub const closure_tag: u64 = @as(u64, 0xfffd) << tag_shift;
    pub const boxed_int_tag: u64 = @as(u64, 0xfffe) << tag_shift;
    pub const obj_tag: u64 = @as(u64, 0xffff) << tag_shift;

    pub const min_inline_int: i64 = -(@as(i64, 1) << (payload_bits - 1));
    pub const max_inline_int: i64 = (@as(i64, 1) << (payload_bits - 1)) - 1;

    pub inline fn fitsInlineInt(v: i64) bool {
        return v >= min_inline_int and v <= max_inline_int;
    }

    pub inline fn inlineInt(v: i64) Value {
        std.debug.assert(fitsInlineInt(v));
        return .{ .raw = int_tag | (@as(u64, @bitCast(v)) & payload_mask) };
    }

    pub inline fn fromBool(v: bool) Value {
        return .{ .raw = bool_tag | imm_bool_subtag | @as(u64, @intFromBool(v)) };
    }

    pub inline fn char(c: u8) Value {
        return .{ .raw = bool_tag | imm_char_subtag | @as(u64, c) };
    }

    pub inline fn nil() Value {
        return .{ .raw = bool_tag | imm_nil_subtag };
    }

    pub inline fn sym(id: u32) Value {
        return .{ .raw = sym_tag | @as(u64, id) };
    }

    pub inline fn builtin(id: BuiltinId) Value {
        return .{ .raw = builtin_tag | @as(u64, @backingInt(id)) };
    }

    pub inline fn float32(v: f32) Value {
        return .{ .raw = float32_tag | @as(u64, @as(u32, @bitCast(v))) };
    }

    pub inline fn float(v: f64) Value {
        const bits: u64 = @bitCast(v);
        return .{ .raw = if (isReservedTag(bits)) float_null_bits else bits };
    }

    pub inline fn boxedInt(ptr: *heap.BoxedInt) Value {
        const addr: u64 = @intFromPtr(ptr);
        std.debug.assert((addr & tag_mask) == 0);
        return .{ .raw = boxed_int_tag | addr };
    }

    pub inline fn obj(ptr: *heap.ObjHeader) Value {
        const addr: u64 = @intFromPtr(ptr);
        std.debug.assert((addr & tag_mask) == 0);
        return .{ .raw = obj_tag | addr };
    }

    pub inline fn closurePtr(ptr: *heap.ObjHeader) Value {
        const addr: u64 = @intFromPtr(ptr);
        std.debug.assert((addr & tag_mask) == 0);
        return .{ .raw = closure_tag | addr };
    }

    /// 1-compare hot-path check for retain/release: true iff `self` owns a heap pointer.
    pub inline fn isHeap(self: Value) bool {
        const hi: u16 = @intCast(self.raw >> tag_shift);
        return (hi -% heap_tag_base) < heap_tag_count;
    }

    pub inline fn isReservedTag(raw: u64) bool {
        const hi: u16 = @intCast(raw >> tag_shift);
        return (hi -% tag_base) < tag_count;
    }

    pub inline fn tag(self: Value) ValueTag {
        return switch (self.raw & tag_mask) {
            int_tag, boxed_int_tag => .int,
            bool_tag => switch (self.raw & imm_subtag_mask) {
                imm_bool_subtag => .bool,
                imm_char_subtag => .char,
                imm_nil_subtag => .nil,
                else => unreachable,
            },
            sym_tag => .sym,
            builtin_tag => .builtin,
            float32_tag => .float32,
            closure_tag => .closure,
            obj_tag => .obj,
            else => .float,
        };
    }

    pub inline fn isInt(self: Value) bool {
        const t = self.raw & tag_mask;
        return t == int_tag or t == boxed_int_tag;
    }

    pub inline fn isFloat(self: Value) bool {
        const t = self.raw & tag_mask;
        return t == float32_tag or !isReservedTag(self.raw);
    }

    pub inline fn isBool(self: Value) bool {
        return (self.raw & (tag_mask | imm_subtag_mask)) == (bool_tag | imm_bool_subtag);
    }

    pub inline fn isChar(self: Value) bool {
        return (self.raw & (tag_mask | imm_subtag_mask)) == (bool_tag | imm_char_subtag);
    }

    pub inline fn isNil(self: Value) bool {
        return self.raw == (bool_tag | imm_nil_subtag);
    }

    pub inline fn isSym(self: Value) bool {
        return (self.raw & tag_mask) == sym_tag;
    }

    pub inline fn isObj(self: Value) bool {
        return (self.raw & tag_mask) == obj_tag;
    }

    pub inline fn isInlineInt(self: Value) bool {
        return (self.raw & tag_mask) == int_tag;
    }

    pub inline fn asInlineInt(self: Value) i64 {
        return signExtend48(self.raw & payload_mask);
    }

    pub inline fn isFloat64(self: Value) bool {
        return !isReservedTag(self.raw);
    }

    pub inline fn asFloat64(self: Value) f64 {
        return @bitCast(self.raw);
    }

    pub inline fn isBoxedInt(self: Value) bool {
        return (self.raw & tag_mask) == boxed_int_tag;
    }

    pub inline fn asInt(self: Value) i64 {
        return switch (self.raw & tag_mask) {
            int_tag => signExtend48(self.raw & payload_mask),
            boxed_int_tag => self.asBoxedInt().value,
            else => unreachable,
        };
    }

    pub inline fn asBool(self: Value) bool {
        std.debug.assert(self.isBool());
        return (self.raw & 1) != 0;
    }

    pub inline fn asChar(self: Value) u8 {
        std.debug.assert(self.isChar());
        return @intCast(self.raw & 0xff);
    }

    pub inline fn asSym(self: Value) u32 {
        std.debug.assert((self.raw & tag_mask) == sym_tag);
        return @intCast(self.raw & 0xffff_ffff);
    }

    pub inline fn asBuiltin(self: Value) BuiltinId {
        std.debug.assert((self.raw & tag_mask) == builtin_tag);
        return @fromBackingInt(@as(u8, @intCast(self.raw & 0xff)));
    }

    pub inline fn asFloat32(self: Value) f32 {
        std.debug.assert((self.raw & tag_mask) == float32_tag);
        return @bitCast(@as(u32, @intCast(self.raw & 0xffff_ffff)));
    }

    pub inline fn asFloat(self: Value) f64 {
        return switch (self.raw & tag_mask) {
            float32_tag => @floatCast(self.asFloat32()),
            else => blk: {
                std.debug.assert(!isReservedTag(self.raw));
                break :blk @bitCast(self.raw);
            },
        };
    }

    pub inline fn asBoxedInt(self: Value) *heap.BoxedInt {
        std.debug.assert((self.raw & tag_mask) == boxed_int_tag);
        return @ptrFromInt(@as(usize, @intCast(self.raw & payload_mask)));
    }

    pub inline fn asObj(self: Value) *heap.ObjHeader {
        std.debug.assert((self.raw & tag_mask) == obj_tag);
        return @ptrFromInt(@as(usize, @intCast(self.raw & payload_mask)));
    }

    pub inline fn asHeapHeader(self: Value) *heap.ObjHeader {
        std.debug.assert(self.isHeap());
        return @ptrFromInt(@as(usize, @intCast(self.raw & payload_mask)));
    }

    inline fn signExtend48(payload: u64) i64 {
        const shift = 64 - payload_bits;
        return @as(i64, @bitCast(payload << shift)) >> shift;
    }
};

comptime {
    if (@sizeOf(Value) != 8) @compileError("Value must remain an 8-byte NaN-boxed word");
}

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
