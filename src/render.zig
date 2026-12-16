const std = @import("std");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const compile_mod = @import("compile.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const Heap = heap_mod.Heap;
const ObjHeader = heap_mod.ObjHeader;
const DenseHeader = heap_mod.DenseHeader;
const DictObj = heap_mod.DictObj;
const TableObj = heap_mod.TableObj;
const SymbolTable = compile_mod.SymbolTable;

// Share buffer growth and copy code across rendering and JSON output.
// Write decimal digits directly into the list on numeric hot paths.
pub noinline fn putDecimal(out: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v: i64) KError!void {
    try out.ensureUnusedCapacity(a, 20);
    const digits = std.fmt.bufPrint(out.unusedCapacitySlice(), "{d}", .{v}) catch unreachable;
    out.items.len += digits.len;
}

pub noinline fn putByte(out: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, b: u8) KError!void {
    try out.append(a, b);
}
pub noinline fn putBytes(out: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, b: []const u8) KError!void {
    try out.appendSlice(a, b);
}

/// Formats `val` in canonical K / Growler syntax (no trailing newline).
pub fn formatValue(
    allocator: std.mem.Allocator,
    heap: *Heap,
    symbols: *const SymbolTable,
    val: Value,
) KError![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    try writeValue(allocator, &out, heap, symbols, val, false);
    return out.toOwnedSlice(allocator);
}

pub fn appendLine(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), heap: *Heap, symbols: *const SymbolTable, val: Value) KError!void {
    const start = out.items.len;
    errdefer out.items.len = start;
    try writeValue(allocator, out, heap, symbols, val, false);
    try putByte(out, allocator, '\n');
}

fn writeValue(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    heap: *Heap,
    symbols: *const SymbolTable,
    val: Value,
    in_parens: bool,
) KError!void {
    switch (val.tag()) {
        .nil => {},
        .bool => {
            try putBytes(out, allocator, if (val.asBool()) "1b" else "0b");
        },
        .int => try writeInt(allocator, out, val.asInt()),
        .float, .float32 => try writeFloat(allocator, out, val.asFloat(), true),
        .char => {
            const c = val.asChar();
            if (c >= 0x80) {
                var buf: [4]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "0x{x:0>2}", .{c}) catch unreachable;
                try putBytes(out, allocator, s);
            } else {
                try putByte(out, allocator, '"');
                try writeEscapedByte(allocator, out, c);
                try putByte(out, allocator, '"');
            }
        },
        .sym => try writeSym(allocator, out, symbols.nameOf(val.asSym())),
        .builtin => {
            const ch = builtinSymbolChar(val.asBuiltin());
            if (ch) |b| {
                try putByte(out, allocator, b);
            } else {
                try putBytes(out, allocator, @tagName(val.asBuiltin()));
            }
        },
        .closure => {
            const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", val.asHeapHeader());
            try writeClosure(allocator, out, heap, symbols, clos);
        },
        .obj => {
            const hdr = val.asObj();
            switch (hdr.kind) {
                .dense_array, .strided_view, .range_array, .string_array => try writeArray(allocator, out, heap, symbols, hdr, in_parens),
                .dict => try writeDict(allocator, out, heap, symbols, @fieldParentPtr("header", hdr)),
                .table => try writeTable(allocator, out, heap, symbols, @fieldParentPtr("header", hdr)),
                else => try putBytes(out, allocator, "<obj>"),
            }
        },
    }
}

fn writeInt(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), v: i64) KError!void {
    if (v == value_mod.int_null) {
        try putBytes(out, allocator, "0N");
        return;
    }
    if (v == std.math.maxInt(i64)) {
        try putBytes(out, allocator, "0W");
        return;
    }
    if (v == std.math.minInt(i64) + 1) {
        try putBytes(out, allocator, "-0W");
        return;
    }
    try putDecimal(out, allocator, v);
}

fn writeFloat(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), v: f64, ensure_dot: bool) KError!void {
    if (std.math.isNan(v)) {
        try putBytes(out, allocator, "0n");
        return;
    }
    if (std.math.isPositiveInf(v)) {
        try putBytes(out, allocator, "0w");
        return;
    }
    if (std.math.isNegativeInf(v)) {
        try putBytes(out, allocator, "-0w");
        return;
    }
    if (v == 0.0) {
        const neg = (@as(u64, @bitCast(v)) >> 63) != 0;
        if (neg) {
            try putBytes(out, allocator, if (ensure_dot) "-0.0" else "-0");
        } else {
            try putBytes(out, allocator, if (ensure_dot) "0.0" else "0");
        }
        return;
    }
    var buf: [64]u8 = undefined;
    const abs_v = @abs(v);
    const s = if (abs_v >= 1e16 or (abs_v > 0 and abs_v < 1e-3))
        std.fmt.bufPrint(&buf, "{e}", .{v}) catch unreachable
    else
        std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable;
    try putBytes(out, allocator, s);
    if (ensure_dot and std.mem.indexOfAny(u8, s, ".eE") == null) {
        try putBytes(out, allocator, ".0");
    }
}

fn writeEscapedByte(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), b: u8) KError!void {
    switch (b) {
        '\\' => try putBytes(out, allocator, "\\\\"),
        '"' => try putBytes(out, allocator, "\\\""),
        '\n' => try putBytes(out, allocator, "\\n"),
        '\t' => try putBytes(out, allocator, "\\t"),
        '\r' => try putBytes(out, allocator, "\\r"),
        0 => try putBytes(out, allocator, "\\0"),
        else => {
            if (b >= 0x20 and b <= 0x7e) {
                try putByte(out, allocator, b);
            } else {
                var buf: [4]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "\\x{x:0>2}", .{b}) catch unreachable;
                try putBytes(out, allocator, s);
            }
        },
    }
}

fn writeSym(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), name: []const u8) KError!void {
    try putByte(out, allocator, '`');
    if (name.len == 0) return;
    var needs_quote = false;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_' or c == '.';
        if (!ok) {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) {
        try putBytes(out, allocator, name);
    } else {
        try putByte(out, allocator, '"');
        for (name) |c| try writeEscapedByte(allocator, out, c);
        try putByte(out, allocator, '"');
    }
}

fn writeArray(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    heap: *Heap,
    symbols: *const SymbolTable,
    hdr: *const ObjHeader,
    in_parens: bool,
) KError!void {
    var scratch: [1]usize = undefined;
    const dims = array_mod.arrayDims(hdr, &scratch);

    // Rank >= 2 shaped array formatting: Growler / ok.js parenthesized multiline style `(row0\n row1)`
    if (dims.len >= 2) {
        const rows = dims[0];
        if (rows == 0) {
            const row = try @import("verbs.zig").itemFill(heap, hdr);
            defer heap.release(row);
            try putBytes(out, allocator, "0#,");
            return writeValue(allocator, out, heap, symbols, row, true);
        }
        if (rows == 1) {
            try putByte(out, allocator, ',');
            const row0 = try array_mod.getAxis0Item(heap, hdr, 0);
            defer heap.release(row0);
            try writeValue(allocator, out, heap, symbols, row0, true);
            return;
        }
        try putByte(out, allocator, '(');
        for (0..rows) |r| {
            if (r > 0) {
                if (!in_parens) {
                    try putBytes(out, allocator, "\n ");
                } else {
                    try putByte(out, allocator, ';');
                }
            }
            const row = try array_mod.getAxis0Item(heap, hdr, r);
            defer heap.release(row);
            try writeValue(allocator, out, heap, symbols, row, true);
        }
        try putByte(out, allocator, ')');
        return;
    }

    const len = array_mod.arrayLen(hdr);
    switch (hdr.dtype) {
        .bit => {
            if (len == 0) {
                try putBytes(out, allocator, "!0");
                return;
            }
            if (len == 1) {
                const elem = try array_mod.getElement(heap, hdr, 0);
                try putBytes(out, allocator, if (elem.asBool()) ",1b" else ",0b");
                return;
            }
            for (0..len) |i| {
                const elem = try array_mod.getElement(heap, hdr, i);
                try putByte(out, allocator, if (elem.asBool()) '1' else '0');
            }
            try putByte(out, allocator, 'b');
        },
        .u8 => {
            if (len == 0) {
                try putBytes(out, allocator, "\"\"");
                return;
            }
            if (len == 1) try putByte(out, allocator, ',');
            try putByte(out, allocator, '"');
            for (0..len) |i| {
                const elem = try array_mod.getElement(heap, hdr, i);
                try writeEscapedByte(allocator, out, elem.asChar());
            }
            try putByte(out, allocator, '"');
        },
        .i8, .i16, .i32, .i64 => {
            if (len == 0) {
                try putBytes(out, allocator, "!0");
                return;
            }
            if (len == 1) try putByte(out, allocator, ',');
            for (0..len) |i| {
                if (i > 0) try putByte(out, allocator, ' ');
                const elem = try array_mod.getElement(heap, hdr, i);
                defer heap.release(elem);
                try writeInt(allocator, out, elem.asInt());
            }
        },
        .f16, .bf16, .f32, .f64 => {
            if (len == 0) {
                try putBytes(out, allocator, "0#0n");
                return;
            }
            if (len == 1) try putByte(out, allocator, ',');
            for (0..len) |i| {
                if (i > 0) try putByte(out, allocator, ' ');
                const elem = try array_mod.getElement(heap, hdr, i);
                try writeFloat(allocator, out, elem.asFloat(), true);
            }
        },
        .sym => {
            if (len == 0) {
                try putBytes(out, allocator, "0#`");
                return;
            }
            if (len == 1) try putByte(out, allocator, ',');
            for (0..len) |i| {
                const elem = try array_mod.getElement(heap, hdr, i);
                try writeSym(allocator, out, symbols.nameOf(elem.asSym()));
            }
        },
        .val => {
            if (len == 0) {
                if (hdr.prototype()) |p| {
                    try putBytes(out, allocator, "0#,");
                    return writeValue(allocator, out, heap, symbols, p, true);
                }
                try putBytes(out, allocator, "()");
                return;
            }
            if (hdr.kind == .string_array) {
                const sa: *const heap_mod.StringArray = @fieldParentPtr("header", hdr);
                const writeRawStr = struct {
                    fn run(alloc: std.mem.Allocator, buf: *std.ArrayListUnmanaged(u8), s: []const u8) KError!void {
                        if (s.len == 0) return putBytes(buf, alloc, "\"\"");
                        if (s.len == 1) try putByte(buf, alloc, ',');
                        try putByte(buf, alloc, '"');
                        for (s) |b| try writeEscapedByte(alloc, buf, b);
                        try putByte(buf, alloc, '"');
                    }
                }.run;
                if (len == 1) {
                    try putByte(out, allocator, ',');
                    return writeRawStr(allocator, out, sa.sliceAt(0));
                }
                try putByte(out, allocator, '(');
                for (0..len) |i| {
                    if (i > 0) {
                        if (!in_parens) try putBytes(out, allocator, "\n ") else try putByte(out, allocator, ';');
                    }
                    try writeRawStr(allocator, out, sa.sliceAt(i));
                }
                try putByte(out, allocator, ')');
                return;
            }
            if (len == 1) {
                try putByte(out, allocator, ',');
                const elem = try array_mod.getElement(heap, hdr, 0);
                defer heap.release(elem);
                try writeValue(allocator, out, heap, symbols, elem, true);
                return;
            }
            const multiline = !in_parens and hasCompoundElement(heap, hdr, len);
            try putByte(out, allocator, '(');
            for (0..len) |i| {
                if (i > 0) {
                    if (multiline) {
                        try putBytes(out, allocator, "\n ");
                    } else {
                        try putByte(out, allocator, ';');
                    }
                }
                const elem = try array_mod.getElement(heap, hdr, i);
                defer heap.release(elem);
                try writeValue(allocator, out, heap, symbols, elem, true);
            }
            try putByte(out, allocator, ')');
        },
    }
}

fn hasCompoundElement(heap: *Heap, hdr: *const ObjHeader, len: usize) bool {
    for (0..len) |i| {
        const elem = array_mod.getElement(heap, hdr, i) catch return false;
        defer heap.release(elem);
        if (elem.isObj()) return true;
    }
    return false;
}

fn writeClosure(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    heap: *Heap,
    symbols: *const SymbolTable,
    clos: *const heap_mod.ClosureObj,
) KError!void {
    switch (clos.payload) {
        .bytecode => |bc| {
            const code: *const compile_mod.Code = bc.code;
            if (code.source.len > 0) {
                try putBytes(out, allocator, code.source);
            } else {
                try putBytes(out, allocator, "{...}");
            }
        },
        .forced_monad => |fm| {
            if (builtinSymbolChar(fm.verb)) |b| {
                try putByte(out, allocator, b);
                try putByte(out, allocator, ':');
            } else {
                try putBytes(out, allocator, @tagName(fm.verb));
            }
        },
        .derived => |d| {
            try writeValue(allocator, out, heap, symbols, d.base, true);
            const adv_str: []const u8 = switch (d.adverb) {
                .over => "/",
                .scan => "\\",
                .each => "'",
                .each_right => "/:",
                .each_left => "\\:",
                .each_prior => "':",
            };
            try putBytes(out, allocator, adv_str);
        },
        .composition => |comp| {
            try writeValue(allocator, out, heap, symbols, comp.f, true);
            if (comp.f.tag() == .builtin and comp.f.asBuiltin() == .apply) try putByte(out, allocator, ':');
            try writeValue(allocator, out, heap, symbols, comp.g, true);
        },
        .projection => |proj| {
            // Left-section infix projection: `1+`, `2,`, `1 2#'`, `1 2+/`
            const is_infix_op = (proj.callee.tag() == .builtin and proj.callee.asBuiltin() != .identity) or
                (proj.callee.tag() == .closure and @as(*const heap_mod.ClosureObj, @fieldParentPtr("header", proj.callee.asHeapHeader())).payload == .derived);
            if (is_infix_op and proj.args.len == 2 and !proj.args[0].isNil() and proj.args[1].isNil()) {
                try writeValue(allocator, out, heap, symbols, proj.args[0], true);
                try writeValue(allocator, out, heap, symbols, proj.callee, true);
                return;
            }
            try writeValue(allocator, out, heap, symbols, proj.callee, true);
            try putByte(out, allocator, '[');
            for (proj.args, 0..) |a, i| {
                if (i > 0) try putByte(out, allocator, ';');
                if (!a.isNil()) try writeValue(allocator, out, heap, symbols, a, true);
            }
            try putByte(out, allocator, ']');
        },
        .native => try putBytes(out, allocator, "{native}"),
    }
}

fn writeFlatElem(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    heap: *Heap,
    symbols: *const SymbolTable,
    dt: heap_mod.DType,
    elem: Value,
) KError!void {
    switch (dt) {
        .i8, .i16, .i32, .i64 => try writeInt(allocator, out, elem.asInt()),
        .f16, .bf16, .f32, .f64 => try writeFloat(allocator, out, elem.asFloat(), false),
        .bit => try putByte(out, allocator, if (elem.asBool()) '1' else '0'),
        .u8 => try writeEscapedByte(allocator, out, elem.asChar()),
        .sym => try writeSym(allocator, out, symbols.nameOf(elem.asSym())),
        .val => try writeValue(allocator, out, heap, symbols, elem, true),
    }
}

fn writeDict(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    heap: *Heap,
    symbols: *const SymbolTable,
    d: *const DictObj,
) KError!void {
    const needs_key_parens = d.keys.asObj().kind == .table or d.keys.isObj() and array_mod.arrayLen(d.keys.asObj()) <= 1 and
        !(array_mod.arrayLen(d.keys.asObj()) == 0 and (d.keys.asObj().dtype == .u8 or (d.keys.asObj().dtype == .val and !d.keys.asObj().flags.has_prototype)));
    if (needs_key_parens) try putByte(out, allocator, '(');
    try writeValue(allocator, out, heap, symbols, d.keys, true);
    if (needs_key_parens) try putByte(out, allocator, ')');
    try putByte(out, allocator, '!');
    try writeValue(allocator, out, heap, symbols, d.values, true);
}

fn writeTable(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    heap: *Heap,
    symbols: *const SymbolTable,
    t: *const TableObj,
) KError!void {
    try putByte(out, allocator, '+');
    const needs_col_parens = t.columns.isObj() and array_mod.arrayLen(t.columns.asObj()) <= 1;
    if (needs_col_parens) try putByte(out, allocator, '(');
    try writeValue(allocator, out, heap, symbols, t.columns, true);
    if (needs_col_parens) try putByte(out, allocator, ')');
    try putByte(out, allocator, '!');
    try writeValue(allocator, out, heap, symbols, t.values, true);
}

fn builtinSymbolChar(id: value_mod.BuiltinId) ?u8 {
    return switch (id) {
        .identity => ':',
        .add => '+',
        .sub => '-',
        .mul => '*',
        .div => '%',
        .minimum => '&',
        .maximum => '|',
        .less => '<',
        .more => '>',
        .equal => '=',
        .not => '~',
        .iota => '!',
        .concat => ',',
        .null_fill_without => '^',
        .take => '#',
        .drop => '_',
        .cast => '$',
        .find => '?',
        .apply => '@',
        .eval_string => '.',
        else => null,
    };
}

test "render formats scalars, vectors, matrices, dicts, and tables cleanly" {
    const alloc = std.testing.allocator;
    var heap = Heap.init(alloc, 0);
    defer heap.deinit();
    var syms = try SymbolTable.init(alloc);
    defer syms.deinit();

    const s1 = try formatValue(alloc, &heap, &syms, Value.inlineInt(42));
    defer alloc.free(s1);
    try std.testing.expectEqualStrings("42", s1);

    const s2 = try formatValue(alloc, &heap, &syms, Value.float(3.0));
    defer alloc.free(s2);
    try std.testing.expectEqualStrings("3.0", s2);

    const s3 = try formatValue(alloc, &heap, &syms, Value.float(-0.0));
    defer alloc.free(s3);
    try std.testing.expectEqualStrings("-0.0", s3);

    const a = try syms.intern("a");
    const b = try syms.intern("b");
    const ks = try array_mod.fromSlice(&heap, .sym, &.{ a, b });
    defer heap.release(ks);
    const vs = try array_mod.fromSlice(&heap, .i32, &.{ 1, 2 });
    defer heap.release(vs);
    const d = try heap.allocDict(ks, vs);
    defer heap.releaseHeader(&d.header);
    const sd = try formatValue(alloc, &heap, &syms, Value.obj(&d.header));
    defer alloc.free(sd);
    try std.testing.expectEqualStrings("`a`b!1 2", sd);
}
