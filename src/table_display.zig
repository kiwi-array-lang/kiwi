// Human-readable table previews. Canonical rendering stays in render.zig.
const std = @import("std");
const array = @import("array.zig");
const heap = @import("heap.zig");
const render = @import("render.zig");
const Value = @import("value.zig").Value;
const KError = @import("value.zig").KError;
const Vm = @import("vm.zig").Vm;
const Allocator = std.mem.Allocator;
const Buffer = std.ArrayListUnmanaged(u8);

pub const Size = struct { width: usize = 80, height: usize = 24 };

pub fn terminalSize() Size {
    if (comptime @import("builtin").link_libc) {
        var ws: std.c.winsize = undefined;
        if (std.c.ioctl(std.c.STDOUT_FILENO, std.c.T.IOCGWINSZ, &ws) == 0 and ws.col != 0 and ws.row != 0)
            return .{ .width = ws.col, .height = ws.row };
    }
    return .{};
}

const Cell = struct {
    text: []const u8,
    width: usize,
    fraction: usize = 0,
    clipped: bool = false,
};

const Column = struct {
    cells: []Cell,
    numeric: bool,
    width: usize,
    fraction: usize,
};

// Bound work even for a single very long string. Escape control bytes and
// count common combining and wide characters in terminal columns.
noinline fn label(a: Allocator, raw: []const u8, limit: usize) KError!Cell {
    @branchHint(.cold);
    var buf: Buffer = .empty;
    var width: usize = 0;
    var prefix_len: usize = 0;
    var prefix_width: usize = 0;
    var i: usize = 0;
    while (i < raw.len and width <= limit) {
        const c = raw[i];
        const n = std.unicode.utf8ByteSequenceLength(c) catch 1;
        const bytes = raw[i..][0..@min(n, raw.len - i)];
        const cp = if (bytes.len == n and (n > 1 or c < 128)) std.unicode.utf8Decode(bytes) catch 0 else 0;
        if (cp < 32 or (cp >= 127 and cp <= 159)) {
            const escaped: []const u8 = switch (c) {
                '\n' => "\\n",
                '\r' => "\\r",
                '\t' => "\\t",
                else => "?",
            };
            try render.putBytes(&buf, a, escaped);
            width += escaped.len;
        } else {
            try render.putBytes(&buf, a, bytes);
            width += @as(usize, switch (cp) {
                0x300...0x36f, 0x200d, 0xfe00...0xfe0f => 0,
                0x1100...0x115f, 0x2e80...0xa4cf, 0xac00...0xd7a3, 0xf900...0xfaff, 0xff01...0xff60, 0x1f300...0x1faff, 0x20000...0x3fffd => 2,
                else => 1,
            });
        }
        if (width + 3 <= limit) {
            prefix_len = buf.items.len;
            prefix_width = width;
        }
        i += bytes.len;
        if (i > limit * 8) break;
    }
    if (i < raw.len or width > limit) {
        buf.items.len = prefix_len;
        try render.putBytes(&buf, a, "...");
        return .{ .text = buf.items, .width = prefix_width + 3, .clipped = true };
    }
    return .{ .text = buf.items, .width = width };
}

noinline fn readCell(a: Allocator, vm: *Vm, hdr: *const heap.ObjHeader, row: usize, limit: usize) KError!Cell {
    @branchHint(.cold);
    if (hdr.kind == .string_array) {
        const strings: *const heap.StringArray = @fieldParentPtr("header", hdr);
        return label(a, strings.sliceAt(row), limit);
    }
    const v = try array.getAxis0Item(vm.heap, hdr, row);
    defer vm.heap.release(v);
    if (v.isSym()) return label(a, vm.symbols.nameOf(v.asSym()), limit);
    if (v.isChar()) return label(a, &.{v.asChar()}, limit);
    if (v.isObj()) {
        if (array.asArrayHeader(v)) |h| {
            if (array.contiguousSlice(.u8, h)) |bytes| return label(a, bytes, limit);
            if (h.dtype.isNumeric() and array.arrayLen(h) <= limit)
                return label(a, try render.formatValue(a, vm.heap, vm.symbols, v), limit);
        }
        return .{ .text = "...", .width = 3, .clipped = true };
    }
    const text = try render.formatValue(a, vm.heap, vm.symbols, v);
    const dot = std.mem.indexOfScalar(u8, text, '.') orelse text.len;
    return .{ .text = text, .width = text.len, .fraction = text.len - dot };
}

noinline fn repeat(out: *Buffer, a: Allocator, c: u8, count: usize) KError!void {
    @memset(try out.addManyAsSlice(a, count), c);
}

pub noinline fn format(allocator: Allocator, vm: *Vm, val: Value, size: Size) KError![]u8 {
    @branchHint(.cold);
    const t: *const heap.TableObj = @fieldParentPtr("header", val.asObj());
    const cols = array.contiguousSlice(.val, t.values.asObj()).?;
    const rows = if (cols.len == 0) 0 else array.axis0Len(cols[0].asObj());
    const width = std.math.clamp(size.width, 3, 1024);
    const height = std.math.clamp(size.height, 7, 200);
    // Reserve header, ruler, prompt and (when needed) gap and dimensions.
    const count = if (rows > height - 4) height - 5 else rows;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var visible: std.ArrayListUnmanaged(Column) = .empty;
    var remaining = width;
    var clipped = count < rows;
    for (cols, 0..) |col, j| {
        if (j != 0) {
            if (remaining < 3) break;
            remaining -= 2;
        }
        const key = try array.getElement(vm.heap, t.columns.asObj(), j);
        defer vm.heap.release(key);
        const cells = try a.alloc(Cell, count + 1);
        cells[0] = try label(a, vm.symbols.nameOf(key.asSym()), remaining);
        clipped = clipped or cells[0].clipped;
        var whole: usize = 0;
        var fraction: usize = 0;
        const h = col.asObj();
        for (cells[1..], 0..) |*cell, i| {
            const row = if (i < (count + 1) / 2) i else rows - count + i;
            cell.* = try readCell(a, vm, h, row, remaining);
            clipped = clipped or cell.clipped;
            whole = @max(whole, cell.width - cell.fraction);
            fraction = @max(fraction, cell.fraction);
        }
        const needed = @max(1, cells[0].width, whole + fraction);
        if (needed > remaining and j != 0) break;
        clipped = clipped or needed > remaining;
        const w = @min(needed, remaining);
        try visible.append(a, .{ .cells = cells, .numeric = h.dtype.isNumeric(), .width = w, .fraction = fraction });
        remaining -= w;
    }

    var out: Buffer = .empty;
    errdefer out.deinit(allocator);
    for (0..count + 2) |line| {
        if (line != 0) try render.putByte(&out, allocator, '\n');
        if (count < rows and line == 2 + (count + 1) / 2) try render.putBytes(&out, allocator, "...\n");
        for (visible.items, 0..) |col, j| {
            if (j != 0) try render.putBytes(&out, allocator, "  ");
            if (line == 1) {
                try repeat(&out, allocator, '-', col.width);
                continue;
            }
            const c = col.cells[line -| 1];
            const right = if (line != 0 and col.numeric) col.fraction - c.fraction else 0;
            if (c.width + right > col.width) {
                try render.putBytes(&out, allocator, "...");
                continue;
            }
            const left = if (col.numeric) col.width - c.width - right else 0;
            try repeat(&out, allocator, ' ', left);
            try render.putBytes(&out, allocator, c.text);
            try repeat(&out, allocator, ' ', col.width - c.width - left);
        }
        out.items.len = std.mem.trimEnd(u8, out.items, " ").len;
    }
    if (clipped or visible.items.len != cols.len) {
        try render.putByte(&out, allocator, '\n');
        try render.putDecimal(&out, allocator, @intCast(rows));
        try render.putBytes(&out, allocator, " rows × ");
        try render.putDecimal(&out, allocator, @intCast(cols.len));
        try render.putBytes(&out, allocator, " columns");
    }
    return out.toOwnedSlice(allocator);
}
