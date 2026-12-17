//! Minimal zero-dependency RFC-8259 JSON parser (arena-backed, zero-copy unescaped strings).
const std = @import("std");
const ast_mod = @import("ast.zig");

pub const Field = struct {
    key: []const u8,
    val: Value,
};

pub const Object = struct {
    fields: []const Field,

    pub noinline fn get(self: Object, key: []const u8) ?Value {
        for (self.fields) |f| {
            if (std.mem.eql(u8, f.key, key)) return f.val;
        }
        return null;
    }
};

pub const Value = union(enum) {
    null,
    bool: bool,
    integer: i64,
    float: f64,
    string: []const u8,
    array: []const Value,
    object: Object,
};

pub const ParseError = error{ Parse, OutOfMemory };

const Parser = struct {
    arena: std.mem.Allocator,
    src: []const u8,
    pos: usize = 0,

    fn skipWs(p: *Parser) void {
        while (p.pos < p.src.len) {
            switch (p.src[p.pos]) {
                ' ', '\t', '\r', '\n' => p.pos += 1,
                else => break,
            }
        }
    }

    fn parseHex4(p: *Parser) ParseError!u16 {
        if (p.pos + 4 > p.src.len) return error.Parse;
        const v = std.fmt.parseInt(u16, p.src[p.pos .. p.pos + 4], 16) catch return error.Parse;
        p.pos += 4;
        return v;
    }

    noinline fn parseString(p: *Parser) ParseError![]const u8 {
        if (p.pos >= p.src.len or p.src[p.pos] != '"') return error.Parse;
        p.pos += 1;
        const start = p.pos;
        var has_escape = false;
        while (p.pos < p.src.len) {
            const c = p.src[p.pos];
            if (c == '"') {
                const raw = p.src[start..p.pos];
                p.pos += 1;
                if (!has_escape) {
                    if (!std.unicode.utf8ValidateSlice(raw)) return error.Parse;
                    return raw;
                }
                break;
            }
            if (c < 0x20) return error.Parse;
            if (c == '\\') {
                has_escape = true;
                p.pos += 1;
                if (p.pos >= p.src.len) return error.Parse;
            }
            p.pos += 1;
        } else return error.Parse;

        // Second pass for escaped strings
        p.pos = start;
        var out: std.ArrayListUnmanaged(u8) = .empty;
        while (p.pos < p.src.len) {
            const c = p.src[p.pos];
            p.pos += 1;
            if (c == '"') {
                if (!std.unicode.utf8ValidateSlice(out.items)) return error.Parse;
                return out.items;
            }
            if (c != '\\') {
                try out.append(p.arena, c);
                continue;
            }
            const esc = p.src[p.pos];
            p.pos += 1;
            switch (esc) {
                '"', '\\', '/' => try out.append(p.arena, esc),
                'b' => try out.append(p.arena, 0x08),
                'f' => try out.append(p.arena, 0x0c),
                'n' => try out.append(p.arena, '\n'),
                'r' => try out.append(p.arena, '\r'),
                't' => try out.append(p.arena, '\t'),
                'u' => {
                    const hi = try p.parseHex4();
                    var cp: u21 = hi;
                    if (hi >= 0xD800 and hi <= 0xDBFF) {
                        if (p.pos + 2 > p.src.len or p.src[p.pos] != '\\' or p.src[p.pos + 1] != 'u') return error.Parse;
                        p.pos += 2;
                        const lo = try p.parseHex4();
                        if (lo < 0xDC00 or lo > 0xDFFF) return error.Parse;
                        cp = 0x10000 + ((@as(u21, hi - 0xD800) << 10) | @as(u21, lo - 0xDC00));
                    } else if (hi >= 0xDC00 and hi <= 0xDFFF) {
                        return error.Parse;
                    }
                    var ubuf: [4]u8 = undefined;
                    const ulen = std.unicode.utf8Encode(cp, &ubuf) catch return error.Parse;
                    try out.appendSlice(p.arena, ubuf[0..ulen]);
                },
                else => return error.Parse,
            }
        }
        return error.Parse;
    }

    noinline fn parseNumber(p: *Parser) ParseError!Value {
        const start = p.pos;
        if (p.pos < p.src.len and p.src[p.pos] == '-') p.pos += 1;
        if (p.pos >= p.src.len) return error.Parse;
        if (p.src[p.pos] == '0') {
            p.pos += 1;
            if (p.pos < p.src.len and std.ascii.isDigit(p.src[p.pos])) return error.Parse;
        } else if (std.ascii.isDigit(p.src[p.pos])) {
            while (p.pos < p.src.len and std.ascii.isDigit(p.src[p.pos])) p.pos += 1;
        } else return error.Parse;

        var is_float = false;
        if (p.pos < p.src.len and p.src[p.pos] == '.') {
            is_float = true;
            p.pos += 1;
            if (p.pos >= p.src.len or !std.ascii.isDigit(p.src[p.pos])) return error.Parse;
            while (p.pos < p.src.len and std.ascii.isDigit(p.src[p.pos])) p.pos += 1;
        }
        if (p.pos < p.src.len and (p.src[p.pos] == 'e' or p.src[p.pos] == 'E')) {
            is_float = true;
            p.pos += 1;
            if (p.pos < p.src.len and (p.src[p.pos] == '+' or p.src[p.pos] == '-')) p.pos += 1;
            if (p.pos >= p.src.len or !std.ascii.isDigit(p.src[p.pos])) return error.Parse;
            while (p.pos < p.src.len and std.ascii.isDigit(p.src[p.pos])) p.pos += 1;
        }
        const slice = p.src[start..p.pos];
        if (!is_float) {
            if (ast_mod.parseI64Dec(slice)) |iv| return .{ .integer = iv };
        }
        return .{ .float = ast_mod.parseF64(slice) orelse return error.Parse };
    }

    noinline fn parseValue(p: *Parser, depth: usize) ParseError!Value {
        if (depth > 256) return error.Parse;
        p.skipWs();
        if (p.pos >= p.src.len) return error.Parse;
        switch (p.src[p.pos]) {
            'n' => {
                if (!std.mem.startsWith(u8, p.src[p.pos..], "null")) return error.Parse;
                p.pos += 4;
                return .null;
            },
            't' => {
                if (!std.mem.startsWith(u8, p.src[p.pos..], "true")) return error.Parse;
                p.pos += 4;
                return .{ .bool = true };
            },
            'f' => {
                if (!std.mem.startsWith(u8, p.src[p.pos..], "false")) return error.Parse;
                p.pos += 5;
                return .{ .bool = false };
            },
            '"' => return .{ .string = try p.parseString() },
            '[' => {
                p.pos += 1;
                p.skipWs();
                if (p.pos < p.src.len and p.src[p.pos] == ']') {
                    p.pos += 1;
                    return .{ .array = &.{} };
                }
                var items: std.ArrayListUnmanaged(Value) = .empty;
                while (true) {
                    try items.append(p.arena, try p.parseValue(depth + 1));
                    p.skipWs();
                    if (p.pos >= p.src.len) return error.Parse;
                    if (p.src[p.pos] == ']') {
                        p.pos += 1;
                        return .{ .array = items.items };
                    }
                    if (p.src[p.pos] != ',') return error.Parse;
                    p.pos += 1;
                }
            },
            '{' => {
                p.pos += 1;
                p.skipWs();
                if (p.pos < p.src.len and p.src[p.pos] == '}') {
                    p.pos += 1;
                    return .{ .object = .{ .fields = &.{} } };
                }
                var fields: std.ArrayListUnmanaged(Field) = .empty;
                while (true) {
                    p.skipWs();
                    const key = try p.parseString();
                    p.skipWs();
                    if (p.pos >= p.src.len or p.src[p.pos] != ':') return error.Parse;
                    p.pos += 1;
                    const val = try p.parseValue(depth + 1);
                    for (fields.items) |*existing| {
                        if (std.mem.eql(u8, existing.key, key)) {
                            existing.val = val;
                            break;
                        }
                    } else {
                        try fields.append(p.arena, .{ .key = key, .val = val });
                    }
                    p.skipWs();
                    if (p.pos >= p.src.len) return error.Parse;
                    if (p.src[p.pos] == '}') {
                        p.pos += 1;
                        return .{ .object = .{ .fields = fields.items } };
                    }
                    if (p.src[p.pos] != ',') return error.Parse;
                    p.pos += 1;
                }
            },
            '-', '0'...'9' => return p.parseNumber(),
            else => return error.Parse,
        }
    }
};

pub noinline fn parseLeaky(arena: std.mem.Allocator, src: []const u8) ParseError!Value {
    var p = Parser{ .arena = arena, .src = src };
    const v = try p.parseValue(0);
    p.skipWs();
    if (p.pos != p.src.len) return error.Parse;
    return v;
}
