const std = @import("std");
const value_mod = @import("value.zig");
const KError = value_mod.KError;

pub const VerbKind = enum(u8) {
    colon, // :
    plus, // +
    minus, // -
    star, // *
    percent, // %
    amp, // &
    pipe, // |
    lt, // <
    gt, // >
    eq, // =
    tilde, // ~
    bang, // !
    comma, // ,
    caret, // ^
    hash, // #
    underscore, // _
    dollar, // $
    question, // ?
    at, // @
    dot, // .

    pub fn fromByte(b: u8) ?VerbKind {
        return switch (b) {
            ':' => .colon,
            '+' => .plus,
            '-' => .minus,
            '*' => .star,
            '%' => .percent,
            '&' => .amp,
            '|' => .pipe,
            '<' => .lt,
            '>' => .gt,
            '=' => .eq,
            '~' => .tilde,
            '!' => .bang,
            ',' => .comma,
            '^' => .caret,
            '#' => .hash,
            '_' => .underscore,
            '$' => .dollar,
            '?' => .question,
            '@' => .at,
            '.' => .dot,
            else => null,
        };
    }

    pub fn toBuiltinId(self: VerbKind) value_mod.BuiltinId {
        return switch (self) {
            .colon => .identity,
            .plus => .add,
            .minus => .sub,
            .star => .mul,
            .percent => .div,
            .amp => .minimum,
            .pipe => .maximum,
            .lt => .less,
            .gt => .more,
            .eq => .equal,
            .tilde => .not,
            .bang => .iota,
            .comma => .concat,
            .caret => .null_fill_without,
            .hash => .take,
            .underscore => .drop,
            .dollar => .cast,
            .question => .find,
            .at => .apply,
            .dot => .eval_string,
        };
    }
};

pub const TokenKind = enum(u8) {
    eof,
    newline,
    semicolon,
    lparen,
    rparen,
    lbracket,
    rbracket,
    lbrace,
    rbrace,
    int_lit,
    float_lit,
    bool_lit,
    bytes_lit,
    string_lit,
    sym_lit,
    ident,
    verb,
    double_colon, // ::
    trace,
    adverb_over, // /
    adverb_scan, // \
    adverb_each, // '
    adverb_each_right, // /:
    adverb_each_left, // \:
    adverb_each_prior, // ':

    pub fn isValueEnd(self: TokenKind) bool {
        return switch (self) {
            .int_lit, .float_lit, .bool_lit, .bytes_lit, .string_lit, .sym_lit, .ident, .rparen, .rbracket, .rbrace => true,
            else => false,
        };
    }

    pub fn isAdverb(self: TokenKind) bool {
        return switch (self) {
            .adverb_over, .adverb_scan, .adverb_each, .adverb_each_right, .adverb_each_left, .adverb_each_prior => true,
            else => false,
        };
    }
};

pub const Token = struct {
    kind: TokenKind,
    start: u32,
    len: u32,
    space_before: bool,

    pub inline fn slice(self: Token, src: []const u8) []const u8 {
        return src[self.start .. self.start + self.len];
    }

    pub inline fn verbKind(self: Token, src: []const u8) VerbKind {
        std.debug.assert(self.kind == .verb);
        return VerbKind.fromByte(src[self.start]).?;
    }
};

inline fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z');
}

inline fn isIdentCont(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}

inline fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

inline fn isHexDigit(c: u8) bool {
    return isDigit(c) or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

pub fn tokenize(allocator: std.mem.Allocator, src: []const u8) KError![]Token {
    return tokenizeLocated(allocator, src, null);
}

pub fn tokenizeLocated(allocator: std.mem.Allocator, src: []const u8, failure: ?*u32) KError![]Token {
    var tokens: std.ArrayListUnmanaged(Token) = .empty;
    errdefer tokens.deinit(allocator);

    var i: usize = 0;
    errdefer if (failure) |offset| {
        offset.* = @intCast(i);
    };
    const n = src.len;
    var at_line_start = true;
    var prev_kind: TokenKind = .eof;

    while (i < n) {
        var space_before = false;
        while (i < n and (src[i] == ' ' or src[i] == '\t' or src[i] == '\r')) {
            space_before = true;
            i += 1;
        }
        if (i >= n) break;

        const c = src[i];

        // Newline
        if (c == '\n') {
            try tokens.append(allocator, .{
                .kind = .newline,
                .start = @intCast(i),
                .len = 1,
                .space_before = space_before,
            });
            i += 1;
            at_line_start = true;
            prev_kind = .newline;
            continue;
        }

        // Line comment: `/` at line start or preceded by whitespace
        if (c == '/' and (at_line_start or space_before)) {
            while (i < n and src[i] != '\n') : (i += 1) {}
            continue;
        }

        // EOF comment: lone `\` at line start followed by newline/EOF
        if (c == '\\' and at_line_start and (i + 1 >= n or src[i + 1] == '\n' or src[i + 1] == '\r')) {
            break;
        }

        at_line_start = false;
        const tok_start = i;

        // String literal
        if (c == '"') {
            i += 1;
            var closed = false;
            while (i < n) {
                if (src[i] == '\\') {
                    if (i + 1 >= n) return error.Parse;
                    i += 2;
                    continue;
                }
                if (src[i] == '"') {
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if (!closed) return error.Parse;
            try tokens.append(allocator, .{
                .kind = .string_lit,
                .start = @intCast(tok_start),
                .len = @intCast(i - tok_start),
                .space_before = space_before,
            });
            prev_kind = .string_lit;
            continue;
        }

        // Symbol literal: ` or `foo or `foo.bar or `"quoted"
        if (c == '`') {
            i += 1;
            if (i < n and src[i] == '"') {
                i += 1;
                var closed = false;
                while (i < n) {
                    if (src[i] == '\\') {
                        if (i + 1 >= n) return error.Parse;
                        i += 2;
                        continue;
                    }
                    if (src[i] == '"') {
                        i += 1;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if (!closed) return error.Parse;
            } else {
                while (i < n and (isIdentCont(src[i]) or src[i] == '.')) : (i += 1) {}
            }
            try tokens.append(allocator, .{
                .kind = .sym_lit,
                .start = @intCast(tok_start),
                .len = @intCast(i - tok_start),
                .space_before = space_before,
            });
            prev_kind = .sym_lit;
            continue;
        }

        // Negative numeric literal: `-` immediately before digit (or `.digit`),
        // unless glued tightly (`!space_before`) to a value-ending token like `x-1` or `1-2`.
        const neg_num_start = c == '-' and !(prev_kind.isValueEnd() and !space_before) and
            ((i + 1 < n and isDigit(src[i + 1])) or (i + 2 < n and src[i + 1] == '.' and isDigit(src[i + 2])));

        // Numeric literal (int, float, bool, bytes, 0N/0n/0w/0W)
        const dot_float_start = c == '.' and i + 1 < n and isDigit(src[i + 1]) and !(prev_kind.isValueEnd() and !space_before);
        if (isDigit(c) or neg_num_start or dot_float_start) {
            const kind = try lexNumber(src, &i);
            try tokens.append(allocator, .{
                .kind = kind,
                .start = @intCast(tok_start),
                .len = @intCast(i - tok_start),
                .space_before = space_before,
            });
            prev_kind = kind;
            continue;
        }

        // Identifier (including dotted namespace paths like `a.b.c`)
        if (isIdentStart(c)) {
            i += 1;
            while (i < n) {
                if (isIdentCont(src[i])) {
                    i += 1;
                } else if (src[i] == '.' and i + 1 < n and isIdentStart(src[i + 1])) {
                    i += 2;
                } else {
                    break;
                }
            }
            try tokens.append(allocator, .{
                .kind = .ident,
                .start = @intCast(tok_start),
                .len = @intCast(i - tok_start),
                .space_before = space_before,
            });
            prev_kind = .ident;
            continue;
        }

        // Two-character tokens: `::`, `/:`, `\:`, `':`
        if (i + 1 < n and src[i + 1] == ':') {
            const two_kind: ?TokenKind = switch (c) {
                ':' => .double_colon,
                '/' => .adverb_each_right,
                '\\' => .adverb_each_left,
                '\'' => .adverb_each_prior,
                else => null,
            };
            if (two_kind) |k| {
                i += 2;
                try tokens.append(allocator, .{
                    .kind = k,
                    .start = @intCast(tok_start),
                    .len = 2,
                    .space_before = space_before,
                });
                prev_kind = k;
                continue;
            }
        }

        // Single-character delimiters, adverbs, verbs
        const one_kind: TokenKind = switch (c) {
            ';' => .semicolon,
            '(' => .lparen,
            ')' => .rparen,
            '[' => .lbracket,
            ']' => .rbracket,
            '{' => .lbrace,
            '}' => .rbrace,
            '/' => .adverb_over,
            // Attached backslash is scan. At an expression boundary it traces.
            '\\' => if (space_before or switch (prev_kind) {
                .eof, .newline, .semicolon, .lparen, .lbrace, .lbracket, .trace => true,
                else => false,
            }) .trace else .adverb_scan,
            '\'' => .adverb_each,
            else => if (VerbKind.fromByte(c) != null) .verb else return error.Parse,
        };
        i += 1;
        try tokens.append(allocator, .{
            .kind = one_kind,
            .start = @intCast(tok_start),
            .len = 1,
            .space_before = space_before,
        });
        prev_kind = one_kind;
    }

    try tokens.append(allocator, .{
        .kind = .eof,
        .start = @intCast(n),
        .len = 0,
        .space_before = false,
    });
    return tokens.toOwnedSlice(allocator);
}

fn lexNumber(src: []const u8, i_ptr: *usize) KError!TokenKind {
    var i = i_ptr.*;
    const n = src.len;
    const is_neg = src[i] == '-';
    if (is_neg) i += 1;

    // Hex bytes: `0x...` (unsigned only)
    if (!is_neg and i + 1 < n and src[i] == '0' and src[i + 1] == 'x') {
        i += 2;
        const hex_start = i;
        while (i < n and isHexDigit(src[i])) : (i += 1) {}
        if ((i - hex_start) % 2 != 0) return error.Parse;
        i_ptr.* = i;
        return .bytes_lit;
    }

    // Special K null/infinity tokens: `0N`, `0W`, `-0W`, `0n`, `0w`, `-0w`
    if (i + 1 < n and src[i] == '0') {
        const next = src[i + 1];
        const after_ok = (i + 2 >= n) or !isIdentCont(src[i + 2]);
        if (after_ok) {
            if (next == 'N' and !is_neg) {
                i_ptr.* = i + 2;
                return .int_lit;
            }
            if (next == 'W') {
                i_ptr.* = i + 2;
                return .int_lit;
            }
            if (next == 'n' and !is_neg) {
                i_ptr.* = i + 2;
                return .float_lit;
            }
            if (next == 'w') {
                i_ptr.* = i + 2;
                return .float_lit;
            }
        }
    }

    const digits_start = i;
    var all_binary = !is_neg;
    while (i < n and isDigit(src[i])) : (i += 1) {
        if (src[i] != '0' and src[i] != '1') all_binary = false;
    }

    // Boolean literal: `0b`, `1b`, `101b`, `101B`
    if (all_binary and i > digits_start and i < n and (src[i] == 'b' or src[i] == 'B') and (i + 1 >= n or !isIdentCont(src[i + 1]))) {
        i_ptr.* = i + 1;
        return .bool_lit;
    }

    var is_float = false;
    if (i < n and src[i] == '.') {
        is_float = true;
        i += 1;
        while (i < n and isDigit(src[i])) : (i += 1) {}
    }

    if (i < n and (src[i] == 'e' or src[i] == 'E')) {
        const next_is_exp = (i + 1 < n and isDigit(src[i + 1])) or
            (i + 2 < n and (src[i + 1] == '+' or src[i + 1] == '-') and isDigit(src[i + 2]));
        if (next_is_exp) {
            is_float = true;
            i += 1;
            if (i < n and (src[i] == '+' or src[i] == '-')) i += 1;
            while (i < n and isDigit(src[i])) : (i += 1) {}
        } else if (src[i] == 'e' and (i + 1 >= n or !isIdentCont(src[i + 1]))) {
            // Trailing f32 literal suffix: e.g. `0.001e`
            is_float = true;
            i += 1;
        }
    }
    if (i < n and src[i] == 'f' and (i + 1 >= n or !isIdentCont(src[i + 1]))) {
        // Trailing f64 literal suffix: e.g. `0.25f`
        is_float = true;
        i += 1;
    }

    i_ptr.* = i;
    return if (is_float) .float_lit else .int_lit;
}

pub const SyntaxToken = extern struct {
    kind: u32 = 0,
    start: u32 = 0,
    end: u32 = 0,
};

fn emitCommentInGap(src: []const u8, gap_start: usize, gap_end: usize, out_tokens: ?[*]SyntaxToken, out_cap: usize, total: *usize) void {
    var i = gap_start;
    while (i < gap_end) {
        if (src[i] == '/' and (i == 0 or src[i - 1] == ' ' or src[i - 1] == '\t' or src[i - 1] == '\n' or src[i - 1] == '\r')) {
            var end = i;
            while (end < gap_end and src[end] != '\n' and src[end] != '\r') : (end += 1) {}
            if (out_tokens) |dst| {
                if (total.* < out_cap) {
                    dst[total.*] = .{ .kind = 7, .start = @intCast(i), .end = @intCast(end) };
                }
            }
            total.* += 1;
            i = end;
        } else {
            i += 1;
        }
    }
}

/// Shared stateless syntax highlighter used by both `kiwi_bridge.zig` (`kiwi_tokenize`)
/// and `wasm_api.zig` (`kiwi_syntax_tokenize`).
/// Kind IDs: 1=number, 2=string, 3=symbol, 4=ident, 5=verb, 6=adverb, 7=comment, 8=punct, 9=lambda.
pub noinline fn syntaxTokenize(
    allocator: std.mem.Allocator,
    raw: []const u8,
    out_tokens: ?[*]SyntaxToken,
    out_capacity: usize,
) usize {
    if (raw.len == 0) return 0;
    const toks = tokenize(allocator, raw) catch return 0;
    defer allocator.free(toks);

    var total: usize = 0;
    var cursor: usize = 0;

    for (toks) |t| {
        const t_start: usize = t.start;
        const t_end: usize = t_start + t.len;
        if (t_start > cursor) {
            emitCommentInGap(raw, cursor, @min(t_start, raw.len), out_tokens, out_capacity, &total);
        }
        if (t.kind != .eof and t.kind != .newline) {
            const kind: u32 = switch (t.kind) {
                .int_lit, .float_lit, .bool_lit, .bytes_lit => 1,
                .string_lit => 2,
                .sym_lit => 3,
                .ident => 4,
                .verb, .double_colon, .trace => 5,
                .adverb_over, .adverb_scan, .adverb_each, .adverb_each_right, .adverb_each_left, .adverb_each_prior => 6,
                .lbrace, .rbrace => 9,
                .lparen, .rparen, .lbracket, .rbracket, .semicolon => 8,
                else => 0,
            };
            if (out_tokens) |dst| {
                if (total < out_capacity) {
                    dst[total] = .{ .kind = kind, .start = @intCast(t_start), .end = @intCast(t_end) };
                }
            }
            total += 1;
        }
        if (t_end > cursor) cursor = @min(t_end, raw.len);
    }
    if (cursor < raw.len) {
        emitCommentInGap(raw, cursor, raw.len, out_tokens, out_capacity, &total);
    }
    return total;
}

test "lexer handles spaced minus, vectors, bools, bytes, symbols, adverbs, and comments" {
    const allocator = std.testing.allocator;

    // `-1 2` -> int(-1), int(2)
    {
        const toks = try tokenize(allocator, "-1 2");
        defer allocator.free(toks);
        try std.testing.expectEqual(@as(usize, 3), toks.len);
        try std.testing.expectEqual(TokenKind.int_lit, toks[0].kind);
        try std.testing.expectEqualStrings("-1", toks[0].slice("-1 2"));
        try std.testing.expectEqual(TokenKind.int_lit, toks[1].kind);
        try std.testing.expectEqualStrings("2", toks[1].slice("-1 2"));
    }

    // `- 1 -2` -> verb(-), int(1), int(-2)
    {
        const src = "- 1 -2";
        const toks = try tokenize(allocator, src);
        defer allocator.free(toks);
        try std.testing.expectEqual(@as(usize, 4), toks.len);
        try std.testing.expectEqual(TokenKind.verb, toks[0].kind);
        try std.testing.expectEqual(TokenKind.int_lit, toks[1].kind);
        try std.testing.expectEqual(TokenKind.int_lit, toks[2].kind);
        try std.testing.expectEqualStrings("-2", toks[2].slice(src));
    }

    // `1-2` -> int(1), verb(-), int(2)
    {
        const toks = try tokenize(allocator, "1-2");
        defer allocator.free(toks);
        try std.testing.expectEqual(@as(usize, 4), toks.len);
        try std.testing.expectEqual(TokenKind.int_lit, toks[0].kind);
        try std.testing.expectEqual(TokenKind.verb, toks[1].kind);
        try std.testing.expectEqual(TokenKind.int_lit, toks[2].kind);
    }

    // Comments, adverbs, bools, bytes, symbols, special floats
    {
        const src = "+/101b / trailing comment\n0xff `a`b -0w 1.23e-4 +':";
        const toks = try tokenize(allocator, src);
        defer allocator.free(toks);
        const expected = [_]TokenKind{
            .verb,
            .adverb_over,
            .bool_lit,
            .newline,
            .bytes_lit,
            .sym_lit,
            .sym_lit,
            .float_lit,
            .float_lit,
            .verb,
            .adverb_each_prior,
            .eof,
        };
        try std.testing.expectEqual(expected.len, toks.len);
        for (expected, toks) |e, got| try std.testing.expectEqual(e, got.kind);
    }
}
