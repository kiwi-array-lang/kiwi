const std = @import("std");
const lexer = @import("../lexer.zig");
const TokenKind = lexer.TokenKind;
const tokenize = lexer.tokenize;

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
