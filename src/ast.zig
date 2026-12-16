const std = @import("std");
const lexer = @import("lexer.zig");
const heap_mod = @import("heap.zig");
const value_mod = @import("value.zig");

const Token = lexer.Token;
const TokenKind = lexer.TokenKind;
const VerbKind = lexer.VerbKind;
const AdverbKind = heap_mod.AdverbKind;
const KError = value_mod.KError;

// Direct embedders get locations unless the executable opts out.
pub const locations = if (@hasDecl(@import("root"), "kiwi_locations")) @import("root").kiwi_locations else true;
const Position = if (locations) u32 else void;

/// One-based source coordinates. Columns count UTF-8 bytes.
pub const Location = struct {
    source_id: u32 = 0,
    line: u32 = 1,
    column: u32 = 1,

    pub fn advance(origin: Location, prefix: []const u8) Location {
        const last = std.mem.lastIndexOfScalar(u8, prefix, '\n') orelse return .{ .source_id = origin.source_id, .line = origin.line, .column = origin.column + @as(u32, @intCast(prefix.len)) };
        return .{ .source_id = origin.source_id, .line = origin.line + @as(u32, @intCast(std.mem.countScalar(u8, prefix, '\n'))), .column = @intCast(prefix.len - last) };
    }
};

pub const NodeIdx = u32;
pub const invalid_node: NodeIdx = std.math.maxInt(u32);
pub const max_parse_depth: u32 = 128;

pub const Node = union(enum) {
    nil_lit,
    empty_list,
    int_lit: i64,
    float_lit: f64,
    float32_lit: f32,
    bool_lit: bool,
    char_lit: u8,
    bool_vec_lit: Token, // slice like "101b"
    bytes_lit: Token, // slice like "0x0203"
    string_lit: Token, // raw quoted slice including quotes
    sym_lit: Token, // raw slice starting with '`'
    num_vec_lit: struct {
        tok_start: u32,
        tok_count: u32,
        is_float: bool,
    },
    sym_vec_lit: struct {
        tok_start: u32,
        tok_count: u32,
    },
    ident: Token,
    verb: struct {
        start: Position,
        kind: VerbKind,
        forced_monad: bool,
    },
    adverb_mod: struct {
        base: NodeIdx,
        adverb: AdverbKind,
    },
    trace: struct { start: Position, rhs: NodeIdx },
    monad: struct {
        start: Position,
        verb: VerbKind,
        rhs: NodeIdx,
    },
    dyad: struct {
        start: Position,
        verb: VerbKind,
        lhs: NodeIdx,
        rhs: NodeIdx,
    },
    left_proj: struct {
        lhs: NodeIdx,
        op: NodeIdx,
    },
    compose: struct {
        f: NodeIdx,
        g: NodeIdx,
    },
    apply: struct {
        callee: NodeIdx,
        args_start: u32,
        args_len: u32,
    },
    list: struct {
        items_start: u32,
        items_len: u32,
    },
    seq: struct {
        items_start: u32,
        items_len: u32,
    },
    cond: struct {
        /// Alternating cond, then, [cond, then, ...], [else]
        branches_start: u32,
        branches_len: u32,
    },
    assign: struct {
        name: Token,
        rhs: NodeIdx,
        is_global: bool,
        compound_verb: ?VerbKind,
    },
    index_assign: struct {
        name: Token,
        args_start: u32,
        args_len: u32,
        rhs: NodeIdx,
        is_global: bool = false,
        compound_verb: ?VerbKind,
    },
    lambda: struct {
        /// Token indices of explicit parameter names (empty if implicit)
        params_start: u32,
        params_len: u32,
        explicit_params: bool,
        implicit_arity: u8,
        body: NodeIdx,
        origin: if (locations) Location else void,
        src_start: u32,
        src_end: u32,
    },
};

pub const Ast = struct {
    src: []const u8,
    tokens: []const Token,
    nodes: std.ArrayListUnmanaged(Node) = .empty,
    /// Flat pool of NodeIdx or Token indices referenced by spans in `Node`.
    extra: std.ArrayListUnmanaged(u32) = .empty,
    root: NodeIdx = invalid_node,

    pub fn deinit(self: *Ast, allocator: std.mem.Allocator) void {
        self.nodes.deinit(allocator);
        self.extra.deinit(allocator);
        allocator.free(self.tokens);
    }

    pub fn offset(self: *const Ast, id: NodeIdx) ?u32 {
        if (!locations) return null;
        var idx = id;
        while (true) switch (self.nodes.items[idx]) {
            .ident => |n| return n.start,
            .verb => |n| return n.start,
            .dyad => |n| return n.start,
            .monad => |n| return n.start,
            .trace => |n| return n.start,
            .assign => |n| return n.name.start,
            .index_assign => |n| return n.name.start,
            .lambda => |n| return n.src_start,
            .apply => |n| idx = n.callee,
            .adverb_mod => |n| idx = n.base,
            .left_proj => |n| idx = n.op,
            .compose => |n| idx = n.f,
            else => return null,
        };
    }

    pub fn extraSlice(self: *const Ast, start: u32, len: u32) []const u32 {
        return self.extra.items[start .. start + len];
    }
};

pub fn parse(allocator: std.mem.Allocator, src: []const u8) KError!Ast {
    return parseLocated(allocator, src, null, 0);
}

pub fn parseLocated(allocator: std.mem.Allocator, src: []const u8, failure: ?*u32, source_id: u32) KError!Ast {
    const tokens = try lexer.tokenizeLocated(allocator, src, failure);
    var ast = Ast{
        .src = src,
        .tokens = tokens,
    };
    errdefer ast.deinit(allocator);

    var p = Parser{
        .allocator = allocator,
        .ast = &ast,
        .origin = if (locations) .{ .source_id = source_id } else {},
        .pos = 0,
        .depth = 0,
    };

    errdefer if (failure) |offset| {
        offset.* = p.cur().start;
    };
    ast.root = try p.parseSeq(.eof);
    if (p.cur().kind != .eof) return error.Parse;
    return ast;
}

pub fn tokenToAdverb(kind: TokenKind) ?AdverbKind {
    return switch (kind) {
        .adverb_over => .over,
        .adverb_scan => .scan,
        .adverb_each => .each,
        .adverb_each_right => .each_right,
        .adverb_each_left => .each_left,
        .adverb_each_prior => .each_prior,
        else => null,
    };
}

pub fn parseIntToken(slice: []const u8) KError!i64 {
    if (std.mem.eql(u8, slice, "0N")) return value_mod.int_null;
    if (std.mem.eql(u8, slice, "0W")) return std.math.maxInt(i64);
    if (std.mem.eql(u8, slice, "-0W")) return std.math.minInt(i64) + 1;
    return std.fmt.parseInt(i64, slice, 10) catch return error.Parse;
}

pub fn parseFloatToken(slice: []const u8) KError!f64 {
    if (std.mem.eql(u8, slice, "0n")) return value_mod.floatNull();
    if (std.mem.eql(u8, slice, "0w")) return std.math.inf(f64);
    if (std.mem.eql(u8, slice, "-0w")) return -std.math.inf(f64);
    if (std.mem.eql(u8, slice, "0N")) return value_mod.floatNull();
    if (std.mem.eql(u8, slice, "0W")) return std.math.inf(f64);
    if (std.mem.eql(u8, slice, "-0W")) return -std.math.inf(f64);
    const body = if (slice.len > 1 and (slice[slice.len - 1] == 'f' or slice[slice.len - 1] == 'e'))
        slice[0 .. slice.len - 1]
    else
        slice;
    return std.fmt.parseFloat(f64, body) catch return error.Parse;
}

pub fn unescapeString(allocator: std.mem.Allocator, raw_quoted: []const u8) KError![]u8 {
    if (raw_quoted.len < 2 or raw_quoted[0] != '"' or raw_quoted[raw_quoted.len - 1] != '"') {
        return error.Parse;
    }
    const inner = raw_quoted[1 .. raw_quoted.len - 1];
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, inner.len);
    var i: usize = 0;
    while (i < inner.len) {
        if (inner[i] == '\\') {
            if (i + 1 >= inner.len) return error.Parse;
            const esc: u8 = switch (inner[i + 1]) {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '\\' => '\\',
                '"' => '"',
                '0' => 0,
                else => inner[i + 1],
            };
            out.appendAssumeCapacity(esc);
            i += 2;
        } else {
            out.appendAssumeCapacity(inner[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn parseSymbolName(allocator: std.mem.Allocator, raw_sym: []const u8) KError![]u8 {
    if (raw_sym.len == 0 or raw_sym[0] != '`') return error.Parse;
    const rest = raw_sym[1..];
    if (rest.len >= 2 and rest[0] == '"') {
        return unescapeString(allocator, rest);
    }
    return allocator.dupe(u8, rest);
}

const Parser = struct {
    allocator: std.mem.Allocator,
    ast: *Ast,
    pos: u32,
    depth: u32,
    previous_brace: Position = if (locations) 0 else {},
    origin: if (locations) Location else void = if (locations) .{} else {},

    inline fn cur(self: *const Parser) Token {
        return self.ast.tokens[self.pos];
    }

    inline fn peek(self: *const Parser, offset: u32) Token {
        const idx = self.pos + offset;
        if (idx >= self.ast.tokens.len) return self.ast.tokens[self.ast.tokens.len - 1];
        return self.ast.tokens[idx];
    }

    inline fn advance(self: *Parser) Token {
        const t = self.cur();
        if (t.kind != .eof) self.pos += 1;
        return t;
    }

    fn skipNewlines(self: *Parser) void {
        while (self.cur().kind == .newline) _ = self.advance();
    }

    fn addNode(self: *Parser, node: Node) KError!NodeIdx {
        const idx: NodeIdx = @intCast(self.ast.nodes.items.len);
        try self.ast.nodes.append(self.allocator, node);
        return idx;
    }

    fn appendExtra(self: *Parser, items: []const u32) KError!struct { start: u32, len: u32 } {
        const start: u32 = @intCast(self.ast.extra.items.len);
        try self.ast.extra.appendSlice(self.allocator, items);
        return .{ .start = start, .len = @intCast(items.len) };
    }

    fn enter(self: *Parser) KError!void {
        if (self.depth >= max_parse_depth) return error.Parse;
        self.depth += 1;
    }

    fn leave(self: *Parser) void {
        self.depth -= 1;
    }

    fn canStartExpr(kind: TokenKind) bool {
        return switch (kind) {
            .int_lit,
            .float_lit,
            .bool_lit,
            .bytes_lit,
            .string_lit,
            .sym_lit,
            .ident,
            .verb,
            .double_colon,
            .trace,
            .lparen,
            .lbracket,
            .lbrace,
            => true,
            else => false,
        };
    }

    fn canStartNoun(kind: TokenKind) bool {
        return switch (kind) {
            .int_lit,
            .float_lit,
            .bool_lit,
            .bytes_lit,
            .string_lit,
            .sym_lit,
            .ident,
            .lparen,
            .lbracket,
            .lbrace,
            => true,
            else => false,
        };
    }

    fn isVerbTrain(self: *const Parser, idx: NodeIdx) bool {
        return switch (self.ast.nodes.items[idx]) {
            .verb, .compose, .left_proj => true,
            .adverb_mod => |m| self.isVerbTrain(m.base),
            else => false,
        };
    }

    fn parseSeq(self: *Parser, stop_kind: TokenKind) KError!NodeIdx {
        try self.enter();
        defer self.leave();

        var items: std.ArrayListUnmanaged(u32) = .empty;
        defer items.deinit(self.allocator);

        while (true) {
            while (self.cur().kind == .semicolon or self.cur().kind == .newline) {
                _ = self.advance();
            }
            if (self.cur().kind == stop_kind or self.cur().kind == .eof) break;

            const expr = try self.parseExpr();
            try items.append(self.allocator, expr);

            if (self.cur().kind == .semicolon or self.cur().kind == .newline) {
                _ = self.advance();
            } else {
                break;
            }
        }

        if (items.items.len == 0) return self.addNode(.nil_lit);
        if (items.items.len == 1) return items.items[0];
        const span = try self.appendExtra(items.items);
        return self.addNode(.{ .seq = .{ .items_start = span.start, .items_len = span.len } });
    }

    fn parseExpr(self: *Parser) KError!NodeIdx {
        try self.enter();
        defer self.leave();

        const tok = self.cur();

        if (tok.kind == .trace) {
            _ = self.advance();
            const rhs = try self.parseExpr();
            return self.addNode(.{ .trace = .{ .start = if (locations) tok.start else {}, .rhs = rhs } });
        }

        // Case 1: Leading verb or `::`
        if (tok.kind == .verb or tok.kind == .double_colon) {
            return self.parseLeadingVerb();
        }

        // Case 2: Leading noun (+ postfix brackets/adverbs)
        const lhs = try self.parseNounWithPostfix();
        return self.parseAfterNoun(lhs);
    }

    fn parseLeadingVerb(self: *Parser) KError!NodeIdx {
        const tok = self.advance();
        const verb_kind: VerbKind = if (tok.kind == .double_colon) .colon else tok.verbKind(self.ast.src);

        // Special short-circuiting conditional `$[c;t;f;...]`
        if (verb_kind == .dollar and tok.kind == .verb and self.cur().kind == .lbracket) {
            const args = try self.parseBracketArgs();
            defer self.allocator.free(args);
            if (args.len >= 3) {
                const span = try self.appendExtra(args);
                return self.addNode(.{ .cond = .{ .branches_start = span.start, .branches_len = span.len } });
            }
            const verb_node = try self.addNode(.{ .verb = .{ .start = if (locations) tok.start else {}, .kind = .dollar, .forced_monad = false } });
            const span = try self.appendExtra(args);
            const app = try self.addNode(.{ .apply = .{ .callee = verb_node, .args_start = span.start, .args_len = span.len } });
            return self.parseAfterNoun(app);
        }

        // Forced monad `verb:` (e.g. `+:`, `-:`, `_:` — not `::`)
        var forced_monad = false;
        if (tok.kind == .verb and verb_kind != .colon and self.cur().kind == .verb and !self.cur().space_before and self.cur().verbKind(self.ast.src) == .colon) {
            _ = self.advance();
            forced_monad = true;
        }

        var has_adverb = false;
        var op_node = try self.addNode(.{ .verb = .{ .start = if (locations) tok.start else {}, .kind = verb_kind, .forced_monad = forced_monad } });
        while (tokenToAdverb(self.cur().kind)) |adv| {
            _ = self.advance();
            has_adverb = true;
            op_node = try self.addNode(.{ .adverb_mod = .{ .base = op_node, .adverb = adv } });
        }

        // Bracketed verb call: `@[d;i;f;y]`, `.[d;i;f;y]`, `+[1;2]`
        if (self.cur().kind == .lbracket) {
            while (self.cur().kind == .lbracket) {
                const args = try self.parseBracketArgs();
                defer self.allocator.free(args);
                const span = try self.appendExtra(args);
                op_node = try self.addNode(.{ .apply = .{ .callee = op_node, .args_start = span.start, .args_len = span.len } });
            }
            // Trailing adverbs after bracketed expression
            while (tokenToAdverb(self.cur().kind)) |adv| {
                _ = self.advance();
                op_node = try self.addNode(.{ .adverb_mod = .{ .base = op_node, .adverb = adv } });
            }
            return self.parseAfterNoun(op_node);
        }

        // Monadic application to RHS expression (or bare verb-train composition like `+/*` or `$+`).
        // Parenthesized verbs like `(+)` or `(+/)` are noun values, not bare train tails!
        if (canStartExpr(self.cur().kind)) {
            const rhs_was_paren = self.cur().kind == .lparen;
            const rhs = try self.parseExpr();
            if (self.isVerbTrain(rhs) and (!rhs_was_paren or self.ast.tokens[self.pos - 1].kind != .rparen)) {
                return self.addNode(.{ .compose = .{ .f = op_node, .g = rhs } });
            }
            if (!has_adverb) {
                return self.addNode(.{ .monad = .{ .start = if (locations) tok.start else {}, .verb = verb_kind, .rhs = rhs } });
            }
            const span = try self.appendExtra(&.{rhs});
            return self.addNode(.{ .apply = .{ .callee = op_node, .args_start = span.start, .args_len = span.len } });
        }

        return op_node;
    }

    fn parseAfterNoun(self: *Parser, lhs: NodeIdx) KError!NodeIdx {
        const next = self.cur();

        // Assignment on `ident` or `ident[args]`
        if (self.ast.nodes.items[lhs] == .ident) {
            const name_tok = self.ast.nodes.items[lhs].ident;
            if (next.kind == .double_colon) {
                _ = self.advance();
                if (!canStartExpr(self.cur().kind)) return error.Parse;
                const rhs = try self.parseExpr();
                return self.addNode(.{ .assign = .{ .name = name_tok, .rhs = rhs, .is_global = true, .compound_verb = null } });
            }
            if (next.kind == .verb and next.verbKind(self.ast.src) == .colon) {
                _ = self.advance();
                if (!canStartExpr(self.cur().kind)) return error.Parse;
                const rhs = try self.parseExpr();
                return self.addNode(.{ .assign = .{ .name = name_tok, .rhs = rhs, .is_global = false, .compound_verb = null } });
            }
            // Compound assignment: `a+:1`, `a*:2`
            if (next.kind == .verb) {
                const after = self.peek(1);
                if (after.kind == .verb and !after.space_before and after.verbKind(self.ast.src) == .colon) {
                    const cv = next.verbKind(self.ast.src);
                    if (cv != .colon) {
                        const rhs_tok = self.peek(2);
                        if (canStartExpr(rhs_tok.kind)) {
                            _ = self.advance();
                            _ = self.advance();
                            const rhs = try self.parseExpr();
                            return self.addNode(.{ .assign = .{ .name = name_tok, .rhs = rhs, .is_global = false, .compound_verb = cv } });
                        }
                    }
                }
            }
        } else if (self.ast.nodes.items[lhs] == .apply) {
            const app = self.ast.nodes.items[lhs].apply;
            if (self.ast.nodes.items[app.callee] == .ident) {
                const name_tok = self.ast.nodes.items[app.callee].ident;
                if (next.kind == .double_colon or (next.kind == .verb and next.verbKind(self.ast.src) == .colon)) {
                    _ = self.advance();
                    if (!canStartExpr(self.cur().kind)) return error.Parse;
                    const rhs = try self.parseExpr();
                    return self.addNode(.{ .index_assign = .{
                        .is_global = next.kind == .double_colon,
                        .name = name_tok,
                        .args_start = app.args_start,
                        .args_len = app.args_len,
                        .rhs = rhs,
                        .compound_verb = null,
                    } });
                }
                if (next.kind == .verb) {
                    const after = self.peek(1);
                    if (after.kind == .verb and !after.space_before and after.verbKind(self.ast.src) == .colon) {
                        const cv = next.verbKind(self.ast.src);
                        if (cv != .colon and canStartExpr(self.peek(2).kind)) {
                            _ = self.advance();
                            _ = self.advance();
                            const rhs = try self.parseExpr();
                            return self.addNode(.{ .index_assign = .{
                                .name = name_tok,
                                .args_start = app.args_start,
                                .args_len = app.args_len,
                                .rhs = rhs,
                                .compound_verb = cv,
                            } });
                        }
                    }
                }
            }
        }

        // A postfix adverb takes a verb-led argument (f/!10, 5\!0).
        // Parentheses turn the derived function into a noun again: (f/)!10.
        const prefix_call = next.kind == .verb and
            tokenToAdverb(self.ast.tokens[self.pos - 1].kind) != null and canStartExpr(self.peek(1).kind);

        // Infix verb (+ optional adverbs): `lhs verb rhs`, `lhs verb/ rhs`, or left-section `lhs verb`
        if (next.kind == .verb and !prefix_call) {
            const vtok = self.advance();
            const vkind = vtok.verbKind(self.ast.src);
            var has_adverb = false;
            // Forced monads can take window widths in infix position (3|:':x).
            const forced = vkind != .colon and self.cur().kind == .verb and !self.cur().space_before and
                self.cur().verbKind(self.ast.src) == .colon and tokenToAdverb(self.peek(1).kind) != null;
            if (forced) _ = self.advance();
            var op_node = try self.addNode(.{ .verb = .{ .start = if (locations) vtok.start else {}, .kind = vkind, .forced_monad = forced } });
            while (tokenToAdverb(self.cur().kind)) |adv| {
                _ = self.advance();
                has_adverb = true;
                op_node = try self.addNode(.{ .adverb_mod = .{ .base = op_node, .adverb = adv } });
            }
            if (canStartExpr(self.cur().kind)) {
                const grouped = self.cur().kind == .lparen;
                const rhs = try self.parseExpr();
                // A trailing left section composes with the section to its left.
                if ((!grouped or self.ast.tokens[self.pos - 1].kind != .rparen) and self.ast.nodes.items[rhs] != .verb and self.isVerbTrain(rhs)) {
                    const f = try self.addNode(.{ .left_proj = .{ .lhs = lhs, .op = op_node } });
                    return self.addNode(.{ .compose = .{ .f = f, .g = rhs } });
                }
                if (!has_adverb) {
                    return self.addNode(.{ .dyad = .{ .start = if (locations) vtok.start else {}, .verb = vkind, .lhs = lhs, .rhs = rhs } });
                }
                const span = try self.appendExtra(&.{ lhs, rhs });
                return self.addNode(.{ .apply = .{ .callee = op_node, .args_start = span.start, .args_len = span.len } });
            }
            return self.addNode(.{ .left_proj = .{ .lhs = lhs, .op = op_node } });
        }

        // Juxtaposition: `lhs rhs` (or dyadic derived `lhs (fn adverb) rhs`)
        if (canStartExpr(next.kind)) {
            if (canStartNoun(next.kind)) {
                const mid = try self.parseNounWithPostfix();
                const mid_node = self.ast.nodes.items[mid];
                if (mid_node == .adverb_mod or mid_node == .verb) {
                    if (canStartExpr(self.cur().kind)) {
                        const rhs = try self.parseExpr();
                        const span = try self.appendExtra(&.{ lhs, rhs });
                        return self.addNode(.{ .apply = .{ .callee = mid, .args_start = span.start, .args_len = span.len } });
                    }
                    return self.addNode(.{ .left_proj = .{ .lhs = lhs, .op = mid } });
                }
                // Not an infix adverb-derived op: continue parsing `mid` as start of RHS expression!
                const rhs = try self.parseAfterNoun(mid);
                if (next.kind != .lparen and self.ast.nodes.items[rhs] == .left_proj)
                    return self.addNode(.{ .compose = .{ .f = lhs, .g = rhs } });
                const span = try self.appendExtra(&.{rhs});
                return self.addNode(.{ .apply = .{ .callee = lhs, .args_start = span.start, .args_len = span.len } });
            }
            const rhs = try self.parseExpr();
            const span = try self.appendExtra(&.{rhs});
            return self.addNode(.{ .apply = .{ .callee = lhs, .args_start = span.start, .args_len = span.len } });
        }

        return lhs;
    }

    fn parseNounWithPostfix(self: *Parser) KError!NodeIdx {
        var node = try self.parsePrimary();
        while (true) {
            if (self.cur().kind == .lbracket) {
                const args = try self.parseBracketArgs();
                defer self.allocator.free(args);
                const span = try self.appendExtra(args);
                node = try self.addNode(.{ .apply = .{ .callee = node, .args_start = span.start, .args_len = span.len } });
            } else if (tokenToAdverb(self.cur().kind)) |adv| {
                _ = self.advance();
                node = try self.addNode(.{ .adverb_mod = .{ .base = node, .adverb = adv } });
            } else {
                break;
            }
        }
        return node;
    }

    fn parsePrimary(self: *Parser) KError!NodeIdx {
        const tok = self.cur();
        switch (tok.kind) {
            .int_lit, .float_lit => {
                const start_idx = self.pos;
                var is_float = (tok.kind == .float_lit);
                _ = self.advance();
                while (self.cur().kind == .int_lit or self.cur().kind == .float_lit) {
                    if (self.cur().kind == .float_lit) is_float = true;
                    _ = self.advance();
                }
                const count = self.pos - start_idx;
                if (count == 1) {
                    const s = tok.slice(self.ast.src);
                    if (is_float) {
                        const v = try parseFloatToken(s);
                        if (s.len > 1 and (s[s.len - 1] == 'e' or s[s.len - 1] == 'E') and !std.mem.eql(u8, s, "0e")) {
                            return self.addNode(.{ .float32_lit = @floatCast(v) });
                        }
                        return self.addNode(.{ .float_lit = v });
                    }
                    return self.addNode(.{ .int_lit = try parseIntToken(s) });
                }
                return self.addNode(.{ .num_vec_lit = .{
                    .tok_start = start_idx,
                    .tok_count = count,
                    .is_float = is_float,
                } });
            },
            .bool_lit => {
                _ = self.advance();
                const s = tok.slice(self.ast.src);
                if (s.len == 2) {
                    return self.addNode(.{ .bool_lit = s[0] == '1' });
                }
                return self.addNode(.{ .bool_vec_lit = tok });
            },
            .bytes_lit => {
                _ = self.advance();
                return self.addNode(.{ .bytes_lit = tok });
            },
            .string_lit => {
                _ = self.advance();
                const unesc = try unescapeString(self.allocator, tok.slice(self.ast.src));
                defer self.allocator.free(unesc);
                if (unesc.len == 1) {
                    return self.addNode(.{ .char_lit = unesc[0] });
                }
                return self.addNode(.{ .string_lit = tok });
            },
            .sym_lit => {
                const start_idx = self.pos;
                _ = self.advance();
                while (self.cur().kind == .sym_lit and !self.cur().space_before) {
                    _ = self.advance();
                }
                const count = self.pos - start_idx;
                if (count == 1) return self.addNode(.{ .sym_lit = tok });
                return self.addNode(.{ .sym_vec_lit = .{ .tok_start = start_idx, .tok_count = count } });
            },
            .ident => {
                _ = self.advance();
                return self.addNode(.{ .ident = tok });
            },
            .lparen => return self.parseParen(),
            .lbracket => {
                _ = self.advance(); // '['
                const seq = try self.parseSeq(.rbracket);
                if (self.cur().kind != .rbracket) return error.Parse;
                _ = self.advance();
                return seq;
            },
            .lbrace => return self.parseLambda(),
            else => return error.Parse,
        }
    }

    fn parseParen(self: *Parser) KError!NodeIdx {
        _ = self.advance(); // '('
        self.skipNewlines();
        if (self.cur().kind == .rparen) {
            _ = self.advance();
            return self.addNode(.empty_list);
        }

        const first = if (self.cur().kind == .semicolon) try self.addNode(.nil_lit) else try self.parseExpr();
        self.skipNewlines();
        if (self.cur().kind == .rparen) {
            _ = self.advance();
            return first;
        }

        // General list `(e1; e2; ...)`
        var items: std.ArrayListUnmanaged(u32) = .empty;
        defer items.deinit(self.allocator);
        try items.append(self.allocator, first);

        while (self.cur().kind == .semicolon) {
            _ = self.advance();
            self.skipNewlines();
            if (self.cur().kind == .rparen) {
                try items.append(self.allocator, try self.addNode(.nil_lit));
                break;
            }
            if (self.cur().kind == .semicolon) {
                try items.append(self.allocator, try self.addNode(.nil_lit));
                continue;
            }
            try items.append(self.allocator, try self.parseExpr());
            self.skipNewlines();
        }
        if (self.cur().kind != .rparen) return error.Parse;
        _ = self.advance();
        const span = try self.appendExtra(items.items);
        return self.addNode(.{ .list = .{ .items_start = span.start, .items_len = span.len } });
    }

    fn parseBracketArgs(self: *Parser) KError![]u32 {
        _ = self.advance(); // '['
        var args: std.ArrayListUnmanaged(u32) = .empty;
        errdefer args.deinit(self.allocator);

        self.skipNewlines();
        if (self.cur().kind == .rbracket) {
            _ = self.advance();
            return args.toOwnedSlice(self.allocator);
        }

        while (true) {
            self.skipNewlines();
            if (self.cur().kind == .semicolon) {
                try args.append(self.allocator, try self.addNode(.nil_lit));
            } else if (self.cur().kind == .rbracket) {
                try args.append(self.allocator, try self.addNode(.nil_lit));
                break;
            } else {
                try args.append(self.allocator, try self.parseExpr());
            }
            self.skipNewlines();
            if (self.cur().kind == .semicolon) {
                _ = self.advance();
            } else {
                break;
            }
        }
        if (self.cur().kind != .rbracket) return error.Parse;
        _ = self.advance();
        return args.toOwnedSlice(self.allocator);
    }

    fn parseLambda(self: *Parser) KError!NodeIdx {
        const lbrace = self.advance(); // '{'
        // Visit each source byte at most once, even with many definitions.
        const origin = if (locations) blk: {
            self.origin = self.origin.advance(self.ast.src[self.previous_brace..lbrace.start]);
            self.previous_brace = lbrace.start;
            break :blk self.origin;
        } else {};
        var params: std.ArrayListUnmanaged(u32) = .empty;
        defer params.deinit(self.allocator);
        var explicit_params = false;

        self.skipNewlines();
        if (self.cur().kind == .lbracket) {
            explicit_params = true;
            _ = self.advance();
            self.skipNewlines();
            if (self.cur().kind != .rbracket) {
                while (true) {
                    self.skipNewlines();
                    if (self.cur().kind != .ident) return error.Parse;
                    try params.append(self.allocator, self.pos);
                    _ = self.advance();
                    self.skipNewlines();
                    if (self.cur().kind == .semicolon) {
                        _ = self.advance();
                    } else {
                        break;
                    }
                }
            }
            if (self.cur().kind != .rbracket) return error.Parse;
            _ = self.advance();
        }

        const body = try self.parseSeq(.rbrace);
        if (self.cur().kind != .rbrace) return error.Parse;
        const rbrace = self.advance();

        const span = try self.appendExtra(params.items);
        var implicit_arity: u8 = 0;
        if (!explicit_params) {
            var seen_y = false;
            var seen_z = false;
            self.scanImplicitParams(body, &seen_y, &seen_z);
            implicit_arity = if (seen_z) 3 else if (seen_y) 2 else 1;
        }
        return self.addNode(.{ .lambda = .{
            .params_start = span.start,
            .params_len = span.len,
            .explicit_params = explicit_params,
            .implicit_arity = implicit_arity,
            .body = body,
            .origin = origin,
            .src_start = lbrace.start,
            .src_end = rbrace.start + rbrace.len,
        } });
    }

    fn scanImplicitParams(self: *const Parser, idx: NodeIdx, seen_y: *bool, seen_z: *bool) void {
        if (idx == invalid_node) return;
        switch (self.ast.nodes.items[idx]) {
            .ident => |tok| {
                const s = tok.slice(self.ast.src);
                if (std.mem.eql(u8, s, "z")) seen_z.* = true else if (std.mem.eql(u8, s, "y")) seen_y.* = true;
            },
            .lambda => {}, // nested lambdas have their own x/y/z
            .adverb_mod => |m| self.scanImplicitParams(m.base, seen_y, seen_z),
            .trace => |t| self.scanImplicitParams(t.rhs, seen_y, seen_z),
            .monad => |m| self.scanImplicitParams(m.rhs, seen_y, seen_z),
            .dyad => |d| {
                self.scanImplicitParams(d.lhs, seen_y, seen_z);
                self.scanImplicitParams(d.rhs, seen_y, seen_z);
            },
            .left_proj => |p| {
                self.scanImplicitParams(p.lhs, seen_y, seen_z);
                self.scanImplicitParams(p.op, seen_y, seen_z);
            },
            .apply => |a| {
                self.scanImplicitParams(a.callee, seen_y, seen_z);
                for (self.ast.extraSlice(a.args_start, a.args_len)) |arg| self.scanImplicitParams(arg, seen_y, seen_z);
            },
            .list => |l| {
                for (self.ast.extraSlice(l.items_start, l.items_len)) |it| self.scanImplicitParams(it, seen_y, seen_z);
            },
            .seq => |s| {
                for (self.ast.extraSlice(s.items_start, s.items_len)) |it| self.scanImplicitParams(it, seen_y, seen_z);
            },
            .cond => |c| {
                for (self.ast.extraSlice(c.branches_start, c.branches_len)) |b| self.scanImplicitParams(b, seen_y, seen_z);
            },
            .assign => |a| self.scanImplicitParams(a.rhs, seen_y, seen_z),
            .index_assign => |a| {
                for (self.ast.extraSlice(a.args_start, a.args_len)) |arg| self.scanImplicitParams(arg, seen_y, seen_z);
                self.scanImplicitParams(a.rhs, seen_y, seen_z);
            },
            else => {},
        }
    }
};

test "parser enforces right-to-left precedence, vectors, lambdas, adverbs, and cond" {
    const alloc = std.testing.allocator;

    // `2*5+3` -> dyad(*, 2, dyad(+, 5, 3))
    {
        var ast = try parse(alloc, "2*5+3");
        defer ast.deinit(alloc);
        const root = ast.nodes.items[ast.root].dyad;
        try std.testing.expectEqual(VerbKind.star, root.verb);
        try std.testing.expectEqual(@as(i64, 2), ast.nodes.items[root.lhs].int_lit);
        const rhs = ast.nodes.items[root.rhs].dyad;
        try std.testing.expectEqual(VerbKind.plus, rhs.verb);
        try std.testing.expectEqual(@as(i64, 5), ast.nodes.items[rhs.lhs].int_lit);
        try std.testing.expectEqual(@as(i64, 3), ast.nodes.items[rhs.rhs].int_lit);
    }

    // `+/1 2 3` -> apply(adverb(+, over), [num_vec(3)])
    {
        var ast = try parse(alloc, "+/1 2 3");
        defer ast.deinit(alloc);
        const app = ast.nodes.items[ast.root].apply;
        try std.testing.expectEqual(@as(u32, 1), app.args_len);
        const adv = ast.nodes.items[app.callee].adverb_mod;
        try std.testing.expectEqual(AdverbKind.over, adv.adverb);
        const arg = ast.nodes.items[ast.extraSlice(app.args_start, app.args_len)[0]].num_vec_lit;
        try std.testing.expectEqual(@as(u32, 3), arg.tok_count);
    }

    // `{x+y}` -> implicit arity 2, `{[a;b;c] a+b*c}` -> explicit 3 params
    {
        var ast = try parse(alloc, "{x+y}");
        defer ast.deinit(alloc);
        const lam = ast.nodes.items[ast.root].lambda;
        try std.testing.expect(!lam.explicit_params);
        try std.testing.expectEqual(@as(u8, 2), lam.implicit_arity);
    }

    // `$[x<3;x+1;x]` -> short-circuit cond with 3 branches
    {
        var ast = try parse(alloc, "$[x<3;x+1;x]");
        defer ast.deinit(alloc);
        const cond = ast.nodes.items[ast.root].cond;
        try std.testing.expectEqual(@as(u32, 3), cond.branches_len);
    }
}
