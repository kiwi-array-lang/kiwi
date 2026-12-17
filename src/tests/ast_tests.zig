const std = @import("std");
const VerbKind = @import("../lexer.zig").VerbKind;
const AdverbKind = @import("../heap.zig").AdverbKind;
const parse = @import("../ast.zig").parse;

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
