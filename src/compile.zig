const std = @import("std");
const lexer = @import("lexer.zig");
const ast_mod = @import("ast.zig");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const fusion_mod = @import("fusion.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const VerbKind = lexer.VerbKind;
const AdverbKind = heap_mod.AdverbKind;
const Heap = heap_mod.Heap;
const DType = heap_mod.DType;
const Ast = ast_mod.Ast;
const NodeIdx = ast_mod.NodeIdx;
const FusedPlan = fusion_mod.FusedPlan;
const FusedOp = fusion_mod.FusedOp;
const FusedReduce = fusion_mod.FusedReduce;

// Operation-local string IDs borrow their source bytes. Unlike a symbol
// table this index starts empty and never releases individual names.
pub const BorrowedNames = struct {
    table: SymbolTable,

    pub fn init(allocator: std.mem.Allocator) BorrowedNames {
        return .{ .table = .{ .allocator = allocator } };
    }

    pub fn deinit(self: *BorrowedNames) void {
        self.table.deinitIndex();
    }

    pub fn id(self: *BorrowedNames, name: []const u8) KError!u32 {
        return self.table.add(name, false);
    }

    pub fn lookup(self: *const BorrowedNames, name: []const u8) ?u32 {
        return self.table.lookup(name);
    }

    pub fn names(self: *const BorrowedNames) []const []const u8 {
        return self.table.names.items;
    }
};

pub const SymbolTable = struct {
    allocator: std.mem.Allocator,
    names: std.ArrayListUnmanaged([]const u8) = .empty,
    shards: [num_shards][]Slot = @splat(&.{}),
    counts: [num_shards]u32 = @splat(0),
    arena_head: ?*ArenaChunk = null,

    // Keep the byte slices only in ID order. A slot caches the hash so
    // growth never has to read the string payloads again.
    pub const num_shards = 16;
    pub const temp_bit: u32 = 0x8000_0000;
    pub const vacant: u32 = std.math.maxInt(u32);
    pub const max_symbols: usize = temp_bit - 1;
    pub const Slot = struct { hash: u32, id: u32 };

    pub const ArenaChunk = struct {
        prev: ?*ArenaChunk,
        cap: usize,
        used: usize,

        pub inline fn data(self: *ArenaChunk) [*]u8 {
            return @as([*]u8, @ptrCast(self)) + @sizeOf(ArenaChunk);
        }
    };

    pub fn freeChunkRaw(allocator: std.mem.Allocator, chunk: *ArenaChunk) void {
        const total = @sizeOf(ArenaChunk) + chunk.cap;
        const slice: []align(@alignOf(ArenaChunk)) u8 = @alignCast(@as([*]u8, @ptrCast(chunk))[0..total]);
        allocator.free(slice);
    }

    pub noinline fn allocNameInSlow(head: *?*ArenaChunk, tail_opt: ?*?*ArenaChunk, allocator: std.mem.Allocator, name: []const u8) KError![]const u8 {
        const next_cap = if (head.*) |h| @min(h.cap *| 2, 256 * 1024) else 4096;
        const cap = @max(name.len, next_cap);
        const total = std.math.add(usize, @sizeOf(ArenaChunk), cap) catch return error.OutOfMemory;
        const raw = try allocator.alignedAlloc(u8, .fromByteUnits(@alignOf(ArenaChunk)), total);
        const chunk: *ArenaChunk = @ptrCast(raw.ptr);
        chunk.* = .{ .prev = head.*, .cap = cap, .used = name.len };
        const dst = chunk.data()[0..name.len];
        @memcpy(dst, name);
        if (head.* == null) {
            if (tail_opt) |t| t.* = chunk;
        }
        head.* = chunk;
        return dst;
    }

    pub inline fn allocNameIn(head: *?*ArenaChunk, tail_opt: ?*?*ArenaChunk, allocator: std.mem.Allocator, name: []const u8) KError![]const u8 {
        if (name.len == 0) return "";
        if (head.*) |h| {
            if (h.cap - h.used >= name.len) {
                const dst = h.data()[h.used .. h.used + name.len];
                @memcpy(dst, name);
                h.used += name.len;
                return dst;
            }
        }
        return allocNameInSlow(head, tail_opt, allocator, name);
    }

    pub inline fn shardIdx(hash: u32) usize {
        return hash >> 28;
    }

    pub fn place(slots: []Slot, slot: Slot) void {
        const mask = slots.len - 1;
        var i = slot.hash & mask;
        while (slots[i].id != vacant) i = (i + 1) & mask;
        slots[i] = slot;
    }

    pub noinline fn resizeShard(self: *SymbolTable, b: usize, new_cap: usize) KError!void {
        const slots = try self.allocator.alloc(Slot, new_cap);
        @memset(slots, .{ .hash = 0, .id = vacant });
        for (self.shards[b]) |slot| if (slot.id != vacant) place(slots, slot);
        if (self.shards[b].len != 0) self.allocator.free(self.shards[b]);
        self.shards[b] = slots;
    }

    pub noinline fn scrubTempShard(self: *SymbolTable, b: usize, restored_count: u32) void {
        const s = self.shards[b];
        if (s.len == 0) return;
        const mask = s.len - 1;
        var hole: usize = 0;
        while (hole < s.len) {
            if (s[hole].id != vacant and (s[hole].id & temp_bit) != 0) {
                var h = hole;
                var i = (h + 1) & mask;
                while (s[i].id != vacant) : (i = (i + 1) & mask) {
                    const slot = s[i];
                    if (((h -% slot.hash) & mask) < ((i -% slot.hash) & mask)) {
                        s[h] = slot;
                        h = i;
                    }
                }
                s[h].id = vacant;
                continue;
            }
            hole += 1;
        }
        self.counts[b] = restored_count;
    }

    pub noinline fn reserve(self: *SymbolTable, total_hint: usize) KError!void {
        if (total_hint >= max_symbols) return error.OutOfMemory;
        if (total_hint >= 256) {
            const per_shard = total_hint / num_shards + total_hint / 64 + 1;
            var cap: usize = 16;
            while (per_shard >= cap - cap / 4) cap = std.math.mul(usize, cap, 2) catch return error.OutOfMemory;
            for (0..num_shards) |b| {
                if (cap > self.shards[b].len) try self.resizeShard(b, cap);
            }
        }
        try self.names.ensureTotalCapacity(self.allocator, total_hint);
    }

    pub inline fn prefetchHash(self: *const SymbolTable, hash: u32) void {
        const s = self.shards[shardIdx(hash)];
        if (s.len != 0) {
            @prefetch(&s[hash & (s.len - 1)], .{ .rw = .read, .locality = 1, .cache = .data });
        }
    }

    fn digest(name: []const u8) u32 {
        return @truncate(std.hash.Wyhash.hash(0, name));
    }

    pub inline fn hashName(name: []const u8) u32 {
        return digest(name);
    }

    noinline fn find(self: *const SymbolTable, name: []const u8, hash: u32) ?u32 {
        const s = self.shards[shardIdx(hash)];
        if (s.len == 0) return null;
        const mask = s.len - 1;
        var i = hash & mask;
        while (s[i].id != vacant) : (i = (i + 1) & mask) {
            const slot = s[i];
            if (slot.hash == hash and std.mem.eql(u8, self.nameOf(slot.id), name)) return slot.id;
        }
        return null;
    }

    // Failed JSON decoding must remove just the newly interned suffix,
    // even if growing the index changed probe order. Never allocate here.
    pub fn rollback(self: *SymbolTable, mark: usize) void {
        while (self.names.items.len > mark) {
            const name = self.names.pop().?;
            const h = digest(name);
            const b = shardIdx(h);
            const s = self.shards[b];
            const mask = s.len - 1;
            var hole = h & mask;
            while (s[hole].id != self.names.items.len) hole = (hole + 1) & mask;
            self.counts[b] -= 1;
            if (name.len > 0) {
                if (self.arena_head) |ah| {
                    ah.used -= name.len;
                    if (ah.used == 0) {
                        self.arena_head = ah.prev;
                        freeChunkRaw(self.allocator, ah);
                    }
                }
            }
            // Shift a displaced entry only when its probe crosses the hole.
            var i = (hole + 1) & mask;
            while (s[i].id != vacant) : (i = (i + 1) & mask) {
                const slot = s[i];
                if (((hole -% slot.hash) & mask) < ((i -% slot.hash) & mask)) {
                    s[hole] = slot;
                    hole = i;
                }
            }
            s[hole].id = vacant;
        }
    }

    pub fn init(allocator: std.mem.Allocator) KError!SymbolTable {
        var st = SymbolTable{ .allocator = allocator };
        errdefer st.deinit();
        // Symbol ID 0 is always the empty symbol `` ` ``.
        _ = try st.intern("");
        return st;
    }

    pub noinline fn deinit(self: *SymbolTable) void {
        var cur = self.arena_head;
        self.arena_head = null;
        while (cur) |c| {
            const prev = c.prev;
            freeChunkRaw(self.allocator, c);
            cur = prev;
        }
        self.deinitIndex();
    }

    noinline fn deinitIndex(self: *SymbolTable) void {
        self.names.deinit(self.allocator);
        for (&self.shards) |*s| {
            if (s.len != 0) {
                self.allocator.free(s.*);
                s.* = &.{};
            }
        }
    }

    pub noinline fn intern(self: *SymbolTable, name: []const u8) KError!u32 {
        return self.addHashed(name, digest(name), true);
    }

    pub noinline fn internHashed(self: *SymbolTable, name: []const u8, hash: u32) KError!u32 {
        return self.addHashed(name, hash, true);
    }

    noinline fn add(self: *SymbolTable, name: []const u8, own: bool) KError!u32 {
        return self.addHashed(name, digest(name), own);
    }

    noinline fn addHashed(self: *SymbolTable, name: []const u8, hash: u32, own: bool) KError!u32 {
        if (self.find(name, hash)) |id| return id;
        if (self.names.items.len >= max_symbols) return error.OutOfMemory;
        const b = shardIdx(hash);
        if (self.counts[b] >= self.shards[b].len - self.shards[b].len / 4) {
            try self.resizeShard(b, @max(16, self.shards[b].len *| 2));
        }
        try self.names.ensureUnusedCapacity(self.allocator, 1);
        const owned = if (own) try allocNameIn(&self.arena_head, null, self.allocator, name) else name;
        const id: u32 = @intCast(self.names.items.len);
        self.names.appendAssumeCapacity(owned);
        place(self.shards[b], .{ .hash = hash, .id = id });
        self.counts[b] += 1;
        return id;
    }

    pub fn lookup(self: *const SymbolTable, name: []const u8) ?u32 {
        return self.find(name, digest(name));
    }

    pub fn nameOf(self: *const SymbolTable, id: u32) []const u8 {
        return self.names.items[id];
    }
};

/// Opcodes for the fixed-width 32-bit register VM.
pub const Opcode = enum(u8) {
    nop,
    move,
    load_const,
    load_int,
    load_nil,
    load_builtin,
    load_global,
    store_global,
    load_global_const,
    store_global_const,
    load_upval,
    make_closure,
    make_list,
    make_adverb,
    make_left_proj,
    make_compose,
    fast_adverb_1,
    fast_dot,
    fast_classify,
    fast_cardinality,
    fast_reduce,
    fast_group_count,
    fast_group_sum,
    fast_local_sum,
    fast_group_min,
    fast_group_max,
    fast_index_sum,
    fast_index_min,
    fast_index_max,
    fast_index_distinct,
    fast_topk_asc,
    fast_topk_desc,
    fast_masked_sum,
    fast_masked_dot,
    fast_where_index,
    fast_where_project,
    fast_where_project_sum,
    fast_fused,
    jmp,
    jmp_if_false,
    call,
    index_assign,
    ret,

    // Hot dyadic math & comparison ops (dst = reg[a] op reg[b])
    add,
    sub,
    mul,
    div,
    min,
    max,
    less,
    more,
    equal,

    // Structural dyadic K verbs (dst = reg[a] op reg[b])
    concat, // ,
    take, // #
    drop, // _
    cast, // $
    find, // ?
    at, // @
    dot, // .
    match, // ~
    bang, // ! (dict / mod)
    caret, // ^ (fill / without)

    // Monadic K verb (dst = verb(b)(reg[a]))
    trace,
    monad_verb,
};

pub const Inst = packed struct(u32) {
    op: Opcode,
    dst: u8,
    a: u8,
    b: u8,

    pub inline fn imm16(self: Inst) i16 {
        return @bitCast(@as(u16, self.a) | (@as(u16, self.b) << 8));
    }

    pub inline fn uimm16(self: Inst) u16 {
        return @as(u16, self.a) | (@as(u16, self.b) << 8);
    }

    pub inline fn withU16(op: Opcode, dst: u8, imm: u16) Inst {
        return .{ .op = op, .dst = dst, .a = @truncate(imm), .b = @truncate(imm >> 8) };
    }

    pub inline fn withI16(op: Opcode, dst: u8, imm: i16) Inst {
        return withU16(op, dst, @bitCast(imm));
    }
};

comptime {
    if (@sizeOf(Inst) != 4) @compileError("VM instruction must be exactly 4 bytes");
}

pub const MoveFlags = struct {
    pub const move_a: u8 = 1 << 0;
    pub const move_b: u8 = 1 << 1;
    pub const keep_groups: u8 = 1 << 2;
};

/// Packs a builtin verb + adverb into a single `u8` for `fast_adverb_1` (zero closure alloc).
pub const FastAdverbOp = enum(u8) {
    sum_over, // +/
    min_over, // &/
    max_over, // |/
    sum_scan, // +\
    min_scan, // &\
    max_scan, // |\
};

// A reduction consumes one evaluated argument or a guarded file projection.
// Keep the original closure for fallback on unsupported inputs.
pub const ReductionOp = enum(u4) {
    counts,
    sum,
    min,
    max,
    above,
    filtered,
    valid,
    stats,
    selected_stats,
    selected_scalar,
    paired,
    grouped_sum,
    contains,
    lengths,
    gather_table,
    gather_col,

    pub fn isGather(op: ReductionOp) bool {
        return op == .gather_table or op == .gather_col;
    }

    pub fn selected(op: ReductionOp) bool {
        return op == .selected_stats or op == .selected_scalar;
    }

    pub fn hasLambda(op: ReductionOp) bool {
        return op == .lengths or op == .contains or op == .selected_stats or op == .filtered or op == .valid or op == .stats or op == .paired or op == .grouped_sum;
    }

    pub fn hasParameter(op: ReductionOp) bool {
        return op == .contains or op.selected() or op == .stats or op == .above or op == .filtered or op == .paired or op.isGather();
    }
};

/// One scalar or an ordered list of two to four reductions of the same input. Each
/// two-bit index selects a field in (sum, min, max, count).
pub const Fields = packed struct(u16) {
    order: u8 = 0,
    len: u4 = 0,
    mask: u4 = 0,

    pub fn fromParam(param: Value) Fields {
        return @bitCast(@as(i16, @intCast(param.asInt())));
    }

    pub fn needsSum(self: Fields) bool {
        return self.mask & 1 != 0;
    }

    pub fn index(self: Fields, i: usize) u2 {
        return @truncate(self.order >> @intCast(2 * i));
    }
};

/// Operand b of fast_reduce. Register layout is input (or reader and
/// arguments), optional parameter, optional selection
/// (threshold and closure), keys, fallback callable (lambda or count-each).
pub const ReductionCall = packed struct(u8) {
    op: ReductionOp,
    argc: u3,
    named: bool = false,

    pub fn registers(call: ReductionCall) u8 {
        return 1 + @as(u8, call.argc) + @intFromBool(call.op.hasLambda()) + @intFromBool(call.op.hasParameter()) + @intFromBool(call.named and !call.op.isGather()) + @as(u8, if (call.op.selected()) 2 else 0);
    }
};

pub const UpvalueSpec = struct {
    is_local: bool,
    index: u8,
};

pub const Location = ast_mod.Location;

// One allocation, with the hot instruction stream kept contiguous.
const locations = ast_mod.locations;
const Instructions = std.MultiArrayList(if (locations) struct { inst: Inst, offset: u32 } else struct { inst: Inst });

pub const Code = struct {
    // The parent owns each child once. Each live closure owns its own
    // reference, including when a nested lambda escapes its parent.
    allocator: std.mem.Allocator,
    refs: usize = 1,
    instructions: Instructions.Slice,
    move_flags: []u8,
    consts: []Value,
    upvalues: []UpvalueSpec,
    children: []*Code,
    fused_plans: []FusedPlan = &.{},
    source: []u8 = &.{},
    origin: if (locations) Location else void = if (locations) .{} else {},
    source_start: if (locations) u32 else void = if (locations) 0 else {},
    arity: u8,
    num_regs: u8,

    pub const TextCountCmp = struct {
        op: enum { lt, gt, eq },
        rhs: i16,

        pub inline fn eval(self: TextCountCmp, count: usize) bool {
            if (self.rhs < 0) return self.op == .gt;
            const r: usize = @intCast(self.rhs);
            return switch (self.op) {
                .lt => count < r,
                .gt => count > r,
                .eq => count == r,
            };
        }

        pub inline fn matchCap(self: TextCountCmp) usize {
            if (self.rhs <= 0) return 0;
            const r: usize = @intCast(self.rhs);
            return if (self.op == .lt) r - 1 else r;
        }
    };

    pub const TextEachPlan = struct {
        separator: ?[]const u8,
        field: ?u16 = null,
        intern: bool = false,
        cmp: ?TextCountCmp = null,
    };

    // Recognize a complete pure unary closure. The separator borrows either
    // a constant of this code object or the caller's single-byte scratch.
    pub noinline fn textEachPlan(code: *const Code, names: bool, single: *[1]u8) ?TextEachPlan {
        const ops = code.instructions.items(.inst);
        if (code.arity != 1 or ops.len < 3) return null;
        const lead_int: ?Inst = if (ops[0].op == .load_int) ops[0] else null;
        var rest = ops[@intFromBool(lead_int != null)..];
        if (rest.len < 2 or rest[0].op != .move or rest[0].a != 0) return null;
        var input = rest[0].dst;
        rest = rest[1..];
        if (names) {
            if (rest.len < 2 or rest[0].op != .monad_verb or rest[0].a != input or rest[0].b != @backingInt(VerbKind.dollar)) return null;
            input = rest[0].dst;
            rest = rest[1..];
        }

        var sep: ?[]const u8 = null;
        if (rest.len >= 5 and rest[0].op == .load_const and rest[1].op == .make_adverb and rest[2].op == .call) {
            const literal, const scan, const call = rest[0..3].*;
            if (literal.dst == input or
                scan.a != literal.dst or scan.b != @backingInt(AdverbKind.scan) or
                call.a != scan.dst or call.b != 1 or input != call.a + 1) return null;
            const val = code.consts[literal.uimm16()];
            if (val.isChar()) {
                single[0] = val.asChar();
                sep = single;
            } else {
                if (!val.isObj() or val.asObj().kind != .dense_array or val.asObj().rank != 1) return null;
                const bytes = array_mod.contiguousSlice(.u8, val.asObj()) orelse return null;
                if (bytes.len == 0) return null;
                sep = bytes;
            }
            input = call.dst;
            rest = rest[3..];
        }
        if (lead_int) |li| {
            // The leading literal must survive preparation of the input/split.
            for (ops[1 .. ops.len - rest.len]) |op| if (op.dst == li.dst) return null;
        }
        if (rest[0].op == .call) {
            const li = lead_int orelse return null;
            const intern = rest.len == 4;
            if (sep == null or li.imm16() < 0 or (rest.len != 2 and !intern)) return null;
            const index = rest[0];
            if (index.a != input or index.b != 1 or li.dst != input + 1) return null;
            if (intern) {
                const target = rest[1];
                const cast = rest[2];
                if (target.op != .load_const or target.dst == index.dst or cast.op != .cast or
                    cast.a != target.dst or cast.b != index.dst) return null;
                const symbol = code.consts[target.uimm16()];
                if (!symbol.isSym() or symbol.asSym() != 0) return null;
            }
            const ret = rest[rest.len - 1];
            if (ret.op != .ret or ret.dst != rest[rest.len - 2].dst) return null;
            return .{ .separator = sep, .field = @intCast(li.imm16()), .intern = intern };
        }
        if (rest[0].op != .monad_verb or rest[0].a != input or rest[0].b != @backingInt(VerbKind.hash)) return null;
        const cnt_reg = rest[0].dst;
        const tail = rest[1..];
        if (lead_int == null and tail.len == 1) {
            if (tail[0].op != .ret or tail[0].dst != cnt_reg) return null;
            return .{ .separator = sep };
        }
        if (lead_int == null and tail.len == 3 and tail[0].op == .load_int and tail[0].dst != cnt_reg) {
            if (tail[1].a != tail[0].dst or tail[1].b != cnt_reg or tail[2].op != .ret or tail[2].dst != tail[1].dst) return null;
            return .{
                .separator = sep,
                .cmp = .{
                    .op = switch (tail[1].op) {
                        .less => .gt,
                        .more => .lt,
                        .equal => .eq,
                        else => return null,
                    },
                    .rhs = tail[0].imm16(),
                },
            };
        }
        if (lead_int != null and tail.len == 2) {
            const li = lead_int.?;
            if (tail[0].a != cnt_reg or tail[0].b != li.dst or tail[1].op != .ret or tail[1].dst != tail[0].dst) return null;
            return .{
                .separator = sep,
                .cmp = .{
                    .op = switch (tail[0].op) {
                        .less => .lt,
                        .more => .gt,
                        .equal => .eq,
                        else => return null,
                    },
                    .rhs = li.imm16(),
                },
            };
        }
        return null;
    }

    pub fn retain(self: *Code) *Code {
        self.refs += 1;
        return self;
    }

    pub noinline fn release(self: *Code, heap: *Heap) void {
        self.refs -= 1;
        if (self.refs != 0) return;
        const allocator = self.allocator;
        self.deinit(allocator, heap);
        allocator.destroy(self);
    }

    /// For callers managing the outer allocation themselves. Prefer release
    /// for the owned pointer returned by compileSource or compileAst.
    pub noinline fn deinit(self: *Code, allocator: std.mem.Allocator, heap: *Heap) void {
        for (self.children) |child| child.release(heap);
        allocator.free(self.children);
        allocator.free(self.fused_plans);
        for (self.consts) |v| {
            heap.release(v);
        }
        allocator.free(self.consts);
        allocator.free(self.upvalues);
        allocator.free(self.move_flags);
        self.instructions.deinit(allocator);
        if (self.source.len != 0) allocator.free(self.source);
    }
};

pub fn compileAst(
    allocator: std.mem.Allocator,
    heap: *Heap,
    symbols: *SymbolTable,
    ast: *const Ast,
) KError!*Code {
    var comp = try Compiler.init(allocator, heap, symbols, ast, null, true, 0);
    defer comp.deinitTemporary();
    return comp.compileNodeToCode(ast.root);
}

pub fn compileSource(
    allocator: std.mem.Allocator,
    heap: *Heap,
    symbols: *SymbolTable,
    src: []const u8,
) KError!*Code {
    return compileLocated(allocator, heap, symbols, src, null, 0);
}

pub fn compileLocated(allocator: std.mem.Allocator, heap: *Heap, symbols: *SymbolTable, src: []const u8, failure: ?*u32, source_id: u32) KError!*Code {
    var ast = try ast_mod.parseLocated(allocator, src, failure, source_id);
    defer ast.deinit(allocator);
    var comp = try Compiler.init(allocator, heap, symbols, &ast, null, true, 0);
    defer comp.deinitTemporary();
    if (locations) comp.failure = failure;
    const code = try comp.compileNodeToCode(ast.root);
    if (locations) code.origin.source_id = source_id;
    return code;
}

const LocalSlot = struct {
    name: []const u8,
    reg: u8,
    initialized: bool = true,
};

const Compiler = struct {
    allocator: std.mem.Allocator,
    heap: *Heap,
    symbols: *SymbolTable,
    ast: *const Ast,
    parent: ?*Compiler,
    is_top_level: bool,
    arity: u8,

    offset: if (locations) u32 else void = if (locations) std.math.maxInt(u32) else {},
    failure: if (locations) ?*u32 else void = if (locations) null else {},
    insts: Instructions = .empty,
    consts: std.ArrayListUnmanaged(Value) = .empty,
    upvalues: std.ArrayListUnmanaged(UpvalueSpec) = .empty,
    children: std.ArrayListUnmanaged(*Code) = .empty,
    fused_plans: std.ArrayListUnmanaged(FusedPlan) = .empty,
    locals: std.ArrayListUnmanaged(LocalSlot) = .empty,

    next_reg: u8 = 0,
    max_reg: u8 = 0,

    fn init(
        allocator: std.mem.Allocator,
        heap: *Heap,
        symbols: *SymbolTable,
        ast: *const Ast,
        parent: ?*Compiler,
        is_top_level: bool,
        arity: u8,
    ) KError!Compiler {
        return .{
            .allocator = allocator,
            .heap = heap,
            .symbols = symbols,
            .ast = ast,
            .parent = parent,
            .failure = if (!locations) {} else if (parent) |p| p.failure else null,
            .is_top_level = is_top_level,
            .arity = arity,
        };
    }

    noinline fn deinitTemporary(self: *Compiler) void {
        self.locals.deinit(self.allocator);
        // Any remaining partial state on error path:
        for (self.children.items) |child| child.release(self.heap);
        self.children.deinit(self.allocator);
        self.fused_plans.deinit(self.allocator);
        for (self.consts.items) |v| {
            self.heap.release(v);
        }
        self.consts.deinit(self.allocator);
        self.upvalues.deinit(self.allocator);
        self.insts.deinit(self.allocator);
    }

    noinline fn allocReg(self: *Compiler) KError!u8 {
        if (self.next_reg >= 250) return error.Domain;
        const r = self.next_reg;
        self.next_reg += 1;
        if (self.next_reg > self.max_reg) self.max_reg = self.next_reg;
        return r;
    }

    fn freeRegTo(self: *Compiler, mark: u8) void {
        self.next_reg = mark;
    }

    noinline fn declareLocal(self: *Compiler, name: []const u8) KError!u8 {
        return self.declareLocalInit(name, true);
    }

    noinline fn declareLocalInit(self: *Compiler, name: []const u8, initialized: bool) KError!u8 {
        for (self.locals.items) |*slot| {
            if (std.mem.eql(u8, slot.name, name)) {
                if (initialized) slot.initialized = true;
                return slot.reg;
            }
        }
        const r = try self.allocReg();
        try self.locals.append(self.allocator, .{ .name = name, .reg = r, .initialized = initialized });
        return r;
    }

    noinline fn findLocal(self: *const Compiler, name: []const u8) ?u8 {
        for (self.locals.items) |slot| {
            if (slot.initialized and std.mem.eql(u8, slot.name, name)) return slot.reg;
        }
        return null;
    }

    noinline fn findLocalSlotMut(self: *Compiler, name: []const u8) ?*LocalSlot {
        for (self.locals.items) |*slot| {
            if (std.mem.eql(u8, slot.name, name)) return slot;
        }
        return null;
    }

    noinline fn resolveUpvalue(self: *Compiler, name: []const u8) KError!?u8 {
        const par = self.parent orelse return null;
        if (par.is_top_level) return null;
        if (par.findLocal(name)) |local_reg| {
            return try self.addUpvalue(.{ .is_local = true, .index = local_reg });
        }
        if (try par.resolveUpvalue(name)) |up_idx| {
            return try self.addUpvalue(.{ .is_local = false, .index = up_idx });
        }
        return null;
    }

    noinline fn addUpvalue(self: *Compiler, spec: UpvalueSpec) KError!u8 {
        for (self.upvalues.items, 0..) |existing, i| {
            if (existing.is_local == spec.is_local and existing.index == spec.index) {
                return @intCast(i);
            }
        }
        if (self.upvalues.items.len >= 250) return error.Domain;
        const idx: u8 = @intCast(self.upvalues.items.len);
        try self.upvalues.append(self.allocator, spec);
        return idx;
    }

    /// Consumes v on both success and failure. Compiler cleanup owns registered constants.
    noinline fn addConst(self: *Compiler, v: Value) KError!u16 {
        errdefer self.heap.release(v);
        if (self.consts.items.len >= std.math.maxInt(u16)) return error.Domain;
        const idx: u16 = @intCast(self.consts.items.len);
        try self.consts.append(self.allocator, v);
        return idx;
    }

    noinline fn emit(self: *Compiler, inst: Inst) KError!u32 {
        const pc: u32 = @intCast(self.insts.len);
        try self.insts.append(self.allocator, if (locations) .{ .inst = inst, .offset = self.offset } else .{ .inst = inst });
        return pc;
    }

    noinline fn patchJump(self: *Compiler, jump_pc: u32, target_pc: u32) KError!void {
        const diff: i64 = @as(i64, target_pc) - @as(i64, jump_pc) - 1;
        const off = std.math.cast(i16, diff) orelse return error.Domain;
        const orig = self.insts.items(.inst)[jump_pc];
        self.insts.items(.inst)[jump_pc] = Inst.withI16(orig.op, orig.dst, off);
    }

    noinline fn buildDottedSymArray(self: *Compiler, name: []const u8) KError!Value {
        var count: usize = 1;
        for (name) |c| {
            if (c == '.') count += 1;
        }
        const arr = try array_mod.initDense(self.heap, .sym, count);
        errdefer self.heap.release(arr);
        const dense: *heap_mod.DenseHeader = @fieldParentPtr("header", arr.asObj());
        const syms = dense.payloadMut(.sym);
        var it = std.mem.splitScalar(u8, name, '.');
        var k: usize = 0;
        while (it.next()) |seg| {
            syms[k] = try self.symbols.intern(seg);
            k += 1;
        }
        return arr;
    }

    noinline fn predeclareLocalAssigns(self: *Compiler, idx: NodeIdx) KError!void {
        if (idx == ast_mod.invalid_node) return;
        switch (self.ast.nodes.items[idx]) {
            .assign => |a| {
                const name = a.name.slice(self.ast.src);
                if (!a.is_global and a.compound_verb == null and std.mem.indexOfScalar(u8, name, '.') == null) {
                    _ = try self.declareLocalInit(name, false);
                }
                try self.predeclareLocalAssigns(a.rhs);
            },
            .lambda => {}, // nested lambda has its own scope
            .seq => |s| {
                for (self.ast.extraSlice(s.items_start, s.items_len)) |it| try self.predeclareLocalAssigns(it);
            },
            .cond => |c| {
                for (self.ast.extraSlice(c.branches_start, c.branches_len)) |b| try self.predeclareLocalAssigns(b);
            },
            .list => |l| {
                for (self.ast.extraSlice(l.items_start, l.items_len)) |it| try self.predeclareLocalAssigns(it);
            },
            .trace => |t| try self.predeclareLocalAssigns(t.rhs),
            .monad => |m| try self.predeclareLocalAssigns(m.rhs),
            .dyad => |d| {
                try self.predeclareLocalAssigns(d.lhs);
                try self.predeclareLocalAssigns(d.rhs);
            },
            .apply => |a| {
                try self.predeclareLocalAssigns(a.callee);
                for (self.ast.extraSlice(a.args_start, a.args_len)) |arg| try self.predeclareLocalAssigns(arg);
            },
            .index_assign => |a| {
                for (self.ast.extraSlice(a.args_start, a.args_len)) |arg| try self.predeclareLocalAssigns(arg);
                try self.predeclareLocalAssigns(a.rhs);
            },
            else => {},
        }
    }

    // A whole two-statement lambda with parameter operands is a closed
    // use-def chain. Never erase globals, traces, captures or reused indices.
    noinline fn localSum(self: *Compiler, root: NodeIdx, dst: u8) KError!bool {
        const nodes = self.ast.nodes.items;
        if (comptime @import("builtin").mode == .small) return false;
        if (self.is_top_level or nodes[root] != .seq or nodes[root].seq.items_len != 2) return false;
        const pair = self.ast.extraSlice(nodes[root].seq.items_start, 2);
        if (nodes[pair[0]] != .assign or nodes[pair[1]] != .apply) return false;
        const a = nodes[pair[0]].assign;
        const name = a.name.slice(self.ast.src);
        const call = nodes[pair[1]].apply;
        if (a.is_global or a.compound_verb != null or self.findLocal(name) != null or
            std.mem.indexOfScalar(u8, name, '.') != null or call.args_len != 1) return false;
        const group = nodes[a.rhs];
        if (group != .monad or group.monad.verb != .eq) return false;
        const g = self.matchFastGroup(call.callee, self.ast.extraSlice(call.args_start, 1)[0]) orelse return false;
        if (g.op != .fast_index_sum or nodes[g.k_node] != .ident or
            !std.mem.eql(u8, nodes[g.k_node].ident.slice(self.ast.src), name)) return false;
        const k = nodes[group.monad.rhs];
        const v = nodes[g.v_node];
        if (k != .ident or v != .ident) return false;
        const kr = self.findLocal(k.ident.slice(self.ast.src)) orelse return false;
        const vr = self.findLocal(v.ident.slice(self.ast.src)) orelse return false;
        _ = try self.emit(.{ .op = .fast_local_sum, .dst = dst, .a = vr, .b = kr });
        return true;
    }

    noinline fn compileNodeToCode(self: *Compiler, root: NodeIdx) KError!*Code {
        if (!self.is_top_level) {
            try self.predeclareLocalAssigns(root);
        }
        const dst = try self.allocReg();
        if (!try self.localSum(root, dst)) try self.compileExpr(root, dst);
        _ = try self.emit(.{ .op = .ret, .dst = dst, .a = 0, .b = 0 });

        const move_flags = try computeMoveFlags(self.allocator, self.insts.items(.inst), self.fused_plans.items, self.children.items);

        const out = self.allocator.create(Code) catch |err| {
            self.allocator.free(move_flags);
            return err;
        };
        out.* = .{
            .allocator = self.allocator,
            .instructions = .empty,
            .move_flags = move_flags,
            .consts = &.{},
            .upvalues = &.{},
            .children = &.{},
            .fused_plans = &.{},
            .arity = self.arity,
            .num_regs = self.max_reg,
        };
        errdefer out.release(self.heap);

        out.instructions = self.insts.toOwnedSlice();
        out.consts = try self.consts.toOwnedSlice(self.allocator);
        out.upvalues = try self.upvalues.toOwnedSlice(self.allocator);
        out.children = try self.children.toOwnedSlice(self.allocator);
        out.fused_plans = try self.fused_plans.toOwnedSlice(self.allocator);
        return out;
    }

    noinline fn compileExpr(self: *Compiler, idx: NodeIdx, dst: u8) KError!void {
        if (!locations) return self.lowerExpr(idx, dst);
        const saved = self.offset;
        defer self.offset = saved;
        self.offset = self.ast.offset(idx) orelse saved;
        errdefer if (self.failure) |f| {
            if (f.* == std.math.maxInt(u32)) f.* = self.offset;
        };
        return self.lowerExpr(idx, dst);
    }

    noinline fn lowerExpr(self: *Compiler, idx: NodeIdx, dst: u8) KError!void {
        const node = self.ast.nodes.items[idx];
        switch (node) {
            .nil_lit => {
                _ = try self.emit(.{ .op = .load_nil, .dst = dst, .a = 0, .b = 0 });
            },
            .empty_list => {
                const empty = try array_mod.initDense(self.heap, .val, 0);
                const ci = try self.addConst(empty);
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .int_lit => |v| {
                if (v >= std.math.minInt(i16) and v <= std.math.maxInt(i16)) {
                    _ = try self.emit(Inst.withI16(.load_int, dst, @intCast(v)));
                } else {
                    const val = try self.heap.intValue(v);
                    const ci = try self.addConst(val);
                    _ = try self.emit(Inst.withU16(.load_const, dst, ci));
                }
            },
            .float_lit => |f| {
                const ci = try self.addConst(Value.float(f));
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .float32_lit => |f| {
                const ci = try self.addConst(Value.float32(f));
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .bool_lit => |b| {
                const ci = try self.addConst(Value.fromBool(b));
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .char_lit => |c| {
                const ci = try self.addConst(Value.char(c));
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .bool_vec_lit => |tok| {
                const s = tok.slice(self.ast.src);
                const bit_len = s.len - 1; // strip trailing 'b' or 'B'
                if (s[bit_len] == 'B') {
                    // Uppercase `101B` -> integer vector `[1, 0, 1]` per K/Growler
                    const arr = try array_mod.initDense(self.heap, .i8, bit_len);
                    const ci = try self.addConst(arr);
                    const dense: *heap_mod.DenseHeader = @fieldParentPtr("header", arr.asObj());
                    const dst_i8 = dense.payloadMut(.i8);
                    for (0..bit_len) |i| dst_i8[i] = if (s[i] == '1') 1 else 0;
                    _ = try self.emit(Inst.withU16(.load_const, dst, ci));
                } else {
                    const arr = try array_mod.initDense(self.heap, .bit, bit_len);
                    const ci = try self.addConst(arr);
                    const dense: *heap_mod.DenseHeader = @fieldParentPtr("header", arr.asObj());
                    const words = dense.payloadMut(.bit);
                    for (0..bit_len) |i| {
                        if (s[i] == '1') array_mod.bitSet(words, i, true);
                    }
                    _ = try self.emit(Inst.withU16(.load_const, dst, ci));
                }
            },
            .bytes_lit => |tok| {
                const s = tok.slice(self.ast.src);
                const hex = s[2..]; // strip "0x"
                const byte_len = hex.len / 2;
                if (byte_len == 1) {
                    const b = std.fmt.parseInt(u8, hex[0..2], 16) catch return error.Parse;
                    const ci = try self.addConst(Value.char(b));
                    _ = try self.emit(Inst.withU16(.load_const, dst, ci));
                } else {
                    const arr = try array_mod.initDense(self.heap, .u8, byte_len);
                    const ci = try self.addConst(arr);
                    const dense: *heap_mod.DenseHeader = @fieldParentPtr("header", arr.asObj());
                    const dst_bytes = dense.payloadMut(.u8);
                    for (0..byte_len) |i| {
                        dst_bytes[i] = std.fmt.parseInt(u8, hex[i * 2 .. i * 2 + 2], 16) catch return error.Parse;
                    }
                    _ = try self.emit(Inst.withU16(.load_const, dst, ci));
                }
            },
            .string_lit => |tok| {
                const bytes = try ast_mod.unescapeString(self.allocator, tok.slice(self.ast.src));
                defer self.allocator.free(bytes);
                const arr = try array_mod.fromSlice(self.heap, .u8, bytes);
                const ci = try self.addConst(arr);
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .sym_lit => |tok| {
                const name = try ast_mod.parseSymbolName(self.allocator, tok.slice(self.ast.src));
                defer self.allocator.free(name);
                const sym_id = try self.symbols.intern(name);
                const ci = try self.addConst(Value.sym(sym_id));
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .num_vec_lit => |nv| {
                const arr = try self.buildNumVecConst(nv.tok_start, nv.tok_count, nv.is_float);
                const ci = try self.addConst(arr);
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .sym_vec_lit => |sv| {
                const arr = try array_mod.initDense(self.heap, .sym, sv.tok_count);
                const ci = try self.addConst(arr);
                const dense: *heap_mod.DenseHeader = @fieldParentPtr("header", arr.asObj());
                const dst_syms = dense.payloadMut(.sym);
                for (0..sv.tok_count) |i| {
                    const tok = self.ast.tokens[sv.tok_start + i];
                    const name = try ast_mod.parseSymbolName(self.allocator, tok.slice(self.ast.src));
                    defer self.allocator.free(name);
                    dst_syms[i] = try self.symbols.intern(name);
                }
                _ = try self.emit(Inst.withU16(.load_const, dst, ci));
            },
            .ident => |tok| {
                const name = tok.slice(self.ast.src);
                if (std.mem.indexOfScalar(u8, name, '.') != null) {
                    const path_arr = try self.buildDottedSymArray(name);
                    const ci = try self.addConst(path_arr);
                    const mark = self.next_reg;
                    defer self.freeRegTo(mark);
                    const r_path = try self.allocReg();
                    _ = try self.emit(Inst.withU16(.load_const, r_path, ci));
                    _ = try self.emit(.{ .op = .monad_verb, .dst = dst, .a = r_path, .b = @backingInt(VerbKind.dot) });
                    return;
                }
                try self.emitLoadVar(name, false, dst);
            },
            .verb => |v| {
                _ = try self.emit(.{
                    .op = .load_builtin,
                    .dst = dst,
                    .a = @backingInt(v.kind.toBuiltinId()),
                    .b = @intFromBool(v.forced_monad),
                });
            },
            .adverb_mod => |m| {
                const mark = self.next_reg;
                defer self.freeRegTo(mark);
                const base_reg = try self.allocReg();
                try self.compileExpr(m.base, base_reg);
                _ = try self.emit(.{ .op = .make_adverb, .dst = dst, .a = base_reg, .b = @backingInt(m.adverb) });
            },
            .trace => |t| {
                try self.compileExpr(t.rhs, dst);
                _ = try self.emit(.{ .op = .trace, .dst = 0, .a = dst, .b = 0 });
            },
            .monad => |m| {
                if (m.verb == .minus or m.verb == .percent) {
                    if (try self.tryCompileFused(idx, dst)) return;
                }
                const mark = self.next_reg;
                defer self.freeRegTo(mark);
                const rhs_reg = try self.allocReg();
                const inner = self.ast.nodes.items[m.rhs];
                if (@import("builtin").mode != .small and m.verb == .hash and inner == .monad and inner.monad.verb == .question) {
                    try self.compileExpr(inner.monad.rhs, rhs_reg);
                    _ = try self.emit(.{ .op = .fast_cardinality, .dst = dst, .a = rhs_reg, .b = 0 });
                    return;
                }
                try self.compileExpr(m.rhs, rhs_reg);
                _ = try self.emit(.{ .op = .monad_verb, .dst = dst, .a = rhs_reg, .b = @backingInt(m.verb) });
            },
            .dyad => |d| {
                if ((d.verb == .lt or d.verb == .gt) and try self.compileReduction(idx, dst, .contains, null)) return;
                // (?x)?x. Only combine two reads of the same plain name.
                if (d.verb == .question) {
                    const l = self.ast.nodes.items[d.lhs];
                    const r = self.ast.nodes.items[d.rhs];
                    if (l == .monad and l.monad.verb == .question and r == .ident) {
                        const x = self.ast.nodes.items[l.monad.rhs];
                        const name = r.ident.slice(self.ast.src);
                        if (x == .ident and std.mem.indexOfScalar(u8, name, '.') == null and std.mem.eql(u8, x.ident.slice(self.ast.src), name)) {
                            const mark = self.next_reg;
                            defer self.freeRegTo(mark);
                            const reg = try self.allocReg();
                            try self.compileExpr(d.rhs, reg);
                            _ = try self.emit(.{ .op = .fast_classify, .dst = dst, .a = reg, .b = 0 });
                            return;
                        }
                    }
                }
                if (d.verb == .at) {
                    if (try self.compileParquetGather(d.lhs, d.rhs, false, dst)) return;
                    if (self.matchWhereProject(idx)) |wp| {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        const base = try self.allocReg();
                        _ = try self.allocReg();
                        _ = try self.allocReg();
                        try self.compileExpr(wp.col, @intCast(base + 2));
                        try self.compileExpr(wp.mask, @intCast(base + 1));
                        try self.compileExpr(wp.arr, base);
                        _ = try self.emit(.{ .op = .fast_where_project, .dst = dst, .a = base, .b = 0 });
                        return;
                    }
                    if (self.matchIndexedWhere(idx)) |wm| {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        const x_reg = try self.allocReg();
                        const m_reg = try self.allocReg();
                        try self.compileExpr(wm.mask, m_reg);
                        try self.compileExpr(wm.arr, x_reg);
                        _ = try self.emit(.{ .op = .fast_where_index, .dst = dst, .a = x_reg, .b = m_reg });
                        return;
                    }
                }
                if (d.verb == .hash) {
                    const rhs_node = self.ast.nodes.items[d.rhs];
                    if (rhs_node == .monad and (rhs_node.monad.verb == .lt or rhs_node.monad.verb == .gt)) {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        // K evaluates RHS before LHS!
                        const x_reg = try self.allocReg();
                        const k_reg = try self.allocReg();
                        try self.compileExpr(rhs_node.monad.rhs, x_reg);
                        try self.compileExpr(d.lhs, k_reg);
                        _ = try self.emit(.{
                            .op = if (rhs_node.monad.verb == .lt) .fast_topk_asc else .fast_topk_desc,
                            .dst = dst,
                            .a = k_reg,
                            .b = x_reg,
                        });
                        return;
                    }
                }
                if (d.verb == .dollar) {
                    const lhs_node = self.ast.nodes.items[d.lhs];
                    if (lhs_node == .sym_lit) {
                        const s = lhs_node.sym_lit.slice(self.ast.src);
                        if (std.mem.eql(u8, s, "`f16") or std.mem.eql(u8, s, "`bf16")) {
                            const out_dt: DType = if (s.len == 4) .f16 else .bf16;
                            if (try self.tryCompileFusedOut(d.rhs, dst, out_dt)) return;
                        }
                    }
                }
                if (verbToFusedOp(d.verb) != null) {
                    if (try self.tryCompileFused(idx, dst)) return;
                }
                const mark = self.next_reg;
                defer self.freeRegTo(mark);
                // K evaluates RHS before LHS!
                const r_reg = try self.allocReg();
                const l_reg = try self.allocReg();
                try self.compileExpr(d.rhs, r_reg);
                try self.compileExpr(d.lhs, l_reg);
                try self.emitDyadVerb(d.verb, dst, l_reg, r_reg);
            },
            .left_proj => |p| {
                const mark = self.next_reg;
                defer self.freeRegTo(mark);
                const op_reg = try self.allocReg();
                const lhs_reg = try self.allocReg();
                try self.compileExpr(p.op, op_reg);
                try self.compileExpr(p.lhs, lhs_reg);
                _ = try self.emit(.{ .op = .make_left_proj, .dst = dst, .a = lhs_reg, .b = op_reg });
            },
            .compose => |c| {
                const mark = self.next_reg;
                defer self.freeRegTo(mark);
                const g_reg = try self.allocReg();
                const f_reg = try self.allocReg();
                try self.compileExpr(c.g, g_reg);
                try self.compileExpr(c.f, f_reg);
                _ = try self.emit(.{ .op = .make_compose, .dst = dst, .a = f_reg, .b = g_reg });
            },
            .apply => |a| {
                const args = self.ast.extraSlice(a.args_start, a.args_len);

                // Compile-time fast paths:
                // 0) Bounded 1-level AST fusion (`+/tanh exp (0.5*x)+y`, `exp z - |/ 'z`, etc.)
                // 1) `+/ (lhs * rhs)` -> zero-intermediate `fast_dot` (BLAS / SIMD dot!)
                // 2) `+/ x`, `+\ x`, `&/ x`, `&\ x`, `|/ x`, `|\ x` -> zero-alloc `fast_adverb_1`
                // 3) `#' =k` and `(+/'|&/'||/') v@=k` -> single-pass O(G)-memory grouped aggregation!
                if (args.len == 1) {
                    if (self.ast.nodes.items[a.callee] == .lambda) {
                        if (comptime @import("builtin").os.tag != .freestanding) {
                            if (try self.compilePairedSum(a.callee, args[0], dst)) return;
                        }
                        if (try self.compileReduction(args[0], dst, .filtered, a.callee)) return;
                    }
                    if (self.ast.nodes.items[args[0]] == .apply and self.isCountEach(a.callee)) {
                        if (try self.compileReduction(args[0], dst, .lengths, a.callee)) return;
                    }
                    if (try self.compileReduction(idx, dst, .contains, null)) return;
                    // Give a direct file projection priority over predicate fusion.
                    const adverb = self.matchFastAdverb1(a.callee);
                    if (adverb) |fast_op| {
                        if (fast_op == .sum_over or fast_op == .min_over or fast_op == .max_over) {
                            const op: ReductionOp = switch (fast_op) {
                                .sum_over => .sum,
                                .min_over => .min,
                                .max_over => .max,
                                else => unreachable,
                            };
                            if (try self.compileReduction(args[0], dst, op, null)) return;
                        }
                    }
                    if (try self.tryCompileFused(idx, dst)) return;
                    if (adverb) |fast_op| {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        if (fast_op == .sum_over) {
                            const arg_node = self.ast.nodes.items[args[0]];
                            if (arg_node == .dyad and arg_node.dyad.verb == .star) {
                                // Fused `+/(x[&m])*y[&m]` when both sides share the same plain mask ident `m`
                                if (self.matchIndexedWhere(arg_node.dyad.lhs)) |lm| {
                                    if (self.matchIndexedWhere(arg_node.dyad.rhs)) |rm| {
                                        const lm_node = self.ast.nodes.items[lm.mask];
                                        const rm_node = self.ast.nodes.items[rm.mask];
                                        if (lm_node == .ident and rm_node == .ident) {
                                            const lname = lm_node.ident.slice(self.ast.src);
                                            const rname = rm_node.ident.slice(self.ast.src);
                                            if (std.mem.eql(u8, lname, rname) and
                                                std.mem.indexOfScalar(u8, lname, '.') == null and
                                                !nodeHasSideEffect(self.ast, lm.arr) and
                                                !nodeHasSideEffect(self.ast, rm.arr))
                                            {
                                                const base = try self.allocReg();
                                                _ = try self.allocReg();
                                                _ = try self.allocReg();
                                                try self.compileExpr(rm.mask, @intCast(base + 2));
                                                try self.compileExpr(rm.arr, @intCast(base + 1));
                                                try self.compileExpr(lm.arr, base);
                                                _ = try self.emit(.{ .op = .fast_masked_dot, .dst = dst, .a = base, .b = 0 });
                                                return;
                                            }
                                        }
                                    }
                                }
                                const r_reg = try self.allocReg();
                                const l_reg = try self.allocReg();
                                try self.compileExpr(arg_node.dyad.rhs, r_reg);
                                try self.compileExpr(arg_node.dyad.lhs, l_reg);
                                _ = try self.emit(.{ .op = .fast_dot, .dst = dst, .a = l_reg, .b = r_reg });
                                return;
                            }
                            if (self.matchWhereProject(args[0])) |wp| {
                                const base = try self.allocReg();
                                _ = try self.allocReg();
                                _ = try self.allocReg();
                                try self.compileExpr(wp.col, @intCast(base + 2));
                                try self.compileExpr(wp.mask, @intCast(base + 1));
                                try self.compileExpr(wp.arr, base);
                                _ = try self.emit(.{ .op = .fast_where_project_sum, .dst = dst, .a = base, .b = 0 });
                                return;
                            }
                            if (self.matchIndexedWhere(args[0])) |wm| {
                                const m_reg = try self.allocReg();
                                const x_reg = try self.allocReg();
                                try self.compileExpr(wm.mask, m_reg);
                                try self.compileExpr(wm.arr, x_reg);
                                _ = try self.emit(.{ .op = .fast_masked_sum, .dst = dst, .a = x_reg, .b = m_reg });
                                return;
                            }
                        }
                        const arg_reg = try self.allocReg();
                        try self.compileExpr(args[0], arg_reg);
                        _ = try self.emit(.{ .op = .fast_adverb_1, .dst = dst, .a = arg_reg, .b = @backingInt(fast_op) });
                        return;
                    }
                    if (self.matchFastGroup(a.callee, args[0])) |fg| {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        if (fg.op == .fast_group_count and try self.compileReduction(fg.k_node, dst, .counts, null)) return;
                        const k_reg = try self.allocReg();
                        try self.compileExpr(fg.k_node, k_reg);
                        if (fg.op == .fast_group_count) {
                            _ = try self.emit(.{ .op = .fast_group_count, .dst = dst, .a = k_reg, .b = 0 });
                        } else {
                            const v_reg = try self.allocReg();
                            try self.compileExpr(fg.v_node, v_reg);
                            _ = try self.emit(.{ .op = fg.op, .dst = dst, .a = v_reg, .b = k_reg });
                        }
                        return;
                    }
                    if (try self.compileParquetGather(a.callee, args[0], true, dst)) return;
                    if (self.matchWhereProject(idx)) |wp| {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        const base = try self.allocReg();
                        _ = try self.allocReg();
                        _ = try self.allocReg();
                        try self.compileExpr(wp.col, @intCast(base + 2));
                        try self.compileExpr(wp.mask, @intCast(base + 1));
                        try self.compileExpr(wp.arr, base);
                        _ = try self.emit(.{ .op = .fast_where_project, .dst = dst, .a = base, .b = 0 });
                        return;
                    }
                    if (self.matchIndexedWhere(idx)) |wm| {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        const x_reg = try self.allocReg();
                        const m_reg = try self.allocReg();
                        try self.compileExpr(wm.mask, m_reg);
                        try self.compileExpr(wm.arr, x_reg);
                        _ = try self.emit(.{ .op = .fast_where_index, .dst = dst, .a = x_reg, .b = m_reg });
                        return;
                    }
                }
                if (args.len > 240) return error.Arity;
                const mark = self.next_reg;
                defer self.freeRegTo(mark);

                // Reserve contiguous window: `base = callee`, `base + 1 .. base + argc = args`
                const base = try self.allocReg();
                for (0..args.len) |_| _ = try self.allocReg();

                // Evaluate args right-to-left (K order), then callee
                var k: usize = args.len;
                while (k > 0) {
                    k -= 1;
                    try self.compileExpr(args[k], @intCast(base + 1 + k));
                }
                try self.compileExpr(a.callee, base);
                _ = try self.emit(.{ .op = .call, .dst = dst, .a = base, .b = @intCast(args.len) });
            },
            .list => |l| {
                const items = self.ast.extraSlice(l.items_start, l.items_len);
                if (items.len > 240) return error.Domain;
                const mark = self.next_reg;
                defer self.freeRegTo(mark);

                const base = try self.allocReg();
                for (1..items.len) |_| _ = try self.allocReg();
                // K evaluates list elements right-to-left
                var k: usize = items.len;
                while (k > 0) {
                    k -= 1;
                    try self.compileExpr(items[k], @intCast(base + k));
                }
                _ = try self.emit(.{ .op = .make_list, .dst = dst, .a = base, .b = @intCast(items.len) });
            },
            .seq => |s| {
                const items = self.ast.extraSlice(s.items_start, s.items_len);
                for (items, 0..) |it, i| {
                    if (i + 1 == items.len) {
                        try self.compileExpr(it, dst);
                    } else {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        const tmp = try self.allocReg();
                        try self.compileExpr(it, tmp);
                    }
                }
            },
            .cond => |c| {
                // Short-circuiting `$[c0; t0; c1; t1; ...; else]`
                const branches = self.ast.extraSlice(c.branches_start, c.branches_len);
                var end_jumps: std.ArrayListUnmanaged(u32) = .empty;
                defer end_jumps.deinit(self.allocator);

                var i: usize = 0;
                while (i + 1 < branches.len) : (i += 2) {
                    const mark = self.next_reg;
                    const cond_reg = try self.allocReg();
                    try self.compileExpr(branches[i], cond_reg);
                    self.freeRegTo(mark);

                    const jfalse_pc = try self.emit(Inst.withI16(.jmp_if_false, cond_reg, 0));
                    try self.compileExpr(branches[i + 1], dst);
                    const jend_pc = try self.emit(Inst.withI16(.jmp, 0, 0));
                    try end_jumps.append(self.allocator, jend_pc);
                    try self.patchJump(jfalse_pc, @intCast(self.insts.len));
                }
                if (i < branches.len) {
                    try self.compileExpr(branches[i], dst);
                } else {
                    _ = try self.emit(.{ .op = .load_nil, .dst = dst, .a = 0, .b = 0 });
                }
                const end_pc: u32 = @intCast(self.insts.len);
                for (end_jumps.items) |jpc| try self.patchJump(jpc, end_pc);
            },
            .assign => |a| {
                const name = a.name.slice(self.ast.src);
                const mark = self.next_reg;
                defer self.freeRegTo(mark);

                // Dotted namespace assignment: `a.b:1 2`, `a.b.c:1` -> `.[`a`b; (); :; 1 2]`
                if (std.mem.indexOfScalar(u8, name, '.') != null) {
                    const base = try self.allocReg();
                    const r_tgt = try self.allocReg();
                    const r_path = try self.allocReg();
                    const r_fn = try self.allocReg();
                    const r_rhs = try self.allocReg();
                    try self.compileExpr(a.rhs, r_rhs);
                    const path_syms = try self.buildDottedSymArray(name);
                    const ci_tgt = try self.addConst(path_syms);
                    _ = try self.emit(Inst.withU16(.load_const, r_tgt, ci_tgt));
                    const empty = try array_mod.initDense(self.heap, .val, 0);
                    const ci_empty = try self.addConst(empty);
                    _ = try self.emit(Inst.withU16(.load_const, r_path, ci_empty));
                    const fn_id = if (a.compound_verb) |cv| cv.toBuiltinId() else value_mod.BuiltinId.identity;
                    _ = try self.emit(.{ .op = .load_builtin, .dst = r_fn, .a = @backingInt(fn_id), .b = 0 });
                    _ = try self.emit(.{ .op = .load_builtin, .dst = base, .a = @backingInt(value_mod.BuiltinId.eval_string), .b = 0 });
                    _ = try self.emit(.{ .op = .call, .dst = dst, .a = base, .b = 4 });
                    return;
                }

                if (a.compound_verb) |cv| {
                    // `x op: rhs` -> load old x, eval rhs, compute `old op rhs`, store!
                    const rhs_reg = try self.allocReg();
                    const old_reg = try self.allocReg();
                    try self.compileExpr(a.rhs, rhs_reg);
                    try self.emitLoadVar(name, a.is_global, old_reg);
                    try self.emitDyadVerb(cv, dst, old_reg, rhs_reg);
                } else {
                    try self.compileExpr(a.rhs, dst);
                }
                try self.emitStoreVar(name, a.is_global, dst);
            },
            .index_assign => |ia| {
                const args = self.ast.extraSlice(ia.args_start, ia.args_len);
                if (args.len == 0 or args.len > 16) return error.Unsupported;
                const name = ia.name.slice(self.ast.src);
                const is_dotted = std.mem.indexOfScalar(u8, name, '.') != null;

                // Dotted namespace or multi-axis global index assignment: `a.b[1]*:3`, `a[1;]:0` -> `.[tgt; path; fn; rhs]`
                if (is_dotted or (args.len >= 2 and (ia.is_global or self.is_top_level or self.findLocal(name) == null))) {
                    const mark = self.next_reg;
                    defer self.freeRegTo(mark);
                    const base = try self.allocReg();
                    const r_tgt = try self.allocReg();
                    const r_path = try self.allocReg();
                    const r_fn = try self.allocReg();
                    const r_rhs = try self.allocReg();
                    try self.compileExpr(ia.rhs, r_rhs);
                    if (args.len == 1) {
                        const tmp = try self.allocReg();
                        try self.compileExpr(args[0], tmp);
                        _ = try self.emit(.{ .op = .make_list, .dst = r_path, .a = tmp, .b = 1 });
                    } else {
                        const list_base = self.next_reg;
                        for (args) |arg_node| {
                            const ar = try self.allocReg();
                            try self.compileExpr(arg_node, ar);
                        }
                        _ = try self.emit(.{ .op = .make_list, .dst = r_path, .a = list_base, .b = @intCast(args.len) });
                    }
                    if (is_dotted) {
                        const path_syms = try self.buildDottedSymArray(name);
                        const ci_tgt = try self.addConst(path_syms);
                        _ = try self.emit(Inst.withU16(.load_const, r_tgt, ci_tgt));
                    } else {
                        const sym_id = try self.symbols.intern(name);
                        const ci_tgt = try self.addConst(Value.sym(sym_id));
                        _ = try self.emit(Inst.withU16(.load_const, r_tgt, ci_tgt));
                    }
                    const fn_id = if (ia.compound_verb) |cv| cv.toBuiltinId() else value_mod.BuiltinId.identity;
                    _ = try self.emit(.{ .op = .load_builtin, .dst = r_fn, .a = @backingInt(fn_id), .b = 0 });
                    _ = try self.emit(.{ .op = .load_builtin, .dst = base, .a = @backingInt(value_mod.BuiltinId.eval_string), .b = 0 });
                    _ = try self.emit(.{ .op = .call, .dst = dst, .a = base, .b = 4 });
                    return;
                }

                // Local variable index assignment inside lambda: `s[i]:v` or `a[1;]:0`
                if (!ia.is_global and !self.is_top_level) {
                    if (self.findLocal(name)) |local_reg| {
                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        const base = try self.allocReg();
                        const r_tgt = try self.allocReg();
                        const r_idx = try self.allocReg();
                        const r_fn = try self.allocReg();
                        const r_rhs = try self.allocReg();
                        try self.compileExpr(ia.rhs, r_rhs);
                        if (args.len == 1) {
                            try self.compileExpr(args[0], r_idx);
                        } else {
                            const list_base = self.next_reg;
                            for (args) |arg_node| {
                                const ar = try self.allocReg();
                                try self.compileExpr(arg_node, ar);
                            }
                            _ = try self.emit(.{ .op = .make_list, .dst = r_idx, .a = list_base, .b = @intCast(args.len) });
                        }
                        const fn_id = if (ia.compound_verb) |cv| cv.toBuiltinId() else value_mod.BuiltinId.identity;
                        _ = try self.emit(.{ .op = .load_builtin, .dst = r_fn, .a = @backingInt(fn_id), .b = 0 });
                        _ = try self.emit(.{ .op = .move, .dst = r_tgt, .a = local_reg, .b = 0 });
                        const amend_builtin = if (args.len == 1) value_mod.BuiltinId.apply else value_mod.BuiltinId.eval_string;
                        _ = try self.emit(.{ .op = .load_builtin, .dst = base, .a = @backingInt(amend_builtin), .b = 0 });
                        _ = try self.emit(.{ .op = .call, .dst = local_reg, .a = base, .b = 4 });
                        if (dst != local_reg) {
                            _ = try self.emit(.{ .op = .move, .dst = dst, .a = local_reg, .b = 0 });
                        }
                        return;
                    }
                }

                const sym_id = try self.symbols.intern(name);

                const mark = self.next_reg;
                defer self.freeRegTo(mark);
                // Pack: `base` = sym_id const, `base+1` = index, `base+2` = rhs
                const base = try self.allocReg();
                const idx_reg = try self.allocReg();
                const rhs_reg = try self.allocReg();
                const ci = try self.addConst(Value.sym(sym_id));
                _ = try self.emit(Inst.withU16(.load_const, base, ci));
                try self.compileExpr(ia.rhs, rhs_reg);
                try self.compileExpr(args[0], idx_reg);
                const cv_byte: u8 = if (ia.compound_verb) |cv| @backingInt(cv) + 1 else 0;
                _ = try self.emit(.{ .op = .index_assign, .dst = dst, .a = base, .b = cv_byte });
            },
            .lambda => |lam| {
                const arity: u8 = if (lam.explicit_params) @intCast(lam.params_len) else lam.implicit_arity;
                var child_comp = try Compiler.init(self.allocator, self.heap, self.symbols, self.ast, self, false, arity);
                defer child_comp.deinitTemporary();

                if (lam.explicit_params) {
                    const param_toks = self.ast.extraSlice(lam.params_start, lam.params_len);
                    for (param_toks) |tok_idx| {
                        const pname = self.ast.tokens[tok_idx].slice(self.ast.src);
                        _ = try child_comp.declareLocal(pname);
                    }
                } else {
                    const implicit_names = [_][]const u8{ "x", "y", "z" };
                    for (0..arity) |pi| {
                        _ = try child_comp.declareLocal(implicit_names[pi]);
                    }
                }

                const child_code = try child_comp.compileNodeToCode(lam.body);
                const child_idx: u16 = blk: {
                    errdefer child_code.release(self.heap);
                    if (lam.src_end > lam.src_start and lam.src_end <= self.ast.src.len) {
                        if (locations) {
                            child_code.source_start = lam.src_start;
                            child_code.origin = lam.origin;
                        }
                        child_code.source = try self.allocator.dupe(u8, self.ast.src[lam.src_start..lam.src_end]);
                    }
                    if (self.children.items.len >= std.math.maxInt(u16)) return error.Domain;
                    const idx_u16: u16 = @intCast(self.children.items.len);
                    try self.children.append(self.allocator, child_code);
                    break :blk idx_u16;
                };
                // Ownership of `child_code` is now held by `self.children`.
                _ = try self.emit(Inst.withU16(.make_closure, dst, child_idx));
            },
        }
    }

    noinline fn matchFastAdverb1(self: *const Compiler, callee_idx: NodeIdx) ?FastAdverbOp {
        const node = self.ast.nodes.items[callee_idx];
        if (node != .adverb_mod) return null;
        const base = self.ast.nodes.items[node.adverb_mod.base];
        if (base != .verb) return null;
        return switch (node.adverb_mod.adverb) {
            .over => switch (base.verb.kind) {
                .plus => .sum_over,
                .amp => .min_over,
                .pipe => .max_over,
                else => null,
            },
            .scan => switch (base.verb.kind) {
                .plus => .sum_scan,
                .amp => .min_scan,
                .pipe => .max_scan,
                else => null,
            },
            else => null,
        };
    }

    const IndexedWhereMatch = struct {
        arr: NodeIdx,
        mask: NodeIdx,
    };

    noinline fn matchIndexedWhere(self: *const Compiler, idx: NodeIdx) ?IndexedWhereMatch {
        const node = self.ast.nodes.items[idx];
        if (node == .dyad and node.dyad.verb == .at) {
            const rhs = self.ast.nodes.items[node.dyad.rhs];
            if (rhs == .monad and rhs.monad.verb == .amp) {
                return .{ .arr = node.dyad.lhs, .mask = rhs.monad.rhs };
            }
        } else if (node == .apply) {
            const sub_args = self.ast.extraSlice(node.apply.args_start, node.apply.args_len);
            if (sub_args.len == 1) {
                const idx_node = self.ast.nodes.items[sub_args[0]];
                if (idx_node == .monad and idx_node.monad.verb == .amp) {
                    return .{ .arr = node.apply.callee, .mask = idx_node.monad.rhs };
                }
            }
        }
        return null;
    }

    const WhereProjectMatch = struct {
        arr: NodeIdx,
        mask: NodeIdx,
        col: NodeIdx,
    };

    noinline fn matchWhereProject(self: *const Compiler, idx: NodeIdx) ?WhereProjectMatch {
        const node = self.ast.nodes.items[idx];
        if (node == .dyad and node.dyad.verb == .at) {
            if (self.matchIndexedWhere(node.dyad.lhs)) |wm| {
                return .{ .arr = wm.arr, .mask = wm.mask, .col = node.dyad.rhs };
            }
        } else if (node == .apply) {
            const sub_args = self.ast.extraSlice(node.apply.args_start, node.apply.args_len);
            if (sub_args.len == 1) {
                if (self.matchIndexedWhere(node.apply.callee)) |wm| {
                    return .{ .arr = wm.arr, .mask = wm.mask, .col = sub_args[0] };
                }
            }
        }
        return null;
    }

    const FastGroupMatch = struct {
        op: Opcode,
        v_node: NodeIdx,
        k_node: NodeIdx,
    };

    noinline fn matchesColumn(self: *const Compiler, idx: NodeIdx, name: []const u8) bool {
        const node = self.ast.nodes.items[idx];
        if (node != .apply or node.apply.args_len != 1) return false;
        const obj = self.ast.nodes.items[node.apply.callee];
        const key = self.ast.nodes.items[self.ast.extraSlice(node.apply.args_start, 1)[0]];
        return obj == .ident and std.mem.eql(u8, obj.ident.slice(self.ast.src), "x") and
            key == .sym_lit and std.mem.eql(u8, key.sym_lit.slice(self.ast.src), name);
    }

    // Only an immediate, single-use lambda. A stored table can be observed
    // afterwards. Retain the lambda for rebinding and unsupported layouts.
    noinline fn compilePairedSum(self: *Compiler, callee: NodeIdx, arg: NodeIdx, dst: u8) KError!bool {
        @branchHint(.cold);
        const nodes = self.ast.nodes.items;
        const func = nodes[callee];
        const read = nodes[arg];
        if (func != .lambda or func.lambda.explicit_params or func.lambda.implicit_arity != 1 or read != .apply or read.apply.args_len != 2) return false;
        const reader = nodes[read.apply.callee];
        if (reader != .ident or !std.mem.eql(u8, reader.ident.slice(self.ast.src), "readparquet") or self.isLexicalVar("readparquet")) return false;
        const args = self.ast.extraSlice(read.apply.args_start, 2);
        const cols = nodes[args[1]];
        if (cols != .sym_vec_lit or cols.sym_vec_lit.tok_count != 2) return false;
        const names = self.ast.tokens[cols.sym_vec_lit.tok_start..][0..2];
        const body = nodes[func.lambda.body];
        if (body != .apply or body.apply.args_len != 1) return false;
        const operand = self.ast.extraSlice(body.apply.args_start, 1)[0];
        var threshold: ?NodeIdx = null;
        if (self.matchFastGroup(body.apply.callee, operand)) |g| {
            if (g.op != .fast_group_sum or !self.matchesColumn(g.k_node, names[0].slice(self.ast.src)) or
                !self.matchesColumn(g.v_node, names[1].slice(self.ast.src))) return false;
        } else {
            if (self.matchFastAdverb1(body.apply.callee) != .sum_over) return false;
            const where = self.matchIndexedWhere(operand) orelse return false;
            const cmp = nodes[where.mask];
            if (cmp != .dyad or cmp.dyad.verb != .gt or !self.matchesColumn(cmp.dyad.lhs, names[0].slice(self.ast.src)) or !self.matchesColumn(where.arr, names[1].slice(self.ast.src))) return false;
            switch (nodes[cmp.dyad.rhs]) {
                .int_lit => |i| if (i == value_mod.int_null) return false,
                .float_lit => |f| if (!std.math.isFinite(f)) return false,
                else => return false,
            }
            threshold = cmp.dyad.rhs;
        }
        const call = ReductionCall{ .op = if (threshold != null) .paired else .grouped_sum, .argc = 2 };
        const mark = self.next_reg;
        defer self.freeRegTo(mark);
        const base = try self.allocReg();
        for (1..call.registers()) |_| _ = try self.allocReg();
        try self.compileExpr(args[1], base + 2);
        try self.compileExpr(args[0], base + 1);
        try self.compileExpr(read.apply.callee, base);
        if (threshold) |t| try self.compileExpr(t, base + 3);
        try self.compileExpr(callee, base + (call.registers() - 1));
        _ = try self.emit(.{ .op = .fast_reduce, .dst = dst, .a = base, .b = @bitCast(call) });
        return true;
    }

    noinline fn isX(self: *const Compiler, idx: NodeIdx) bool {
        const node = self.ast.nodes.items[idx];
        return node == .ident and std.mem.eql(u8, node.ident.slice(self.ast.src), "x");
    }

    const Projection = struct { reader: NodeIdx, args: []const NodeIdx };

    noinline fn directParquet(self: *const Compiler, idx: NodeIdx) ?Projection {
        if (comptime @import("builtin").os.tag == .freestanding) return null;
        const inner = self.ast.nodes.items[idx];
        if (inner != .apply or inner.apply.args_len == 0 or inner.apply.args_len > 5) return null;
        const name = self.ast.nodes.items[inner.apply.callee];
        if (name != .ident or !std.mem.eql(u8, name.ident.slice(self.ast.src), "readparquet") or self.isLexicalVar("readparquet")) return null;
        return .{ .reader = inner.apply.callee, .args = self.ast.extraSlice(inner.apply.args_start, inner.apply.args_len) };
    }

    noinline fn projection(self: *const Compiler, idx: NodeIdx) ?Projection {
        const outer = self.ast.nodes.items[idx];
        if (outer != .apply or outer.apply.args_len != 1) return null;
        const p = self.directParquet(outer.apply.callee) orelse return null;
        if (p.args.len < 2) return null;
        const col = self.ast.nodes.items[p.args[1]];
        const key = self.ast.nodes.items[self.ast.extraSlice(outer.apply.args_start, 1)[0]];
        if (col != .sym_lit or key != .sym_lit or !std.mem.eql(u8, col.sym_lit.slice(self.ast.src), key.sym_lit.slice(self.ast.src))) return null;
        return p;
    }

    noinline fn compileParquetGather(self: *Compiler, target_idx: NodeIdx, sub_idx: NodeIdx, wrap_neg: bool, dst: u8) KError!bool {
        @branchHint(.cold);
        if (comptime @import("builtin").os.tag == .freestanding or @import("builtin").mode == .small) return false;
        const sub_node = self.ast.nodes.items[sub_idx];
        if (sub_node == .sym_lit or sub_node == .sym_vec_lit or sub_node == .nil_lit) return false;
        var op: ReductionOp = .gather_col;
        const p = self.projection(target_idx) orelse blk: {
            op = .gather_table;
            break :blk self.directParquet(target_idx) orelse return false;
        };
        const mark = self.next_reg;
        defer self.freeRegTo(mark);
        const call = ReductionCall{ .op = op, .argc = @intCast(p.args.len), .named = wrap_neg };
        const base = try self.allocReg();
        for (1..call.registers()) |_| _ = try self.allocReg();
        try self.compileExpr(sub_idx, base + 1 + @as(u8, call.argc));
        var n = p.args.len;
        while (n > 0) : (n -= 1) try self.compileExpr(p.args[n - 1], base + @as(u8, @intCast(n)));
        try self.compileExpr(p.reader, base);
        _ = try self.emit(.{ .op = .fast_reduce, .a = base, .dst = dst, .b = @bitCast(call) });
        return true;
    }

    noinline fn matchFields(self: *const Compiler, list: NodeIdx) ?Fields {
        @branchHint(.cold);
        const nodes = self.ast.nodes.items;
        const body = nodes[list];
        if (body != .list or body.list.items_len < 2 or body.list.items_len > 4) return null;
        var fields = Fields{ .len = @intCast(body.list.items_len) };
        for (self.ast.extraSlice(body.list.items_start, body.list.items_len), 0..) |field, i| {
            const item = nodes[field];
            const index: u8 = if (item == .monad and item.monad.verb == .hash and self.isX(item.monad.rhs)) 3 else blk: {
                if (item != .apply or item.apply.args_len != 1 or !self.isX(self.ast.extraSlice(item.apply.args_start, 1)[0])) return null;
                break :blk switch (self.matchFastAdverb1(item.apply.callee) orelse return null) {
                    .sum_over => 0,
                    .min_over => 1,
                    .max_over => 2,
                    else => return null,
                };
            };
            fields.mask |= @as(u4, 1) << @intCast(index);
            fields.order |= index << @intCast(2 * i);
        }
        return fields;
    }

    const Selection = struct { threshold: ?NodeIdx = null };

    noinline fn matchSelection(self: *const Compiler, idx: NodeIdx) ?Selection {
        const nodes = self.ast.nodes.items;
        const where = self.matchIndexedWhere(idx) orelse return null;
        if (!self.isX(where.arr)) return null;
        const mask = nodes[where.mask];
        if (mask == .dyad and mask.dyad.verb == .gt and self.isX(mask.dyad.lhs)) {
            const rhs = nodes[mask.dyad.rhs];
            if (rhs == .int_lit and rhs.int_lit != value_mod.int_null) return .{ .threshold = mask.dyad.rhs };
        } else if (mask == .monad and mask.monad.verb == .tilde) {
            const test_null = nodes[mask.monad.rhs];
            if (test_null == .monad and test_null.monad.verb == .caret and self.isX(test_null.monad.rhs)) return .{};
        }
        return null;
    }

    inline fn adverbBase(self: *const Compiler, idx: NodeIdx, kind: AdverbKind) ?NodeIdx {
        const node = self.ast.nodes.items[idx];
        if (node != .adverb_mod or node.adverb_mod.adverb != kind) return null;
        return node.adverb_mod.base;
    }

    noinline fn isCountEach(self: *const Compiler, idx: NodeIdx) bool {
        const base = self.ast.nodes.items[self.adverbBase(idx, .each) orelse return false];
        return base == .verb and base.verb.kind == .hash;
    }

    noinline fn adverbOnX(self: *const Compiler, idx: NodeIdx, kind: AdverbKind) ?NodeIdx {
        const nodes = self.ast.nodes.items;
        const call = nodes[idx];
        if (call != .apply or call.apply.args_len != 1 or !self.isX(self.ast.extraSlice(call.apply.args_start, 1)[0])) return null;
        return self.adverbBase(call.apply.callee, kind);
    }

    // Match 1 < {#("literal"\x)}'source, ({#("literal"\x)}'source) > 1,
    // {1 < #("literal"\x)}'source, or {(#("literal"\x)) > 1}'source.
    const Contains = struct { source: NodeIdx, each: NodeIdx, literal: NodeIdx };

    noinline fn matchSplitCountGT1(self: *const Compiler, idx: NodeIdx) ?NodeIdx {
        const nodes = self.ast.nodes.items;
        const cmp = nodes[idx];
        if (cmp != .dyad) return null;
        const count_idx = if (cmp.dyad.verb == .lt and nodes[cmp.dyad.lhs] == .int_lit and nodes[cmp.dyad.lhs].int_lit == 1)
            cmp.dyad.rhs
        else if (cmp.dyad.verb == .gt and nodes[cmp.dyad.rhs] == .int_lit and nodes[cmp.dyad.rhs].int_lit == 1)
            cmp.dyad.lhs
        else
            return null;
        const count = nodes[count_idx];
        if (count != .monad or count.monad.verb != .hash) return null;
        const literal = self.adverbOnX(count.monad.rhs, .scan) orelse return null;
        return if (nodes[literal] == .string_lit) literal else null;
    }

    noinline fn matchContains(self: *const Compiler, idx: NodeIdx) ?Contains {
        @branchHint(.cold);
        const nodes = self.ast.nodes.items;
        const body = nodes[idx];
        if (body == .apply and body.apply.args_len == 1) {
            const inner = nodes[self.adverbBase(body.apply.callee, .each) orelse return null];
            if (inner != .lambda or inner.lambda.explicit_params or inner.lambda.implicit_arity != 1) return null;
            const literal = self.matchSplitCountGT1(inner.lambda.body) orelse return null;
            return .{ .source = self.ast.extraSlice(body.apply.args_start, 1)[0], .each = body.apply.callee, .literal = literal };
        }
        if (body != .dyad) return null;
        const each_idx = if (body.dyad.verb == .lt and nodes[body.dyad.lhs] == .int_lit and nodes[body.dyad.lhs].int_lit == 1)
            body.dyad.rhs
        else if (body.dyad.verb == .gt and nodes[body.dyad.rhs] == .int_lit and nodes[body.dyad.rhs].int_lit == 1)
            body.dyad.lhs
        else
            return null;
        const each = nodes[each_idx];
        if (each != .apply or each.apply.args_len != 1) return null;
        const inner = nodes[self.adverbBase(each.apply.callee, .each) orelse return null];
        if (inner != .lambda or inner.lambda.explicit_params or inner.lambda.implicit_arity != 1) return null;
        const count = nodes[inner.lambda.body];
        if (count != .monad or count.monad.verb != .hash) return null;
        const literal = self.adverbOnX(count.monad.rhs, .scan) orelse return null;
        if (nodes[literal] != .string_lit) return null;
        return .{ .source = self.ast.extraSlice(each.apply.args_start, 1)[0], .each = each.apply.callee, .literal = literal };
    }

    noinline fn compileReduction(self: *Compiler, idx: NodeIdx, dst: u8, requested: ReductionOp, lambda: ?NodeIdx) KError!bool {
        @branchHint(.cold);
        const nodes = self.ast.nodes.items;
        var op = requested;
        const above = op == .sum and nodes[idx] == .dyad and nodes[idx].dyad.verb == .gt;
        var source = if (above) nodes[idx].dyad.lhs else idx;
        var fallback = lambda;
        var limit: ?NodeIdx = null;
        if (op == .contains) {
            const m = self.matchContains(idx) orelse return false;
            source = m.source;
            limit = m.literal;
            fallback = m.each;
        }
        // A selection is a separate, pure input transformation. Keep its
        // closure so unsupported sources execute the original two calls.
        var selection: ?NodeIdx = null;
        var threshold: ?NodeIdx = null;
        const arg = nodes[source];
        if (!above and requested != .contains and requested != .counts and arg == .apply and arg.apply.args_len == 1 and nodes[arg.apply.callee] == .lambda) sel: {
            const f = nodes[arg.apply.callee].lambda;
            if (f.explicit_params or f.implicit_arity != 1) break :sel;
            threshold = (self.matchSelection(f.body) orelse break :sel).threshold;
            selection = arg.apply.callee;
            source = self.ast.extraSlice(arg.apply.args_start, 1)[0];
        }
        const file = self.projection(source);
        if (op == .lengths and (file == null or selection != null)) return false;
        if (file == null and fallback == null and selection == null) return false;
        var fields = Fields{};
        var names: ?NodeIdx = null;
        if (above) {
            limit = nodes[idx].dyad.rhs;
            op = .above;
        }
        if (op != .lengths and lambda != null) {
            const f = nodes[lambda.?].lambda;
            if (f.explicit_params or f.implicit_arity != 1) return false;
            const body = nodes[f.body];
            if (body == .dyad and body.dyad.verb == .bang) {
                const keys = nodes[body.dyad.lhs];
                if (keys != .sym_vec_lit) return false;
                fields = self.matchFields(body.dyad.rhs) orelse return false;
                if (fields.len != keys.sym_vec_lit.tok_count) return false;
                names = body.dyad.lhs;
                op = .stats;
            } else if (file != null and self.matchContains(f.body) != null) {
                const m = self.matchContains(f.body).?;
                if (!self.isX(m.source)) return false;
                fallback = m.each;
                limit = m.literal;
                op = .contains;
            } else if (body == .list) {
                fields = self.matchFields(f.body) orelse return false;
                op = .stats;
            } else {
                if (body != .apply or body.apply.args_len != 1 or self.matchFastAdverb1(body.apply.callee) != .sum_over) return false;
                const input = self.ast.extraSlice(body.apply.args_start, 1)[0];
                limit = (self.matchSelection(input) orelse return false).threshold;
                if (limit == null) op = .valid;
            }
        }
        if (selection != null) {
            if (op == .stats) {
                op = .selected_stats;
            } else {
                const index: u2 = switch (op) {
                    .sum => 0,
                    .min => 1,
                    .max => 2,
                    else => return false,
                };
                fields = .{ .len = 1, .order = index, .mask = @as(u4, 1) << index };
                op = .selected_scalar;
            }
        }
        // For resident data a count is free. Keep a single distinct
        // reduction on its existing specialized path.
        if (file == null and op == .stats and @popCount(fields.mask & 7) < 2) return false;
        if (op != .contains) if (limit) |i| if (nodes[i] != .int_lit or nodes[i].int_lit == value_mod.int_null) return false;
        const mark = self.next_reg;
        defer self.freeRegTo(mark);
        const call = ReductionCall{ .op = op, .argc = if (file) |p| @intCast(p.args.len) else 0, .named = names != null };
        const base = try self.allocReg();
        for (1..call.registers()) |_| _ = try self.allocReg();
        const param = base + 1 + @as(u8, call.argc);
        if (limit) |i| try self.compileExpr(i, param);
        if (file) |p| {
            var n = p.args.len;
            while (n > 0) : (n -= 1) try self.compileExpr(p.args[n - 1], base + @as(u8, @intCast(n)));
            try self.compileExpr(p.reader, base);
        } else try self.compileExpr(source, base);
        if (op == .stats or op.selected()) _ = try self.emit(Inst.withI16(.load_int, param, @bitCast(fields)));
        if (selection) |sel| {
            if (threshold) |t| try self.compileExpr(t, param + 1) else _ = try self.emit(.{ .op = .load_nil, .dst = param + 1, .a = 0, .b = 0 });
            try self.compileExpr(sel, param + 2);
        }
        if (names) |keys| try self.compileExpr(keys, base + (call.registers() - 2));
        if (fallback) |l| try self.compileExpr(l, base + (call.registers() - 1));
        _ = try self.emit(.{ .op = .fast_reduce, .a = base, .dst = dst, .b = @bitCast(call) });
        return true;
    }

    noinline fn matchFastGroup(self: *const Compiler, callee_idx: NodeIdx, arg_idx: NodeIdx) ?FastGroupMatch {
        const inner_idx = self.adverbBase(callee_idx, .each) orelse return null;
        const inner = self.ast.nodes.items[inner_idx];
        const arg = self.ast.nodes.items[arg_idx];

        // `#' =k`
        if (inner == .verb and inner.verb.kind == .hash) {
            if (arg == .monad and arg.monad.verb == .eq) {
                return .{ .op = .fast_group_count, .v_node = ast_mod.invalid_node, .k_node = arg.monad.rhs };
            }
            return null;
        }

        // A composed count after unique, mapped over indexed vectors.
        if (@import("builtin").mode != .small and inner == .compose and arg == .dyad and arg.dyad.verb == .at) {
            const f = self.ast.nodes.items[inner.compose.f];
            const g = self.ast.nodes.items[inner.compose.g];
            if (f == .verb and f.verb.kind == .hash and g == .verb and g.verb.kind == .question)
                return .{ .op = .fast_index_distinct, .v_node = arg.dyad.lhs, .k_node = arg.dyad.rhs };
        }

        // `(+/'|&/'||/') v@=k` or `v[=k]`
        const base = self.ast.nodes.items[self.adverbBase(inner_idx, .over) orelse return null];
        if (base != .verb) return null;
        const op: Opcode = switch (base.verb.kind) {
            .plus => .fast_group_sum,
            .amp => .fast_group_min,
            .pipe => .fast_group_max,
            else => return null,
        };

        if (arg == .dyad and arg.dyad.verb == .at) {
            const rhs = self.ast.nodes.items[arg.dyad.rhs];
            if (rhs == .monad and rhs.monad.verb == .eq) {
                return .{ .op = op, .v_node = arg.dyad.lhs, .k_node = rhs.monad.rhs };
            }
            // Only @ uses non-wrapping indexing. Leave bracket calls alone.
            if (comptime @import("builtin").mode != .small) {
                const saved = rhs == .ident or (rhs == .monad and rhs.monad.verb == .dot);
                if (saved and !base.verb.forced_monad) return .{
                    .op = switch (op) {
                        .fast_group_sum => .fast_index_sum,
                        .fast_group_min => .fast_index_min,
                        else => .fast_index_max,
                    },
                    .v_node = arg.dyad.lhs,
                    .k_node = arg.dyad.rhs,
                };
            }
        } else if (arg == .apply) {
            const sub_args = self.ast.extraSlice(arg.apply.args_start, arg.apply.args_len);
            if (sub_args.len == 1) {
                const idx_node = self.ast.nodes.items[sub_args[0]];
                if (idx_node == .monad and idx_node.monad.verb == .eq) {
                    return .{ .op = op, .v_node = arg.apply.callee, .k_node = idx_node.monad.rhs };
                }
            }
        }
        return null;
    }

    noinline fn isLexicalVar(self: *const Compiler, name: []const u8) bool {
        var cur: ?*const Compiler = self;
        while (cur) |c| {
            if (c.is_top_level) return false;
            if (c.findLocal(name) != null) return true;
            cur = c.parent;
        }
        return false;
    }

    fn tryCompileFused(self: *Compiler, root_idx: NodeIdx, dst: u8) KError!bool {
        return self.tryCompileFusedOut(root_idx, dst, .f32);
    }

    noinline fn tryCompileFusedOut(self: *Compiler, root_idx: NodeIdx, dst: u8, out_dt: DType) KError!bool {
        if (self.fused_plans.items.len >= 255) return false;

        var reduce: FusedReduce = .none;
        var expr_idx: NodeIdx = root_idx;
        const root_node = self.ast.nodes.items[root_idx];

        if (root_node == .apply) {
            const args = self.ast.extraSlice(root_node.apply.args_start, root_node.apply.args_len);
            if (args.len != 1) return false;
            if (self.matchFastAdverb1(root_node.apply.callee)) |fop| {
                if (out_dt != .f32) return false;
                reduce = switch (fop) {
                    .sum_over => .sum,
                    .min_over => .min,
                    .max_over => .max,
                    else => return false,
                };
                expr_idx = args[0];
            } else {
                // Only fuse `.apply` roots that are direct global math calls (`exp`, `tanh`, etc.)
                const callee_node = self.ast.nodes.items[root_node.apply.callee];
                if (callee_node != .ident) return false;
                const cname = callee_node.ident.slice(self.ast.src);
                if (matchMathBuiltinName(cname) == null or self.isLexicalVar(cname)) return false;
            }
        } else if (out_dt != .f32) {
            switch (root_node) {
                .dyad => |d| if (verbToFusedOp(d.verb) == null) return false,
                .monad => |m| if (m.verb != .minus and m.verb != .percent) return false,
                else => return false,
            }
        }

        var builder = FusedBuilder{ .comp = self };
        builder.plan.reduce = reduce;
        builder.plan.out_dtype = out_dt;

        // First try boolean multi-predicate fusion (`&`/`|` over `<`/`>`/`=` comparisons, optional `+/`)
        if (out_dt == .f32 and (reduce == .none or reduce == .sum)) {
            if (builder.isBoolPredCandidate(expr_idx)) {
                if (builder.lowerPredBool(expr_idx) != null) {
                    const pred_ops: u8 = builder.op_count + @as(u8, @intFromBool(reduce != .none));
                    if (pred_ops >= 2 and builder.op_count >= 1 and builder.plan.num_inputs >= 1) {
                        builder.plan.is_bool_pred = true;
                        builder.plan.computeHash();
                        const plan_idx: u8 = @intCast(self.fused_plans.items.len);
                        try self.fused_plans.append(self.allocator, builder.plan);

                        const mark = self.next_reg;
                        defer self.freeRegTo(mark);
                        const num_in: usize = builder.plan.num_inputs;
                        const base = try self.allocReg();
                        for (1..num_in) |_| _ = try self.allocReg();
                        for (0..num_in) |ii| {
                            try self.compileExpr(builder.input_nodes[ii], @intCast(base + ii));
                        }
                        _ = try self.emit(.{ .op = .fast_fused, .dst = dst, .a = base, .b = plan_idx });
                        return true;
                    }
                }
                builder = FusedBuilder{ .comp = self };
                builder.plan.reduce = reduce;
            }
        }

        const root_ni = builder.lowerNode(expr_idx) orelse return false;
        _ = root_ni;

        // Require at least 2 total ops (elementwise ops + optional reduction / downcast) and >= 1 runtime input.
        const total_ops: u8 = builder.op_count + @as(u8, @intFromBool(reduce != .none)) + @as(u8, @intFromBool(out_dt != .f32));
        if (total_ops < 2 or builder.op_count == 0 or builder.plan.num_inputs == 0) return false;

        if (out_dt != .f32) {
            builder.plan.out_cast_sym = try self.symbols.intern(if (out_dt == .f16) "f16" else "bf16");
        }

        // Keep bare `+/ (leaf * leaf)` on `fast_dot` (Apple Accelerate BLAS sdot/ddot & exact SIMD i32 dot).
        if (reduce == .sum and builder.op_count == 1 and builder.plan.nodes[builder.plan.node_count - 1].op == .mul) {
            return false;
        }

        // Intern symbol IDs for any global math names referenced so VM can guard against shadowing in O(1).
        const math_names = [_][]const u8{ "exp", "log", "sin", "cos", "tanh" };
        for (math_names, 0..) |mname, mi| {
            if ((builder.plan.math_mask & fusion_mod.mathBit(@intCast(mi))) != 0) {
                builder.plan.math_syms[mi] = try self.symbols.intern(mname);
            }
        }
        builder.plan.computeHash();

        const plan_idx: u8 = @intCast(self.fused_plans.items.len);
        try self.fused_plans.append(self.allocator, builder.plan);

        const mark = self.next_reg;
        defer self.freeRegTo(mark);

        const num_in: usize = builder.plan.num_inputs;
        const base = try self.allocReg();
        for (1..num_in) |_| _ = try self.allocReg();

        // Inputs were collected in exact K right-to-left evaluation order.
        for (0..num_in) |ii| {
            try self.compileExpr(builder.input_nodes[ii], @intCast(base + ii));
        }
        _ = try self.emit(.{ .op = .fast_fused, .dst = dst, .a = base, .b = plan_idx });
        return true;
    }

    const FusedBuilder = struct {
        comp: *const Compiler,
        plan: FusedPlan = .{},
        input_nodes: [fusion_mod.max_inputs]NodeIdx = undefined,
        input_ident_names: [fusion_mod.max_inputs]?[]const u8 = @splat(null),
        saw_non_ident_leaf: bool = false,
        op_count: u8 = 0,

        noinline fn pushNode(self: *FusedBuilder, node: fusion_mod.FusedNode) ?u8 {
            if (self.plan.node_count >= fusion_mod.max_nodes) return null;
            const ni = self.plan.node_count;
            self.plan.nodes[ni] = node;
            // Nodes are emitted in the same right-to-left order as fallback evaluation.
            if (node.op == .input) self.plan.last_input_node[node.a] = ni;
            self.plan.node_count += 1;
            return ni;
        }

        noinline fn pushConst(self: *FusedBuilder, v: f64, is_int: bool, is_f32: bool) ?u8 {
            if (self.plan.num_consts >= fusion_mod.max_nodes) return null;
            const ci = self.plan.num_consts;
            self.plan.consts[ci] = v;
            if (is_int) self.plan.const_is_int |= (@as(u16, 1) << @intCast(ci));
            if (is_f32) self.plan.const_is_f32 |= (@as(u16, 1) << @intCast(ci));
            self.plan.num_consts += 1;
            return self.pushNode(.{ .op = .const_f64, .a = ci, .b = 0 });
        }

        noinline fn addLeaf(self: *FusedBuilder, idx: NodeIdx) ?u8 {
            if (nodeHasSideEffect(self.comp.ast, idx)) return null;
            const node = self.comp.ast.nodes.items[idx];
            if (node == .ident) {
                const name = node.ident.slice(self.comp.ast.src);
                const is_plain = std.mem.indexOfScalar(u8, name, '.') == null;
                if (is_plain and !self.saw_non_ident_leaf) {
                    for (0..self.plan.num_inputs) |ii| {
                        if (self.input_ident_names[ii]) |existing| {
                            if (std.mem.eql(u8, existing, name)) {
                                return self.pushNode(.{ .op = .input, .a = @intCast(ii), .b = 0 });
                            }
                        }
                    }
                }
                if (self.plan.num_inputs >= fusion_mod.max_inputs) return null;
                const ii = self.plan.num_inputs;
                self.input_nodes[ii] = idx;
                self.input_ident_names[ii] = if (is_plain) name else null;
                if (!is_plain) self.saw_non_ident_leaf = true;
                self.plan.num_inputs += 1;
                return self.pushNode(.{ .op = .input, .a = ii, .b = 0 });
            }
            self.saw_non_ident_leaf = true;
            if (self.plan.num_inputs >= fusion_mod.max_inputs) return null;
            const ii = self.plan.num_inputs;
            self.input_nodes[ii] = idx;
            self.input_ident_names[ii] = null;
            self.plan.num_inputs += 1;
            return self.pushNode(.{ .op = .input, .a = ii, .b = 0 });
        }

        noinline fn lowerNode(self: *FusedBuilder, idx: NodeIdx) ?u8 {
            const node = self.comp.ast.nodes.items[idx];
            switch (node) {
                .float_lit => |f| return self.pushConst(f, false, false),
                .float32_lit => |f| return self.pushConst(@floatCast(f), false, true),
                .int_lit => |v| {
                    if (v != value_mod.int_null and v >= std.math.minInt(i32) and v <= std.math.maxInt(i32)) {
                        return self.pushConst(@floatFromInt(v), true, false);
                    }
                    return self.addLeaf(idx);
                },
                .dyad => |d| {
                    if (verbToFusedOp(d.verb)) |fop| {
                        // K evaluates RHS before LHS!
                        const r_ni = self.lowerNode(d.rhs) orelse return null;
                        const l_ni = self.lowerNode(d.lhs) orelse return null;
                        self.op_count += 1;
                        return self.pushNode(.{ .op = fop, .a = l_ni, .b = r_ni });
                    }
                    return self.addLeaf(idx);
                },
                .monad => |m| {
                    if (m.verb == .minus or m.verb == .percent) {
                        const r_ni = self.lowerNode(m.rhs) orelse return null;
                        self.op_count += 1;
                        if (m.verb == .percent) self.plan.has_transcendental = true;
                        return self.pushNode(.{
                            .op = if (m.verb == .minus) .neg else .sqrt,
                            .a = r_ni,
                            .b = 0,
                        });
                    }
                    return self.addLeaf(idx);
                },
                .apply => |a| {
                    const args = self.comp.ast.extraSlice(a.args_start, a.args_len);
                    if (args.len == 1) {
                        const callee = self.comp.ast.nodes.items[a.callee];
                        if (callee == .ident) {
                            const cname = callee.ident.slice(self.comp.ast.src);
                            if (matchMathBuiltinName(cname)) |mi| {
                                if (!self.comp.isLexicalVar(cname)) {
                                    const arg_ni = self.lowerNode(args[0]) orelse return null;
                                    self.op_count += 1;
                                    self.plan.math_mask |= fusion_mod.mathBit(mi);
                                    self.plan.has_transcendental = true;
                                    const fop: FusedOp = switch (mi) {
                                        0 => .exp,
                                        1 => .log,
                                        2 => .sin,
                                        3 => .cos,
                                        4 => .tanh,
                                        else => unreachable,
                                    };
                                    return self.pushNode(.{ .op = fop, .a = arg_ni, .b = 0 });
                                }
                            }
                        }
                    }
                    return self.addLeaf(idx);
                },
                .assign, .index_assign, .cond, .seq, .lambda => return null,
                else => return self.addLeaf(idx),
            }
        }

        fn isBoolPredCandidate(self: *const FusedBuilder, idx: NodeIdx) bool {
            const node = self.comp.ast.nodes.items[idx];
            if (node != .dyad) return false;
            return switch (node.dyad.verb) {
                .lt, .gt, .eq => true,
                .amp, .pipe => self.isBoolPredCandidate(node.dyad.lhs) or self.isBoolPredCandidate(node.dyad.rhs),
                else => false,
            };
        }

        noinline fn lowerPredAtom(self: *FusedBuilder, idx: NodeIdx) ?u8 {
            const node = self.comp.ast.nodes.items[idx];
            return switch (node) {
                .float_lit => |f| self.pushConst(f, false, false),
                .float32_lit => |f| self.pushConst(@floatCast(f), false, true),
                .int_lit => |v| if (v != value_mod.int_null and v >= std.math.minInt(i32) and v <= std.math.maxInt(i32))
                    self.pushConst(@floatFromInt(v), true, false)
                else
                    self.addLeaf(idx),
                .assign, .index_assign, .cond, .seq, .lambda => null,
                else => self.addLeaf(idx),
            };
        }

        noinline fn lowerPredBool(self: *FusedBuilder, idx: NodeIdx) ?u8 {
            const node = self.comp.ast.nodes.items[idx];
            if (node == .dyad) {
                const d = node.dyad;
                switch (d.verb) {
                    .amp, .pipe => {
                        const r_ni = self.lowerPredBool(d.rhs) orelse return null;
                        const l_ni = self.lowerPredBool(d.lhs) orelse return null;
                        self.op_count += 1;
                        return self.pushNode(.{ .op = if (d.verb == .amp) .min else .max, .a = l_ni, .b = r_ni });
                    },
                    .lt, .gt, .eq => {
                        // Keep the text comparison intact for the ordinary expression compiler.
                        if ((d.verb == .lt or d.verb == .gt) and self.comp.matchContains(idx) != null) return null;
                        const r_ni = self.lowerPredAtom(d.rhs) orelse return null;
                        const l_ni = self.lowerPredAtom(d.lhs) orelse return null;
                        self.op_count += 1;
                        const cop: FusedOp = switch (d.verb) {
                            .lt => .cmp_lt,
                            .gt => .cmp_gt,
                            .eq => .cmp_eq,
                            else => unreachable,
                        };
                        return self.pushNode(.{ .op = cop, .a = l_ni, .b = r_ni });
                    },
                    else => {},
                }
            }
            if (node == .assign or node == .index_assign or node == .cond or node == .seq or node == .lambda) return null;
            return self.addLeaf(idx);
        }
    };

    fn verbToFusedOp(verb: VerbKind) ?FusedOp {
        return switch (verb) {
            .plus => .add,
            .minus => .sub,
            .star => .mul,
            .percent => .div,
            .amp => .min,
            .pipe => .max,
            .caret => .fill,
            else => null,
        };
    }

    noinline fn matchMathBuiltinName(name: []const u8) ?u3 {
        if (std.mem.eql(u8, name, "exp")) return 0;
        if (std.mem.eql(u8, name, "log")) return 1;
        if (std.mem.eql(u8, name, "sin")) return 2;
        if (std.mem.eql(u8, name, "cos")) return 3;
        if (std.mem.eql(u8, name, "tanh")) return 4;
        return null;
    }

    noinline fn nodeHasSideEffect(ast: *const Ast, idx: NodeIdx) bool {
        if (idx == ast_mod.invalid_node) return false;
        return switch (ast.nodes.items[idx]) {
            .assign, .index_assign, .cond, .seq, .trace => true,
            .verb => |v| v.kind == .question,
            .monad => |m| m.verb == .question or nodeHasSideEffect(ast, m.rhs),
            .dyad => |d| d.verb == .question or nodeHasSideEffect(ast, d.lhs) or nodeHasSideEffect(ast, d.rhs),
            .apply => |a| blk: {
                if (nodeHasSideEffect(ast, a.callee)) break :blk true;
                for (ast.extraSlice(a.args_start, a.args_len)) |arg| {
                    if (nodeHasSideEffect(ast, arg)) break :blk true;
                }
                break :blk false;
            },
            .list => |l| blk: {
                for (ast.extraSlice(l.items_start, l.items_len)) |it| {
                    if (nodeHasSideEffect(ast, it)) break :blk true;
                }
                break :blk false;
            },
            .adverb_mod => |m| nodeHasSideEffect(ast, m.base),
            .left_proj => |p| nodeHasSideEffect(ast, p.lhs) or nodeHasSideEffect(ast, p.op),
            .compose => |c| nodeHasSideEffect(ast, c.f) or nodeHasSideEffect(ast, c.g),
            else => false,
        };
    }

    // Data and identifiers share session symbol IDs. Keep small operands direct.
    noinline fn emitGlobal(self: *Compiler, op: Opcode, reg: u8, id: u32) KError!void {
        if (id <= std.math.maxInt(u16)) {
            _ = try self.emit(Inst.withU16(op, reg, @intCast(id)));
        } else {
            const indirect: Opcode = if (op == .load_global) .load_global_const else .store_global_const;
            _ = try self.emit(Inst.withU16(indirect, reg, try self.addConst(Value.sym(id))));
        }
    }

    noinline fn emitLoadVar(self: *Compiler, name: []const u8, force_global: bool, dst: u8) KError!void {
        if (!force_global and !self.is_top_level) {
            if (self.findLocal(name)) |r| {
                if (r != dst) _ = try self.emit(.{ .op = .move, .dst = dst, .a = r, .b = 0 });
                return;
            }
            if (try self.resolveUpvalue(name)) |up_idx| {
                _ = try self.emit(.{ .op = .load_upval, .dst = dst, .a = up_idx, .b = 0 });
                return;
            }
        }
        try self.emitGlobal(.load_global, dst, try self.symbols.intern(name));
    }

    noinline fn emitStoreVar(self: *Compiler, name: []const u8, force_global: bool, src_reg: u8) KError!void {
        if (!force_global and !self.is_top_level) {
            if (self.findLocalSlotMut(name)) |slot| {
                slot.initialized = true;
                if (slot.reg != src_reg) _ = try self.emit(.{ .op = .move, .dst = slot.reg, .a = src_reg, .b = 0 });
                return;
            }
        }
        try self.emitGlobal(.store_global, src_reg, try self.symbols.intern(name));
    }

    noinline fn emitDyadVerb(self: *Compiler, verb: VerbKind, dst: u8, l_reg: u8, r_reg: u8) KError!void {
        const op: Opcode = switch (verb) {
            .plus => .add,
            .minus => .sub,
            .star => .mul,
            .percent => .div,
            .amp => .min,
            .pipe => .max,
            .lt => .less,
            .gt => .more,
            .eq => .equal,
            .comma => .concat,
            .hash => .take,
            .underscore => .drop,
            .dollar => .cast,
            .question => .find,
            .at => .at,
            .dot => .dot,
            .tilde => .match,
            .bang => .bang,
            .caret => .caret,
            .colon => {
                // Dyadic `:` returns right operand
                _ = try self.emit(.{ .op = .move, .dst = dst, .a = r_reg, .b = 0 });
                return;
            },
        };
        _ = try self.emit(.{ .op = op, .dst = dst, .a = l_reg, .b = r_reg });
    }

    noinline fn buildNumVecConst(self: *Compiler, tok_start: u32, tok_count: u32, is_float: bool) KError!Value {
        if (is_float) {
            const arr = try array_mod.initDense(self.heap, .f64, tok_count);
            errdefer self.heap.release(arr);
            const dense: *heap_mod.DenseHeader = @fieldParentPtr("header", arr.asObj());
            const dst = dense.payloadMut(.f64);
            for (0..tok_count) |i| {
                dst[i] = try ast_mod.parseFloatToken(self.ast.tokens[tok_start + i].slice(self.ast.src));
            }
            return arr;
        }

        var vals = try self.allocator.alloc(i64, tok_count);
        defer self.allocator.free(vals);
        var min_v: i64 = std.math.maxInt(i64);
        var max_v: i64 = std.math.minInt(i64);
        for (0..tok_count) |i| {
            const v = try ast_mod.parseIntToken(self.ast.tokens[tok_start + i].slice(self.ast.src));
            vals[i] = v;
            min_v = @min(min_v, v);
            max_v = @max(max_v, v);
        }

        const dt: DType = if (min_v >= std.math.minInt(i8) and max_v <= std.math.maxInt(i8))
            .i8
        else if (min_v >= std.math.minInt(i16) and max_v <= std.math.maxInt(i16))
            .i16
        else if (min_v >= std.math.minInt(i32) and max_v <= std.math.maxInt(i32))
            .i32
        else
            .i64;

        return switch (dt) {
            inline .i8, .i16, .i32, .i64 => |comptime_dt| blk: {
                const arr = try array_mod.initDense(self.heap, comptime_dt, tok_count);
                errdefer self.heap.release(arr);
                const dense: *heap_mod.DenseHeader = @fieldParentPtr("header", arr.asObj());
                const dst = dense.payloadMut(comptime_dt);
                for (vals, dst) |v, *d| d.* = @intCast(v);
                break :blk arr;
            },
            else => unreachable,
        };
    }
};

/// Single backward liveness pass computing `move_a`/`move_b` ownership transfer hints.
/// Tracks `make_closure` local captures explicitly so dead locals/parameters can also move in place!
noinline fn computeMoveFlags(allocator: std.mem.Allocator, insts: []const Inst, fused_plans: []const FusedPlan, children: []const *Code) KError![]u8 {
    const flags = try allocator.alloc(u8, insts.len);
    // Each backward step consumes its jump-target marker before writing
    // the final move flags. No separate target array is needed.
    @memset(flags, 0);
    for (insts, 0..) |inst, pc| {
        if (inst.op == .jmp or inst.op == .jmp_if_false) {
            const target: i64 = @as(i64, @intCast(pc)) + 1 + inst.imm16();
            if (target >= 0 and target < insts.len) {
                flags[@intCast(target)] = 1;
            }
        }
    }

    var next_group = false;
    var live: [256]bool = @splat(false);
    var pc: usize = insts.len;
    while (pc > 0) {
        pc -= 1;
        const inst = insts[pc];

        // Reuse is only possible across straight-line variable transfers.
        // A hint does not guarantee identity. The runtime verifies that.
        var keep: u8 = 0;
        if (comptime @import("builtin").mode != .small) switch (inst.op) {
            .fast_group_count, .fast_group_sum, .fast_group_min, .fast_group_max => {
                if (next_group) keep = MoveFlags.keep_groups;
                next_group = true;
            },
            .load_global, .load_upval, .store_global, .move, .load_global_const, .store_global_const => {},
            else => next_group = false,
        };
        const is_target = flags[pc] != 0;
        if (is_target) next_group = false;

        // Control-flow barrier: conservatively assume all regs may be live on another path.
        if (inst.op == .jmp or inst.op == .jmp_if_false) {
            flags[pc] = 0;
            @memset(&live, true);
            continue;
        }

        // Write kills `dst` (unless `dst` is also read by this instruction, handled below).
        if (writesDst(inst.op)) {
            live[inst.dst] = false;
        }

        var f: u8 = 0;
        switch (inst.op) {
            .trace => live[inst.a] = true,
            .move, .make_adverb, .monad_verb, .fast_adverb_1, .fast_classify, .fast_cardinality, .fast_group_count => {
                if (!live[inst.a]) f |= MoveFlags.move_a;
                live[inst.a] = true;
            },
            .add, .sub, .mul, .div, .min, .max, .less, .more, .equal, .concat, .take, .drop, .cast, .find, .at, .dot, .match, .bang, .caret, .make_left_proj, .make_compose, .fast_dot, .fast_group_sum, .fast_group_min, .fast_group_max, .fast_local_sum, .fast_index_sum, .fast_index_min, .fast_index_max, .fast_index_distinct, .fast_topk_asc, .fast_topk_desc, .fast_masked_sum, .fast_where_index => {
                if (inst.a != inst.b) {
                    if (!live[inst.a]) f |= MoveFlags.move_a;
                    if (!live[inst.b]) f |= MoveFlags.move_b;
                }
                live[inst.a] = true;
                live[inst.b] = true;
            },
            .store_global, .store_global_const, .ret => {
                if (!live[inst.dst]) f |= MoveFlags.move_a;
                live[inst.dst] = true;
            },
            .make_closure => {
                const child = children[inst.uimm16()];
                for (child.upvalues) |spec| {
                    if (spec.is_local) live[spec.index] = true;
                }
            },
            .call => {
                const count: usize = @as(usize, inst.b) + 1;
                for (0..count) |k| live[inst.a + k] = true;
            },
            .fast_fused => {
                const count: usize = fused_plans[inst.b].num_inputs;
                for (0..count) |k| live[inst.a + k] = true;
            },
            .make_list => {
                for (0..inst.b) |k| live[inst.a + k] = true;
            },
            .fast_reduce => {
                const file: ReductionCall = @bitCast(inst.b);
                for (0..file.registers()) |k| live[inst.a + k] = true;
            },
            .index_assign, .fast_masked_dot, .fast_where_project, .fast_where_project_sum => {
                live[inst.a] = true;
                live[inst.a + 1] = true;
                live[inst.a + 2] = true;
            },
            else => {},
        }
        flags[pc] = f | keep;

        if (is_target) {
            @memset(&live, true);
        }
    }
    return flags;
}

fn writesDst(op: Opcode) bool {
    return switch (op) {
        .nop, .trace, .store_global, .store_global_const, .jmp, .jmp_if_false, .ret => false,
        else => true,
    };
}

test "compiler emits fixed-width 32-bit register bytecode, fast_adverb_1, and liveness move bits" {
    const alloc = std.testing.allocator;
    var heap = Heap.init(alloc, 0);
    defer heap.deinit();
    var syms = try SymbolTable.init(alloc);
    defer syms.deinit();

    // `+/1 2 3*4 5 6` fuses at compile time into `load_const`, `load_const`, `fast_dot` (with move_a & move_b), `ret`
    const code = try compileSource(alloc, &heap, &syms, "+/1 2 3*4 5 6");
    defer code.release(&heap);
    try std.testing.expectEqual(@as(usize, 4), code.instructions.len);
    try std.testing.expectEqual(Opcode.fast_dot, code.instructions.items(.inst)[2].op);
    try std.testing.expectEqual(MoveFlags.move_a | MoveFlags.move_b, code.move_flags[2]);
    try std.testing.expectEqual(Opcode.ret, code.instructions.items(.inst)[3].op);
}

test "only unobservable local group assignments fuse" {
    if (comptime @import("builtin").mode == .small) return;
    var heap = Heap.init(std.testing.allocator, 0);
    defer heap.deinit();
    var syms = try SymbolTable.init(std.testing.allocator);
    defer syms.deinit();
    for ([_][]const u8{ "{g:=x;+/'y@g}", "{g:=x;(+/'y@g;g)}", "{g::=x;+/'y@g}", "{g:=x;+/'g@g}" }, 0..) |source, i| {
        const code = try compileSource(std.testing.allocator, &heap, &syms, source);
        defer code.release(&heap);
        const child = code.children[0];
        try std.testing.expectEqual(i == 0, child.instructions.items(.inst)[0].op == .fast_local_sum);
    }
}

test "jump targets block moves and target markers never escape as move flags" {
    const insts = [_]Inst{
        Inst.withI16(.jmp_if_false, 0, 1),
        Inst.withU16(.move, 1, 2),
        Inst.withU16(.nop, 0, 0),
        Inst.withI16(.jmp_if_false, 0, 0),
        Inst.withI16(.jmp, 0, 0),
        Inst.withU16(.ret, 1, 0),
    };
    const flags = try computeMoveFlags(std.testing.allocator, &insts, &.{}, &.{});
    defer std.testing.allocator.free(flags);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 0, MoveFlags.move_a }, flags);
}

test "sharded symbol arena growth and LIFO rollback across chunks" {
    var syms = try SymbolTable.init(std.testing.allocator);
    defer syms.deinit();
    var buf: [64]u8 = undefined;
    for (0..300) |i| {
        const s = try std.fmt.bufPrint(&buf, "base_sym_{d}_padding_for_chunk", .{i});
        const id = try syms.intern(s);
        try std.testing.expectEqualStrings(s, syms.nameOf(id));
    }
    const mark = syms.names.items.len;
    for (300..1500) |i| {
        const s = try std.fmt.bufPrint(&buf, "temp_sym_{d}_padding_across_slabs", .{i});
        _ = try syms.intern(s);
    }
    syms.rollback(mark);
    try std.testing.expectEqual(mark, syms.names.items.len);
    try std.testing.expect(syms.lookup("temp_sym_500_padding_across_slabs") == null);
    for (0..300) |i| {
        const s = try std.fmt.bufPrint(&buf, "base_sym_{d}_padding_for_chunk", .{i});
        try std.testing.expect(syms.lookup(s) != null);
    }
}
