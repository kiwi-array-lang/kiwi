const std = @import("std");
const lexer = @import("lexer.zig");
const ast_mod = @import("ast.zig");
const compile_mod = @import("compile.zig");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const table_mod = @import("table.zig");
const verbs_mod = @import("verbs.zig");
const adverbs_mod = @import("adverbs.zig");
const kernels = @import("kernels.zig");
const fusion_mod = @import("fusion.zig");
const blas_mod = @import("blas.zig");
const gpu_mod = @import("gpu.zig");
const morsel_mod = @import("morsel.zig");
const accounting = @import("accounting_allocator.zig");
const join = @import("join.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const BuiltinId = value_mod.BuiltinId;
const VerbKind = lexer.VerbKind;
const Opcode = compile_mod.Opcode;
const Inst = compile_mod.Inst;
const Code = compile_mod.Code;
const MoveFlags = compile_mod.MoveFlags;
const FastAdverbOp = compile_mod.FastAdverbOp;
const SymbolTable = compile_mod.SymbolTable;
const Heap = heap_mod.Heap;
const ObjHeader = heap_mod.ObjHeader;
const ClosureObj = heap_mod.ClosureObj;
const AdverbKind = heap_mod.AdverbKind;
const MorselPool = morsel_mod.MorselPool;

pub const max_reg_stack: usize = 4096;
pub const max_call_frames: usize = 64;

pub const NativeFn = *const fn (user_ctx: ?*anyopaque, vm: *Vm, args: []const Value) KError!Value;

/// Sentinel stored in empty slots of the dense `globals` array (non-heap, distinct from `Value.nil()`).
const unset_global = Value{ .raw = Value.bool_tag | Value.imm_nil_subtag | 0xdead };

const CallFrame = struct {
    code: *const Code,
    upvalues: []const Value,
    base: usize,
    needed: usize,
    pc: usize,
    ret_dst: u8,
};

pub const Vm = struct {
    location: if (ast_mod.locations) ?compile_mod.Location else void = if (ast_mod.locations) null else {},
    input: if (ast_mod.locations) []const u8 else void = if (ast_mod.locations) &.{} else {},

    allocator: std.mem.Allocator,
    heap: *Heap,
    symbols: *SymbolTable,
    trace_output: std.ArrayListUnmanaged(u8) = .empty,
    display_tables: bool = false,
    display_size: ?@import("table_display.zig").Size = null,
    trace_sink: ?*const fn ([]const u8) void = null,
    prng: ?@import("random.zig").Generator = null,
    pool: ?*MorselPool = null,
    gpu: ?*gpu_mod.GpuContext = null,
    gpu_mode: gpu_mod.GpuMode = .off,
    gpu_tried_init: bool = false,
    // A session can stream an immediate file projection. A null result
    // means the name was rebound and must be called normally.
    projected_reduction: ?*const fn (*Vm, Value, []const Value, compile_mod.ReductionOp, ?Value, ?Value) KError!?Value = null,
    default_math_fns: [5]?*const anyopaque = @splat(null),
    globals: std.ArrayListUnmanaged(Value) = .empty,
    cancelled: std.atomic.Value(bool) = .init(false),
    max_steps: u64 = 0, // 0 = unlimited
    steps: u64 = 0,

    // Bounded execution stack (heap-allocated once per Vm so Session stays small)
    regs: []Value,
    reg_top: usize = 0,
    call_depth: usize = 0,

    pub fn errorLocation(self: *const Vm) ?compile_mod.Location {
        return if (ast_mod.locations) self.location else null;
    }
    pub fn init(allocator: std.mem.Allocator, heap: *Heap, symbols: *SymbolTable) KError!Vm {
        const regs = try allocator.alloc(Value, max_reg_stack);
        @memset(regs, Value.nil());
        return .{
            .allocator = allocator,
            .heap = heap,
            .symbols = symbols,
            .regs = regs,
        };
    }

    pub fn displaySize(self: *const Vm) @import("table_display.zig").Size {
        return self.display_size orelse @import("table_display.zig").terminalSize();
    }

    pub fn flushTrace(self: *Vm) void {
        if (self.trace_sink) |send| {
            send(self.trace_output.items);
            self.trace_output.clearRetainingCapacity();
        }
    }

    pub fn deinit(self: *Vm) void {
        for (self.globals.items) |v| {
            if (v.raw != unset_global.raw) self.heap.release(v);
        }
        self.trace_output.deinit(self.allocator);
        self.globals.deinit(self.allocator);
        for (self.regs) |r| self.heap.release(r);
        self.allocator.free(self.regs);
        if (self.gpu) |g| {
            g.deinit();
            self.gpu = null;
        }
    }

    pub fn setGlobal(self: *Vm, sym_id: u32, val: Value) KError!void {
        const retained = self.heap.retain(val);
        errdefer self.heap.release(retained);
        const idx: usize = sym_id;
        if (idx >= self.globals.items.len) {
            const old_len = self.globals.items.len;
            try self.globals.resize(self.allocator, idx + 1);
            @memset(self.globals.items[old_len .. idx + 1], unset_global);
        }
        const prev = self.globals.items[idx];
        if (prev.raw != unset_global.raw) {
            self.heap.release(prev);
        }
        self.globals.items[idx] = retained;
    }

    pub inline fn getGlobal(self: *const Vm, sym_id: u32) ?Value {
        const idx: usize = sym_id;
        if (idx < self.globals.items.len) {
            const v = self.globals.items[idx];
            if (v.raw != unset_global.raw) return v;
        }
        return null;
    }

    pub fn ensureGpu(self: *Vm) ?*gpu_mod.GpuContext {
        if (self.gpu) |g| return g;
        if (self.gpu_mode == .off or self.gpu_tried_init) return null;
        self.gpu_tried_init = true;
        self.gpu = gpu_mod.GpuContext.init(self.allocator);
        if (self.gpu) |g| {
            if (self.gpu_mode == .metal) {
                // Explicit `--gpu` mode lowers dispatch thresholds so user benchmarks hit GPU readily.
                g.matmul_min_ops = 128 * 128 * 128;
                g.unary_min_len = 65_536;
            }
        }
        return self.gpu;
    }

    pub fn evalSource(self: *Vm, src: []const u8) KError!Value {
        return self.evalTagged(src, 0);
    }

    pub fn evalTagged(self: *Vm, src: []const u8, source_id: u32) KError!Value {
        if (self.call_depth == 0) self.trace_output.clearRetainingCapacity();
        const saved = self.input;
        if (ast_mod.locations) {
            self.location = null;
            self.input = src;
        }
        defer self.input = saved;
        try self.checkCancelled();
        var pos: u32 = std.math.maxInt(u32);
        const code = compile_mod.compileLocated(self.allocator, self.heap, self.symbols, src, if (ast_mod.locations) &pos else null, if (ast_mod.locations) source_id else 0) catch |err| {
            if (ast_mod.locations and pos <= src.len) self.location = compile_mod.Location.advance(.{ .source_id = source_id }, src[0..pos]);
            return err;
        };
        defer code.release(self.heap);
        self.steps = 0;
        return self.runCode(code, &.{}, &.{});
    }

    /// Executes `code` with `args` placed in registers `0..args.len` and captured `upvalues`.
    /// Uses an explicit call-frame stack for bytecode-to-bytecode calls (zero native recursion!).
    /// Returns an owned `Value` (caller must `heap.release`).
    pub fn runCode(self: *Vm, init_code: *const Code, init_args: []const Value, init_upvalues: []const Value) KError!Value {
        try self.checkCancelled();
        return self.runCodeOpts(init_code, init_args, init_upvalues, false);
    }

    noinline fn recordFailure(self: *Vm, code: *const Code, pc: usize) void {
        if (self.location == null and pc < code.instructions.len) {
            const src = if (code.source.len == 0) self.input else code.source;
            const relative = code.instructions.items(.offset)[pc] -% code.source_start;
            if (relative <= src.len) self.location = code.origin.advance(src[0..relative]);
        }
    }

    fn runCodeOpts(self: *Vm, init_code: *const Code, init_args: []const Value, init_upvalues: []const Value, move_arg0: bool) KError!Value {
        var moved0 = false;
        errdefer if (move_arg0 and !moved0 and init_args.len > 0) self.heap.release(init_args[0]);
        if (self.call_depth >= max_call_frames) return error.Domain;
        const init_needed: usize = @max(@as(usize, init_code.num_regs), @max(@as(usize, init_code.arity), init_args.len));
        if (self.reg_top + init_needed > self.regs.len) return error.Domain;

        const entry_reg_top = self.reg_top;
        const entry_call_depth = self.call_depth;

        var frames: [max_call_frames]CallFrame = undefined;
        var local_depth: usize = 0;

        var code: *const Code = init_code;
        var upvalues: []const Value = init_upvalues;
        var base: usize = entry_reg_top;
        var needed: usize = init_needed;
        self.reg_top = base + needed;
        self.call_depth = entry_call_depth + 1;

        errdefer {
            self.clearRegs(self.regs[entry_reg_top..self.reg_top]);
            self.reg_top = entry_reg_top;
            self.call_depth = entry_call_depth;
        }

        var frame = self.regs[base .. base + needed];
        for (init_args, 0..) |arg, i| {
            if (i < frame.len) {
                if (i == 0 and move_arg0) {
                    frame[0] = arg;
                    moved0 = true;
                } else {
                    frame[i] = self.heap.retain(arg);
                }
            }
        }

        var insts = code.instructions.items(.inst);
        if (insts.len == 0) {
            self.clearRegs(frame);
            self.reg_top = entry_reg_top;
            self.call_depth = entry_call_depth;
            return Value.nil();
        }

        var groups: verbs_mod.TableGroups = .{};
        defer groups.clear(self.heap);
        var pc: usize = 0;
        // Resolve only the innermost failing instruction, before releasing frames.
        errdefer if (ast_mod.locations) self.recordFailure(code, pc);

        // Labeled-switch threaded dispatch loop
        @setEvalBranchQuota(4000);
        dispatch: switch (insts[pc].op) {
            .nop => {
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .move => {
                const inst = insts[pc];
                const is_move = (code.move_flags[pc] & MoveFlags.move_a) != 0;
                const val = self.readReg(frame, inst.a, is_move);
                self.writeReg(frame, inst.dst, val);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .load_const => {
                const inst = insts[pc];
                const c = code.consts[inst.uimm16()];
                const val = self.heap.retain(c);
                self.writeReg(frame, inst.dst, val);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .load_int => {
                const inst = insts[pc];
                self.writeReg(frame, inst.dst, Value.inlineInt(inst.imm16()));
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .load_nil => {
                const inst = insts[pc];
                self.writeReg(frame, inst.dst, Value.nil());
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .load_builtin => {
                const inst = insts[pc];
                const bid: BuiltinId = @fromBackingInt(inst.a);
                const val = if (inst.b != 0) blk: {
                    const c = try self.heap.allocClosureForcedMonad(bid);
                    break :blk Value.closurePtr(&c.header);
                } else Value.builtin(bid);
                self.writeReg(frame, inst.dst, val);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .load_global, .load_global_const => {
                const inst = insts[pc];
                const id = if (inst.op == .load_global) inst.uimm16() else code.consts[inst.uimm16()].asSym();
                const g = self.getGlobal(id) orelse return error.Name;
                self.writeReg(frame, inst.dst, self.heap.retain(g));
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .store_global, .store_global_const => {
                const inst = insts[pc];
                const id = if (inst.op == .store_global) inst.uimm16() else code.consts[inst.uimm16()].asSym();
                try self.setGlobal(id, frame[inst.dst]);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .load_upval => {
                const inst = insts[pc];
                if (inst.a >= upvalues.len) return error.Internal;
                const uv = upvalues[inst.a];
                self.writeReg(frame, inst.dst, self.heap.retain(uv));
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .make_closure => {
                const inst = insts[pc];
                const child = code.children[inst.uimm16()];
                var cap_buf: [64]Value = undefined;
                if (child.upvalues.len > cap_buf.len) return error.Domain;
                for (child.upvalues, 0..) |spec, i| {
                    cap_buf[i] = if (spec.is_local) frame[spec.index] else upvalues[spec.index];
                }
                const clos = try self.heap.allocClosureBytecode(child, cap_buf[0..child.upvalues.len]);
                self.writeReg(frame, inst.dst, Value.closurePtr(&clos.header));
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .make_list => {
                const inst = insts[pc];
                const count: usize = inst.b;
                const list = try array_mod.initDense(self.heap, .val, count);
                const dense: *heap_mod.DenseHeader = @fieldParentPtr("header", list.asObj());
                const slots = dense.payloadMut(.val);
                for (0..count) |i| {
                    slots[i] = self.heap.retain(frame[inst.a + i]);
                }
                const tight = table_mod.tightenList(self.heap, list) catch |err| {
                    self.heap.release(list);
                    return err;
                };
                self.writeReg(frame, inst.dst, tight);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .make_adverb => {
                const inst = insts[pc];
                const adv: AdverbKind = @fromBackingInt(inst.b);
                const clos = try self.heap.allocClosureDerived(frame[inst.a], adv);
                self.writeReg(frame, inst.dst, Value.closurePtr(&clos.header));
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .make_left_proj => {
                const inst = insts[pc];
                const proj_args = [_]Value{ frame[inst.a], Value.nil() };
                const clos = try self.heap.allocClosureProjection(frame[inst.b], &proj_args);
                self.writeReg(frame, inst.dst, Value.closurePtr(&clos.header));
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .make_compose => {
                const inst = insts[pc];
                const clos = try self.heap.allocClosureComposition(frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, Value.closurePtr(&clos.header));
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_adverb_1 => {
                const inst = insts[pc];
                const fop: FastAdverbOp = @fromBackingInt(inst.b);
                const res = try self.evalFastAdverb1(fop, frame[inst.a]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_dot => {
                const inst = insts[pc];
                const res = try self.evalFastDot(frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_cardinality, .fast_classify => {
                const inst = insts[pc];
                const arg = frame[inst.a];
                const count = @import("builtin").mode != .small and inst.op == .fast_cardinality;
                const res = if (arg.isInt()) blk: {
                    // Scalar ? draws floats, including when only the count is observed.
                    const draws = try self.evalMonad(.question, arg);
                    defer self.heap.release(draws);
                    break :blk if (count) try self.evalMonad(.hash, draws) else try self.evalDyad(.question, draws, arg);
                } else if (count) try verbs_mod.cardinality(self.heap, arg) else try verbs_mod.classify(self.heap, arg);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_index_distinct => {
                const inst = insts[pc];
                const res = if (comptime @import("builtin").mode == .small) unreachable else try self.evalIndexedDistinct(frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_reduce, .fast_group_count, .fast_group_sum, .fast_group_min, .fast_group_max, .fast_index_sum, .fast_index_min, .fast_index_max => {
                const inst = insts[pc];
                const res = try self.evalGroup(inst, frame, &groups, code.move_flags[pc]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_topk_asc, .fast_topk_desc => {
                const inst = insts[pc];
                const res = try self.evalFastTopK(frame[inst.a], frame[inst.b], inst.op == .fast_topk_asc);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_masked_sum => {
                const inst = insts[pc];
                const res = try self.evalFastMaskedSum(frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_masked_dot => {
                const inst = insts[pc];
                const res = try self.evalFastMaskedDot(frame[inst.a], frame[inst.a + 1], frame[inst.a + 2]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_where_index => {
                const inst = insts[pc];
                const res = try self.evalFastWhereIndex(frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.a, Value.nil());
                self.writeReg(frame, inst.b, Value.nil());
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_where_project => {
                const inst = insts[pc];
                const inputs = frame[inst.a .. inst.a + 3];
                const res = try self.evalFastWhereProject(inputs[0], inputs[1], inputs[2]);
                self.finishInputs(frame, inst.dst, inputs, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_where_project_sum => {
                const inst = insts[pc];
                const inputs = frame[inst.a .. inst.a + 3];
                const res = try self.evalFastWhereProjectSum(inputs[0], inputs[1], inputs[2]);
                self.finishInputs(frame, inst.dst, inputs, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .fast_fused => {
                const inst = insts[pc];
                const plan = &code.fused_plans[inst.b];
                const inputs = frame[inst.a .. inst.a + plan.num_inputs];
                const res = try @call(.never_inline, Vm.evalFastFused, .{ self, plan, inputs });
                self.finishInputs(frame, inst.dst, inputs, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .jmp => {
                const off = insts[pc].imm16();
                const next_pc: i64 = @as(i64, @intCast(pc)) + 1 + off;
                pc = @intCast(next_pc);
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .jmp_if_false => {
                const inst = insts[pc];
                const truthy = try isTruthy(frame[inst.dst]);
                if (!truthy) {
                    const next_pc: i64 = @as(i64, @intCast(pc)) + 1 + inst.imm16();
                    pc = @intCast(next_pc);
                } else {
                    pc += 1;
                }
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .call => {
                const inst = insts[pc];
                try self.tick();
                const callee = frame[inst.a];
                const argc: usize = inst.b;
                const call_args = frame[inst.a + 1 .. inst.a + 1 + argc];
                // Fast flat-frame call for direct bytecode closures with exact arity & no elided holes
                if ((callee.raw & Value.tag_mask) == Value.closure_tag) {
                    const clos: *ClosureObj = @fieldParentPtr("header", callee.asHeapHeader());
                    if (clos.payload == .bytecode) {
                        const bc = clos.payload.bytecode;
                        const target: *const Code = bc.code;
                        const arity_ok = (argc == target.arity) or (argc == 1 and target.arity == 0);
                        if (arity_ok) {
                            var has_hole = false;
                            for (call_args) |ca| {
                                if (ca.isNil()) {
                                    has_hole = true;
                                    break;
                                }
                            }
                            if (!has_hole) {
                                if (self.call_depth >= max_call_frames or local_depth >= max_call_frames) return error.Domain;
                                const new_needed: usize = @max(@as(usize, target.num_regs), @max(@as(usize, target.arity), argc));
                                if (self.reg_top + new_needed > self.regs.len) return error.Domain;

                                frames[local_depth] = .{
                                    .code = code,
                                    .upvalues = upvalues,
                                    .base = base,
                                    .needed = needed,
                                    .pc = pc + 1,
                                    .ret_dst = inst.dst,
                                };
                                local_depth += 1;
                                const new_base = self.reg_top;
                                self.reg_top = new_base + new_needed;
                                self.call_depth += 1;
                                const new_frame = self.regs[new_base .. new_base + new_needed];
                                for (call_args, 0..) |ca, ci| {
                                    new_frame[ci] = self.heap.retain(ca);
                                }
                                code = target;
                                upvalues = bc.upvalues;
                                base = new_base;
                                needed = new_needed;
                                frame = new_frame;
                                insts = target.instructions.items(.inst);
                                pc = 0;
                                continue :dispatch insts[0].op;
                            }
                        }
                    }
                }
                const res = try self.callValue(callee, call_args);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .index_assign => {
                const inst = insts[pc];
                const sym_id = frame[inst.a].asSym();
                const idx_val = frame[inst.a + 1];
                const rhs_val = frame[inst.a + 2];
                const cv: ?VerbKind = if (inst.b == 0) null else @fromBackingInt(inst.b - 1);
                const res = try verbs_mod.evalIndexAssign(self, sym_id, idx_val, rhs_val, cv);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .ret => {
                const inst = insts[pc];
                const is_move = (code.move_flags[pc] & MoveFlags.move_a) != 0;
                const ret_val = self.readReg(frame, inst.dst, is_move);
                self.clearRegs(frame);
                self.reg_top = base;
                self.call_depth -= 1;
                if (local_depth == 0) return ret_val;
                local_depth -= 1;
                const caller = frames[local_depth];
                code = caller.code;
                upvalues = caller.upvalues;
                base = caller.base;
                needed = caller.needed;
                frame = self.regs[base .. base + needed];
                insts = code.instructions.items(.inst);
                pc = caller.pc;
                self.writeReg(frame, caller.ret_dst, ret_val);
                continue :dispatch insts[pc].op;
            },

            // Hot arithmetic & comparison opcodes (inline NaN-boxed scalar fast paths + COW in-place array reuse!)
            .add => {
                const inst = insts[pc];
                const a = frame[inst.a];
                const b = frame[inst.b];
                if (a.isInlineInt() and b.isInlineInt()) {
                    const s = a.asInlineInt() + b.asInlineInt();
                    self.writeReg(frame, inst.dst, if (Value.fitsInlineInt(s)) Value.inlineInt(s) else try self.heap.intValue(s));
                } else if (a.isFloat64() and b.isFloat64()) {
                    self.writeReg(frame, inst.dst, Value.float(a.asFloat64() + b.asFloat64()));
                } else {
                    const mf = code.move_flags[pc];
                    const ma = (mf & MoveFlags.move_a) != 0;
                    const mb = (mf & MoveFlags.move_b) != 0;
                    const res = try verbs_mod.evalDyadReuse(self, .plus, a, b, ma, mb);
                    self.writeReg(frame, inst.dst, res);
                    self.releaseMoved(frame, inst, ma, mb);
                }
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .sub => {
                const inst = insts[pc];
                const a = frame[inst.a];
                const b = frame[inst.b];
                if (a.isInlineInt() and b.isInlineInt()) {
                    const d = a.asInlineInt() - b.asInlineInt();
                    self.writeReg(frame, inst.dst, if (Value.fitsInlineInt(d)) Value.inlineInt(d) else try self.heap.intValue(d));
                } else if (a.isFloat64() and b.isFloat64()) {
                    self.writeReg(frame, inst.dst, Value.float(a.asFloat64() - b.asFloat64()));
                } else {
                    const mf = code.move_flags[pc];
                    const ma = (mf & MoveFlags.move_a) != 0;
                    const mb = (mf & MoveFlags.move_b) != 0;
                    const res = try verbs_mod.evalDyadReuse(self, .minus, a, b, ma, mb);
                    self.writeReg(frame, inst.dst, res);
                    self.releaseMoved(frame, inst, ma, mb);
                }
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .mul => {
                const inst = insts[pc];
                const a = frame[inst.a];
                const b = frame[inst.b];
                if (a.isInlineInt() and b.isInlineInt()) {
                    const prod = @mulWithOverflow(a.asInlineInt(), b.asInlineInt());
                    const res = if (prod[1] == 0 and Value.fitsInlineInt(prod[0]))
                        Value.inlineInt(prod[0])
                    else
                        try self.evalDyad(.star, a, b);
                    self.writeReg(frame, inst.dst, res);
                } else if (a.isFloat64() and b.isFloat64()) {
                    self.writeReg(frame, inst.dst, Value.float(a.asFloat64() * b.asFloat64()));
                } else {
                    const mf = code.move_flags[pc];
                    const ma = (mf & MoveFlags.move_a) != 0;
                    const mb = (mf & MoveFlags.move_b) != 0;
                    const res = try verbs_mod.evalDyadReuse(self, .star, a, b, ma, mb);
                    self.writeReg(frame, inst.dst, res);
                    self.releaseMoved(frame, inst, ma, mb);
                }
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .div => {
                const inst = insts[pc];
                const mf = code.move_flags[pc];
                const ma = (mf & MoveFlags.move_a) != 0;
                const mb = (mf & MoveFlags.move_b) != 0;
                const res = try verbs_mod.evalDyadReuse(self, .percent, frame[inst.a], frame[inst.b], ma, mb);
                self.writeReg(frame, inst.dst, res);
                self.releaseMoved(frame, inst, ma, mb);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .min => {
                const inst = insts[pc];
                const a = frame[inst.a];
                const b = frame[inst.b];
                if (a.isInlineInt() and b.isInlineInt()) {
                    self.writeReg(frame, inst.dst, Value.inlineInt(@min(a.asInlineInt(), b.asInlineInt())));
                } else {
                    const mf = code.move_flags[pc];
                    const ma = (mf & MoveFlags.move_a) != 0;
                    const mb = (mf & MoveFlags.move_b) != 0;
                    const res = try verbs_mod.evalDyadReuse(self, .amp, a, b, ma, mb);
                    self.writeReg(frame, inst.dst, res);
                    self.releaseMoved(frame, inst, ma, mb);
                }
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .max => {
                const inst = insts[pc];
                const a = frame[inst.a];
                const b = frame[inst.b];
                if (a.isInlineInt() and b.isInlineInt()) {
                    self.writeReg(frame, inst.dst, Value.inlineInt(@max(a.asInlineInt(), b.asInlineInt())));
                } else {
                    const mf = code.move_flags[pc];
                    const ma = (mf & MoveFlags.move_a) != 0;
                    const mb = (mf & MoveFlags.move_b) != 0;
                    const res = try verbs_mod.evalDyadReuse(self, .pipe, a, b, ma, mb);
                    self.writeReg(frame, inst.dst, res);
                    self.releaseMoved(frame, inst, ma, mb);
                }
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .less => {
                const inst = insts[pc];
                const a = frame[inst.a];
                const b = frame[inst.b];
                const res = if (a.isInlineInt() and b.isInlineInt())
                    Value.fromBool(a.asInlineInt() < b.asInlineInt())
                else if (a.isFloat64() and b.isFloat64())
                    Value.fromBool(a.asFloat64() < b.asFloat64())
                else
                    try self.evalDyad(.lt, a, b);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .more => {
                const inst = insts[pc];
                const a = frame[inst.a];
                const b = frame[inst.b];
                const res = if (a.isInlineInt() and b.isInlineInt())
                    Value.fromBool(a.asInlineInt() > b.asInlineInt())
                else if (a.isFloat64() and b.isFloat64())
                    Value.fromBool(a.asFloat64() > b.asFloat64())
                else
                    try self.evalDyad(.gt, a, b);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                continue :dispatch insts[pc].op;
            },
            .equal => {
                const inst = insts[pc];
                const a = frame[inst.a];
                const b = frame[inst.b];
                const res = if (a.isInlineInt() and b.isInlineInt())
                    Value.fromBool(a.raw == b.raw)
                else if (a.isFloat64() and b.isFloat64())
                    Value.fromBool(a.asFloat64() == b.asFloat64())
                else
                    try self.evalDyad(.eq, a, b);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                continue :dispatch insts[pc].op;
            },

            // Structural dyads
            .concat => {
                const inst = insts[pc];
                const res = try self.evalDyad(.comma, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .take => {
                const inst = insts[pc];
                const res = try self.evalDyad(.hash, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .drop => {
                const inst = insts[pc];
                const res = try self.evalDyad(.underscore, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .cast => {
                const inst = insts[pc];
                const res = try self.evalDyad(.dollar, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .find => {
                const inst = insts[pc];
                const res = try self.evalDyad(.question, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .at => {
                const inst = insts[pc];
                const res = try self.evalDyad(.at, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .dot => {
                const inst = insts[pc];
                const res = try self.evalDyad(.dot, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .match => {
                const inst = insts[pc];
                const res = try self.evalDyad(.tilde, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .bang => {
                const inst = insts[pc];
                const res = try self.evalDyad(.bang, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .caret => {
                const inst = insts[pc];
                const res = try self.evalDyad(.caret, frame[inst.a], frame[inst.b]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },

            .trace => {
                try @import("render.zig").appendLine(self.allocator, &self.trace_output, self.heap, self.symbols, frame[insts[pc].a]);
                self.flushTrace();
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
            .monad_verb => {
                const inst = insts[pc];
                const verb: VerbKind = @fromBackingInt(inst.b);
                const res = try self.evalMonad(verb, frame[inst.a]);
                self.writeReg(frame, inst.dst, res);
                pc += 1;
                try self.tick();
                continue :dispatch insts[pc].op;
            },
        }
    }

    pub inline fn checkCancelled(self: *const Vm) KError!void {
        if (self.cancelled.load(.monotonic)) return error.Cancelled;
    }

    inline fn tick(self: *Vm) KError!void {
        try self.checkCancelled();
        if (self.max_steps != 0) {
            self.steps += 1;
            if (self.steps > self.max_steps) return error.Domain;
        }
    }

    inline fn readReg(self: *Vm, frame: []Value, idx: u8, is_move: bool) Value {
        if (is_move) {
            const v = frame[idx];
            frame[idx] = Value.nil();
            return v;
        }
        return self.heap.retain(frame[idx]);
    }

    fn clearRegs(self: *Vm, regs: []Value) void {
        for (regs) |*slot| {
            self.heap.release(slot.*);
            slot.* = Value.nil();
        }
    }

    // A fused operation consumes the entire input window. Clear it before
    // writing the result because the destination can alias an input.
    fn finishInputs(self: *Vm, frame: []Value, dst: u8, inputs: []Value, res: Value) void {
        self.clearRegs(inputs);
        self.writeReg(frame, dst, res);
    }

    inline fn writeReg(self: *Vm, frame: []Value, idx: u8, val: Value) void {
        self.heap.release(frame[idx]);
        frame[idx] = val;
    }

    inline fn releaseMoved(self: *Vm, frame: []Value, inst: Inst, move_a: bool, move_b: bool) void {
        if (move_a and inst.a != inst.dst and frame[inst.a].isHeap()) {
            self.heap.release(frame[inst.a]);
            frame[inst.a] = Value.nil();
        }
        if (move_b and inst.b != inst.dst and frame[inst.b].isHeap()) {
            self.heap.release(frame[inst.b]);
            frame[inst.b] = Value.nil();
        }
    }

    /// Calls `callee` with a single owned argument `owned_arg`, transferring ownership (`ref_count` stays 1!)
    /// directly into `frame[0]` for 1-arg bytecode lambdas so COW in-place buffer reuse triggers on loops like `n f/ x`.
    pub fn callValueMove1(self: *Vm, callee: Value, owned_arg: Value) KError!Value {
        if (callee.tag() == .closure and !owned_arg.isNil()) {
            const clos: *ClosureObj = @fieldParentPtr("header", callee.asHeapHeader());
            if (clos.payload == .bytecode) {
                const bc = clos.payload.bytecode;
                const target: *const Code = bc.code;
                if (target.arity == 1) {
                    self.tick() catch |err| {
                        self.heap.release(owned_arg);
                        return err;
                    };
                    return self.runCodeOpts(target, &.{owned_arg}, bc.upvalues, true);
                }
            }
        }
        defer self.heap.release(owned_arg);
        return self.callValue(callee, &.{owned_arg});
    }

    pub fn callValue(self: *Vm, callee: Value, args: []const Value) KError!Value {
        try self.tick();
        switch (callee.tag()) {
            .builtin => {
                const verb = builtinToVerb(callee.asBuiltin()) orelse return error.Unsupported;
                if (args.len == 1) {
                    if (args[0].isNil()) return self.heap.retain(callee);
                    return self.evalMonad(verb, args[0]);
                }
                if (args.len == 2) {
                    if (args[0].isNil() or args[1].isNil()) {
                        const p = try self.heap.allocClosureProjection(callee, args);
                        return Value.closurePtr(&p.header);
                    }
                    return self.evalDyad(verb, args[0], args[1]);
                }
                if ((args.len == 3 or args.len == 4) and (verb == .at or verb == .dot)) {
                    return verbs_mod.evalAmendDispatch(self, verb == .dot, args);
                }
                if (args.len == 3 and verb == .question) {
                    return verbs_mod.evalSplice(self, args);
                }
                return error.Arity;
            },
            .closure => {
                const clos: *ClosureObj = @fieldParentPtr("header", callee.asHeapHeader());
                switch (clos.payload) {
                    .bytecode => |bc| {
                        const target: *const Code = bc.code;
                        if (args.len == 0 and target.arity <= 1) {
                            return self.runCode(target, &.{}, bc.upvalues);
                        }
                        // Check for elided slots or partial application -> projection
                        var has_hole = false;
                        for (args) |a| {
                            if (a.isNil()) {
                                has_hole = true;
                                break;
                            }
                        }
                        if (has_hole or (args.len < target.arity and !(args.len == 1 and target.arity == 0))) {
                            var bound: [16]Value = undefined;
                            const total = @max(args.len, @as(usize, target.arity));
                            if (total > bound.len) return error.Arity;
                            for (0..total) |i| {
                                bound[i] = if (i < args.len) args[i] else Value.nil();
                            }
                            const p = try self.heap.allocClosureProjection(callee, bound[0..total]);
                            return Value.closurePtr(&p.header);
                        }
                        if (args.len > target.arity and target.arity > 0) return error.Arity;
                        return self.runCode(target, args, bc.upvalues);
                    },
                    .projection => |proj| {
                        var filled: [16]Value = undefined;
                        if (proj.args.len > filled.len) return error.Arity;
                        var ai: usize = 0;
                        var still_has_hole = false;
                        for (proj.args, 0..) |slot, i| {
                            if (slot.isNil() and ai < args.len) {
                                filled[i] = args[ai];
                                ai += 1;
                            } else {
                                filled[i] = slot;
                            }
                            if (filled[i].isNil()) still_has_hole = true;
                        }
                        if (ai < args.len) return error.Arity;
                        if (still_has_hole) {
                            const p = try self.heap.allocClosureProjection(proj.callee, filled[0..proj.args.len]);
                            return Value.closurePtr(&p.header);
                        }
                        return self.callValue(proj.callee, filled[0..proj.args.len]);
                    },
                    .derived => |d| {
                        for (args) |a| {
                            if (a.isNil()) {
                                const p = try self.heap.allocClosureProjection(callee, args);
                                return Value.closurePtr(&p.header);
                            }
                        }
                        return adverbs_mod.evalAdverb(self, d.base, d.adverb, args);
                    },
                    .forced_monad => |fm| {
                        if (args.len != 1) return error.Arity;
                        const verb = builtinToVerb(fm.verb) orelse return error.Unsupported;
                        return self.evalMonad(verb, args[0]);
                    },
                    .composition => |comp| {
                        if (@import("builtin").mode != .small and args.len == 1 and !args[0].isNil() and !args[0].isInt() and self.max_steps == 0 and join.isCountUnique(callee))
                            return verbs_mod.cardinality(self.heap, args[0]);
                        const mid = try self.callValue(comp.g, args);
                        defer self.heap.release(mid);
                        return self.callValue(comp.f, &.{mid});
                    },
                    .native => |nat| {
                        if (args.len < nat.arity) {
                            var bound: [16]Value = undefined;
                            if (nat.arity > bound.len) return error.Arity;
                            for (0..nat.arity) |i| {
                                bound[i] = if (i < args.len) args[i] else Value.nil();
                            }
                            const p = try self.heap.allocClosureProjection(callee, bound[0..nat.arity]);
                            return Value.closurePtr(&p.header);
                        }
                        const fn_ptr: NativeFn = @ptrCast(@alignCast(nat.fn_ptr));
                        return fn_ptr(nat.user_ctx, self, args);
                    },
                }
            },
            .obj => return verbs_mod.evalIndex(self, callee, args),
            .sym => {
                if (args.len == 1) {
                    const sname = self.symbols.nameOf(callee.asSym());
                    // Growler float-bit constructor: `` `fb 0x3ff0000000000000 `` -> `1.0`
                    if (std.mem.eql(u8, sname, "fb")) {
                        const arg = args[0];
                        if (arg.isObj() and isArrayObj(arg.asObj()) and arg.asObj().dtype == .u8 and array_mod.arrayLen(arg.asObj()) == 8) {
                            const dense = try array_mod.ensureDense(self.heap, @constCast(arg.asObj()));
                            defer self.heap.releaseHeader(&dense.header);
                            const bits = std.mem.readInt(u64, dense.payloadConst(.u8)[0..8], .big);
                            return Value.float(@bitCast(bits));
                        }
                        return error.Domain;
                    }
                    // JSON serializer: `` `j@x `` / `` `j x ``
                    if (std.mem.eql(u8, sname, "j")) {
                        return verbs_mod.encodeJsonValue(self, args[0]);
                    }
                }
                return error.Type;
            },
            else => return error.Type,
        }
    }

    fn evalFastDot(self: *Vm, lhs: Value, rhs: Value) KError!Value {
        if (lhs.isObj() and rhs.isObj()) {
            const lh = lhs.asObj();
            const rh = rhs.asObj();
            if (isArrayObj(lh) and isArrayObj(rh) and lh.rank == 1 and rh.rank == 1) {
                const len = array_mod.arrayLen(lh);
                if (len != array_mod.arrayLen(rh)) return error.Length;
                // Zero-intermediate BLAS / SIMD float dot product
                if (lh.dtype == .f64 and rh.dtype == .f64) {
                    if (array_mod.contiguousSlice(.f64, lh)) |la| {
                        if (array_mod.contiguousSlice(.f64, rh)) |rb| {
                            return Value.float(blas_mod.dot(f64, la, rb));
                        }
                    }
                    if (kernels.reversedDot(.f64, lh, rh)) |v| return v;
                }
                if (lh.dtype == .f32 and rh.dtype == .f32) {
                    const use_gpu_dot = (comptime gpu_mod.is_gpu_host) and
                        (lh.flags.gpu_cached or rh.flags.gpu_cached or
                            (self.gpu_mode == .metal and len >= 65_536) or
                            ((comptime gpu_mod.is_cuda) and len >= gpu_mod.default_unary_min_len)) and
                        self.ensureGpu() != null;
                    if (!use_gpu_dot) {
                        if (array_mod.contiguousSlice(.f32, lh)) |la| {
                            if (array_mod.contiguousSlice(.f32, rh)) |rb| {
                                return Value.float(@floatCast(blas_mod.dot(f32, la, rb)));
                            }
                        }
                        if (kernels.reversedDot(.f32, lh, rh)) |v| return v;
                    }
                }
                // Zero-intermediate exact SIMD i32 dot product:
                // Splits each exact i64 product into signed hi32 (`p >> 32`, in -2^30..2^30) and unsigned lo32 (`p & 0xFFFFFFFF`),
                // so 4x SIMD i64/u64 accumulators handle up to 2^32 elements with zero overflow and zero inner-loop scalar flushes.
                if (lh.dtype == .i32 and rh.dtype == .i32) {
                    if (array_mod.contiguousSlice(.i32, lh)) |la| {
                        if (array_mod.contiguousSlice(.i32, rh)) |rb| {
                            const V4_32 = @Vector(4, i32);
                            const V4_64 = @Vector(4, i64);
                            const V4_U64 = @Vector(4, u64);
                            const mask_lo: V4_U64 = @splat(0xFFFF_FFFF);
                            var hi0: V4_64 = @splat(0);
                            var hi1: V4_64 = @splat(0);
                            var lo0: V4_U64 = @splat(0);
                            var lo1: V4_U64 = @splat(0);
                            var i: usize = 0;
                            while (i + 8 <= len) : (i += 8) {
                                const a0: V4_64 = @intCast(@as(V4_32, la[i..][0..4].*));
                                const b0: V4_64 = @intCast(@as(V4_32, rb[i..][0..4].*));
                                const p0 = a0 * b0;
                                hi0 += p0 >> @splat(32);
                                lo0 += @as(V4_U64, @bitCast(p0)) & mask_lo;

                                const a1: V4_64 = @intCast(@as(V4_32, la[i + 4 ..][0..4].*));
                                const b1: V4_64 = @intCast(@as(V4_32, rb[i + 4 ..][0..4].*));
                                const p1 = a1 * b1;
                                hi1 += p1 >> @splat(32);
                                lo1 += @as(V4_U64, @bitCast(p1)) & mask_lo;
                            }
                            var total: i128 = (@as(i128, @reduce(.Add, hi0 + hi1)) << 32) + @as(i128, @reduce(.Add, lo0 + lo1));
                            while (i < len) : (i += 1) {
                                total += @as(i128, la[i]) * @as(i128, rb[i]);
                            }
                            const total_i64 = std.math.cast(i64, total) orelse return error.Domain;
                            return self.heap.intValue(total_i64);
                        }
                    }
                }
            }
        }
        const prod = try self.evalDyad(.star, lhs, rhs);
        defer self.heap.release(prod);
        return self.evalFastAdverb1(.sum_over, prod);
    }

    pub fn tryGpuReduceF32(self: *Vm, rop: gpu_mod.ReduceOp, hdr: *const heap_mod.ObjHeader) ?Value {
        if (comptime !gpu_mod.is_gpu_host) return null;
        if (rop != .sum) return null;
        if (hdr.kind != .dense_array or hdr.dtype != .f32) return null;
        const ad: *const heap_mod.DenseHeader = @fieldParentPtr("header", hdr);
        if (ad.len == 0) return null;
        const eager_ok = if (comptime gpu_mod.is_metal)
            (self.gpu_mode == .metal and ad.len >= 65_536)
        else
            ((self.gpu_mode == .metal and ad.len >= 65_536) or ad.len >= gpu_mod.default_unary_min_len);
        if (hdr.flags.gpu_cached or eager_ok) {
            if (self.ensureGpu()) |g| {
                if (g.reduceF32Resident(rop, ad, ad.len)) |res| {
                    return Value.float32(res);
                }
            }
        }
        return null;
    }

    fn evalFastAdverb1(self: *Vm, fop: FastAdverbOp, arg: Value) KError!Value {
        if (arg.isObj()) {
            const hdr = arg.asObj();
            if ((hdr.kind == .dense_array or hdr.kind == .strided_view or hdr.kind == .range_array) and hdr.rank == 1) {
                if (hdr.dtype.isNumeric()) {
                    const gpu_rop: ?gpu_mod.ReduceOp = switch (fop) {
                        .sum_over => .sum,
                        .min_over => .min,
                        .max_over => .max,
                        else => null,
                    };
                    if (gpu_rop) |rop| {
                        if (self.tryGpuReduceF32(rop, hdr)) |res| return res;
                    }
                    return switch (fop) {
                        .sum_over => kernels.reduceFlat(self.heap, self.pool, .sum, hdr),
                        .min_over => kernels.reduceFlat(self.heap, self.pool, .min, hdr),
                        .max_over => kernels.reduceFlat(self.heap, self.pool, .max, hdr),
                        .sum_scan => kernels.scanFlatWithPool(self.heap, self.pool, .add, hdr),
                        .min_scan => kernels.scanFlatWithPool(self.heap, self.pool, .min, hdr),
                        .max_scan => kernels.scanFlatWithPool(self.heap, self.pool, .max, hdr),
                    };
                }
            }
        }
        // Fallback through general adverb handler (e.g., scalars or nested `.val` lists)
        const base_verb: VerbKind = switch (fop) {
            .sum_over, .sum_scan => .plus,
            .min_over, .min_scan => .amp,
            .max_over, .max_scan => .pipe,
        };
        const adv: AdverbKind = switch (fop) {
            .sum_over, .min_over, .max_over => .over,
            .sum_scan, .min_scan, .max_scan => .scan,
        };
        const base_val = Value.builtin(base_verb.toBuiltinId());
        return adverbs_mod.evalAdverb(self, base_val, adv, &.{arg});
    }

    noinline fn evalIndexedDistinct(self: *Vm, v: Value, g: Value) KError!Value {
        if (try verbs_mod.tryIndexReduce(self, null, v, g)) |res| return res;
        const indexed = try self.evalDyad(.at, v, g);
        defer self.heap.release(indexed);
        const train = try self.heap.allocClosureComposition(Value.builtin(.take), Value.builtin(.find));
        const f = Value.closurePtr(&train.header);
        defer self.heap.release(f);
        return adverbs_mod.evalAdverb(self, f, .each, &.{indexed});
    }

    fn countGroups(self: *Vm, k: Value, cache: *verbs_mod.TableGroups, keep: bool) KError!Value {
        if (try verbs_mod.tryGroupedCount(self, k, cache, keep)) |res| return res;
        const grouped = try verbs_mod.evalMonad(self, .eq, k);
        defer self.heap.release(grouped);
        return adverbs_mod.evalAdverb(self, Value.builtin(.count), .each, &.{grouped});
    }

    fn reduceVector(self: *Vm, input: Value, op: compile_mod.ReductionOp, param: ?Value, threshold: ?Value) KError!?Value {
        const h = array_mod.asArrayHeader(input) orelse return null;
        if (h.rank != 1 or array_mod.arrayLen(h) == 0) return null;
        if (op.selected()) {
            const x = array_mod.contiguousSlice(.i64, h) orelse return null;
            const fields = compile_mod.Fields.fromParam(param.?);
            if (fields.len == 1 and fields.needsSum()) return try self.heap.intValue(kernels.sumAbove(x, if (threshold) |v| v.asInt() else value_mod.int_null));
            if (threshold != null) return null;
            const stats = kernels.IntStats.scan(x);
            return try verbs_mod.packStats(self.heap, fields, stats, @intCast(stats.valid));
        }
        const limit = if (param) |v| v.asInt() else value_mod.int_null;
        if (h.kind == .range_array and op != .stats)
            return try self.heap.intValue(kernels.rangeAbove(@fieldParentPtr("header", h), limit) orelse return null);
        const stats = if (h.kind == .range_array)
            kernels.IntStats.fromRange(@fieldParentPtr("header", h)) orelse return null
        else blk: {
            if (h.dtype != .i64) return null;
            const x = array_mod.contiguousSlice(.i64, h) orelse return null;
            if (op == .valid or op == .filtered) return try self.heap.intValue(kernels.sumAbove(x, limit));
            break :blk kernels.IntStats.reduce(x, self.pool);
        };
        return try verbs_mod.packStats(self.heap, compile_mod.Fields.fromParam(param.?), stats, array_mod.arrayLen(h));
    }

    noinline fn evalGroup(self: *Vm, inst: compile_mod.Inst, frame: []const Value, cache: *verbs_mod.TableGroups, flags: u8) KError!Value {
        const keep = @import("builtin").mode != .small and flags & MoveFlags.keep_groups != 0;
        defer if (!keep) cache.clear(self.heap);
        if (inst.op == .fast_reduce) {
            const call: compile_mod.ReductionCall = @bitCast(inst.b);
            const op = call.op;
            const regs = frame[inst.a..][0..call.registers()];
            const callee = regs[0];
            const args = regs[1..][0..call.argc];
            const param = if (op.hasParameter()) regs[1 + @as(u8, call.argc)] else null;
            const sel = 2 + @as(usize, call.argc);
            const threshold = if (op.selected() and !regs[sel].isNil()) regs[sel] else null;
            const scanned = if (call.argc == 0) try self.reduceVector(callee, op, param, threshold) else if (self.projected_reduction) |scan| try scan(self, callee, args, op, param, threshold) else null;
            // A reader can return a table when the footer rules out streaming.
            if (scanned) |v| if (!v.isObj() or v.asObj().kind != .table) {
                if (!call.named) return v;
                defer self.heap.release(v);
                return self.evalDyad(.bang, regs[regs.len - 2], v);
            };
            const original = regs[regs.len - 1];
            const column = if (call.argc == 0) self.heap.retain(callee) else blk: {
                const table = scanned orelse try self.callValue(callee, args);
                defer self.heap.release(table);
                if (op == .paired) return self.callValue(original, &.{table});
                break :blk try self.callValue(table, args[1..2]);
            };
            defer self.heap.release(column);
            if (op.selected()) {
                const subset = try self.callValue(regs[sel + 1], &.{column});
                defer self.heap.release(subset);
                if (op.hasLambda()) return self.callValue(original, &.{subset});
                return self.evalFastAdverb1(switch (compile_mod.Fields.fromParam(param.?).order) {
                    0 => .sum_over,
                    1 => .min_over,
                    else => .max_over,
                }, subset);
            }
            if (op.hasLambda()) return self.callValue(original, &.{column});
            if (op == .counts) return self.countGroups(column, cache, false);
            if (op == .above) {
                const mask = try self.evalDyad(.gt, column, param.?);
                defer self.heap.release(mask);
                return self.evalFastAdverb1(.sum_over, mask);
            }
            return self.evalFastAdverb1(switch (op) {
                .min => .min_over,
                .max => .max_over,
                else => .sum_over,
            }, column);
        }
        if (inst.op == .fast_group_count) return self.countGroups(frame[inst.a], cache, keep);
        const op: verbs_mod.GroupAggOp = switch (inst.op) {
            .fast_group_sum, .fast_index_sum => .sum,
            .fast_group_min, .fast_index_min => .min,
            .fast_group_max, .fast_index_max => .max,
            else => unreachable,
        };
        const saved = inst.op == .fast_index_sum or inst.op == .fast_index_min or inst.op == .fast_index_max;
        const v_val = frame[inst.a];
        const k_val = frame[inst.b];
        const indexed = if (saved) blk: {
            if (comptime @import("builtin").mode != .small) {
                if (try verbs_mod.tryIndexReduce(self, op, v_val, k_val)) |res| return res;
            }
            break :blk try self.evalDyad(.at, v_val, k_val);
        } else blk: {
            if (try verbs_mod.tryGroupedAgg(self, op, v_val, k_val, cache, keep)) |res| return res;
            const grouped = try verbs_mod.evalMonad(self, .eq, k_val);
            defer self.heap.release(grouped);
            break :blk try verbs_mod.evalIndex(self, v_val, &.{grouped});
        };
        defer self.heap.release(indexed);
        const base_b: BuiltinId = switch (op) {
            .sum => .add,
            .min => .minimum,
            .max => .maximum,
        };
        const derived = try self.heap.allocClosureDerived(Value.builtin(base_b), .over);
        const dval = Value.closurePtr(&derived.header);
        defer self.heap.release(dval);
        return adverbs_mod.evalAdverb(self, dval, .each, &.{indexed});
    }

    noinline fn evalFastTopK(self: *Vm, k_val: Value, x_val: Value, ascending: bool) KError!Value {
        if (k_val.isInt() and x_val.isObj()) {
            const ki = k_val.asInt();
            const xh = x_val.asObj();
            if (ki > 0 and (xh.kind == .dense_array or xh.kind == .strided_view)) {
                if (try kernels.topKIndices(self.heap, self.pool, xh, @intCast(ki), ascending)) |res| {
                    return res;
                }
            }
        }
        const grade = try verbs_mod.evalMonad(self, if (ascending) .lt else .gt, x_val);
        defer self.heap.release(grade);
        return verbs_mod.evalDyad(self, .hash, k_val, grade);
    }

    noinline fn evalFastMaskedSum(self: *Vm, x_val: Value, m_val: Value) KError!Value {
        if (x_val.isObj() and m_val.isObj()) {
            const xh = x_val.asObj();
            const mh = m_val.asObj();
            if ((xh.kind == .dense_array or xh.kind == .strided_view) and mh.kind == .dense_array) {
                if (try kernels.maskedSum(self.heap, self.pool, xh, mh)) |res| {
                    return res;
                }
            }
        }
        const w = try verbs_mod.evalMonad(self, .amp, m_val);
        defer self.heap.release(w);
        const sub = try verbs_mod.evalIndex(self, x_val, &.{w});
        defer self.heap.release(sub);
        return self.evalFastAdverb1(.sum_over, sub);
    }

    noinline fn evalFastMaskedDot(self: *Vm, x_val: Value, y_val: Value, m_val: Value) KError!Value {
        if (x_val.isObj() and y_val.isObj() and m_val.isObj()) {
            const xh = x_val.asObj();
            const yh = y_val.asObj();
            const mh = m_val.asObj();
            if ((xh.kind == .dense_array or xh.kind == .strided_view) and
                (yh.kind == .dense_array or yh.kind == .strided_view) and
                mh.kind == .dense_array)
            {
                if (kernels.maskedDot(self.pool, xh, yh, mh)) |res| {
                    return res;
                }
            }
        }
        const w = try verbs_mod.evalMonad(self, .amp, m_val);
        defer self.heap.release(w);
        const sy = try verbs_mod.evalIndex(self, y_val, &.{w});
        defer self.heap.release(sy);
        const sx = try verbs_mod.evalIndex(self, x_val, &.{w});
        defer self.heap.release(sx);
        return self.evalFastDot(sx, sy);
    }

    noinline fn evalFastWhereIndex(self: *Vm, arr_val: Value, m_val: Value) KError!Value {
        if (arr_val.isObj() and m_val.isObj()) {
            const mh = m_val.asObj();
            if (mh.kind == .dense_array and mh.dtype == .bit and mh.rank == 1) {
                const ah = arr_val.asObj();
                if (ah.kind == .table) {
                    const tbl: *const heap_mod.TableObj = @fieldParentPtr("header", ah);
                    if (try table_mod.tableFilterBitMask(self.heap, self.pool, tbl, mh)) |res| return res;
                }
                if ((ah.kind == .dense_array or ah.kind == .strided_view or ah.kind == .string_array) and ah.rank == 1) {
                    if (try kernels.filter1DBitMask(self.heap, self.pool, ah, mh)) |res| return res;
                }
            }
        }
        const w = try verbs_mod.evalMonad(self, .amp, m_val);
        defer self.heap.release(w);
        return self.callValue(arr_val, &.{w});
    }

    noinline fn evalFastWhereProject(self: *Vm, arr_val: Value, m_val: Value, col_val: Value) KError!Value {
        if (arr_val.isObj() and arr_val.asObj().kind == .table and m_val.isObj()) {
            const mh = m_val.asObj();
            const is_col_proj = col_val.isSym() or
                (table_mod.isArray(col_val) and col_val.asObj().dtype == .sym and array_mod.arrayLen(col_val.asObj()) > 0);
            if (is_col_proj and mh.kind == .dense_array and mh.dtype == .bit and mh.rank == 1) {
                const tbl: *const heap_mod.TableObj = @fieldParentPtr("header", arr_val.asObj());
                const md: *const heap_mod.DenseHeader = @fieldParentPtr("header", mh);
                const nrows = table_mod.tableRowCount(tbl);
                if (kernels.hasBitSetFrom(md.payloadConst(.bit), nrows, md.len)) return error.Index;
                const proj = try table_mod.tableLookup(self.heap, tbl, col_val);
                defer self.heap.release(proj);
                return self.evalFastWhereIndex(proj, m_val);
            }
        }
        const sub = try self.evalFastWhereIndex(arr_val, m_val);
        defer self.heap.release(sub);
        return self.callValue(sub, &.{col_val});
    }

    noinline fn evalFastWhereProjectSum(self: *Vm, arr_val: Value, m_val: Value, col_val: Value) KError!Value {
        if (arr_val.isObj() and arr_val.asObj().kind == .table and m_val.isObj() and col_val.isSym()) {
            const mh = m_val.asObj();
            if (mh.kind == .dense_array and mh.dtype == .bit and mh.rank == 1) {
                const tbl: *const heap_mod.TableObj = @fieldParentPtr("header", arr_val.asObj());
                const md: *const heap_mod.DenseHeader = @fieldParentPtr("header", mh);
                const nrows = table_mod.tableRowCount(tbl);
                if (kernels.hasBitSetFrom(md.payloadConst(.bit), nrows, md.len)) return error.Index;
                const col = try table_mod.tableLookup(self.heap, tbl, col_val);
                defer self.heap.release(col);
                const ch = col.asObj();
                if (ch.kind == .dense_array or ch.kind == .strided_view) {
                    if (try kernels.maskedSum(self.heap, self.pool, ch, mh)) |res| return res;
                }
                const filtered_col = try self.evalFastWhereIndex(col, m_val);
                defer self.heap.release(filtered_col);
                return self.evalFastAdverb1(.sum_over, filtered_col);
            }
        }
        const proj = try self.evalFastWhereProject(arr_val, m_val, col_val);
        defer self.heap.release(proj);
        return self.evalFastAdverb1(.sum_over, proj);
    }

    fn isDefaultMathGlobal(self: *const Vm, sym_id: u32, math_idx: usize) bool {
        const expected = self.default_math_fns[math_idx] orelse return false;
        const g = self.getGlobal(sym_id) orelse return false;
        if ((g.raw & Value.tag_mask) != Value.closure_tag) return false;
        const clos: *ClosureObj = @fieldParentPtr("header", g.asHeapHeader());
        return clos.payload == .native and clos.payload.native.fn_ptr == expected;
    }

    fn evalFastFused(self: *Vm, plan: *const fusion_mod.FusedPlan, inputs: []Value) KError!Value {
        if (plan.is_bool_pred) {
            if (try fusion_mod.execCpuPredFused(self.heap, self.pool, plan, inputs)) |pv| {
                return pv;
            }
            return self.evalFusedFallback(plan, inputs);
        }
        if (plan.math_mask != 0) {
            for (0..plan.math_syms.len) |mi| {
                if ((plan.math_mask & fusion_mod.mathBit(@intCast(mi))) != 0) {
                    if (!self.isDefaultMathGlobal(plan.math_syms[mi], mi)) {
                        return self.evalFusedFallback(plan, inputs);
                    }
                }
            }
        }
        const info = fusion_mod.analyzeInputs(plan, inputs) orelse {
            return self.evalFusedFallback(plan, inputs);
        };
        if (plan.reduce != .none and info.out_rank >= 2) {
            return self.evalFusedFallback(plan, inputs);
        }

        // Fused GPU / TPU single-kernel resident async path (zero intermediate buffers!)
        if (comptime gpu_mod.is_gpu_host) {
            if (info.all_dense_f32 and info.len > 0 and !plan.hasExtrema()) {
                const eager_ok = if (comptime gpu_mod.is_metal)
                    (self.gpu_mode == .metal and info.len >= 65_536) or
                        (self.gpu_mode == .auto and ((plan.has_transcendental and info.len >= 1_048_576) or info.len >= 4_194_304))
                else
                    (self.gpu_mode == .metal and info.len >= 65_536) or (info.len >= gpu_mod.default_unary_min_len);
                if (info.any_gpu_cached or eager_ok) {
                    if (self.ensureGpu()) |g| {
                        var out_dense: ?*heap_mod.DenseHeader = null;
                        if (plan.reduce == .none) {
                            out_dense = try self.heap.allocDense(plan.out_dtype, info.len, info.outDimsSlice());
                        }
                        errdefer if (out_dense) |od| self.heap.releaseHeader(&od.header);

                        switch (g.evalFusedF32Resident(
                            plan,
                            info.denses[0..plan.num_inputs],
                            info.scalars[0..plan.num_inputs],
                            info.scalar_mask,
                            info.bcast_axis0_mask,
                            out_dense,
                            info.len,
                            info.rows,
                            info.cols,
                        )) {
                            .array => return Value.obj(&out_dense.?.header),
                            .scalar => |sv| return Value.float32(sv),
                            .none => {
                                if (out_dense) |od| self.heap.releaseHeader(&od.header);
                            },
                        }
                    }
                }
            }
        }

        return fusion_mod.execCpuFusedOpts(self.heap, self.pool, plan, &info, true);
    }

    fn evalFusedFallbackNode(self: *Vm, plan: *const fusion_mod.FusedPlan, inputs: []Value, ni: u8) KError!Value {
        const node = plan.nodes[ni];
        switch (node.op) {
            .input => return self.readReg(inputs, node.a, plan.last_input_node[node.a] == ni),
            .const_f64 => {
                const ci: u4 = @intCast(node.a);
                const c = plan.consts[node.a];
                if ((plan.const_is_int & (@as(u16, 1) << ci)) != 0) {
                    return Value.inlineInt(@intFromFloat(c));
                }
                if ((plan.const_is_f32 & (@as(u16, 1) << ci)) != 0) {
                    return Value.float32(@floatCast(c));
                }
                return Value.float(c);
            },
            .add, .sub, .mul, .div, .min, .max, .fill, .cmp_lt, .cmp_gt, .cmp_eq => {
                // Preserve exact K right-to-left evaluation order!
                const rhs = try self.evalFusedFallbackNode(plan, inputs, node.b);
                defer self.heap.release(rhs);
                const lhs = try self.evalFusedFallbackNode(plan, inputs, node.a);
                defer self.heap.release(lhs);
                const verb: VerbKind = switch (node.op) {
                    .add => .plus,
                    .sub => .minus,
                    .mul => .star,
                    .div => .percent,
                    .min => .amp,
                    .max => .pipe,
                    .fill => .caret,
                    .cmp_lt => .lt,
                    .cmp_gt => .gt,
                    .cmp_eq => .eq,
                    else => unreachable,
                };
                // Both child results are consumed here. Aliased inputs stay shared,
                // so only unique temporaries can be reused by arithmetic kernels.
                return verbs_mod.evalDyadReuse(self, verb, lhs, rhs, true, true);
            },
            .neg => {
                const rhs = try self.evalFusedFallbackNode(plan, inputs, node.a);
                defer self.heap.release(rhs);
                return self.evalMonad(.minus, rhs);
            },
            .sqrt => {
                const rhs = try self.evalFusedFallbackNode(plan, inputs, node.a);
                defer self.heap.release(rhs);
                return self.evalMonad(.percent, rhs);
            },
            .exp, .log, .sin, .cos, .tanh => {
                const rhs = try self.evalFusedFallbackNode(plan, inputs, node.a);
                defer self.heap.release(rhs);
                const mi: usize = switch (node.op) {
                    .exp => 0,
                    .log => 1,
                    .sin => 2,
                    .cos => 3,
                    .tanh => 4,
                    else => unreachable,
                };
                const fn_val = self.getGlobal(plan.math_syms[mi]) orelse return error.Name;
                return self.callValue(fn_val, &.{rhs});
            },
        }
    }

    fn evalFusedFallback(self: *Vm, plan: *const fusion_mod.FusedPlan, inputs: []Value) KError!Value {
        const root_val = try self.evalFusedFallbackNode(plan, inputs, plan.node_count - 1);
        if (plan.reduce == .none) {
            if (plan.out_dtype == .f16 or plan.out_dtype == .bf16) {
                defer self.heap.release(root_val);
                return self.evalDyad(.dollar, Value.sym(plan.out_cast_sym), root_val);
            }
            return root_val;
        }
        defer self.heap.release(root_val);
        const fop: FastAdverbOp = switch (plan.reduce) {
            .sum => .sum_over,
            .min => .min_over,
            .max => .max_over,
            .none => unreachable,
        };
        return self.evalFastAdverb1(fop, root_val);
    }

    pub inline fn evalMonad(self: *Vm, verb: VerbKind, rhs: Value) KError!Value {
        return verbs_mod.evalMonad(self, verb, rhs);
    }

    inline fn evalDyad(self: *Vm, verb: VerbKind, lhs: Value, rhs: Value) KError!Value {
        return verbs_mod.evalDyad(self, verb, lhs, rhs);
    }
};

pub fn isTruthy(v: Value) KError!bool {
    return switch (v.tag()) {
        .nil => false,
        .bool => v.asBool(),
        .int => v.asInt() != 0,
        .float, .float32 => v.asFloat() != 0,
        .char => v.asChar() != 0,
        .sym => v.asSym() != 0,
        .obj => blk: {
            if (table_mod.isArray(v)) break :blk array_mod.axis0Len(v.asObj()) != 0;
            if (table_mod.isDict(v)) {
                const d: *const heap_mod.DictObj = @fieldParentPtr("header", v.asObj());
                break :blk array_mod.axis0Len(d.values.asObj()) != 0;
            }
            if (table_mod.isTable(v)) break :blk table_mod.tableRowCount(@fieldParentPtr("header", v.asObj())) != 0;
            return error.Type;
        },
        else => error.Type,
    };
}

fn builtinToVerb(id: BuiltinId) ?VerbKind {
    return switch (id) {
        .identity => .colon,
        .add => .plus,
        .sub => .minus,
        .mul => .star,
        .div => .percent,
        .minimum => .amp,
        .maximum => .pipe,
        .less => .lt,
        .more => .gt,
        .equal => .eq,
        .not => .tilde,
        .iota => .bang,
        .concat => .comma,
        .null_fill_without => .caret,
        .take, .count => .hash,
        .drop => .underscore,
        .cast => .dollar,
        .find => .question,
        .apply => .at,
        .eval_string => .dot,
        else => null,
    };
}

fn isArrayObj(hdr: *const ObjHeader) bool {
    return hdr.kind == .dense_array or hdr.kind == .strided_view or hdr.kind == .range_array or hdr.kind == .string_array;
}

// ---------------------------------------------------------------------------
// End-to-End VM, Closure, Conditional, OOM & Fuzz Tests
// ---------------------------------------------------------------------------

test "VM executes K arithmetic, vectors, lambdas, closures, projections, cond, and adverbs with zero leaks" {
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();
        var syms = try SymbolTable.init(acct.allocator());
        defer syms.deinit();
        var vm = try Vm.init(acct.allocator(), &heap, &syms);
        defer vm.deinit();

        // Right-to-left precedence & dot product via SIMD + fast_adverb_1
        {
            const r1 = try vm.evalSource("2*5+3");
            defer heap.release(r1);
            try std.testing.expectEqual(@as(i64, 16), r1.asInt());

            const r2 = try vm.evalSource("+/1 2 3*4 5 6");
            defer heap.release(r2);
            try std.testing.expectEqual(@as(i64, 32), r2.asInt());

            const r3 = try vm.evalSource("+/101b+011b");
            defer heap.release(r3);
            try std.testing.expectEqual(@as(i64, 4), r3.asInt());
        }

        // Postfix adverbs take the full expression on their right.
        const cases = [_]struct { []const u8, i64 }{
            .{ "f:{x+y};f/!10", 45 },
            .{ "{x+y}/!10", 45 },
            .{ "f:{x+y};f/(!10)", 45 },
            .{ "{x-y}/|!11", -35 },
            .{ "+/{x+y}\\!5", 20 },
            .{ "+/{x*x}'!5", 30 },
            .{ "f:{x+y};*((f/)!10)", 10 },
        };
        for (cases) |case| {
            const result = try vm.evalSource(case[0]);
            defer heap.release(result);
            try std.testing.expectEqual(case[1], result.asInt());
        }

        // Prefix scan & range & reverse
        {
            const r = try vm.evalSource("+\\1 2 3 4");
            defer heap.release(r);
            try std.testing.expectEqual(@as(usize, 4), array_mod.arrayLen(r.asObj()));
            try std.testing.expectEqual(@as(i64, 10), (try array_mod.getElement(&heap, r.asObj(), 3)).asInt());

            const r2 = try vm.evalSource("+/|!10");
            defer heap.release(r2);
            try std.testing.expectEqual(@as(i64, 45), r2.asInt());
        }

        // Lambdas, lexical closures (upvalues), projections, and short-circuiting `$[...]`
        {
            const r = try vm.evalSource("adder:{[k] {k+x}}; inc10:adder 10; inc10 32");
            defer heap.release(r);
            try std.testing.expectEqual(@as(i64, 42), r.asInt());

            const r_proj = try vm.evalSource("f:{x-y}; sub3:f[;3]; sub3 10");
            defer heap.release(r_proj);
            try std.testing.expectEqual(@as(i64, 7), r_proj.asInt());

            const r_lproj = try vm.evalSource("add5:(5+); add5 17");
            defer heap.release(r_lproj);
            try std.testing.expectEqual(@as(i64, 22), r_lproj.asInt());

            // Short-circuit cond: untaken branch calls undefined `nope` and must NOT error!
            const r_cond = try vm.evalSource("$[1b;42;nope 1]");
            defer heap.release(r_cond);
            try std.testing.expectEqual(@as(i64, 42), r_cond.asInt());

            // Converge adverb `/` with short-circuit `$[...]`
            const r_conv = try vm.evalSource("({$[x<5;x+1;x]}/)0");
            defer heap.release(r_conv);
            try std.testing.expectEqual(@as(i64, 5), r_conv.asInt());

            // Recursive factorial
            const r_fact = try vm.evalSource("fact:{$[x<2;1;x*fact x-1]}; fact 6");
            defer heap.release(r_fact);
            try std.testing.expectEqual(@as(i64, 720), r_fact.asInt());
        }

        // Compound assign & spaced minus
        {
            const r = try vm.evalSource("a:10; a+:5; a*:2; a");
            defer heap.release(r);
            try std.testing.expectEqual(@as(i64, 30), r.asInt());

            const r_neg = try vm.evalSource("+/- 1 -2");
            defer heap.release(r_neg);
            try std.testing.expectEqual(@as(i64, 1), r_neg.asInt());
        }
    }
    try acct.expectZeroLeaks();
}

fn vmOomScenario(allocator: std.mem.Allocator) !void {
    var heap = Heap.init(allocator, 0);
    defer heap.deinit();
    var syms = try SymbolTable.init(allocator);
    defer syms.deinit();
    var vm = try Vm.init(allocator, &heap, &syms);
    defer vm.deinit();

    const r = try vm.evalSource("f:{[k] {k+x}}; g:f 10; +/g 1 2 3 4");
    defer heap.release(r);
}

test "OOM fault injection across lex -> parse -> compile -> VM leaks zero bytes" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, vmOomScenario, .{});
}

fn fuzzVmEval(_: void, smith: *std.testing.Smith) !void {
    var raw: [64]u8 = undefined;
    const n = smith.slice(&raw);
    const src = raw[0..n];

    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        var heap = Heap.init(acct.allocator(), 0);
        defer heap.deinit();
        var syms = try SymbolTable.init(acct.allocator());
        defer syms.deinit();
        var vm = try Vm.init(acct.allocator(), &heap, &syms);
        defer vm.deinit();
        vm.max_steps = 256;

        if (vm.evalSource(src)) |res| {
            heap.release(res);
        } else |_| {}
    }
    try acct.expectZeroLeaks();
}

test "fuzz lex -> parse -> compile -> VM on arbitrary bytes (no panic, step-bounded, 0 leaks)" {
    try std.testing.fuzz({}, fuzzVmEval, .{
        .corpus = &.{
            "1+2",
            "+/1 2 3*4 5 6",
            "{$[x<3;x+1;x]}/0",
            "f:{x+y}; f[;2] 5",
            "- 1 -2",
            "(((()))",
            "{[a;b] a+:b; a}[1;2]",
        },
    });
}
