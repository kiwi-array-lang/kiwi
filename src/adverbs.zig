const std = @import("std");
const value_mod = @import("value.zig");
const heap_mod = @import("heap.zig");
const array_mod = @import("array.zig");
const kernels = @import("kernels.zig");
const table_mod = @import("table.zig");
const verbs = @import("verbs.zig");
const vm_mod = @import("vm.zig");
const gpu_mod = @import("gpu.zig");
const compile_mod = @import("compile.zig");
const lexer_mod = @import("lexer.zig");
const morsel_mod = @import("morsel.zig");

const Value = value_mod.Value;
const KError = value_mod.KError;
const Heap = heap_mod.Heap;
const DenseHeader = heap_mod.DenseHeader;
const AdverbKind = heap_mod.AdverbKind;
const Vm = vm_mod.Vm;

inline fn isArray(v: Value) bool {
    return array_mod.asArrayHeader(v) != null;
}

pub fn evalAdverb(vm: *Vm, base: Value, adverb: AdverbKind, args: []const Value) KError!Value {
    if (args.len == 0) return error.Arity;
    return switch (adverb) {
        .over => evalOver(vm, base, args),
        .scan => evalScan(vm, base, args),
        .each => evalEach(vm, base, args),
        .each_right => evalEachRight(vm, base, args),
        .each_left => evalEachLeft(vm, base, args),
        .each_prior => evalEachPrior(vm, base, args),
    };
}

noinline fn multiArgLen(args: []const Value) KError!?usize {
    var len: ?usize = null;
    for (args) |a| {
        if (isArray(a)) {
            const n = array_mod.axis0Len(a.asObj());
            if (len) |l| {
                if (l != n) return error.Length;
            } else len = n;
        }
    }
    return len;
}

noinline fn loadMultiArgs(heap: *Heap, args: []const Value, i: usize, dst: []Value) KError!void {
    var loaded: usize = 0;
    errdefer for (dst[0..loaded]) |v| heap.release(v);
    for (args, 0..) |a, k| {
        dst[k] = if (isArray(a)) try array_mod.getAxis0Item(heap, a.asObj(), i) else heap.retain(a);
        loaded += 1;
    }
}

noinline fn makeVariadicAdverbProj(heap: *Heap, base: Value, adverb: AdverbKind, args: []const Value) KError!?Value {
    if (closureArity(base)) |arity| {
        if (arity >= 3 and args.len < arity and arity <= 16) {
            const derived = try heap.allocClosureDerived(base, adverb);
            const dval = Value.closurePtr(&derived.header);
            defer heap.release(dval);
            var padded: [16]Value = undefined;
            for (0..args.len) |i| padded[i] = args[i];
            for (args.len..arity) |i| padded[i] = Value.nil();
            const proj = try heap.allocClosureProjection(dval, padded[0..arity]);
            return Value.closurePtr(&proj.header);
        }
    }
    return null;
}

noinline fn evalOver(vm: *Vm, base: Value, args: []const Value) KError!Value {
    const heap = vm.heap;

    // Non-callable `base`: string join (`sep / strs`) or base decode (`b / digits`)
    if (!isCallable(base)) {
        if (args.len != 1) return error.Arity;
        if (base.isChar() or (isArray(base) and base.asObj().dtype == .u8)) {
            return stringJoin(heap, base, args[0]);
        }
        if (base.isInt() or (isArray(base) and base.asObj().dtype.isSignedInt())) {
            return baseDecode(heap, base, args[0]);
        }
        return error.Type;
    }

    if (try makeVariadicAdverbProj(heap, base, .over, args)) |pv| return pv;

    if (args.len == 1) {
        const x = args[0];
        // Dict fold: `f/ d` folds over `d.values`
        if (table_mod.isDict(x)) {
            const d: *const heap_mod.DictObj = @fieldParentPtr("header", x.asHeapHeader());
            return evalOver(vm, base, &.{d.values});
        }
        // Table fold: `f/ t` folds across rows (columnar SIMD for builtins, row-dict fold for closures)
        if (table_mod.isTable(x)) {
            const t: *const heap_mod.TableObj = @fieldParentPtr("header", x.asHeapHeader());
            if (base.tag() == .builtin) {
                const Ctx = struct { vm: *Vm, base: Value };
                return table_mod.reduceTableColumns(heap, t, Ctx{ .vm = vm, .base = base }, struct {
                    fn f(c: Ctx, col: Value) KError!Value {
                        return evalOver(c.vm, c.base, &.{col});
                    }
                }.f);
            }
            const nrows = table_mod.tableRowCount(t);
            if (nrows == 0) return error.Domain;
            var acc = try table_mod.tableLookup(heap, t, Value.inlineInt(0));
            errdefer heap.release(acc);
            for (1..nrows) |r| {
                const row = try table_mod.tableLookup(heap, t, Value.inlineInt(@intCast(r)));
                defer heap.release(row);
                const next = try vm.callValue(base, &.{ acc, row });
                heap.release(acc);
                acc = next;
            }
            return acc;
        }
        // Builtin SIMD / GPU fast path for 1D `+/`, `&/`, `|/`
        if (base.tag() == .builtin and isArray(x) and x.asObj().rank == 1 and x.asObj().dtype.isNumeric()) {
            switch (base.asBuiltin()) {
                .add => return vm.tryGpuReduceF32(.sum, x.asObj()) orelse kernels.reduceFlat(heap, vm.pool, .sum, x.asObj()),
                .minimum => return vm.tryGpuReduceF32(.min, x.asObj()) orelse kernels.reduceFlat(heap, vm.pool, .min, x.asObj()),
                .maximum => return vm.tryGpuReduceF32(.max, x.asObj()) orelse kernels.reduceFlat(heap, vm.pool, .max, x.asObj()),
                else => {},
            }
        }
        // A dyadic fold over one atom has no pair to combine. Applying
        // a binary lambda monadically would keep creating projections.
        if (!isArray(x) and isDyadicReducer(base)) return heap.retain(x);
        // Converge fixed point if `base` is a 1-arg lambda/closure or `x` is non-array
        if (isMonadicClosure(base) or isReduction(base) or !isArray(x)) {
            var cur = heap.retain(x);
            errdefer heap.release(cur);
            while (true) {
                const next = try vm.callValue(base, &.{cur});
                errdefer heap.release(next);
                if (try verbs.deepMatch(heap, cur, next) or try verbs.deepMatch(heap, x, next)) {
                    heap.release(next);
                    return cur;
                }
                heap.release(cur);
                cur = next;
            }
        }
        // Raze merges the first two axes. A contiguous numeric result can
        // share storage even when the input is itself a view.
        if (base.tag() == .builtin and base.asBuiltin() == .concat and isArray(x)) {
            const h = x.asObj();
            if (h.rank == 1 and h.dtype != .val) return heap.retain(x);
            if (h.rank >= 2 and array_mod.arrayLen(h) > 0 and
                (h.kind == .dense_array or h.kind == .strided_view))
            {
                var scratch: [1]usize = undefined;
                const dims = array_mod.arrayDims(h, &scratch);
                var shape: [heap_mod.max_rank]usize = undefined;
                shape[0] = dims[0] * dims[1];
                @memcpy(shape[1 .. dims.len - 1], dims[2..]);
                if (h.dtype.isNumeric()) return array_mod.reshape(heap, @constCast(h), shape[0 .. dims.len - 1]);
                if (h.kind == .dense_array) {
                    const d: *const DenseHeader = @fieldParentPtr("header", h);
                    const out_d = try heap.allocDense(h.dtype, d.len, if (dims.len > 2) shape[0 .. dims.len - 1] else null);
                    d.syncToHost();
                    const nbytes = d.len * h.dtype.elemBytes();
                    @memcpy((out_d.rawBytes() + heap_mod.dense_payload_offset)[0..nbytes], (d.rawBytesConst() + heap_mod.dense_payload_offset)[0..nbytes]);
                    if (h.dtype == .val) for (out_d.payloadMut(.val)) |v| {
                        _ = heap.retain(v);
                    };
                    return Value.obj(&out_d.header);
                }
            }
        }
        // General left fold over array elements (along axis 0)
        const hdr = x.asObj();
        const len = array_mod.axis0Len(hdr);
        if (len == 0) return emptyReduceIdentity(heap, base, hdr);
        var acc = try array_mod.getAxis0Item(heap, hdr, 0);
        errdefer heap.release(acc);
        for (1..len) |i| {
            const elem = try array_mod.getAxis0Item(heap, hdr, i);
            defer heap.release(elem);
            const next = try vm.callValue(base, &.{ acc, elem });
            heap.release(acc);
            acc = next;
        }
        return acc;
    }

    if (args.len == 2) {
        const lhs = args[0];
        const rhs = args[1];
        // Do-N (`n f/ x`) or While (`cond f/ x`) when `base` is a 1-arg callable
        if (isMonadicClosure(base)) {
            if (lhs.isInt()) {
                const n = lhs.asInt();
                if (n < 0) return error.Domain;
                var cur = heap.retain(rhs);
                var step: i64 = 0;
                while (step < n) : (step += 1) {
                    cur = try vm.callValueMove1(base, cur);
                }
                return cur;
            }
            if (isCallable(lhs)) {
                var cur = heap.retain(rhs);
                errdefer heap.release(cur);
                while (true) {
                    const cond = try vm.callValue(lhs, &.{cur});
                    defer heap.release(cond);
                    if (!try vm_mod.isTruthy(cond)) return cur;
                    const next = try vm.callValue(base, &.{cur});
                    heap.release(cur);
                    cur = next;
                }
            }
        }
        // Seeded fold: `seed f/ dict`, `seed f/ table`, or `seed f/ list`
        if (table_mod.isDict(rhs)) {
            const d: *const heap_mod.DictObj = @fieldParentPtr("header", rhs.asHeapHeader());
            return evalOver(vm, base, &.{ lhs, d.values });
        }
        if (table_mod.isTable(rhs)) {
            const t: *const heap_mod.TableObj = @fieldParentPtr("header", rhs.asHeapHeader());
            const nrows = table_mod.tableRowCount(t);
            var acc = heap.retain(lhs);
            errdefer heap.release(acc);
            for (0..nrows) |r| {
                const row = try table_mod.tableLookup(heap, t, Value.inlineInt(@intCast(r)));
                defer heap.release(row);
                const next = try vm.callValue(base, &.{ acc, row });
                heap.release(acc);
                acc = next;
            }
            return acc;
        }
        if (!isArray(rhs)) return vm.callValue(base, &.{ lhs, rhs });
        const rh = rhs.asObj();
        const len = array_mod.axis0Len(rh);
        if (len == 0 and base.tag() == .builtin and base.asBuiltin() == .concat and table_mod.isAtom(lhs))
            return table_mod.enlistScalar(heap, lhs);
        var acc = heap.retain(lhs);
        errdefer heap.release(acc);
        for (0..len) |i| {
            const elem = try array_mod.getAxis0Item(heap, rh, i);
            defer heap.release(elem);
            const next = try vm.callValue(base, &.{ acc, elem });
            heap.release(acc);
            acc = next;
        }
        return acc;
    }

    // Multi-arg fold: `f/[seed; xs; ys; ...]`
    if (args.len >= 3 and args.len <= 16) {
        const n = (try multiArgLen(args[1..])) orelse return vm.callValue(base, args);
        var acc = heap.retain(args[0]);
        errdefer heap.release(acc);
        var call_buf: [16]Value = undefined;
        for (0..n) |i| {
            call_buf[0] = acc;
            try loadMultiArgs(heap, args[1..], i, call_buf[1..args.len]);
            defer for (call_buf[1..args.len]) |v| heap.release(v);
            const next = try vm.callValue(base, call_buf[0..args.len]);
            heap.release(acc);
            acc = next;
        }
        return acc;
    }

    return error.Arity;
}

noinline fn pushVal(list: *std.ArrayListUnmanaged(Value), a: std.mem.Allocator, v: Value) KError!void {
    try list.append(a, v);
}

noinline fn evalScan(vm: *Vm, base: Value, args: []const Value) KError!Value {
    const heap = vm.heap;

    // Non-callable `base`: string split (`sep \ str`) or base encode (`b \ n`)
    if (!isCallable(base)) {
        if (args.len != 1) return error.Arity;
        if (base.isChar() or (isArray(base) and base.asObj().dtype == .u8)) {
            return stringSplit(heap, base, args[0]);
        }
        if (base.isInt() or (isArray(base) and base.asObj().dtype.isSignedInt())) {
            return baseEncode(heap, base, args[0]);
        }
        return error.Type;
    }

    if (try makeVariadicAdverbProj(heap, base, .scan, args)) |pv| return pv;

    if (args.len == 1) {
        const x = args[0];
        // Dict scan: `f\ d` scans `d.values` and preserves `d.keys`
        if (table_mod.isDict(x)) {
            const d: *const heap_mod.DictObj = @fieldParentPtr("header", x.asHeapHeader());
            const scanned = try evalScan(vm, base, &.{d.values});
            defer heap.release(scanned);
            return table_mod.makeDict(heap, d.keys, scanned);
        }
        // Table scan: `f\ t` scans each column and preserves column names
        if (table_mod.isTable(x)) {
            const t: *const heap_mod.TableObj = @fieldParentPtr("header", x.asHeapHeader());
            const Ctx = struct { vm: *Vm, base: Value };
            return table_mod.mapTableColumns(heap, t, Ctx{ .vm = vm, .base = base }, struct {
                fn f(c: Ctx, col: Value) KError!Value {
                    return evalScan(c.vm, c.base, &.{col});
                }
            }.f);
        }
        if (base.tag() == .builtin and isArray(x) and x.asObj().rank == 1 and x.asObj().dtype.isNumeric()) {
            switch (base.asBuiltin()) {
                .add => return kernels.scanFlatWithPool(heap, vm.pool, .add, x.asObj()),
                .minimum => return kernels.scanFlatWithPool(heap, vm.pool, .min, x.asObj()),
                .maximum => return kernels.scanFlatWithPool(heap, vm.pool, .max, x.asObj()),
                else => {},
            }
        }
        if (!isArray(x) and isDyadicReducer(base)) return heap.retain(x);
        // Converge scan
        if (isMonadicClosure(base) or !isArray(x)) {
            var items: std.ArrayListUnmanaged(Value) = .empty;
            defer {
                for (items.items) |it| heap.release(it);
                items.deinit(heap.backing);
            }
            var cur = heap.retain(x);
            errdefer heap.release(cur);
            try pushVal(&items, heap.backing, cur);
            while (true) {
                const next = try vm.callValue(base, &.{cur});
                if (try verbs.deepMatch(heap, cur, next) or try verbs.deepMatch(heap, x, next)) {
                    heap.release(next);
                    break;
                }
                try pushVal(&items, heap.backing, next);
                cur = next;
            }
            return listFromSliceTighten(heap, items.items);
        }
        // General running scan over array (along axis 0)
        const hdr = x.asObj();
        const len = array_mod.axis0Len(hdr);
        if (len == 0) return heap.retain(x);
        const out = try table_mod.ValListBuilder.init(heap, len);
        errdefer out.deinit();
        const first_elem = try array_mod.getAxis0Item(heap, hdr, 0);
        if (base.tag() == .builtin and base.asBuiltin() == .concat and !isArray(first_elem)) {
            defer heap.release(first_elem);
            out.slots[0] = try verbs.evalMonad(vm, .comma, first_elem);
        } else {
            out.slots[0] = first_elem;
        }
        for (1..len) |i| {
            const elem = try array_mod.getAxis0Item(heap, hdr, i);
            defer heap.release(elem);
            out.slots[i] = try vm.callValue(base, &.{ out.slots[i - 1], elem });
        }
        return out.finishTighten();
    }

    if (args.len == 2) {
        const lhs = args[0];
        const rhs = args[1];
        if (isMonadicClosure(base)) {
            if (lhs.isInt()) {
                const n = lhs.asInt();
                if (n < 0) return error.Domain;
                const out = try table_mod.ValListBuilder.init(heap, @intCast(n + 1));
                errdefer out.deinit();
                out.slots[0] = heap.retain(rhs);
                for (1..@as(usize, @intCast(n + 1))) |i| {
                    out.slots[i] = try vm.callValue(base, &.{out.slots[i - 1]});
                }
                return out.finishTighten();
            }
            if (isCallable(lhs)) {
                var items: std.ArrayListUnmanaged(Value) = .empty;
                defer {
                    for (items.items) |it| heap.release(it);
                    items.deinit(heap.backing);
                }
                var cur = heap.retain(rhs);
                errdefer heap.release(cur);
                try pushVal(&items, heap.backing, cur);
                while (true) {
                    const cond = try vm.callValue(lhs, &.{cur});
                    defer heap.release(cond);
                    if (!try vm_mod.isTruthy(cond)) break;
                    const next = try vm.callValue(base, &.{cur});
                    try pushVal(&items, heap.backing, next);
                    cur = next;
                }
                return listFromSliceTighten(heap, items.items);
            }
        }
        if (table_mod.isDict(rhs)) {
            const d: *const heap_mod.DictObj = @fieldParentPtr("header", rhs.asHeapHeader());
            const scanned = try evalScan(vm, base, &.{ lhs, d.values });
            defer heap.release(scanned);
            return table_mod.makeDict(heap, d.keys, scanned);
        }
        if (!isArray(rhs)) return vm.callValue(base, &.{ lhs, rhs });
        const rh = rhs.asObj();
        const len = array_mod.axis0Len(rh);
        if (len == 0) return heap.retain(rhs);
        const out = try table_mod.ValListBuilder.init(heap, len);
        errdefer out.deinit();
        var acc = heap.retain(lhs);
        defer heap.release(acc);
        for (0..len) |i| {
            const elem = try array_mod.getAxis0Item(heap, rh, i);
            defer heap.release(elem);
            const next = try vm.callValue(base, &.{ acc, elem });
            heap.release(acc);
            acc = next;
            out.slots[i] = heap.retain(acc);
        }
        return out.finishTighten();
    }

    // Multi-arg scan: `f\[seed; xs; ys; ...]`
    if (args.len >= 3 and args.len <= 16) {
        const n = (try multiArgLen(args[1..])) orelse {
            const res = try vm.callValue(base, args);
            defer heap.release(res);
            return verbs.evalMonad(vm, .comma, res);
        };
        const out = try table_mod.ValListBuilder.init(heap, n);
        errdefer out.deinit();
        var acc = heap.retain(args[0]);
        defer heap.release(acc);
        var call_buf: [16]Value = undefined;
        for (0..n) |i| {
            call_buf[0] = acc;
            try loadMultiArgs(heap, args[1..], i, call_buf[1..args.len]);
            defer for (call_buf[1..args.len]) |v| heap.release(v);
            const next = try vm.callValue(base, call_buf[0..args.len]);
            heap.release(acc);
            acc = next;
            out.slots[i] = heap.retain(acc);
        }
        return out.finishTighten();
    }

    return error.Arity;
}

noinline fn matchRowReduce(base: Value) ?kernels.ReduceOp {
    if (base.tag() != .closure) return null;
    const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", base.asHeapHeader());
    switch (clos.payload) {
        .derived => |d| {
            if (d.adverb != .over or d.base.tag() != .builtin) return null;
            return switch (d.base.asBuiltin()) {
                .add => .sum,
                .minimum => .min,
                .maximum => .max,
                else => null,
            };
        },
        else => return null,
    }
}

noinline fn matchRowArgmax(base: Value) ?bool {
    if (base.tag() != .closure) return null;
    const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", base.asHeapHeader());
    switch (clos.payload) {
        .composition => |comp| {
            if (comp.f.tag() != .builtin or comp.f.asBuiltin() != .mul) return null;
            if (comp.g.tag() != .builtin) return null;
            return switch (comp.g.asBuiltin()) {
                .more, .grade_down => true,
                .less, .grade_up => false,
                else => null,
            };
        },
        .bytecode => |lam| {
            const code: *const compile_mod.Code = lam.code;
            if (code.arity != 1 or code.instructions.len != 3) return null;
            const inst0 = code.instructions.items(.inst)[0];
            const inst1 = code.instructions.items(.inst)[1];
            const inst2 = code.instructions.items(.inst)[2];
            if (inst0.op != .monad_verb or inst0.a != 0) return null;
            if (inst1.op != .monad_verb or inst1.a != inst0.dst or inst1.b != @backingInt(lexer_mod.VerbKind.star)) return null;
            if (inst2.op != .ret or inst2.a != inst1.dst) return null;
            if (inst0.b == @backingInt(lexer_mod.VerbKind.gt)) return true;
            if (inst0.b == @backingInt(lexer_mod.VerbKind.lt)) return false;
            return null;
        },
        else => return null,
    }
}

noinline fn matchBuiltinBinaryOp(base: Value) ?kernels.BinaryOp {
    if (base.tag() != .builtin) return null;
    return switch (base.asBuiltin()) {
        .add => .add,
        .sub => .sub,
        .mul => .mul,
        .div => .div,
        .minimum => .min,
        .maximum => .max,
        else => null,
    };
}

noinline fn unwrapEachChain(base: Value) struct { inner: Value, depth: u8 } {
    var cur = base;
    var depth: u8 = 0;
    while (cur.tag() == .closure and depth < 4) {
        const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", cur.asHeapHeader());
        switch (clos.payload) {
            .derived => |d| {
                if (d.adverb == .each) {
                    cur = d.base;
                    depth += 1;
                    continue;
                }
                break;
            },
            else => break,
        }
    }
    return .{ .inner = cur, .depth = depth };
}

inline fn isGpuFloatDType(dt: heap_mod.DType) bool {
    return dt == .f32 or dt == .f16 or dt == .bf16;
}

noinline fn tryGpuBroadcast2DRow(
    vm: *Vm,
    op: kernels.BinaryOp,
    mat_hdr: *const heap_mod.ObjHeader,
    vec_hdr: *const heap_mod.ObjHeader,
    swap: bool,
) KError!?Value {
    if (comptime !gpu_mod.is_gpu_host) return null;
    if (op == .min or op == .max) return null; // GPU extrema can discard NaNs.
    if (mat_hdr.kind != .dense_array or vec_hdr.kind != .dense_array or !isGpuFloatDType(mat_hdr.dtype) or !isGpuFloatDType(vec_hdr.dtype)) return null;
    if (mat_hdr.rank < 2 or vec_hdr.rank != 1) return null;
    const md: *const DenseHeader = @fieldParentPtr("header", mat_hdr);
    const vd: *const DenseHeader = @fieldParentPtr("header", vec_hdr);
    var m_buf: [1]usize = undefined;
    const mdims = md.dimsSlice(&m_buf);
    const cols = mdims[mdims.len - 1];
    if (cols == 0 or vd.len != cols or md.len == 0) return null;
    const rows = md.len / cols;
    const any_cached = mat_hdr.flags.gpu_cached or vec_hdr.flags.gpu_cached;
    const eager_ok = if (comptime gpu_mod.is_metal)
        (vm.gpu_mode == .metal and md.len >= 65_536)
    else
        ((vm.gpu_mode == .metal and md.len >= 65_536) or md.len >= gpu_mod.default_unary_min_len);
    if (!any_cached and !eager_ok) return null;

    const g = vm.ensureGpu() orelse return null;
    const out = try vm.heap.allocDense(.f32, md.len, mdims);
    errdefer vm.heap.releaseHeader(&out.header);
    if (g.broadcast2DF32Resident(@backingInt(op), md, vd, out, rows, cols, true, swap)) {
        return Value.obj(&out.header);
    }
    vm.heap.releaseHeader(&out.header);
    return null;
}

// Sorted vector apostrophe uses upper_bound - 1, including repeated keys.
noinline fn binSearch(vm: *Vm, sorted: *const heap_mod.ObjHeader, query: Value) KError!Value {
    const heap = vm.heap;
    if (isArray(query)) {
        const h = query.asObj();
        const n = array_mod.axis0Len(h);
        if (n == 0) return array_mod.initDense(heap, .i64, 0);
        const out = try table_mod.ValListBuilder.init(heap, n);
        errdefer out.deinit();
        for (out.slots, 0..) |*slot, i| {
            const item = try array_mod.getAxis0Item(heap, h, i);
            defer heap.release(item);
            slot.* = try binSearch(vm, sorted, item);
        }
        return out.finishTighten();
    }
    const dt = sorted.dtype;
    const compatible = switch (dt) {
        .sym => query.isSym(),
        .u8 => query.isChar(),
        else => query.isInt() or query.isFloat() or query.isBool(),
    };
    if (!compatible) return error.Type;
    var lo: usize = 0;
    var hi = array_mod.axis0Len(sorted);
    while (lo < hi) {
        const middle = lo + (hi - lo) / 2;
        const key = try array_mod.getElement(heap, sorted, middle);
        defer heap.release(key);
        if (verbs.compareValuesLex(vm, key, query) == .gt) hi = middle else lo = middle + 1;
    }
    return heap.intValue(@as(i64, @intCast(lo)) - 1);
}

const TextSource = struct {
    vm: *const Vm,
    kind: enum { sym, str, val },
    dense: *const DenseHeader,
    strings: *const heap_mod.StringArray,

    noinline fn init(vm: *const Vm, x: Value) ?TextSource {
        const hdr = array_mod.asArrayHeader(x) orelse return null;
        if (hdr.rank != 1) return null;
        if (hdr.kind == .string_array) {
            const sa: *const heap_mod.StringArray = @fieldParentPtr("header", hdr);
            return if (sa.len == 0) null else .{ .vm = vm, .kind = .str, .dense = undefined, .strings = sa };
        }
        if (hdr.kind != .dense_array) return null;
        const d: *const DenseHeader = @fieldParentPtr("header", hdr);
        if (d.len == 0) return null;
        if (hdr.dtype == .sym) return .{ .vm = vm, .kind = .sym, .dense = d, .strings = undefined };
        if (hdr.dtype != .val) return null;
        for (d.payloadConst(.val)) |it| {
            const ih = array_mod.asArrayHeader(it) orelse return null;
            if (ih.rank != 1 or ih.kind != .dense_array or ih.dtype != .u8) return null;
        }
        return .{ .vm = vm, .kind = .val, .dense = d, .strings = undefined };
    }

    inline fn len(self: TextSource) usize {
        return if (self.kind == .str) self.strings.len else self.dense.len;
    }

    noinline fn at(self: TextSource, i: usize) []const u8 {
        return switch (self.kind) {
            .sym => self.vm.symbols.nameOf(self.dense.payloadConst(.sym)[i]),
            .str => self.strings.sliceAt(i),
            .val => @as(*const DenseHeader, @fieldParentPtr("header", self.dense.payloadConst(.val)[i].asObj())).payloadConst(.u8),
        };
    }
};

noinline fn evalTextCountOrCmp(
    vm: *Vm,
    src: *const TextSource,
    sep: ?[]const u8,
    cmp: ?compile_mod.Code.TextCountCmp,
) KError!Value {
    const n = src.len();
    const cap = if (cmp) |c| c.matchCap() else std.math.maxInt(usize);
    const n_syms = vm.symbols.names.items.len;
    const sym_cache: ?[]u32 = if (src.kind == .sym and sep != null and n_syms <= n / 2)
        (vm.heap.backing.alloc(u32, n_syms) catch null)
    else
        null;
    defer if (sym_cache) |c| vm.heap.backing.free(c);
    if (sym_cache) |c| @memset(c, 0);

    var bit_out: Value = Value.nil();
    var bits: []u64 = &.{};
    var int_buf: []i64 = &.{};
    if (cmp != null) {
        bit_out = try array_mod.initDense(vm.heap, .bit, n);
        bits = @as(*DenseHeader, @fieldParentPtr("header", bit_out.asObj())).payloadMut(.bit);
        @memset(bits, 0);
    } else {
        int_buf = try vm.heap.backing.alloc(i64, n);
    }
    errdefer if (cmp != null) vm.heap.release(bit_out);
    defer if (int_buf.len != 0) vm.heap.backing.free(int_buf);

    const Job = struct {
        vm: *const Vm,
        src: *const TextSource,
        sep: ?[]const u8,
        cmp: ?compile_mod.Code.TextCountCmp,
        cap: usize,
        sym_cache: ?[]u32,
        bits: []u64,
        int_buf: []i64,

        noinline fn run(raw_ptr: *anyopaque, _: usize, r: morsel_mod.Range) void {
            const ctx: *const @This() = @ptrCast(@alignCast(raw_ptr));
            for (r.start..r.end) |i| {
                if ((i & 4095) == 0 and ctx.vm.cancelled.load(.monotonic)) return;
                const count: usize = if (ctx.sym_cache) |cache| blk: {
                    const id = ctx.src.dense.payloadConst(.sym)[i];
                    var v: usize = @atomicLoad(u32, &cache[id], .monotonic);
                    if (v == 0) {
                        v = 1 + splitMatchesBounded(ctx.vm.symbols.nameOf(id), ctx.sep.?, ctx.cap);
                        if (v <= std.math.maxInt(u32)) @atomicStore(u32, &cache[id], @intCast(v), .monotonic);
                    }
                    break :blk v;
                } else blk: {
                    const text = ctx.src.at(i);
                    break :blk if (ctx.sep) |d| 1 + splitMatchesBounded(text, d, ctx.cap) else text.len;
                };
                if (ctx.cmp) |c| {
                    if (c.eval(count)) array_mod.bitSet(ctx.bits, i, true);
                } else {
                    ctx.int_buf[i] = @intCast(count);
                }
            }
        }
    };
    var job = Job{
        .vm = vm,
        .src = src,
        .sep = sep,
        .cmp = cmp,
        .cap = cap,
        .sym_cache = sym_cache,
        .bits = bits,
        .int_buf = int_buf,
    };
    if (comptime morsel_mod.supported) {
        _ = morsel_mod.MorselPool.runOrSerialErased(vm.pool, 16_384, n, 4096, morsel_mod.default_max_workers, @ptrCast(&job), Job.run);
    } else {
        Job.run(@ptrCast(&job), 0, .{ .start = 0, .end = n });
    }
    try vm.checkCancelled();
    if (cmp != null) return bit_out;
    return try verbs.packTightInts(vm.heap, int_buf);
}

pub noinline fn containsLiteralMask(vm: *Vm, input: Value, literal: []const u8) KError!?Value {
    if (literal.len == 0) return null;
    const src = TextSource.init(vm, input) orelse return null;
    if (src.kind == .sym) return null;
    return try evalTextCountOrCmp(vm, &src, literal, .{ .op = .gt, .rhs = 1 });
}

// Borrow only for a pure count, comparison, or field selection. Never expose a
// slice to user code. Unknown bytecode shapes go through normal each dispatch.
noinline fn textEach(vm: *Vm, base: Value, x: Value) KError!?Value {
    const src = TextSource.init(vm, x) orelse return null;
    const cl: *const heap_mod.ClosureObj = @fieldParentPtr("header", base.asHeapHeader());
    if (cl.payload != .bytecode) return null;
    var single: [1]u8 = undefined;
    const plan = cl.payload.bytecode.code.textEachPlan(src.kind == .sym, &single) orelse return null;
    const len = src.len();

    if (plan.field) |index| {
        if (plan.intern) {
            const out = try array_mod.initDense(vm.heap, .sym, len);
            errdefer vm.heap.release(out);
            for (@as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.sym), 0..) |*slot, i| {
                if (i % 4096 == 0) try vm.checkCancelled();
                slot.* = try vm.symbols.intern(splitField(src.at(i), plan.separator.?, index));
            }
            return out;
        }
        const out = try table_mod.ValListBuilder.init(vm.heap, len);
        errdefer out.deinit();
        for (out.slots, 0..) |*slot, i| {
            if (i % 4096 == 0) try vm.checkCancelled();
            slot.* = try array_mod.fromString(vm.heap, splitField(src.at(i), plan.separator.?, index));
        }
        return out.val;
    }

    return try evalTextCountOrCmp(vm, &src, plan.separator, plan.cmp);
}

noinline fn evalEach(vm: *Vm, base: Value, args: []const Value) KError!Value {
    const heap = vm.heap;
    if (args.len == 1) {
        const x = args[0];
        if (isArray(base)) {
            const h = base.asObj();
            if (h.rank == 1 and (h.dtype.isNumeric() or h.dtype == .sym or h.dtype == .u8)) return binSearch(vm, h, x);
        }
        if (table_mod.isDict(x)) {
            const d: *const heap_mod.DictObj = @fieldParentPtr("header", x.asHeapHeader());
            const mapped = try evalEach(vm, base, &.{d.values});
            defer heap.release(mapped);
            return table_mod.makeDict(heap, d.keys, mapped);
        }
        if (table_mod.isTable(x)) {
            const t: *const heap_mod.TableObj = @fieldParentPtr("header", x.asHeapHeader());
            const nrows = table_mod.tableRowCount(t);
            const out = try table_mod.ValListBuilder.init(heap, nrows);
            errdefer out.deinit();
            for (0..nrows) |r| {
                const row = try table_mod.tableLookup(heap, t, Value.inlineInt(@intCast(r)));
                defer heap.release(row);
                out.slots[r] = try vm.callValue(base, &.{row});
            }
            return out.finishTighten();
        }
        if (!isArray(x)) return vm.callValue(base, &.{x});
        const hdr = x.asObj();

        // Contiguous/strided N-D last-2D transpose (`+'K` on rank 3, `(+')'K` on rank 4),
        // plus N-D last-axis row reduction & argmax fast paths:
        // rank 2: `+/ 'z`, `|/ 'z`, `&/ 'z`, `(*>)'z`;
        // rank 3: `(+/')'z`, `(|/')'z`, `(&/')'z`, `((*>)')'z`; rank 4: `((|/')')'z`, etc.
        if (hdr.rank >= 2 and hdr.dtype.isNumeric()) {
            const chain = unwrapEachChain(base);
            const target_rank: u8 = 2 + chain.depth;

            // O(1) zero-copy batched last-2-dims transpose: `+'K` on rank-3 `[B,T,D]->[B,D,T]`, `(+')'K` on rank-4 `[B,H,T,D]->[B,H,D,T]`
            if (chain.inner.tag() == .builtin and chain.inner.asBuiltin() == .add and hdr.rank == 3 + chain.depth) {
                return array_mod.transposeLast2D(heap, @constCast(hdr));
            }

            if (hdr.rank == target_rank) {
                var d_buf: [1]usize = undefined;
                const dims = array_mod.arrayDims(hdr, &d_buf);
                const cols = dims[dims.len - 1];
                if (cols > 0) {
                    var rows: usize = 1;
                    for (dims[0 .. dims.len - 1]) |d| rows *= d;
                    const out_dims: ?[]const usize = if (dims.len > 2) dims[0 .. dims.len - 1] else null;

                    if (matchRowReduce(chain.inner)) |rop| {
                        if (comptime gpu_mod.is_gpu_host) {
                            if (rop == .sum and hdr.kind == .dense_array and isGpuFloatDType(hdr.dtype)) {
                                const ad: *const DenseHeader = @fieldParentPtr("header", hdr);
                                const eager_ok = if (comptime gpu_mod.is_metal)
                                    (vm.gpu_mode == .metal and ad.len >= 65_536)
                                else
                                    ((vm.gpu_mode == .metal and ad.len >= 65_536) or ad.len >= gpu_mod.default_unary_min_len);
                                if (hdr.flags.gpu_cached or eager_ok) {
                                    if (vm.ensureGpu()) |g| {
                                        const out = try heap.allocDense(.f32, rows, out_dims);
                                        errdefer heap.releaseHeader(&out.header);
                                        const gpu_rop: gpu_mod.ReduceOp = switch (rop) {
                                            .sum => .sum,
                                            .min => .min,
                                            .max => .max,
                                        };
                                        if (g.reduceRowsF32Resident(gpu_rop, ad, out, rows, cols)) {
                                            return Value.obj(&out.header);
                                        }
                                        heap.releaseHeader(&out.header);
                                    }
                                }
                            }
                        }
                        return kernels.reduceRows2D(heap, vm.pool, rop, hdr);
                    }
                    if (matchRowArgmax(chain.inner)) |desc| {
                        if (comptime gpu_mod.is_gpu_host) {
                            if (hdr.kind == .dense_array and isGpuFloatDType(hdr.dtype)) {
                                const ad: *const DenseHeader = @fieldParentPtr("header", hdr);
                                const eager_ok = if (comptime gpu_mod.is_metal)
                                    (vm.gpu_mode == .metal and ad.len >= 65_536)
                                else
                                    ((vm.gpu_mode == .metal and ad.len >= 65_536) or ad.len >= gpu_mod.default_unary_min_len);
                                if (hdr.flags.gpu_cached or eager_ok) {
                                    if (vm.ensureGpu()) |g| {
                                        const out = try heap.allocDense(.i32, rows, out_dims);
                                        errdefer heap.releaseHeader(&out.header);
                                        if (g.argmaxRowsF32Resident(desc, ad, out, rows, cols)) {
                                            return Value.obj(&out.header);
                                        }
                                        heap.releaseHeader(&out.header);
                                    }
                                }
                            }
                        }
                        return kernels.argmaxRows2D(heap, vm.pool, desc, hdr);
                    }
                }
            }
        }

        if (@import("builtin").mode != .small and hdr.rank == 1 and base.tag() == .closure and vm.max_steps == 0) {
            if (vm.useShortcuts()) if (try textEach(vm, base, x)) |result| return result;
        }

        // Count each directly on string offsets or borrowed list elements.
        const boxed = @import("builtin").mode != .small and hdr.dtype == .val and hdr.rank == 1 and hdr.kind == .dense_array;
        if (hdr.kind == .string_array or boxed) {
            const is_count = (base.tag() == .builtin and (base.asBuiltin() == .take or base.asBuiltin() == .count)) or blk: {
                if (base.tag() == .closure) {
                    const c: *const heap_mod.ClosureObj = @fieldParentPtr("header", base.asHeapHeader());
                    if (c.payload == .forced_monad and c.payload.forced_monad.verb == .take) break :blk true;
                }
                break :blk false;
            };
            if (is_count and boxed and vm.max_steps == 0) {
                const dense: *const DenseHeader = @fieldParentPtr("header", hdr);
                const out = try table_mod.ValListBuilder.init(heap, dense.len);
                errdefer out.deinit();
                for (dense.payloadConst(.val), out.slots) |item, *slot| {
                    try vm.checkCancelled();
                    slot.* = if (isArray(item))
                        try heap.intValue(@intCast(array_mod.axis0Len(item.asObj())))
                    else
                        try vm.callValue(base, &.{item});
                }
                return out.finishTighten();
            }
            if (is_count and !boxed) {
                const sa: *const heap_mod.StringArray = @fieldParentPtr("header", hdr);
                if (sa.len == 0) return array_mod.initDense(heap, .val, 0);
                if (sa.bytes.len <= std.math.maxInt(i32)) {
                    const out_d = try heap.allocDense(.i32, sa.len, null);
                    const dst = out_d.payloadMut(.i32);
                    for (0..sa.len) |i| dst[i] = @intCast(sa.offsets[i + 1] - sa.offsets[i]);
                    return Value.obj(&out_d.header);
                }
                const out_d = try heap.allocDense(.i64, sa.len, null);
                const dst = out_d.payloadMut(.i64);
                for (0..sa.len) |i| dst[i] = @intCast(sa.offsets[i + 1] - sa.offsets[i]);
                return Value.obj(&out_d.header);
            }
        }

        const len = array_mod.axis0Len(hdr);
        const out = try table_mod.ValListBuilder.init(heap, len);
        errdefer out.deinit();
        for (0..len) |i| {
            const elem = try array_mod.getAxis0Item(heap, hdr, i);
            defer heap.release(elem);
            out.slots[i] = try vm.callValue(base, &.{elem});
        }
        return out.finishTighten();
    }

    if (args.len == 2) {
        const a = args[0];
        const b = args[1];
        if (table_mod.isDict(a) and table_mod.isDict(b)) {
            return verbs.pairDicts(vm, @fieldParentPtr("header", a.asObj()), @fieldParentPtr("header", b.asObj()), .{ .each = base });
        }
        // Fast columnar horizontal join: `t1 ,' t2` -> `+ ((+t1) , (+t2))`
        if (table_mod.isTable(a) and table_mod.isTable(b) and base.tag() == .builtin and base.asBuiltin() == .concat) {
            const ta: *const heap_mod.TableObj = @fieldParentPtr("header", a.asHeapHeader());
            const tb: *const heap_mod.TableObj = @fieldParentPtr("header", b.asHeapHeader());
            if (table_mod.tableRowCount(ta) != table_mod.tableRowCount(tb)) return error.Length;
            const da = try table_mod.tableToDict(heap, ta);
            defer heap.release(da);
            const db = try table_mod.tableToDict(heap, tb);
            defer heap.release(db);
            const merged = try verbs.evalDyad(vm, .comma, da, db);
            defer heap.release(merged);
            return table_mod.dictToTable(heap, @fieldParentPtr("header", merged.asObj()));
        }
        const a_tbl = table_mod.isTable(a);
        const b_tbl = table_mod.isTable(b);
        const a_arr = isArray(a);
        const b_arr = isArray(b);
        const a_seq = a_arr or a_tbl;
        const b_seq = b_arr or b_tbl;
        if (!a_seq and !b_seq) return vm.callValue(base, &.{ a, b });
        const al: usize = if (a_arr) array_mod.axis0Len(a.asObj()) else if (a_tbl) table_mod.tableRowCount(@fieldParentPtr("header", a.asHeapHeader())) else 0;
        const bl: usize = if (b_arr) array_mod.axis0Len(b.asObj()) else if (b_tbl) table_mod.tableRowCount(@fieldParentPtr("header", b.asHeapHeader())) else 0;
        const len: usize = if (a_seq and b_seq) blk: {
            if (al != bl) return error.Length;
            break :blk al;
        } else if (a_seq) al else bl;

        const out = try table_mod.ValListBuilder.init(heap, len);
        errdefer out.deinit();
        for (0..len) |i| {
            const ea = if (a_arr)
                try array_mod.getAxis0Item(heap, a.asObj(), i)
            else if (a_tbl)
                try table_mod.tableLookup(heap, @fieldParentPtr("header", a.asHeapHeader()), Value.inlineInt(@intCast(i)))
            else
                heap.retain(a);
            defer heap.release(ea);
            const eb = if (b_arr)
                try array_mod.getAxis0Item(heap, b.asObj(), i)
            else if (b_tbl)
                try table_mod.tableLookup(heap, @fieldParentPtr("header", b.asHeapHeader()), Value.inlineInt(@intCast(i)))
            else
                heap.retain(b);
            defer heap.release(eb);
            out.slots[i] = try vm.callValue(base, &.{ ea, eb });
        }
        return out.finishTighten();
    }

    // Multi-arg each: `f'[xs; ys; zs; ...]`
    if (args.len >= 3 and args.len <= 16) {
        const n = (try multiArgLen(args)) orelse return vm.callValue(base, args);
        const out = try table_mod.ValListBuilder.init(heap, n);
        errdefer out.deinit();
        var call_buf: [16]Value = undefined;
        for (0..n) |i| {
            try loadMultiArgs(heap, args, i, call_buf[0..args.len]);
            defer for (call_buf[0..args.len]) |v| heap.release(v);
            out.slots[i] = try vm.callValue(base, call_buf[0..args.len]);
        }
        return out.finishTighten();
    }

    return error.Arity;
}

noinline fn evalEachRight(vm: *Vm, base: Value, args: []const Value) KError!Value {
    if (args.len != 2) return error.Arity;
    const heap = vm.heap;
    const lhs = args[0];
    const rhs = args[1];
    if (!isArray(rhs)) return vm.callValue(base, &.{ lhs, rhs });
    const rh = rhs.asObj();
    // Contiguous N-D trailing-axis (row/bias) broadcast: `b +/: mat` -> rank-R `(..., M, N)` dense
    if (isArray(lhs) and rh.rank >= 2 and lhs.asObj().rank == 1 and rh.dtype.isNumeric() and lhs.asObj().dtype.isNumeric()) {
        if (matchBuiltinBinaryOp(base)) |bop| {
            const lh = lhs.asObj();
            var r_buf: [1]usize = undefined;
            const rdims = array_mod.arrayDims(rh, &r_buf);
            if (array_mod.arrayLen(lh) == rdims[rdims.len - 1]) {
                if (try tryGpuBroadcast2DRow(vm, bop, rh, lh, true)) |gv| return gv;
                return kernels.broadcast2DReuse(heap, vm.pool, bop, rh, lh, true, true, null);
            }
        }
    }
    const len = array_mod.axis0Len(rh);
    const out = try table_mod.ValListBuilder.init(heap, len);
    errdefer out.deinit();
    for (0..len) |i| {
        const eb = try array_mod.getAxis0Item(heap, rh, i);
        defer heap.release(eb);
        out.slots[i] = try vm.callValue(base, &.{ lhs, eb });
    }
    return out.finishTighten();
}

noinline fn isSumProdCompose(base: Value) bool {
    if (base.tag() != .closure) return false;
    const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", base.asHeapHeader());
    switch (clos.payload) {
        .composition => |comp| {
            if (comp.g.tag() != .builtin or comp.g.asBuiltin() != .mul) return false;
            if (comp.f.tag() != .closure) return false;
            const fc: *const heap_mod.ClosureObj = @fieldParentPtr("header", comp.f.asHeapHeader());
            return switch (fc.payload) {
                .derived => |d| d.adverb == .over and d.base.tag() == .builtin and d.base.asBuiltin() == .add,
                else => false,
            };
        },
        else => return false,
    }
}

noinline fn evalEachLeft(vm: *Vm, base: Value, args: []const Value) KError!Value {
    if (args.len != 2) return error.Arity;
    const heap = vm.heap;
    const lhs = args[0];
    const rhs = args[1];
    if (!isArray(lhs)) return vm.callValue(base, &.{ lhs, rhs });
    const lh = lhs.asObj();

    // Idiomatic K matmul fusion: `(+/*)\:[A; B]` -> 2D BLAS / Apple Metal GEMM
    if (isArray(rhs) and isSumProdCompose(base)) {
        const rh = rhs.asObj();
        const min_dim: usize = if (vm.gpu_mode == .metal) 128 else 512;
        const maybe_large = array_mod.arrayLen(lh) >= min_dim;
        const gpu = if (maybe_large) vm.ensureGpu() else vm.gpu;
        if (lh.rank == 2 and rh.rank == 2 and lh.dtype.isFloat() and lh.dtype == rh.dtype) {
            return kernels.matmul2DWithGpu(heap, gpu, vm.pool, lh, rh);
        }
        if (try kernels.tryMatmulRowLists(heap, gpu, vm.pool, lh, rh)) |mat_val| {
            return mat_val;
        }
    }

    // Contiguous N-D trailing-axis (row/bias) broadcast: `mat +\: b` -> rank-R `(..., M, N)` dense
    if (isArray(rhs) and lh.rank >= 2 and rhs.asObj().rank == 1 and lh.dtype.isNumeric() and rhs.asObj().dtype.isNumeric()) {
        if (matchBuiltinBinaryOp(base)) |bop| {
            const rh = rhs.asObj();
            var l_buf: [1]usize = undefined;
            const ldims = array_mod.arrayDims(lh, &l_buf);
            if (array_mod.arrayLen(rh) == ldims[ldims.len - 1]) {
                if (try tryGpuBroadcast2DRow(vm, bop, lh, rh, false)) |gv| return gv;
                return kernels.broadcast2DReuse(heap, vm.pool, bop, lh, rh, true, false, null);
            }
        }
    }

    const len = array_mod.axis0Len(lh);
    // Each-left over integer divisors (`divs !\: x`) produces a tightened integer vector.
    if (lh.rank == 1 and lh.dtype.isSignedInt() and rhs.isInt() and
        base.tag() == .builtin and base.asBuiltin() == .iota)
    {
        if (len == 0) return heap.retain(lhs);
        if (vm.useShortcuts()) return verbs.eachLeftDivModInt(heap, lh, len, rhs.asInt());
    }
    const out = try table_mod.ValListBuilder.init(heap, len);
    errdefer out.deinit();
    for (0..len) |i| {
        const ea = try array_mod.getAxis0Item(heap, lh, i);
        defer heap.release(ea);
        out.slots[i] = try vm.callValue(base, &.{ ea, rhs });
    }
    return out.finishTighten();
}

noinline fn slidingWindows(vm: *Vm, width_arg: i64, x: Value, apply: ?Value) KError!Value {
    const heap = vm.heap;
    if (!isArray(x)) return error.Type;
    if (width_arg < 0) return error.Domain;
    const h = x.asObj();
    const n = array_mod.axis0Len(h);
    const width = std.math.cast(usize, width_arg) orelse return error.Length;
    if (width > n) {
        if (apply == null and h.rank == 1 and h.dtype != .val)
            return array_mod.initDenseWithShape(heap, h.dtype, &.{ 0, width });
        return array_mod.initDense(heap, .val, 0);
    }
    const out = try table_mod.ValListBuilder.init(heap, n - width + 1);
    errdefer out.deinit();
    for (out.slots, 0..) |*slot, i| {
        if (i & 0x3fff == 0) try vm.checkCancelled();
        const win = if (h.dtype == .val and h.rank == 1 and h.kind != .string_array) blk: {
            const row = try table_mod.ValListBuilder.init(heap, width);
            errdefer row.deinit();
            for (row.slots, 0..) |*item, j| item.* = try array_mod.getElement(heap, h, i + j);
            break :blk try row.finishTighten();
        } else try array_mod.sliceAxis0(heap, h, i, width, 1);
        if (apply) |f| {
            defer heap.release(win);
            slot.* = try vm.callValue(f, &.{win});
        } else slot.* = win;
    }
    return out.finishTighten();
}

// Compare overlapping slices, then insert the implicit seed at bit zero.
// The last word has no input when len is 1 modulo 64.
noinline fn comparePrior(heap: *Heap, op: kernels.CompareOp, hdr: *const heap_mod.ObjHeader, n: usize) KError!?Value {
    if (hdr.dtype != .i64 and hdr.dtype != .i32 and !(hdr.dtype == .sym and op == .equal)) return null;
    const raw = array_mod.contiguousBytes(hdr) orelse return null;
    const out = try heap.allocDense(.bit, n, null);
    const words = out.payloadMut(.bit);
    words[words.len - 1] = 0;
    var carry: u64 = 0;
    // Symbol ids support equality only. Ordering requires the symbol text.
    if (hdr.dtype == .i64) {
        const src = @as([*]const i64, @ptrCast(@alignCast(raw)))[0..n];
        carry = @intFromBool(op == .equal and src[0] == value_mod.int_null);
        kernels.compareWordRange(i64, op, src[1..], src[0 .. n - 1], words, 0, heap_mod.DType.bitWordCount(n - 1), n - 1);
    } else {
        const src = @as([*]const i32, @ptrCast(@alignCast(raw)))[0..n];
        if (hdr.dtype == .sym) carry = @intFromBool(src[0] == 0);
        kernels.compareWordRange(i32, op, src[1..], src[0 .. n - 1], words, 0, heap_mod.DType.bitWordCount(n - 1), n - 1);
    }
    for (words) |*word| {
        const next = word.* >> 63;
        word.* = (word.* << 1) | carry;
        carry = next;
    }
    return Value.obj(&out.header);
}

noinline fn evalEachPrior(vm: *Vm, base: Value, args: []const Value) KError!Value {
    const heap = vm.heap;
    if (base.isInt() and args.len == 1) return slidingWindows(vm, base.asInt(), args[0], null);
    if (args.len == 1) {
        const x = args[0];
        if (table_mod.isDict(x)) {
            const d: *const heap_mod.DictObj = @fieldParentPtr("header", x.asHeapHeader());
            const res = try evalEachPrior(vm, base, &.{d.values});
            defer heap.release(res);
            return table_mod.makeDict(heap, d.keys, res);
        }
        if (table_mod.isTable(x)) {
            const t: *const heap_mod.TableObj = @fieldParentPtr("header", x.asHeapHeader());
            if (base.tag() == .builtin) {
                const Ctx = struct { vm: *Vm, base: Value };
                return table_mod.mapTableColumns(heap, t, Ctx{ .vm = vm, .base = base }, struct {
                    fn f(c: Ctx, col: Value) KError!Value {
                        return evalEachPrior(c.vm, c.base, &.{col});
                    }
                }.f);
            }
            const nrows = table_mod.tableRowCount(t);
            const out = try table_mod.ValListBuilder.init(heap, nrows);
            errdefer out.deinit();
            if (nrows > 0) {
                out.slots[0] = try table_mod.tableLookup(heap, t, Value.inlineInt(0));
                for (1..nrows) |r| {
                    const cur = try table_mod.tableLookup(heap, t, Value.inlineInt(@intCast(r)));
                    defer heap.release(cur);
                    const prev = try table_mod.tableLookup(heap, t, Value.inlineInt(@intCast(r - 1)));
                    defer heap.release(prev);
                    out.slots[r] = try vm.callValue(base, &.{ cur, prev });
                }
            }
            return out.finishTighten();
        }
        if (!isArray(x)) return heap.retain(x);
        const hdr = x.asObj();
        const len = array_mod.axis0Len(hdr);
        // Equality and match compare the first item with an implicit null.
        const comparison = hdr.rank == 1 and base.tag() == .builtin and switch (base.asBuiltin()) {
            .less, .more, .equal, .not => true,
            else => false,
        };
        if (len == 0) return array_mod.initDense(heap, if (comparison) .bit else hdr.dtype, 0);
        if (comparison) {
            const op: kernels.CompareOp = switch (base.asBuiltin()) {
                .less => .less,
                .more => .more,
                else => .equal,
            };
            if (vm.useShortcuts()) if (try comparePrior(heap, op, hdr, len)) |result| return result;
        }
        const out = try table_mod.ValListBuilder.init(heap, len);
        errdefer out.deinit();
        const first = try array_mod.getAxis0Item(heap, hdr, 0);
        if (comparison) {
            defer heap.release(first);
            const equality = base.asBuiltin() == .equal or base.asBuiltin() == .not;
            out.slots[0] = Value.fromBool(equality and verbs.isScalarNull(first));
        } else if (first.isChar() and base.tag() == .builtin and switch (base.asBuiltin()) {
            .add, .sub, .mul, .div, .minimum, .maximum => true,
            else => false,
        }) {
            out.slots[0] = Value.inlineInt(@as(i8, @bitCast(first.asChar())));
        } else if (base.tag() == .builtin and base.asBuiltin() == .identity) {
            defer heap.release(first);
            out.slots[0] = try verbs.itemFill(heap, hdr);
        } else if (base.tag() == .builtin and base.asBuiltin() == .concat and table_mod.isAtom(first)) {
            defer heap.release(first);
            out.slots[0] = try table_mod.enlistScalar(heap, first);
        } else out.slots[0] = first;
        for (1..len) |i| {
            const cur = try array_mod.getAxis0Item(heap, hdr, i);
            defer heap.release(cur);
            const prev = try array_mod.getAxis0Item(heap, hdr, i - 1);
            defer heap.release(prev);
            out.slots[i] = try vm.callValue(base, &.{ cur, prev });
        }
        return out.finishTighten();
    }

    if (args.len == 2) {
        const seed = args[0];
        const x = args[1];
        if (!isArray(x)) return vm.callValue(base, &.{ x, seed });
        const hdr = x.asObj();
        const len = array_mod.axis0Len(hdr);

        // A monad consumes each window. A dyad uses the explicit seed.
        if (seed.isInt() and base.tag() == .closure) {
            if (isMonadicClosure(base) or closureArity(base) == 1 or isReduction(base))
                return slidingWindows(vm, seed.asInt(), x, base);
        }

        // Word-level 64x fast path for `seed &': bit_arr` and `seed |': bit_arr` (e.g. `0&':s=" "`)
        if (base.tag() == .builtin and hdr.rank == 1 and hdr.dtype == .bit and (seed.isBool() or (seed.isInt() and (seed.asInt() == 0 or seed.asInt() == 1)))) {
            const bid = base.asBuiltin();
            if (bid == .minimum or bid == .maximum) {
                if (array_mod.contiguousSlice(.bit, hdr)) |src_words| {
                    const out = try array_mod.initDense(heap, .bit, len);
                    errdefer heap.release(out);
                    const dst_words = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.bit);
                    var carry: u64 = if (seed.isBool()) @intFromBool(seed.asBool()) else @intCast(seed.asInt());
                    for (src_words, dst_words) |w, *d| {
                        const prev_w = (w << 1) | carry;
                        d.* = if (bid == .minimum) (w & prev_w) else (w | prev_w);
                        carry = w >> 63;
                    }
                    array_mod.clearUnusedBitTail(dst_words, len);
                    return out;
                }
            }
        }

        const out = try array_mod.initDense(heap, .val, len);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        var prev = heap.retain(seed);
        defer heap.release(prev);
        for (0..len) |i| {
            const cur = try array_mod.getAxis0Item(heap, hdr, i);
            defer heap.release(cur);
            slots[i] = try vm.callValue(base, &.{ cur, prev });
            heap.release(prev);
            prev = heap.retain(cur);
        }
        return table_mod.tightenList(heap, out);
    }

    return error.Arity;
}

// ---------------------------------------------------------------------------
// String Join/Split & Base Encode/Decode Helpers
// ---------------------------------------------------------------------------

noinline fn extractSepSlice(heap: *Heap, sep_val: Value, sep_single: *[1]u8, sep_owned: *?*DenseHeader) KError![]const u8 {
    if (sep_val.isChar()) {
        sep_single[0] = sep_val.asChar();
        return sep_single;
    }
    const d = try array_mod.ensureDense(heap, @constCast(sep_val.asObj()));
    sep_owned.* = d;
    return d.payloadConst(.u8);
}

noinline fn stringJoin(heap: *Heap, sep_val: Value, list_val: Value) KError!Value {
    if (!isArray(list_val)) return error.Type;
    var sep_single: [1]u8 = undefined;
    var sep_owned: ?*DenseHeader = null;
    defer if (sep_owned) |d| heap.releaseHeader(&d.header);
    const sep = try extractSepSlice(heap, sep_val, &sep_single, &sep_owned);

    const lh = list_val.asObj();
    if (lh.kind == .string_array) {
        const sa: *const heap_mod.StringArray = @fieldParentPtr("header", lh);
        if (sa.len == 0) return array_mod.initDense(heap, .u8, 0);
        const sep_total = std.math.mul(usize, sa.len - 1, sep.len) catch return error.OutOfMemory;
        const total_out = std.math.add(usize, sa.bytes.len, sep_total) catch return error.OutOfMemory;
        const out_val = try array_mod.initDense(heap, .u8, total_out);
        const dst = @as(*DenseHeader, @fieldParentPtr("header", out_val.asObj())).payloadMut(.u8);
        if (sep.len == 0) {
            if (sa.bytes.len > 0) @memcpy(dst, sa.bytes);
            return out_val;
        }
        var p: usize = 0;
        for (0..sa.len) |i| {
            if (i > 0) {
                @memcpy(dst[p .. p + sep.len], sep);
                p += sep.len;
            }
            const s = sa.sliceAt(i);
            if (s.len > 0) {
                @memcpy(dst[p .. p + s.len], s);
                p += s.len;
            }
        }
        return out_val;
    }
    const len = array_mod.arrayLen(lh);
    var out: std.ArrayListUnmanaged(u8) = .empty;
    defer out.deinit(heap.backing);
    for (0..len) |i| {
        if (i > 0) try out.appendSlice(heap.backing, sep);
        const elem = try array_mod.getElement(heap, lh, i);
        defer heap.release(elem);
        if (elem.isChar()) {
            try out.append(heap.backing, elem.asChar());
        } else if (isArray(elem) and elem.asObj().dtype == .u8) {
            const d = try array_mod.ensureDense(heap, @constCast(elem.asObj()));
            defer heap.releaseHeader(&d.header);
            try out.appendSlice(heap.backing, d.payloadConst(.u8));
        } else return error.Type;
    }
    return array_mod.fromSlice(heap, .u8, out.items);
}

// Missing string-array entries index as empty byte vectors.
const Split = struct {
    text: []const u8,
    sep: []const u8,
    pos: ?usize = 0,

    noinline fn next(self: *Split) ?[]const u8 {
        const start = self.pos orelse return null;
        const end = array_mod.findBytes(self.text, start, self.sep) orelse {
            self.pos = null;
            return self.text[start..];
        };
        self.pos = end + self.sep.len;
        return self.text[start..end];
    }
};

noinline fn splitField(text: []const u8, sep: []const u8, field: usize) []const u8 {
    var it = Split{ .text = text, .sep = sep };
    for (0..field) |_| _ = it.next() orelse return "";
    return it.next() orelse "";
}

noinline fn splitMatchesBounded(text: []const u8, sep: []const u8, limit: usize) usize {
    var matches: usize = 0;
    if (sep.len == 1) {
        const b = sep[0];
        if (limit >= text.len) {
            for (text) |c| matches += @intFromBool(c == b);
            return matches;
        }
        var pos: usize = 0;
        while (matches < limit) {
            const hit = std.mem.indexOfScalarPos(u8, text, pos, b) orelse break;
            matches += 1;
            pos = hit + 1;
        }
        return matches;
    }
    var search_pos: usize = 0;
    while (matches < limit) {
        const hit = array_mod.findBytes(text, search_pos, sep) orelse break;
        matches += 1;
        search_pos = hit + sep.len;
    }
    return matches;
}

inline fn splitMatches(text: []const u8, sep: []const u8) usize {
    return splitMatchesBounded(text, sep, std.math.maxInt(usize));
}

noinline fn stringSplit(heap: *Heap, sep_val: Value, str_val: Value) KError!Value {
    if (!isArray(str_val) or str_val.asObj().dtype != .u8) return error.Type;
    const str_dense = try array_mod.ensureDense(heap, @constCast(str_val.asObj()));
    defer heap.releaseHeader(&str_dense.header);
    const text = str_dense.payloadConst(.u8);

    var sep_single: [1]u8 = undefined;
    var sep_owned: ?*DenseHeader = null;
    defer if (sep_owned) |d| heap.releaseHeader(&d.header);
    const sep = try extractSepSlice(heap, sep_val, &sep_single, &sep_owned);

    if (sep.len > 0 and text.len <= std.math.maxInt(u32)) {
        const matches = splitMatches(text, sep);
        const n_parts = matches + 1;
        const total_bytes = text.len - matches * sep.len;
        const sa = try heap.allocStringArray(n_parts, total_bytes);
        var bpos: usize = 0;
        var idx: usize = 0;
        sa.offsets[0] = 0;
        if (matches == 0) {
            @memcpy(sa.bytes, text);
            sa.offsets[1] = @intCast(text.len);
            return Value.obj(&sa.header);
        }
        var it = Split{ .text = text, .sep = sep };
        while (it.next()) |chunk| {
            if (chunk.len > 0) {
                @memcpy(sa.bytes[bpos .. bpos + chunk.len], chunk);
                bpos += chunk.len;
            }
            idx += 1;
            sa.offsets[idx] = @intCast(bpos);
        }
        return Value.obj(&sa.header);
    }

    var parts: std.ArrayListUnmanaged(Value) = .empty;
    defer {
        for (parts.items) |p| heap.release(p);
        parts.deinit(heap.backing);
    }

    if (sep.len == 0) {
        try parts.ensureTotalCapacityPrecise(heap.backing, text.len);
        for (text) |c| parts.appendAssumeCapacity(try array_mod.fromSlice(heap, .u8, &.{c}));
    } else {
        var it = Split{ .text = text, .sep = sep };
        while (it.next()) |chunk| {
            try parts.ensureUnusedCapacity(heap.backing, 1);
            parts.appendAssumeCapacity(try array_mod.fromSlice(heap, .u8, chunk));
        }
    }
    return listFromSliceTighten(heap, parts.items);
}

noinline fn getIntElem(heap: *Heap, hdr: *const heap_mod.ObjHeader, idx: usize) KError!i64 {
    const e = try array_mod.getElement(heap, hdr, idx);
    defer heap.release(e);
    if (!e.isInt()) return error.Type;
    return e.asInt();
}

noinline fn baseDecode(heap: *Heap, base_val: Value, digits_val: Value) KError!Value {
    if (!isArray(digits_val)) {
        if (digits_val.isInt()) return heap.retain(digits_val);
        return error.Type;
    }
    const dh = digits_val.asObj();
    const len = array_mod.arrayLen(dh);

    // Matrix-column decode: e.g. `2/(1 1 0;0 1 0;1 0 1)` -> `5 2 1`
    if (dh.dtype == .val and len > 0) {
        const first = try array_mod.getElement(heap, dh, 0);
        defer heap.release(first);
        if (isArray(first)) {
            const ncols = array_mod.arrayLen(first.asObj());
            const out = try array_mod.initDense(heap, .i64, ncols);
            errdefer heap.release(out);
            const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
            @memset(dst, 0);
            for (0..len) |r| {
                const row = try array_mod.getElement(heap, dh, r);
                defer heap.release(row);
                if (!isArray(row) or array_mod.arrayLen(row.asObj()) != ncols) return error.Length;
                const b: i64 = if (base_val.isInt()) base_val.asInt() else try getIntElem(heap, base_val.asObj(), r);
                for (0..ncols) |c| {
                    const d = try getIntElem(heap, row.asObj(), c);
                    dst[c] = dst[c] * b + d;
                }
            }
            return out;
        }
    }

    var acc: i64 = 0;
    if (base_val.isInt()) {
        const b = base_val.asInt();
        for (0..len) |i| {
            const d = try getIntElem(heap, dh, i);
            acc = acc * b + d;
        }
        return heap.intValue(acc);
    }
    const bh = base_val.asObj();
    if (array_mod.arrayLen(bh) != len) return error.Length;
    for (0..len) |i| {
        const b = try getIntElem(heap, bh, i);
        const d = try getIntElem(heap, dh, i);
        acc = acc * b + d;
    }
    return heap.intValue(acc);
}

noinline fn encodeScalarBase(allocator: std.mem.Allocator, b: i64, start_rem: i64) KError![]i64 {
    if (b == 0 or b == 1 or b == -1) return error.Domain;
    var digits: std.ArrayListUnmanaged(i64) = .empty;
    errdefer digits.deinit(allocator);
    var rem = start_rem;
    if (b > 0) {
        if (rem < 0) return error.Domain;
        while (rem > 0) {
            try digits.append(allocator, @mod(rem, b));
            rem = @divFloor(rem, b);
        }
    } else {
        // Negative radix (e.g. `-3\146`, `-2\-10`)
        const abs_b = -b;
        while (rem != 0) {
            const d = @mod(rem, abs_b);
            try digits.append(allocator, d);
            rem = @divExact(rem - d, b);
        }
    }
    std.mem.reverse(i64, digits.items);
    return digits.toOwnedSlice(allocator);
}

noinline fn baseEncode(heap: *Heap, base_val: Value, n_val: Value) KError!Value {
    // Vector right: `b \ vec` -> matrix (list of digit rows)
    if (isArray(n_val)) {
        const nh = n_val.asObj();
        const ncols = array_mod.arrayLen(nh);
        if (base_val.isInt()) {
            const b = base_val.asInt();
            if (ncols == 0) return array_mod.emptyWithPrototype(heap, try array_mod.initDense(heap, .i64, 0));
            var cols = try heap.backing.alloc([]i64, ncols);
            var built: usize = 0;
            defer {
                for (cols[0..built]) |sl| heap.backing.free(sl);
                heap.backing.free(cols);
            }
            var max_rows: usize = 0;
            for (0..ncols) |c| {
                const v = try getIntElem(heap, nh, c);
                cols[c] = try encodeScalarBase(heap.backing, b, v);
                built += 1;
                max_rows = @max(max_rows, cols[c].len);
            }
            const out = try array_mod.initDense(heap, .val, max_rows);
            errdefer heap.release(out);
            const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
            @memset(slots, Value.nil());
            for (0..max_rows) |r| {
                const row = try array_mod.initDense(heap, .i64, ncols);
                const rdst = @as(*DenseHeader, @fieldParentPtr("header", row.asObj())).payloadMut(.i64);
                for (0..ncols) |c| {
                    const pad = max_rows - cols[c].len;
                    rdst[c] = if (r < pad) 0 else cols[c][r - pad];
                }
                slots[r] = row;
            }
            return out;
        }
        // Fixed vector base `bh \ vec`
        const bh = base_val.asObj();
        const nrows = array_mod.arrayLen(bh);
        const out = try array_mod.initDense(heap, .val, nrows);
        errdefer heap.release(out);
        const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
        @memset(slots, Value.nil());
        for (0..nrows) |r| {
            slots[r] = try array_mod.initDense(heap, .i64, ncols);
        }
        for (0..ncols) |c| {
            var rem = try getIntElem(heap, nh, c);
            var r: usize = nrows;
            while (r > 0) {
                r -= 1;
                const b = try getIntElem(heap, bh, r);
                const rdst = @as(*DenseHeader, @fieldParentPtr("header", slots[r].asObj())).payloadMut(.i64);
                if (b == 0) {
                    rdst[c] = rem;
                    rem = 0;
                } else {
                    rdst[c] = @mod(rem, b);
                    rem = @divFloor(rem, b);
                }
            }
        }
        return out;
    }

    if (!n_val.isInt()) return error.Type;
    var rem = n_val.asInt();
    if (base_val.isInt()) {
        const b = base_val.asInt();
        const digits = try encodeScalarBase(heap.backing, b, rem);
        defer heap.backing.free(digits);
        return array_mod.fromSlice(heap, .i64, digits);
    }
    const bh = base_val.asObj();
    const len = array_mod.arrayLen(bh);
    const out = try array_mod.initDense(heap, .i64, len);
    errdefer heap.release(out);
    const dst = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.i64);
    var i: usize = len;
    while (i > 0) {
        i -= 1;
        const b = try getIntElem(heap, bh, i);
        if (b == 0) {
            dst[i] = rem;
            rem = 0;
        } else {
            dst[i] = @mod(rem, b);
            rem = @divFloor(rem, b);
        }
    }
    return out;
}

fn isCallable(v: Value) bool {
    return v.tag() == .builtin or v.tag() == .closure;
}

noinline fn closureArity(v: Value) ?usize {
    if (v.tag() != .closure) return null;
    const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", v.asHeapHeader());
    return switch (clos.payload) {
        .bytecode => |bc| bc.code.arity,
        .native => |n| n.arity,
        else => null,
    };
}

fn projectionArity(args: []const Value) usize {
    var holes: usize = 0;
    for (args) |arg| {
        if (arg.isNil()) holes += 1;
    }
    return holes;
}

noinline fn isDyadicReducer(v: Value) bool {
    if (v.tag() == .builtin) return true;
    if (closureArity(v)) |arity| return arity == 2;
    if (v.tag() != .closure) return false;
    const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", v.asHeapHeader());
    return clos.payload == .projection and projectionArity(clos.payload.projection.args) == 2;
}

noinline fn isMonadicClosure(v: Value) bool {
    if (v.tag() != .closure) return false;
    const clos: *const heap_mod.ClosureObj = @fieldParentPtr("header", v.asHeapHeader());
    return switch (clos.payload) {
        .bytecode => |bc| bc.code.arity == 1,
        .forced_monad, .composition => true,
        .projection => |p| projectionArity(p.args) == 1,
        else => false,
    };
}

noinline fn isReduction(v: Value) bool {
    if (v.tag() != .closure) return false;
    const c: *const heap_mod.ClosureObj = @fieldParentPtr("header", v.asHeapHeader());
    return c.payload == .derived and c.payload.derived.adverb == .over;
}

noinline fn emptyReduceIdentity(heap: *Heap, base: Value, hdr: *const heap_mod.ObjHeader) KError!Value {
    if (base.tag() != .builtin) return error.Domain;
    const op = base.asBuiltin();
    const p = hdr.prototype();
    if (op == .concat) {
        const dt = if (p) |v| if (isArray(v)) v.asObj().dtype else hdr.dtype else hdr.dtype;
        return array_mod.initDense(heap, dt, 0);
    }
    if (op != .add and op != .mul) return error.Domain;
    const one: i64 = @intFromBool(op == .mul);
    if (p) |v| return identityLike(heap, v, one);
    if (hdr.rank > 1) {
        var scratch: [1]usize = undefined;
        return identityShape(heap, hdr.dtype, array_mod.arrayDims(hdr, &scratch)[1..], one);
    }
    return if (hdr.dtype.isFloat()) Value.float(@floatFromInt(one)) else Value.inlineInt(one);
}

noinline fn identityLike(heap: *Heap, v: Value, one: i64) KError!Value {
    if (!isArray(v)) return if (v.isFloat()) Value.float(@floatFromInt(one)) else Value.inlineInt(one);
    const h = v.asObj();
    if (h.dtype == .val) {
        const b = try table_mod.ValListBuilder.init(heap, array_mod.axis0Len(h));
        errdefer b.deinit();
        for (b.slots, 0..) |*slot, i| {
            const item = try array_mod.getAxis0Item(heap, h, i);
            defer heap.release(item);
            slot.* = try identityLike(heap, item, one);
        }
        return b.val;
    }
    var scratch: [1]usize = undefined;
    return identityShape(heap, h.dtype, array_mod.arrayDims(h, &scratch), one);
}

noinline fn identityShape(heap: *Heap, dt: heap_mod.DType, dims: []const usize, one: i64) KError!Value {
    const out = try array_mod.initDenseWithShape(heap, if (dt.isFloat()) .f64 else if (dt == .sym or dt == .u8) dt else .i8, dims);
    const d: *DenseHeader = @fieldParentPtr("header", out.asObj());
    switch (d.header.dtype) {
        .f64 => @memset(d.payloadMut(.f64), @floatFromInt(one)),
        .sym => @memset(d.payloadMut(.sym), 0),
        .u8 => @memset(d.payloadMut(.u8), @intCast(one)),
        else => @memset(d.payloadMut(.i8), @intCast(one)),
    }
    return out;
}

noinline fn listFromSliceTighten(heap: *Heap, items: []const Value) KError!Value {
    const out = try array_mod.initDense(heap, .val, items.len);
    errdefer heap.release(out);
    const slots = @as(*DenseHeader, @fieldParentPtr("header", out.asObj())).payloadMut(.val);
    for (items, slots) |it, *d| d.* = heap.retain(it);
    return table_mod.tightenList(heap, out);
}
