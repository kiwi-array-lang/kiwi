const std = @import("std");
const builtin = @import("builtin");

pub const Range = struct {
    start: usize,
    end: usize,
};

pub const default_grain: usize = 65_536;
pub const max_workers: usize = 16;
pub const default_max_workers: usize = 8;
pub const InitError = error{ OutOfMemory, Unsupported };

pub const supported: bool = !builtin.single_threaded and
    builtin.target.cpu.arch != .wasm32 and
    builtin.target.os.tag != .freestanding and
    builtin.target.os.tag != .windows;

/// Empirically calibrated default worker count: respects OS / container CPU affinity
/// (e.g. 2 on Colab, 4 on Kaggle / Pi 4) and caps at 8 where M4 / desktop scaling peaks
/// without contending for the final OS efficiency cores or exceeding kernel job caps.
pub fn defaultWorkerCount() usize {
    if (comptime !supported) return 1;
    const cpus: usize = switch (builtin.os.tag) {
        .macos, .ios, .watchos, .tvos, .visionos, .freebsd => blk: {
            var count: c_int = 0;
            var len: usize = @sizeOf(c_int);
            const name: [*:0]const u8 = if (comptime builtin.os.tag == .freebsd) "hw.ncpu" else "hw.logicalcpu";
            if (std.c.sysctlbyname(name, &count, &len, null, 0) == 0 and count > 0) {
                break :blk @intCast(count);
            }
            break :blk 4;
        },
        .openbsd => blk: {
            var count: c_int = 0;
            var len: usize = @sizeOf(c_int);
            var mib = [_]c_int{ std.c.CTL.HW, std.c.HW.NCPUONLINE };
            if (std.c.sysctl(&mib, 2, &count, &len, null, 0) == 0 and count > 0) {
                break :blk @intCast(count);
            }
            break :blk 4;
        },
        .linux => blk: {
            var set: std.os.linux.cpu_set_t = @splat(0);
            const rc = std.os.linux.syscall3(.sched_getaffinity, 0, @sizeOf(std.os.linux.cpu_set_t), @intFromPtr(&set));
            if (std.os.linux.errno(rc) == .SUCCESS) {
                var sum: usize = 0;
                for (set) |w| sum += @popCount(w);
                if (sum > 0) break :blk sum;
            }
            break :blk 4;
        },
        else => 4,
    };
    return @min(@max(cpus, 1), default_max_workers);
}

fn futexWait(atom: *const std.atomic.Value(u32), expect: u32) void {
    if (comptime !supported) return;
    switch (builtin.os.tag) {
        .macos, .ios, .watchos, .tvos, .visionos => {
            const flags: std.c.UL = .{
                .op = .COMPARE_AND_WAIT,
                .NO_ERRNO = true,
            };
            _ = std.c.__ulock_wait(flags, &atom.raw, expect, 0);
        },
        .linux => {
            _ = std.os.linux.futex_4arg(&atom.raw, .{ .cmd = .WAIT, .private = true }, expect, null);
        },
        .freebsd => {
            _ = std.c._umtx_op(
                @intFromPtr(&atom.raw),
                @backingInt(std.c.UMTX_OP.WAIT_UINT_PRIVATE),
                @as(c_ulong, expect),
                0,
                0,
            );
        },
        .openbsd => {
            _ = std.c.futex(
                &atom.raw,
                std.c.FUTEX.WAIT | std.c.FUTEX.PRIVATE_FLAG,
                @as(c_int, @bitCast(expect)),
                null,
                null,
            );
        },
        else => std.atomic.spinLoopHint(),
    }
}

fn futexWake(atom: *const std.atomic.Value(u32), all: bool) void {
    if (comptime !supported) return;
    switch (builtin.os.tag) {
        .macos, .ios, .watchos, .tvos, .visionos => {
            const flags: std.c.UL = .{
                .op = .COMPARE_AND_WAIT,
                .NO_ERRNO = true,
                .WAKE_ALL = all,
            };
            while (true) {
                const rc = std.c.__ulock_wake(flags, &atom.raw, 0);
                if (rc >= 0) return;
                const err: std.c.E = @fromBackingInt(@intCast(-rc));
                if (err == .INTR or err == .CANCELED) continue;
                return;
            }
        },
        .linux => {
            const count: u32 = if (all) std.math.maxInt(i32) else 1;
            _ = std.os.linux.futex_3arg(&atom.raw, .{ .cmd = .WAKE, .private = true }, count);
        },
        .freebsd => {
            const count: c_ulong = if (all) std.math.maxInt(c_int) else 1;
            _ = std.c._umtx_op(
                @intFromPtr(&atom.raw),
                @backingInt(std.c.UMTX_OP.WAKE_PRIVATE),
                count,
                0,
                0,
            );
        },
        .openbsd => {
            const count: c_int = if (all) std.math.maxInt(c_int) else 1;
            _ = std.c.futex(
                &atom.raw,
                std.c.FUTEX.WAKE | std.c.FUTEX.PRIVATE_FLAG,
                count,
                null,
                null,
            );
        },
        else => {},
    }
}

const KernelFn = *const fn (ctx: *anyopaque, worker_idx: usize, range: Range) void;
pub const MainFn = *const fn (ctx: *anyopaque) void;

/// Persistent Futex-parked morsel work-stealing pool.
///
/// Fixes all four issues from kiwi-zig-main:
/// 1. Idle threads park on OS Futex (`__ulock_wait` / `FUTEX_WAIT`) — zero CPU burn.
/// 2. Caller thread steals morsels as worker 0 (needs only `workers - 1` bg threads).
/// 3. Spawned once at max size; per-job worker caps never destroy/respawn OS threads.
/// 4. Hot atomics are cache-line separated to eliminate false sharing.
pub const MorselPool = if (supported) struct {
    const WorkerCtx = struct {
        pool: *MorselPool,
        worker_idx: usize, // 1..bg_count (0 is always the caller thread)
    };

    threads: []std.c.pthread_t,
    worker_ctxs: []WorkerCtx,
    bg_count: usize,
    spawned_count: usize = 0,
    spawned: bool = false,

    // Read-mostly job descriptor published before bumping `generation` (.release).
    job_ctx: ?*anyopaque = null,
    job_fn: ?KernelFn = null,
    job_len: usize = 0,
    job_grain: usize = default_grain,
    job_total_morsels: usize = 0,
    job_active_bg: usize = 0,

    // Cache-line isolated synchronization atomics.
    generation: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    shutdown: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    next_morsel: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0),
    remaining_bg: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

    pub fn init(allocator: std.mem.Allocator, total_workers: usize) InitError!*MorselPool {
        const clamped = @min(@max(total_workers, 1), max_workers);
        const bg_count = clamped - 1;
        const pool = try allocator.create(MorselPool);
        errdefer allocator.destroy(pool);

        const threads = try allocator.alloc(std.c.pthread_t, bg_count);
        errdefer allocator.free(threads);
        const ctxs = try allocator.alloc(WorkerCtx, bg_count);
        errdefer allocator.free(ctxs);

        pool.* = .{
            .threads = threads,
            .worker_ctxs = ctxs,
            .bg_count = bg_count,
        };
        return pool;
    }

    noinline fn ensureSpawned(self: *MorselPool) void {
        if (self.spawned or self.bg_count == 0) return;
        self.spawned = true;
        var s: usize = 0;
        while (s < self.bg_count) : (s += 1) {
            self.worker_ctxs[s] = .{ .pool = self, .worker_idx = s + 1 };
            var tid: std.c.pthread_t = undefined;
            if (std.c.pthread_create(&tid, null, &workerMainC, @ptrCast(&self.worker_ctxs[s])) != .SUCCESS) {
                break;
            }
            self.threads[s] = tid;
        }
        self.spawned_count = s;
        self.bg_count = s;
    }

    pub fn deinit(self: *MorselPool, allocator: std.mem.Allocator) void {
        if (self.spawned_count > 0) {
            self.shutdown.store(1, .release);
            _ = self.generation.fetchAdd(1, .release);
            futexWake(&self.generation, true);
            for (self.threads[0..self.spawned_count]) |t| _ = std.c.pthread_join(t, null);
        }
        allocator.free(self.threads);
        allocator.free(self.worker_ctxs);
        allocator.destroy(self);
    }

    pub inline fn workerCount(self: *const MorselPool) usize {
        return self.bg_count + 1;
    }

    pub noinline fn runErasedWithMain(
        self: *MorselPool,
        len: usize,
        grain_in: usize,
        max_job_workers: usize,
        ctx_ptr: *anyopaque,
        func: KernelFn,
        main_ctx: ?*anyopaque,
        main_fn: ?MainFn,
    ) usize {
        if (len == 0) {
            if (main_fn) |mf| mf(main_ctx.?);
            return if (main_fn != null) 1 else 0;
        }
        const grain = if (grain_in == 0) default_grain else @min(grain_in, len);
        const total_morsels = (len - 1) / grain + 1;
        const demand = if (main_fn != null) total_morsels + 1 else total_morsels;
        var cap_workers = @min(@max(max_job_workers, 1), self.workerCount());
        var effective = @min(cap_workers, demand);

        if (effective <= 1 or self.bg_count == 0) {
            if (main_fn) |mf| mf(main_ctx.?);
            func(ctx_ptr, 0, .{ .start = 0, .end = len });
            return 1;
        }
        if (!self.spawned) {
            self.ensureSpawned();
            cap_workers = @min(@max(max_job_workers, 1), self.workerCount());
            effective = @min(cap_workers, demand);
            if (effective <= 1 or self.bg_count == 0) {
                if (main_fn) |mf| mf(main_ctx.?);
                func(ctx_ptr, 0, .{ .start = 0, .end = len });
                return 1;
            }
        }

        const active_bg = effective - 1;
        self.job_ctx = ctx_ptr;
        self.job_fn = func;
        self.job_len = len;
        self.job_grain = grain;
        self.job_total_morsels = total_morsels;
        self.job_active_bg = active_bg;
        self.next_morsel.store(0, .release);
        self.remaining_bg.store(@intCast(self.bg_count), .release);

        _ = self.generation.fetchAdd(1, .release);
        futexWake(&self.generation, true);

        // Run main-thread-only work (e.g. single-threaded Heap `.val` columns) concurrently
        // with background workers, then join the steal loop as worker 0!
        if (main_fn) |mf| mf(main_ctx.?);
        self.stealLoop(0);

        // Park on futex until background workers acknowledge completion.
        while (true) {
            const rem = self.remaining_bg.load(.acquire);
            if (rem == 0) break;
            futexWait(&self.remaining_bg, rem);
        }
        return effective;
    }

    pub noinline fn runErased(
        self: *MorselPool,
        len: usize,
        grain_in: usize,
        max_job_workers: usize,
        ctx_ptr: *anyopaque,
        func: KernelFn,
    ) usize {
        return self.runErasedWithMain(len, grain_in, max_job_workers, ctx_ptr, func, null, null);
    }

    pub noinline fn runOrSerialErased(
        pool_opt: ?*MorselPool,
        min_len: usize,
        len: usize,
        grain_in: usize,
        max_job_workers: usize,
        ctx_ptr: *anyopaque,
        func: KernelFn,
    ) usize {
        if (len == 0) return 0;
        if (pool_opt) |p| {
            if (len >= min_len) {
                return p.runErasedWithMain(len, grain_in, max_job_workers, ctx_ptr, func, null, null);
            }
        }
        func(ctx_ptr, 0, .{ .start = 0, .end = len });
        return 1;
    }

    /// Execute `kernel(ctx, worker_idx, range)` across `[0, len)`.
    /// `worker_idx` is guaranteed in `0 ..< effective_workers` (0 = caller).
    pub inline fn run(
        self: *MorselPool,
        len: usize,
        grain_in: usize,
        max_job_workers: usize,
        ctx: anytype,
        comptime kernel: fn (@TypeOf(ctx), usize, Range) void,
    ) usize {
        const Ctx = @TypeOf(ctx);
        const Adapter = struct {
            noinline fn call(raw: *anyopaque, worker_idx: usize, range: Range) void {
                const ptr: *Ctx = @ptrCast(@alignCast(raw));
                kernel(ptr.*, worker_idx, range);
            }
        };
        var ctx_copy = ctx;
        return self.runErased(len, grain_in, max_job_workers, @ptrCast(&ctx_copy), Adapter.call);
    }

    pub inline fn runOrSerial(
        pool_opt: ?*MorselPool,
        min_len: usize,
        len: usize,
        grain_in: usize,
        max_job_workers: usize,
        ctx: anytype,
        comptime kernel: fn (@TypeOf(ctx), usize, Range) void,
    ) usize {
        const Ctx = @TypeOf(ctx);
        const Adapter = struct {
            noinline fn call(raw: *anyopaque, worker_idx: usize, range: Range) void {
                const ptr: *Ctx = @ptrCast(@alignCast(raw));
                kernel(ptr.*, worker_idx, range);
            }
        };
        var ctx_copy = ctx;
        return runOrSerialErased(pool_opt, min_len, len, grain_in, max_job_workers, @ptrCast(&ctx_copy), Adapter.call);
    }

    fn stealLoop(self: *MorselPool, worker_idx: usize) void {
        const func = self.job_fn orelse return;
        const ctx = self.job_ctx orelse return;
        const total = self.job_total_morsels;
        const grain = self.job_grain;
        const len = self.job_len;
        while (true) {
            const idx = self.next_morsel.fetchAdd(1, .monotonic);
            if (idx >= total) break;
            const start = idx * grain;
            const end = @min(len, start + grain);
            func(ctx, worker_idx, .{ .start = start, .end = end });
        }
    }

    const darwin_qos = struct {
        extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;
    };

    fn workerMainC(raw: ?*anyopaque) callconv(.c) ?*anyopaque {
        if (comptime builtin.os.tag.isDarwin()) {
            // QOS_CLASS_USER_INITIATED (0x19): schedule pool workers on P-cores.
            _ = darwin_qos.pthread_set_qos_class_self_np(0x19, 0);
        }
        const wctx: *WorkerCtx = @ptrCast(@alignCast(raw.?));
        workerMain(wctx);
        return null;
    }

    fn workerMain(wctx: *WorkerCtx) void {
        const pool = wctx.pool;
        var seen_gen: u32 = 0;
        while (true) {
            while (true) {
                const cur = pool.generation.load(.acquire);
                if (cur != seen_gen) {
                    seen_gen = cur;
                    break;
                }
                if (pool.shutdown.load(.acquire) != 0) return;
                futexWait(&pool.generation, seen_gen);
            }
            if (pool.shutdown.load(.acquire) != 0) return;

            if (wctx.worker_idx <= pool.job_active_bg) {
                pool.stealLoop(wctx.worker_idx);
            }

            if (pool.remaining_bg.fetchSub(1, .release) == 1) {
                futexWake(&pool.remaining_bg, false);
            }
        }
    }
} else struct {
    pub fn init(_: std.mem.Allocator, _: usize) InitError!*MorselPool {
        return error.Unsupported;
    }

    pub fn deinit(_: *MorselPool, _: std.mem.Allocator) void {}

    pub inline fn workerCount(_: *const MorselPool) usize {
        return 1;
    }

    pub fn runErasedWithMain(
        _: *MorselPool,
        len: usize,
        _: usize,
        _: usize,
        ctx_ptr: *anyopaque,
        func: KernelFn,
        main_ctx: ?*anyopaque,
        main_fn: ?MainFn,
    ) usize {
        if (main_fn) |mf| mf(main_ctx.?);
        if (len == 0) return if (main_fn != null) 1 else 0;
        func(ctx_ptr, 0, .{ .start = 0, .end = len });
        return 1;
    }

    pub fn run(
        _: *MorselPool,
        len: usize,
        _: usize,
        _: usize,
        ctx: anytype,
        comptime kernel: fn (@TypeOf(ctx), usize, Range) void,
    ) usize {
        if (len == 0) return 0;
        kernel(ctx, 0, .{ .start = 0, .end = len });
        return 1;
    }

    pub inline fn runOrSerial(
        _: ?*MorselPool,
        _: usize,
        len: usize,
        _: usize,
        _: usize,
        ctx: anytype,
        comptime kernel: fn (@TypeOf(ctx), usize, Range) void,
    ) usize {
        if (len == 0) return 0;
        kernel(ctx, 0, .{ .start = 0, .end = len });
        return 1;
    }
};

test "Futex MorselPool parallel map and partial reduction match serial across worker caps" {
    if (comptime !supported) return;

    const pool = try MorselPool.init(std.testing.allocator, 4);
    defer pool.deinit(std.testing.allocator);

    const n: usize = 5000;
    const out = try std.testing.allocator.alloc(i64, n);
    defer std.testing.allocator.free(out);

    // Parallel map with cap=2, then parallel reduction with cap=4 (no thread respawn!)
    const MapCtx = struct { dst: []i64 };
    const mapFn = struct {
        fn run(ctx: MapCtx, _: usize, r: Range) void {
            for (r.start..r.end) |i| {
                ctx.dst[i] = @as(i64, @intCast(i)) * 3 + 7;
            }
        }
    }.run;

    const used_map = pool.run(n, 256, 2, MapCtx{ .dst = out }, mapFn);
    try std.testing.expectEqual(@as(usize, 2), used_map);

    var partials: [max_workers]i64 = @splat(0);
    const RedCtx = struct { src: []const i64, partials: *[max_workers]i64 };
    const redFn = struct {
        fn run(ctx: RedCtx, worker_idx: usize, r: Range) void {
            var acc: i64 = 0;
            for (ctx.src[r.start..r.end]) |x| acc += x;
            ctx.partials[worker_idx] += acc;
        }
    }.run;

    const used_red = pool.run(n, 256, 4, RedCtx{ .src = out, .partials = &partials }, redFn);
    try std.testing.expectEqual(@as(usize, 4), used_red);

    var parallel_sum: i64 = 0;
    for (partials[0..used_red]) |p| parallel_sum += p;

    var serial_sum: i64 = 0;
    for (0..n) |i| serial_sum += @as(i64, @intCast(i)) * 3 + 7;
    try std.testing.expectEqual(serial_sum, parallel_sum);
}

test "defaultWorkerCount bounds and lazy thread spawn" {
    const def_w = defaultWorkerCount();
    try std.testing.expect(def_w >= 1 and def_w <= default_max_workers);
    if (comptime !supported) return;

    // Unused pool spawns 0 OS pthreads and frees cleanly.
    const idle_pool = try MorselPool.init(std.testing.allocator, def_w);
    try std.testing.expect(!idle_pool.spawned);
    try std.testing.expectEqual(@as(usize, 0), idle_pool.spawned_count);
    idle_pool.deinit(std.testing.allocator);

    // Single-morsel job also keeps OS pthreads unspawned.
    const pool = try MorselPool.init(std.testing.allocator, 4);
    defer pool.deinit(std.testing.allocator);
    const noopFn = struct {
        fn run(_: void, _: usize, _: Range) void {}
    }.run;
    _ = pool.run(100, 1024, 4, {}, noopFn);
    try std.testing.expect(!pool.spawned);

    // Multi-morsel job lazily spawns background workers on first demand.
    _ = pool.run(4096, 256, 4, {}, noopFn);
    try std.testing.expect(pool.spawned);
    try std.testing.expectEqual(@as(usize, 3), pool.spawned_count);
}
