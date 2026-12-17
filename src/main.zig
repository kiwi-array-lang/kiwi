const std = @import("std");
pub const kiwi_locations = @import("kiwi_options").locations;
const builtin = @import("builtin");
const kiwi = @import("kiwi");
const version = @import("version.zig");
const refcard = kiwi.repl_eval.refcard;

pub const panic = if (builtin.mode == .debug or builtin.mode == .safe)
    std.debug.FullPanic(std.debug.defaultPanic)
else
    std.debug.FullPanic(minimalPanic);

fn minimalPanic(msg: []const u8, _: ?usize) noreturn {
    writeAllFd(std.c.STDERR_FILENO, "panic: ");
    writeAllFd(std.c.STDERR_FILENO, msg);
    writeAllFd(std.c.STDERR_FILENO, "\n");
    std.c._exit(1);
}

fn writeAllFd(fd: c_int, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data.ptr + off, data.len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

fn writeTrace(line: []const u8) void {
    writeAllFd(std.c.STDOUT_FILENO, line);
}

fn writeLineFd(fd: c_int, text: []const u8) void {
    writeAllFd(fd, text);
    writeAllFd(fd, "\n");
}

fn readFileC(alloc: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const path_z = try alloc.alloc(u8, path.len + 1);
    defer alloc.free(path_z);
    @memcpy(path_z[0..path.len], path);
    path_z[path.len] = 0;
    const f = std.c.fopen(@ptrCast(path_z.ptr), "rb") orelse return error.FileNotFound;
    defer _ = std.c.fclose(f);

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(alloc);
    var chunk: [8192]u8 = undefined;
    while (true) {
        const n = std.c.fread(&chunk, 1, chunk.len, f);
        if (n == 0) break;
        if (buf.items.len + n > max_bytes) return error.FileTooBig;
        try buf.appendSlice(alloc, chunk[0..n]);
    }
    return buf.toOwnedSlice(alloc);
}

pub export fn main(argc: c_int, argv: [*][*:0]u8) callconv(.c) c_int {
    runMain(argc, argv) catch |err| {
        writeAllFd(std.c.STDERR_FILENO, "fatal: ");
        writeLineFd(std.c.STDERR_FILENO, @errorName(err));
        return 1;
    };
    return 0;
}

fn runMain(argc: c_int, argv: [*][*:0]u8) !void {
    const alloc = std.heap.c_allocator;

    const arg_count: usize = if (argc > 0) @intCast(argc) else 0;
    var args_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer args_list.deinit(alloc);
    try args_list.ensureTotalCapacity(alloc, arg_count);
    for (0..arg_count) |ai| {
        args_list.appendAssumeCapacity(std.mem.span(argv[ai]));
    }

    var workers: usize = kiwi.morsel.defaultWorkerCount();
    var gpu_mode: kiwi.GpuMode = .off;
    var exprs: std.ArrayListUnmanaged([]const u8) = .empty;
    defer exprs.deinit(alloc);
    var script_path: ?[]const u8 = null;

    var i: usize = 1;
    while (i < args_list.items.len) : (i += 1) {
        const a = args_list.items[i];
        if (std.mem.eql(u8, a, "-e") and i + 1 < args_list.items.len) {
            i += 1;
            try exprs.append(alloc, args_list.items[i]);
        } else if (std.mem.eql(u8, a, "--workers") and i + 1 < args_list.items.len) {
            i += 1;
            const w_arg = args_list.items[i];
            if (std.mem.eql(u8, w_arg, "auto")) {
                workers = kiwi.morsel.defaultWorkerCount();
            } else {
                const parsed = std.fmt.parseInt(usize, w_arg, 10) catch 0;
                workers = if (parsed <= 1) 0 else parsed;
            }
        } else if (std.mem.eql(u8, a, "--gpu")) {
            gpu_mode = .metal;
        } else if (std.mem.eql(u8, a, "--device") and i + 1 < args_list.items.len) {
            i += 1;
            const d = args_list.items[i];
            if (std.mem.eql(u8, d, "gpu") or std.mem.eql(u8, d, "metal") or std.mem.eql(u8, d, "cuda")) {
                gpu_mode = .metal;
            } else if (std.mem.eql(u8, d, "auto")) {
                gpu_mode = .auto;
            } else {
                gpu_mode = .off;
            }
        } else if (std.mem.eql(u8, a, "-V") or std.mem.eql(u8, a, "--version")) {
            writeLineFd(std.c.STDOUT_FILENO, version.string);
            return;
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            writeAllFd(std.c.STDOUT_FILENO, refcard);
            return;
        } else if (a.len > 0 and a[0] != '-') {
            script_path = a;
        }
    }

    const session = try kiwi.Session.create(alloc, .{
        .pool_budget_bytes = 64 * 1024 * 1024,
        .max_workers = workers,
        .gpu_mode = gpu_mode,
    });
    defer session.destroy();
    session.vm.trace_sink = writeTrace;

    // Mode 1: `-e` expression(s)
    if (exprs.items.len > 0) {
        for (exprs.items) |expr| {
            switch (try kiwi.repl_eval.evalLine(alloc, session, expr)) {
                .empty => {},
                .quit => return,
                .ok => |text| {
                    defer alloc.free(text);
                    writeLineFd(std.c.STDOUT_FILENO, text);
                },
                .err => |name| {
                    writeFailure(session, name);
                    std.c._exit(1);
                },
            }
        }
        return;
    }

    // Mode 2: Script file
    if (script_path) |path| {
        const content = try readFileC(alloc, path, 16 * 1024 * 1024);
        defer alloc.free(content);
        switch (try kiwi.repl_eval.evalLine(alloc, session, content)) {
            .empty, .quit => {},
            .ok => |text| {
                defer alloc.free(text);
                writeLineFd(std.c.STDOUT_FILENO, text);
            },
            .err => |name| {
                writeFailure(session, name);
                std.c._exit(1);
            },
        }
        return;
    }

    session.vm.display_tables = std.c.isatty(std.c.STDIN_FILENO) == 1 and std.c.isatty(std.c.STDOUT_FILENO) == 1;
    // Mode 3: Interactive / piped stdin REPL (direct buffered read, zero std.Io.Threaded overhead)
    var raw_buf: [8192]u8 = undefined;
    var raw_start: usize = 0;
    var raw_end: usize = 0;
    var line_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer line_buf.deinit(alloc);

    while (true) {
        line_buf.clearRetainingCapacity();
        var got_any = false;
        while (true) {
            if (raw_start < raw_end) {
                const avail = raw_buf[raw_start..raw_end];
                if (std.mem.indexOfScalar(u8, avail, '\n')) |nl| {
                    try line_buf.appendSlice(alloc, avail[0..nl]);
                    raw_start += nl + 1;
                    got_any = true;
                    break;
                }
                try line_buf.appendSlice(alloc, avail);
                raw_start = raw_end;
                got_any = true;
            }
            const n = std.c.read(std.c.STDIN_FILENO, &raw_buf, raw_buf.len);
            if (n <= 0) break;
            raw_start = 0;
            raw_end = @intCast(n);
        }
        if (!got_any) break;

        if (std.mem.eql(u8, std.mem.trim(u8, line_buf.items, " \t\r\n"), "\\h")) {
            writeAllFd(std.c.STDOUT_FILENO, refcard);
            continue;
        }
        switch (try kiwi.repl_eval.evalLine(alloc, session, line_buf.items)) {
            .empty => {},
            .quit => break,
            .ok => |text| {
                defer alloc.free(text);
                writeLineFd(std.c.STDOUT_FILENO, text);
            },
            .err => |name| {
                writeFailure(session, name);
            },
        }
    }
}

fn writeFailure(session: *kiwi.Session, name: []const u8) void {
    writeAllFd(std.c.STDERR_FILENO, "error: ");
    writeLineFd(std.c.STDERR_FILENO, name);
    if (session.vm.errorLocation()) |loc| {
        var buf: [80]u8 = undefined;
        const text = std.fmt.bufPrint(&buf, "  at line {d}, byte column {d}", .{ loc.line, loc.column }) catch return;
        writeLineFd(std.c.STDERR_FILENO, text);
    }
}
