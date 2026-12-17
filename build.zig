const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const options = b.addOptions();
    options.addOption(bool, "locations", b.option(bool, "locations", "Include source locations in evaluation errors") orelse true);
    const is_release = optimize != .debug;
    const release_unwind: ?std.builtin.UnwindTables = if (is_release) .none else null;

    const core_module = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = is_release,
        .unwind_tables = release_unwind,
    });
    if (target.result.os.tag != .freestanding and target.result.cpu.arch != .wasm32) {
        core_module.link_libc = true;
    }

    // 1. Unit, OOM, differential oracle, and fuzz tests (`zig build test`)
    const test_module = b.createModule(.{
        .root_source_file = b.path("src/test_root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = core_module.link_libc,
    });
    test_module.addOptions("kiwi_options", options);
    const unit_tests = b.addTest(.{
        .root_module = test_module,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run kiwi-zig-v2 unit, OOM, differential, and fuzz tests");
    test_step.dependOn(&run_unit_tests.step);

    // 2. Native CLI / REPL (`zig build cli`, installed as `zig-out/bin/kiwi`)
    const entry_optimize: std.builtin.OptimizeMode = optimize;
    const cli_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = entry_optimize,
        .strip = is_release,
        .unwind_tables = release_unwind,
    });
    if (target.result.os.tag != .freestanding and target.result.cpu.arch != .wasm32) {
        cli_mod.link_libc = true;
    }
    cli_mod.addOptions("kiwi_options", options);
    cli_mod.addImport("kiwi", core_module);
    const cli_exe = b.addExecutable(.{
        .name = "kiwi",
        .root_module = cli_mod,
    });
    const install_cli = b.addInstallArtifact(cli_exe, .{});
    const cli_step = b.step("cli", "Build native kiwi CLI/REPL binary");
    cli_step.dependOn(&install_cli.step);
    b.getInstallStep().dependOn(&install_cli.step);

    // 3. C ABI libraries (`zig build bridge`: static `libkiwi_v2.a` + shared `libkiwi_bridge`)
    const bridge_mod = b.createModule(.{
        .root_source_file = b.path("src/kiwi_bridge.zig"),
        .target = target,
        .optimize = entry_optimize,
        .strip = is_release,
        .unwind_tables = release_unwind,
    });
    bridge_mod.link_libc = true;
    bridge_mod.addOptions("kiwi_options", options);
    bridge_mod.addImport("kiwi", core_module);
    const bridge_lib = b.addLibrary(.{
        .name = "kiwi_v2",
        .linkage = .static,
        .root_module = bridge_mod,
    });
    bridge_lib.installHeader(b.path("include/kiwi.h"), "kiwi.h");
    bridge_lib.installHeader(b.path("include/module.modulemap"), "module.modulemap");
    const install_bridge = b.addInstallArtifact(bridge_lib, .{});
    const bridge_shared_mod = b.createModule(.{
        .root_source_file = b.path("src/kiwi_bridge.zig"),
        .target = target,
        .optimize = entry_optimize,
        .strip = is_release,
        .unwind_tables = release_unwind,
    });
    bridge_shared_mod.link_libc = true;
    bridge_shared_mod.addOptions("kiwi_options", options);
    bridge_shared_mod.addImport("kiwi", core_module);
    const bridge_shared = b.addLibrary(.{
        .name = "kiwi_bridge",
        .linkage = .dynamic,
        .root_module = bridge_shared_mod,
    });
    const install_bridge_shared = b.addInstallArtifact(bridge_shared, .{});
    const bridge_step = b.step("bridge", "Build C ABI libraries (libkiwi_v2.a + libkiwi_bridge)");
    bridge_step.dependOn(&install_bridge.step);
    bridge_step.dependOn(&install_bridge_shared.step);
    b.getInstallStep().dependOn(&install_bridge.step);
    b.getInstallStep().dependOn(&install_bridge_shared.step);

    // 4. Stripped wasm32-freestanding runtimes (`zig build wasm`: simd128 + baseline)
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
    });
    const wasm_module = b.createModule(.{
        .root_source_file = b.path("src/wasm_api.zig"),
        .target = wasm_target,
        .optimize = .small,
        .strip = true,
    });
    wasm_module.addOptions("kiwi_options", options);
    wasm_module.addImport("kiwi", b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = wasm_target,
        .optimize = .small,
        .strip = true,
    }));
    const wasm_exe = b.addExecutable(.{
        .name = "kiwi_v2_wasm",
        .root_module = wasm_module,
    });
    wasm_exe.entry = .disabled;
    wasm_exe.rdynamic = true;
    const install_wasm = b.addInstallArtifact(wasm_exe, .{});

    const wasm_base_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });
    const wasm_base_module = b.createModule(.{
        .root_source_file = b.path("src/wasm_api.zig"),
        .target = wasm_base_target,
        .optimize = .small,
        .strip = true,
    });
    wasm_base_module.addOptions("kiwi_options", options);
    wasm_base_module.addImport("kiwi", b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = wasm_base_target,
        .optimize = .small,
        .strip = true,
    }));
    const wasm_base_exe = b.addExecutable(.{
        .name = "kiwi_v2_wasm_baseline",
        .root_module = wasm_base_module,
    });
    wasm_base_exe.entry = .disabled;
    wasm_base_exe.rdynamic = true;
    const install_wasm_base = b.addInstallArtifact(wasm_base_exe, .{});

    const wasm_step = b.step("wasm", "Build stripped wasm32-freestanding runtime modules (simd128 + baseline)");
    wasm_step.dependOn(&install_wasm.step);
    wasm_step.dependOn(&install_wasm_base.step);

    // 5. Optional internal surface test & benchmark harness (monorepo only)
    const has_harness = blk: {
        b.root.root_dir.handle.access(b.graph.io, "tools/harness.zig", .{}) catch break :blk false;
        break :blk true;
    };
    if (has_harness) {
        const power_tests = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("tools/power.zig"),
            .target = target,
            .optimize = optimize,
        }) });
        test_step.dependOn(&b.addRunArtifact(power_tests).step);

        const debug_harness = b.option(bool, "debug-harness", "Enable runtime safety checks in the internal harness") orelse false;
        const harness_core = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = if (debug_harness) .debug else .fast,
        });
        if (target.result.os.tag != .freestanding and target.result.cpu.arch != .wasm32) {
            harness_core.link_libc = true;
        }
        const harness_mod = b.createModule(.{
            .root_source_file = b.path("tools/harness.zig"),
            .target = target,
            .optimize = if (debug_harness) .debug else .fast,
        });
        harness_mod.addOptions("kiwi_options", options);
        harness_mod.addImport("kiwi", harness_core);
        const harness_exe = b.addExecutable(.{
            .name = "kiwi_v2_harness",
            .root_module = harness_mod,
        });
        b.installArtifact(harness_exe);

        const filter_opt = b.option([]const u8, "filter", "Filter surface/bench cases by id or tag substring");
        const run_surface = b.addRunArtifact(harness_exe);
        run_surface.addArg("surface");
        if (filter_opt) |f| {
            run_surface.addArg("--filter");
            run_surface.addArg(f);
        } else {
            run_surface.addArg("--strict");
        }
        const surface_step = b.step("surface", "Run in-process surface_cases.toml sweep with 0-leak + strict regression check");
        surface_step.dependOn(&run_surface.step);

        const run_bench = b.addRunArtifact(harness_exe);
        run_bench.addArg("bench");
        const bench_step = b.step("bench", "Run warm microbenchmarks with latency, allocs/op, and peak bytes");
        bench_step.dependOn(&run_bench.step);

        const run_bench_check = b.addRunArtifact(harness_exe);
        run_bench_check.addArg("bench");
        run_bench_check.addArg("--check-baseline");
        run_bench_check.addArg("tools/bench_baseline.tsv");
        const bench_check_step = b.step("bench-check", "Run warm microbenchmarks against tools/bench_baseline.tsv regression gate");
        bench_check_step.dependOn(&run_bench_check.step);

        const run_bench_save = b.addRunArtifact(harness_exe);
        run_bench_save.addArg("bench");
        run_bench_save.addArg("--save-baseline");
        run_bench_save.addArg("tools/bench_baseline.tsv");
        const bench_save_step = b.step("bench-save-baseline", "Record warm microbenchmark baseline to tools/bench_baseline.tsv");
        bench_save_step.dependOn(&run_bench_save.step);

        const run_bench_cmp = b.addRunArtifact(harness_exe);
        run_bench_cmp.addArg("bench");
        run_bench_cmp.addArg("--compare");
        run_bench_cmp.step.dependOn(&install_cli.step);
        const bench_cmp_step = b.step("bench-compare", "Run verified cross-implementation benchmarks (v2 vs main/growler/goal)");
        bench_cmp_step.dependOn(&run_bench_cmp.step);

        const run_examples = b.addRunArtifact(harness_exe);
        run_examples.addArg("examples");
        if (filter_opt) |f| {
            run_examples.addArg("--filter");
            run_examples.addArg(f);
        } else {
            run_examples.addArg("--strict");
        }
        const examples_step = b.step("examples", "Sweep shared examples/catalog/*.md with 0-leak + strict regression check");
        examples_step.dependOn(&run_examples.step);

        const run_diff = b.addRunArtifact(harness_exe);
        run_diff.addArg("diff");
        const diff_step = b.step("diff", "Run 1280 seeded differential K expressions against vendored growler-k");
        diff_step.dependOn(&run_diff.step);

        const run_gpu_check = b.addRunArtifact(harness_exe);
        run_gpu_check.addArg("gpu-check");
        const gpu_check_step = b.step("gpu-check", "Run CPU-vs-GPU numerical parity & COW-coherency checks");
        gpu_check_step.dependOn(&run_gpu_check.step);
    }

    // 6. Unified verification gate (`zig build check`)
    const check_step = b.step("check", "Run tests and verify CLI, C bridge, and Wasm builds");
    check_step.dependOn(test_step);
    check_step.dependOn(cli_step);
    check_step.dependOn(bridge_step);
    check_step.dependOn(wasm_step);
}
