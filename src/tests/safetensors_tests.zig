const std = @import("std");
const builtin = @import("builtin");
const heap_mod = @import("../heap.zig");
const Session = @import("../session.zig").Session;
const st = @import("../safetensors.zig");
const decodeSafetensors = st.decodeSafetensors;
const readSafetensorsFile = st.readSafetensorsFile;

test "safetensors in-memory and parallel pread file loader with selective projection and zero leaks" {
    const accounting = @import("../accounting_allocator.zig");
    var acct = accounting.AccountingAllocator.init(std.testing.allocator);
    {
        const s = try Session.create(acct.allocator(), .{ .max_workers = 2 });
        defer s.destroy();

        // Build a valid multi-dtype safetensors blob with __metadata__, F32 [2,2], F16 [2], BF16 [2], BOOL [3], scalar I32 []
        // Offsets:
        //   w_f32:  0..16  (4 * 4B: 1.0, 2.0, 3.0, 4.0)
        //   b_f16:  16..20 (2 * 2B: 0.5, -1.5)
        //   g_bf16: 20..24 (2 * 2B: 2.0, 4.0)
        //   m_bool: 24..27 (3 * 1B: 1, 0, 1)
        //   step:   27..31 (1 * 4B: 42)
        const header_json =
            \\{"__metadata__":{"format":"pt"},
            \\"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},
            \\"b":{"dtype":"F16","shape":[2],"data_offsets":[16,20]},
            \\"g":{"dtype":"BF16","shape":[2],"data_offsets":[20,24]},
            \\"mask":{"dtype":"BOOL","shape":[3],"data_offsets":[24,27]},
            \\"step":{"dtype":"I32","shape":[],"data_offsets":[27,31]}}
        ;
        var blob: [8 + header_json.len + 31]u8 = undefined;
        std.mem.writeInt(u64, blob[0..8], header_json.len, .little);
        @memcpy(blob[8 .. 8 + header_json.len], header_json);
        const data = blob[8 + header_json.len ..];
        const f32_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
        @memcpy(data[0..16], std.mem.sliceAsBytes(&f32_vals));
        const f16_vals = [_]f16{ 0.5, -1.5 };
        @memcpy(data[16..20], std.mem.sliceAsBytes(&f16_vals));
        const bf16_vals = [_]u16{ heap_mod.f32ToBf16(2.0), heap_mod.f32ToBf16(4.0) };
        @memcpy(data[20..24], std.mem.sliceAsBytes(&bf16_vals));
        data[24] = 1;
        data[25] = 0;
        data[26] = 1;
        std.mem.writeInt(i32, data[27..31], 42, .little);

        const dict_val = try decodeSafetensors(s, &blob, null);
        try s.vm.setGlobal(try s.symbols.intern("ST"), dict_val);
        s.heap.release(dict_val);

        const got = try s.evalRender(acct.allocator(), "(10.0=+/+/ST[`w]) & (-1.0=+/ST[`b]) & (6.0=+/ST[`g]) & (ST[`mask]~101b) & (42=ST[`step])");
        defer acct.allocator().free(got);
        try std.testing.expectEqualStrings("1b", got);

        // Malformed OOB data_offsets must fail cleanly with error.Parse and leak zero bytes
        const bad_hdr = "{\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,32]}}";
        var bad_blob: [8 + bad_hdr.len + 16]u8 = @splat(0);
        std.mem.writeInt(u64, bad_blob[0..8], bad_hdr.len, .little);
        @memcpy(bad_blob[8 .. 8 + bad_hdr.len], bad_hdr);
        try std.testing.expectError(error.Parse, decodeSafetensors(s, &bad_blob, null));

        if (comptime builtin.os.tag != .freestanding and builtin.os.tag != .windows) {
            const tmp_path = "/tmp/kiwi_v2_safetensors_unit_test.safetensors";
            defer _ = std.c.unlink(tmp_path);
            {
                const fd = std.c.open(tmp_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
                try std.testing.expect(fd >= 0);
                defer _ = std.c.close(fd);
                _ = std.c.write(fd, &blob, blob.len);
            }
            const filter = [_][]const u8{ "b", "g" };
            const sel_val = try readSafetensorsFile(s, tmp_path, &filter);
            try s.vm.setGlobal(try s.symbols.intern("SEL"), sel_val);
            s.heap.release(sel_val);

            const got_sel = try s.evalRender(acct.allocator(), "((!SEL)~`b`g) & (-5.0=+/(SEL[`b])*SEL[`g])");
            defer acct.allocator().free(got_sel);
            try std.testing.expectEqualStrings("1b", got_sel);
        }
    }
    try acct.expectZeroLeaks();
}

test "safetensors rejects duplicate tensor names even with disjoint offsets" {
    const s = try Session.create(std.testing.allocator, .{});
    defer s.destroy();
    const header =
        \\{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},
        \\"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}
    ;
    var blob: [8 + header.len + 2]u8 = @splat(0);
    std.mem.writeInt(u64, blob[0..8], header.len, .little);
    @memcpy(blob[8..][0..header.len], header);
    try std.testing.expectError(error.Parse, decodeSafetensors(s, &blob, null));

    // Escaped tensor names, arbitrary field order, nested metadata, and exact error codes
    const h2 =
        \\{"__metadata__":{"nested":[1,true,null,{"k":"v"}]},
        \\"w\u0031":{"data_offsets":[0,2],"shape":[2],"extra":123,"dtype":"U8"}}
    ;
    var b2: [8 + h2.len + 2]u8 = @splat(0);
    std.mem.writeInt(u64, b2[0..8], h2.len, .little);
    @memcpy(b2[8..][0..h2.len], h2);
    b2[8 + h2.len] = 7;
    b2[8 + h2.len + 1] = 9;
    const d2 = try decodeSafetensors(s, &b2, &[_][]const u8{"w1"});
    defer s.heap.release(d2);
    try std.testing.expectError(error.Domain, decodeSafetensors(s, &b2, &[_][]const u8{"missing"}));
    try std.testing.expectError(error.Domain, decodeSafetensors(s, &b2, &[_][]const u8{"__metadata__"}));

    const bad_dt = "{\"x\":{\"dtype\":\"FP4\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    var b_dt: [8 + bad_dt.len + 1]u8 = @splat(0);
    std.mem.writeInt(u64, b_dt[0..8], bad_dt.len, .little);
    @memcpy(b_dt[8..][0..bad_dt.len], bad_dt);
    try std.testing.expectError(error.Unsupported, decodeSafetensors(s, &b_dt, null));

    const bad_rk = "{\"x\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1,1,1,1,1],\"data_offsets\":[0,1]}}";
    var b_rk: [8 + bad_rk.len + 1]u8 = @splat(0);
    std.mem.writeInt(u64, b_rk[0..8], bad_rk.len, .little);
    @memcpy(b_rk[8..][0..bad_rk.len], bad_rk);
    try std.testing.expectError(error.Rank, decodeSafetensors(s, &b_rk, null));
}
