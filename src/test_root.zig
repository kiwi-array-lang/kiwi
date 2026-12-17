pub const kiwi_locations = @import("kiwi_options").locations;

test {
    _ = @import("root.zig");
    _ = @import("tests/value_tests.zig");
    _ = @import("tests/heap_tests.zig");
    _ = @import("tests/array_tests.zig");
    _ = @import("tests/kernels_tests.zig");
    _ = @import("tests/lexer_tests.zig");
    _ = @import("tests/ast_tests.zig");
    _ = @import("tests/vm_tests.zig");
    _ = @import("tests/random_tests.zig");
    _ = @import("tests/join_tests.zig");
    _ = @import("tests/arrow_tests.zig");
    _ = @import("tests/ipc_tests.zig");
    _ = @import("tests/safetensors_tests.zig");
    _ = @import("tests/repl_eval_tests.zig");
    _ = @import("tests/session_tests.zig");
}
