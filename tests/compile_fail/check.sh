#!/bin/bash
set -eu

check_diagnostic() {
    local output
    if output=$(mojo run -I . -I tests/ "$1" 2>&1); then
        echo "Expected $1 to fail compilation" >&2
        exit 1
    fi
    if ! grep -Fq "$2" <<< "$output"; then
        echo "$output" >&2
        exit 1
    fi
    echo "PASS $1"
}

check_diagnostic tests/compile_fail/unknown_root_method.mojo "Unsupported root_scalar method"
check_diagnostic tests/compile_fail/missing_root_derivative.mojo "Newton requires root_scalar"
check_diagnostic tests/compile_fail/invalid_step_direction.mojo "Unsupported derivative step_direction"
check_diagnostic tests/compile_fail/invalid_quad_rule.mojo "Unsupported qag_rule"
check_diagnostic tests/compile_fail/invalid_quad_method.mojo "Unsupported quad method"
check_diagnostic tests/compile_fail/qng_rule.mojo "QNG uses a fixed rule cascade"
