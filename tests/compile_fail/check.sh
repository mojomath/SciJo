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
check_diagnostic tests/compile_fail/invalid_least_squares_method.mojo "Unsupported least_squares method"
check_diagnostic tests/compile_fail/invalid_minimize_method.mojo "Unsupported minimize method"
check_diagnostic tests/compile_fail/mismatched_minimize_options.mojo "Options type does not match the minimize method."
check_diagnostic tests/compile_fail/irrelevant_minimize_option.mojo "unexpected keyword argument 'xatol'"
check_diagnostic tests/compile_fail/invalid_solve_ivp_method.mojo "Unsupported solve_ivp method"
check_diagnostic tests/compile_fail/invalid_root_method.mojo "Unsupported root method"
check_diagnostic tests/compile_fail/invalid_minimize_scalar_method.mojo "Unsupported minimize_scalar method"
check_diagnostic tests/compile_fail/positional_derivative_tolerance.mojo "candidate not viable: unexpected argument"
check_diagnostic tests/compile_fail/positional_fixed_quad_order.mojo "candidate not viable: unexpected argument"
check_diagnostic tests/compile_fail/positional_root_scalar_tolerance.mojo "candidate not viable: unexpected argument"
check_diagnostic tests/compile_fail/integer_fftfreq.mojo "SciJo [fftfreq]: dtype must be floating-point"
check_diagnostic tests/compile_fail/integer_rfftfreq.mojo "SciJo [rfftfreq]: dtype must be floating-point"
