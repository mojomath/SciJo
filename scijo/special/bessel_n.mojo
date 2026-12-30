# ===----------------------------------------------------------------------=== #
# SciJo: General-order Bessel functions for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""General-Order Bessel Functions (`scijo.special.bessel_n`)
============================================================
Integer-order Bessel functions built from `scijo.special.bessel`'s order-0
and order-1 functions via the three-term recurrences all four families
share: `F_{n+1}(x) = (2n/x)*F_n(x) -/+ F_{n-1}(x)` (`-` for `J`/`Y`, `+` for
`I`/`K`). Domain: `n >= 0`; `Y`/`K` additionally need `x > 0`.
Negative orders return NaN in all four families.

`Y_n`/`K_n` recur upward from `Y0,Y1`/`K0,K1` directly - stable, because
`Y`/`K` are each family's *dominant* (growing) solution. `J_n`/`I_n` are the
*minimal* (decaying) solution, for which upward recurrence amplifies
rounding error once `n` grows past `x`; both instead use Miller's algorithm
(downward recurrence from a safely higher order, normalized afterward -
`J_n` against the oscillating-sum identity `J0(x) + 2*sum_k J_2k(x) = 1`,
`I_n` against the direct ratio `I0(x)/(unnormalized I0)`), the standard fix
for that instability. `J_n` additionally uses forward recurrence directly
when `x > n`, where it's stable too and the series/asymptotic split in
`bessel_j0`/`bessel_j1` already gives a good starting point.

References
----------
- Numerical Recipes, "Bessel Functions of Integer Order" (the stable-
  recurrence-direction algorithm, including Miller's method and its two
  normalizations, is the standard one; reimplemented from its description
  here, not copied from any existing source).
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.bessel import (
    bessel_i0,
    bessel_i1,
    bessel_j0,
    bessel_j1,
    bessel_k0,
    bessel_k1,
    bessel_y0,
    bessel_y1,
)
from scijo.types import (
    Numeric,
    blend,
    ge_indicator,
    guard_nonzero,
)

comptime _BESSEL_N_ACC: Int = 40
comptime _RESCALE_THRESHOLD: Float64 = 1e10
comptime _RESCALE_FACTOR: Float64 = 1e-10


def _integer_sqrt(value: Int) -> Int:
    """Floor integer square root (pure integer arithmetic, GPU-safe)."""
    if value <= 0:
        return 0
    var root = value
    var next_root = (root + 1) // 2
    while next_root < root:
        root = next_root
        next_root = (root + value // root) // 2
    return root


def _from_nonneg_int[T: Numeric](value: Int) -> T:
    """Converts a non-negative `Int` to `T` via binary doubling (no Float64)."""
    var result = T.constant(0.0)
    var bit_val = T.one()
    var rem = value
    while rem > 0:
        if (rem & 1) != 0:
            result = result + bit_val
        bit_val = bit_val + bit_val
        rem >>= 1
    return result


# ===----------------------------------------------------------------------=== #
# J_n (first kind), Y_n (second kind)
# ===----------------------------------------------------------------------=== #


def bessel_jn[T: Numeric](n: Int, x: T) -> T:
    """The order-`n` Bessel function of the first kind, `J_n(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: The order. Must be non-negative.
        x: The point at which to evaluate `J_n`.

    Returns:
        `J_n(x)`, or NaN if `n < 0`.
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return bessel_j0(x)
    if n == 1:
        return bessel_j1(x)

    var zero = T.constant(0.0)
    var one = T.one()
    var two = T.constant(2.0)

    var abs_x = x.abs()
    var parity_sign = one.copysign(x) if n % 2 == 1 else one
    # 1 where x == 0 (for n >= 2, J_n(0) = 0), 0 otherwise.
    var is_zero = ge_indicator(zero, abs_x)
    # Guard 2/x against division by zero on x == 0 lanes.
    var positive_x = blend(is_zero, one, abs_x)

    # 1 where |x| > n (upward recurrence is stable), 0 where |x| <= n (use Miller).
    var order_as_t = _from_nonneg_int[T](n)
    var use_forward = one - ge_indicator(order_as_t, positive_x)

    # Forward recurrence branch: guard inactive lanes with n + 1 > n so upward
    # recurrence never blows up on small |x|.
    var forward_x = blend(use_forward, positive_x, order_as_t + one)
    var two_over_forward_x = two / forward_x
    var prev_val = bessel_j0(forward_x)
    var curr_val = bessel_j1(forward_x)
    var step_f = one
    for _ in range(1, n):
        var next_val = step_f * two_over_forward_x * curr_val - prev_val
        prev_val = curr_val
        curr_val = next_val
        step_f = step_f + one

    # Miller's downward recurrence branch: guard inactive lanes with 1.0.
    var miller_x = blend(use_forward, one, positive_x)
    var two_over_miller_x = two / miller_x
    var start_order = 2 * ((n + _integer_sqrt(_BESSEL_N_ACC * n)) // 2)
    var rescale_threshold = T.constant(_RESCALE_THRESHOLD)
    var rescale_factor = T.constant(_RESCALE_FACTOR)
    var accumulate_even = False
    var higher_val = zero
    var target_val = zero
    var norm_sum = zero
    var current_val = one
    var step_m = _from_nonneg_int[T](start_order)
    for order in range(start_order, 0, -1):
        var lower_val = step_m * two_over_miller_x * current_val - higher_val
        higher_val = current_val
        current_val = lower_val
        # 1 where |current_val| >= 1e10: rescale all running values by 1e-10
        # to prevent overflow without changing the normalized ratio.
        var needs_rescale = ge_indicator(current_val.abs(), rescale_threshold)
        var scale = blend(needs_rescale, rescale_factor, one)
        current_val = current_val * scale
        higher_val = higher_val * scale
        target_val = target_val * scale
        norm_sum = norm_sum * scale
        if accumulate_even:
            norm_sum = norm_sum + current_val
        accumulate_even = not accumulate_even
        if order == n:
            target_val = higher_val
        step_m = step_m - one
    norm_sum = two * norm_sum - current_val
    # guard_nonzero protects against zero denominator on degenerate lanes.
    var miller_val = target_val / guard_nonzero(norm_sum)

    # Select forward recurrence for |x| > n, Miller's algorithm for |x| <= n.
    var result = blend(use_forward, curr_val, miller_val)
    # Return exact 0.0 on x == 0 lanes.
    result = blend(is_zero, zero, result)
    return parity_sign * result


def bessel_yn[T: Numeric](n: Int, x: T) -> T:
    """The order-`n` Bessel function of the second kind, `Y_n(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: The order. Must be non-negative.
        x: The point at which to evaluate `Y_n`. Must be positive.

    Returns:
        `Y_n(x)`, or NaN if `n < 0`. Diverges as `x -> 0`.
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return bessel_y0(x)
    if n == 1:
        return bessel_y1(x)

    var one = T.one()
    var two_over_x = T.constant(2.0) / x
    var prev_val = bessel_y0(x)
    var curr_val = bessel_y1(x)
    var step = one
    for _ in range(1, n):
        var next_val = step * two_over_x * curr_val - prev_val
        prev_val = curr_val
        curr_val = next_val
        step = step + one
    return curr_val


# ===----------------------------------------------------------------------=== #
# I_n (modified, first kind), K_n (modified, second kind)
# ===----------------------------------------------------------------------=== #


def bessel_in[T: Numeric](n: Int, x: T) -> T:
    """The order-`n` modified Bessel function of the first kind, `I_n(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: The order. Must be non-negative.
        x: The point at which to evaluate `I_n`.

    Returns:
        `I_n(x)`, or NaN if `n < 0`.
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return bessel_i0(x)
    if n == 1:
        return bessel_i1(x)

    var zero = T.constant(0.0)
    var one = T.one()

    var abs_x = x.abs()
    var parity_sign = one.copysign(x) if n % 2 == 1 else one
    # 1 where x == 0 (for n >= 2, I_n(0) = 0), 0 otherwise.
    var is_zero = ge_indicator(zero, abs_x)
    # Guard 2/x against division by zero on x == 0 lanes.
    var positive_x = blend(is_zero, one, abs_x)

    var two_over_x = T.constant(2.0) / positive_x
    var start_order = 2 * (n + _integer_sqrt(_BESSEL_N_ACC * n))
    var rescale_threshold = T.constant(_RESCALE_THRESHOLD)
    var rescale_factor = T.constant(_RESCALE_FACTOR)
    var higher_val = zero
    var target_val = zero
    var current_val = one
    var step = _from_nonneg_int[T](start_order)
    for order in range(start_order, 0, -1):
        var lower_val = higher_val + step * two_over_x * current_val
        higher_val = current_val
        current_val = lower_val
        # 1 where |current_val| >= 1e10: rescale to prevent overflow.
        var needs_rescale = ge_indicator(current_val.abs(), rescale_threshold)
        var scale = blend(needs_rescale, rescale_factor, one)
        target_val = target_val * scale
        current_val = current_val * scale
        higher_val = higher_val * scale
        if order == n:
            target_val = higher_val
        step = step - one
    # Normalize against I0(|x|); guard_nonzero protects against zero denominator.
    var result = target_val * (
        bessel_i0(positive_x) / guard_nonzero(current_val)
    )
    # Return exact 0.0 on x == 0 lanes.
    return parity_sign * blend(is_zero, zero, result)


def bessel_kn[T: Numeric](n: Int, x: T) -> T:
    """The order-`n` modified Bessel function of the second kind, `K_n(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: The order. Must be non-negative.
        x: The point at which to evaluate `K_n`. Must be positive.

    Returns:
        `K_n(x)`, or NaN if `n < 0`. Diverges as `x -> 0`.
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return bessel_k0(x)
    if n == 1:
        return bessel_k1(x)

    var one = T.one()
    var two_over_x = T.constant(2.0) / x
    var prev_val = bessel_k0(x)
    var curr_val = bessel_k1(x)
    var step = one
    for _ in range(1, n):
        var next_val = prev_val + step * two_over_x * curr_val
        prev_val = curr_val
        curr_val = next_val
        step = step + one
    return curr_val
