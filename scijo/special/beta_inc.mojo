# ===----------------------------------------------------------------------=== #
# SciJo: Regularized incomplete beta function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Regularized Incomplete Beta Function (`scijo.special.beta_inc`)
==================================================================
`beta_inc(a, b, x) = I_x(a, b)`, via Lentz's modified continued fraction
(the standard well-conditioned form, convergent for
`x < (a+1)/(a+b+2)`; swapped to its complement `1 - I_{1-x}(b, a)` above
that threshold, where the same continued fraction converges quickly
instead). Domain: `a > 0`, `b > 0`, `0 <= x <= 1`.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special._continued_fraction import _clamp_small_denominator
from scijo.special.gamma import lngamma
from scijo.types import (
    Numeric,
    blend,
    ge_indicator,
)

# ===----------------------------------------------------------------------=== #
# Regularized incomplete beta function
# ===----------------------------------------------------------------------=== #
comptime _BETA_INC_MAXIT: Int = 200


def _beta_inc_continued_fraction[T: Numeric](a: T, b: T, x: T) -> T:
    """Lentz's continued fraction for `I_x(a, b) / (x^a*(1-x)^b/(a*B(a,b)))`,
    valid for `0 < x < (a+1)/(a+b+2)`.
    """
    var one = T.one()
    var sum_ab = a + b
    var a_plus_1 = a + one
    var a_minus_1 = a - one
    var lentz_c = one
    var lentz_d = one / _clamp_small_denominator(one - sum_ab * x / a_plus_1)
    var cf_estimate = lentz_d
    var step = one
    for _ in range(1, _BETA_INC_MAXIT):
        var two_step = step + step
        # Even Lentz step
        var even_coeff = (
            step * (b - step) * x / ((a_minus_1 + two_step) * (a + two_step))
        )
        lentz_d = _clamp_small_denominator(one + even_coeff * lentz_d)
        lentz_c = _clamp_small_denominator(one + even_coeff / lentz_c)
        lentz_d = one / lentz_d
        cf_estimate = cf_estimate * (lentz_d * lentz_c)
        # Odd Lentz step
        var odd_coeff = (
            -(a + step)
            * (sum_ab + step)
            * x
            / ((a + two_step) * (a_plus_1 + two_step))
        )
        lentz_d = _clamp_small_denominator(one + odd_coeff * lentz_d)
        lentz_c = _clamp_small_denominator(one + odd_coeff / lentz_c)
        lentz_d = one / lentz_d
        cf_estimate = cf_estimate * (lentz_d * lentz_c)
        step = step + one
    return cf_estimate


def beta_inc[T: Numeric](a: T, b: T, x: T) -> T:
    """The regularized incomplete beta function, `I_x(a, b)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: The first shape parameter. Must be positive.
        b: The second shape parameter. Must be positive.
        x: The point at which to evaluate `I_x`. Must be in `[0, 1]`.

    Returns:
        `I_x(a, b)`, in `[0, 1]`.

    Examples:
        ```mojo
        from scijo.special import beta_inc

        var y = beta_inc(Float64(2.0), Float64(3.0), Float64(0.4))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    # Boundary masks: 1 at x <= 0, 1 at x >= 1 (mutually exclusive).
    var is_le_zero = ge_indicator(zero, x)
    var is_ge_one = ge_indicator(x, one)
    var is_boundary = is_le_zero + is_ge_one

    # Guard x strictly inside (0, 1) so log(x) and log(1 - x) never hit -Inf
    # on boundary lanes; NaN inputs still propagate through blend.
    var interior_x = blend(is_boundary, T.constant(0.5), x)

    var prefactor = (
        lngamma(a + b)
        - lngamma(a)
        - lngamma(b)
        + a * interior_x.log()
        + b * (one - interior_x).log()
    ).exp()

    # 1 where x >= (a+1)/(a+b+2): swap to complement I_x(a,b) = 1 - I_{1-x}(b,a)
    # so the continued fraction is evaluated only once in its convergent regime.
    var use_symmetry = ge_indicator(
        interior_x, (a + one) / (a + b + T.constant(2.0))
    )
    var eff_a = blend(use_symmetry, b, a)
    var eff_b = blend(use_symmetry, a, b)
    var eff_x = blend(use_symmetry, one - interior_x, interior_x)

    var cf_value = (
        prefactor * _beta_inc_continued_fraction(eff_a, eff_b, eff_x) / eff_a
    )
    # Invert back to I_x(a, b) on lanes that used the symmetry relation.
    var interior_result = blend(use_symmetry, one - cf_value, cf_value)
    # Apply exact boundary values 0.0 (for x <= 0) and 1.0 (for x >= 1).
    var result = blend(is_le_zero, zero, interior_result)
    return blend(is_ge_one, one, result)
