# ===----------------------------------------------------------------------=== #
# SciJo: Lambert W function (real branches W_0 and W_{-1})
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Lambert W Function (`scijo.special.lambertw`)
===============================================
Principal (`k = 0`) and lower (`k = -1`) real branches of the Lambert W
function, solving `w * exp(w) = x`.

Uses branchless initial approximations (branch-point Puiseux series near
`-1/e`, logarithmic/asymptotic expansions elsewhere) refined by 6 fixed
Halley iterations (Corless et al. 1996, Eqs. 4.19, 4.22, 5.9).

References
----------
- Corless, R. M., Gonnet, G. H., Hare, D. E. G., Jeffrey, D. J., and
  Knuth, D. E. (1996). "On the Lambert W Function." *Advances in
  Computational Mathematics* 5, 329–359.
- NIST Digital Library of Mathematical Functions (https://dlmf.nist.gov/),
  Section 4.13.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import (
    Numeric,
    mask_ge,
    max_of,
    nonzero_or,
    select,
)

# ===----------------------------------------------------------------------=== #
# Compile-time mathematical constants
# ===----------------------------------------------------------------------=== #
comptime _E: Float64 = 2.71828182845904523536
comptime _NEG_INV_E: Float64 = -0.36787944117144232160  # -1 / e


def lambertw[T: Numeric](x: T, k: Int = 0) -> T:
    """Real branches of the Lambert W function `W_k(x)` solving `w * e^w = x`.

    Supports the two real branches:
    - `k == 0` (principal branch): defined for `x >= -1/e`, returning `W_0(x) >= -1`.
    - `k == -1` (lower branch): defined for `-1/e <= x < 0`, returning `W_{-1}(x) <= -1`
      and `-Inf` at `x == 0`.

    Returns `NaN` outside the real domain or for any other branch index `k`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Real argument.
        k: Branch index (`0` for principal branch, `-1` for lower real branch).

    Returns:
        `W_k(x)`, `-Inf` at `(0, k=-1)`, or `NaN` outside the real domain.

    Examples:
        ```mojo
        from scijo.special import lambertw

        var w0 = lambertw(Float64(1.0))         # 0.5671432904097838... (Omega)
        var wm1 = lambertw(Float64(-0.2), -1)   # -2.5426413577735265...
        ```
    """
    if k != 0 and k != -1:
        return T.constant(nan[DType.float64]())

    var zero = T.constant(0.0)
    var one = T.one()
    var two = T.constant(2.0)
    var e_val = T.constant(_E)
    var neg_inv_e = T.constant(_NEG_INV_E)

    if k == 0:
        # Valid domain: x >= -1/e.
        var is_below = one - mask_ge(x, neg_inv_e)
        var is_branch_pt = mask_ge(zero, (x - neg_inv_e).abs())
        var is_special = mask_ge(is_below + is_branch_pt, one)

        var sx = select(is_special, zero, x)

        # Regime masks on valid x > -1/e:
        #   near branch point: sx < -0.3
        #   large: sx >= 3.0
        #   middle: -0.3 <= sx < 3.0
        var is_near_bp = one - mask_ge(sx, T.constant(-0.3))
        var is_large = mask_ge(sx, T.constant(3.0))

        # Puiseux series near -1/e (Corless et al. 1996, Eq. 4.22).
        var p_arg = max_of(zero, two * (e_val * sx + one))
        var p = p_arg.sqrt()
        var w_bp = (
            -one
            + p
            - p * p * T.constant(1.0 / 3.0)
            + p * p * p * T.constant(11.0 / 72.0)
        )

        # Middle initial guess: ln(1 + sx) (exact at sx == 0).
        var mid_arg = select(is_near_bp, one, one + sx)
        var w_mid = mid_arg.log()

        # Asymptotic initial guess for sx >= 3 (Corless et al. 1996, Eq. 4.19).
        var large_x = select(is_large, sx, T.constant(3.0))
        var l1 = large_x.log()
        var l2 = l1.log()
        var w_large = l1 - l2 + l2 / l1

        var w = select(is_large, w_large, select(is_near_bp, w_bp, w_mid))

        # 6 fixed Halley iterations in overflow-free scaled form (since w >= -1,
        # exp(-w) <= e never overflows even for x = 1e308):
        #   r = w - x * exp(-w)
        #   w <- w - r / ((w + 1) - (w + 2) * r / (2*w + 2))
        comptime for _ in range(6):
            var r = w - sx * (-w).exp()
            var wp1 = nonzero_or(w + one, one)
            var denom = wp1 - (w + two) * r / (two * wp1)
            w = w - r / nonzero_or(denom, one)

        var result = select(is_branch_pt, -one, w)
        return result + zero / (one - is_below)

    # k == -1: valid domain is -1/e <= x < 0 (-Inf at x == 0, NaN elsewhere).
    var is_zero = mask_ge(zero, x.abs())
    var is_below = one - mask_ge(x, neg_inv_e)
    var is_pos = one - mask_ge(zero, x)
    var is_outside = mask_ge(is_below + is_pos, one)
    var is_branch_pt = mask_ge(zero, (x - neg_inv_e).abs())
    var is_special = mask_ge(is_outside + is_zero + is_branch_pt, one)

    var sx = select(is_special, T.constant(-0.2), x)
    var is_near_bp = one - mask_ge(sx, T.constant(-0.3))

    # Puiseux series near -1/e with negative square root (Corless et al. 1996, Eq. 4.22).
    var p_arg = max_of(zero, two * (e_val * sx + one))
    var p = p_arg.sqrt()
    var w_bp = (
        -one
        - p
        - p * p * T.constant(1.0 / 3.0)
        - p * p * p * T.constant(11.0 / 72.0)
    )

    # Asymptotic initial guess for -0.3 <= sx < 0 (Corless et al. 1996, Eq. 4.19).
    var l1 = (-sx).log()  # l1 < 0
    var l2 = (-l1).log()
    var w_asymp = l1 - l2 + l2 / l1

    var w = select(is_near_bp, w_bp, w_asymp)

    # 6 fixed Halley iterations (since w <= -1, exp(w) <= 1/e never overflows):
    #   f = w * exp(w) - x
    #   w <- w - f / (exp(w) * (w + 1) - (w + 2) * f / (2*w + 2))
    comptime for _ in range(6):
        var ew = w.exp()
        var f = w * ew - sx
        var wp1 = nonzero_or(w + one, -one)
        var denom = ew * wp1 - (w + two) * f / (two * wp1)
        w = w - f / nonzero_or(denom, -one)

    var result = select(is_branch_pt, -one, w)
    return result - is_zero / (one - is_zero) + zero / (one - is_outside)
