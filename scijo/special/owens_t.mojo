# ===----------------------------------------------------------------------=== #
# SciJo: Owen's T function
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Owen's T Function (`scijo.special.owens_t`)
==============================================
`owens_t(h, a) = (1 / (2*pi)) * int_0^a exp(-0.5 * h^2 * (1 + t^2)) / (1 + t^2) dt`.

Uses the exact symmetries `T(-h, a) = T(h, a)` and `T(h, -a) = -T(h, a)`, the
`|a| > 1` reduction identity (Owen 1956, Eq. 2.5) written in terms of
upper-tail `ndtr(-h)` to avoid cancellation for large `h`, and 32-point
Gauss–Legendre quadrature over the effective support `[0, min(|a|, 9.5 / max(|h|, 1))]`.

References
----------
- Owen, D. B. (1956). "Tables for computing bivariate normal probabilities."
  *Annals of Mathematical Statistics* 27(4), 1075–1090.
- Patefield, M. and Tandy, D. (2000). "Fast and accurate calculation of
  Owen's T function." *Journal of Statistical Software* 5(5), 1–25.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.ndtr import ndtr
from scijo.types import (
    Numeric,
    mask_ge,
    max_of,
    min_of,
    nonzero_or,
    select,
)

# ===----------------------------------------------------------------------=== #
# Compile-time constants: 1 / (2*pi) and positive-half 32-point Gauss-Legendre
# nodes and weights on [-1, 1] (symmetric pairs: +/- x_i with weight w_i).
# ===----------------------------------------------------------------------=== #
comptime _INV_TWO_PI: Float64 = 0.15915494309189533577


@inline(.always)
def _gl_pair[
    T: Numeric
](node: Float64, weight: Float64, half_b: T, neg_half_h2: T) -> T:
    """Evaluates one symmetric +/- node pair of 32-point Gauss–Legendre
    quadrature mapped from `[-1, 1]` to `[0, 2*half_b]`.
    """
    var one = T.one()
    var x = T.constant(node)
    var t_plus = half_b * (one + x)
    var t_minus = half_b * (one - x)
    var t_plus2 = t_plus * t_plus
    var t_minus2 = t_minus * t_minus
    var f_plus = (neg_half_h2 * t_plus2).exp() / (one + t_plus2)
    var f_minus = (neg_half_h2 * t_minus2).exp() / (one + t_minus2)
    return T.constant(weight) * (f_plus + f_minus)


def _owens_t_unit[T: Numeric](h_abs: T, a_pos: T) -> T:
    """Evaluates `T(h_abs, a_pos)` for `h_abs >= 0` and `0 <= a_pos <= 1`
    using 32-point Gauss–Legendre quadrature over the effective support
    `[0, min(a_pos, 9.5 / max(h_abs, 1))]`.
    """
    var half = T.constant(0.5)
    var one = T.one()

    # For t > 9.5 / h_abs, exp(-0.5 * h^2 * t^2) < exp(-45.125) < 3e-20, so
    # restricting the upper limit keeps the integrand smooth across the 32 nodes.
    var b_eff = min_of(a_pos, T.constant(9.5) / max_of(h_abs, one))
    var half_b = half * b_eff
    var neg_half_h2 = -half * h_abs * h_abs

    # 16 symmetric pairs of 32-point Gauss–Legendre nodes/weights on [-1, 1].
    var quad_sum = (
        _gl_pair(
            0.048307665687738317, 0.096540088514727576, half_b, neg_half_h2
        )
        + _gl_pair(
            0.14447196158279649, 0.095638720079274597, half_b, neg_half_h2
        )
        + _gl_pair(
            0.23928736225213706, 0.093844399080804386, half_b, neg_half_h2
        )
        + _gl_pair(
            0.33186860228212767, 0.09117387869576371, half_b, neg_half_h2
        )
        + _gl_pair(
            0.42135127613063533, 0.087652093004403686, half_b, neg_half_h2
        )
        + _gl_pair(
            0.50689990893222936, 0.083311924226946624, half_b, neg_half_h2
        )
        + _gl_pair(
            0.5877157572407623, 0.078193895787070117, half_b, neg_half_h2
        )
        + _gl_pair(
            0.66304426693021523, 0.072345794108848199, half_b, neg_half_h2
        )
        + _gl_pair(0.73218211874028971, 0.0658222227763616, half_b, neg_half_h2)
        + _gl_pair(
            0.79448379596794239, 0.058684093478535461, half_b, neg_half_h2
        )
        + _gl_pair(
            0.84936761373256997, 0.05099805926237596, half_b, neg_half_h2
        )
        + _gl_pair(
            0.89632115576605209, 0.042835898022226926, half_b, neg_half_h2
        )
        + _gl_pair(
            0.93490607593773967, 0.034273862913021633, half_b, neg_half_h2
        )
        + _gl_pair(
            0.96476225558750639, 0.025392065309262728, half_b, neg_half_h2
        )
        + _gl_pair(
            0.98561151154526827, 0.016274394730906486, half_b, neg_half_h2
        )
        + _gl_pair(
            0.99726386184948157, 0.0070186100094703618, half_b, neg_half_h2
        )
    )

    return half_b * T.constant(_INV_TWO_PI) * neg_half_h2.exp() * quad_sum


def owens_t[T: Numeric](h: T, a: T) -> T:
    """Owen's T function `T(h, a)`.

    Defined as
    `T(h, a) = (1 / (2*pi)) * int_0^a exp(-0.5 * h^2 * (1 + t^2)) / (1 + t^2) dt`
    (Owen 1956). Even in `h` and odd in `a`. For `|a| > 1`, applies the
    inversion identity `T(h, a) = 0.5*(q1 + q2) - q1*q2 - T(a*h, 1/a)` where
    `q1 = Phi(-|h|)` and `q2 = Phi(-|a*h|)` (avoiding cancellation for large
    `|h|`), then integrates over `[0, |a|] <= [0, 1]` via 32-point
    Gauss–Legendre quadrature.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        h: First real argument.
        a: Second real argument.

    Returns:
        `T(h, a)`.

    Examples:
        ```mojo
        from scijo.special import owens_t

        var y = owens_t(Float64(1.0), Float64(1.0))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    var h_abs = h.abs()
    var a_abs = a.abs()
    var sign_a = select(mask_ge(a, zero), one, -one)

    # 1 where |a| > 1, 0 where |a| <= 1.
    var is_gt_one = one - mask_ge(one, a_abs)

    # Direct branch for |a| <= 1.
    var a_small = select(is_gt_one, one, a_abs)
    var val_small = _owens_t_unit(h_abs, a_small)

    # Inversion branch for |a| > 1 (Owen 1956, Eq. 2.5):
    # Written with q1 = Phi(-|h|) = 1 - Phi(|h|), q2 = Phi(-|a*h|) = 1 - Phi(|a*h|)
    # so 0.5*(Phi(h) + Phi(a*h)) - Phi(h)*Phi(a*h) == 0.5*(q1 + q2) - q1*q2
    # without catastrophic cancellation at large |h|.
    var safe_a_large = select(is_gt_one, a_abs, one)
    var inv_a = one / nonzero_or(safe_a_large, one)
    var ah = safe_a_large * h_abs
    var q1 = ndtr(-h_abs)
    var q2 = ndtr(-ah)
    var val_large = half * (q1 + q2) - q1 * q2 - _owens_t_unit(ah, inv_a)

    return sign_a * select(is_gt_one, val_large, val_small)
