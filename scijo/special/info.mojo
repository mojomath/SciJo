# ===----------------------------------------------------------------------=== #
# SciJo: Information-theory and ML primitives for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Information Theory & ML Primitives (`scijo.special.info`)
============================================================
Numerically stable entropy, divergence, logistic, and log-sum-exp primitives.

- `xlogy`, `xlog1py`: guarded `x * ln(y)` and `x * ln(1 + y)` returning `0` at
  `x = 0` without `0 * (-Inf)` NaN poisoning.
- `entr`, `rel_entr`, `kl_div`: Shannon entropy, relative entropy, and
  Kullback-Leibler divergence with standard convex-analysis boundary values.
- `expit`, `logit`, `log_expit`: overflow-free logistic sigmoid, its inverse,
  and its logarithm.
- `logsumexp`: max-shifted log-sum-exp reduction over an `NDArray`.

All scalar functions are generic over `scijo.types.Numeric` and branchless.

References
----------
- Goldberg, D. (1991). "What Every Computer Scientist Should Know About
  Floating-Point Arithmetic." *ACM Computing Surveys* 23(1), 5-48, Theorem 4
  (compensated `log1p`).
- Blanchard, P., Higham, D. J., & Higham, N. J. (2021). "Accurately Computing
  the Log-Sum-Exp and Softmax Functions." *IMA Journal of Numerical Analysis*
  41(4), 2311-2330.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isnan
from std.utils.numerics import inf, nan, neg_inf

# ===----------------------------------------------------------------------=== #
# Third-party
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import (
    Numeric,
    mask_ge,
    nonzero_or,
    select,
)

# ===----------------------------------------------------------------------=== #
# Internal compensated log1p (Goldberg 1991, Theorem 4)
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _log1p[T: Numeric](y: T) -> T:
    """Branchless `ln(1 + y)` accurate near `y = 0` via Goldberg (1991)
    Theorem 4: `u = 1 + y`; if `u == 1` return `y`, else `ln(u) * y / (u - 1)`.

    For `y >= 1`, `(1 + y).log()` has no cancellation and is used directly
    (which also preserves `+Inf` cleanly).
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var u = one + y
    var u_minus_1 = u - one
    # 1 where y >= 1 (no cancellation in ln(1 + y)), 0 where y < 1.
    var is_large = mask_ge(y, one)
    # 1 where 1 + y rounds to 1 (|y| < eps/2), 0 otherwise.
    var is_tiny = mask_ge(zero, u_minus_1.abs())
    # Guard log(u) on tiny lanes and guard (u - 1) against zero division.
    var safe_u = select(is_tiny, one, u)
    var safe_denom = nonzero_or(u_minus_1)
    var log_u = safe_u.log()
    var goldberg = select(is_tiny, y, log_u * y / safe_denom)
    return select(is_large, u.log(), goldberg)


# ===----------------------------------------------------------------------=== #
# Guarded logarithmic products
# ===----------------------------------------------------------------------=== #


def xlogy[T: Numeric](x: T, y: T) -> T:
    """Computes `x * ln(y)`, returning `0` when `x == 0` (even if `y == 0`),
    while preserving `NaN` if `y` is `NaN`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Multiplier.
        y: Logarithm argument.

    Returns:
        `x * ln(y)`, or `0` when `x == 0` and `y` is not `NaN`.

    Examples:
        ```mojo
        from scijo.special import xlogy

        var z = xlogy(Float64(0.0), Float64(0.0))  # 0.0
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    # 1 where x == 0, 0 otherwise.
    var is_x_zero = mask_ge(zero, x.abs())
    # 1 where y <= 0, 0 where y > 0 (NaN propagates through select).
    var is_y_le_zero = mask_ge(zero, y)
    # Substitute y = 1 only when x == 0 and y <= 0 so log(y) is finite while
    # preserving exact Dual derivative dx * log(y) when x == 0 and y > 0.
    var safe_y = select(is_x_zero * is_y_le_zero, one, y)
    return x * safe_y.log()


def xlog1py[T: Numeric](x: T, y: T) -> T:
    """Computes `x * ln(1 + y)`, returning `0` when `x == 0` (even if
    `y == -1`), while preserving `NaN` if `y` is `NaN`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Multiplier.
        y: Offset logarithm argument (`1 + y > 0` when `x != 0`).

    Returns:
        `x * ln(1 + y)`, or `0` when `x == 0` and `y` is not `NaN`.

    Examples:
        ```mojo
        from scijo.special import xlog1py

        var z = xlog1py(Float64(2.0), Float64(1e-12))
        ```
    """
    var zero = T.constant(0.0)
    # 1 where x == 0, 0 otherwise.
    var is_x_zero = mask_ge(zero, x.abs())
    # 1 where y <= -1, 0 where y > -1.
    var is_y_le_neg1 = mask_ge(T.constant(-1.0), y)
    # Substitute y = 0 only when x == 0 and y <= -1 so _log1p stays finite.
    var safe_y = select(is_x_zero * is_y_le_neg1, zero, y)
    return x * _log1p(safe_y)


# ===----------------------------------------------------------------------=== #
# Entropy and divergence
# ===----------------------------------------------------------------------=== #


def entr[T: Numeric](x: T) -> T:
    """Element-wise Shannon entropy term `-x * ln(x)`.

    Returns `-x * ln(x)` for `x > 0`, `0` for `x == 0`, and `-Inf` for
    `x < 0` (matching `scipy.special.entr`).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Input value.

    Returns:
        `-x * ln(x)` for `x > 0`, `0` at `x == 0`, `-Inf` for `x < 0`.

    Examples:
        ```mojo
        from scijo.special import entr

        var h = entr(Float64(0.5))  # 0.34657359027997264
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    # 1 where x == 0, 1 where x < 0 (mutually exclusive).
    var is_zero = mask_ge(zero, x.abs())
    var is_neg = mask_ge(zero, x) * (one - is_zero)
    # Guard log(x) on x <= 0 lanes by substituting 1.0 (log(1) = 0).
    var safe_x = select(is_zero + is_neg, one, x)
    var result = -(x * safe_x.log())
    # Additive -Inf injection for x < 0: 0/1 = 0 when x >= 0, -1/0 = -Inf when x < 0.
    return result - is_neg / (one - is_neg)


def rel_entr[T: Numeric](x: T, y: T) -> T:
    """Element-wise relative entropy `x * ln(x / y)`.

    Returns `x * ln(x / y)` for `x > 0, y > 0`, `0` for `x == 0, y >= 0`,
    and `+Inf` otherwise (matching `scipy.special.rel_entr`).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: First argument.
        y: Second argument.

    Returns:
        Relative entropy `x * ln(x / y)` with standard boundary values.

    Examples:
        ```mojo
        from scijo.special import rel_entr

        var d = rel_entr(Float64(0.5), Float64(0.25))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var is_x_zero = mask_ge(zero, x.abs())
    var is_x_pos = one - mask_ge(zero, x)
    var is_y_pos = one - mask_ge(zero, y)
    var is_y_ge_zero = mask_ge(y, zero)

    # Disjoint domain partition: both positive, (x==0, y>=0), or +Inf region.
    var is_both_pos = is_x_pos * is_y_pos
    var is_zero_case = is_x_zero * is_y_ge_zero
    var is_inf_case = one - (is_both_pos + is_zero_case)

    # Guard x / y and log on non-interior lanes.
    var safe_x = select(is_both_pos, x, one)
    var safe_y = select(is_both_pos, y, one)
    var interior = select(is_both_pos, x * (safe_x / safe_y).log(), zero)
    # Additive +Inf injection on out-of-domain lanes.
    return interior + is_inf_case / (one - is_inf_case)


def kl_div[T: Numeric](x: T, y: T) -> T:
    """Element-wise Kullback-Leibler divergence `x * ln(x / y) - x + y`.

    Returns `x * ln(x / y) - x + y` for `x > 0, y > 0`, `y` for
    `x == 0, y >= 0`, and `+Inf` otherwise (matching `scipy.special.kl_div`).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: First argument.
        y: Second argument.

    Returns:
        Kullback-Leibler divergence `x * ln(x / y) - x + y`.

    Examples:
        ```mojo
        from scijo.special import kl_div

        var d = kl_div(Float64(0.5), Float64(0.25))
        ```
    """
    return rel_entr(x, y) - x + y


# ===----------------------------------------------------------------------=== #
# Logistic sigmoid, logit, and log-sigmoid
# ===----------------------------------------------------------------------=== #


def expit[T: Numeric](x: T) -> T:
    """Logistic sigmoid function `1 / (1 + exp(-x))`, evaluated without
    overflow for arbitrarily large `|x|`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Input value.

    Returns:
        `1 / (1 + exp(-x))`, in `[0, 1]`.

    Examples:
        ```mojo
        from scijo.special import expit

        var p = expit(Float64(0.0))  # 0.5
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    # 1 where x >= 0 (1 / (1 + exp(-x))), 0 where x < 0 (exp(x) / (1 + exp(x))).
    var is_nonneg = mask_ge(x, zero)
    var e = (-x.abs()).exp()
    return select(is_nonneg, one, e) / (one + e)


def logit[T: Numeric](p: T) -> T:
    """Logit function `ln(p / (1 - p))`, the inverse of `expit`.

    Returns `-Inf` at `p == 0`, `+Inf` at `p == 1`, and `NaN` outside
    `[0, 1]`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        p: Probability in `[0, 1]`.

    Returns:
        `ln(p / (1 - p))`.

    Examples:
        ```mojo
        from scijo.special import logit

        var x = logit(Float64(0.5))  # 0.0
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var is_zero = mask_ge(zero, p.abs())
    var is_one = mask_ge(zero, (p - one).abs())
    var is_below = mask_ge(zero, p) * (one - is_zero)
    var is_above = mask_ge(p, one) * (one - is_one)
    var is_outside = is_below + is_above
    var is_special = is_zero + is_one + is_outside

    # Guard p strictly inside (0, 1) on boundary/out-of-domain lanes.
    var safe_p = select(is_special, T.constant(0.5), p)
    var interior = (safe_p / (one - safe_p)).log()
    # Additive -Inf at 0, +Inf at 1, and NaN outside [0, 1].
    var result = interior - is_zero / (one - is_zero) + is_one / (one - is_one)
    return result + zero / (one - is_outside)


def log_expit[T: Numeric](x: T) -> T:
    """Logarithm of the logistic sigmoid, `ln(expit(x)) = -ln(1 + exp(-x))`,
    evaluated accurately without overflow or underflow across all real `x`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Input value.

    Returns:
        `ln(expit(x))`.

    Examples:
        ```mojo
        from scijo.special import log_expit

        var lp = log_expit(Float64(-100.0))  # -100.0
        ```
    """
    var zero = T.constant(0.0)
    # 1 where x >= 0 (-log1p(exp(-x))), 0 where x < 0 (x - log1p(exp(x))).
    var is_nonneg = mask_ge(x, zero)
    var e = (-x.abs()).exp()
    return select(is_nonneg, zero, x) - _log1p(e)


# ===----------------------------------------------------------------------=== #
# Log-sum-exp reduction over NDArray
# ===----------------------------------------------------------------------=== #


def logsumexp[
    dtype: DType
](x: NDArray[dtype]) raises -> Scalar[dtype] where dtype.is_floating_point():
    """Computes `ln(sum_i exp(x_i))` over all elements of `x` using the
    max-shift trick for overflow/underflow stability (Blanchard, Higham, &
    Higham 2021).

    Returns `-Inf` for an empty array (matching `scipy.special.logsumexp`),
    `NaN` if any element is `NaN`, `+Inf` if any element is `+Inf` (with no
    `NaN`), and `-Inf` if all elements are `-Inf`.

    Parameters:
        dtype: Floating-point element dtype of `x`.

    Args:
        x: Input `NDArray`.

    Returns:
        `ln(sum_i exp(x_i))` as `Scalar[dtype]`.

    Raises:
        Error: If element access fails.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.special import logsumexp

        var a = nm.array[DType.float64]("[1.0, 2.0, 3.0]")
        var y = logsumexp(a)
        ```
    """
    if x.size == 0:
        return neg_inf[dtype]()

    var max_val = neg_inf[dtype]()
    for i in range(x.size):
        var v = x.item(i)
        if isnan(v):
            return nan[dtype]()
        if v > max_val:
            max_val = v

    if max_val == neg_inf[dtype]():
        return neg_inf[dtype]()
    if max_val == inf[dtype]():
        return inf[dtype]()

    var acc = Scalar[dtype](0.0)
    for i in range(x.size):
        acc = acc + (x.item(i) - max_val).exp()
    return max_val + acc.log()
