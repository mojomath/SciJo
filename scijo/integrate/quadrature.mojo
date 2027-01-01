# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Quadrature Integration (`scijo.integrate.quadrature`)
========================================================
General-purpose numerical integration. This module exposes `quad`,
dispatching to QNG, QAG, or QAGS quadrature, all built on the
Gauss-Kronrod rules and adaptive-subdivision priority queue in
`scijo.integrate.utility`.

References:
    - Netlib QUADPACK: https://www.netlib.org/quadpack/
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite, pow
from std.utils import StaticTuple

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.integrate.utility import (
    gk15_gauss_weights,
    gk15_kronrod_weights,
    gk15_nodes,
    gk21_gauss_weights,
    gk21_kronrod_weights,
    gk21_nodes,
    gk31_gauss_weights,
    gk31_kronrod_weights,
    gk31_nodes,
    gk41_gauss_weights,
    gk41_kronrod_weights,
    gk41_nodes,
    gk51_gauss_weights,
    gk51_kronrod_weights,
    gk51_nodes,
    gk61_gauss_weights,
    gk61_kronrod_weights,
    gk61_nodes,
    gk43_gauss21_weights,
    gk43_kronrod_weights,
    gk43_nodes,
    gk87_gauss43_weights,
    gk87_kronrod_weights,
    gk87_nodes,
    IntegralResult,
    largest_positive_dtype,
    machine_epsilon,
    QAGSInterval,
    QAGSPriorityQueue,
)

# ===----------------------------------------------------------------------=== #
# QAG rule aliases
# ===----------------------------------------------------------------------=== #

comptime QAG_GK15: Int = 1
"""7-point Gauss / 15-point Kronrod rule for `quad[..., method="qag"]`."""
comptime QAG_GK21: Int = 2
"""10-point Gauss / 21-point Kronrod rule (default) for `quad[..., method="qag"]`."""
comptime QAG_GK31: Int = 3
"""15-point Gauss / 31-point Kronrod rule for `quad[..., method="qag"]`."""
comptime QAG_GK41: Int = 4
"""20-point Gauss / 41-point Kronrod rule for `quad[..., method="qag"]`."""
comptime QAG_GK51: Int = 5
"""25-point Gauss / 51-point Kronrod rule for `quad[..., method="qag"]`."""
comptime QAG_GK61: Int = 6
"""30-point Gauss / 61-point Kronrod rule for `quad[..., method="qag"]`."""

# ===----------------------------------------------------------------------=== #
# Single-interval Gauss-Kronrod evaluation
# ===----------------------------------------------------------------------=== #


struct _GKResult[dtype: DType](Copyable, Movable):
    """Result of evaluating one Gauss-Kronrod rule over a single interval."""

    var result: Scalar[Self.dtype]
    """Kronrod (higher-order) estimate of the integral over the interval."""
    var abserr: Scalar[Self.dtype]
    """Estimated absolute error (rescaled |Kronrod - embedded Gauss|)."""
    var resabs: Scalar[Self.dtype]
    """Kronrod-weighted integral of |f|, used for error rescaling."""
    var resasc: Scalar[Self.dtype]
    """Kronrod-weighted integral of |f - mean(f)|, used for error rescaling."""
    var nfev: Int
    """Number of function evaluations used by this rule."""

    def __init__(
        out self,
        result: Scalar[Self.dtype] = 0,
        abserr: Scalar[Self.dtype] = 0,
        resabs: Scalar[Self.dtype] = 0,
        resasc: Scalar[Self.dtype] = 0,
        nfev: Int = 0,
    ):
        """Constructs a _GKResult from a single Gauss-Kronrod rule evaluation.

        Args:
            result: Kronrod (higher-order) estimate of the integral.
            abserr: Estimated absolute error.
            resabs: Kronrod-weighted integral of |f|.
            resasc: Kronrod-weighted integral of |f - mean(f)|.
            nfev: Number of function evaluations used.
        """
        self.result = result
        self.abserr = abserr
        self.resabs = resabs
        self.resasc = resasc
        self.nfev = nfev


def _rescale_error[
    dtype: DType
](
    err: Scalar[dtype], result_abs: Scalar[dtype], result_asc: Scalar[dtype]
) -> Scalar[dtype] where dtype.is_floating_point():
    """QUADPACK's standard error-rescaling heuristic (Piessens et al. 1983):
    shrinks the raw |Kronrod - Gauss| difference when it is small relative to
    the oscillation of `f` on the interval, and floors it at roughly 50 ULPs
    of `resabs` to avoid reporting an error estimate below machine precision.
    """
    var e = abs(err)
    var eps = Scalar[dtype](machine_epsilon[dtype]())
    if result_asc != 0 and e != 0:
        var scale = pow(200.0 * e / result_asc, Scalar[dtype](1.5))
        if scale < 1.0:
            e = result_asc * scale
        else:
            e = result_asc
    if result_abs > 0:
        var min_err = 50.0 * eps * result_abs
        if min_err > e:
            e = min_err
    return e


def _gk_eval[
    dtype: DType,
    N: Int,
    G: Int,
    F: def(Scalar[dtype]) -> Scalar[dtype],
](
    fn_: F,
    nodes: StaticTuple[Float64, N],
    kw: StaticTuple[Float64, N],
    gw: StaticTuple[Float64, G],
    a: Scalar[dtype],
    b: Scalar[dtype],
) raises -> _GKResult[dtype] where dtype.is_floating_point():
    """Evaluates a Gauss-Kronrod rule over `[a, b]`.

    `nodes[0]` is the center (0.0); `nodes[1:]` are the ascending positive
    half-nodes, each contributing `f(center - x)` and `f(center + x)`.
    `kw` holds a weight for every node. Embedded weights `gw` apply
    to alternate nodes, starting at the center for odd Gauss orders.
    """
    comptime assert G == N // 2
    var n = N
    var center = a * 0.5 + b * 0.5
    var half_length = b * 0.5 - a * 0.5
    var abs_half = abs(half_length)

    var f_center = fn_(center)
    var result_kronrod = f_center * Scalar[dtype](kw[0])
    var result_gauss = Scalar[dtype](0)
    comptime if N % 2 == 0:
        result_gauss = f_center * Scalar[dtype](gw[0])
    var result_abs = abs(result_kronrod)

    var fv1 = List[Scalar[dtype]](capacity=n - 1)
    var fv2 = List[Scalar[dtype]](capacity=n - 1)
    for i in range(1, n):
        var x = half_length * Scalar[dtype](nodes[i])
        var f1 = fn_(center - x)
        var f2 = fn_(center + x)
        fv1.append(f1)
        fv2.append(f2)
        var fsum = f1 + f2
        result_kronrod += Scalar[dtype](kw[i]) * fsum
        if i % 2 == N % 2:
            result_gauss += Scalar[dtype](gw[i // 2]) * fsum
        result_abs += Scalar[dtype](kw[i]) * (abs(f1) + abs(f2))

    var mean = result_kronrod * Scalar[dtype](0.5)
    var result_asc = Scalar[dtype](kw[0]) * abs(f_center - mean)
    for i in range(1, n):
        result_asc += Scalar[dtype](kw[i]) * (
            abs(fv1[i - 1] - mean) + abs(fv2[i - 1] - mean)
        )

    var err = (result_kronrod - result_gauss) * half_length

    var res = _GKResult[dtype]()
    res.result = result_kronrod * half_length
    res.resabs = result_abs * abs_half
    res.resasc = result_asc * abs_half
    res.abserr = _rescale_error[dtype](err, res.resabs, res.resasc)
    res.nfev = 2 * (n - 1) + 1
    return res^


def _qk_dispatch[
    dtype: DType,
    rule: Int,
    F: def(Scalar[dtype]) -> Scalar[dtype],
](fn_: F, a: Scalar[dtype], b: Scalar[dtype]) raises -> _GKResult[
    dtype
] where dtype.is_floating_point():
    """Selects the exact embedded rule at compile time."""
    comptime assert (
        QAG_GK15 <= rule and rule <= QAG_GK61
    ), "Unsupported qag_rule"
    comptime if rule == QAG_GK15:
        return _gk_eval[dtype](
            fn_,
            materialize[gk15_nodes](),
            materialize[gk15_kronrod_weights](),
            materialize[gk15_gauss_weights](),
            a,
            b,
        )
    elif rule == QAG_GK21:
        return _gk_eval[dtype](
            fn_,
            materialize[gk21_nodes](),
            materialize[gk21_kronrod_weights](),
            materialize[gk21_gauss_weights](),
            a,
            b,
        )
    elif rule == QAG_GK31:
        return _gk_eval[dtype](
            fn_,
            materialize[gk31_nodes](),
            materialize[gk31_kronrod_weights](),
            materialize[gk31_gauss_weights](),
            a,
            b,
        )
    elif rule == QAG_GK41:
        return _gk_eval[dtype](
            fn_,
            materialize[gk41_nodes](),
            materialize[gk41_kronrod_weights](),
            materialize[gk41_gauss_weights](),
            a,
            b,
        )
    elif rule == QAG_GK51:
        return _gk_eval[dtype](
            fn_,
            materialize[gk51_nodes](),
            materialize[gk51_kronrod_weights](),
            materialize[gk51_gauss_weights](),
            a,
            b,
        )
    else:
        return _gk_eval[dtype](
            fn_,
            materialize[gk61_nodes](),
            materialize[gk61_kronrod_weights](),
            materialize[gk61_gauss_weights](),
            a,
            b,
        )


# ===----------------------------------------------------------------------=== #
# QNG: non-adaptive Gauss-Kronrod-Patterson cascade
# ===----------------------------------------------------------------------=== #


def _qng_impl[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
](
    fn_: F,
    a: Scalar[dtype],
    b: Scalar[dtype],
    epsabs: Scalar[dtype],
    epsrel: Scalar[dtype],
) raises -> IntegralResult[dtype] where dtype.is_floating_point():
    """Tries increasingly accurate fixed Gauss-Kronrod rules (21, 43, then
    87 points) over the whole interval, accepting the first whose estimated
    error meets the requested tolerance. Each rule's embedded lower-order
    estimate uses the previous rule. Count every call, including repeated
    evaluations at shared nodes.
    """

    var r1 = _gk_eval[dtype](
        fn_,
        materialize[gk21_nodes](),
        materialize[gk21_kronrod_weights](),
        materialize[gk21_gauss_weights](),
        a,
        b,
    )
    if not isfinite(r1.result) or not isfinite(r1.abserr):
        return IntegralResult[dtype](r1.result, r1.abserr, r1.nfev, 3)
    if r1.abserr <= _qag_tol(epsabs, epsrel, r1.result):
        return IntegralResult[dtype](
            integral=r1.result, abserr=r1.abserr, nfev=r1.nfev, ier=0
        )

    var r2 = _gk_eval[dtype](
        fn_,
        materialize[gk43_nodes](),
        materialize[gk43_kronrod_weights](),
        materialize[gk43_gauss21_weights](),
        a,
        b,
    )
    var nfev2 = r1.nfev + r2.nfev
    if not isfinite(r2.result) or not isfinite(r2.abserr):
        return IntegralResult[dtype](r2.result, r2.abserr, nfev2, 3)
    if r2.abserr <= _qag_tol(epsabs, epsrel, r2.result):
        return IntegralResult[dtype](
            integral=r2.result, abserr=r2.abserr, nfev=nfev2, ier=0
        )

    var r3 = _gk_eval[dtype](
        fn_,
        materialize[gk87_nodes](),
        materialize[gk87_kronrod_weights](),
        materialize[gk87_gauss43_weights](),
        a,
        b,
    )
    var nfev3 = nfev2 + r3.nfev
    var ier = 0 if r3.abserr <= _qag_tol(epsabs, epsrel, r3.result) else 7
    if not isfinite(r3.result) or not isfinite(r3.abserr):
        ier = 3
    return IntegralResult[dtype](
        integral=r3.result, abserr=r3.abserr, nfev=nfev3, ier=ier
    )


# ===----------------------------------------------------------------------=== #
# QAG / QAGS: globally-adaptive subdivision
# ===----------------------------------------------------------------------=== #


def _qag_impl[
    dtype: DType,
    qag_rule: Int,
    F: def(Scalar[dtype]) -> Scalar[dtype],
](
    fn_: F,
    a: Scalar[dtype],
    b: Scalar[dtype],
    epsabs: Scalar[dtype],
    epsrel: Scalar[dtype],
    limit: Int,
    extrapolate: Bool,
) raises -> IntegralResult[dtype] where dtype.is_floating_point():
    """Globally-adaptive quadrature: repeatedly bisects the subinterval with
    the largest error estimate, tracked via a max-error priority queue, until
    the total estimated error meets the requested tolerance or `limit`
    subintervals have been used. When `extrapolate` is set (`method="qags"`),
    Wynn's epsilon algorithm is additionally applied to the sequence of
    running integral estimates to accelerate convergence on integrands that
    are difficult for plain subdivision (e.g. those with a mild endpoint
    singularity).
    """
    var r0 = _qk_dispatch[dtype, qag_rule](fn_, a, b)
    var total_integral = r0.result
    var total_error = r0.abserr
    var nfev = r0.nfev

    var pq = QAGSPriorityQueue[dtype]()
    pq.push(
        QAGSInterval[dtype](
            Float64(a), Float64(b), Float64(r0.result), Float64(r0.abserr)
        )
    )

    var history = List[Scalar[dtype]]()
    if extrapolate:
        history.append(total_integral)

    var n_intervals = 1
    while (
        total_error > _qag_tol(epsabs, epsrel, total_integral)
        and isfinite(total_integral)
        and isfinite(total_error)
        and n_intervals < limit
    ):
        var worst = pq.pop()
        total_integral -= Scalar[dtype](worst.integral)
        total_error -= Scalar[dtype](worst.error)

        var mid = Scalar[dtype](worst.a * 0.5 + worst.b * 0.5)
        var r1 = _qk_dispatch[dtype, qag_rule](fn_, Scalar[dtype](worst.a), mid)
        var r2 = _qk_dispatch[dtype, qag_rule](fn_, mid, Scalar[dtype](worst.b))
        nfev += r1.nfev + r2.nfev

        total_integral += r1.result + r2.result
        total_error += r1.abserr + r2.abserr

        pq.push(
            QAGSInterval[dtype](
                worst.a,
                Float64(mid),
                Float64(r1.result),
                Float64(r1.abserr),
                worst.level + 1,
            )
        )
        pq.push(
            QAGSInterval[dtype](
                Float64(mid),
                worst.b,
                Float64(r2.result),
                Float64(r2.abserr),
                worst.level + 1,
            )
        )
        n_intervals += 1
        if extrapolate:
            history.append(total_integral)
            if len(history) >= 4:
                # Never subtract a local error from an extrapolated error.
                # Keep the queue's integral and error sums paired.
                var candidate = _wynn_epsilon[dtype](history)
                if (
                    abs(candidate[0] - total_integral) <= total_error
                    and candidate[1] < total_error
                    and candidate[1] <= _qag_tol(epsabs, epsrel, candidate[0])
                ):
                    return IntegralResult[dtype](
                        candidate[0], candidate[1], nfev, 0
                    )

    var ier = (
        0 if total_error <= _qag_tol(epsabs, epsrel, total_integral) else 1
    )
    if not isfinite(total_integral) or not isfinite(total_error):
        ier = 3
    return IntegralResult[dtype](total_integral, total_error, nfev, ier)


def _qag_tol[
    dtype: DType
](epsabs: Scalar[dtype], epsrel: Scalar[dtype], value: Scalar[dtype]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    var rel = epsrel * abs(value)
    return epsabs if epsabs > rel else rel


def _wynn_epsilon[
    dtype: DType
](seq: List[Scalar[dtype]]) -> Tuple[
    Scalar[dtype], Scalar[dtype]
] where dtype.is_floating_point():
    """Applies Wynn's epsilon algorithm (Wynn, 1956) to accelerate
    convergence of the partial-sum sequence `seq`, returning an
    (extrapolated_value, error_estimate) pair. A standard technique for
    accelerating slowly-converging sequences, independent of any particular
    quadrature package.
    """
    # Epsilon(-1) is zero and epsilon(0) holds the partial sums.
    # Only even columns are estimates. Bound work per subdivision.
    var n = min(len(seq), 12)
    var prev = List[Scalar[dtype]]()
    var curr = List[Scalar[dtype]]()
    for i in range(n):
        prev.append(0)
        curr.append(seq[len(seq) - n + i])

    var best = curr[n - 1]
    var error = largest_positive_dtype[dtype]
    var eps = Scalar[dtype](machine_epsilon[dtype]())
    for k in range(1, n - 1):
        var column = List[Scalar[dtype]](capacity=n - k)
        for i in range(n - k):
            var diff = curr[i + 1] - curr[i]
            if abs(diff) <= eps * max(abs(curr[i]), abs(curr[i + 1])):
                return (best, error)
            var value = prev[i + 1] + 1 / diff
            if not isfinite(value):
                return (best, error)
            column.append(value)
        if k % 2 == 0:
            var last = column[len(column) - 1]
            var change = abs(last - column[len(column) - 2])
            var estimate = max(change, 50 * eps * abs(last))
            if estimate < error:
                best = last
                error = estimate
        prev = curr^
        curr = column^
    return (best, error)


# ===----------------------------------------------------------------------=== #
# Public frontend
# ===----------------------------------------------------------------------=== #


def quad[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
    *,
    method: String = "qng",
    qag_rule: Int = QAG_GK21,
](
    integrand_func: F,
    a: Scalar[dtype],
    b: Scalar[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    atol: Scalar[dtype] = 1.49e-8,
    rtol: Scalar[dtype] = 1.49e-8,
    limit: Int = 50,
) raises -> IntegralResult[dtype] where dtype.is_floating_point():
    """Computes the definite integral of a scalar function over [a, b].

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `integrand_func`.
        method: Quadrature method name. Supports `"qng"`, `"qag"`, and `"qags"`.
        qag_rule: Gauss-Kronrod rule for adaptive methods. QNG uses its fixed cascade.

    Args:
        integrand_func: Integrand function with signature
            `def(x, args) -> Scalar[dtype]`.
        a: Lower integration limit.
        b: Upper integration limit.
        args: Optional arguments to pass to the integrand function.
        atol: Absolute error tolerance.
        rtol: Relative error tolerance.
        limit: Maximum number of subintervals for adaptive methods (`qag`, `qags`).

    Returns:
        IntegralResult[dtype] containing integral value, absolute error
        estimate, and status fields.

    Raises:
        ScijoError: If the limits or tolerances are invalid.

    NOTES:
        Method `"qng"` performs non-adaptive Gauss-Kronrod-Patterson quadrature.
        Method `"qag"` performs adaptive Gauss-Kronrod integration.
        Method `"qags"` performs adaptive integration with Wynn epsilon extrapolation.
    """

    def bound(x: Scalar[dtype]) {integrand_func, args} -> Scalar[dtype]:
        return integrand_func(x, args)

    return quad[dtype, method=method, qag_rule=qag_rule](
        bound, a, b, atol=atol, rtol=rtol, limit=limit
    )


def quad[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
    *,
    method: String = "qng",
    qag_rule: Int = QAG_GK21,
](
    integrand_func: F,
    a: Scalar[dtype],
    b: Scalar[dtype],
    *,
    atol: Scalar[dtype] = 1.49e-8,
    rtol: Scalar[dtype] = 1.49e-8,
    limit: Int = 50,
) raises -> IntegralResult[dtype] where dtype.is_floating_point():
    """Computes the definite integral of a scalar function over [a, b] (args-free overload).

    For integrands that do not need `args`: `integrand_func` takes only
    `x`, so extra parameters (if any) are captured directly from the
    enclosing scope instead of threaded through `args`. See the
    two-parameter overload `quad[dtype](integrand_func, ..., args=...)`
    for a function reused across call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `integrand_func`.
        method: Quadrature method name. Supports `"qng"`, `"qag"`, and `"qags"`.
        qag_rule: Gauss-Kronrod rule for adaptive methods. QNG uses its fixed cascade.

    Args:
        integrand_func: Integrand function with signature `def(x) -> Scalar[dtype]`.
        a: Lower integration limit.
        b: Upper integration limit.
        atol: Absolute error tolerance.
        rtol: Relative error tolerance.
        limit: Maximum number of subintervals for adaptive methods (`qag`, `qags`).

    Returns:
        IntegralResult[dtype] containing integral value, absolute error
        estimate, and status fields.

    Raises:
        ScijoError: If the limits or tolerances are invalid.
    """

    comptime assert (
        method == "qng" or method == "qag" or method == "qags"
    ), "Unsupported quad method"
    comptime assert (
        qag_rule >= QAG_GK15 and qag_rule <= QAG_GK61
    ), "Unsupported qag_rule"
    comptime assert (
        method != "qng" or qag_rule == QAG_GK21
    ), "QNG uses a fixed rule cascade"
    if limit <= 0:
        raise ScijoError.invalid_argument(
            "limit expected a positive subinterval budget, got "
            + String(limit),
            "quad",
        )
    if not isfinite(a) or not isfinite(b):
        raise ScijoError.domain(
            "bounds expected finite integration bounds, got " + String((a, b)),
            "quad",
        )
    if not isfinite(atol) or atol < 0:
        raise ScijoError.invalid_argument(
            "atol expected a finite nonnegative tolerance, got " + String(atol),
            "quad",
        )
    if not isfinite(rtol) or rtol < 0:
        raise ScijoError.invalid_argument(
            "rtol expected a finite nonnegative tolerance, got " + String(rtol),
            "quad",
        )

    if a == b:
        return IntegralResult[dtype](integral=0, abserr=0, nfev=0, ier=0)

    var sign: Scalar[dtype] = 1
    var lo = a
    var hi = b
    if lo > hi:
        var tmp = lo
        lo = hi
        hi = tmp
        sign = -1

    var result: IntegralResult[dtype]
    comptime if method == "qng":
        result = _qng_impl[dtype](integrand_func, lo, hi, atol, rtol)
    else:
        result = _qag_impl[dtype, qag_rule](
            integrand_func,
            lo,
            hi,
            atol,
            rtol,
            limit,
            extrapolate=method == "qags",
        )
    result.integral *= sign
    return result^
