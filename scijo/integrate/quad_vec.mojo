# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Vector-Valued Quadrature (`scijo.integrate.quad_vec`)
========================================================
`quad_vec`: adaptive Gauss-Kronrod integration of array-valued functions,
following the interface of `scipy.integrate.quad_vec`.

All components share one subdivision: each interval carries the Kronrod
estimate of the whole array and a scalar error, the chosen norm of the
Kronrod-minus-Gauss difference (floored by the QUADPACK roundoff bound
`50 eps |h| sum w_k |f|`). The interval with the largest error is bisected
until the summed error meets `max(epsabs, epsrel * norm(integral))`.

Infinite ranges are mapped onto `(0, 1]` with the QUADPACK transformations
(Piessens et al. 1983, section 2.2, routine QK15I):
`x = a + (1 - t)/t` for `[a, inf)`, `x = b - (1 - t)/t` for `(-inf, b]`,
and `x = (1 - t)/t` with `f(x) + f(-x)` for `(-inf, inf)`, each with the
Jacobian `1/t^2`. The Gauss-Kronrod nodes never touch `t = 0`.

References
----------
- Piessens, R.; de Doncker-Kapenga, E.; Ueberhuber, C. W.; Kahaner, D. K.
  (1983). "QUADPACK: A Subroutine Package for Automatic Integration."
  Springer Series in Computational Mathematics 1.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    isfinite,
    isinf,
    isnan,
    sqrt,
)
from std.utils import StaticTuple

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray
from numojo.routines.creation import zeros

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
    machine_epsilon,
)

comptime _KIND_FINITE: Int = 0
comptime _KIND_RIGHT_TAIL: Int = 1
comptime _KIND_LEFT_TAIL: Int = 2
comptime _KIND_BOTH_TAILS: Int = 3


struct QuadVecResult[dtype: DType = DType.float64](Copyable, Movable, Writable):
    """Result of adaptive vector-valued quadrature (`quad_vec`).

    Parameters:
        dtype: The floating-point data type.
    """

    var integral: NDArray[Self.dtype]
    """Integral estimate, with the same shape as `f(x)`."""
    var abserr: Scalar[Self.dtype]
    """Estimated error, in the chosen norm."""
    var success: Bool
    """Whether the requested tolerance was reached."""
    var status: Int
    """0 converged, 1 subinterval limit reached, 2 roundoff (interval too
    small to bisect), 3 non-finite integrand value."""
    var neval: Int
    """Number of integrand evaluations."""
    var message: String
    """Human-readable status message."""

    def __init__(
        out self,
        var integral: NDArray[Self.dtype],
        abserr: Scalar[Self.dtype],
        status: Int,
        neval: Int,
    ):
        """Assemble a result.

        Args:
            integral: Integral estimate.
            abserr: Estimated error.
            status: Status code.
            neval: Number of integrand evaluations.
        """
        self.integral = integral^
        self.abserr = abserr
        self.status = status
        self.success = status == 0
        self.neval = neval
        if status == 0:
            self.message = "Target precision reached."
        elif status == 1:
            self.message = "Maximum number of subintervals reached."
        elif status == 2:
            self.message = (
                "Roundoff error detected: an interval became too small to"
                " bisect."
            )
        else:
            self.message = "Non-finite integrand value encountered."

    def write_to[W: Writer](self, mut writer: W):
        """Writes a formatted report of the result.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the report to.
        """
        writer.write(
            "QuadVecResult(abserr=",
            self.abserr,
            ", success=",
            self.success,
            ", status=",
            self.status,
            ", neval=",
            self.neval,
            ", message=",
            self.message,
            ")",
        )


def _norm[
    dtype: DType
](values: List[Scalar[dtype]], use_max: Bool) -> Scalar[
    dtype
] where dtype.is_floating_point():
    """Max norm or overflow-safe Euclidean norm."""
    var big: Scalar[dtype] = 0
    for i in range(len(values)):
        big = max(big, abs(values[i]))
    if use_max or big == 0 or not isfinite(big):
        return big
    var acc: Scalar[dtype] = 0
    for i in range(len(values)):
        var r = values[i] / big
        acc += r * r
    return big * sqrt(acc)


struct _Interval[dtype: DType](Copyable, Movable):
    """One subinterval of the transformed range."""

    var lo: Scalar[Self.dtype]
    """Left end (in `x` for finite pieces, in `t` for tails)."""
    var hi: Scalar[Self.dtype]
    """Right end."""
    var kind: Int
    """One of the `_KIND_*` transformations."""
    var anchor: Scalar[Self.dtype]
    """Finite end of a tail piece."""
    var err: Scalar[Self.dtype]
    """Error estimate."""
    var value: List[Scalar[Self.dtype]]
    """Kronrod estimate, flattened row-major."""

    def __init__(
        out self,
        lo: Scalar[Self.dtype],
        hi: Scalar[Self.dtype],
        kind: Int,
        anchor: Scalar[Self.dtype],
    ):
        """Create an unevaluated interval.

        Args:
            lo: Left end.
            hi: Right end.
            kind: Transformation kind.
            anchor: Finite end of a tail piece.
        """
        self.lo = lo
        self.hi = hi
        self.kind = kind
        self.anchor = anchor
        self.err = 0
        self.value = List[Scalar[Self.dtype]]()


struct _VecIntegrand[dtype: DType](Movable):
    """Integrand bookkeeping: shape checks, evaluation count, and the
    infinite-range transformations."""

    var shape: List[Int]
    """Output shape fixed by the first evaluation."""
    var size: Int
    """Number of output entries."""
    var neval: Int
    """Evaluations so far."""
    var finite: Bool
    """False once a non-finite value was seen."""

    def __init__(out self):
        """Start with no evaluations."""
        self.shape = List[Int]()
        self.size = -1
        self.neval = 0
        self.finite = True

    def raw[
        F: def(Scalar[Self.dtype]) raises -> NDArray[Self.dtype]
    ](
        mut self,
        f: F,
        x: Scalar[Self.dtype],
        mut out: List[Scalar[Self.dtype]],
        weight: Scalar[Self.dtype],
    ) raises:
        """Add `weight * f(x)` into `out`, checking the shape.

        Parameters:
            F: Integrand type.

        Args:
            f: The integrand.
            x: Evaluation point.
            out: Accumulator of length `size`.
            weight: Multiplier.

        Raises:
            ScijoError: If `f` returns an empty array or changes shape.
        """
        var v = f(x)
        self.neval += 1
        if self.size < 0:
            if v.size == 0:
                raise ScijoError.shape(
                    "f expected a nonempty array result", "quad_vec"
                )
            for d in range(v.ndim):
                self.shape.append(v.shape[d])
            self.size = v.size
        else:
            var same = v.ndim == len(self.shape)
            if same:
                for d in range(v.ndim):
                    if v.shape[d] != self.shape[d]:
                        same = False
            if not same:
                raise ScijoError.shape(
                    (
                        "f returned an array whose shape differs from its first"
                        " evaluation"
                    ),
                    "quad_vec",
                )
        while len(out) < self.size:
            out.append(0)
        for k in range(self.size):
            var value = v.item(k)
            if not isfinite(value):
                self.finite = False
            out[k] += weight * value

    def transformed[
        F: def(Scalar[Self.dtype]) raises -> NDArray[Self.dtype]
    ](
        mut self,
        f: F,
        kind: Int,
        anchor: Scalar[Self.dtype],
        t: Scalar[Self.dtype],
        mut out: List[Scalar[Self.dtype]],
    ) raises:
        """Overwrite `out` with the transformed integrand at `t`.

        Parameters:
            F: Integrand type.

        Args:
            f: The integrand.
            kind: Transformation kind.
            anchor: Finite end of a tail piece.
            t: Point in the integration variable.
            out: Destination (length `size`, or empty before the first
                evaluation).
        """
        for k in range(len(out)):
            out[k] = 0
        if kind == _KIND_FINITE:
            self.raw(f, t, out, 1)
            return
        var u = (1 - t) / t
        var jac = 1 / (t * t)
        if kind == _KIND_RIGHT_TAIL:
            self.raw(f, anchor + u, out, jac)
        elif kind == _KIND_LEFT_TAIL:
            self.raw(f, anchor - u, out, jac)
        else:
            self.raw(f, u, out, jac)
            self.raw(f, -u, out, jac)


def _gk_vec[
    dtype: DType,
    F: def(Scalar[dtype]) raises -> NDArray[dtype],
](
    f: F,
    mut g: _VecIntegrand[dtype],
    mut iv: _Interval[dtype],
    nodes: List[Float64],
    kw: List[Float64],
    gw: List[Float64],
    use_max: Bool,
) raises where dtype.is_floating_point():
    """Apply the Gauss-Kronrod pair to `iv` (QUADPACK QK15/QK21 node
    layout: `nodes[0]` is the center; Gauss nodes alternate)."""
    var count = len(nodes)
    var center = iv.lo * 0.5 + iv.hi * 0.5
    var half = iv.hi * 0.5 - iv.lo * 0.5
    var buf = List[Scalar[dtype]]()
    g.transformed(f, iv.kind, iv.anchor, center, buf)
    var m = g.size
    var kron = List[Scalar[dtype]](length=m, fill=0)
    var gauss = List[Scalar[dtype]](length=m, fill=0)
    var kabs = List[Scalar[dtype]](length=m, fill=0)
    var center_is_gauss = count % 2 == 0
    for k in range(m):
        kron[k] = kw[0].cast[dtype]() * buf[k]
        kabs[k] = kw[0].cast[dtype]() * abs(buf[k])
        if center_is_gauss:
            gauss[k] = gw[0].cast[dtype]() * buf[k]
    for i in range(1, count):
        var x = half * nodes[i].cast[dtype]()
        var wk = kw[i].cast[dtype]()
        var is_gauss = i % 2 == count % 2
        for side in range(2):
            var point = center - x if side == 0 else center + x
            g.transformed(f, iv.kind, iv.anchor, point, buf)
            for k in range(m):
                kron[k] += wk * buf[k]
                kabs[k] += wk * abs(buf[k])
                if is_gauss:
                    gauss[k] += gw[i // 2].cast[dtype]() * buf[k]
    var diff = List[Scalar[dtype]](length=m, fill=0)
    var value = List[Scalar[dtype]](length=m, fill=0)
    var habs = abs(half)
    for k in range(m):
        value[k] = kron[k] * half
        diff[k] = (kron[k] - gauss[k]) * half
        kabs[k] = kabs[k] * habs
    var err = _norm(diff, use_max)
    var eps = machine_epsilon[dtype]().cast[dtype]()
    var round_err = 50 * eps * _norm(kabs, use_max)
    iv.err = max(err, round_err)
    iv.value = value^


def _heap_push[
    dtype: DType
](mut heap: List[Int], intervals: List[_Interval[dtype]], idx: Int):
    heap.append(idx)
    var pos = len(heap) - 1
    while pos > 0:
        var parent = (pos - 1) // 2
        if intervals[heap[parent]].err >= intervals[heap[pos]].err:
            break
        var tmp = heap[parent]
        heap[parent] = heap[pos]
        heap[pos] = tmp
        pos = parent


def _heap_pop[
    dtype: DType
](mut heap: List[Int], intervals: List[_Interval[dtype]]) -> Int:
    var top = heap[0]
    var last = heap.pop()
    if len(heap) > 0:
        heap[0] = last
        var pos = 0
        var size = len(heap)
        while True:
            var left = 2 * pos + 1
            var right = left + 1
            var best = pos
            if (
                left < size
                and intervals[heap[left]].err > intervals[heap[best]].err
            ):
                best = left
            if (
                right < size
                and intervals[heap[right]].err > intervals[heap[best]].err
            ):
                best = right
            if best == pos:
                break
            var tmp = heap[best]
            heap[best] = heap[pos]
            heap[pos] = tmp
            pos = best
    return top


def quad_vec[
    dtype: DType,
    F: def(Scalar[dtype]) raises -> NDArray[dtype],
](
    f: F,
    a: Scalar[dtype],
    b: Scalar[dtype],
    *,
    epsabs: Scalar[dtype] = 1e-200,
    epsrel: Scalar[dtype] = 1e-8,
    norm: String = "2",
    limit: Int = 10000,
    quadrature: String = "gk21",
    points: Optional[List[Scalar[dtype]]] = None,
) raises -> QuadVecResult[dtype] where dtype.is_floating_point():
    """Adaptive integration of an array-valued function over `[a, b]`.

    All components of `f(x)` share one adaptive subdivision. Each step
    bisects the subinterval with the largest estimated error until the
    total error is at most `max(epsabs, epsrel * norm(integral))`.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.

    Args:
        f: Integrand returning a nonempty array of fixed shape.
        a: Lower bound (may be `-inf`).
        b: Upper bound (may be `inf`). `b < a` negates the result.
        epsabs: Absolute tolerance.
        epsrel: Relative tolerance.
        norm: Error norm: `"2"` (Euclidean/Frobenius) or `"max"`.
        limit: Maximum number of subintervals.
        quadrature: Rule: `"gk21"` (21-point Kronrod, default) or `"gk15"`.
        points: Breakpoints; those strictly inside the range seed the
            initial subdivision.

    Returns:
        QuadVecResult[dtype] whose `integral` has the shape of `f(x)`.

    Raises:
        ScijoError: If `norm`, `quadrature`, the tolerances, `limit`, or
            the bounds are invalid, or if `f` changes its output shape.
            Exceptions raised by `f` propagate to the caller.

    Examples:
        ```mojo
        from scijo.integrate import quad_vec
        from scijo.prelude import *
        import numojo as nm

        def g(x: Float64) raises -> nm.NDArray[f64]:
            var out = nm.zeros[f64](nm.Shape(2))
            out.store(0, val=x)
            out.store(1, val=x * x)
            return out^

        var res = quad_vec[f64](g, 0.0, 1.0)
        ```
    """
    var use_max: Bool
    if norm == "2":
        use_max = False
    elif norm == "max":
        use_max = True
    else:
        raise ScijoError.invalid_argument(
            "norm expected '2' or 'max', got '" + norm + "'", "quad_vec"
        )
    var nodes: List[Float64]
    var kw: List[Float64]
    var gw: List[Float64]
    if quadrature == "gk21":
        nodes = _to_list(materialize[gk21_nodes]())
        kw = _to_list(materialize[gk21_kronrod_weights]())
        gw = _to_list(materialize[gk21_gauss_weights]())
    elif quadrature == "gk15":
        nodes = _to_list(materialize[gk15_nodes]())
        kw = _to_list(materialize[gk15_kronrod_weights]())
        gw = _to_list(materialize[gk15_gauss_weights]())
    else:
        raise ScijoError.invalid_argument(
            "quadrature expected 'gk21' or 'gk15', got '" + quadrature + "'",
            "quad_vec",
        )
    if not isfinite(epsabs) or epsabs < 0:
        raise ScijoError.invalid_argument(
            "epsabs expected a finite nonnegative tolerance, got "
            + String(epsabs),
            "quad_vec",
        )
    if not isfinite(epsrel) or epsrel < 0:
        raise ScijoError.invalid_argument(
            "epsrel expected a finite nonnegative tolerance, got "
            + String(epsrel),
            "quad_vec",
        )
    if limit < 1:
        raise ScijoError.invalid_argument(
            "limit expected a positive subinterval count, got " + String(limit),
            "quad_vec",
        )
    if isnan(a) or isnan(b):
        raise ScijoError.domain("a, b must not be NaN", "quad_vec")

    var g = _VecIntegrand[dtype]()
    if a == b:
        var probe = a if isfinite(a) else Scalar[dtype](0)
        var first = f(probe)
        if first.size == 0:
            raise ScijoError.shape(
                "f expected a nonempty array result", "quad_vec"
            )
        return QuadVecResult[dtype](zeros[dtype](first.shape), 0, 0, 1)

    var lo = min(a, b)
    var hi = max(a, b)
    var sign: Scalar[dtype] = 1 if b > a else -1
    var cuts = List[Scalar[dtype]]()
    if points:
        for p in points.value():
            if isfinite(p) and p > lo and p < hi:
                cuts.append(p)
    # Insertion sort, then drop duplicates.
    for i in range(1, len(cuts)):
        var key = cuts[i]
        var j = i - 1
        while j >= 0 and cuts[j] > key:
            cuts[j + 1] = cuts[j]
            j -= 1
        cuts[j + 1] = key
    var breaks = List[Scalar[dtype]]()
    for p in cuts:
        if len(breaks) == 0 or breaks[len(breaks) - 1] != p:
            breaks.append(p)

    var intervals = List[_Interval[dtype]]()
    var left_inf = isinf(lo)
    var right_inf = isinf(hi)
    if left_inf and right_inf and len(breaks) == 0:
        intervals.append(_Interval[dtype](0, 1, _KIND_BOTH_TAILS, 0))
    else:
        var edges = List[Scalar[dtype]]()
        if not left_inf:
            edges.append(lo)
        for p in breaks:
            edges.append(p)
        if not right_inf:
            edges.append(hi)
        if left_inf:
            intervals.append(_Interval[dtype](0, 1, _KIND_LEFT_TAIL, edges[0]))
        for i in range(len(edges) - 1):
            intervals.append(
                _Interval[dtype](edges[i], edges[i + 1], _KIND_FINITE, 0)
            )
        if right_inf:
            intervals.append(
                _Interval[dtype](0, 1, _KIND_RIGHT_TAIL, edges[len(edges) - 1])
            )

    var heap = List[Int]()
    for i in range(len(intervals)):
        _gk_vec(f, g, intervals[i], nodes, kw, gw, use_max)
        _heap_push(heap, intervals, i)
    var m = g.size
    # Running sums, updated per bisection as in QUADPACK QAGE
    # (`errsum = errsum + erro12 - errmax`); re-summed exactly at the end.
    var total = List[Scalar[dtype]](length=m, fill=0)
    var total_err: Scalar[dtype] = 0
    for i in range(len(intervals)):
        total_err += intervals[i].err
        for k in range(m):
            total[k] += intervals[i].value[k]
    var status = 0
    if not g.finite:
        status = 3

    while status == 0:
        if total_err <= max(epsabs, epsrel * _norm(total, use_max)):
            break
        if len(intervals) >= limit:
            status = 1
            break
        var worst = _heap_pop(heap, intervals)
        var left = intervals[worst].lo
        var right = intervals[worst].hi
        var mid = left * 0.5 + right * 0.5
        if mid <= left or mid >= right:
            _heap_push(heap, intervals, worst)
            status = 2
            break
        var kind = intervals[worst].kind
        var anchor = intervals[worst].anchor
        total_err -= intervals[worst].err
        for k in range(m):
            total[k] -= intervals[worst].value[k]
        var second = _Interval[dtype](mid, right, kind, anchor)
        intervals[worst] = _Interval[dtype](left, mid, kind, anchor)
        _gk_vec(f, g, intervals[worst], nodes, kw, gw, use_max)
        _gk_vec(f, g, second, nodes, kw, gw, use_max)
        total_err += intervals[worst].err + second.err
        for k in range(m):
            total[k] += intervals[worst].value[k] + second.value[k]
        intervals.append(second^)
        _heap_push(heap, intervals, worst)
        _heap_push(heap, intervals, len(intervals) - 1)
        if not g.finite:
            status = 3

    var integral = zeros[dtype](g.shape.copy())
    total_err = 0
    for i in range(len(intervals)):
        total_err += intervals[i].err
        for k in range(m):
            integral.unsafe_store(
                k, integral.unsafe_load(k) + sign * intervals[i].value[k]
            )
    return QuadVecResult[dtype](integral^, total_err, status, g.neval)


def quad_vec[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
](
    f: F,
    a: Scalar[dtype],
    b: Scalar[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    epsabs: Scalar[dtype] = 1e-200,
    epsrel: Scalar[dtype] = 1e-8,
    norm: String = "2",
    limit: Int = 10000,
    quadrature: String = "gk21",
    points: Optional[List[Scalar[dtype]]] = None,
) raises -> QuadVecResult[dtype] where dtype.is_floating_point():
    """Adaptive integration of an array-valued function that takes `args`.

    Identical to the args-free overload except that `args` is forwarded to
    every call of `f`.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.

    Args:
        f: Integrand `def(x, args) -> NDArray[dtype]`.
        a: Lower bound (may be `-inf`).
        b: Upper bound (may be `inf`).
        args: Optional arguments forwarded to `f`.
        epsabs: Absolute tolerance.
        epsrel: Relative tolerance.
        norm: Error norm: `"2"` or `"max"`.
        limit: Maximum number of subintervals.
        quadrature: Rule: `"gk21"` or `"gk15"`.
        points: Breakpoints strictly inside the range.

    Returns:
        QuadVecResult[dtype] whose `integral` has the shape of `f(x)`.

    Raises:
        ScijoError: On invalid arguments or an output-shape change.
    """

    def bound(x: Scalar[dtype]) raises {f, args} -> NDArray[dtype]:
        return f(x, args)

    return quad_vec[dtype](
        bound,
        a,
        b,
        epsabs=epsabs,
        epsrel=epsrel,
        norm=norm,
        limit=limit,
        quadrature=quadrature,
        points=points,
    )


def _to_list[size: Int](values: StaticTuple[Float64, size]) -> List[Float64]:
    var out = List[Float64](capacity=size)
    for i in range(size):
        out.append(values[i])
    return out^
