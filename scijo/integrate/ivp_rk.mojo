# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Explicit Runge-Kutta Solvers (`scijo.integrate.ivp_rk`)
==========================================================
One adaptive driver for the three embedded explicit Runge-Kutta pairs used by
`solve_ivp`: `RK23` (Bogacki-Shampine 3(2)), `RK45` (Dormand-Prince 5(4))
and `DOP853` (Hairer's 8(5,3) pair). All three are FSAL: the derivative at
the accepted point is the first stage of the next step.

Step-size control follows HNW I, section II.4: the scaled RMS error norm
`err` is accepted when `err <= 1`, and the next step is multiplied by
`SAFETY * err^(-1/(q+1))` clamped to `[MIN_FACTOR, MAX_FACTOR]`, with no
growth right after a rejection (the rule SciPy's `rk.py` applies).

References
----------
- Bogacki, P.; Shampine, L. F. (1989). Appl. Math. Lett. 2(4), 321-325.
- Dormand, J. R.; Prince, P. J. (1980). J. Comput. Appl. Math. 6(1), 19-26.
- Shampine, L. F. (1986). Math. Comp. 46(173), 135-150.
- Hairer, E.; Norsett, S. P.; Wanner, G. (1993). "Solving Ordinary
  Differential Equations I", 2nd ed., sections II.4-II.6 and DOP853.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    isfinite,
    nextafter,
    pow,
    sqrt,
)
from std.utils import StaticTuple
from std.utils.numerics import inf

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import empty

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.integrate.ode_utility import (
    _DenseSegment,
    _IvpSetup,
    _OdeRecorder,
    _prepare_rhs,
    _select_initial_step,
    DOP853_A,
    DOP853_B,
    DOP853_C,
    DOP853_D,
    DOP853_DENSE_BASIS,
    DOP853_E3,
    DOP853_E5,
    DOP853_ERROR_EXPONENT,
    DOP853_N_STAGES,
    ODE_MAX_FACTOR,
    ODE_MIN_FACTOR,
    ODE_SAFETY,
    OdeResult,
    RK23_A,
    RK23_B,
    RK23_C,
    RK23_E,
    RK23_ERROR_EXPONENT,
    RK23_P,
    RK45_A,
    RK45_B,
    RK45_C,
    RK45_E,
    RK45_ERROR_EXPONENT,
    RK45_P,
)

comptime RK_KIND_RK23: Int = 0
comptime RK_KIND_RK45: Int = 1
comptime RK_KIND_DOP853: Int = 2


def _to_list[size: Int](values: StaticTuple[Float64, size]) -> List[Float64]:
    var out = List[Float64](capacity=size)
    for i in range(size):
        out.append(values[i])
    return out^


struct _RKTables(Movable):
    """Runtime copies of one method's Butcher tableau and dense output."""

    var stages: Int
    """Stages per step before the FSAL evaluation."""
    var width: Int
    """Row length of `a`."""
    var c: List[Float64]
    """Nodes."""
    var a: List[Float64]
    """Stage matrix, row-major `(rows, width)`."""
    var b: List[Float64]
    """Propagated-solution weights (`stages` entries)."""
    var e: List[Float64]
    """Error weights over `stages + 1` derivatives (RK23/RK45; DOP853's
    5th-order estimate)."""
    var e3: List[Float64]
    """DOP853 3rd-order error weights (empty otherwise)."""
    var p: List[Float64]
    """RK23/RK45 dense output, row-major `(stages + 1, p_cols)`."""
    var p_cols: Int
    """Number of dense-output powers."""
    var d: List[Float64]
    """DOP853 dense-output weights, row-major `(4, 16)`."""
    var basis: List[Float64]
    """DOP853 dense-output basis, row-major `(7, 7)`."""
    var exponent: Float64
    """Controller exponent `-1 / (q + 1)`."""
    var order: Int
    """Error-estimator order `q`, for the initial step."""
    var name: String
    """Canonical method name."""

    def __init__(out self, kind: Int):
        """Load the tables for `kind`.

        Args:
            kind: One of the `RK_KIND_*` values.
        """
        if kind == RK_KIND_RK23:
            self.stages = 3
            self.width = 3
            self.c = _to_list(materialize[RK23_C]())
            self.a = _to_list(materialize[RK23_A]())
            self.b = _to_list(materialize[RK23_B]())
            self.e = _to_list(materialize[RK23_E]())
            self.e3 = List[Float64]()
            self.p = _to_list(materialize[RK23_P]())
            self.p_cols = 3
            self.d = List[Float64]()
            self.basis = List[Float64]()
            self.exponent = RK23_ERROR_EXPONENT
            self.order = 2
            self.name = "RK23"
        elif kind == RK_KIND_RK45:
            self.stages = 6
            self.width = 6
            self.c = _to_list(materialize[RK45_C]())
            self.a = _to_list(materialize[RK45_A]())
            self.b = _to_list(materialize[RK45_B]())
            self.e = _to_list(materialize[RK45_E]())
            self.e3 = List[Float64]()
            self.p = _to_list(materialize[RK45_P]())
            self.p_cols = 4
            self.d = List[Float64]()
            self.basis = List[Float64]()
            self.exponent = RK45_ERROR_EXPONENT
            self.order = 4
            self.name = "RK45"
        else:
            self.stages = DOP853_N_STAGES
            self.width = 16
            self.c = _to_list(materialize[DOP853_C]())
            self.a = _to_list(materialize[DOP853_A]())
            self.b = _to_list(materialize[DOP853_B]())
            self.e = _to_list(materialize[DOP853_E5]())
            self.e3 = _to_list(materialize[DOP853_E3]())
            self.p = List[Float64]()
            self.p_cols = 7
            self.d = _to_list(materialize[DOP853_D]())
            self.basis = _to_list(materialize[DOP853_DENSE_BASIS]())
            self.exponent = DOP853_ERROR_EXPONENT
            self.order = 7
            self.name = "DOP853"


def _stage_state[
    dtype: DType
](
    y: NDArray[dtype],
    k: List[NDArray[dtype]],
    tables: _RKTables,
    row: Int,
    h: Scalar[dtype],
) raises -> Optional[NDArray[dtype]] where dtype.is_floating_point():
    """`y + h sum_j a[row, j] K_j`, or None if an entry is not finite."""
    var n = len(y)
    var out = empty[dtype](Shape(n))
    for i in range(n):
        var acc: Scalar[dtype] = 0
        for j in range(row):
            var a = tables.a[row * tables.width + j]
            if a != 0:
                acc += a.cast[dtype]() * k[j].load(i)
        var value = y.load(i) + h * acc
        if not isfinite(value):
            return None
        out.unsafe_store(i, value)
    return out^


def _rk_dense_segment[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
](
    rhs_func: F,
    t: Scalar[dtype],
    y: NDArray[dtype],
    y_new: NDArray[dtype],
    mut k: List[NDArray[dtype]],
    tables: _RKTables,
    h: Scalar[dtype],
    mut nfev: Int,
) raises -> Optional[_DenseSegment[dtype]] where dtype.is_floating_point():
    """Build the step's dense-output polynomial in monomial form.

    RK23/RK45: `Q = h K^T P`. DOP853: three extra stages (14-16) feed the
    7th-order continuous extension of HNW's DOP853, whose nested basis is
    expanded with `DOP853_DENSE_BASIS`. Returns None if an extra stage is
    not finite.
    """
    var n = len(y)
    var cols = tables.p_cols
    var coeffs = empty[dtype](Shape(n, cols))
    if len(tables.d) == 0:
        var rows = tables.stages + 1
        for i in range(n):
            for p in range(cols):
                var acc: Scalar[dtype] = 0
                for s in range(rows):
                    var w = tables.p[s * cols + p]
                    if w != 0:
                        acc += w.cast[dtype]() * k[s].load(i)
                coeffs.unsafe_store(i * cols + p, h * acc)
    else:
        var first_extra = tables.stages + 1
        for s in range(first_extra, 16):
            var ys = _stage_state(y, k, tables, s, h)
            if not ys:
                return None
            var ks = rhs_func(t + tables.c[s].cast[dtype]() * h, ys.value())
            nfev += 1
            if not _prepare_rhs(ks, n):
                return None
            k.append(ks^)
        var last = tables.stages
        var fk = List[Scalar[dtype]](length=7, fill=0)
        for i in range(n):
            var delta = y_new.load(i) - y.load(i)
            fk[0] = delta
            fk[1] = h * k[0].load(i) - delta
            fk[2] = 2 * delta - h * (k[last].load(i) + k[0].load(i))
            for r in range(4):
                var acc: Scalar[dtype] = 0
                for s in range(16):
                    var w = tables.d[r * 16 + s]
                    if w != 0:
                        acc += w.cast[dtype]() * k[s].load(i)
                fk[3 + r] = h * acc
            for p in range(cols):
                var acc: Scalar[dtype] = 0
                for q in range(7):
                    var w = tables.basis[q * 7 + p]
                    if w != 0:
                        acc += w.cast[dtype]() * fk[q]
                coeffs.unsafe_store(i * cols + p, acc)
    return _DenseSegment[dtype](t, t + h, y.copy(), coeffs^)


def _min_step[
    dtype: DType
](t: Scalar[dtype], direction: Scalar[dtype]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    """Ten units in the last place of `t` toward the integration direction
    (the floor SciPy's `_ivp` solvers apply)."""
    var toward = inf[dtype]() if direction > 0 else -inf[dtype]()
    return 10 * abs(nextafter(t, toward) - t)


def _rk_impl[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    kind: Int,
](
    rhs_func: F,
    var setup: _IvpSetup[dtype],
    dense_output: Bool,
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    max_step: Scalar[dtype],
    first_step: Optional[Scalar[dtype]],
    maxiter: Int,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Integrate with an explicit embedded Runge-Kutta pair."""
    var tables = _RKTables(kind)
    var recorder = _OdeRecorder[dtype](setup, dense_output)
    var t = setup.t0
    var tf = setup.tf
    var direction = setup.direction
    var y = setup.y.copy()
    var n = len(y)
    if t == tf:
        return recorder.finish(0, 0, 0, 0, 0, tables.name)

    var f = rhs_func(t, y)
    var nfev = 1
    if not _prepare_rhs(f, n):
        return recorder.finish(nfev, 0, 0, 0, -3, tables.name)

    var h_abs: Scalar[dtype]
    if first_step:
        h_abs = first_step.value()
    else:
        var initial = _select_initial_step[dtype](
            rhs_func,
            t,
            y,
            f,
            direction,
            tables.order,
            atol,
            rtol,
            min(abs(tf - t), max_step),
            nfev,
        )
        if not initial:
            return recorder.finish(nfev, 0, 0, 0, -3, tables.name)
        h_abs = abs(initial.value())

    var safety = ODE_SAFETY.cast[dtype]()
    var min_factor = ODE_MIN_FACTOR.cast[dtype]()
    var max_factor = ODE_MAX_FACTOR.cast[dtype]()
    var exponent = tables.exponent.cast[dtype]()
    var is_dop = kind == RK_KIND_DOP853
    var nsteps = 0
    var status = 0
    var rejected = False
    while (t - tf) * direction < 0:
        if nsteps >= maxiter:
            status = -2
            break
        var min_step = _min_step(t, direction)
        h_abs = min(h_abs, max_step)
        if h_abs < min_step:
            if rejected:
                status = -1
                break
            h_abs = min_step
        var h = direction * h_abs
        if (t + h - tf) * direction > 0:
            h = tf - t
        if t + h == t:
            status = -1
            break

        nsteps += 1
        var k = List[NDArray[dtype]]()
        k.append(f.copy())
        var failed = False
        for s in range(1, tables.stages):
            var ys = _stage_state(y, k, tables, s, h)
            if not ys:
                failed = True
                break
            var ks = rhs_func(t + tables.c[s].cast[dtype]() * h, ys.value())
            nfev += 1
            if not _prepare_rhs(ks, n):
                failed = True
                break
            k.append(ks^)
        if failed:
            status = -3
            break

        var y_new = empty[dtype](Shape(n))
        for i in range(n):
            var acc: Scalar[dtype] = 0
            for j in range(tables.stages):
                var w = tables.b[j]
                if w != 0:
                    acc += w.cast[dtype]() * k[j].load(i)
            var value = y.load(i) + h * acc
            if not isfinite(value):
                failed = True
                break
            y_new.unsafe_store(i, value)
        if failed:
            status = -3
            break
        var f_new = rhs_func(t + h, y_new)
        nfev += 1
        if not _prepare_rhs(f_new, n):
            status = -3
            break
        k.append(f_new.copy())

        # Scaled error norm; a zero scale with a nonzero error rejects.
        var sq5: Scalar[dtype] = 0
        var sq3: Scalar[dtype] = 0
        var force_reject = False
        for i in range(n):
            var e5: Scalar[dtype] = 0
            var e3: Scalar[dtype] = 0
            for j in range(tables.stages + 1):
                var w = tables.e[j]
                if w != 0:
                    e5 += w.cast[dtype]() * k[j].load(i)
                if is_dop:
                    var w3 = tables.e3[j]
                    if w3 != 0:
                        e3 += w3.cast[dtype]() * k[j].load(i)
            if not is_dop:
                e5 = h * e5
            if not isfinite(e5) or not isfinite(e3):
                failed = True
                break
            var yi = abs(y.load(i))
            var yni = abs(y_new.load(i))
            var scale = atol + rtol * max(yi, yni)
            if scale == 0:
                if e5 != 0 or e3 != 0:
                    force_reject = True
                continue
            var r5 = e5 / scale
            var r3 = e3 / scale
            sq5 += r5 * r5
            sq3 += r3 * r3
        if failed:
            status = -3
            break
        var err: Scalar[dtype]
        if force_reject:
            err = inf[dtype]()
        elif is_dop:
            var denom = sq5 + 0.01 * sq3
            if denom == 0:
                err = 0
            else:
                err = abs(h) * sq5 / sqrt(denom * Scalar[dtype](n))
        else:
            err = sqrt(sq5 / Scalar[dtype](n))

        if err <= 1:
            var factor: Scalar[dtype]
            if err == 0:
                factor = max_factor
            else:
                factor = min(max_factor, safety * pow(err, exponent))
            if rejected:
                factor = min(Scalar[dtype](1), factor)
            var t_new = t + h
            var segment: Optional[_DenseSegment[dtype]] = None
            if recorder.wants_segment(t_new):
                segment = _rk_dense_segment[dtype](
                    rhs_func, t, y, y_new, k, tables, h, nfev
                )
                if not segment:
                    status = -3
                    break
            recorder.record(t_new, y_new, segment^)
            h_abs = abs(h) * factor
            t = t_new
            y = y_new^
            f = f_new^
            rejected = False
        else:
            var factor: Scalar[dtype]
            if isfinite(err):
                factor = max(min_factor, safety * pow(err, exponent))
            else:
                factor = min_factor
            h_abs = abs(h) * factor
            rejected = True

    return recorder.finish(nfev, 0, 0, nsteps, status, tables.name)
