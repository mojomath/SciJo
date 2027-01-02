# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Initial Value Problems (`scijo.integrate.ivp`)
=================================================
`solve_ivp`: adaptive-step numerical integration of `dy/dt = f(t, y)`.

Currently implements `method="RK45"` or `method="rk45"` (Dormand-Prince
5(4), the same pair
SciPy's own `RK45` class uses) for non-stiff systems; other methods
(RK23, DOP853, Radau, BDF, LSODA), event functions, and a standalone
queryable dense-output object are not yet implemented.

References
----------
- Dormand, J. R.; Prince, P. J. (1980). "A family of embedded Runge-Kutta
  formulae." Journal of Computational and Applied Mathematics, 6(1), 19-26.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.sys import size_of
from std.math import (
    isfinite,
    pow,
    sqrt,
)

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import empty

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.integrate.ode_utility import (
    get_ode_error_message,
    _hermite_interp_into,
    OdeResult,
    RK45_A21,
    RK45_A31,
    RK45_A32,
    RK45_A41,
    RK45_A42,
    RK45_A43,
    RK45_A51,
    RK45_A52,
    RK45_A53,
    RK45_A54,
    RK45_A61,
    RK45_A62,
    RK45_A63,
    RK45_A64,
    RK45_A65,
    RK45_B1,
    RK45_B2,
    RK45_B3,
    RK45_B4,
    RK45_B5,
    RK45_B6,
    RK45_C2,
    RK45_C3,
    RK45_C4,
    RK45_C5,
    RK45_E1,
    RK45_E2,
    RK45_E3,
    RK45_E4,
    RK45_E5,
    RK45_E6,
    RK45_E7,
    RK45_ERROR_EXPONENT,
    RK45_MAX_FACTOR,
    RK45_MIN_FACTOR,
    RK45_SAFETY,
)
from scijo.integrate.utility import largest_positive_dtype

# ===----------------------------------------------------------------------=== #
# Public API
# ===----------------------------------------------------------------------=== #


def solve_ivp[
    dtype: DType,
    F: def(
        Scalar[dtype], NDArray[dtype], Optional[List[Scalar[dtype]]]
    ) raises -> NDArray[dtype],
    *,
    method: String = "RK45",
](
    rhs_func: F,
    t_span: Tuple[Scalar[dtype], Scalar[dtype]],
    y0: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    t_eval: Optional[NDArray[dtype]] = None,
    atol: Scalar[dtype] = 1e-6,
    rtol: Scalar[dtype] = 1e-3,
    max_step: Scalar[dtype] = largest_positive_dtype[dtype],
    first_step: Optional[Scalar[dtype]] = None,
    maxiter: Int = 10000,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Solves the initial value problem `dy/dt = f(t, y)`, `y(t_span[0]) = y0`.

    With `method="RK45"` or `method="rk45"`, the
    solution is advanced with the 7-stage Dormand-Prince pair: a 5th-order
    solution propagated each step, checked against an embedded 4th-order
    estimate to adapt the step size (shrinking and retrying a step whose
    estimated local error exceeds `atol`/`rtol`, growing the step otherwise).
    FSAL (first-same-as-last) means the last of the 7 stage derivatives
    computed for an accepted step is exactly the derivative needed to start
    the next one, so it costs one fewer `rhs_func` call than a naive 7-stage
    implementation.

    If `t_eval` is given, the returned trajectory holds only those times
    (interpolated within whichever accepted step contains each one, via a
    cheap cubic Hermite polynomial - see `scijo.integrate.ode_utility.hermite_interp`)
    instead of the solver's own adaptive step points.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `rhs_func`.
        method: Integration method. Accepts `"RK45"` and `"rk45"`.

    Args:
        rhs_func: The right-hand side, with signature `def(t, y, args) -> NDArray[dtype]`.
        t_span: The integration interval `(t0, tf)`. `tf` may be less than
            `t0` to integrate backward in time.
        y0: Initial state, of shape `(n,)`.
        args: Optional arguments forwarded to `rhs_func`.
        t_eval: Times at which to report the solution, instead of the
            solver's own step points. Must lie within `t_span` and be
            strictly sorted in the direction of integration.
        atol: Absolute error tolerance (elementwise).
        rtol: Relative error tolerance (elementwise).
        max_step: Maximum step size allowed.
        first_step: Initial step size. If not given, it is estimated
            automatically from `rhs_func`'s behavior at `t_span[0]`.
        maxiter: Maximum number of steps (accepted and rejected) before
            giving up.

    Returns:
        OdeResult[dtype] with the solution trajectory and diagnostics.
        On numerical failure, only accepted points or requested times
        reached before failure are included. Status -1 indicates step
        underflow, -2 an exhausted attempt budget, and -3 a non-finite
        evaluation.

    Raises:
        ScijoError: If the inputs or right-hand-side shape are invalid.
            Exceptions raised by the callback propagate to the caller.

    Examples:
        ```mojo
        from scijo.integrate import solve_ivp
        from scijo.prelude import *
        import numojo as nm

        def decay[dtype: DType](t: Scalar[dtype], y: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> nm.NDArray[dtype]:
            return y * (-1.0)

        var y0 = nm.fromstring[f64]("[1.0]")
        var result = solve_ivp[f64](decay[f64], (0.0, 1.0), y0)
        ```
    """

    def bound(
        t: Scalar[dtype], y: NDArray[dtype]
    ) raises {rhs_func, args} -> NDArray[dtype]:
        return rhs_func(t, y, args)

    return solve_ivp[dtype, method=method](
        bound,
        t_span,
        y0,
        t_eval=t_eval,
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        first_step=first_step,
        maxiter=maxiter,
    )


def solve_ivp[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    *,
    method: String = "RK45",
](
    rhs_func: F,
    t_span: Tuple[Scalar[dtype], Scalar[dtype]],
    y0: NDArray[dtype],
    *,
    t_eval: Optional[NDArray[dtype]] = None,
    atol: Scalar[dtype] = 1e-6,
    rtol: Scalar[dtype] = 1e-3,
    max_step: Scalar[dtype] = largest_positive_dtype[dtype],
    first_step: Optional[Scalar[dtype]] = None,
    maxiter: Int = 10000,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Solves an initial value problem (args-free overload).

    For right-hand sides that do not need `args`: `rhs_func` takes only
    `t` and `y`, so extra parameters (if any) are captured directly from
    the enclosing scope instead of threaded through `args`. See the
    `args`-taking overload `solve_ivp[dtype](rhs_func, ..., args=...)` for
    a right-hand side reused across call sites with different `args`.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `rhs_func`.
        method: Integration method. Accepts `"RK45"` and `"rk45"`.

    Args:
        rhs_func: The right-hand side, with signature `def(t, y) -> NDArray[dtype]`.
        t_span: The integration interval `(t0, tf)`.
        y0: Initial state, of shape `(n,)`.
        t_eval: Times at which to report the solution.
        atol: Absolute error tolerance (elementwise).
        rtol: Relative error tolerance (elementwise).
        max_step: Maximum step size allowed.
        first_step: Initial step size, auto-estimated if not given.
        maxiter: Maximum number of steps before giving up.

    Returns:
        OdeResult[dtype] with the solution trajectory and diagnostics.
        On numerical failure, only accepted points or requested times
        reached before failure are included. Status -1 indicates step
        underflow, -2 an exhausted attempt budget, and -3 a non-finite
        evaluation.

    Raises:
        ScijoError: If the inputs or right-hand-side shape are invalid.
            Exceptions raised by the callback propagate to the caller.
    """
    comptime assert (
        method == "RK45" or method == "rk45"
    ), "Unsupported solve_ivp method. Choose RK45."

    return _rk45_impl[dtype](
        rhs_func,
        t_span,
        y0,
        t_eval,
        atol,
        rtol,
        max_step,
        first_step,
        maxiter,
    )


# ===----------------------------------------------------------------------=== #
# RK45 implementation
# ===----------------------------------------------------------------------=== #


def _all_finite[
    dtype: DType
](values: NDArray[dtype]) raises -> Bool where dtype.is_floating_point():
    for i in range(len(values)):
        if not isfinite(values.load(i)):
            return False
    return True


def _prepare_rhs[
    dtype: DType
](
    mut values: NDArray[dtype], n: Int
) raises -> Bool where dtype.is_floating_point():
    if values.ndim != 1 or len(values) != n:
        raise ScijoError.shape(
            "rhs_func must return a vector of length " + String(n),
            "solve_ivp",
        )
    if not values.is_c_contiguous():
        values = values.contiguous()
    return _all_finite(values)


@fieldwise_init
struct _RK45StepResult[dtype: DType](Movable):
    """One finite trial, accepted or rejected by the error controller."""

    var accepted: Bool
    var y_new: NDArray[Self.dtype]
    var f_new: NDArray[Self.dtype]
    var h_next: Scalar[Self.dtype]


def _rk45_attempt_step[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
](
    rhs_func: F,
    t: Scalar[dtype],
    y: NDArray[dtype],
    k1: NDArray[dtype],
    h: Scalar[dtype],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    mut nfev: Int,
) raises -> Optional[_RK45StepResult[dtype]] where dtype.is_floating_point():
    """Evaluates a single candidate RK45 step and its error norm (no
    retrying). Returns None if a stage becomes non-finite."""
    var n = len(y)

    # Keep stage states independent because callback results may share their storage.
    var y2 = empty[dtype](Shape(n))
    for i in range(n):
        var value = y.load(i) + (h * Scalar[dtype](RK45_A21)) * k1.load(i)
        if not isfinite(value):
            return None
        y2.store(i, val=value)
    var k2 = rhs_func(t + Scalar[dtype](RK45_C2) * h, y2)
    nfev += 1
    if not _prepare_rhs(k2, n):
        return None

    var y3 = empty[dtype](Shape(n))
    for i in range(n):
        var value = y.load(i) + h * (
            Scalar[dtype](RK45_A31) * k1.load(i)
            + Scalar[dtype](RK45_A32) * k2.load(i)
        )
        if not isfinite(value):
            return None
        y3.store(i, val=value)
    var k3 = rhs_func(t + Scalar[dtype](RK45_C3) * h, y3)
    nfev += 1
    if not _prepare_rhs(k3, n):
        return None

    var y4 = empty[dtype](Shape(n))
    for i in range(n):
        var value = y.load(i) + h * (
            Scalar[dtype](RK45_A41) * k1.load(i)
            + Scalar[dtype](RK45_A42) * k2.load(i)
            + Scalar[dtype](RK45_A43) * k3.load(i)
        )
        if not isfinite(value):
            return None
        y4.store(i, val=value)
    var k4 = rhs_func(t + Scalar[dtype](RK45_C4) * h, y4)
    nfev += 1
    if not _prepare_rhs(k4, n):
        return None

    var y5 = empty[dtype](Shape(n))
    for i in range(n):
        var value = y.load(i) + h * (
            Scalar[dtype](RK45_A51) * k1.load(i)
            + Scalar[dtype](RK45_A52) * k2.load(i)
            + Scalar[dtype](RK45_A53) * k3.load(i)
            + Scalar[dtype](RK45_A54) * k4.load(i)
        )
        if not isfinite(value):
            return None
        y5.store(i, val=value)
    var k5 = rhs_func(t + Scalar[dtype](RK45_C5) * h, y5)
    nfev += 1
    if not _prepare_rhs(k5, n):
        return None

    var y6 = empty[dtype](Shape(n))
    for i in range(n):
        var value = y.load(i) + h * (
            Scalar[dtype](RK45_A61) * k1.load(i)
            + Scalar[dtype](RK45_A62) * k2.load(i)
            + Scalar[dtype](RK45_A63) * k3.load(i)
            + Scalar[dtype](RK45_A64) * k4.load(i)
            + Scalar[dtype](RK45_A65) * k5.load(i)
        )
        if not isfinite(value):
            return None
        y6.store(i, val=value)
    var k6 = rhs_func(t + h, y6)
    nfev += 1
    if not _prepare_rhs(k6, n):
        return None

    var y_new = empty[dtype](Shape(n))
    for i in range(n):
        var value = y.load(i) + h * (
            Scalar[dtype](RK45_B1) * k1.load(i)
            + Scalar[dtype](RK45_B2) * k2.load(i)
            + Scalar[dtype](RK45_B3) * k3.load(i)
            + Scalar[dtype](RK45_B4) * k4.load(i)
            + Scalar[dtype](RK45_B5) * k5.load(i)
            + Scalar[dtype](RK45_B6) * k6.load(i)
        )
        if not isfinite(value):
            return None
        y_new.store(i, val=value)
    var k7 = rhs_func(t + h, y_new)
    nfev += 1
    if not _prepare_rhs(k7, n):
        return None

    var sq_sum: Scalar[dtype] = 0.0
    for i in range(n):
        var y_err = h * (
            Scalar[dtype](RK45_E1) * k1.load(i)
            + Scalar[dtype](RK45_E2) * k2.load(i)
            + Scalar[dtype](RK45_E3) * k3.load(i)
            + Scalar[dtype](RK45_E4) * k4.load(i)
            + Scalar[dtype](RK45_E5) * k5.load(i)
            + Scalar[dtype](RK45_E6) * k6.load(i)
            + Scalar[dtype](RK45_E7) * k7.load(i)
        )
        var yi = abs(y.load(i))
        var yni = abs(y_new.load(i))
        var scale_i = atol + rtol * (yi if yi > yni else yni)
        if not isfinite(y_err):
            return None
        if scale_i == 0:
            # Relative-only tolerance on an identically zero component.
            if y_err != 0:
                sq_sum += 2 * Scalar[dtype](n)
            continue
        var r = y_err / scale_i
        sq_sum += r * r
    var err_norm = sqrt(sq_sum / Scalar[dtype](n))

    var factor: Scalar[dtype]
    var accepted: Bool
    if err_norm <= 1.0:
        accepted = True
        if err_norm == 0.0:
            factor = Scalar[dtype](RK45_MAX_FACTOR)
        else:
            var raw = Scalar[dtype](RK45_SAFETY) * pow(
                err_norm, Scalar[dtype](RK45_ERROR_EXPONENT)
            )
            factor = raw if raw < Scalar[dtype](RK45_MAX_FACTOR) else Scalar[
                dtype
            ](RK45_MAX_FACTOR)
    else:
        accepted = False
        var raw = Scalar[dtype](RK45_SAFETY) * pow(
            err_norm, Scalar[dtype](RK45_ERROR_EXPONENT)
        )
        factor = raw if raw > Scalar[dtype](RK45_MIN_FACTOR) else Scalar[dtype](
            RK45_MIN_FACTOR
        )

    return _RK45StepResult[dtype](accepted, y_new^, k7^, h * factor)


def _select_initial_step[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
](
    rhs_func: F,
    t0: Scalar[dtype],
    y0: NDArray[dtype],
    f0: NDArray[dtype],
    direction: Scalar[dtype],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    limit: Scalar[dtype],
    mut nfev: Int,
) raises -> Optional[Scalar[dtype]] where dtype.is_floating_point():
    """Estimates an initial step size (Hairer, Norsett & Wanner's
    algorithm, section II.4 - the same one SciPy's `select_initial_step`
    implements)."""
    var n = len(y0)

    var d0_sq: Scalar[dtype] = 0.0
    var d1_sq: Scalar[dtype] = 0.0
    for i in range(n):
        var scale_i = atol + rtol * abs(y0.load(i))
        if scale_i == 0:
            scale_i = rtol
        var r0 = y0.load(i) / scale_i
        var r1 = f0.load(i) / scale_i
        d0_sq += r0 * r0
        d1_sq += r1 * r1
    var d0 = sqrt(d0_sq / Scalar[dtype](n))
    var d1 = sqrt(d1_sq / Scalar[dtype](n))

    var h0: Scalar[dtype]
    if d0 < 1e-5 or d1 < 1e-5:
        h0 = 1e-6
    else:
        h0 = 0.01 * d0 / d1

    h0 = min(h0, limit)
    var y1 = y0 + (direction * h0) * f0
    if not _all_finite(y1):
        return None
    var f1 = rhs_func(t0 + direction * h0, y1)
    nfev += 1
    if not _prepare_rhs(f1, n):
        return None

    var d2_sq: Scalar[dtype] = 0.0
    for i in range(n):
        var scale_i = atol + rtol * abs(y0.load(i))
        if scale_i == 0:
            scale_i = rtol
        var r2 = (f1.load(i) - f0.load(i)) / scale_i
        d2_sq += r2 * r2
    var d2 = sqrt(d2_sq / Scalar[dtype](n)) / h0

    var h1: Scalar[dtype]
    if d1 <= 1e-15 and d2 <= 1e-15:
        var floor_h = h0 * 1e-3
        var floor_lit = Scalar[dtype](1e-6)
        h1 = floor_lit if floor_lit > floor_h else floor_h
    else:
        var dmax = d1 if d1 > d2 else d2
        h1 = pow(0.01 / dmax, Scalar[dtype](0.2))

    var h0_100 = 100.0 * h0
    var h_final = h0_100 if h0_100 < h1 else h1
    return direction * h_final


def _rk45_impl[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
](
    rhs_func: F,
    t_span: Tuple[Scalar[dtype], Scalar[dtype]],
    y0: NDArray[dtype],
    t_eval: Optional[NDArray[dtype]],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    max_step: Scalar[dtype],
    first_step: Optional[Scalar[dtype]],
    maxiter: Int,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    var t0 = t_span[0]
    var tf = t_span[1]
    var direction: Scalar[dtype] = 1.0 if tf >= t0 else -1.0
    if not isfinite(t0) or not isfinite(tf):
        raise ScijoError.domain(
            "t_span expected finite endpoints, got " + String(t_span),
            "solve_ivp",
        )
    if y0.ndim != 1 or len(y0) == 0:
        raise ScijoError.shape(
            "y0 must be a nonempty vector of finite values", "solve_ivp"
        )
    var y = y0.contiguous()
    if not _all_finite(y):
        raise ScijoError.domain(
            "y0 must be a nonempty vector of finite values", "solve_ivp"
        )
    if not isfinite(atol) or atol < 0:
        raise ScijoError.invalid_argument(
            "atol expected a finite nonnegative tolerance, got " + String(atol),
            "solve_ivp",
        )
    if not isfinite(rtol) or rtol < 0:
        raise ScijoError.invalid_argument(
            "rtol expected a finite nonnegative tolerance, got " + String(rtol),
            "solve_ivp",
        )
    if atol == 0 and rtol == 0:
        raise ScijoError.invalid_argument(
            "atol, rtol expected at least one positive tolerance, got 0, 0",
            "solve_ivp",
        )
    if maxiter <= 0:
        raise ScijoError.invalid_argument(
            "maxiter expected a positive attempt budget, got "
            + String(maxiter),
            "solve_ivp",
        )
    if not isfinite(max_step) or max_step <= 0:
        raise ScijoError.invalid_argument(
            "max_step expected a finite positive step, got " + String(max_step),
            "solve_ivp",
        )
    if first_step and (
        not isfinite(first_step.value()) or first_step.value() <= 0
    ):
        raise ScijoError.invalid_argument(
            "first_step expected a finite positive step, got "
            + String(first_step.value()),
            "solve_ivp",
        )

    var n = len(y0)
    var t = t0
    var t_list = List[Scalar[dtype]]()
    var y_list = List[NDArray[dtype]]()
    var eval_idx = 0
    if t_eval:
        if t_eval.value().ndim != 1:
            raise ScijoError.shape("t_eval must be a vector", "solve_ivp")
        var previous = t0
        for j in range(len(t_eval.value())):
            var tj = t_eval.value().item(j)
            if (
                not isfinite(tj)
                or (tj - t0) * direction < 0
                or (tj - tf) * direction > 0
            ):
                raise ScijoError.domain(
                    "t_eval expected finite times in t_span, got " + String(tj),
                    "solve_ivp",
                )
            if j > 0 and (tj - previous) * direction <= 0:
                raise ScijoError.invalid_argument(
                    "t_eval expected strictly ordered times in the integration"
                    " direction, got "
                    + String(tj),
                    "solve_ivp",
                )
            if tj == t0:
                eval_idx = 1
            previous = tj
    # Start small so a solve that stops early does not allocate the full
    # requested trajectory. Grow the C-order matrix as samples are reached.
    var eval_capacity = 0
    var eval_states: Optional[NDArray[dtype]] = None
    if t_eval:
        eval_capacity = min(
            len(t_eval.value()),
            max(1, 1024 * 1024 // size_of[Scalar[dtype]]() // n),
        )
        eval_states = empty[dtype](Shape(n, eval_capacity))
    if not t_eval:
        t_list.append(t)
        y_list.append(y.copy())
    elif eval_idx == 1:
        t_list.append(t)
        for i in range(n):
            eval_states.value().store(i * eval_capacity, val=y.load(i))

    if t0 == tf:
        return _trajectory[dtype](t_list, y_list, eval_states^, n, 0, 0, 0)

    var f = rhs_func(t, y)
    var nfev = 1
    if not _prepare_rhs(f, n):
        return _trajectory[dtype](t_list, y_list, eval_states^, n, nfev, 0, -3)

    var h: Scalar[dtype]
    if first_step:
        h = direction * first_step.value()
    else:
        var initial = _select_initial_step[dtype](
            rhs_func,
            t,
            y,
            f,
            direction,
            atol,
            rtol,
            min(abs(tf - t), max_step),
            nfev,
        )
        if not initial:
            return _trajectory[dtype](
                t_list, y_list, eval_states^, n, nfev, 0, -3
            )
        h = initial.value()

    var nsteps = 0
    var status = 0
    while (t - tf) * direction < 0:
        if nsteps >= maxiter:
            status = -2
            break

        var h_try = direction * min(abs(h), max_step)
        if (t + h_try - tf) * direction > 0:
            h_try = tf - t
        if t + h_try == t:
            status = -1
            break

        nsteps += 1
        var trial = _rk45_attempt_step[dtype](
            rhs_func, t, y, f, h_try, atol, rtol, nfev
        )
        if not trial:
            status = -3
            break
        h = trial.value().h_next
        if not trial.value().accepted:
            continue

        var t_new = t + h_try
        if t_eval:
            while eval_idx < len(t_eval.value()):
                var tj = t_eval.value().item(eval_idx)
                if (tj - t_new) * direction > 0:
                    break
                var theta = (tj - t) / h_try
                if eval_idx == eval_capacity:
                    var total = len(t_eval.value())
                    var new_capacity = min(total, 2 * eval_capacity)
                    if total - new_capacity <= eval_capacity // 2:
                        new_capacity = total
                    eval_states = _resize_samples(
                        eval_states.value(), n, eval_idx, new_capacity
                    )
                    eval_capacity = new_capacity
                _hermite_interp_into(
                    theta,
                    h_try,
                    y,
                    trial.value().y_new,
                    f,
                    trial.value().f_new,
                    eval_states.value(),
                    eval_idx,
                    eval_capacity,
                )
                t_list.append(tj)
                eval_idx += 1

        t = t_new
        # Interpolation has finished borrowing both endpoints.
        swap(y, trial.value().y_new)
        swap(f, trial.value().f_new)
        if not t_eval:
            t_list.append(t)
            y_list.append(y.copy())

    return _trajectory[dtype](
        t_list, y_list, eval_states^, n, nfev, nsteps, status
    )


def _resize_samples[
    dtype: DType
](
    samples: NDArray[dtype], n: Int, count: Int, new_capacity: Int
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Copy reached samples between C-order matrices with different widths."""
    var old_capacity = samples.shape[1]
    var resized = empty[dtype](Shape(n, new_capacity))
    for i in range(n):
        for j in range(count):
            resized.store(
                i * new_capacity + j, val=samples.load(i * old_capacity + j)
            )
    return resized^


def _trajectory[
    dtype: DType
](
    times: List[Scalar[dtype]],
    states: List[NDArray[dtype]],
    var eval_states: Optional[NDArray[dtype]],
    n: Int,
    nfev: Int,
    nsteps: Int,
    status: Int,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Pack only samples reached by accepted steps, including on failure."""
    var n_out = len(times)
    var t_out = empty[dtype](Shape(n_out))
    for j in range(n_out):
        t_out.store(j, val=times[j])
    var y_out: NDArray[dtype]
    if eval_states:
        if eval_states.value().shape[1] == n_out:
            y_out = empty[dtype](Shape(n, 0))
            swap(y_out, eval_states.value())
        else:
            y_out = _resize_samples(eval_states.value(), n, n_out, n_out)
    else:
        y_out = empty[dtype](Shape(n, n_out))
        for j in range(n_out):
            for i in range(n):
                y_out.store(i * n_out + j, val=states[j].load(i))
    return OdeResult[dtype](
        t_out^,
        y_out^,
        nfev,
        nsteps,
        status == 0,
        status,
        get_ode_error_message(status),
        "RK45",
    )
