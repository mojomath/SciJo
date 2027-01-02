# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Initial Value Problems (`scijo.integrate.ivp`)
=================================================
`solve_ivp`: adaptive-step numerical integration of `dy/dt = f(t, y)`,
following the interface of `scipy.integrate.solve_ivp`.

Methods
-------
- `"RK23"`   — Bogacki-Shampine 3(2) explicit pair, cubic Hermite dense output.
- `"RK45"`   — Dormand-Prince 5(4) explicit pair (default), Shampine's
  4th-order dense output.
- `"DOP853"` — Hairer's 8(5,3) explicit pair with 7th-order dense output.
- `"Radau"`  — implicit 3-stage Radau IIA of order 5 (stiff problems).
- `"BDF"`    — variable-order (1-5) numerical differentiation formulas
  (stiff problems).

The implicit methods use a forward-difference Jacobian unless an analytic
`jac` is passed (`solve_ivp(rhs_func, jac, t_span, y0)`). Event functions,
LSODA, and sparse Jacobians are not implemented.

References
----------
- Dormand, J. R.; Prince, P. J. (1980). J. Comput. Appl. Math. 6(1), 19-26.
- Bogacki, P.; Shampine, L. F. (1989). Appl. Math. Lett. 2(4), 321-325.
- Hairer, E.; Norsett, S. P.; Wanner, G. (1993). "Solving Ordinary
  Differential Equations I", 2nd ed., Springer.
- Hairer, E.; Wanner, G. (1996). "Solving Ordinary Differential Equations
  II", 2nd ed., Springer, section IV.8.
- Shampine, L. F.; Reichelt, M. W. (1997). "The MATLAB ODE Suite." SIAM J.
  Sci. Comput. 18(1), 1-22.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.integrate.ivp_bdf import _bdf_impl
from scijo.integrate.ivp_radau import _radau_impl
from scijo.integrate.ivp_rk import (
    _rk_impl,
    RK_KIND_DOP853,
    RK_KIND_RK23,
    RK_KIND_RK45,
)
from scijo.integrate.ode_utility import (
    _validate_ivp_inputs,
    OdeResult,
)
from scijo.integrate.utility import largest_positive_dtype

# ===----------------------------------------------------------------------=== #
# Public API
# ===----------------------------------------------------------------------=== #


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
    dense_output: Bool = False,
    atol: Scalar[dtype] = 1e-6,
    rtol: Scalar[dtype] = 1e-3,
    max_step: Scalar[dtype] = largest_positive_dtype[dtype],
    first_step: Optional[Scalar[dtype]] = None,
    maxiter: Int = 10000,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Solves the initial value problem `dy/dt = f(t, y)`, `y(t_span[0]) = y0`.

    The explicit methods (`RK23`, `RK45`, `DOP853`) advance an embedded
    Runge-Kutta pair: the higher-order solution is propagated and compared
    with the embedded estimate to accept or reject each step and choose the
    next step size. The implicit methods (`Radau`, `BDF`) solve a nonlinear
    system per step by simplified Newton iterations with a forward-difference
    Jacobian; use them for stiff problems, where explicit methods are forced
    into tiny steps.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `rhs_func`.
        method: Integration method: `"RK23"`, `"RK45"`, `"DOP853"`,
            `"Radau"`, or `"BDF"` (lower-case spellings also accepted).

    Args:
        rhs_func: The right-hand side, with signature `def(t, y) -> NDArray[dtype]`.
        t_span: The integration interval `(t0, tf)`. `tf` may be less than
            `t0` to integrate backward in time.
        y0: Initial state, of shape `(n,)`.
        t_eval: Times at which to report the solution, instead of the
            solver's own step points. Must lie within `t_span` and be
            strictly sorted in the direction of integration. Each is
            evaluated from the method's dense output on the step that
            contains it.
        dense_output: Whether to return a continuous `OdeSolution` in
            `result.sol`.
        atol: Absolute error tolerance (elementwise).
        rtol: Relative error tolerance (elementwise).
        max_step: Maximum step size allowed.
        first_step: Initial step size. If not given, it is estimated
            automatically from `rhs_func`'s behavior at `t_span[0]`.
        maxiter: Maximum number of step attempts (accepted and rejected)
            before giving up.

    Returns:
        OdeResult[dtype] with the solution trajectory and diagnostics.
        On numerical failure, only accepted points or requested times
        reached before failure are included. Status -1 indicates step
        underflow, -2 an exhausted attempt budget, and -3 a non-finite
        evaluation (state, derivative, or Jacobian).

    Raises:
        ScijoError: If the inputs, right-hand-side shape, or Jacobian
            shape are invalid. Exceptions raised by the callbacks propagate
            to the caller.

    Examples:
        ```mojo
        from scijo.integrate import solve_ivp
        from scijo.prelude import *
        import numojo as nm

        def decay(t: Float64, y: nm.NDArray[f64]) raises -> nm.NDArray[f64]:
            return y * (-1.0)

        var y0 = nm.fromstring[f64]("[1.0]")
        var result = solve_ivp[f64, method="DOP853"](decay, (0.0, 1.0), y0)
        ```
    """
    comptime assert (
        method == "RK23"
        or method == "rk23"
        or method == "RK45"
        or method == "rk45"
        or method == "DOP853"
        or method == "dop853"
        or method == "Radau"
        or method == "radau"
        or method == "BDF"
        or method == "bdf"
    ), "Unsupported solve_ivp method. Choose RK23, RK45, DOP853, Radau, or BDF."
    return _dispatch[dtype, F, F, True, method](
        rhs_func,
        rhs_func,
        t_span,
        y0,
        t_eval=t_eval,
        dense_output=dense_output,
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        first_step=first_step,
        maxiter=maxiter,
    )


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
    dense_output: Bool = False,
    atol: Scalar[dtype] = 1e-6,
    rtol: Scalar[dtype] = 1e-3,
    max_step: Scalar[dtype] = largest_positive_dtype[dtype],
    first_step: Optional[Scalar[dtype]] = None,
    maxiter: Int = 10000,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Solves an initial value problem whose right-hand side takes `args`.

    Identical to the args-free overload except that `args` is forwarded to
    every `rhs_func` call.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `rhs_func`.
        method: Integration method: `"RK23"`, `"RK45"`, `"DOP853"`,
            `"Radau"`, or `"BDF"` (lower-case spellings also accepted).

    Args:
        rhs_func: The right-hand side, with signature `def(t, y, args) -> NDArray[dtype]`.
        t_span: The integration interval `(t0, tf)`.
        y0: Initial state, of shape `(n,)`.
        args: Optional arguments forwarded to `rhs_func`.
        t_eval: Times at which to report the solution, instead of the
            solver's own step points. Must lie within `t_span` and be
            strictly sorted in the direction of integration. Each is
            evaluated from the method's dense output on the step that
            contains it.
        dense_output: Whether to return a continuous `OdeSolution` in
            `result.sol`.
        atol: Absolute error tolerance (elementwise).
        rtol: Relative error tolerance (elementwise).
        max_step: Maximum step size allowed.
        first_step: Initial step size. If not given, it is estimated
            automatically from `rhs_func`'s behavior at `t_span[0]`.
        maxiter: Maximum number of step attempts (accepted and rejected)
            before giving up.

    Returns:
        OdeResult[dtype] with the solution trajectory and diagnostics.
        On numerical failure, only accepted points or requested times
        reached before failure are included. Status -1 indicates step
        underflow, -2 an exhausted attempt budget, and -3 a non-finite
        evaluation (state, derivative, or Jacobian).

    Raises:
        ScijoError: If the inputs, right-hand-side shape, or Jacobian
            shape are invalid. Exceptions raised by the callbacks propagate
            to the caller.

    Examples:
        ```mojo
        from scijo.integrate import solve_ivp
        from scijo.prelude import *
        import numojo as nm

        def decay(t: Float64, y: nm.NDArray[f64], args: Optional[List[Float64]]) raises -> nm.NDArray[f64]:
            return y * (-args.value()[0])

        var y0 = nm.fromstring[f64]("[1.0]")
        var result = solve_ivp[f64](decay, (0.0, 1.0), y0, [2.0])
        ```
    """
    comptime assert (
        method == "RK23"
        or method == "rk23"
        or method == "RK45"
        or method == "rk45"
        or method == "DOP853"
        or method == "dop853"
        or method == "Radau"
        or method == "radau"
        or method == "BDF"
        or method == "bdf"
    ), "Unsupported solve_ivp method. Choose RK23, RK45, DOP853, Radau, or BDF."

    def bound(
        t: Scalar[dtype], y: NDArray[dtype]
    ) raises {rhs_func, args} -> NDArray[dtype]:
        return rhs_func(t, y, args)

    return _dispatch[dtype, type_of(bound), type_of(bound), True, method](
        bound,
        bound,
        t_span,
        y0,
        t_eval=t_eval,
        dense_output=dense_output,
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        first_step=first_step,
        maxiter=maxiter,
    )


def solve_ivp[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    J: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    *,
    method: String = "Radau",
](
    rhs_func: F,
    jac: J,
    t_span: Tuple[Scalar[dtype], Scalar[dtype]],
    y0: NDArray[dtype],
    *,
    t_eval: Optional[NDArray[dtype]] = None,
    dense_output: Bool = False,
    atol: Scalar[dtype] = 1e-6,
    rtol: Scalar[dtype] = 1e-3,
    max_step: Scalar[dtype] = largest_positive_dtype[dtype],
    first_step: Optional[Scalar[dtype]] = None,
    maxiter: Int = 10000,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Solves a stiff initial value problem with an analytic Jacobian.

    `jac(t, y)` must return the `(n, n)` matrix `J[i, j] = df_i/dy_j`. It
    replaces the forward-difference approximation, which costs `n`
    right-hand-side evaluations per Jacobian.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `rhs_func`.
        J: Inferred callable type of `jac`.
        method: Integration method: `"Radau"` (default) or `"BDF"`
            (lower-case spellings also accepted).

    Args:
        rhs_func: The right-hand side, with signature `def(t, y) -> NDArray[dtype]`.
        jac: The Jacobian, with signature `def(t, y) -> NDArray[dtype]`.
        t_span: The integration interval `(t0, tf)`.
        y0: Initial state, of shape `(n,)`.
        t_eval: Times at which to report the solution, instead of the
            solver's own step points. Must lie within `t_span` and be
            strictly sorted in the direction of integration. Each is
            evaluated from the method's dense output on the step that
            contains it.
        dense_output: Whether to return a continuous `OdeSolution` in
            `result.sol`.
        atol: Absolute error tolerance (elementwise).
        rtol: Relative error tolerance (elementwise).
        max_step: Maximum step size allowed.
        first_step: Initial step size. If not given, it is estimated
            automatically from `rhs_func`'s behavior at `t_span[0]`.
        maxiter: Maximum number of step attempts (accepted and rejected)
            before giving up.

    Returns:
        OdeResult[dtype] with the solution trajectory and diagnostics.
        On numerical failure, only accepted points or requested times
        reached before failure are included. Status -1 indicates step
        underflow, -2 an exhausted attempt budget, and -3 a non-finite
        evaluation (state, derivative, or Jacobian).

    Raises:
        ScijoError: If the inputs, right-hand-side shape, or Jacobian
            shape are invalid. Exceptions raised by the callbacks propagate
            to the caller.
    """
    comptime assert (
        method == "Radau"
        or method == "radau"
        or method == "BDF"
        or method == "bdf"
    ), "Unsupported solve_ivp method with jac. Choose Radau or BDF."
    return _dispatch[dtype, F, J, False, method](
        rhs_func,
        jac,
        t_span,
        y0,
        t_eval=t_eval,
        dense_output=dense_output,
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        first_step=first_step,
        maxiter=maxiter,
    )


def solve_ivp[
    dtype: DType,
    F: def(
        Scalar[dtype], NDArray[dtype], Optional[List[Scalar[dtype]]]
    ) raises -> NDArray[dtype],
    J: def(
        Scalar[dtype], NDArray[dtype], Optional[List[Scalar[dtype]]]
    ) raises -> NDArray[dtype],
    *,
    method: String = "Radau",
](
    rhs_func: F,
    jac: J,
    t_span: Tuple[Scalar[dtype], Scalar[dtype]],
    y0: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    t_eval: Optional[NDArray[dtype]] = None,
    dense_output: Bool = False,
    atol: Scalar[dtype] = 1e-6,
    rtol: Scalar[dtype] = 1e-3,
    max_step: Scalar[dtype] = largest_positive_dtype[dtype],
    first_step: Optional[Scalar[dtype]] = None,
    maxiter: Int = 10000,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Solves a stiff initial value problem with an analytic Jacobian,
    forwarding `args` to both `rhs_func` and `jac`.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `rhs_func`.
        J: Inferred callable type of `jac`.
        method: Integration method: `"Radau"` (default) or `"BDF"`
            (lower-case spellings also accepted).

    Args:
        rhs_func: The right-hand side, with signature `def(t, y, args) -> NDArray[dtype]`.
        jac: The Jacobian, with signature `def(t, y, args) -> NDArray[dtype]`.
        t_span: The integration interval `(t0, tf)`.
        y0: Initial state, of shape `(n,)`.
        args: Optional arguments forwarded to `rhs_func` and `jac`.
        t_eval: Times at which to report the solution, instead of the
            solver's own step points. Must lie within `t_span` and be
            strictly sorted in the direction of integration. Each is
            evaluated from the method's dense output on the step that
            contains it.
        dense_output: Whether to return a continuous `OdeSolution` in
            `result.sol`.
        atol: Absolute error tolerance (elementwise).
        rtol: Relative error tolerance (elementwise).
        max_step: Maximum step size allowed.
        first_step: Initial step size. If not given, it is estimated
            automatically from `rhs_func`'s behavior at `t_span[0]`.
        maxiter: Maximum number of step attempts (accepted and rejected)
            before giving up.

    Returns:
        OdeResult[dtype] with the solution trajectory and diagnostics.
        On numerical failure, only accepted points or requested times
        reached before failure are included. Status -1 indicates step
        underflow, -2 an exhausted attempt budget, and -3 a non-finite
        evaluation (state, derivative, or Jacobian).

    Raises:
        ScijoError: If the inputs, right-hand-side shape, or Jacobian
            shape are invalid. Exceptions raised by the callbacks propagate
            to the caller.
    """
    comptime assert (
        method == "Radau"
        or method == "radau"
        or method == "BDF"
        or method == "bdf"
    ), "Unsupported solve_ivp method with jac. Choose Radau or BDF."

    def bound_rhs(
        t: Scalar[dtype], y: NDArray[dtype]
    ) raises {rhs_func, args} -> NDArray[dtype]:
        return rhs_func(t, y, args)

    def bound_jac(
        t: Scalar[dtype], y: NDArray[dtype]
    ) raises {jac, args} -> NDArray[dtype]:
        return jac(t, y, args)

    return _dispatch[
        dtype, type_of(bound_rhs), type_of(bound_jac), False, method
    ](
        bound_rhs,
        bound_jac,
        t_span,
        y0,
        t_eval=t_eval,
        dense_output=dense_output,
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        first_step=first_step,
        maxiter=maxiter,
    )


def _dispatch[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    J: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    fd: Bool,
    method: String,
](
    rhs_func: F,
    jac: J,
    t_span: Tuple[Scalar[dtype], Scalar[dtype]],
    y0: NDArray[dtype],
    *,
    t_eval: Optional[NDArray[dtype]],
    dense_output: Bool,
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    max_step: Scalar[dtype],
    first_step: Optional[Scalar[dtype]],
    maxiter: Int,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Validate once, then run the selected method."""
    var setup = _validate_ivp_inputs[dtype](
        t_span, y0, t_eval, atol, rtol, max_step, first_step, maxiter
    )
    comptime if method == "RK23" or method == "rk23":
        return _rk_impl[dtype, F, RK_KIND_RK23](
            rhs_func,
            setup^,
            dense_output,
            atol,
            rtol,
            max_step,
            first_step,
            maxiter,
        )
    elif method == "RK45" or method == "rk45":
        return _rk_impl[dtype, F, RK_KIND_RK45](
            rhs_func,
            setup^,
            dense_output,
            atol,
            rtol,
            max_step,
            first_step,
            maxiter,
        )
    elif method == "DOP853" or method == "dop853":
        return _rk_impl[dtype, F, RK_KIND_DOP853](
            rhs_func,
            setup^,
            dense_output,
            atol,
            rtol,
            max_step,
            first_step,
            maxiter,
        )
    elif method == "Radau" or method == "radau":
        return _radau_impl[dtype, F, J, fd](
            rhs_func,
            jac,
            setup^,
            dense_output,
            atol,
            rtol,
            max_step,
            first_step,
            maxiter,
        )
    else:
        return _bdf_impl[dtype, F, J, fd](
            rhs_func,
            jac,
            setup^,
            dense_output,
            atol,
            rtol,
            max_step,
            first_step,
            maxiter,
        )
