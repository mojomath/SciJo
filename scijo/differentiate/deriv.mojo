# ===----------------------------------------------------------------------=== #
# SciJo: Differentiate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Numerical Differentiation (`scijo.differentiate.deriv`)
==========================================================
Numerical differentiation using finite difference methods. Provides functions to
compute first-order derivatives of scalar functions using central, forward, and
backward finite difference schemes with adaptive step sizing.

References
----------
- Wikipedia: Finite difference coefficient
  https://en.wikipedia.org/wiki/Finite_difference_coefficient
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.differentiate.utility import (
    DerivativeResult,
    generate_backward_finite_difference_table,
    generate_central_finite_difference_table,
    generate_forward_finite_difference_table,
)
from scijo.errors import ScijoError
from scijo.solver import SolverInfo, SolverStatus

# ===----------------------------------------------------------------------=== #
# Derivative
# ===----------------------------------------------------------------------=== #


def derivative[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
    *,
    step_direction: Int = 0,
](
    deriv_func: F,
    x0: Scalar[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    atol: Scalar[dtype] = 1e-6,
    rtol: Scalar[dtype] = 1e-6,
    maxiter: Optional[Int] = None,
    order: Int = 8 if step_direction == 0 else 6,
    initial_step: Scalar[dtype] = 0.5,
    step_factor: Scalar[dtype] = 2.0,
    max_iter: Optional[Int] = None,
) raises ScijoError -> DerivativeResult[dtype] where dtype.is_floating_point():
    """Computes the first derivative of a scalar function.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callback type.
        step_direction: Direction of finite difference: central=0, forward=1, backward=-1.

    Args:
        deriv_func: Function to differentiate with signature def(x, args) -> Scalar[dtype].
        x0: Point at which to evaluate the derivative.
        args: Optional arguments to pass to the function.
        atol: Absolute convergence tolerance (default 1e-6).
        rtol: Relative convergence tolerance (default 1e-6).
        maxiter: Maximum number of iterations (default 10).
        order: Accuracy order (default 8 for central, 6 for one-sided).
            Central: {2, 4, 6, 8}. Forward/Backward: {1, 2, 3, 4, 5, 6}.
        initial_step: Initial step size for finite differences.
        step_factor: Factor by which to reduce step size in each iteration (must be > 1).
        max_iter: Compatibility alias for maxiter. Supply at most one.

    Returns:
        DerivativeResult[dtype] containing the derivative, convergence status,
        estimated error, iteration count, and function evaluation count.

    Raises:
        ScijoError: If the order, evaluation point, tolerances,
            iteration budget or step parameters are invalid.

    NOTES:
        This implementation uses SciJo's internal order-aware finite
        difference routines.

    Examples:
        ```mojo
        from scijo.differentiate import derivative
        from scijo.prelude import *

        def f[dtype: DType](
            x: Scalar[dtype],
            args: Optional[List[Scalar[dtype]]]
        ) -> Scalar[dtype]:
            return x * x

        var res = derivative[f64](f[f64], 1.0)
        ```
    """

    def bound(x: Scalar[dtype]) {deriv_func, args} -> Scalar[dtype]:
        return deriv_func(x, args)

    return derivative[dtype, step_direction=step_direction](
        bound,
        x0,
        atol=atol,
        rtol=rtol,
        maxiter=maxiter,
        order=order,
        initial_step=initial_step,
        step_factor=step_factor,
        max_iter=max_iter,
    )


def derivative[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
    *,
    step_direction: Int = 0,
](
    deriv_func: F,
    x0: Scalar[dtype],
    *,
    atol: Scalar[dtype] = 1e-6,
    rtol: Scalar[dtype] = 1e-6,
    maxiter: Optional[Int] = None,
    order: Int = 8 if step_direction == 0 else 6,
    initial_step: Scalar[dtype] = 0.5,
    step_factor: Scalar[dtype] = 2.0,
    max_iter: Optional[Int] = None,
) raises ScijoError -> DerivativeResult[dtype] where dtype.is_floating_point():
    """Computes the first derivative of a scalar function (args-free overload).

    For functions that do not need `args`: `deriv_func` takes only `x`, so
    extra parameters (if any) are captured directly from the enclosing
    scope instead of threaded through `args`. See the two-parameter
    overload `derivative[dtype](deriv_func, ..., args=...)` for a function
    reused across call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callback type.
        step_direction: Direction of finite difference: central=0, forward=1, backward=-1.

    Args:
        deriv_func: Function to differentiate with signature def(x) -> Scalar[dtype].
        x0: Point at which to evaluate the derivative.
        atol: Absolute convergence tolerance (default 1e-6).
        rtol: Relative convergence tolerance (default 1e-6).
        maxiter: Maximum number of iterations (default 10).
        order: Accuracy order (default 8 for central, 6 for one-sided).
            Central: {2, 4, 6, 8}. Forward/Backward: {1, 2, 3, 4, 5, 6}.
        initial_step: Initial step size for finite differences.
        step_factor: Factor by which to reduce step size in each iteration (must be > 1).
        max_iter: Compatibility alias for maxiter. Supply at most one.

    Returns:
        DerivativeResult[dtype] containing the derivative, convergence status,
        estimated error, iteration count, and function evaluation count.

    Raises:
        ScijoError: If the order, evaluation point, tolerances,
            iteration budget or step parameters are invalid.

    Examples:
        ```mojo
        from scijo.differentiate import derivative
        from scijo.prelude import *

        def f[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
            return x * x

        var res = derivative[f64](f[f64], 1.0)
        ```
    """

    comptime assert step_direction in (
        -1,
        0,
        1,
    ), "Unsupported derivative step_direction. Choose -1, 0 or 1."
    if not isfinite(x0):
        raise ScijoError.domain(
            "x0 expected a finite point, got " + String(x0), "derivative"
        )
    if not isfinite(atol) or atol < 0:
        raise ScijoError.invalid_argument(
            "atol expected a finite nonnegative tolerance, got " + String(atol),
            "derivative",
        )
    if not isfinite(rtol) or rtol < 0:
        raise ScijoError.invalid_argument(
            "rtol expected a finite nonnegative tolerance, got " + String(rtol),
            "derivative",
        )
    if maxiter and max_iter:
        raise ScijoError.invalid_argument(
            "maxiter expected only one keyword, got maxiter and max_iter",
            "derivative",
        )
    var iteration_budget = (
        maxiter.value() if maxiter else max_iter.value() if max_iter else 10
    )
    if iteration_budget <= 0:
        var arg_name = "max_iter" if max_iter else "maxiter"
        raise ScijoError.invalid_argument(
            arg_name
            + " expected a positive iteration budget, got "
            + String(iteration_budget),
            "derivative",
        )
    if not isfinite(initial_step) or initial_step <= 0:
        raise ScijoError.invalid_argument(
            "initial_step expected a finite positive step, got "
            + String(initial_step),
            "derivative",
        )
    if not isfinite(step_factor) or step_factor <= 1:
        raise ScijoError.invalid_argument(
            "step_factor expected a finite factor greater than one, got "
            + String(step_factor),
            "derivative",
        )

    var coefficients = _coefficients[dtype, step_direction](order)
    # Index of x0 in the ordered stencil.
    var center = (1 - step_direction) * order // 2
    var step = initial_step
    var previous = nan[dtype]()
    var change: Optional[Scalar[dtype]] = None
    var info = SolverInfo(SolverStatus.max_iterations, 0, 0, 0)

    for i in range(iteration_budget):
        if (center > 0 and x0 - step == x0) or (
            center < order and x0 + step == x0
        ):
            info.status = SolverStatus.step_too_small
            break

        var estimate = Scalar[dtype](0)
        for j in range(len(coefficients)):
            var point = x0 + step * Scalar[dtype](j - center)
            if not isfinite(point):
                info.status = SolverStatus.non_finite
                break
            var sample = deriv_func(point)
            info.nfev += 1
            if not isfinite(sample):
                info.status = SolverStatus.non_finite
                break
            estimate += coefficients[j] * sample
        if info.status == SolverStatus.non_finite:
            break
        estimate /= step
        if not isfinite(estimate):
            info.status = SolverStatus.non_finite
            break

        info.nit += 1
        if i > 0:
            var delta = abs(estimate - previous)
            change = delta
            if delta < atol + rtol * abs(estimate):
                info.status = SolverStatus.converged
                previous = estimate
                break
        previous = estimate
        step /= step_factor

    return DerivativeResult[dtype](previous, x0, change, info)


def _coefficients[
    dtype: DType, direction: Int
](order: Int) raises ScijoError -> List[Scalar[dtype]]:
    # Materialize only the requested row of the compile-time table.
    comptime if direction == 0:
        comptime table = generate_central_finite_difference_table[dtype]()
        comptime for i in range(2, 9, 2):
            if order == i:
                return materialize[table.get(i).value()]()
        raise ScijoError.invalid_argument(
            "order expected 2, 4, 6 or 8, got " + String(order), "derivative"
        )
    else:
        comptime table = generate_forward_finite_difference_table[
            dtype
        ]() if direction == 1 else generate_backward_finite_difference_table[
            dtype
        ]()
        comptime for i in range(1, 7):
            if order == i:
                return materialize[table.get(i).value()]()
        raise ScijoError.invalid_argument(
            "order expected an integer from 1 to 6, got " + String(order),
            "derivative",
        )
