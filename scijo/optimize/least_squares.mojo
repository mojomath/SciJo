# ===----------------------------------------------------------------------=== #
# SciJo: Optimize module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Nonlinear Least Squares (`scijo.optimize.least_squares`)
===========================================================
Minimizes `0.5 * sum(f(x)**2)` for a vector-valued residual function `f`,
via the Levenberg-Marquardt algorithm.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from std.math import isfinite
from numojo.core.ndarray import NDArray
from numojo.routines.linalg.products import matmul
from numojo.routines.manipulation import transpose

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.differentiate.jacob import jacobian
from scijo.errors import ScijoError
from scijo.linalg.norms import norm
from scijo.linalg.solving import solve
from scijo.optimize.utility import (
    LeastSquaresResult,
    _validate_vector_options,
    _all_finite,
)


def least_squares[
    dtype: DType,
    F: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
    *,
    method: String = "lm",
](
    f: F,
    x0: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
    fd_step: Scalar[dtype] = 1e-6,
) raises -> LeastSquaresResult[dtype] where dtype.is_floating_point():
    """Minimizes `0.5 * sum(f(x)**2)` over a vector-valued residual `f`.

    Unlike `scijo.optimize.root`, `f` may return more (or fewer) components
    than `x` has — the classic curve-fitting setting, where `f` is one
    residual per data point and `x` is the (usually much shorter) parameter
    vector. With `method="lm"` (the only method currently supported), the
    Levenberg-Marquardt algorithm forms a finite-difference Jacobian at
    every iteration (via `scijo.differentiate.jacobian`) and damps the
    Gauss-Newton step `(J^T J) dx = -J^T f` by adding `lambda * diag(J^T J)`
    to the normal-equations matrix, increasing `lambda` whenever a trial
    step fails to reduce the cost and decreasing it otherwise.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        method: Least-squares method. Only `"lm"` is currently supported.

    Args:
        f: Vector-valued residual function with signature
            `def(x, args) -> NDArray[dtype]`.
        x0: Initial guess for the parameters, of shape `(n,)`.
        args: Optional arguments forwarded to `f`.
        atol: Absolute convergence tolerance on `||J^T f||` (the gradient
            of the cost).
        rtol: Relative convergence tolerance on the step size.
        maxiter: Maximum number of iterations.
        fd_step: Finite-difference step size used to estimate the Jacobian.

    Returns:
        LeastSquaresResult[dtype] with the solution and diagnostics.

    Raises:
        ScijoError: If the initial guess, tolerances, budget, step or residual shape is invalid.
    """
    comptime assert (
        method == "lm"
    ), "Unsupported least_squares method. Choose lm."

    return _levenberg_marquardt[dtype](
        f, x0, args, atol, rtol, maxiter, fd_step
    )


def least_squares[
    dtype: DType,
    F: def(NDArray[dtype]) raises -> NDArray[dtype],
    *,
    method: String = "lm",
](
    f: F,
    x0: NDArray[dtype],
    *,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
    fd_step: Scalar[dtype] = 1e-6,
) raises -> LeastSquaresResult[dtype] where dtype.is_floating_point():
    """Minimizes `0.5 * sum(f(x)**2)` (args-free overload).

    For functions that do not need `args`: `f` takes only `x`, so extra
    parameters (if any) are captured directly from the enclosing scope
    instead of threaded through `args`. See the `args`-taking overload
    `least_squares[dtype](f, ..., args=...)` for a function reused across
    call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        method: Least-squares method. Only `"lm"` is currently supported.

    Args:
        f: Vector-valued residual function with signature
            `def(x) -> NDArray[dtype]`.
        x0: Initial guess for the parameters, of shape `(n,)`.
        atol: Absolute convergence tolerance on `||J^T f||` (the gradient
            of the cost).
        rtol: Relative convergence tolerance on the step size.
        maxiter: Maximum number of iterations.
        fd_step: Finite-difference step size used to estimate the Jacobian.

    Returns:
        LeastSquaresResult[dtype] with the solution and diagnostics.

    Raises:
        ScijoError: If the initial guess, tolerances, budget, step or residual shape is invalid.
    """

    def _with_args(
        x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises {f} -> NDArray[dtype]:
        return f(x)

    return least_squares[dtype, method=method](
        _with_args,
        x0=x0,
        atol=atol,
        rtol=rtol,
        maxiter=maxiter,
        fd_step=fd_step,
    )


def _levenberg_marquardt[
    dtype: DType,
    F: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
](
    f: F,
    x0: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    maxiter: Int,
    fd_step: Scalar[dtype],
) raises -> LeastSquaresResult[dtype] where dtype.is_floating_point():
    """Levenberg-Marquardt nonlinear least squares with a finite-difference
    Jacobian.

    References:
        Marquardt, D. W. (1963). "An Algorithm for Least-Squares Estimation
        of Nonlinear Parameters." SIAM Journal on Applied Mathematics,
        11(2), 431-441.
    """
    _validate_vector_options["least_squares"](x0, atol, rtol, maxiter, fd_step)
    var x = x0.copy()
    var n = len(x)
    var r = f(x, args)
    if r.ndim != 1 or r.size == 0:
        raise ScijoError.shape(
            "expected a nonempty residual vector", "least_squares"
        )
    var nfev = 1
    var njev = 0
    var cost = 0.5 * norm(r) ** 2
    if not isfinite(cost):
        return LeastSquaresResult[dtype](
            x^, r^, cost, 0, nfev, False, "non-finite cost", "lm", njev
        )
    var lam: Scalar[dtype] = 1e-3

    var it = 0
    while it < maxiter:
        var J = jacobian[dtype](f, x, args, step=fd_step)
        # The central Jacobian also evaluates the unperturbed residual.
        nfev += 1 + 2 * n
        njev += 1
        if J.shape[0] != r.size:
            raise ScijoError.shape("residual length changed", "least_squares")
        if not _all_finite(J):
            return LeastSquaresResult[dtype](
                x^, r^, cost, it, nfev, False, "non-finite Jacobian", "lm", njev
            )
        var Jt = transpose(J)
        var JTJ = matmul(Jt, J)
        var JTr = matmul(Jt, r)

        if not _all_finite(JTJ) or not _all_finite(JTr):
            return LeastSquaresResult[dtype](
                x^,
                r^,
                cost,
                it,
                nfev,
                False,
                "non-finite normal equations",
                "lm",
                njev,
            )
        if norm(JTr) <= atol:
            return LeastSquaresResult[dtype](
                x^, r^, cost, it, nfev, True, "converged (gtol)", "lm", njev
            )

        var accepted = False
        var x_new = x.copy()
        var r_new = r.copy()
        var cost_new = cost
        var dx = x.copy()
        var inner = 0
        while inner < 30:
            var A = JTJ.copy()
            for i in range(n):
                A.store(i * n + i, val=A.load(i * n + i) * (1.0 + lam))
            dx = solve(A, -JTr)
            if not _all_finite(dx):
                return LeastSquaresResult[dtype](
                    x^,
                    r^,
                    cost,
                    it,
                    nfev,
                    False,
                    "singular normal equations or non-finite step",
                    "lm",
                    njev,
                )
            x_new = x + dx
            if not _all_finite(x_new):
                return LeastSquaresResult[dtype](
                    x^,
                    r^,
                    cost,
                    it,
                    nfev,
                    False,
                    "non-finite iterate",
                    "lm",
                    njev,
                )
            r_new = f(x_new, args)
            nfev += 1
            if r_new.ndim != 1 or r_new.size != r.size:
                raise ScijoError.shape(
                    "residual shape changed", "least_squares"
                )
            cost_new = 0.5 * norm(r_new) ** 2
            if not isfinite(cost_new):
                return LeastSquaresResult[dtype](
                    x^, r^, cost, it, nfev, False, "non-finite cost", "lm", njev
                )
            if cost_new < cost:
                accepted = True
                var shrunk = lam / 10.0
                lam = shrunk if shrunk > 1e-12 else Scalar[dtype](1e-12)
                break
            else:
                lam *= 10.0
                inner += 1

        if not accepted:
            return LeastSquaresResult[dtype](
                x^,
                r^,
                cost,
                it,
                nfev,
                False,
                "unable to reduce cost further (stalled)",
                "lm",
                njev,
            )

        var dx_norm = norm(dx)
        x = x_new^
        r = r_new^
        cost = cost_new
        it += 1

        if dx_norm <= rtol * (norm(x) + atol):
            return LeastSquaresResult[dtype](
                x^, r^, cost, it, nfev, True, "converged (xtol)", "lm", njev
            )

    return LeastSquaresResult[dtype](
        x^, r^, cost, it, nfev, False, "maximum iterations exceeded", "lm", njev
    )
