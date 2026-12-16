# ===----------------------------------------------------------------------=== #
# SciJo: Optimize module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Multi-Dimensional Root-Finding (`scijo.optimize.root`)
=========================================================
Root-finding for vector-valued functions: Newton's method (with a
finite-difference or analytic Jacobian) and Broyden's method.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from std.math import isfinite
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import zeros

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.differentiate.jacob import jacobian
from scijo.linalg.norms import norm
from scijo.linalg.solving import solve
from scijo.optimize.utility import (
    RootResultVector,
    _validate_vector_options,
    _all_finite,
)


def root[
    dtype: DType,
    F: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
    *,
    method: String = "newton",
](
    f: F,
    x0: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
    fd_step: Scalar[dtype] = 1e-6,
) raises -> RootResultVector[dtype] where dtype.is_floating_point():
    """Finds a root of a vector-valued function (finite-difference overload).

    `f` must map `R^n -> R^n` (as many outputs as inputs), so that the
    Jacobian is square and invertible at a root.

    With `method="newton"` (the default), the Jacobian is estimated with
    central finite differences at every iteration (via
    `scijo.differentiate.jacobian`); use the `root[dtype](f, jac, ...)`
    overload to supply an analytic Jacobian instead and skip that cost.

    With `method="broyden1"`, no Jacobian (finite-difference or analytic)
    is ever formed: Broyden's "good" method maintains a low-rank running
    approximation of the inverse Jacobian instead, updated from the last
    step and the resulting change in `f`, at the cost of usually needing
    more iterations than Newton's method to reach the same tolerance.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        method: Root-finding method: `"newton"` or `"broyden1"`.

    Args:
        f: Vector-valued function with signature `def(x, args) -> NDArray[dtype]`.
        x0: Initial guess, of shape `(n,)`.
        args: Optional arguments forwarded to `f`.
        atol: Absolute convergence tolerance on `||f(x)||`.
        rtol: Relative convergence tolerance on the step size.
        maxiter: Maximum number of iterations.
        fd_step: Finite-difference step size used to estimate the Jacobian
            (only used by `method="newton"`).

    Returns:
        RootResultVector[dtype] with the root estimate and diagnostics.

    Raises:
        Error: If the initial guess, tolerances, budget or callback shapes are invalid.
        Error: If an unsupported method is requested.
    """
    comptime if method == "newton":
        _validate_vector_options["root"](x0, atol, rtol, maxiter, fd_step)

        def numerical(
            x: NDArray[dtype], params: Optional[List[Scalar[dtype]]]
        ) raises {f, fd_step} -> NDArray[dtype]:
            return jacobian[dtype](f, x, params, step=fd_step)

        # jacobian evaluates the base point and two perturbations per column.
        return _newton[dtype](
            f, numerical, x0, args, atol, rtol, maxiter, 1 + 2 * len(x0)
        )
    elif method == "broyden1":
        _validate_vector_options["root"](x0, atol, rtol, maxiter)
        return _broyden1[dtype](f, x0, args, atol, rtol, maxiter)
    else:
        raise Error("Scijo [root]: Unsupported method: " + String(method))


def root[
    dtype: DType,
    F: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
    Jac: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
    *,
    method: String = "newton",
](
    f: F,
    jac: Jac,
    x0: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises -> RootResultVector[dtype] where dtype.is_floating_point():
    """Finds a root of a vector-valued function (analytic-Jacobian overload).

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        Jac: Inferred callable type of `jac`.
        method: Root-finding method. Only `"newton"` is currently supported.

    Args:
        f: Vector-valued function with signature `def(x, args) -> NDArray[dtype]`.
        jac: Jacobian of `f`, returning an `(n, n)` matrix.
        x0: Initial guess, of shape `(n,)`.
        args: Optional arguments forwarded to `f` and `jac`.
        atol: Absolute convergence tolerance on `||f(x)||`.
        rtol: Relative convergence tolerance on the Newton step size.
        maxiter: Maximum number of Newton iterations.

    Returns:
        RootResultVector[dtype] with the root estimate and diagnostics.

    Raises:
        Error: If the initial guess, tolerances, budget or callback shapes are invalid.
        Error: If an unsupported method is requested.
    """
    comptime if method == "newton":
        _validate_vector_options["root"](x0, atol, rtol, maxiter)
        return _newton[dtype](f, jac, x0, args, atol, rtol, maxiter, 0)
    else:
        raise Error("Scijo [root]: Unsupported method: " + String(method))


def root[
    dtype: DType,
    F: def(NDArray[dtype]) raises -> NDArray[dtype],
    *,
    method: String = "newton",
](
    f: F,
    x0: NDArray[dtype],
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
    fd_step: Scalar[dtype] = 1e-6,
) raises -> RootResultVector[dtype] where dtype.is_floating_point():
    """Finds a root of a vector-valued function (args-free finite-difference overload).

    For functions that do not need `args`: `f` takes only `x`, so extra
    parameters (if any) are captured directly from the enclosing scope
    instead of threaded through `args`. See the `args`-taking overload
    `root[dtype](f, ..., args=...)` for a function reused across call
    sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        method: Root-finding method: `"newton"` or `"broyden1"`.

    Args:
        f: Vector-valued function with signature `def(x) -> NDArray[dtype]`.
        x0: Initial guess, of shape `(n,)`.
        atol: Absolute convergence tolerance on `||f(x)||`.
        rtol: Relative convergence tolerance on the step size.
        maxiter: Maximum number of iterations.
        fd_step: Finite-difference step size used to estimate the Jacobian
            (only used by `method="newton"`).

    Returns:
        RootResultVector[dtype] with the root estimate and diagnostics.

    Raises:
        Error: If the initial guess, tolerances, budget or callback shapes are invalid.
        Error: If an unsupported method is requested.
    """

    def _with_args(
        x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises {f} -> NDArray[dtype]:
        return f(x)

    return root[dtype, method=method](
        _with_args,
        x0=x0,
        atol=atol,
        rtol=rtol,
        maxiter=maxiter,
        fd_step=fd_step,
    )


def root[
    dtype: DType,
    F: def(NDArray[dtype]) raises -> NDArray[dtype],
    Jac: def(NDArray[dtype]) raises -> NDArray[dtype],
    *,
    method: String = "newton",
](
    f: F,
    jac: Jac,
    x0: NDArray[dtype],
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises -> RootResultVector[dtype] where dtype.is_floating_point():
    """Finds a root of a vector-valued function (args-free analytic-Jacobian overload).

    For functions that do not need `args`: `f` and `jac` take only `x`, so
    extra parameters (if any) are captured directly from the enclosing
    scope instead of threaded through `args`. See the `args`-taking
    overload `root[dtype](f, jac, ..., args=...)` for functions reused
    across call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        Jac: Inferred callable type of `jac`.
        method: Root-finding method. Only `"newton"` is currently supported.

    Args:
        f: Vector-valued function with signature `def(x) -> NDArray[dtype]`.
        jac: Jacobian of `f`, returning an `(n, n)` matrix.
        x0: Initial guess, of shape `(n,)`.
        atol: Absolute convergence tolerance on `||f(x)||`.
        rtol: Relative convergence tolerance on the Newton step size.
        maxiter: Maximum number of Newton iterations.

    Returns:
        RootResultVector[dtype] with the root estimate and diagnostics.

    Raises:
        Error: If the initial guess, tolerances, budget or callback shapes are invalid.
        Error: If an unsupported method is requested.
    """

    def _f_with_args(
        x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises {f} -> NDArray[dtype]:
        return f(x)

    def _jac_with_args(
        x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises {jac} -> NDArray[dtype]:
        return jac(x)

    return root[dtype, method=method](
        _f_with_args,
        _jac_with_args,
        x0=x0,
        atol=atol,
        rtol=rtol,
        maxiter=maxiter,
    )


def _check_residual[dtype: DType](fx: NDArray[dtype], n: Int) raises:
    if fx.ndim != 1 or fx.size != n:
        raise Error(
            "SciJo [root]: f(x) must return a vector of length " + String(n)
        )


def _newton[
    dtype: DType,
    F: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
    Jac: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
](
    f: F,
    jac: Jac,
    x0: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    maxiter: Int,
    calls_per_jacobian: Int,
) raises -> RootResultVector[dtype] where dtype.is_floating_point():
    """Newton iteration shared by analytic and numerical Jacobians."""
    var x = x0.copy()
    var n = len(x)
    var fx = f(x, args)
    _check_residual(fx, n)
    var nfev = 1
    var njev = 0
    var it = 0
    var message = String("maximum iterations exceeded")
    while it < maxiter:
        if not _all_finite(fx):
            message = "non-finite residual"
            break
        if norm(fx) <= atol:
            break

        var J = jac(x, args)
        njev += 1
        nfev += calls_per_jacobian
        if J.ndim != 2 or J.shape[0] != n or J.shape[1] != n:
            raise Error("SciJo [root]: expected a square Jacobian matching x0")
        if not _all_finite(J):
            message = "non-finite Jacobian"
            break
        var dx = solve(J, fx)
        if not _all_finite(dx):
            message = "singular Jacobian or non-finite Newton step"
            break
        var trial = x - dx
        if not _all_finite(trial):
            message = "non-finite iterate"
            break
        var residual = f(trial, args)
        nfev += 1
        _check_residual(residual, n)
        if not _all_finite(residual):
            message = "non-finite residual"
            break
        x = trial^
        fx = residual^
        it += 1
        if norm(dx) <= rtol * (norm(x) + atol):
            message = "step too small (stalled)"
            break

    var converged = norm(fx) <= atol
    return RootResultVector[dtype](
        x^,
        fx^,
        it,
        nfev,
        converged,
        "converged" if converged else message,
        "newton",
        njev,
    )


def _broyden1[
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
) raises -> RootResultVector[dtype] where dtype.is_floating_point():
    """Broyden's "good" method: quasi-Newton root-finding without a Jacobian.

    Maintains a running approximation `H` of the inverse Jacobian, starting
    at the identity and updated after every step with a rank-1 correction
    (Sherman-Morrison applied to Broyden's Jacobian update), so `f` is the
    only function ever evaluated - no finite-difference columns, no analytic
    derivative.

    References:
        Broyden, C. G. (1965). "A class of methods for solving nonlinear
        simultaneous equations." Mathematics of Computation, 19(92), 577-593.
    """
    var x = x0.copy()
    var n = len(x)
    var fx = f(x, args)
    var nfev = 1

    _check_residual(fx, n)
    if not _all_finite(fx):
        return RootResultVector[dtype](
            x^, fx^, 0, nfev, False, "non-finite residual", "broyden1"
        )
    var message = String("maximum iterations exceeded")

    var H = zeros[dtype](Shape(n, n))
    for i in range(n):
        H.store(i * n + i, val=Scalar[dtype](1.0))

    var it = 0
    while it < maxiter:
        if norm(fx) <= atol:
            return RootResultVector[dtype](
                x^, fx^, it, nfev, True, "converged", "broyden1"
            )

        # Step: s = -H @ f(x).
        var s = zeros[dtype](Shape(n))
        for i in range(n):
            var acc: Scalar[dtype] = 0.0
            for j in range(n):
                acc += H.load(i * n + j) * fx.load(j)
            s.store(i, val=-acc)

        var x_new = x + s
        if not _all_finite(x_new):
            message = "non-finite iterate"
            break
        var fx_new = f(x_new, args)
        nfev += 1
        _check_residual(fx_new, n)
        if not _all_finite(fx_new):
            message = "non-finite residual"
            break
        var y = fx_new - fx

        # Rank-1 update: H += (s - H@y) (s^T H) / (s^T H y).
        var Hy = zeros[dtype](Shape(n))
        for i in range(n):
            var acc: Scalar[dtype] = 0.0
            for j in range(n):
                acc += H.load(i * n + j) * y.load(j)
            Hy.store(i, val=acc)

        var sH = zeros[dtype](Shape(n))
        for j in range(n):
            var acc: Scalar[dtype] = 0.0
            for i in range(n):
                acc += s.load(i) * H.load(i * n + j)
            sH.store(j, val=acc)

        var denom: Scalar[dtype] = 0.0
        for i in range(n):
            denom += s.load(i) * Hy.load(i)

        if abs(denom) > Scalar[dtype](1e-14):
            for i in range(n):
                var num_i = (s.load(i) - Hy.load(i)) / denom
                for j in range(n):
                    H.store(
                        i * n + j,
                        val=H.load(i * n + j) + num_i * sH.load(j),
                    )
        # Else: the update direction is singular this step; keep the
        # existing H rather than divide by ~0.

        var s_norm = norm(s)
        x = x_new^
        fx = fx_new^
        it += 1

        if s_norm <= rtol * (norm(x) + atol):
            message = "step too small (stalled)"
            break

    var converged = norm(fx) <= atol
    return RootResultVector[dtype](
        x^,
        fx^,
        it,
        nfev,
        converged,
        "converged" if converged else message,
        "broyden1",
    )
