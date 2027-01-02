# ===----------------------------------------------------------------------=== #
# SciJo: Differentiate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Jacobian Matrix Computation (`scijo.differentiate.jacob`)
============================================================
Computes the Jacobian matrix of a vector-valued function using central finite
differences with parallelized column evaluation.

Examples
--------
    ```mojo
    from scijo.prelude import *
    from scijo.differentiate import jacobian

    def f[dtype: DType](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> NDArray[dtype]:
        return x * x

    var x = nm.array[f64]([1.0, 2.0])
    var J = jacobian[f64](f[f64], x)
    ```
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import (
    NDArray,
    Shape,
)
from numojo.routines.creation import zeros

# ===----------------------------------------------------------------------=== #
# Max
# ===----------------------------------------------------------------------=== #
from max.algorithm.backend.cpu import parallelize

from scijo.errors import ScijoError, ScijoErrorKind


def jacobian[
    dtype: DType,
    F: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
](
    jacob_func: F,
    x: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    step: Scalar[dtype] = 0.5,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Computes the Jacobian matrix of a vector-valued function using central finite differences.

    Evaluates J[i, j] = ∂f_i/∂x_j using the central difference formula
    (f(x + h*e_j) - f(x - h*e_j)) / (2h), where e_j is the j-th unit vector.
    Columns are evaluated concurrently. The callback must be safe to call
    in parallel and return a vector of the same length on every call.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callback type.

    Args:
        jacob_func: Vector-valued function with signature def(x, args) -> NDArray[dtype].
        x: Input vector of shape (n,) at which to evaluate the Jacobian.
        args: Optional arguments to pass to the function.
        step: Finite difference step size. Defaults to 0.5.

    Returns:
        NDArray[dtype] of shape (m, n) representing the Jacobian matrix,
        where m is the output dimension and n is the input dimension.

    Raises:
        ScijoError: If the callback fails or returns an invalid shape. If multiple
            columns fail, the lowest failing column is reported.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.differentiate import jacobian
        from scijo.prelude import *

        def f[dtype: DType](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> NDArray[dtype]:
            return x * x

        var x = nm.array[f64]([1.0, 2.0])
        var J = jacobian[f64](f[f64], x)
        ```
    """
    var n: Int = len(x)
    var f0: NDArray[dtype] = jacob_func(x, args)
    if f0.ndim != 1:
        raise ScijoError.shape("expected a 1-D callback output", "jacobian")
    var m: Int = len(f0)

    var jacob: NDArray[dtype] = zeros[dtype](Shape(m, n))
    # Each worker owns one slot. Never resize the list during parallel work.
    var errors = List[Optional[String]](length=n, fill=None)
    var error_kinds = List[ScijoErrorKind](
        length=n, fill=ScijoErrorKind.numerical
    )

    def closure(
        j: Int,
    ) {jacob_func, x, mut jacob, step, args, m, n, mut errors, mut error_kinds}:
        try:
            var x_plus = x.copy()
            var x_minus = x.copy()
            x_plus.store(j, val=x.load(j) + step)
            x_minus.store(j, val=x.load(j) - step)
            var f_plus = jacob_func(x_plus, args)
            if f_plus.ndim != 1 or len(f_plus) != m:
                error_kinds[j] = ScijoErrorKind.shape
                errors[j] = (
                    "expected a vector of length " + String(m) + " at x + step"
                )
                return
            var f_minus = jacob_func(x_minus, args)
            if f_minus.ndim != 1 or len(f_minus) != m:
                error_kinds[j] = ScijoErrorKind.shape
                errors[j] = (
                    "expected a vector of length " + String(m) + " at x - step"
                )
                return

            var col: NDArray[dtype] = (f_plus - f_minus) / (2.0 * step)

            for i in range(m):
                jacob.store(i * n + j, val=col.load(i))
        except e:
            errors[j] = String(e)

    parallelize(closure, n, num_workers=n)

    for j in range(n):
        if errors[j]:
            raise ScijoError(
                error_kinds[j],
                "column " + String(j) + ": " + errors[j].value(),
                "jacobian",
            )

    return jacob^


def jacobian[
    dtype: DType,
    F: def(NDArray[dtype]) raises -> NDArray[dtype],
](
    jacob_func: F,
    x: NDArray[dtype],
    *,
    step: Scalar[dtype] = 0.5,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Computes the Jacobian matrix of a vector-valued function (args-free overload).

    The callback must be safe to call concurrently and return a vector
    of the same length on every call.

    For functions that do not need `args`: `jacob_func` takes only `x`, so
    extra parameters (if any) are captured directly from the enclosing
    scope instead of threaded through `args`. See the two-parameter
    overload `jacobian[dtype](jacob_func, ..., args=...)` for a function
    reused across call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callback type.

    Args:
        jacob_func: Vector-valued function with signature def(x) -> NDArray[dtype].
        x: Input vector of shape (n,) at which to evaluate the Jacobian.
        step: Finite difference step size. Defaults to 0.5.

    Returns:
        NDArray[dtype] of shape (m, n) representing the Jacobian matrix,
        where m is the output dimension and n is the input dimension.

    Raises:
        ScijoError: If the callback fails or returns an invalid shape. If multiple
            columns fail, the lowest failing column is reported.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.differentiate import jacobian
        from scijo.prelude import *

        def f[dtype: DType](x: NDArray[dtype]) raises -> NDArray[dtype]:
            return x * x

        var x = nm.array[f64]([1.0, 2.0])
        var J = jacobian[f64](f[f64], x)
        ```
    """

    def _with_args(
        x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises {jacob_func} -> NDArray[dtype]:
        return jacob_func(x)

    return jacobian[dtype](_with_args, x, step=step)


# ===----------------------------------------------------------------------=== #
# Hessian
# ===----------------------------------------------------------------------=== #


def hessian[
    dtype: DType,
    F: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> Scalar[
        dtype
    ],
](
    hess_func: F,
    x: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    step: Scalar[dtype] = 1e-5,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Computes the Hessian matrix of a scalar-valued function.

    Uses the central finite difference formula for second-order mixed partial
    derivatives (numerical approximation):

    H[i, j] = (f(x + h*ei + h*ej) - f(x + h*ei - h*ej)
                - f(x - h*ei + h*ej) + f(x - h*ei - h*ej)) / (4 * h²)

    The diagonal entries use the standard second-derivative formula:

    H[i, i] = (f(x + h*ei) - 2*f(x) + f(x - h*ei)) / h²

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callback type.

    Args:
        hess_func: Scalar-valued function with signature
            ``def(x: NDArray[dtype], args) -> Scalar[dtype]``.
        x: Input vector of shape (n,) at which to evaluate the Hessian.
        args: Optional arguments to pass to the function.
        step: Finite difference step size. Defaults to 1e-5.

    Returns:
        Symmetric NDArray of shape (n, n) containing the Hessian matrix.

    Raises:
        Error: If function evaluation fails.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.differentiate import hessian
        from scijo.prelude import *

        def f[dtype: DType](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> Scalar[dtype]:
            return x.item(0) * x.item(0) + x.item(1) * x.item(1)

        var x = nm.array[f64]([1.0, 2.0])
        var H = hessian[f64](f[f64], x)
        # H ≈ [[2, 0], [0, 2]]
        ```
    """
    var n: Int = x.size
    var H = zeros[dtype](Shape(n, n))
    var f0 = hess_func(x, args)
    var h2 = step * step

    for i in range(n):
        var xi_pp = x.copy()
        var xi_mm = x.copy()
        xi_pp.store(i, val=x.load(i) + step)
        xi_mm.store(i, val=x.load(i) - step)
        var diag = (
            hess_func(xi_pp, args) - 2.0 * f0 + hess_func(xi_mm, args)
        ) / h2
        H.store(i * n + i, val=diag)

        for j in range(i + 1, n):
            var x_pp = x.copy()
            var x_pm = x.copy()
            var x_mp = x.copy()
            var x_mm = x.copy()
            x_pp.store(i, val=x.load(i) + step)
            x_pp.store(j, val=x.load(j) + step)
            x_pm.store(i, val=x.load(i) + step)
            x_pm.store(j, val=x.load(j) - step)
            x_mp.store(i, val=x.load(i) - step)
            x_mp.store(j, val=x.load(j) + step)
            x_mm.store(i, val=x.load(i) - step)
            x_mm.store(j, val=x.load(j) - step)
            var val = (
                hess_func(x_pp, args)
                - hess_func(x_pm, args)
                - hess_func(x_mp, args)
                + hess_func(x_mm, args)
            ) / (4.0 * h2)
            H.store(i * n + j, val=val)
            H.store(j * n + i, val=val)

    return H^


def hessian[
    dtype: DType,
    F: def(NDArray[dtype]) raises -> Scalar[dtype],
](
    hess_func: F,
    x: NDArray[dtype],
    *,
    step: Scalar[dtype] = 1e-5,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Computes the Hessian matrix of a scalar-valued function (args-free overload).

    For functions that do not need `args`: `hess_func` takes only `x`, so
    extra parameters (if any) are captured directly from the enclosing
    scope instead of threaded through `args`. See the two-parameter
    overload `hessian[dtype](hess_func, ..., args=...)` for a function
    reused across call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callback type.

    Args:
        hess_func: Scalar-valued function with signature
            ``def(x: NDArray[dtype]) -> Scalar[dtype]``.
        x: Input vector of shape (n,) at which to evaluate the Hessian.
        step: Finite difference step size. Defaults to 1e-5.

    Returns:
        Symmetric NDArray of shape (n, n) containing the Hessian matrix.

    Raises:
        Error: If function evaluation fails.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.differentiate import hessian
        from scijo.prelude import *

        def f[dtype: DType](x: NDArray[dtype]) raises -> Scalar[dtype]:
            return x.item(0) * x.item(0) + x.item(1) * x.item(1)

        var x = nm.array[f64]([1.0, 2.0])
        var H = hessian[f64](f[f64], x)
        # H ≈ [[2, 0], [0, 2]]
        ```
    """

    def _with_args(
        x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises {hess_func} -> Scalar[dtype]:
        return hess_func(x)

    return hessian[dtype](_with_args, x, step=step)


def hessian[
    dtype: DType,
    F: def(NDArray[dtype], Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ],
](
    hess_func: F,
    x: NDArray[dtype],
    args: Optional[List[Scalar[dtype]]] = None,
    *,
    step: Scalar[dtype] = 1e-5,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Computes the Hessian tensor of a vector-valued function.

    Generalizes `hessian` to `f: R^n -> R^m`: for every output component
    `f_k`, computes the same central finite difference stencil used by the
    scalar-valued overload, stacking the `m` resulting `(n, n)` matrices into
    a single rank-3 tensor.

    H[k, i, j] = ∂²f_k/∂x_i∂x_j

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callback type.

    Args:
        hess_func: Vector-valued function with signature
            ``def(x: NDArray[dtype], args) -> NDArray[dtype]``.
        x: Input vector of shape (n,) at which to evaluate the Hessian.
        args: Optional arguments to pass to the function.
        step: Finite difference step size. Defaults to 1e-5.

    Returns:
        NDArray[dtype] of shape (m, n, n): `m` symmetric Hessian matrices,
        one per output component of `hess_func`.

    Raises:
        Error: If function evaluation fails.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.differentiate import hessian
        from scijo.prelude import *

        def f[dtype: DType](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> NDArray[dtype]:
            return x * x  # f_0 = x0^2, f_1 = x1^2

        var x = nm.array[f64]([1.0, 2.0])
        var H = hessian[f64](f[f64], x)
        # H[0] ≈ [[2, 0], [0, 0]], H[1] ≈ [[0, 0], [0, 2]]
        ```
    """
    var n: Int = x.size
    var f0 = hess_func(x, args)
    var m: Int = f0.size
    var H = zeros[dtype](Shape(m, n, n))
    var h2 = step * step

    for i in range(n):
        var xi_pp = x.copy()
        var xi_mm = x.copy()
        xi_pp.store(i, val=x.load(i) + step)
        xi_mm.store(i, val=x.load(i) - step)
        var f_pp = hess_func(xi_pp, args)
        var f_mm = hess_func(xi_mm, args)
        for k in range(m):
            var diag = (f_pp.load(k) - 2.0 * f0.load(k) + f_mm.load(k)) / h2
            H.store(k * n * n + i * n + i, val=diag)

        for j in range(i + 1, n):
            var x_pp = x.copy()
            var x_pm = x.copy()
            var x_mp = x.copy()
            var x_mm = x.copy()
            x_pp.store(i, val=x.load(i) + step)
            x_pp.store(j, val=x.load(j) + step)
            x_pm.store(i, val=x.load(i) + step)
            x_pm.store(j, val=x.load(j) - step)
            x_mp.store(i, val=x.load(i) - step)
            x_mp.store(j, val=x.load(j) + step)
            x_mm.store(i, val=x.load(i) - step)
            x_mm.store(j, val=x.load(j) - step)
            var f_pp2 = hess_func(x_pp, args)
            var f_pm2 = hess_func(x_pm, args)
            var f_mp2 = hess_func(x_mp, args)
            var f_mm2 = hess_func(x_mm, args)
            for k in range(m):
                var val = (
                    f_pp2.load(k)
                    - f_pm2.load(k)
                    - f_mp2.load(k)
                    + f_mm2.load(k)
                ) / (4.0 * h2)
                H.store(k * n * n + i * n + j, val=val)
                H.store(k * n * n + j * n + i, val=val)

    return H^


def hessian[
    dtype: DType,
    F: def(NDArray[dtype]) raises -> NDArray[dtype],
](
    hess_func: F,
    x: NDArray[dtype],
    *,
    step: Scalar[dtype] = 1e-5,
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Computes the Hessian tensor of a vector-valued function (args-free overload).

    For functions that do not need `args`: `hess_func` takes only `x`, so
    extra parameters (if any) are captured directly from the enclosing
    scope instead of threaded through `args`. See the two-parameter
    overload `hessian[dtype](hess_func, ..., args=...)` for a function
    reused across call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callback type.

    Args:
        hess_func: Vector-valued function with signature
            ``def(x: NDArray[dtype]) -> NDArray[dtype]``.
        x: Input vector of shape (n,) at which to evaluate the Hessian.
        step: Finite difference step size. Defaults to 1e-5.

    Returns:
        NDArray[dtype] of shape (m, n, n): `m` symmetric Hessian matrices,
        one per output component of `hess_func`.

    Raises:
        Error: If function evaluation fails.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.differentiate import hessian
        from scijo.prelude import *

        def f[dtype: DType](x: NDArray[dtype]) raises -> NDArray[dtype]:
            return x * x

        var x = nm.array[f64]([1.0, 2.0])
        var H = hessian[f64](f[f64], x)
        ```
    """

    def _with_args(
        x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises {hess_func} -> NDArray[dtype]:
        return hess_func(x)

    return hessian[dtype](_with_args, x, step=step)
