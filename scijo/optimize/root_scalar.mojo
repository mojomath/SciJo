# ===----------------------------------------------------------------------=== #
# SciJo: Optimize module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Scalar Root-Finding (`scijo.optimize.root_scalar`)
=====================================================
Scalar root-finding routines: bisection, Brent's method, secant, and
Newton's method.

All methods require finite starting values, a positive iteration budget
and finite, nonnegative tolerances with at least one positive tolerance.
Invalid arguments raise `InvalidArgumentError` before evaluating the
objective, except that checking a sign change requires both endpoint values.
Unsupported methods and Newton calls without a derivative fail to compile.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from std.math import isfinite

from scijo.errors import InvalidArgumentError
from scijo.optimize.utility import RootResult
from scijo.solver import SolverInfo, SolverStatus


def _validate_options[
    operation: String, dtype: DType
](
    atol: Scalar[dtype], rtol: Scalar[dtype], maxiter: Int
) raises InvalidArgumentError where dtype.is_floating_point():
    if not isfinite(atol) or atol < 0:
        raise InvalidArgumentError(
            operation, "atol", String(atol), "a finite nonnegative tolerance"
        )
    if not isfinite(rtol) or rtol < 0:
        raise InvalidArgumentError(
            operation, "rtol", String(rtol), "a finite nonnegative tolerance"
        )
    if atol == 0 and rtol == 0:
        raise InvalidArgumentError(
            operation, "atol, rtol", "0, 0", "at least one positive tolerance"
        )
    if maxiter <= 0:
        raise InvalidArgumentError(
            operation, "maxiter", String(maxiter), "a positive iteration budget"
        )


def _validate_bracket[
    operation: String, dtype: DType
](
    bracket: Tuple[Scalar[dtype], Scalar[dtype]]
) raises InvalidArgumentError where dtype.is_floating_point():
    if not isfinite(bracket[0]) or not isfinite(bracket[1]):
        raise InvalidArgumentError(
            operation, "bracket", String(bracket), "two finite endpoints"
        )


def _validate_signs[
    operation: String, dtype: DType
](
    fa: Scalar[dtype], fb: Scalar[dtype]
) raises InvalidArgumentError where dtype.is_floating_point():
    # Exact endpoint roots have already returned. Multiplication can underflow.
    if (fa < 0) == (fb < 0):
        raise InvalidArgumentError(
            operation,
            "bracket",
            String((fa, fb)),
            "opposite signs for f(a) and f(b)",
        )


def root_scalar[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
    *,
    method: String = "bisect",
](
    f: F,
    args: Optional[List[Scalar[dtype]]] = None,
    x0: Optional[Scalar[dtype]] = None,
    x1: Optional[Scalar[dtype]] = None,
    bracket: Optional[Tuple[Scalar[dtype], Scalar[dtype]]] = None,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root of a scalar function (bisect, Brent or secant overload).

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        method: Root-finding method. Supported: `"bisect"`,
            `"brent"`, `"secant"`.

    Args:
        f: Scalar objective function.
        args: Optional arguments forwarded to `f`.
        x0: First initial guess (used by secant).
        x1: Second initial guess (used by secant).
        bracket: Bracketing interval `(a, b)` (used by bisect and Brent).
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] with root estimate and diagnostics.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """
    comptime assert (
        method != "newton"
    ), "Newton requires root_scalar[dtype](f, fprime, ...)"
    comptime assert (
        method == "bisect"
        or method == "brent"
        or method == "secant"
        or method == "newton"
    ), "Unsupported root_scalar method. Choose bisect, brent, secant or newton."

    comptime if method == "secant":
        if not x0:
            raise InvalidArgumentError(
                "root_scalar", "x0", "None", "a first secant guess"
            )
        if not x1:
            raise InvalidArgumentError(
                "root_scalar", "x1", "None", "a second secant guess"
            )
        return secant[dtype](
            f, args, x0.value(), x1.value(), atol, rtol, maxiter
        )
    else:
        if not bracket:
            raise InvalidArgumentError(
                "root_scalar",
                "bracket",
                "None",
                "a pair of endpoints for " + method,
            )
        comptime if method == "bisect":
            return bisect[dtype](f, args, bracket.value(), atol, rtol, maxiter)
        else:
            return brent[dtype](f, args, bracket.value(), atol, rtol, maxiter)


def root_scalar[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
    *,
    method: String = "bisect",
](
    f: F,
    x0: Optional[Scalar[dtype]] = None,
    x1: Optional[Scalar[dtype]] = None,
    bracket: Optional[Tuple[Scalar[dtype], Scalar[dtype]]] = None,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root of a scalar function (args-free bisect, Brent or secant overload).

    For functions that do not need `args`: `f` takes only `x`, so extra
    parameters (if any) are captured directly from the enclosing scope
    instead of threaded through `args`. See the `args`-taking overload
    `root_scalar[dtype](f, args=..., ...)` for a function reused across
    call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        method: Root-finding method. Supported: `"bisect"`,
            `"brent"`, `"secant"`.

    Args:
        f: Scalar objective function with signature `def(x) -> Scalar[dtype]`.
        x0: First initial guess (used by secant).
        x1: Second initial guess (used by secant).
        bracket: Bracketing interval `(a, b)` (used by bisect and Brent).
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] with root estimate and diagnostics.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """

    def _with_args(
        x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
    ) {f} -> Scalar[dtype]:
        return f(x)

    return root_scalar[dtype, method=method](
        _with_args,
        x0=x0,
        x1=x1,
        bracket=bracket,
        atol=atol,
        rtol=rtol,
        maxiter=maxiter,
    )


def root_scalar[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
    FPrime: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
    *,
    method: String = "newton",
](
    f: F,
    fprime: FPrime,
    args: Optional[List[Scalar[dtype]]] = None,
    x0: Optional[Scalar[dtype]] = None,
    x1: Optional[Scalar[dtype]] = None,
    bracket: Optional[Tuple[Scalar[dtype], Scalar[dtype]]] = None,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root of a scalar function (newton-enabled overload).

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        FPrime: Inferred callable type of `fprime`.
        method: Root-finding method. Supported: `"newton"`,
            `"bisect"`, `"brent"`, `"secant"`.

    Args:
        f: Scalar objective function.
        fprime: Derivative of `f`.
        args: Optional arguments forwarded to `f` and `fprime`.
        x0: Initial guess for Newton; first guess for secant.
        x1: Second initial guess for secant.
        bracket: Bracketing interval `(a, b)` for bisect and Brent.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] with root estimate and diagnostics.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """
    comptime if method == "newton":
        return newton[dtype](f, fprime, args, x0, atol, rtol, maxiter)

    else:
        return root_scalar[dtype, method=method](
            f,
            args=args,
            x0=x0,
            x1=x1,
            bracket=bracket,
            atol=atol,
            rtol=rtol,
            maxiter=maxiter,
        )


def root_scalar[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
    FPrime: def(Scalar[dtype]) -> Scalar[dtype],
    *,
    method: String = "newton",
](
    f: F,
    fprime: FPrime,
    x0: Optional[Scalar[dtype]] = None,
    x1: Optional[Scalar[dtype]] = None,
    bracket: Optional[Tuple[Scalar[dtype], Scalar[dtype]]] = None,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root of a scalar function (args-free newton-enabled overload).

    For functions that do not need `args`: `f` and `fprime` take only `x`,
    so extra parameters (if any) are captured directly from the enclosing
    scope instead of threaded through `args`. See the `args`-taking
    overload `root_scalar[dtype](f, fprime, args=..., ...)` for functions
    reused across call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        FPrime: Inferred callable type of `fprime`.
        method: Root-finding method. Supported: `"newton"`,
            `"bisect"`, `"brent"`, `"secant"`.

    Args:
        f: Scalar objective function with signature `def(x) -> Scalar[dtype]`.
        fprime: Derivative of `f`, with the same signature.
        x0: Initial guess for Newton; first guess for secant.
        x1: Second initial guess for secant.
        bracket: Bracketing interval `(a, b)` for bisect and Brent.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] with root estimate and diagnostics.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """

    def _f_with_args(
        x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
    ) {f} -> Scalar[dtype]:
        return f(x)

    def _fprime_with_args(
        x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
    ) {fprime} -> Scalar[dtype]:
        return fprime(x)

    return root_scalar[dtype, method=method](
        _f_with_args,
        _fprime_with_args,
        x0=x0,
        x1=x1,
        bracket=bracket,
        atol=atol,
        rtol=rtol,
        maxiter=maxiter,
    )


def newton[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
    FPrime: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
](
    f: F,
    fprime: FPrime,
    args: Optional[List[Scalar[dtype]]],
    x0: Optional[Scalar[dtype]] = None,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root using Newton-Raphson.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        FPrime: Inferred callable type of `fprime`.

    Args:
        f: Scalar objective function.
        fprime: Derivative of `f`.
        args: Optional arguments forwarded to `f` and `fprime`.
        x0: Initial guess for Newton's method.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] containing convergence and diagnostic fields.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """
    _validate_options["newton"](atol, rtol, maxiter)
    if not x0:
        raise InvalidArgumentError("newton", "x0", "None", "an initial guess")
    var x = x0.value()
    if not isfinite(x):
        raise InvalidArgumentError(
            "newton", "x0", String(x), "a finite initial guess"
        )
    var fx = f(x, args)
    var nfev = 1
    var njev = 0

    if not isfinite(fx):
        return RootResult[dtype](
            x, SolverInfo(SolverStatus.non_finite, 0, nfev, njev), "newton"
        )
    if fx == 0:
        return RootResult[dtype](
            x, SolverInfo(SolverStatus.converged, 0, nfev, njev), "newton"
        )

    for i in range(maxiter):
        var dfx = fprime(x, args)
        njev += 1
        if not isfinite(dfx):
            return RootResult[dtype](
                x, SolverInfo(SolverStatus.non_finite, i, nfev, njev), "newton"
            )
        if dfx == 0:
            return RootResult[dtype](
                x,
                SolverInfo(SolverStatus.zero_derivative, i, nfev, njev),
                "newton",
            )

        var step = fx / dfx
        var x_new = x - step
        if not isfinite(x_new):
            return RootResult[dtype](
                x, SolverInfo(SolverStatus.non_finite, i, nfev, njev), "newton"
            )
        var fx_new = f(x_new, args)
        nfev += 1

        if not isfinite(fx_new):
            return RootResult[dtype](
                x, SolverInfo(SolverStatus.non_finite, i, nfev, njev), "newton"
            )
        if abs(step) <= atol + rtol * abs(x_new) or fx_new == 0:
            return RootResult[dtype](
                x_new,
                SolverInfo(SolverStatus.converged, i + 1, nfev, njev),
                "newton",
            )

        x = x_new
        fx = fx_new

    return RootResult[dtype](
        x,
        SolverInfo(SolverStatus.max_iterations, maxiter, nfev, njev),
        "newton",
    )


def bisect[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
](
    f: F,
    args: Optional[List[Scalar[dtype]]],
    bracket: Tuple[Scalar[dtype], Scalar[dtype]],
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root using bisection.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.

    Args:
        f: Scalar objective function.
        args: Optional arguments forwarded to `f`.
        bracket: Bracketing interval `(a, b)` in either order.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] containing convergence and diagnostic fields.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """
    _validate_options["bisect"](atol, rtol, maxiter)
    _validate_bracket["bisect"](bracket)
    var lo: Scalar[dtype] = bracket[0]
    var hi: Scalar[dtype] = bracket[1]
    if lo > hi:
        lo, hi = hi, lo
    var flo = f(lo, args)
    var fhi = f(hi, args)
    var nfev = 2

    if flo == 0:
        return RootResult[dtype](
            lo, SolverInfo(SolverStatus.converged, 0, nfev, 0), "bisect"
        )
    if fhi == 0:
        return RootResult[dtype](
            hi, SolverInfo(SolverStatus.converged, 0, nfev, 0), "bisect"
        )
    if not isfinite(flo) or not isfinite(fhi):
        return RootResult[dtype](
            lo if isfinite(flo) else hi,
            SolverInfo(SolverStatus.non_finite, 0, nfev, 0),
            "bisect",
        )
    _validate_signs["bisect"](flo, fhi)

    for i in range(maxiter):
        var mid = lo / 2 + hi / 2
        var fmid = f(mid, args)
        nfev += 1

        if not isfinite(fmid):
            return RootResult[dtype](
                lo, SolverInfo(SolverStatus.non_finite, i, nfev, 0), "bisect"
            )
        if fmid == 0 or (hi - lo) / 2 <= atol + rtol * abs(mid):
            return RootResult[dtype](
                mid,
                SolverInfo(SolverStatus.converged, i + 1, nfev, 0),
                "bisect",
            )

        if (flo < 0) != (fmid < 0):
            hi = mid
        else:
            lo = mid
            flo = fmid

    return RootResult[dtype](
        lo / 2 + hi / 2,
        SolverInfo(SolverStatus.max_iterations, maxiter, nfev, 0),
        "bisect",
    )


def bisect[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
](
    f: F,
    bracket: Tuple[Scalar[dtype], Scalar[dtype]],
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root using bisection (args-free overload).

    For functions that do not need `args`: `f` takes only `x`, so extra
    parameters (if any) are captured directly from the enclosing scope
    instead of threaded through `args`. See the `args`-taking overload
    `bisect[dtype](f, args, bracket, ...)` for a function reused across
    call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.

    Args:
        f: Scalar objective function with signature `def(x) -> Scalar[dtype]`.
        bracket: Bracketing interval `(a, b)` in either order.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] containing convergence and diagnostic fields.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """

    def _with_args(
        x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
    ) {f} -> Scalar[dtype]:
        return f(x)

    return bisect[dtype](_with_args, None, bracket, atol, rtol, maxiter)


def brent[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
](
    f: F,
    args: Optional[List[Scalar[dtype]]],
    bracket: Tuple[Scalar[dtype], Scalar[dtype]],
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root using Brent's method.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.

    Args:
        f: Scalar objective function.
        args: Optional arguments forwarded to `f`.
        bracket: Bracketing interval `(a, b)`.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] containing convergence and diagnostic fields.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """
    _validate_options["brent"](atol, rtol, maxiter)
    _validate_bracket["brent"](bracket)
    var a: Scalar[dtype] = bracket[0]
    var b: Scalar[dtype] = bracket[1]
    var fa = f(a, args)
    var fb = f(b, args)
    var nfev = 2

    if fa == 0:
        return RootResult[dtype](
            a, SolverInfo(SolverStatus.converged, 0, nfev, 0), "brent"
        )
    if fb == 0:
        return RootResult[dtype](
            b, SolverInfo(SolverStatus.converged, 0, nfev, 0), "brent"
        )
    if not isfinite(fa) or not isfinite(fb):
        return RootResult[dtype](
            a if isfinite(fa) else b,
            SolverInfo(SolverStatus.non_finite, 0, nfev, 0),
            "brent",
        )
    _validate_signs["brent"](fa, fb)

    if abs(fa) < abs(fb):
        var tmp_x = a
        var tmp_f = fa
        a = b
        fa = fb
        b = tmp_x
        fb = tmp_f

    var c = a
    var fc = fa
    var d = b - a
    var mflag = True

    for i in range(maxiter):
        var tol1 = atol + rtol * abs(b)

        if fb == 0 or abs(b - c) <= tol1:
            return RootResult[dtype](
                b, SolverInfo(SolverStatus.converged, i, nfev, 0), "brent"
            )

        var s: Scalar[dtype]
        if fa != fc and fb != fc:
            # Inverse quadratic interpolation.
            s = (
                a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
            )
        else:
            # Secant step.
            s = b - fb * (b - a) / (fb - fa)

        var lo: Scalar[dtype]
        var hi: Scalar[dtype]
        if a < b:
            lo = (3 * a + b) / 4
            hi = b
        else:
            lo = b
            hi = (3 * a + b) / 4

        var bisect_condition = (
            (s < lo or s > hi)
            or (mflag and abs(s - b) >= abs(b - c) / 2)
            or (not mflag and abs(s - b) >= abs(c - d) / 2)
            or (mflag and abs(b - c) <= tol1)
            or (not mflag and abs(c - d) <= tol1)
        )
        if bisect_condition:
            s = a / 2 + b / 2
            mflag = True
        else:
            mflag = False

        if not isfinite(s):
            return RootResult[dtype](
                b, SolverInfo(SolverStatus.non_finite, i, nfev, 0), "brent"
            )
        var fs = f(s, args)
        nfev += 1

        if not isfinite(fs):
            return RootResult[dtype](
                b, SolverInfo(SolverStatus.non_finite, i, nfev, 0), "brent"
            )
        d = c
        c = b
        fc = fb

        if fs == 0:
            return RootResult[dtype](
                s, SolverInfo(SolverStatus.converged, i + 1, nfev, 0), "brent"
            )
        if (fa < 0) != (fs < 0):
            b = s
            fb = fs
        else:
            a = s
            fa = fs

        if abs(fa) < abs(fb):
            var tmp2_x = a
            var tmp2_f = fa
            a = b
            fa = fb
            b = tmp2_x
            fb = tmp2_f

    return RootResult[dtype](
        b, SolverInfo(SolverStatus.max_iterations, maxiter, nfev, 0), "brent"
    )


def brent[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
](
    f: F,
    bracket: Tuple[Scalar[dtype], Scalar[dtype]],
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root using Brent's method (args-free overload).

    For functions that do not need `args`: `f` takes only `x`, so extra
    parameters (if any) are captured directly from the enclosing scope
    instead of threaded through `args`. See the `args`-taking overload
    `brent[dtype](f, args, bracket, ...)` for a function reused across
    call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.

    Args:
        f: Scalar objective function with signature `def(x) -> Scalar[dtype]`.
        bracket: Bracketing interval `(a, b)`.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] containing convergence and diagnostic fields.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """

    def _with_args(
        x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
    ) {f} -> Scalar[dtype]:
        return f(x)

    return brent[dtype](_with_args, None, bracket, atol, rtol, maxiter)


def secant[
    dtype: DType,
    F: def(Scalar[dtype], Optional[List[Scalar[dtype]]]) -> Scalar[dtype],
](
    f: F,
    args: Optional[List[Scalar[dtype]]],
    x0: Scalar[dtype],
    x1: Scalar[dtype],
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root using the secant method.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.

    Args:
        f: Scalar objective function.
        args: Optional arguments forwarded to `f`.
        x0: First initial guess.
        x1: Second initial guess.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] containing convergence and diagnostic fields.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """
    _validate_options["secant"](atol, rtol, maxiter)
    if not isfinite(x0):
        raise InvalidArgumentError(
            "secant", "x0", String(x0), "a finite initial guess"
        )
    if not isfinite(x1):
        raise InvalidArgumentError(
            "secant", "x1", String(x1), "a finite initial guess"
        )
    var x_prev = x0
    var x_curr = x1
    var f_prev = f(x_prev, args)
    var f_curr = f(x_curr, args)
    var nfev = 2

    if f_prev == 0:
        return RootResult[dtype](
            x_prev, SolverInfo(SolverStatus.converged, 0, nfev, 0), "secant"
        )
    if f_curr == 0:
        return RootResult[dtype](
            x_curr, SolverInfo(SolverStatus.converged, 0, nfev, 0), "secant"
        )
    if not isfinite(f_prev) or not isfinite(f_curr):
        return RootResult[dtype](
            x_prev if isfinite(f_prev) else x_curr,
            SolverInfo(SolverStatus.non_finite, 0, nfev, 0),
            "secant",
        )

    for i in range(maxiter):
        if f_curr == f_prev:
            return RootResult[dtype](
                x_curr, SolverInfo(SolverStatus.stalled, i, nfev, 0), "secant"
            )

        var x_new = x_curr - f_curr * (x_curr - x_prev) / (f_curr - f_prev)
        if not isfinite(x_new):
            return RootResult[dtype](
                x_curr,
                SolverInfo(SolverStatus.non_finite, i, nfev, 0),
                "secant",
            )
        var f_new = f(x_new, args)
        nfev += 1

        if not isfinite(f_new):
            return RootResult[dtype](
                x_curr,
                SolverInfo(SolverStatus.non_finite, i, nfev, 0),
                "secant",
            )
        if abs(x_new - x_curr) <= atol + rtol * abs(x_new) or f_new == 0:
            return RootResult[dtype](
                x_new,
                SolverInfo(SolverStatus.converged, i + 1, nfev, 0),
                "secant",
            )

        x_prev = x_curr
        f_prev = f_curr
        x_curr = x_new
        f_curr = f_new

    return RootResult[dtype](
        x_curr,
        SolverInfo(SolverStatus.max_iterations, maxiter, nfev, 0),
        "secant",
    )


def secant[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
](
    f: F,
    x0: Scalar[dtype],
    x1: Scalar[dtype],
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root using the secant method (args-free overload).

    For functions that do not need `args`: `f` takes only `x`, so extra
    parameters (if any) are captured directly from the enclosing scope
    instead of threaded through `args`. See the `args`-taking overload
    `secant[dtype](f, args, x0, x1, ...)` for a function reused across
    call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.

    Args:
        f: Scalar objective function with signature `def(x) -> Scalar[dtype]`.
        x0: First initial guess.
        x1: Second initial guess.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] containing convergence and diagnostic fields.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """

    def _with_args(
        x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
    ) {f} -> Scalar[dtype]:
        return f(x)

    return secant[dtype](_with_args, None, x0, x1, atol, rtol, maxiter)


def newton[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
    FPrime: def(Scalar[dtype]) -> Scalar[dtype],
](
    f: F,
    fprime: FPrime,
    x0: Optional[Scalar[dtype]] = None,
    atol: Scalar[dtype] = 1e-8,
    rtol: Scalar[dtype] = 1e-8,
    maxiter: Int = 100,
) raises InvalidArgumentError -> RootResult[
    dtype
] where dtype.is_floating_point():
    """Finds a root using Newton-Raphson (args-free overload).

    For functions that do not need `args`: `f` and `fprime` take only `x`,
    so extra parameters (if any) are captured directly from the enclosing
    scope instead of threaded through `args`. See the `args`-taking
    overload `newton[dtype](f, fprime, args, x0=..., ...)` for functions
    reused across call sites with different `args` values.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `f`.
        FPrime: Inferred callable type of `fprime`.

    Args:
        f: Scalar objective function with signature `def(x) -> Scalar[dtype]`.
        fprime: Derivative of `f`, with the same signature.
        x0: Initial guess for Newton's method.
        atol: Absolute convergence tolerance.
        rtol: Relative convergence tolerance.
        maxiter: Maximum solver iterations.

    Returns:
        RootResult[dtype] containing convergence and diagnostic fields.

    Raises:
        InvalidArgumentError: If inputs violate the scalar solver requirements.
    """

    def _f_with_args(
        x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
    ) {f} -> Scalar[dtype]:
        return f(x)

    def _fprime_with_args(
        x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
    ) {fprime} -> Scalar[dtype]:
        return fprime(x)

    return newton[dtype](
        _f_with_args, _fprime_with_args, None, x0, atol, rtol, maxiter
    )
