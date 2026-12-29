"""
Tests for multi-dimensional minimization (scijo.optimize.minimize).

To run: `mojo run -I . tests/test_minimize.mojo` from the project root directory.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nan
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_true,
    TestSuite,
)

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
import numojo as nm

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
import scijo as sj
from scijo.optimize import (
    BFGSOptions,
    CGOptions,
    LBFGSBOptions,
    NelderMeadOptions,
    PowellOptions,
    minimize,
)


def test_minimize_quadratic_bowl() raises:
    """F(x, y) = (x - 3)^2 + (y + 1)^2, minimum at (3, -1)."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = x.item(0) - 3.0
        var b = x.item(1) + 1.0
        return a * a + b * b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = minimize[sj.f64](
        f[sj.f64], x0, options=NelderMeadOptions(xatol=1e-8, fatol=1e-10)
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 3.0, atol=1e-4)
    assert_almost_equal(result.x.item(1), -1.0, atol=1e-4)
    assert_almost_equal(result.fun, 0.0, atol=1e-6)
    assert_equal(result.method, "Nelder-Mead")


def test_minimize_rosenbrock() raises:
    """Classic Rosenbrock banana function, minimum at (1, 1)."""

    def rosenbrock[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = 1.0 - x.item(0)
        var b = x.item(1) - x.item(0) * x.item(0)
        return a * a + 100.0 * b * b

    var x0 = nm.fromstring[sj.f64]("[-1.2, 1.0]")
    var result = minimize[sj.f64](
        rosenbrock[sj.f64], x0, options=NelderMeadOptions(maxiter=2000)
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 1.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), 1.0, atol=1e-3)


def test_minimize_with_args() raises:
    """F(x) = a * ||x||^2, with `a` threaded through `args`."""

    def scaled_sphere[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = args.value()[0]
        return a * (x.item(0) * x.item(0) + x.item(1) * x.item(1))

    var x0 = nm.fromstring[sj.f64]("[1, 1]")
    var arglist: List[Scalar[sj.f64]] = [2.0]
    var result = minimize[sj.f64](scaled_sphere[sj.f64], x0, args=arglist^)
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 0.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), 0.0, atol=1e-3)


def test_minimize_args_free_overload() raises:
    """The args-free overload captures its coefficient from the closure."""
    var scale: Scalar[sj.f64] = 5.0

    def scaled_sphere(x: nm.NDArray[sj.f64]) raises {scale} -> Float64:
        return scale * (x.item(0) * x.item(0) + x.item(1) * x.item(1))

    var x0 = nm.fromstring[sj.f64]("[2, -2]")
    var result = minimize[sj.f64](scaled_sphere, x0)
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 0.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), 0.0, atol=1e-3)


def test_minimize_empty_x0_raises() raises:
    """An empty initial guess should raise, not misbehave."""

    def f[dtype: DType](x: nm.NDArray[dtype]) raises -> Scalar[dtype]:
        return Scalar[dtype](0.0)

    var x0 = nm.zeros[sj.f64](nm.Shape(0))
    var raised = False
    try:
        _ = minimize[sj.f64](f[sj.f64], x0)
    except:
        raised = True
    assert_true(raised, "Should raise error for an empty x0")


def test_minimize_bfgs_quadratic_bowl() raises:
    """F(x, y) = (x - 3)^2 + (y + 1)^2, minimum at (3, -1)."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = x.item(0) - 3.0
        var b = x.item(1) + 1.0
        return a * a + b * b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = minimize[sj.f64, method="BFGS"](f[sj.f64], x0)
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 3.0, atol=1e-4)
    assert_almost_equal(result.x.item(1), -1.0, atol=1e-4)
    assert_almost_equal(result.fun, 0.0, atol=1e-6)
    assert_equal(result.method, "BFGS")


def test_minimize_bfgs_rosenbrock() raises:
    """Classic Rosenbrock banana function, minimum at (1, 1)."""

    def rosenbrock[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = 1.0 - x.item(0)
        var b = x.item(1) - x.item(0) * x.item(0)
        return a * a + 100.0 * b * b

    var x0 = nm.fromstring[sj.f64]("[-1.2, 1.0]")
    var result = minimize[sj.f64, method="BFGS"](
        rosenbrock[sj.f64], x0, options=BFGSOptions(maxiter=200)
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 1.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), 1.0, atol=1e-3)


def test_minimize_cg_quadratic_bowl() raises:
    """F(x, y) = (x - 3)^2 + (y + 1)^2, minimum at (3, -1)."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = x.item(0) - 3.0
        var b = x.item(1) + 1.0
        return a * a + b * b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = minimize[sj.f64, method="CG"](f[sj.f64], x0)
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 3.0, atol=1e-4)
    assert_almost_equal(result.x.item(1), -1.0, atol=1e-4)
    assert_almost_equal(result.fun, 0.0, atol=1e-6)
    assert_equal(result.method, "CG")


def test_minimize_cg_backtracking_diagnostics() raises:
    var calls = 0

    def sphere(x: nm.NDArray[sj.f64]) raises {mut calls} -> Float64:
        calls += 1
        return 4.0 * (x.item(0) * x.item(0) + x.item(1) * x.item(1))

    var x0 = nm.fromstring[sj.f64]("[1, -2]")
    var result = minimize[sj.f64, method="CG"](
        sphere, x0, options=CGOptions(fd_step=0.0009765625)
    )
    assert_true(result.success)
    assert_equal(result.x.item(0), Float64(0))
    assert_equal(result.x.item(1), Float64(0))
    assert_equal(result.fun, Float64(0))
    assert_equal(result.nit, 1)
    # Initial evaluation, two central-difference gradients, and four trials.
    assert_equal(result.nfev, 13)
    assert_equal(calls, result.nfev)


def test_minimize_bfgs_with_args() raises:
    """F(x) = a * ||x||^2, with `a` threaded through `args`."""

    def scaled_sphere[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = args.value()[0]
        return a * (x.item(0) * x.item(0) + x.item(1) * x.item(1))

    var x0 = nm.fromstring[sj.f64]("[1, 1]")
    var arglist: List[Scalar[sj.f64]] = [2.0]
    var result = minimize[sj.f64, method="BFGS"](
        scaled_sphere[sj.f64], x0, args=arglist^
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 0.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), 0.0, atol=1e-3)


def test_minimize_bfgs_args_free_overload() raises:
    """The args-free overload captures its coefficient from the closure."""
    var scale: Scalar[sj.f64] = 5.0

    def scaled_sphere(x: nm.NDArray[sj.f64]) raises {scale} -> Float64:
        return scale * (x.item(0) * x.item(0) + x.item(1) * x.item(1))

    var x0 = nm.fromstring[sj.f64]("[2, -2]")
    var result = minimize[sj.f64, method="BFGS"](scaled_sphere, x0)
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 0.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), 0.0, atol=1e-3)


def test_minimize_powell_quadratic_bowl() raises:
    """F(x, y) = (x - 3)^2 + (y + 1)^2, minimum at (3, -1)."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = x.item(0) - 3.0
        var b = x.item(1) + 1.0
        return a * a + b * b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = minimize[sj.f64, method="Powell"](f[sj.f64], x0)
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 3.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), -1.0, atol=1e-3)
    assert_almost_equal(result.fun, 0.0, atol=1e-5)
    assert_equal(result.method, "Powell")


def test_minimize_powell_rosenbrock() raises:
    """Classic Rosenbrock banana function, minimum at (1, 1)."""

    def rosenbrock[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = 1.0 - x.item(0)
        var b = x.item(1) - x.item(0) * x.item(0)
        return a * a + 100.0 * b * b

    var x0 = nm.fromstring[sj.f64]("[-1.2, 1.0]")
    var result = minimize[sj.f64, method="Powell"](
        rosenbrock[sj.f64], x0, options=PowellOptions(maxiter=500)
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 1.0, atol=1e-2)
    assert_almost_equal(result.x.item(1), 1.0, atol=1e-2)


def test_minimize_powell_with_bounds() raises:
    """The unconstrained minimum (3, -1) lies outside [0, 2] x [-5, 5];
    the bounded minimizer should instead land on the x=2 boundary.
    """

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        if x.item(0) < 0 or x.item(0) > 2 or abs(x.item(1)) > 5:
            raise Error("Objective evaluated outside its bounds")
        var a = x.item(0) - 3.0
        var b = x.item(1) + 1.0
        return a * a + b * b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var lo = nm.fromstring[sj.f64]("[0, -5]")
    var hi = nm.fromstring[sj.f64]("[2, 5]")
    var result = minimize[sj.f64, method="Powell"](
        f[sj.f64], x0, bounds=(lo^, hi^)
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 2.0, atol=1e-2)
    assert_almost_equal(result.x.item(1), -1.0, atol=1e-2)


def test_minimize_lbfgsb_quadratic_bowl() raises:
    """F(x, y) = (x - 3)^2 + (y + 1)^2, minimum at (3, -1)."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = x.item(0) - 3.0
        var b = x.item(1) + 1.0
        return a * a + b * b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = minimize[sj.f64, method="L-BFGS-B"](f[sj.f64], x0)
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 3.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), -1.0, atol=1e-3)
    assert_almost_equal(result.fun, 0.0, atol=1e-5)
    assert_equal(result.method, "L-BFGS-B")


def test_minimize_lbfgsb_rosenbrock() raises:
    """Classic Rosenbrock banana function, minimum at (1, 1)."""

    def rosenbrock[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = 1.0 - x.item(0)
        var b = x.item(1) - x.item(0) * x.item(0)
        return a * a + 100.0 * b * b

    var x0 = nm.fromstring[sj.f64]("[-1.2, 1.0]")
    var result = minimize[sj.f64, method="L-BFGS-B"](
        rosenbrock[sj.f64], x0, options=LBFGSBOptions(maxiter=2000)
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 1.0, atol=1e-2)
    assert_almost_equal(result.x.item(1), 1.0, atol=1e-2)


def test_minimize_lbfgsb_with_bounds() raises:
    """The unconstrained minimum (3, -1) lies outside [0, 2] x [-5, 5];
    the bounded minimizer should instead land on the x=2 boundary.
    """

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        if x.item(0) < 0 or x.item(0) > 2 or abs(x.item(1)) > 5:
            raise Error("Objective evaluated outside its bounds")
        var a = x.item(0) - 3.0
        var b = x.item(1) + 1.0
        return a * a + b * b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var lo = nm.fromstring[sj.f64]("[0, -5]")
    var hi = nm.fromstring[sj.f64]("[2, 5]")
    var result = minimize[sj.f64, method="L-BFGS-B"](
        f[sj.f64], x0, bounds=(lo^, hi^)
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 2.0, atol=1e-2)
    assert_almost_equal(result.x.item(1), -1.0, atol=1e-2)


def test_minimize_powell_with_args() raises:
    """F(x) = a * ||x||^2, with `a` threaded through `args`."""

    def scaled_sphere[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> Scalar[dtype]:
        var a = args.value()[0]
        return a * (x.item(0) * x.item(0) + x.item(1) * x.item(1))

    var x0 = nm.fromstring[sj.f64]("[1, 1]")
    var arglist: List[Scalar[sj.f64]] = [2.0]
    var result = minimize[sj.f64, method="Powell"](
        scaled_sphere[sj.f64], x0, args=arglist^
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 0.0, atol=1e-3)
    assert_almost_equal(result.x.item(1), 0.0, atol=1e-3)


def _unexpected_objective(x: nm.NDArray[sj.f64]) raises -> Float64:
    raise Error("Objective evaluated before validation")


def _check_unsupported_bounds[method: String]() raises:
    var x0 = nm.fromstring[sj.f64]("[1]")
    var lo = nm.fromstring[sj.f64]("[0]")
    var hi = nm.fromstring[sj.f64]("[2]")
    try:
        _ = minimize[sj.f64, method=method](
            _unexpected_objective, x0, bounds=(lo^, hi^)
        )
    except e:
        assert_true(method + " does not support bounds" in String(e))
        return
    raise Error("Expected unsupported bounds to raise")


def test_minimize_unsupported_bounds() raises:
    _check_unsupported_bounds["BFGS"]()
    _check_unsupported_bounds["CG"]()
    _check_unsupported_bounds["Nelder-Mead"]()


def test_minimize_invalid_options_before_objective() raises:
    var x0 = nm.fromstring[sj.f64]("[1]")
    var expected: List[String] = [
        "maxiter",
        "xatol",
        "fatol",
        "gtol",
        "fd_step",
        "initial_step",
        "bounds must match",
        "lo <= hi",
        "x0",
    ]
    for i in range(len(expected)):
        try:
            if i == 0:
                _ = minimize[sj.f64](
                    _unexpected_objective,
                    x0,
                    options=NelderMeadOptions(maxiter=-1),
                )
            elif i == 1:
                _ = minimize[sj.f64](
                    _unexpected_objective,
                    x0,
                    options=NelderMeadOptions(xatol=-1),
                )
            elif i == 2:
                _ = minimize[sj.f64, method="Powell"](
                    _unexpected_objective,
                    x0,
                    options=PowellOptions(fatol=nan[sj.f64]()),
                )
            elif i == 3:
                _ = minimize[sj.f64, method="BFGS"](
                    _unexpected_objective, x0, options=BFGSOptions(gtol=-1)
                )
            elif i == 4:
                _ = minimize[sj.f64, method="CG"](
                    _unexpected_objective, x0, options=CGOptions(fd_step=0)
                )
            elif i == 5:
                _ = minimize[sj.f64](
                    _unexpected_objective,
                    x0,
                    options=NelderMeadOptions(initial_step=0),
                )
            elif i == 6:
                var lo = nm.fromstring[sj.f64]("[0, 0]")
                _ = minimize[sj.f64, method="L-BFGS-B"](
                    _unexpected_objective, x0, bounds=(lo^, x0.copy())
                )
            elif i == 7:
                var hi = nm.fromstring[sj.f64]("[0]")
                _ = minimize[sj.f64, method="Powell"](
                    _unexpected_objective, x0, bounds=(x0.copy(), hi^)
                )
            else:
                var matrix = nm.fromstring[sj.f64]("[[1, 2]]")
                _ = minimize[sj.f64](_unexpected_objective, matrix)
        except e:
            assert_true(expected[i] in String(e))
            continue
        raise Error("Expected invalid " + expected[i])


def _check_nonfinite[method: String]() raises:
    def invalid(x: nm.NDArray[sj.f64]) raises -> Float64:
        return nan[sj.f64]()

    var x0 = nm.fromstring[sj.f64]("[1]")
    var result = minimize[sj.f64, method=method](invalid, x0)
    assert_equal(result.success, False)
    assert_true("non-finite" in result.message)
    assert_equal(result.nit, 0)
    assert_equal(result.nfev, 1)


def test_minimize_nonfinite_objective() raises:
    _check_nonfinite["Nelder-Mead"]()
    _check_nonfinite["Powell"]()
    _check_nonfinite["BFGS"]()
    _check_nonfinite["CG"]()
    _check_nonfinite["L-BFGS-B"]()


def test_minimize_typed_float32_options() raises:
    def quadratic(x: nm.NDArray[DType.float32]) raises -> Float32:
        var delta = x.item(0) - 3.0
        return delta * delta

    var x0 = nm.fromstring[DType.float32]("[1]")
    var loose = minimize[DType.float32, method="bfgs"](
        quadratic, x0, options=BFGSOptions(gtol=10.0, fd_step=1e-3)
    )
    assert_true(loose.success)
    assert_equal(loose.nit, 0)
    assert_equal(loose.method, "BFGS")

    var tight = minimize[DType.float32, method="bfgs"](
        quadratic, x0, options=BFGSOptions(gtol=1e-4, fd_step=1e-3)
    )
    assert_true(tight.success)
    assert_almost_equal(tight.x.item(0), Float32(3.0), atol=1e-4)


def test_minimize_rejects_fd_step_underflow() raises:
    def unexpected(x: nm.NDArray[DType.float32]) raises -> Float32:
        raise Error("objective must not be called")

    var x0 = nm.fromstring[DType.float32]("[1]")
    try:
        _ = minimize[DType.float32, method="CG"](
            unexpected, x0, options=CGOptions(fd_step=1e-100)
        )
    except e:
        assert_true("fd_step must be finite and positive" in String(e))
        return
    raise Error("Expected invalid fd_step")


def test_minimize_failed_line_search() raises:
    # The asymmetric jump gives a nonzero finite difference at the minimum.
    def jump(x: nm.NDArray[sj.f64]) raises -> Float64:
        if x.item(0) == 0:
            return 0
        return 1 if x.item(0) < 0 else 2

    var x0 = nm.fromstring[sj.f64]("[0]")
    var result = minimize[sj.f64, method="BFGS"](jump, x0)
    assert_equal(result.success, False)
    assert_equal(result.message, "line search stalled")
    assert_equal(result.nit, 0)
    assert_equal(result.x.item(0), Float64(0))
    assert_equal(result.fun, Float64(0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
