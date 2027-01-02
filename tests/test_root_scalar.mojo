# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import sqrt
from std.utils.numerics import nan
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_true,
    TestSuite,
)

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
import scijo as sj
from scijo.solver import SolverStatus
from scijo.optimize.root_scalar import (
    bisect,
    brent,
    newton,
    root_scalar,
    secant,
)


def test_bisect_root_scalar_basic() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x - 2.0

    var result = root_scalar[sj.f64](f[sj.f64], bracket=(0.0, 2.0))
    assert_almost_equal(result.root, sqrt(2.0), atol=1e-8)
    assert_equal(result.success(), True)
    assert_equal(result.method, "bisect")

    var result2 = bisect[sj.f64](f[sj.f64], None, (0.0, 2.0))
    assert_almost_equal(result2.root, sqrt(2.0), atol=1e-8)
    assert_equal(result2.success(), True)


def test_bisect_reversed_bracket() raises:
    def f[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
        return x * x - 2.0

    var forward = bisect[sj.f32](f[sj.f32], (Float32(0), Float32(2)), atol=1e-6)
    var reverse = root_scalar[sj.f32](
        f[sj.f32], bracket=(Float32(2), Float32(0)), atol=1e-6
    )
    assert_equal(reverse.success(), True)
    assert_almost_equal(reverse.root, sqrt(Float32(2.0)), atol=1e-6)
    assert_equal(reverse.root, forward.root)
    assert_equal(reverse.info.nit, forward.info.nit)
    assert_equal(reverse.info.nfev, forward.info.nfev)


def test_bisect_reversed_endpoint() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x - 2.0

    var result = bisect[sj.f64](f[sj.f64], None, (2.0, 0.0))
    assert_equal(result.success(), True)
    assert_equal(result.root, Float64(2.0))
    assert_equal(result.info.nit, 0)


def test_newton_exact_initial_root() raises:
    def f[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
        return x * x

    def fprime[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
        return 2.0 * x

    var result = root_scalar[sj.f32](f[sj.f32], fprime[sj.f32], x0=Float32(0))
    assert_equal(result.success(), True)
    assert_equal(result.root, Float32(0.0))
    assert_equal(result.info.nit, 0)
    assert_equal(result.info.nfev, 1)
    assert_equal(result.info.njev, 0)


def test_newton_with_captured_coefficients() raises:
    var slope = Float64(3.0)
    var intercept = Float64(-6.0)

    def line(x: Float64) {slope, intercept} -> Float64:
        return slope * x + intercept

    def derivative(x: Float64) {slope} -> Float64:
        return slope

    var result = root_scalar[sj.f64](line, derivative, x0=1.0)
    assert_equal(result.success(), True)
    assert_equal(result.root, Float64(2.0))
    assert_equal(result.info.nit, 1)
    assert_equal(result.info.nfev, 2)
    assert_equal(result.info.njev, 1)


def test_newton_zero_derivative_away_from_root() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x + 1.0

    def fprime[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return 2.0 * x

    var result = newton[sj.f64](f[sj.f64], fprime[sj.f64], None, x0=0.0)
    assert_equal(result.success(), False)
    assert_equal(result.info.nit, 0)
    assert_equal(result.info.status, SolverStatus.zero_derivative)
    assert_equal(result.info.nfev, 1)
    assert_equal(result.info.njev, 1)
    assert_equal(result.message(), "zero derivative")


def test_newton_basic() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x - 2.0

    def fprime[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return 2.0 * x

    var result = newton[sj.f64](
        f[sj.f64], fprime[sj.f64], None, x0=1.0, atol=1e-12, rtol=1e-12
    )
    assert_almost_equal(result.root, sqrt(2.0), atol=1e-10)
    assert_equal(result.success(), True)
    assert_equal(result.method, "newton")


def test_secant_basic() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x - 2.0

    var result = secant[sj.f64](f[sj.f64], None, 1.0, 2.0)
    assert_almost_equal(result.root, sqrt(2.0), atol=1e-8)
    assert_equal(result.success(), True)
    assert_equal(result.method, "secant")


def test_brent_basic() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x - 2.0

    var result = brent[sj.f64](f[sj.f64], None, (0.0, 2.0))
    assert_almost_equal(result.root, sqrt(2.0), atol=1e-8)
    assert_equal(result.success(), True)
    assert_equal(result.method, "brent")

    var result2 = root_scalar[sj.f64, method="brent"](
        f[sj.f64], bracket=(0.0, 2.0)
    )
    assert_almost_equal(result2.root, sqrt(2.0), atol=1e-8)
    assert_equal(result2.success(), True)
    assert_equal(result2.method, "brent")


def test_bisect_invalid_bracket_raises() raises:
    def g[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x + 1.0

    try:
        var _ = bisect[sj.f64](g[sj.f64], None, (0.0, 1.0))
    except e:
        assert_equal(e.location.or_else(""), "bisect")
        assert_true("bracket" in e.message)
        return
    raise Error("Expected an invalid bracket error")


def test_validation_precedes_objective() raises:
    var calls = 0

    def f(x: Float64) {mut calls} -> Float64:
        calls += 1
        return x

    def derivative(x: Float64) -> Float64:
        return 1

    for i in range(6):
        try:
            if i == 0:
                _ = root_scalar[sj.f64](f, bracket=(-1.0, 1.0), maxiter=0)
            elif i == 1:
                _ = brent[sj.f64](f, (-1.0, 1.0), atol=-1.0)
            elif i == 2:
                _ = secant[sj.f64](f, 0.0, 1.0, rtol=nan[sj.f64]())
            elif i == 3:
                _ = newton[sj.f64](f, derivative, x0=1.0, atol=0.0, rtol=0.0)
            elif i == 4:
                _ = root_scalar[sj.f64, method="secant"](f, x0=1.0)
            else:
                _ = bisect[sj.f64](f, (nan[sj.f64](), 1.0))
        except e:
            var names: List[String] = [
                "maxiter",
                "atol",
                "rtol",
                "atol, rtol",
                "x1",
                "bracket",
            ]
            assert_true(names[i] in e.message)
            continue
        raise Error("Expected validation to reject the input")
    assert_equal(calls, 0)


def test_iteration_limit_returns_estimate() raises:
    def f(x: Float64) -> Float64:
        return x * x - 2

    var result = bisect[sj.f64](f, (0.0, 2.0), maxiter=1, rtol=0.0)
    assert_equal(result.info.status, SolverStatus.max_iterations)
    assert_equal(result.success(), False)
    assert_equal(result.root, Float64(1.5))
    assert_equal(result.info.nit, 1)
    assert_equal(result.info.nfev, 3)
    assert_equal(result.info.njev, 0)


def test_brent_last_step_converges() raises:
    def f(x: Float64) -> Float64:
        return x - 1

    var result = brent[sj.f64](f, (0.0, 2.0), maxiter=1, atol=0.0)
    assert_equal(result.info.status, SolverStatus.converged)
    assert_equal(result.info.nit, 1)
    assert_equal(result.info.nfev, 3)
    assert_equal(result.root, Float64(1))


def test_secant_stall() raises:
    def f(x: Float64) -> Float64:
        return 1

    var result = secant[sj.f64](f, 0.0, 1.0)
    assert_equal(result.info.status, SolverStatus.stalled)
    assert_equal(result.info.nit, 0)
    assert_equal(result.info.nfev, 2)
    assert_equal(result.success(), False)


def test_non_finite_objective() raises:
    def f(x: Float64) -> Float64:
        return nan[sj.f64]() if x == 0 else x

    var result = bisect[sj.f64](f, (-1.0, 1.0))
    assert_equal(result.info.status, SolverStatus.non_finite)
    assert_equal(result.info.nit, 0)
    assert_equal(result.info.nfev, 3)
    assert_equal(result.success(), False)


def test_exact_endpoint_takes_priority() raises:
    def f(x: Float64) -> Float64:
        return 0 if x == 0 else nan[sj.f64]()

    var result = brent[sj.f64](f, (0.0, 1.0))
    assert_equal(result.info.status, SolverStatus.converged)
    assert_equal(result.root, Float64(0))


def test_root_results_fields() raises:
    """Verify RootResults carries all diagnostic fields."""

    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x - 3.0

    var result = bisect[sj.f64](f[sj.f64], None, (0.0, 5.0))
    assert_almost_equal(result.root, 3.0, atol=1e-7)
    assert_equal(result.success(), True)
    assert_equal(result.info.nit > 0, True)
    assert_equal(result.info.nfev > 0, True)
    assert_equal(result.message(), "converged")
    assert_equal("status=converged" in String(result), True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
