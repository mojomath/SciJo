# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import sqrt
from std.testing import (
    assert_almost_equal,
    assert_equal,
    TestSuite,
)

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
import scijo as sj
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
    assert_equal(result.success, True)
    assert_equal(result.method, "bisect")

    var result2 = bisect[sj.f64](f[sj.f64], None, (0.0, 2.0))
    assert_almost_equal(result2.root, sqrt(2.0), atol=1e-8)
    assert_equal(result2.success, True)


def test_bisect_reversed_bracket() raises:
    def f[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
        return x * x - 2.0

    var forward = bisect[sj.f32](f[sj.f32], (Float32(0), Float32(2)), atol=1e-6)
    var reverse = root_scalar[sj.f32](
        f[sj.f32], bracket=(Float32(2), Float32(0)), atol=1e-6
    )
    assert_equal(reverse.success, True)
    assert_almost_equal(reverse.root, sqrt(Float32(2.0)), atol=1e-6)
    assert_equal(reverse.root, forward.root)
    assert_equal(reverse.nit, forward.nit)
    assert_equal(reverse.nfev, forward.nfev)


def test_bisect_reversed_endpoint() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x - 2.0

    var result = bisect[sj.f64](f[sj.f64], None, (2.0, 0.0))
    assert_equal(result.success, True)
    assert_equal(result.root, Float64(2.0))
    assert_equal(result.nit, 0)


def test_newton_exact_initial_root() raises:
    def f[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
        return x * x

    def fprime[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
        return 2.0 * x

    var result = root_scalar[sj.f32](f[sj.f32], fprime[sj.f32], x0=Float32(0))
    assert_equal(result.success, True)
    assert_equal(result.root, Float32(0.0))
    assert_equal(result.nit, 0)
    assert_equal(result.nfev, 1)


def test_newton_with_captured_coefficients() raises:
    var slope = Float64(3.0)
    var intercept = Float64(-6.0)

    def line(x: Float64) {slope, intercept} -> Float64:
        return slope * x + intercept

    def derivative(x: Float64) {slope} -> Float64:
        return slope

    var result = root_scalar[sj.f64](line, derivative, x0=1.0)
    assert_equal(result.success, True)
    assert_equal(result.root, Float64(2.0))
    assert_equal(result.nit, 1)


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
    assert_equal(result.success, False)
    assert_equal(result.nit, 0)
    assert_equal(result.message, "Derivative is zero; Newton's method stalled.")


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
    assert_equal(result.success, True)
    assert_equal(result.method, "newton")


def test_secant_basic() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x - 2.0

    var result = secant[sj.f64](f[sj.f64], None, 1.0, 2.0)
    assert_almost_equal(result.root, sqrt(2.0), atol=1e-8)
    assert_equal(result.success, True)
    assert_equal(result.method, "secant")


def test_brent_basic() raises:
    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x - 2.0

    var result = brent[sj.f64](f[sj.f64], None, (0.0, 2.0))
    assert_almost_equal(result.root, sqrt(2.0), atol=1e-8)
    assert_equal(result.success, True)
    assert_equal(result.method, "brent")

    var result2 = root_scalar[sj.f64, method="brent"](
        f[sj.f64], bracket=(0.0, 2.0)
    )
    assert_almost_equal(result2.root, sqrt(2.0), atol=1e-8)
    assert_equal(result2.success, True)
    assert_equal(result2.method, "brent")


def test_bisect_invalid_bracket_raises() raises:
    def g[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x + 1.0

    var raised = False
    try:
        var _ = bisect[sj.f64](g[sj.f64], None, (0.0, 1.0))
    except:
        raised = True
    assert_equal(
        raised, True, msg="Expected bisect to raise on invalid bracket."
    )


def test_root_results_fields() raises:
    """Verify RootResults carries all diagnostic fields."""

    def f[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x - 3.0

    var result = bisect[sj.f64](f[sj.f64], None, (0.0, 5.0))
    assert_almost_equal(result.root, 3.0, atol=1e-7)
    assert_equal(result.success, True)
    assert_equal(result.nit > 0, True)
    assert_equal(result.nfev > 0, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
