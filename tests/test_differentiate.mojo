# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    cos,
    exp,
    sin,
)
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
from numojo.core import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
import scijo as sj
from scijo.differentiate import (
    derivative,
    hessian,
    jacobian,
)


def constant_function[
    dtype: DType
](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
    """
    F(x) = 5, f'(x) = 0.
    """
    return 5.0


def linear_function[
    dtype: DType
](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
    """
    F(x) = 3x + 2, f'(x) = 3.
    """
    return 3.0 * x + 2.0


def quadratic_function[
    dtype: DType
](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
    """
    F(x) = 2x^2 + 3x + 1, f'(x) = 4x + 3.
    """
    return 2.0 * x * x + 3.0 * x + 1.0


def cubic_function[
    dtype: DType
](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
    """
    F(x) = x^3 - 2x^2 + x - 5, f'(x) = 3x^2 - 4x + 1.
    """
    return x * x * x - 2.0 * x * x + x - 5.0


def sin_function[
    dtype: DType
](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    """
    F(x) = sin(x), f'(x) = cos(x).
    """
    return sin(x)


def cos_function[
    dtype: DType
](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    """
    F(x) = cos(x), f'(x) = -sin(x).
    """
    return cos(x)


def exp_function[
    dtype: DType
](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    """
    F(x) = e^x, f'(x) = e^x.
    """
    return exp(x)


def parameterized_function[
    dtype: DType
](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
    """
    F(x) = a*x^2 + b*x + c, f'(x) = 2*a*x + b.
    """
    var a = args.value()[0]
    var b = args.value()[1]
    var c = args.value()[2]
    return a * x * x + b * x + c


def test_basic_derivatives() raises:
    """Test derivatives of basic polynomial functions."""

    # Test constant function: F(x) = 5, f'(x) = 0
    var result_const = derivative[DType.float64, step_direction=0](
        constant_function[DType.float64], x0=2.0, args=None
    )
    assert_true(
        result_const.success, "Constant function derivative should converge"
    )
    assert_almost_equal(
        result_const.df,
        0.0,
        atol=1e-8,
        msg="Derivative of constant should be 0",
    )

    # Test linear function: F(x) = 3x + 2, f'(x) = 3
    var result_linear = derivative[DType.float64, step_direction=0](
        linear_function[DType.float64], x0=1.5, args=None
    )
    assert_true(
        result_linear.success, "Linear function derivative should converge"
    )
    assert_almost_equal(
        result_linear.df, 3.0, atol=1e-8, msg="Derivative of 3x + 2 should be 3"
    )

    # Test quadratic function: F(x) = 2x^2 + 3x + 1, f'(x) = 4x + 3
    var x_quad = 2.0
    var expected_quad = 4.0 * x_quad + 3.0
    var result_quad = derivative[DType.float64, step_direction=0](
        quadratic_function[DType.float64], x0=x_quad, args=None
    )
    assert_true(
        result_quad.success, "Quadratic function derivative should converge"
    )
    assert_almost_equal(
        result_quad.df,
        expected_quad,
        atol=1e-6,
        msg="Derivative of 2x^2 + 3x + 1 at x=2 should be 11",
    )


def test_derivative_captures_coefficient() raises:
    var coefficient = Float32(3)

    def f(x: Float32) {coefficient} -> Float32:
        return coefficient * x * x

    var result = derivative[sj.f32](f, Float32(2), order=2)
    assert_true(result.success)
    assert_almost_equal(result.df, Float32(12), atol=1e-5)


def test_jacobian_captures_vector() raises:
    var weights = nm.fromstring[sj.f64]("[2.0, -3.0]")

    def f(x: NDArray[sj.f64]) raises {weights} -> NDArray[sj.f64]:
        return weights * x

    var x = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var J = jacobian[sj.f64](f, x)
    assert_almost_equal(J.item(0, 0), 2.0, atol=1e-8)
    assert_almost_equal(J.item(1, 1), -3.0, atol=1e-8)
    assert_almost_equal(J.item(0, 1), 0.0, atol=1e-8)
    assert_almost_equal(J.item(1, 0), 0.0, atol=1e-8)


def test_cubic_derivatives() raises:
    """Test derivative of cubic function."""

    # Test cubic function: F(x) = x^3 - 2x^2 + x - 5, f'(x) = 3x^2 - 4x + 1
    var test_points: List[Float64] = [0.0, 1.0, -1.0, 2.5]

    for i in range(len(test_points)):
        var x = test_points[i]
        var expected = 3.0 * x * x - 4.0 * x + 1.0
        var result = derivative[DType.float64, step_direction=0](
            cubic_function[DType.float64], x0=x, args=None
        )
        assert_true(result.success, "Cubic function derivative should converge")
        assert_almost_equal(
            result.df,
            expected,
            atol=1e-5,
            msg="Cubic derivative should match analytical result",
        )


def test_trigonometric_derivatives() raises:
    """Test derivatives of trigonometric functions."""

    # Test sin(x): f'(x) = cos(x)
    var x_sin = 0.5
    var expected_sin = cos(x_sin)
    var result_sin = derivative[DType.float64, step_direction=0](
        sin_function[DType.float64], x0=x_sin, args=None, order=6
    )
    assert_true(result_sin.success, "Sin function derivative should converge")
    assert_almost_equal(
        result_sin.df,
        expected_sin,
        atol=1e-6,
        msg="Derivative of sin(x) should be cos(x)",
    )

    # Test cos(x): f'(x) = -sin(x)
    var x_cos = 1.0
    var expected_cos = -sin(x_cos)
    var result_cos = derivative[DType.float64, step_direction=0](
        cos_function[DType.float64], x0=x_cos, args=None, order=6
    )
    assert_true(result_cos.success, "Cos function derivative should converge")
    assert_almost_equal(
        result_cos.df,
        expected_cos,
        atol=1e-6,
        msg="Derivative of cos(x) should be -sin(x)",
    )


def test_exponential_derivative() raises:
    """Test derivative of exponential function."""

    # Test exp(x): f'(x) = exp(x)
    var x_exp = 1.0
    var expected_exp = exp(x_exp)
    var result_exp = derivative[DType.float64, step_direction=0](
        exp_function[DType.float64], x0=x_exp, args=None, order=6
    )
    assert_true(result_exp.success, "Exp function derivative should converge")
    assert_almost_equal(
        result_exp.df,
        expected_exp,
        atol=1e-5,
        msg="Derivative of exp(x) should be exp(x)",
    )


def test_parameterized_function() raises:
    """Test derivative with function parameters."""

    # Test F(x) = a*x^2 + b*x + c with a=2, b=5, c=3
    # f'(x) = 2*a*x + b = 4*x + 5
    var args: List[Scalar[DType.float64]] = [2.0, 5.0, 3.0]
    var x_param = 1.5
    var expected_param = 4.0 * x_param + 5.0  # = 11.0
    var result_param = derivative[DType.float64, step_direction=0](
        parameterized_function[DType.float64], x0=x_param, args=args^
    )
    assert_true(
        result_param.success,
        "Parameterized function derivative should converge",
    )
    assert_almost_equal(
        result_param.df,
        expected_param,
        atol=1e-6,
        msg="Derivative of parameterized function should match expected value",
    )


def test_different_step_directions() raises:
    """Test different finite difference methods (central, forward, backward)."""

    var x_test = 1.0
    var expected = 4.0 * x_test + 3.0

    # Central differences
    var result_central = derivative[DType.float64, step_direction=0](
        quadratic_function[DType.float64], x0=x_test, args=None
    )
    assert_true(result_central.success, "Central difference should converge")
    assert_almost_equal(
        result_central.df,
        expected,
        atol=1e-8,
        msg="Central difference should be most accurate",
    )

    # Forward differences
    var result_forward = derivative[DType.float64, step_direction=1](
        quadratic_function[DType.float64],
        x0=x_test,
        args=None,
        order=6,
        max_iter=50,
    )
    assert_true(result_forward.success, "Forward difference should converge")
    assert_almost_equal(
        result_forward.df,
        expected,
        atol=1e-5,
        msg="Forward difference should be reasonably accurate",
    )

    # Backward differences
    var result_backward = derivative[DType.float64, step_direction=-1](
        quadratic_function[DType.float64],
        x0=x_test,
        args=None,
        order=6,
        max_iter=50,
    )
    assert_true(result_backward.success, "Backward difference should converge")
    assert_almost_equal(
        result_backward.df,
        expected,
        atol=1e-5,
        msg="Backward difference should be reasonably accurate",
    )


def test_different_orders() raises:
    """Test different accuracy orders."""

    var x_test = 0.5
    var expected = 4.0 * x_test + 3.0

    var orders: List[Int] = [2, 4, 6, 8]

    for i in range(len(orders)):
        var order = orders[i]
        var result = derivative[DType.float64, step_direction=0](
            quadratic_function[DType.float64], x0=x_test, args=None, order=order
        )
        assert_true(result.success, "Higher order should converge")
        assert_almost_equal(
            result.df,
            expected,
            atol=1e-4,
            msg="Higher order should give accurate result",
        )


def test_tolerance_settings() raises:
    """Test different tolerance settings."""

    var x_test = 1.0
    var expected = 4.0 * x_test + 3.0

    var result_strict = derivative[DType.float64, step_direction=0](
        quadratic_function[DType.float64],
        x0=x_test,
        args=None,
        atol=1e-10,
        rtol=1e-10,
    )
    assert_almost_equal(
        result_strict.df,
        expected,
        atol=1e-8,
        msg="Strict tolerance should give accurate result",
    )

    var result_loose = derivative[DType.float64, step_direction=0](
        quadratic_function[DType.float64],
        x0=x_test,
        args=None,
        atol=1e-3,
        rtol=1e-3,
    )
    assert_almost_equal(
        result_loose.df,
        expected,
        atol=1e-2,
        msg="Loose tolerance should still give reasonable result",
    )


def test_convergence_properties() raises:
    """Test convergence properties and diagnostic information."""

    var result = derivative[DType.float64, step_direction=0](
        quadratic_function[DType.float64], x0=1.0, args=None, max_iter=5
    )

    assert_true(result.nit > 0, "Number of iterations should be positive")
    assert_true(
        result.nfev > 0, "Number of function evaluations should be positive"
    )
    assert_almost_equal(
        result.x, 1.0, msg="Evaluation point should be preserved"
    )
    assert_true(result.error >= 0.0, "Error estimate should be non-negative")


def test_error_conditions() raises:
    """Test error conditions and invalid parameters."""

    var raised = False
    try:
        var _ = derivative[DType.float64, step_direction=5](
            quadratic_function[DType.float64], x0=1.0, args=None
        )
    except:
        raised = True
    assert_true(raised, "Invalid step direction should raise an error")


def test_step_size_parameters() raises:
    """Test different step size parameters."""

    var x_test = 1.0
    var expected = 4.0 * x_test + 3.0  # = 7.0

    var step_sizes: List[Float64] = [0.1, 0.5, 1.0]

    for i in range(len(step_sizes)):
        var step = step_sizes[i]
        var result = derivative[DType.float64, step_direction=0](
            quadratic_function[DType.float64],
            x0=x_test,
            args=None,
            initial_step=step,
        )
        assert_true(result.success, "Different initial step sizes should work")
        assert_almost_equal(
            result.df,
            expected,
            atol=1e-5,
            msg="Result should be consistent across step sizes",
        )

    var factors: List[Float64] = [1.5, 2.0, 3.0]

    for i in range(len(factors)):
        var factor = factors[i]
        var result = derivative[DType.float64, step_direction=0](
            quadratic_function[DType.float64],
            x0=x_test,
            args=None,
            step_factor=factor,
        )
        assert_true(result.success, "Different step factors should work")
        assert_almost_equal(
            result.df,
            expected,
            atol=1e-5,
            msg="Result should be consistent across step factors",
        )


def test_hessian_quadratic() raises:
    """Hessian of x^2 + y^2 is the identity scaled by 2."""

    def f[
        dtype: DType
    ](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> Scalar[
        dtype
    ]:
        return x.item(0) * x.item(0) + x.item(1) * x.item(1)

    var x = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var H = hessian[sj.f64](f[sj.f64], x)

    assert_almost_equal(H.item(0), 2.0, atol=1e-6, msg="H[0,0]")
    assert_almost_equal(H.item(1), 0.0, atol=1e-6, msg="H[0,1]")
    assert_almost_equal(H.item(2), 0.0, atol=1e-6, msg="H[1,0]")
    assert_almost_equal(H.item(3), 2.0, atol=1e-6, msg="H[1,1]")


def test_hessian_cross_term() raises:
    """Hessian of x*y has off-diagonal 1 and diagonal 0."""

    def f[
        dtype: DType
    ](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> Scalar[
        dtype
    ]:
        return x.item(0) * x.item(1)

    var x = nm.fromstring[sj.f64]("[1.0, 1.0]")
    var H = hessian[sj.f64](f[sj.f64], x)

    assert_almost_equal(H.item(0), 0.0, atol=1e-5, msg="H[0,0]")
    assert_almost_equal(H.item(1), 1.0, atol=1e-5, msg="H[0,1]")
    assert_almost_equal(H.item(2), 1.0, atol=1e-5, msg="H[1,0]")
    assert_almost_equal(H.item(3), 0.0, atol=1e-5, msg="H[1,1]")


def test_hessian_cubic() raises:
    """Hessian of x^3 + y^3: diagonal = 6x, 6y; off-diagonal = 0."""

    def f[
        dtype: DType
    ](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> Scalar[
        dtype
    ]:
        return x.item(0) * x.item(0) * x.item(0) + x.item(1) * x.item(
            1
        ) * x.item(1)

    var x = nm.fromstring[sj.f64]("[2.0, 3.0]")
    var H = hessian[sj.f64](f[sj.f64], x)

    assert_almost_equal(H.item(0), 12.0, atol=1e-4, msg="H[0,0] = 6*2")
    assert_almost_equal(H.item(1), 0.0, atol=1e-4, msg="H[0,1]")
    assert_almost_equal(H.item(2), 0.0, atol=1e-4, msg="H[1,0]")
    assert_almost_equal(H.item(3), 18.0, atol=1e-4, msg="H[1,1] = 6*3")


def test_hessian_symmetric() raises:
    """Hessian is always symmetric: H[i,j] == H[j,i]."""

    def f[
        dtype: DType
    ](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> Scalar[
        dtype
    ]:
        return (
            x.item(0) * x.item(0)
            + 3.0 * x.item(0) * x.item(1)
            + x.item(1) * x.item(1) * x.item(1)
        )

    var x = nm.fromstring[sj.f64]("[1.5, 2.0]")
    var H = hessian[sj.f64](f[sj.f64], x)

    assert_almost_equal(
        H.item(1), H.item(2), atol=1e-8, msg="Hessian must be symmetric"
    )


def test_hessian_vector_valued() raises:
    """Hessian tensor of f(x, y) = [x^2 + y^2, x*y], shape (2, 2, 2)."""

    def f[
        dtype: DType
    ](x: NDArray[dtype], args: Optional[List[Scalar[dtype]]]) raises -> NDArray[
        dtype
    ]:
        var out = nm.zeros[dtype](nm.Shape(2))
        out.store(0, val=x.item(0) * x.item(0) + x.item(1) * x.item(1))
        out.store(1, val=x.item(0) * x.item(1))
        return out^

    var x = nm.fromstring[sj.f64]("[1.0, 1.0]")
    var H = hessian[sj.f64](f[sj.f64], x)

    assert_equal(H.shape[0], 2)
    assert_equal(H.shape[1], 2)
    assert_equal(H.shape[2], 2)

    # f_0 = x^2 + y^2 -> Hessian [[2, 0], [0, 2]]
    assert_almost_equal(H.item(0), 2.0, atol=1e-5, msg="H[0,0,0]")
    assert_almost_equal(H.item(1), 0.0, atol=1e-5, msg="H[0,0,1]")
    assert_almost_equal(H.item(2), 0.0, atol=1e-5, msg="H[0,1,0]")
    assert_almost_equal(H.item(3), 2.0, atol=1e-5, msg="H[0,1,1]")

    # f_1 = x*y -> Hessian [[0, 1], [1, 0]]
    assert_almost_equal(H.item(4), 0.0, atol=1e-5, msg="H[1,0,0]")
    assert_almost_equal(H.item(5), 1.0, atol=1e-5, msg="H[1,0,1]")
    assert_almost_equal(H.item(6), 1.0, atol=1e-5, msg="H[1,1,0]")
    assert_almost_equal(H.item(7), 0.0, atol=1e-5, msg="H[1,1,1]")


def test_hessian_vector_valued_args_free() raises:
    """Args-free overload matches the args-taking one for f(x) = x * x."""

    def f[dtype: DType](x: NDArray[dtype]) raises -> NDArray[dtype]:
        return x * x

    var x = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var H = hessian[sj.f64](f[sj.f64], x)

    assert_equal(H.shape[0], 2)
    # f_0 = x0^2 -> only H[0,0,0] nonzero (=2)
    assert_almost_equal(H.item(0), 2.0, atol=1e-4, msg="H[0,0,0]")
    assert_almost_equal(H.item(3), 0.0, atol=1e-4, msg="H[0,1,1]")
    # f_1 = x1^2 -> only H[1,1,1] nonzero (=2)
    assert_almost_equal(H.item(4), 0.0, atol=1e-4, msg="H[1,0,0]")
    assert_almost_equal(H.item(7), 2.0, atol=1e-4, msg="H[1,1,1]")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
