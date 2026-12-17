"""
Tests for multi-dimensional root-finding (scijo.optimize.root).

To run: `mojo test tests/test_root.mojo -I .` from the project root directory.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.python import (
    Python,
    PythonObject,
)
from std.atomic import Atomic, Ordering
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
from scijo.linalg import matmul
from scijo.optimize import root


def test_root_linear_system() raises:
    """Solving a linear system: f(x) = Ax - b, root at x = A^-1 b."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        var A = nm.fromstring[dtype]("[[3, 1], [1, 2]]")
        var b = nm.fromstring[dtype]("[9, 8]")
        return matmul(A, x) - b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = root[sj.f64](f[sj.f64], x0, atol=1e-10, rtol=1e-12)
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 2.0, atol=1e-8)
    assert_almost_equal(result.x.item(1), 3.0, atol=1e-8)
    assert_equal(result.method, "newton")


def test_root_nonlinear_system() raises:
    """Classic 2-eqn nonlinear system: x^2 + y^2 = 4, x*y = 1."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        var out = nm.zeros[dtype](nm.Shape(2))
        out.store(0, x.item(0) * x.item(0) + x.item(1) * x.item(1) - 4.0)
        out.store(1, x.item(0) * x.item(1) - 1.0)
        return out^

    var x0 = nm.fromstring[sj.f64]("[1.5, 1.0]")
    var result = root[sj.f64](f[sj.f64], x0, atol=1e-10, rtol=1e-12)
    assert_equal(result.success, True)
    # Check the residual, rather than a specific root (there are 4 by symmetry).
    assert_almost_equal(result.fun.item(0), 0.0, atol=1e-6)
    assert_almost_equal(result.fun.item(1), 0.0, atol=1e-6)


def test_root_with_analytic_jacobian() raises:
    """Same linear system, but with an analytic Jacobian supplied."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        var A = nm.fromstring[dtype]("[[3, 1], [1, 2]]")
        var b = nm.fromstring[dtype]("[9, 8]")
        return matmul(A, x) - b

    def jac[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        return nm.fromstring[dtype]("[[3, 1], [1, 2]]")

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = root[sj.f64](
        f[sj.f64], jac[sj.f64], x0, atol=1e-10, rtol=1e-12
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 2.0, atol=1e-8)
    assert_almost_equal(result.x.item(1), 3.0, atol=1e-8)
    # An analytic Jacobian converges in a single Newton step on a linear system.
    assert_equal(result.nit, 1)


def test_root_broyden_linear_system() raises:
    """Broyden's method on a linear system: same problem and expected root
    as `test_root_linear_system`, without ever forming a Jacobian.
    """

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        var A = nm.fromstring[dtype]("[[3, 1], [1, 2]]")
        var b = nm.fromstring[dtype]("[9, 8]")
        return matmul(A, x) - b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = root[sj.f64, method="broyden1"](
        f[sj.f64], x0, atol=1e-10, rtol=1e-12
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.x.item(0), 2.0, atol=1e-6)
    assert_almost_equal(result.x.item(1), 3.0, atol=1e-6)
    assert_equal(result.method, "broyden1")


def test_root_broyden_nonlinear_system() raises:
    """Broyden's method on the same nonlinear system as
    `test_root_nonlinear_system`: check the residual, not a specific root
    (there are 4 by symmetry).
    """

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        var out = nm.zeros[dtype](nm.Shape(2))
        out.store(0, x.item(0) * x.item(0) + x.item(1) * x.item(1) - 4.0)
        out.store(1, x.item(0) * x.item(1) - 1.0)
        return out^

    var x0 = nm.fromstring[sj.f64]("[1.5, 1.0]")
    var result = root[sj.f64, method="broyden1"](
        f[sj.f64], x0, atol=1e-10, rtol=1e-12, maxiter=200
    )
    assert_equal(result.success, True)
    assert_almost_equal(result.fun.item(0), 0.0, atol=1e-6)
    assert_almost_equal(result.fun.item(1), 0.0, atol=1e-6)


def test_root_broyden_matches_scipy() raises:
    """Broyden's method converges to the same root as
    `scipy.optimize.root(method="broyden1")`.

    Uses the linear system from `test_root_linear_system`/
    `test_root_broyden_linear_system` (a single, globally unique root)
    rather than a nonlinear system, since a nonlinear system can have
    several valid roots and scipy's `broyden1` - which damps its steps and
    scales its initial Jacobian estimate differently from the plain
    textbook update here - is not guaranteed to walk toward the same one
    from a shared starting point even when both solvers converge correctly.
    """
    var opt: PythonObject
    try:
        opt = Python.import_module("scipy.optimize")
    except:
        print("SciPy not available, skipping root broyden1 comparison test")
        return

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        var A = nm.fromstring[dtype]("[[3, 1], [1, 2]]")
        var b = nm.fromstring[dtype]("[9, 8]")
        return matmul(A, x) - b

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var result = root[sj.f64, method="broyden1"](
        f[sj.f64], x0, atol=1e-10, rtol=1e-12
    )
    assert_equal(result.success, True)

    # scipy.optimize.root needs a Python-callable objective; a Mojo closure
    # can't be passed directly as one, so build the (numpy-only) equivalent
    # from a Python source string instead.
    var py_f = Python.evaluate(
        "lambda x: [3*x[0] + x[1] - 9, x[0] + 2*x[1] - 8]"
    )
    var py_x0 = Python.list(0.0, 0.0)
    var py_result = opt.root(py_f, py_x0, method="broyden1")
    assert_true(
        Bool(py=py_result.success), "scipy broyden1 should itself converge"
    )
    var py_x = py_result.x

    assert_almost_equal(
        result.x.item(0),
        Float64(py=py_x[0]),
        atol=1e-4,
        msg="Broyden root x0 should match scipy",
    )
    assert_almost_equal(
        result.x.item(1),
        Float64(py=py_x[1]),
        atol=1e-4,
        msg="Broyden root x1 should match scipy",
    )


def test_root_broyden_shape_mismatch_raises() raises:
    """F(x) with a different length than x should raise for Broyden too."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        return nm.zeros[dtype](nm.Shape(3))

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var raised = False
    try:
        _ = root[sj.f64, method="broyden1"](f[sj.f64], x0)
    except:
        raised = True
    assert_equal(raised, True)


def test_root_shape_mismatch_raises() raises:
    """F(x) with a different length than x should raise, not misbehave."""

    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        return nm.zeros[dtype](nm.Shape(3))

    var x0 = nm.fromstring[sj.f64]("[0, 0]")
    var raised = False
    try:
        _ = root[sj.f64](f[sj.f64], x0)
    except:
        raised = True
    assert_equal(raised, True)


def test_root_evaluation_counts() raises:
    var calls = Atomic[Int64](0)

    def f(x: nm.NDArray[sj.f64]) raises {mut calls} -> nm.NDArray[sj.f64]:
        _ = calls.fetch_add[ordering=Ordering.relaxed](1)
        return x.copy()

    var x0 = nm.fromstring[sj.f64]("[1, 1]")
    var result = root[sj.f64](f, x0, fd_step=0.5)
    assert_true(result.success)
    assert_equal(result.njev, 1)
    assert_equal(result.nfev, 7)
    assert_equal(result.nfev, Int(calls.load[ordering=Ordering.relaxed]()))


def test_root_analytic_evaluation_counts() raises:
    var calls = 0
    var jac_calls = 0

    def f(x: nm.NDArray[sj.f64]) raises {mut calls} -> nm.NDArray[sj.f64]:
        calls += 1
        return x.copy()

    def jac(x: nm.NDArray[sj.f64]) raises {mut jac_calls} -> nm.NDArray[sj.f64]:
        jac_calls += 1
        return nm.fromstring[sj.f64]("[[1, 0], [0, 1]]")

    var result = root[sj.f64](f, jac, nm.fromstring[sj.f64]("[1, 1]"))
    assert_true(result.success)
    assert_equal(result.nfev, calls)
    assert_equal(result.njev, jac_calls)
    assert_equal(result.nfev, 2)
    assert_equal(result.njev, 1)


def test_root_stagnation_and_exhaustion() raises:
    def constant(x: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return nm.fromstring[sj.f64]("[1]")

    def jac(x: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return nm.fromstring[sj.f64]("[[1]]")

    var x0 = nm.fromstring[sj.f64]("[100]")
    var stalled = root[sj.f64](constant, jac, x0, rtol=0.1)
    assert_equal(stalled.success, False)
    assert_equal(stalled.nit, 1)
    assert_true("stalled" in stalled.message)
    var broyden = root[sj.f64, method="broyden1"](constant, x0, rtol=0.1)
    assert_true("stalled" in broyden.message)
    assert_equal(broyden.njev, 0)
    var exhausted = root[sj.f64](constant, jac, x0, maxiter=1)
    assert_equal(exhausted.message, "maximum iterations exceeded")


def test_root_singular_and_nonfinite() raises:
    def constant(x: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return nm.fromstring[sj.f64]("[1]")

    def invalid(x: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return x * nan[sj.f64]()

    var x0 = nm.fromstring[sj.f64]("[1]")
    var singular = root[sj.f64](constant, x0)
    assert_equal(singular.success, False)
    assert_true("singular" in singular.message)
    assert_equal(singular.nit, 0)
    assert_equal(singular.nfev, 4)
    assert_equal(singular.njev, 1)
    var result = root[sj.f64](invalid, x0)
    assert_equal(result.success, False)
    assert_true("non-finite" in result.message)
    assert_equal(result.nfev, 1)
    assert_equal(result.njev, 0)


def test_root_invalid_options() raises:
    def f(x: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        raise Error("unexpected callback")

    var x0 = nm.fromstring[sj.f64]("[1]")
    var names: List[String] = ["maxiter", "atol", "rtol", "fd_step"]
    for i in range(len(names)):
        try:
            if i == 0:
                _ = root[sj.f64](f, x0, maxiter=-1)
            elif i == 1:
                _ = root[sj.f64](f, x0, atol=nan[sj.f64]())
            elif i == 2:
                _ = root[sj.f64, method="broyden1"](f, x0, rtol=-1.0)
            else:
                _ = root[sj.f64](f, x0, fd_step=0.0)
        except e:
            assert_true(names[i] in String(e))
            continue
        raise Error("Expected root to reject " + names[i])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
