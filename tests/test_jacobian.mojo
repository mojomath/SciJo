"""Regression tests for parallel Jacobian evaluation."""

from std.testing import assert_equal, TestSuite

import numojo as nm
import scijo as sj
from scijo.differentiate import jacobian


def test_single_column_failure() raises:
    def f[dtype: DType](x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        if x.item(1) < 0:
            raise Error("negative second coordinate")
        return x.copy()

    var x = nm.fromstring[sj.f64]("[0, 0, 0]")
    try:
        var _ = jacobian[sj.f64](f[sj.f64], x)
    except e:
        assert_equal(
            String(e),
            (
                "NumericalError: column 1: negative second coordinate [at"
                " jacobian]"
            ),
        )
        return
    raise Error("Expected the negative perturbation to fail")


def test_lowest_failing_column() raises:
    def f[
        dtype: DType
    ](
        x: nm.NDArray[dtype], args: Optional[List[Scalar[dtype]]]
    ) raises -> nm.NDArray[dtype]:
        if x.item(1) < 0:
            raise Error("lower column")
        if x.item(2) > 0 or x.item(3) > 0:
            raise Error("higher column")
        return x.copy()

    var x = nm.fromstring[sj.f64]("[0, 0, 0, 0]")
    for _ in range(20):
        try:
            var _ = jacobian[sj.f64](f[sj.f64], x)
        except e:
            assert_equal(
                String(e),
                "NumericalError: column 1: lower column [at jacobian]",
            )
            continue
        raise Error("Expected multiple failing columns")


def test_base_output_must_be_vector() raises:
    def f[dtype: DType](x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        return nm.fromstring[dtype]("[[1, 2]]")

    var x = nm.fromstring[sj.f64]("[0, 0]")
    try:
        var _ = jacobian[sj.f64](f[sj.f64], x)
    except e:
        assert_equal(
            String(e),
            "ShapeError: expected a 1-D callback output [at jacobian]",
        )
        return
    raise Error("Expected a rank error at the base point")


def test_positive_perturbation_changes_length() raises:
    def f[dtype: DType](x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        if x.item(0) > 0:
            return nm.fromstring[dtype]("[1]")
        return x.copy()

    var x = nm.fromstring[sj.f64]("[0, 0]")
    try:
        var _ = jacobian[sj.f64](f[sj.f64], x)
    except e:
        assert_equal(
            String(e),
            (
                "ShapeError: column 0: expected a vector of length 2 at x +"
                " step [at jacobian]"
            ),
        )
        return
    raise Error("Expected a length error before subtraction")


def test_negative_perturbation_changes_rank() raises:
    def f[dtype: DType](x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        if x.item(1) < 0:
            return nm.fromstring[dtype]("[[1], [2]]")
        return x.copy()

    var x = nm.fromstring[sj.f64]("[0, 0]")
    try:
        var _ = jacobian[sj.f64](f[sj.f64], x)
    except e:
        assert_equal(
            String(e),
            (
                "ShapeError: column 1: expected a vector of length 2 at x -"
                " step [at jacobian]"
            ),
        )
        return
    raise Error("Expected a rank error before subtraction")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
