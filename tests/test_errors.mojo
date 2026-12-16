"""Structured errors at typed and generic Mojo boundaries."""

from std.testing import assert_equal, TestSuite
from scijo.errors import (
    DomainError,
    InvalidArgumentError,
    NumericalError,
    ShapeError,
)
from scijo.optimize import bisect


def _invalid_budget() raises InvalidArgumentError:
    def f(x: Float64) -> Float64:
        return x

    _ = bisect[DType.float64](f, (-1.0, 1.0), maxiter=0)


def test_typed_wrapper_preserves_fields() raises:
    try:
        _invalid_budget()
    except e:
        assert_equal(e.operation, "bisect")
        assert_equal(e.argument, "maxiter")
        assert_equal(e.actual, "0")
        assert_equal(e.expected, "a positive iteration budget")
        return
    raise Error("Expected an invalid iteration budget")


def _mixed_errors(kind: Int) raises:
    if kind == 0:
        _invalid_budget()
    elif kind == 1:
        raise ShapeError("solve", "A", "(2, 3)", "a square matrix")
    elif kind == 2:
        raise DomainError("log", "x", "-1", "a positive value")
    else:
        raise NumericalError("solve", "pivot", "0", "a nonzero pivot")


def test_generic_wrapper_preserves_context() raises:
    var messages: List[String] = [
        (
            "SciJo [bisect]: InvalidArgumentError: maxiter expected a positive"
            " iteration budget, got 0"
        ),
        "SciJo [solve]: ShapeError: A expected a square matrix, got (2, 3)",
        "SciJo [log]: DomainError: x expected a positive value, got -1",
        "SciJo [solve]: NumericalError: pivot expected a nonzero pivot, got 0",
    ]
    for i in range(len(messages)):
        try:
            _mixed_errors(i)
        except e:
            assert_equal(String(e), messages[i])
            continue
        raise Error("Expected an error from the generic wrapper")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
