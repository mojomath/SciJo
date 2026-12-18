"""Regression tests for the public constants helpers."""

from std.math import isnan
from std.utils.numerics import inf, nan, neg_inf
from std.testing import assert_almost_equal, assert_equal, TestSuite
from scijo.constants import (
    convert_temperature,
    get_constant_tuple,
    lambdanu,
    nulambda,
    precision,
    unit,
    value,
)


def test_temperature_identity() raises:
    assert_equal(
        convert_temperature["Celsius", "Celsius"](-12.5), Float64(-12.5)
    )
    assert_equal(
        convert_temperature["Fahrenheit", "Fahrenheit"](32.0), Float64(32)
    )
    assert_equal(convert_temperature["Kelvin", "Kelvin"](0.0), Float64(0))


def test_temperature_conversion() raises:
    assert_almost_equal(convert_temperature["Celsius", "Fahrenheit"](0), 32.0)
    assert_almost_equal(convert_temperature["Fahrenheit", "Celsius"](32), 0.0)
    assert_almost_equal(convert_temperature["Celsius", "Kelvin"](0), 273.15)
    assert_almost_equal(convert_temperature["Kelvin", "Celsius"](273.15), 0.0)
    assert_almost_equal(convert_temperature["Fahrenheit", "Kelvin"](32), 273.15)
    assert_almost_equal(
        convert_temperature["Kelvin", "Fahrenheit"](273.15), 32.0
    )


def test_unknown_matching_scales_still_raise() raises:
    try:
        _ = convert_temperature["unknown", "unknown"](1.0)
    except err:
        assert_equal("Invalid temperature scales" in String(err), True)
        return
    raise Error("Expected invalid temperature scales to raise")


def test_constant_lookup() raises:
    var key = String("speed_of_light_in_vacuum")
    var entry = get_constant_tuple(key)
    assert_equal(value(key), entry[0])
    assert_equal(unit(key), entry[1])
    assert_equal(precision(key), Float64(0))
    try:
        _ = value("unknown_constant")
    except err:
        assert_equal("unknown_constant" in String(err), True)
        return
    raise Error("Expected unknown constant to raise")


def test_optics_signed_inputs() raises:
    comptime f64 = DType.float64
    assert_equal(lambdanu(-2.0), Float64(-149896229))
    assert_equal(nulambda(-2.0), Float64(-149896229))
    assert_equal(lambdanu(0.0), inf[f64]())
    assert_equal(lambdanu(-0.0), neg_inf[f64]())
    assert_equal(nulambda(0.0), inf[f64]())
    assert_equal(nulambda(-0.0), neg_inf[f64]())
    assert_equal(lambdanu(inf[f64]()), Float64(0))
    assert_equal(nulambda(inf[f64]()), Float64(0))
    assert_equal(isnan(lambdanu(nan[f64]())), True)
    assert_equal(isnan(nulambda(nan[f64]())), True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
