"""
Tests for butter.
"""

from std.python import Python, PythonObject
from std.testing import (
    assert_almost_equal,
    assert_true,
    TestSuite,
)

import numojo as nm

import scijo as sj
from scijo.signal import butter


def test_butter_low_matches_hand_values() raises:
    var coeffs = butter(2, 0.3, btype="low")
    var expected_b = nm.fromstring[sj.f64](
        "[0.13110643991662593, 0.26221287983325187, 0.13110643991662593]"
    )
    var expected_a = nm.fromstring[sj.f64](
        "[1.0, -0.7477891782585034, 0.2722149379250072]"
    )
    assert_true(coeffs.b.size == expected_b.size, msg="b length mismatch")
    for i in range(coeffs.b.size):
        assert_almost_equal(coeffs.b.item(i), expected_b.item(i), atol=1e-9)
    assert_true(coeffs.a.size == expected_a.size, msg="a length mismatch")
    for i in range(coeffs.a.size):
        assert_almost_equal(coeffs.a.item(i), expected_a.item(i), atol=1e-9)


def test_butter_n1_low() raises:
    var coeffs = butter(1, 0.5, btype="low")
    assert_true(coeffs.b.size == 2, msg="b length mismatch")
    assert_true(coeffs.a.size == 2, msg="a length mismatch")
    assert_almost_equal(coeffs.a.item(0), 1.0, atol=1e-9)


def test_butter_n1_high() raises:
    var coeffs = butter(1, 0.5, btype="high")
    var expected_b = nm.fromstring[sj.f64]("[0.5, -0.5]")
    for i in range(2):
        assert_almost_equal(coeffs.b.item(i), expected_b.item(i), atol=1e-9)
    assert_almost_equal(coeffs.a.item(0), 1.0, atol=1e-9)
    assert_almost_equal(coeffs.a.item(1), 0.0, atol=1e-9)


def test_butter_invalid_N_raises() raises:
    var raised = False
    try:
        _ = butter(0, 0.3)
    except:
        raised = True
    assert_true(raised, msg="N < 1 should raise")


def test_butter_invalid_Wn_raises() raises:
    var raised_low = False
    try:
        _ = butter(2, 0.0)
    except:
        raised_low = True
    assert_true(raised_low, msg="Wn <= 0 should raise")

    var raised_high = False
    try:
        _ = butter(2, 1.0)
    except:
        raised_high = True
    assert_true(raised_high, msg="Wn >= 1 should raise")


def test_butter_invalid_btype_raises() raises:
    var raised = False
    try:
        _ = butter(2, 0.3, btype="bandpass")
    except:
        raised = True
    assert_true(raised, msg="unsupported btype should raise")


def test_butter_matches_scipy() raises:
    var scipy_signal: PythonObject
    try:
        scipy_signal = Python.import_module("scipy.signal")
    except:
        print("SciPy not available, skipping butter SciPy test")
        return

    var Ns: List[Int] = [2, 3, 4, 1, 5]
    var Wns: List[Float64] = [0.3, 0.4, 0.25, 0.5, 0.25]
    var btypes: List[String] = ["low", "high", "low", "high", "low"]

    for idx in range(len(Ns)):
        var N = Ns[idx]
        var Wn = Wns[idx]
        var btype = btypes[idx]

        var coeffs = butter(N, Wn, btype=btype)
        var py_result = scipy_signal.butter(N, Wn, btype=btype)
        var py_b = py_result[0]
        var py_a = py_result[1]

        for i in range(coeffs.b.size):
            assert_almost_equal(
                coeffs.b.item(i),
                Float64(py=py_b[i]),
                atol=1e-6,
                msg="butter b mismatch for N="
                + String(N)
                + " Wn="
                + String(Wn)
                + " btype="
                + btype,
            )
        for i in range(coeffs.a.size):
            assert_almost_equal(
                coeffs.a.item(i),
                Float64(py=py_a[i]),
                atol=1e-6,
                msg="butter a mismatch for N="
                + String(N)
                + " Wn="
                + String(Wn)
                + " btype="
                + btype,
            )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
