"""
Tests for the extended integrate module: `solve_ivp` methods RK23, DOP853,
Radau, BDF, analytic Jacobians, dense output (`OdeSolution`), and
`quad_vec`.

Reference values come from `scipy.integrate` 1.18.1 (`solve_ivp`,
`quad_vec`) run with the same tolerances, or from closed-form solutions.
Tolerances are set from the solver tolerances: SciJo reproduces SciPy's
step sequence, so agreement is usually far tighter than asserted.

To run: `mojo run -I . tests/test_integrate_ext.mojo` from the project root.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    cos,
    exp,
    sin,
    sqrt,
)
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_true,
    TestSuite,
)
from std.utils.numerics import (
    inf,
    nan,
)

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
import numojo as nm

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
import scijo as sj
from scijo.integrate import (
    OdeResult,
    quad_vec,
    solve_ivp,
)


def _decay(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
    return y * (-1.0)


def _shm(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
    var out = nm.zeros[sj.f64](nm.Shape(2))
    out.store(0, val=y.load(1))
    out.store(1, val=-y.load(0))
    return out^


def _lotka(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
    var out = nm.zeros[sj.f64](nm.Shape(2))
    var a = y.load(0)
    var b = y.load(1)
    out.store(0, val=1.5 * a - a * b)
    out.store(1, val=-3.0 * b + a * b)
    return out^


def _stiff_linear(
    t: Float64, y: nm.NDArray[sj.f64]
) raises -> nm.NDArray[sj.f64]:
    var out = nm.zeros[sj.f64](nm.Shape(1))
    out.store(0, val=-1000.0 * y.load(0) + 3000.0 - 2000.0 * exp(-t))
    return out^


def _robertson(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
    var out = nm.zeros[sj.f64](nm.Shape(3))
    var a = y.load(0)
    var b = y.load(1)
    var c = y.load(2)
    out.store(0, val=-0.04 * a + 1e4 * b * c)
    out.store(1, val=0.04 * a - 1e4 * b * c - 3e7 * b * b)
    out.store(2, val=3e7 * b * b)
    return out^


def _robertson_jac(
    t: Float64, y: nm.NDArray[sj.f64]
) raises -> nm.NDArray[sj.f64]:
    var out = nm.zeros[sj.f64](nm.Shape(3, 3))
    var b = y.load(1)
    var c = y.load(2)
    out.store(0, val=-0.04)
    out.store(1, val=1e4 * c)
    out.store(2, val=1e4 * b)
    out.store(3, val=0.04)
    out.store(4, val=-1e4 * c - 6e7 * b)
    out.store(5, val=-1e4 * b)
    out.store(7, val=6e7 * b)
    return out^


def _vdp(
    t: Float64, y: nm.NDArray[sj.f64], args: Optional[List[Float64]]
) raises -> nm.NDArray[sj.f64]:
    var mu = args.value()[0]
    var out = nm.zeros[sj.f64](nm.Shape(2))
    var a = y.load(0)
    var b = y.load(1)
    out.store(0, val=b)
    out.store(1, val=mu * (1.0 - a * a) * b - a)
    return out^


def _vdp_jac(
    t: Float64, y: nm.NDArray[sj.f64], args: Optional[List[Float64]]
) raises -> nm.NDArray[sj.f64]:
    var mu = args.value()[0]
    var out = nm.zeros[sj.f64](nm.Shape(2, 2))
    var a = y.load(0)
    var b = y.load(1)
    out.store(1, val=1.0)
    out.store(2, val=-2.0 * mu * a * b - 1.0)
    out.store(3, val=mu * (1.0 - a * a))
    return out^


def _last(result: OdeResult[sj.f64], row: Int) raises -> Float64:
    return result.y.item(row, result.t.shape[0] - 1)


# ===----------------------------------------------------------------------=== #
# Non-stiff methods
# ===----------------------------------------------------------------------=== #
def test_rk23_decay_matches_scipy() raises:
    """Default tolerances: SciPy 1.18.1 gives y(1) = 0.36709003597602596
    with nfev = 17."""
    var result = solve_ivp[sj.f64, method="RK23"](
        _decay, (0.0, 1.0), nm.fromstring[sj.f64]("[1.0]")
    )
    assert_true(result.success)
    assert_almost_equal(_last(result, 0), 0.36709003597602596, atol=1e-14)
    assert_equal(result.nfev, 17)
    assert_equal(result.method, "RK23")


def test_lotka_volterra_all_explicit_methods() raises:
    """Lotka-Volterra on (0, 10), rtol=1e-8, atol=1e-10; SciPy 1.18.1 final
    states per method."""
    comptime methods = ["RK23", "RK45", "DOP853"]
    var ref0: List[Float64] = [
        0.287212792693063,
        0.2872129625272134,
        0.28721296574222527,
    ]
    var ref1: List[Float64] = [
        0.4497777149083444,
        0.4497774619308397,
        0.4497774629875007,
    ]
    comptime for i in range(3):
        var result = solve_ivp[sj.f64, method=methods[i]](
            _lotka,
            (0.0, 10.0),
            nm.fromstring[sj.f64]("[10.0, 5.0]"),
            rtol=1e-8,
            atol=1e-10,
        )
        assert_true(result.success)
        assert_almost_equal(_last(result, 0), ref0[i], atol=1e-9)
        assert_almost_equal(_last(result, 1), ref1[i], atol=1e-9)


def test_dop853_fewer_steps_than_rk45_at_tight_tolerance() raises:
    """Harmonic oscillator on (0, 10) at rtol=1e-11, atol=1e-13. SciPy
    1.18.1 takes 506 RK45 steps and 44 DOP853 steps."""
    var rk45 = solve_ivp[sj.f64, method="RK45"](
        _shm,
        (0.0, 10.0),
        nm.fromstring[sj.f64]("[1.0, 0.0]"),
        rtol=1e-11,
        atol=1e-13,
    )
    var dop = solve_ivp[sj.f64, method="DOP853"](
        _shm,
        (0.0, 10.0),
        nm.fromstring[sj.f64]("[1.0, 0.0]"),
        rtol=1e-11,
        atol=1e-13,
    )
    assert_true(rk45.success)
    assert_true(dop.success)
    assert_true(dop.nsteps * 5 < rk45.nsteps)
    assert_true(dop.nfev < rk45.nfev)
    assert_almost_equal(_last(dop, 0), cos(10.0), atol=1e-10)
    assert_almost_equal(_last(dop, 1), -sin(10.0), atol=1e-10)


def test_explicit_backward_with_t_eval() raises:
    """Integrate `y' = -y` backwards from y(2) = 1: y(t) = exp(2 - t)."""
    comptime methods = ["RK23", "RK45", "DOP853"]
    comptime for i in range(3):
        var result = solve_ivp[sj.f64, method=methods[i]](
            _decay,
            (2.0, 0.0),
            nm.fromstring[sj.f64]("[1.0]"),
            t_eval=nm.fromstring[sj.f64]("[2.0, 1.5, 1.0, 0.0]"),
            rtol=1e-9,
            atol=1e-11,
        )
        assert_true(result.success)
        assert_equal(result.t.shape[0], 4)
        for k in range(4):
            var t = result.t.item(k)
            assert_almost_equal(result.y.item(0, k), exp(2.0 - t), rtol=1e-6)


def test_explicit_args_overload() raises:
    def decay(
        t: Float64, y: nm.NDArray[sj.f64], args: Optional[List[Float64]]
    ) raises -> nm.NDArray[sj.f64]:
        return y * (-args.value()[0])

    var k: List[Float64] = [3.0]
    var result = solve_ivp[sj.f64, method="DOP853"](
        decay,
        (0.0, 1.0),
        nm.fromstring[sj.f64]("[2.0]"),
        args=k^,
        rtol=1e-10,
        atol=1e-12,
    )
    assert_true(result.success)
    assert_almost_equal(_last(result, 0), 2.0 * exp(-3.0), atol=1e-9)


# ===----------------------------------------------------------------------=== #
# Stiff methods
# ===----------------------------------------------------------------------=== #
def test_stiff_linear_radau_bdf() raises:
    """`y' = -1000 y + 3000 - 2000 exp(-t)`, y(0) = 0, exact
    `y = 3 - 0.998 exp(-1000 t) - 2.002 exp(-t)`. SciPy 1.18.1 (rtol=1e-6,
    atol=1e-9): Radau 2.963332044817561, BDF 2.963332055644985."""
    var exact = 3.0 - 2.002 * exp(-4.0)
    var radau = solve_ivp[sj.f64, method="Radau"](
        _stiff_linear,
        (0.0, 4.0),
        nm.fromstring[sj.f64]("[0.0]"),
        rtol=1e-6,
        atol=1e-9,
    )
    var bdf = solve_ivp[sj.f64, method="BDF"](
        _stiff_linear,
        (0.0, 4.0),
        nm.fromstring[sj.f64]("[0.0]"),
        rtol=1e-6,
        atol=1e-9,
    )
    assert_true(radau.success)
    assert_true(bdf.success)
    assert_almost_equal(_last(radau, 0), 2.963332044817561, atol=1e-9)
    assert_almost_equal(_last(bdf, 0), 2.963332055644985, atol=1e-9)
    assert_almost_equal(_last(radau, 0), exact, atol=1e-6)
    assert_almost_equal(_last(bdf, 0), exact, atol=1e-6)
    assert_true(radau.njev > 0 and radau.nlu > 0)
    assert_true(bdf.njev > 0 and bdf.nlu > 0)


def test_robertson_fd_and_analytic_jac() raises:
    """Robertson kinetics on (0, 1e5), rtol=1e-6, atol=1e-10. SciPy 1.18.1
    final y0 (FD jac, analytic jac): Radau 0.01786592162873038,
    0.017865921625599596; BDF 0.017866031700060084, 0.017866031700099014.
    With the analytic jac SciPy's BDF reports nfev 895, njev 9, nlu 68.
    SciJo's FD nfev is larger because it
    counts the Jacobian's rhs calls."""
    var y0 = nm.fromstring[sj.f64]("[1.0, 0.0, 0.0]")
    var radau_fd = solve_ivp[sj.f64, method="Radau"](
        _robertson, (0.0, 1e5), y0, rtol=1e-6, atol=1e-10
    )
    var radau_jac = solve_ivp[sj.f64, method="Radau"](
        _robertson, _robertson_jac, (0.0, 1e5), y0, rtol=1e-6, atol=1e-10
    )
    var bdf_fd = solve_ivp[sj.f64, method="BDF"](
        _robertson, (0.0, 1e5), y0, rtol=1e-6, atol=1e-10
    )
    var bdf_jac = solve_ivp[sj.f64, method="BDF"](
        _robertson, _robertson_jac, (0.0, 1e5), y0, rtol=1e-6, atol=1e-10
    )
    var refs: List[Float64] = [
        0.01786592162873038,
        0.017865921625599596,
        0.017866031700060084,
        0.017866031700099014,
    ]
    var results = [radau_fd^, radau_jac^, bdf_fd^, bdf_jac^]
    for i in range(4):
        ref result = results[i]
        assert_true(result.success)
        var mass = _last(result, 0) + _last(result, 1) + _last(result, 2)
        assert_almost_equal(mass, 1.0, atol=1e-8)
        assert_almost_equal(_last(result, 0), refs[i], atol=1e-10)
        assert_true(result.njev > 0 and result.nlu > 0)
    # Same step sequence with analytic jac: equal njev, fewer nfev.
    assert_equal(results[0].njev, results[1].njev)
    assert_true(results[1].nfev < results[0].nfev)
    assert_equal(results[2].njev, results[3].njev)
    assert_true(results[3].nfev < results[2].nfev)
    assert_equal(results[3].nfev, 895)
    assert_equal(results[3].njev, 9)
    assert_equal(results[3].nlu, 68)


def test_van_der_pol_mu100_with_args_and_jac() raises:
    """Van der Pol, mu = 100, y0 = [2, 0] on (0, 200), rtol=1e-6,
    atol=1e-8. SciPy 1.18.1 final y0 (FD jac): Radau 1.7185872023290656,
    BDF 1.7185750331935432. With the analytic jac SciPy reports Radau nfev
    5324, njev 137, nlu 434 and BDF nfev 2716, njev 42, nlu 194."""
    var y0 = nm.fromstring[sj.f64]("[2.0, 0.0]")
    var mu: List[Float64] = [100.0]
    var radau = solve_ivp[sj.f64, method="Radau"](
        _vdp, (0.0, 200.0), y0, args=mu.copy(), rtol=1e-6, atol=1e-8
    )
    var radau_jac = solve_ivp[sj.f64, method="Radau"](
        _vdp, _vdp_jac, (0.0, 200.0), y0, mu.copy(), rtol=1e-6, atol=1e-8
    )
    var bdf = solve_ivp[sj.f64, method="BDF"](
        _vdp, (0.0, 200.0), y0, args=mu.copy(), rtol=1e-6, atol=1e-8
    )
    var bdf_jac = solve_ivp[sj.f64, method="BDF"](
        _vdp, _vdp_jac, (0.0, 200.0), y0, mu.copy(), rtol=1e-6, atol=1e-8
    )
    assert_true(radau.success and radau_jac.success)
    assert_true(bdf.success and bdf_jac.success)
    assert_almost_equal(_last(radau, 0), 1.7185872023290656, atol=1e-8)
    assert_almost_equal(_last(radau_jac, 0), 1.7185872012146954, atol=1e-10)
    assert_almost_equal(_last(bdf, 0), 1.7185750331935432, atol=1e-8)
    assert_almost_equal(_last(bdf_jac, 0), 1.718575033219223, atol=1e-10)
    assert_equal(radau_jac.nfev, 5324)
    assert_equal(radau_jac.njev, 137)
    assert_equal(radau_jac.nlu, 434)
    assert_equal(bdf_jac.nfev, 2716)
    assert_equal(bdf_jac.njev, 42)
    assert_equal(bdf_jac.nlu, 194)
    assert_equal(radau.njev, radau_jac.njev)
    assert_true(radau.njev > 0 and radau.nlu > 0)
    assert_true(bdf.njev > 0 and bdf.nlu > 0)
    assert_equal(bdf.njev, bdf_jac.njev)
    assert_true(bdf_jac.nfev < bdf.nfev)


def test_stiff_backward_integration() raises:
    """`y' = -y` from y(2) = 1 backwards to 0: y(0) = e^2."""
    comptime methods = ["Radau", "BDF"]
    comptime for i in range(2):
        var result = solve_ivp[sj.f64, method=methods[i]](
            _decay,
            (2.0, 0.0),
            nm.fromstring[sj.f64]("[1.0]"),
            rtol=1e-8,
            atol=1e-10,
        )
        assert_true(result.success)
        assert_almost_equal(result.t.item(result.t.shape[0] - 1), 0.0)
        assert_almost_equal(_last(result, 0), exp(2.0), rtol=1e-6)


def test_jac_wrong_shape_raises() raises:
    def bad_jac(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return nm.zeros[sj.f64](nm.Shape(2))

    var raised = False
    try:
        _ = solve_ivp[sj.f64, method="BDF"](
            _decay, bad_jac, (0.0, 1.0), nm.fromstring[sj.f64]("[1.0]")
        )
    except e:
        raised = "ShapeError" in String(e)
    assert_true(raised)


# ===----------------------------------------------------------------------=== #
# Dense output
# ===----------------------------------------------------------------------=== #
def test_dense_output_all_methods_forward_and_backward() raises:
    """`y' = -y`, y = 1 at the start of the span, rtol=1e-8, atol=1e-10.
    Compared with the exact solution and with SciPy 1.18.1 `res.sol`."""
    comptime methods = ["RK23", "RK45", "DOP853", "Radau", "BDF"]
    # SciPy sol(0.7), sol(1.3) for span (0, 2) then (2, 0).
    var fwd: List[Float64] = [
        0.4965852986087915,
        0.2725317877128541,
        0.4965853032943094,
        0.2725317936691225,
        0.4965853040099181,
        0.2725317932756367,
        0.49658530378856464,
        0.27253179298986935,
        0.49658529070374285,
        0.27253179554203993,
    ]
    var bwd: List[Float64] = [
        3.6692965982700816,
        2.013752686998365,
        3.6692966847257846,
        2.01375271223115,
        3.6692966675915137,
        2.0137527080903554,
        3.6692966670382874,
        2.013752707459438,
        3.669297293005479,
        2.0137529850874154,
    ]
    comptime for i in range(5):
        for direction in range(2):
            var span = (0.0, 2.0) if direction == 0 else (2.0, 0.0)
            var result = solve_ivp[sj.f64, method=methods[i]](
                _decay,
                span,
                nm.fromstring[sj.f64]("[1.0]"),
                dense_output=True,
                rtol=1e-8,
                atol=1e-10,
            )
            assert_true(result.success)
            assert_true(Bool(result.sol))
            ref sol = result.sol.value()
            var refs = fwd.copy() if direction == 0 else bwd.copy()
            var a = sol(0.7)
            var b = sol(1.3)
            assert_equal(a.shape[0], 1)
            # Exact: y = exp(-t) forward, y = exp(2 - t) backward.
            var shift = 0.0 if direction == 0 else 2.0
            assert_almost_equal(a.item(0), exp(shift - 0.7), rtol=1e-6)
            assert_almost_equal(b.item(0), exp(shift - 1.3), rtol=1e-6)
            assert_almost_equal(a.item(0), refs[2 * i], rtol=1e-9)
            assert_almost_equal(b.item(0), refs[2 * i + 1], rtol=1e-9)
            var many = sol(nm.fromstring[sj.f64]("[0.0, 0.7, 1.3, 2.0]"))
            assert_equal(many.shape[0], 1)
            assert_equal(many.shape[1], 4)
            assert_almost_equal(many.item(0, 1), a.item(0))
            assert_almost_equal(many.item(0, 2), b.item(0))
            # The initial point reproduces y0 exactly.
            var idx_start = 0 if direction == 0 else 3
            assert_almost_equal(many.item(0, idx_start), 1.0, atol=1e-12)


def test_dense_output_vector_state_and_errors() raises:
    var result = solve_ivp[sj.f64, method="DOP853"](
        _shm,
        (0.0, 3.0),
        nm.fromstring[sj.f64]("[1.0, 0.0]"),
        dense_output=True,
        rtol=1e-10,
        atol=1e-12,
    )
    ref sol = result.sol.value()
    for k in range(7):
        var t = 0.5 * Float64(k)
        var y = sol(t)
        assert_almost_equal(y.item(0), cos(t), atol=1e-9)
        assert_almost_equal(y.item(1), -sin(t), atol=1e-9)
    var raised = False
    try:
        _ = sol(nm.zeros[sj.f64](nm.Shape(2, 2)))
    except e:
        raised = "ShapeError" in String(e)
    assert_true(raised)
    # No dense output requested: sol is empty.
    var plain = solve_ivp[sj.f64, method="RK23"](
        _decay, (0.0, 1.0), nm.fromstring[sj.f64]("[1.0]")
    )
    assert_false(Bool(plain.sol))


def test_dense_output_zero_span_returns_y0() raises:
    var result = solve_ivp[sj.f64, method="Radau"](
        _decay, (1.0, 1.0), nm.fromstring[sj.f64]("[4.0]"), dense_output=True
    )
    assert_true(result.success)
    ref sol = result.sol.value()
    assert_almost_equal(sol(1.0).item(0), 4.0)
    assert_almost_equal(sol(5.0).item(0), 4.0)


# ===----------------------------------------------------------------------=== #
# quad_vec
# ===----------------------------------------------------------------------=== #
def _trig_exp(x: Float64) raises -> nm.NDArray[sj.f64]:
    var out = nm.zeros[sj.f64](nm.Shape(3))
    out.store(0, val=sin(x))
    out.store(1, val=cos(x))
    out.store(2, val=exp(x))
    return out^


def _matrix(x: Float64) raises -> nm.NDArray[sj.f64]:
    var out = nm.zeros[sj.f64](nm.Shape(2, 2))
    out.store(0, val=exp(-x * x))
    out.store(1, val=x * x * exp(-x * x))
    out.store(2, val=exp(-abs(x)))
    out.store(3, val=1.0 / (1.0 + x * x))
    return out^


def _kink(
    x: Float64, args: Optional[List[Float64]]
) raises -> nm.NDArray[sj.f64]:
    var c = args.value()[0]
    var out = nm.zeros[sj.f64](nm.Shape(2))
    out.store(0, val=abs(x - c))
    out.store(1, val=1.0 if x > c else 0.0)
    return out^


def test_quad_vec_vector_norms_and_rules() raises:
    """Integral over (0, 2) of [sin, cos, exp]; SciPy 1.18.1 (gk21):
    [1.4161468365471421, 0.9092974268256816, 6.389056098930649]."""
    var norms: List[String] = ["2", "max"]
    var rules: List[String] = ["gk21", "gk15"]
    for n in norms:
        for q in rules:
            var res = quad_vec[sj.f64](
                _trig_exp, 0.0, 2.0, norm=n, quadrature=q
            )
            assert_true(res.success)
            assert_equal(res.status, 0)
            assert_equal(res.integral.shape[0], 3)
            assert_almost_equal(
                res.integral.item(0), 1.4161468365471421, atol=1e-13
            )
            assert_almost_equal(
                res.integral.item(1), 0.9092974268256816, atol=1e-13
            )
            assert_almost_equal(
                res.integral.item(2), 6.389056098930649, atol=1e-12
            )
            assert_true(res.abserr < 1e-10)
            assert_true(res.neval > 0)
            assert_equal(res.neval % (21 if q == "gk21" else 15), 0)


def test_quad_vec_matrix_infinite_ranges() raises:
    """2x2 integrand [[e^{-x^2}, x^2 e^{-x^2}], [e^{-|x|}, 1/(1+x^2)]]:
    exact over (-inf, inf) [[sqrt(pi), sqrt(pi)/2], [2, pi]], halves on
    each half-line."""
    comptime pi = 3.141592653589793
    var full = quad_vec[sj.f64](_matrix, -inf[sj.f64](), inf[sj.f64]())
    assert_true(full.success)
    assert_equal(full.integral.ndim, 2)
    assert_equal(full.integral.shape[0], 2)
    assert_equal(full.integral.shape[1], 2)
    assert_almost_equal(full.integral.item(0, 0), sqrt(pi), atol=1e-8)
    assert_almost_equal(full.integral.item(0, 1), sqrt(pi) / 2, atol=1e-8)
    assert_almost_equal(full.integral.item(1, 0), 2.0, atol=1e-8)
    assert_almost_equal(full.integral.item(1, 1), pi, atol=1e-8)
    var right = quad_vec[sj.f64](_matrix, 0.0, inf[sj.f64]())
    var left = quad_vec[sj.f64](_matrix, -inf[sj.f64](), 0.0)
    for res in [right^, left^]:
        assert_true(res.success)
        assert_almost_equal(res.integral.item(0, 0), sqrt(pi) / 2, atol=1e-8)
        assert_almost_equal(res.integral.item(0, 1), sqrt(pi) / 4, atol=1e-8)
        assert_almost_equal(res.integral.item(1, 0), 1.0, atol=1e-8)
        assert_almost_equal(res.integral.item(1, 1), pi / 2, atol=1e-8)
    # Finite points split the infinite range into tails plus finite pieces.
    var pts: List[Float64] = [0.0, 1.0]
    var split = quad_vec[sj.f64](
        _matrix, -inf[sj.f64](), inf[sj.f64](), points=pts^
    )
    assert_true(split.success)
    assert_almost_equal(split.integral.item(1, 1), pi, atol=1e-8)


def test_quad_vec_points_and_args() raises:
    """|x - 0.3| and the step at 0.3 over (0, 1): [0.29, 0.7]. A breakpoint
    at the kink converges with far fewer evaluations."""
    var c: List[Float64] = [0.3]
    var plain = quad_vec[sj.f64](_kink, 0.0, 1.0, c.copy())
    var pts: List[Float64] = [0.3, 0.3, 5.0, -1.0]
    var split = quad_vec[sj.f64](_kink, 0.0, 1.0, c.copy(), points=pts^)
    assert_true(plain.success)
    assert_true(split.success)
    assert_almost_equal(plain.integral.item(0), 0.29, atol=1e-8)
    assert_almost_equal(plain.integral.item(1), 0.7, atol=1e-8)
    assert_almost_equal(split.integral.item(0), 0.29, atol=1e-14)
    assert_almost_equal(split.integral.item(1), 0.7, atol=1e-14)
    # Out-of-range and duplicate points are dropped: two 21-point pieces.
    assert_equal(split.neval, 42)
    assert_true(split.neval < plain.neval)


def test_quad_vec_reversed_and_empty_range() raises:
    var fwd = quad_vec[sj.f64](_trig_exp, 0.0, 2.0)
    var rev = quad_vec[sj.f64](_trig_exp, 2.0, 0.0)
    for k in range(3):
        assert_almost_equal(rev.integral.item(k), -fwd.integral.item(k))
    var empty = quad_vec[sj.f64](_matrix, 1.0, 1.0)
    assert_true(empty.success)
    assert_equal(empty.abserr, 0.0)
    assert_equal(empty.integral.ndim, 2)
    for k in range(4):
        assert_equal(empty.integral.item(k), 0.0)


def test_quad_vec_limit_and_non_finite_status() raises:
    var c: List[Float64] = [0.3]
    var limited = quad_vec[sj.f64](_kink, 0.0, 1.0, c^, limit=3)
    assert_false(limited.success)
    assert_equal(limited.status, 1)

    def blowup(x: Float64) raises -> nm.NDArray[sj.f64]:
        var out = nm.zeros[sj.f64](nm.Shape(1))
        out.store(0, val=nan[sj.f64]() if x > 0.5 else 1.0)
        return out^

    var bad = quad_vec[sj.f64](blowup, 0.0, 1.0)
    assert_false(bad.success)
    assert_equal(bad.status, 3)


def test_quad_vec_invalid_arguments() raises:
    var raised_norm = False
    try:
        _ = quad_vec[sj.f64](_trig_exp, 0.0, 1.0, norm="1")
    except e:
        raised_norm = "InvalidArgumentError" in String(e)
    assert_true(raised_norm)
    var raised_rule = False
    try:
        _ = quad_vec[sj.f64](_trig_exp, 0.0, 1.0, quadrature="gk61")
    except e:
        raised_rule = "InvalidArgumentError" in String(e)
    assert_true(raised_rule)

    def changing(x: Float64) raises -> nm.NDArray[sj.f64]:
        if x < 0.5:
            return nm.zeros[sj.f64](nm.Shape(2))
        return nm.zeros[sj.f64](nm.Shape(3))

    var raised_shape = False
    try:
        _ = quad_vec[sj.f64](changing, 0.0, 1.0)
    except e:
        raised_shape = "ShapeError" in String(e)
    assert_true(raised_shape)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
