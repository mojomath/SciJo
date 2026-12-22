"""
Tests for initial value problem solving (scijo.integrate.solve_ivp, RK45).

To run: `mojo test tests/test_solve_ivp.mojo -I .` from the project root directory.
"""

from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_true,
    TestSuite,
)
from std.math import cos, exp, sin
from std.utils.numerics import nan

import numojo as nm

import scijo as sj
from scijo.integrate import solve_ivp


def test_exponential_decay() raises:
    """`dy/dt = -k*y` has the closed-form solution `y0 * exp(-k*t)`."""

    def decay[
        dtype: DType
    ](
        t: Scalar[dtype],
        y: nm.NDArray[dtype],
        args: Optional[List[Scalar[dtype]]],
    ) raises -> nm.NDArray[dtype]:
        var k = args.value()[0]
        return y * (-k)

    var y0 = nm.fromstring[sj.f64]("[2.0]")
    var k_args: List[Scalar[sj.f64]] = [3.0]
    var result = solve_ivp[sj.f64](
        decay[sj.f64], (0.0, 1.0), y0, args=k_args^, atol=1e-10, rtol=1e-10
    )
    assert_true(result.success)
    var n_last = result.t.shape[0] - 1
    assert_almost_equal(result.t.item(n_last), 1.0, atol=1e-10)
    assert_almost_equal(result.y.item(0, n_last), 2.0 * exp(-3.0), atol=1e-6)


def test_captured_decay_rate_with_lowercase_method() raises:
    var rate = Float64(2.0)

    def decay(
        t: Float64, y: nm.NDArray[sj.f64]
    ) raises {rate} -> nm.NDArray[sj.f64]:
        return y * (-rate)

    var y0 = nm.fromstring[sj.f64]("[1.0]")
    var result = solve_ivp[sj.f64, method="rk45"](
        decay, (0.0, 1.0), y0, atol=1e-10, rtol=1e-10
    )
    assert_true(result.success)
    assert_almost_equal(
        result.y.item(0, len(result.t) - 1), exp(-2.0), atol=1e-6
    )


def test_shm_energy_conserved() raises:
    """`y'' = -y` as `[theta, omega]' = [omega, -theta]`: exact solution
    `theta(t) = cos(t)`, `omega(t) = -sin(t)`, and `theta^2 + omega^2 == 1`
    (energy conservation) at every point."""

    def shm[
        dtype: DType
    ](t: Scalar[dtype], y: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        var out = nm.zeros[dtype](nm.Shape(2))
        out.store(0, val=y.load(1))
        out.store(1, val=-y.load(0))
        return out^

    var y0 = nm.fromstring[sj.f64]("[1.0, 0.0]")
    var t_eval = nm.fromstring[sj.f64]("[0.5, 1.0, 1.5, 2.0]")
    var result = solve_ivp[sj.f64](
        shm[sj.f64], (0.0, 2.0), y0, t_eval=t_eval^, atol=1e-10, rtol=1e-10
    )
    assert_true(result.success)

    for j in range(4):
        var t = result.t.item(j)
        assert_almost_equal(result.y.item(0, j), cos(t), atol=1e-6)
        assert_almost_equal(result.y.item(1, j), -sin(t), atol=1e-6)
        var energy = result.y.item(0, j) * result.y.item(0, j) + result.y.item(
            1, j
        ) * result.y.item(1, j)
        assert_almost_equal(energy, 1.0, atol=1e-6)


def test_linear_system() raises:
    """`dy/dt = diag(-1, -2) @ y` decouples into two independent exponentials.
    """

    def linsys[
        dtype: DType
    ](t: Scalar[dtype], y: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        var out = nm.zeros[dtype](nm.Shape(2))
        out.store(0, val=-y.load(0))
        out.store(1, val=-2.0 * y.load(1))
        return out^

    var y0 = nm.fromstring[sj.f64]("[1.0, 1.0]")
    var result = solve_ivp[sj.f64](
        linsys[sj.f64], (0.0, 1.0), y0, atol=1e-10, rtol=1e-10
    )
    assert_true(result.success)
    var n_last = result.t.shape[0] - 1
    assert_almost_equal(result.y.item(0, n_last), exp(-1.0), atol=1e-6)
    assert_almost_equal(result.y.item(1, n_last), exp(-2.0), atol=1e-6)


def test_fast_decay_converges_despite_rejections() raises:
    """A fast-decaying problem forces the adaptive controller to shrink (and
    sometimes reject) steps; the solver should still converge to the exact
    solution."""

    def fast_decay[
        dtype: DType
    ](t: Scalar[dtype], y: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        return y * (-50.0)

    var y0 = nm.fromstring[sj.f64]("[1.0]")
    var result = solve_ivp[sj.f64](
        fast_decay[sj.f64], (0.0, 1.0), y0, atol=1e-12, rtol=1e-10
    )
    assert_true(result.success)
    assert_true(result.nsteps > 1, "Expected more than one step")
    var n_last = result.t.shape[0] - 1
    assert_almost_equal(result.y.item(0, n_last), exp(-50.0), atol=1e-9)


def test_backward_snapshots_after_rejection() raises:
    """An oversized first step must leave the accepted trajectory intact."""

    def rhs(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return y * 2.0

    var y0 = nm.fromstring[sj.f64]("[1.0, -2.0]")
    var result = solve_ivp[sj.f64](
        rhs, (1.0, 0.0), y0, first_step=1.0, atol=1e-10, rtol=1e-10
    )
    assert_true(result.success)
    assert_true(result.nsteps > len(result.t) - 1)
    assert_equal(result.nfev, 1 + 6 * result.nsteps)
    assert_equal(result.t.item(0), Float64(1))
    assert_equal(result.t.item(len(result.t) - 1), Float64(0))
    for j in range(len(result.t)):
        var t = result.t.item(j)
        if j > 0:
            assert_true(t < result.t.item(j - 1))
        var expected = exp(2.0 * (t - 1.0))
        assert_almost_equal(result.y.item(0, j), expected, atol=1e-8)
        assert_almost_equal(result.y.item(1, j), -2.0 * expected, atol=1e-8)


def test_float32_nonlinear_system_after_rejection() raises:
    """The coupled system x'=-x², z'=xz has x=1/(1+t), z=1+t."""

    def rhs(t: Float32, y: nm.NDArray[sj.f32]) raises -> nm.NDArray[sj.f32]:
        var out = nm.zeros[sj.f32](nm.Shape(2))
        var x = y.load(0)
        out.store(0, val=-x * x)
        out.store(1, val=x * y.load(1))
        return out^

    var y0 = nm.fromstring[sj.f32]("[1.0, 1.0]")
    var result = solve_ivp[sj.f32](
        rhs,
        (Float32(0), Float32(1)),
        y0,
        first_step=Float32(1),
        atol=Float32(1e-6),
        rtol=Float32(1e-6),
    )
    assert_true(result.success)
    assert_true(result.nsteps > len(result.t) - 1)
    assert_equal(result.nfev, 1 + 6 * result.nsteps)
    assert_equal(result.t.item(len(result.t) - 1), Float32(1))
    for j in range(len(result.t)):
        var expected = Float32(1) + result.t.item(j)
        assert_almost_equal(
            result.y.item(0, j), Float32(1) / expected, atol=1e-5
        )
        assert_almost_equal(result.y.item(1, j), expected, atol=1e-5)


def test_rhs_returning_state_view() raises:
    """A callback may return a view that shares storage with its stage state."""

    def rhs(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return y.view_with_layout(y.shape, y.strides, y.offset)

    var y0 = nm.fromstring[sj.f64]("[1, -2]")
    var result = solve_ivp[sj.f64](
        rhs, (0.0, 1.0), y0, first_step=1.0, atol=1e-10, rtol=1e-10
    )
    assert_true(result.success)
    assert_true(result.nsteps > len(result.t) - 1)
    assert_equal(result.nfev, 1 + 6 * result.nsteps)
    for j in range(len(result.t)):
        var expected = exp(result.t.item(j))
        assert_almost_equal(result.y.item(0, j), expected, atol=1e-8)
        assert_almost_equal(result.y.item(1, j), -2.0 * expected, atol=1e-8)


def test_strided_initial_state_and_rhs() raises:
    def rhs(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        var padded = nm.zeros[sj.f64](nm.Shape(4))
        padded.store(0, val=-y.item(0))
        padded.store(1, val=nan[sj.f64]())
        padded.store(2, val=2.0 * y.item(1))
        padded.store(3, val=nan[sj.f64]())
        return padded[0:4:2]

    var initial = nm.fromstring[sj.f64]("[1, 1000, -2, 1000]")
    var y0 = initial[0:4:2]
    var result = solve_ivp[sj.f64](
        rhs, (0.0, 1.0), y0, first_step=0.5, atol=1e-10, rtol=1e-10
    )
    assert_true(result.success)
    assert_equal(result.nfev, 1 + 6 * result.nsteps)
    assert_equal(result.y.item(0, 0), Float64(1))
    assert_equal(result.y.item(1, 0), Float64(-2))
    var last = len(result.t) - 1
    assert_equal(result.t.item(last), Float64(1))
    assert_almost_equal(result.y.item(0, last), exp(-1.0), atol=1e-8)
    assert_almost_equal(result.y.item(1, last), -2.0 * exp(2.0), atol=1e-8)


def test_t_eval_interpolation() raises:
    """`t_eval` at points off the natural step grid still tracks the
    closed-form solution, within the (looser) interpolation tolerance."""

    def decay[
        dtype: DType
    ](t: Scalar[dtype], y: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        return y * (-1.0)

    var y0 = nm.fromstring[sj.f64]("[1.0]")
    var t_eval = nm.fromstring[sj.f64]("[0.3, 0.7, 1.1, 1.5]")
    var result = solve_ivp[sj.f64](
        decay[sj.f64], (0.0, 2.0), y0, t_eval=t_eval^, atol=1e-10, rtol=1e-10
    )
    assert_true(result.success)
    assert_true(result.t.shape[0] == 4)

    for j in range(4):
        var t = result.t.item(j)
        assert_almost_equal(result.y.item(0, j), exp(-t), atol=1e-5)


def test_first_step_and_max_step_respected() raises:
    """An explicit `first_step`/`max_step` still converges to the oracle,
    and no accepted step exceeds `max_step`."""

    def decay[
        dtype: DType
    ](t: Scalar[dtype], y: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
        return y * (-1.0)

    var y0 = nm.fromstring[sj.f64]("[1.0]")
    var result = solve_ivp[sj.f64](
        decay[sj.f64], (0.0, 1.0), y0, first_step=0.01, max_step=0.05
    )
    assert_true(result.success)

    var n = result.t.shape[0]
    for j in range(1, n):
        var dt = result.t.item(j) - result.t.item(j - 1)
        assert_true(dt <= 0.05 + 1e-9, "Step exceeded max_step")

    var n_last = n - 1
    assert_almost_equal(result.y.item(0, n_last), exp(-1.0), atol=1e-6)


def _stationary(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
    return y * 0.0


def test_budget_preserves_only_reached_times() raises:
    def drift(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        var out = nm.NDArray[sj.f64](nm.Shape(2))
        out.store(0, val=Float64(1))
        out.store(1, val=Float64(-2))
        return out^

    var y0 = nm.fromstring[sj.f64]("[2, 3]")
    var times = nm.fromstring[sj.f64]("[1, 0.875, 0.75, 0.5, 0]")
    var result = solve_ivp[sj.f64](
        drift, (1.0, 0.0), y0, t_eval=times^, first_step=0.25, maxiter=1
    )
    assert_equal(result.success, False)
    assert_equal(result.status, -2)
    assert_equal(result.nsteps, 1)
    assert_equal(result.nfev, 7)
    assert_equal(len(result.t), 3)
    assert_equal(result.y.shape[0], 2)
    assert_equal(result.y.shape[1], 3)
    # Both rows must use the returned width (3), not the requested width (5).
    for j in range(3):
        var dt = Float64(j) * 0.125
        assert_equal(result.t.item(j), 1.0 - dt)
        assert_almost_equal(result.y.item(0, j), 2.0 - dt, atol=1e-12)
        assert_almost_equal(result.y.item(1, j), 3.0 + 2.0 * dt, atol=1e-12)


def test_budget_expires_before_first_requested_sample() raises:
    var y0 = nm.fromstring[sj.f64]("[2, 3]")
    var times = nm.fromstring[sj.f64]("[0.5, 1]")
    var result = solve_ivp[sj.f64](
        _stationary, (0.0, 1.0), y0, t_eval=times^, first_step=0.25, maxiter=1
    )
    assert_equal(result.status, -2)
    assert_equal(result.nsteps, 1)
    assert_equal(result.nfev, 7)
    assert_equal(len(result.t), 0)
    assert_equal(result.y.shape[0], 2)
    assert_equal(result.y.shape[1], 0)


def test_partial_grid_after_output_growth() raises:
    var y0 = nm.zeros[sj.f64](nm.Shape(256))
    for i in range(256):
        y0.store(i, val=Float64(i + 1))
    var times = nm.zeros[sj.f64](nm.Shape(1025))
    for j in range(1025):
        times.store(j, val=Float64(j) / 1024.0)

    var result = solve_ivp[sj.f64](
        _stationary, (0.0, 1.0), y0, t_eval=times^, first_step=0.75, maxiter=1
    )
    assert_equal(result.status, -2)
    assert_equal(result.nsteps, 1)
    assert_equal(len(result.t), 769)
    assert_equal(result.y.shape[0], 256)
    assert_equal(result.y.shape[1], 769)
    # Samples span the initial 1 MiB capacity and its expanded buffer.
    for j in [0, 511, 512, 768]:
        assert_equal(result.t.item(j), Float64(j) / 1024.0)
        for i in [0, 127, 255]:
            assert_almost_equal(result.y.item(i, j), Float64(i + 1), atol=1e-12)


def test_rejected_attempt_consumes_budget() raises:
    def stiff(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return y * (-50.0)

    var y0 = nm.fromstring[sj.f64]("[1]")
    var result = solve_ivp[sj.f64](
        stiff, (0.0, 1.0), y0, first_step=1.0, maxiter=1
    )
    assert_equal(result.status, -2)
    assert_equal(result.nsteps, 1)
    assert_equal(result.nfev, 7)
    assert_equal(len(result.t), 1)
    assert_equal(result.y.item(0, 0), Float64(1))


def test_non_finite_stage_preserves_accepted_points() raises:
    var calls = 0

    def rhs(
        t: Float64, y: nm.NDArray[sj.f64]
    ) raises {mut calls} -> nm.NDArray[sj.f64]:
        calls += 1
        if t > 0.25:
            return y * nan[sj.f64]()
        return y * 0.0

    var y0 = nm.fromstring[sj.f64]("[4]")
    var result = solve_ivp[sj.f64](rhs, (0.0, 1.0), y0, first_step=0.25)
    assert_equal(result.success, False)
    assert_equal(result.status, -3)
    assert_equal(result.nfev, calls)
    assert_equal(calls, 8)
    assert_equal(result.nsteps, 2)
    assert_equal(len(result.t), 2)
    assert_equal(result.t.item(1), Float64(0.25))
    assert_equal(result.y.item(0, 1), Float64(4))


def test_non_finite_stage_state_precedes_callback() raises:
    var calls = 0

    def rhs(
        t: Float64, y: nm.NDArray[sj.f64]
    ) raises {mut calls} -> nm.NDArray[sj.f64]:
        calls += 1
        var out = nm.zeros[sj.f64](nm.Shape(2))
        if calls == 2:
            out.store(1, val=Float64(1e308))
        return out^

    var y0 = nm.fromstring[sj.f64]("[1, 2]")
    # The second derivative is finite, but the third stage state overflows.
    var result = solve_ivp[sj.f64](rhs, (0.0, 10.0), y0, first_step=10.0)
    assert_equal(result.success, False)
    assert_equal(result.status, -3)
    assert_equal(result.nsteps, 1)
    assert_equal(result.nfev, 2)
    assert_equal(calls, 2)
    assert_equal(len(result.t), 1)
    assert_equal(result.t.item(0), Float64(0))
    assert_equal(result.y.item(0, 0), Float64(1))
    assert_equal(result.y.item(1, 0), Float64(2))


def test_initial_failure_has_no_future_samples() raises:
    def invalid(t: Float64, y: nm.NDArray[sj.f64]) raises -> nm.NDArray[sj.f64]:
        return y * nan[sj.f64]()

    var y0 = nm.fromstring[sj.f64]("[1]")
    var times = nm.fromstring[sj.f64]("[0.5, 1]")
    var result = solve_ivp[sj.f64](invalid, (0.0, 1.0), y0, t_eval=times^)
    assert_equal(result.status, -3)
    assert_equal(result.nfev, 1)
    assert_equal(result.nsteps, 0)
    assert_equal(result.t.shape[0], 0)
    assert_equal(result.y.shape[1], 0)


def test_zero_interval_preserves_initial_sample() raises:
    var y0 = nm.fromstring[sj.f64]("[1]")
    var times = nm.fromstring[sj.f64]("[0.5]")
    var result = solve_ivp[sj.f64](_stationary, (0.5, 0.5), y0, t_eval=times^)
    assert_true(result.success)
    assert_equal(result.nfev, 0)
    assert_equal(result.nsteps, 0)
    assert_equal(len(result.t), 1)
    assert_equal(result.y.item(0, 0), Float64(1))


def test_invalid_inputs_precede_rhs() raises:
    var calls = 0

    def rhs(
        t: Float64, y: nm.NDArray[sj.f64]
    ) raises {mut calls} -> nm.NDArray[sj.f64]:
        calls += 1
        return y.copy()

    var y0 = nm.fromstring[sj.f64]("[1]")
    var span = (Float64(0), Float64(1))
    var names: List[String] = [
        "maxiter",
        "atol",
        "rtol",
        "atol, rtol",
        "max_step",
        "first_step",
        "t_eval",
        "t_eval",
    ]
    for i in range(len(names)):
        try:
            if i == 0:
                _ = solve_ivp[sj.f64](rhs, span, y0, maxiter=-1)
            elif i == 1:
                _ = solve_ivp[sj.f64](rhs, span, y0, atol=-1.0)
            elif i == 2:
                _ = solve_ivp[sj.f64](rhs, span, y0, rtol=nan[sj.f64]())
            elif i == 3:
                _ = solve_ivp[sj.f64](rhs, span, y0, atol=0.0, rtol=0.0)
            elif i == 4:
                _ = solve_ivp[sj.f64](rhs, span, y0, max_step=0.0)
            elif i == 5:
                _ = solve_ivp[sj.f64](rhs, span, y0, first_step=-1.0)
            else:
                var points = nm.fromstring[sj.f64](
                    "[0.5, 0.25]" if i == 6 else "[1.5]"
                )
                _ = solve_ivp[sj.f64](rhs, span, y0, t_eval=points^)
        except e:
            assert_true(names[i] in String(e))
            continue
        raise Error("Expected invalid input " + names[i])
    assert_equal(calls, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
