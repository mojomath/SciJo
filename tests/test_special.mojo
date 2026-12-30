# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import exp, isnan, log, pi, sqrt
from std.testing import assert_almost_equal, assert_true, TestSuite
from std.utils.numerics import inf, nan, neg_inf

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo import f32, f64
from scijo.special import (
    airy_ai,
    airy_bi,
    beta,
    beta_inc,
    bessel_i0,
    bessel_i1,
    bessel_in,
    bessel_j0,
    bessel_j1,
    bessel_jn,
    bessel_k0,
    bessel_k1,
    bessel_kn,
    bessel_y0,
    bessel_y1,
    bessel_yn,
    digamma,
    erf,
    erfc,
    gamma,
    gamma_inc,
    gamma_incc,
    legendre,
    lnbeta,
    lngamma,
    polygamma,
)
from scijo.types import Dual, Numeric, Primal, variable


# ===----------------------------------------------------------------------=== #
# Level 1 (`scijo.special`, plain `Scalar`): values against the scipy oracle
# (`pixi run -e test python3 -c "from scipy.special import ..."`, recorded
# in each assertion's comment) and against identities that need no oracle.
# ===----------------------------------------------------------------------=== #


def test_gamma_matches_oracle_and_factorial() raises:
    assert_almost_equal(gamma(Scalar[f64](5.0)), 24.0, msg="gamma(5) == 4!")
    assert_almost_equal(
        gamma(Scalar[f64](2.5)), 1.329340388179137, msg="gamma(2.5)"
    )
    assert_almost_equal(gamma(Scalar[f64](0.5)), sqrt(pi), msg="gamma(0.5)")


def test_gamma_reflection_poles() raises:
    assert_true(gamma(Float64(0.0)) == inf[f64]())
    assert_true(gamma(Float64(-0.0)) == neg_inf[f64]())
    assert_true(isnan(gamma(Float64(-3.0))))
    assert_true(isnan(gamma(Float32(-1.0))))
    assert_true(lngamma(Float64(-3.0)) == inf[f64]())
    assert_true(lngamma(Float32(0.0)) == inf[f32]())
    assert_true(lngamma(Float32(-1.0)) == inf[f32]())
    assert_almost_equal(gamma(Float64(-0.5)), -2.0 * sqrt(pi))
    assert_true(isnan(gamma(variable(-2.0)).value.v[0]))
    assert_true(lngamma(variable(-2.0)).value.v[0] == inf[f64]())


def test_gamma_stays_finite_when_lanczos_power_overflows() raises:
    assert_almost_equal(gamma(Scalar[f64](150.0)) / 3.80892263763057e260, 1.0)
    assert_almost_equal(
        gamma(Scalar[f32](30.0)) / 8.841761993739702e30, 1.0, atol=2e-5
    )


def test_beta_inc_propagates_nan_argument() raises:
    assert_true(isnan(beta_inc(Scalar[f64](2.0), Scalar[f64](3.0), nan[f64]())))


def test_lngamma_matches_oracle_and_stays_finite() raises:
    assert_almost_equal(
        lngamma(Scalar[f64](171.0)),
        706.5730622457875,
        msg="lngamma(171), where gamma(171) is near overflow f64",
    )


def test_digamma_matches_oracle() raises:
    assert_almost_equal(
        digamma(Scalar[f64](1.0)), -0.5772156649015329, msg="digamma(1)"
    )
    assert_almost_equal(
        digamma(Scalar[f64](2.5)), 0.7031566406452432, msg="digamma(2.5)"
    )


def test_erf_matches_oracle_and_odd_symmetry() raises:
    assert_almost_equal(erf(Scalar[f64](1.0)), 0.8427007929497148, msg="erf(1)")
    assert_almost_equal(
        erf(Scalar[f64](-1.0)), -0.8427007929497148, msg="erf is odd"
    )
    assert_almost_equal(
        erf(Scalar[f64](1.0)) + erfc(Scalar[f64](1.0)),
        1.0,
        msg="erf(x) + erfc(x) == 1",
    )
    assert_almost_equal(
        erfc(Scalar[f64](5.0)),
        1.5374597944280353e-12,
        atol=1e-20,
        msg="erfc(5), where 1 - erf(5) would lose all its digits",
    )


def test_beta_matches_oracle_and_gamma_relation() raises:
    assert_almost_equal(
        beta(Scalar[f64](2.0), Scalar[f64](3.0)),
        0.08333333333333333,
        msg="beta(2, 3)",
    )
    assert_almost_equal(
        lnbeta(Scalar[f64](2.5), Scalar[f64](4.5)),
        -3.8408317706947397,
        msg="lnbeta(2.5, 4.5)",
    )
    assert_almost_equal(
        beta(Scalar[f64](2.5), Scalar[f64](4.5)),
        beta(Scalar[f64](4.5), Scalar[f64](2.5)),
        msg="beta(a, b) == beta(b, a)",
    )


def test_gamma_inc_matches_oracle_and_boundaries() raises:
    assert_almost_equal(
        gamma_inc(Scalar[f64](2.0), Scalar[f64](1.0)),
        0.2642411176571153,
        msg="gamma_inc(2, 1)",
    )
    assert_almost_equal(
        gamma_incc(Scalar[f64](2.0), Scalar[f64](1.0)),
        0.7357588823428847,
        msg="gamma_incc(2, 1)",
    )
    assert_almost_equal(
        gamma_inc(Scalar[f64](0.5), Scalar[f64](0.5)),
        0.6826894921370859,
        msg="gamma_inc(0.5, 0.5), past the series/CF threshold",
    )
    assert_almost_equal(
        gamma_inc(Scalar[f64](3.0), Scalar[f64](0.0)),
        0.0,
        msg="gamma_inc(a, 0) == 0",
    )
    assert_almost_equal(
        gamma_inc(Scalar[f64](2.5), Scalar[f64](4.0))
        + gamma_incc(Scalar[f64](2.5), Scalar[f64](4.0)),
        1.0,
        msg="P(a, x) + Q(a, x) == 1",
    )
    assert_almost_equal(
        gamma_inc(Scalar[f64](1.0), Scalar[f64](2.0)),
        1.0 - exp(Scalar[f64](-2.0)),
        msg="gamma_inc(1, x) == 1 - exp(-x), the exponential CDF",
    )


def test_float32_incomplete_gamma_values() raises:
    var a = Primal[f32](2.0)
    var x = Primal[f32](4.0)
    var expected_q = Float32(5.0) * exp(Float32(-4.0))
    assert_almost_equal(gamma_incc(a, x).v[0], expected_q, atol=2e-6)
    assert_almost_equal(gamma_inc(a, x).v[0], 1.0 - expected_q, atol=2e-6)
    assert_almost_equal(
        gamma_inc(Float32(2.0), Float32(1.0)),
        1.0 - 2.0 * exp(Float32(-1.0)),
        atol=2e-6,
    )


def test_beta_inc_matches_oracle_and_boundaries() raises:
    assert_almost_equal(
        beta_inc(Scalar[f64](2.0), Scalar[f64](3.0), Scalar[f64](0.4)),
        0.5247999999999999,
        msg="beta_inc(2, 3, 0.4)",
    )
    assert_almost_equal(
        beta_inc(Scalar[f64](0.5), Scalar[f64](0.5), Scalar[f64](0.3)),
        0.36901011956554536,
        msg="beta_inc(0.5, 0.5, 0.3), past the continued-fraction threshold",
    )
    assert_almost_equal(
        beta_inc(Scalar[f64](2.0), Scalar[f64](3.0), Scalar[f64](0.0)),
        0.0,
        msg="beta_inc(a, b, 0) == 0",
    )
    assert_almost_equal(
        beta_inc(Scalar[f64](2.0), Scalar[f64](3.0), Scalar[f64](1.0)),
        1.0,
        msg="beta_inc(a, b, 1) == 1",
    )
    assert_almost_equal(
        beta_inc(Scalar[f64](2.0), Scalar[f64](3.0), Scalar[f64](0.4))
        + beta_inc(Scalar[f64](3.0), Scalar[f64](2.0), Scalar[f64](0.6)),
        1.0,
        msg="I_x(a, b) == 1 - I_(1-x)(b, a)",
    )
    assert_almost_equal(
        beta_inc(Scalar[f64](1.0), Scalar[f64](1.0), Scalar[f64](0.37)),
        0.37,
        msg="beta_inc(1, 1, x) == x, the uniform CDF",
    )


def test_bessel_matches_oracle() raises:
    assert_almost_equal(bessel_j0(Scalar[f64](2.0)), 0.22389077914123562)
    assert_almost_equal(bessel_j1(Scalar[f64](2.0)), 0.5767248077568734)
    assert_almost_equal(bessel_y0(Scalar[f64](2.0)), 0.5103756726497451)
    assert_almost_equal(bessel_y1(Scalar[f64](2.0)), -0.10703243154093758)
    assert_almost_equal(bessel_i0(Scalar[f64](2.0)), 2.279585302336067)
    assert_almost_equal(bessel_i1(Scalar[f64](2.0)), 1.5906368546373295)
    assert_almost_equal(bessel_k0(Scalar[f64](2.0)), 0.1138938727495334)
    assert_almost_equal(bessel_k1(Scalar[f64](2.0)), 0.13986588181652246)


def test_bessel_wronskian_identity() raises:
    """`J0(x)*Y1(x) - J1(x)*Y0(x) == -2/(pi*x)`, true for every `x`, and
    independent of the series/asymptotic split each side was computed with
    (checked at a series-branch and an asymptotic-branch point)."""
    for x in [2.0, 30.0]:
        var lhs = bessel_j0(Scalar[f64](x)) * bessel_y1(Scalar[f64](x)) - (
            bessel_j1(Scalar[f64](x)) * bessel_y0(Scalar[f64](x))
        )
        var rhs = -2.0 / (pi * x)
        assert_almost_equal(lhs, rhs, msg="Bessel Wronskian at x=" + String(x))


def test_bessel_asymptotic_branch_matches_oracle() raises:
    """Past each function's series/asymptotic threshold (`x >= 15` for
    `J`/`Y`/`I`, `x >= 8` for `K`), it's the asymptotic expansion being
    checked here, not the series."""
    assert_almost_equal(
        bessel_j0(Scalar[f64](20.0)), 0.16702466434058313, msg="J0(20)"
    )
    assert_almost_equal(
        bessel_k0(Scalar[f64](10.0)),
        1.778006231616765e-05,
        atol=1e-12,
        msg="K0(10)",
    )


def test_negative_recurrence_orders() raises:
    """Invalid orders must be rejected before zero shortcuts and recurrences."""
    var min_int = ~Int(~UInt(0) >> 1)
    for n in [min_int, -2, -1]:
        assert_true(isnan(legendre(n, Float32(0.5))))
        assert_true(isnan(bessel_jn(n, Float64(0.0))))
        assert_true(isnan(bessel_in(n, Float32(0.0))))
        assert_true(isnan(bessel_yn(n, Float64(1.0))))
        assert_true(isnan(bessel_kn(n, Float32(1.0))))

    var x = variable(0.5)
    assert_true(isnan(legendre(-1, x).value.v[0]))
    assert_true(isnan(bessel_jn(-1, x).value.v[0]))
    assert_true(isnan(bessel_in(-1, x).value.v[0]))
    assert_true(isnan(bessel_yn(-1, x).value.v[0]))
    assert_true(isnan(bessel_kn(-1, x).value.v[0]))


def test_zero_recurrence_orders() raises:
    var x = Float64(0.5)
    assert_almost_equal(legendre(0, x), 1.0)
    assert_almost_equal(bessel_jn(0, x), bessel_j0(x))
    assert_almost_equal(bessel_in(0, x), bessel_i0(x))
    assert_almost_equal(bessel_yn(0, x), bessel_y0(x))
    assert_almost_equal(bessel_kn(0, x), bessel_k0(x))


def test_bessel_n_matches_oracle_and_order01() raises:
    """General-order Bessel functions, checked against scipy at both a
    Miller's-algorithm point (`J_n`/`I_n` with `n > x`) and a direct
    forward-recurrence point (`n <= x`), plus agreement with the order-0/1
    functions at `n = 0, 1`."""
    assert_almost_equal(
        bessel_jn(2, Scalar[f64](1.0)), 0.1149034849319005, msg="J2(1), n > x"
    )
    assert_almost_equal(
        bessel_jn(2, Scalar[f64](20.0)),
        -0.16034135192299823,
        msg="J2(20), n <= x",
    )
    assert_almost_equal(
        bessel_jn(10, Scalar[f64](0.5)),
        2.613177360822802e-13,
        atol=1e-20,
        msg="J10(0.5), deep in the Miller's-algorithm regime",
    )
    assert_almost_equal(
        bessel_yn(5, Scalar[f64](20.0)), -0.10003576788953245, msg="Y5(20)"
    )
    assert_almost_equal(
        bessel_in(2, Scalar[f64](5.0)), 17.505614966624236, msg="I2(5)"
    )
    assert_almost_equal(
        bessel_kn(10, Scalar[f64](1.0)),
        180713289.90102947,
        rtol=1e-4,
        msg="K10(1)",
    )
    assert_almost_equal(
        bessel_jn(0, Scalar[f64](3.0)),
        bessel_j0(Scalar[f64](3.0)),
        msg="J_0 == J0",
    )
    assert_almost_equal(
        bessel_jn(1, Scalar[f64](3.0)),
        bessel_j1(Scalar[f64](3.0)),
        msg="J_1 == J1",
    )


def test_bessel_n_recurrence_identity() raises:
    """`J_{n-1}(x) + J_{n+1}(x) == (2n/x)*J_n(x)`, true for every order and
    independent of which branch (`x > n` or Miller's algorithm) each side
    was computed with."""
    var x = Scalar[f64](5.0)
    var lhs = bessel_jn(2, x) + bessel_jn(4, x)
    var rhs = (2.0 * 3.0 / 5.0) * bessel_jn(3, x)
    assert_almost_equal(lhs, rhs, msg="J2(5) + J4(5) == (6/5)*J3(5)")


# ===----------------------------------------------------------------------=== #
# Level 2 (the generic `scijo.special` overloads, run through `Dual`): every
# derivative here falls out of `Dual`'s own chain-rule arithmetic - there is
# no hand-written derivative formula anywhere in `scijo.special` to call.
# The expected values below are still the closed-form derivative, used only
# to check the *result* is exact, the same "no finite-difference tolerance
# needed" pattern as `tests/test_types.mojo`.
# ===----------------------------------------------------------------------=== #


def erf_fn[T: Numeric](x: T) -> T:
    return erf(x)


def gamma_fn[T: Numeric](x: T) -> T:
    return gamma(x)


def digamma_fn[T: Numeric](x: T) -> T:
    return digamma(x)


def bessel_j0_fn[T: Numeric](x: T) -> T:
    return bessel_j0(x)


def bessel_j1_fn[T: Numeric](x: T) -> T:
    return bessel_j1(x)


def bessel_y0_fn[T: Numeric](x: T) -> T:
    return bessel_y0(x)


def bessel_i1_fn[T: Numeric](x: T) -> T:
    return bessel_i1(x)


def bessel_k1_fn[T: Numeric](x: T) -> T:
    return bessel_k1(x)


def gamma_inc_fn[T: Numeric](a: T, x: T) -> T:
    return gamma_inc(a, x)


def beta_inc_fn[T: Numeric](a: T, b: T, x: T) -> T:
    return beta_inc(a, b, x)


def test_dual_erf_derivative() raises:
    var x0 = 0.8
    var x = variable(x0)
    var result = erf_fn(x)
    assert_almost_equal(result.value.v, erf(Scalar[f64](x0)), msg="erf(0.8)")
    var expected_deriv = (2.0 / sqrt(pi)) * exp(-(x0 * x0))
    assert_almost_equal(
        result.deriv.v,
        expected_deriv,
        msg="d/dx erf(x) = (2/sqrt(pi)) * exp(-x^2)",
    )


def test_dual_gamma_derivative() raises:
    """`d/dx Gamma(x) = Gamma(x) * psi(x)`, previously impossible to give
    `Dual` without an unbounded `digamma -> trigamma -> ...` dependency
    chain - no longer an issue, since there is no hand-written derivative
    formula to need one."""
    var x0 = 2.5
    var x = variable(x0)
    var result = gamma_fn(x)
    assert_almost_equal(
        result.value.v, gamma(Scalar[f64](x0)), msg="gamma(2.5)"
    )
    var expected_deriv = gamma(Scalar[f64](x0)) * digamma(Scalar[f64](x0))
    assert_almost_equal(
        result.deriv.v, expected_deriv, msg="d/dx Gamma(x) = Gamma(x)*psi(x)"
    )


def test_dual_digamma_derivative() raises:
    """`d/dx psi(x) = trigamma(x) = polygamma(1, x)`, checked exactly now
    that `scijo.special` has a `polygamma` oracle - no finite difference
    needed."""
    var x0 = 2.5
    var x = variable(x0)
    var result = digamma_fn(x)
    assert_almost_equal(
        result.value.v, digamma(Scalar[f64](x0)), msg="digamma(2.5)"
    )
    var expected_deriv = polygamma(1, Scalar[f64](x0))
    assert_almost_equal(
        result.deriv.v, expected_deriv, msg="d/dx psi(x) = trigamma(x)"
    )


def test_polygamma_outside_domain() raises:
    assert_true(isnan(polygamma(-1, Float64(1.0))))
    assert_true(isnan(polygamma(1, Float64(0.0))))
    assert_true(isnan(polygamma(1, Float64(-1e30))))
    assert_almost_equal(polygamma(0, Float64(-0.5)), digamma(Float64(-0.5)))


def test_polygamma_matches_oracle_and_digamma() raises:
    assert_almost_equal(
        polygamma(1, Scalar[f64](2.5)), 0.4903577561002349, msg="trigamma(2.5)"
    )
    assert_almost_equal(
        polygamma(1, Scalar[f64](1.0)),
        1.6449340668482266,
        msg="trigamma(1) == pi^2/6",
    )
    assert_almost_equal(
        polygamma(2, Scalar[f64](1.5)),
        -0.8287966442343201,
        msg="tetragamma(1.5)",
    )
    assert_almost_equal(
        polygamma(3, Scalar[f64](0.7)),
        25.879149678427744,
        msg="polygamma(3, 0.7)",
    )
    assert_almost_equal(
        polygamma(0, Scalar[f64](2.5)),
        digamma(Scalar[f64](2.5)),
        msg="polygamma(0, x) == digamma(x)",
    )


def polygamma1_fn[T: Numeric](x: T) -> T:
    return polygamma(1, x)


def test_dual_trigamma_derivative() raises:
    """`d/dx trigamma(x) = tetragamma(x) = polygamma(2, x)`, the same
    free-derivative chain one level deeper."""
    var x0 = 2.5
    var x = variable(x0)
    var result = polygamma1_fn(x)
    assert_almost_equal(
        result.value.v, polygamma(1, Scalar[f64](x0)), msg="trigamma(2.5)"
    )
    var expected_deriv = polygamma(2, Scalar[f64](x0))
    assert_almost_equal(
        result.deriv.v, expected_deriv, msg="d/dx trigamma(x) = tetragamma(x)"
    )


def test_dual_bessel_j0_derivative() raises:
    """`d/dx J0(x) = -J1(x)`."""
    var x0 = 3.0
    var x = variable(x0)
    var result = bessel_j0_fn(x)
    assert_almost_equal(result.value.v, bessel_j0(Scalar[f64](x0)))
    assert_almost_equal(result.deriv.v, -bessel_j1(Scalar[f64](x0)))


def test_dual_bessel_j1_derivative() raises:
    """`d/dx J1(x) = J0(x) - J1(x)/x`."""
    var x0 = 3.0
    var x = variable(x0)
    var result = bessel_j1_fn(x)
    assert_almost_equal(result.value.v, bessel_j1(Scalar[f64](x0)))
    var expected = bessel_j0(Scalar[f64](x0)) - bessel_j1(Scalar[f64](x0)) / x0
    assert_almost_equal(result.deriv.v, expected)


def test_dual_bessel_y0_derivative() raises:
    """`d/dx Y0(x) = -Y1(x)`."""
    var x0 = 3.0
    var x = variable(x0)
    var result = bessel_y0_fn(x)
    assert_almost_equal(result.value.v, bessel_y0(Scalar[f64](x0)))
    assert_almost_equal(result.deriv.v, -bessel_y1(Scalar[f64](x0)))


def test_dual_bessel_i1_derivative() raises:
    """`d/dx I1(x) = I0(x) - I1(x)/x`."""
    var x0 = 2.0
    var x = variable(x0)
    var result = bessel_i1_fn(x)
    assert_almost_equal(result.value.v, bessel_i1(Scalar[f64](x0)))
    var expected = bessel_i0(Scalar[f64](x0)) - bessel_i1(Scalar[f64](x0)) / x0
    assert_almost_equal(result.deriv.v, expected)


def test_dual_bessel_k1_derivative() raises:
    """`d/dx K1(x) = -K0(x) - K1(x)/x`."""
    var x0 = 2.0
    var x = variable(x0)
    var result = bessel_k1_fn(x)
    assert_almost_equal(result.value.v, bessel_k1(Scalar[f64](x0)))
    var expected = -bessel_k0(Scalar[f64](x0)) - bessel_k1(Scalar[f64](x0)) / x0
    assert_almost_equal(result.deriv.v, expected)


def test_dual_gamma_inc_derivative() raises:
    """`d/dx P(a, x) = x^(a-1) * exp(-x) / Gamma(a)`, the gamma pdf, with
    `a` held fixed as a zero-derivative constant."""
    var a0 = 2.5
    var x0 = 1.3
    var a = Dual[Primal[f64]].constant(a0)
    var x = variable(x0)
    var result = gamma_inc_fn(a, x)
    assert_almost_equal(
        result.value.v,
        gamma_inc(Scalar[f64](a0), Scalar[f64](x0)),
        msg="gamma_inc(2.5, 1.3)",
    )
    var expected_deriv = exp(
        (a0 - 1.0) * log(x0) - x0 - lngamma(Scalar[f64](a0))
    )
    assert_almost_equal(
        result.deriv.v,
        expected_deriv,
        msg="d/dx P(a, x) = x^(a-1)*exp(-x)/Gamma(a)",
    )


def test_dual_incomplete_gamma_tail_derivative() raises:
    var a = Dual[Primal[f32]].constant(2.0)
    var x = Dual[Primal[f32]].variable(4.0)
    var p = gamma_inc(a, x)
    var q = gamma_incc(a, x)
    var expected = 4.0 * exp(Float32(-4.0))
    assert_almost_equal(p.deriv.v[0], expected, atol=2e-6)
    assert_almost_equal(q.deriv.v[0], -expected, atol=2e-6)

    var q64 = gamma_incc(Dual[Primal[f64]].constant(2.0), variable(4.0))
    assert_almost_equal(q64.deriv.v[0], -4.0 * exp(-4.0), atol=1e-13)


def test_dual_float32_beta_inc_value_and_derivative() raises:
    var a = Dual[Primal[f32]].constant(2.0)
    var b = Dual[Primal[f32]].constant(2.0)
    var points: List[Float64] = [0.25, 0.75]
    for x0 in points:
        var x = Dual[Primal[f32]].variable(x0)
        var result = beta_inc(a, b, x)
        var xf = Float32(x0)
        assert_almost_equal(
            result.value.v[0], xf * xf * (3.0 - 2.0 * xf), atol=2e-6
        )
        assert_almost_equal(result.deriv.v[0], 6.0 * xf * (1.0 - xf), atol=3e-6)


def test_dual_beta_inc_derivative() raises:
    """`d/dx I_x(a, b) = x^(a-1) * (1-x)^(b-1) / B(a, b)`, the beta pdf,
    with `a` and `b` held fixed as zero-derivative constants."""
    var a0 = 2.5
    var b0 = 3.1
    var x0 = 0.42
    var a = Dual[Primal[f64]].constant(a0)
    var b = Dual[Primal[f64]].constant(b0)
    var x = variable(x0)
    var result = beta_inc_fn(a, b, x)
    assert_almost_equal(
        result.value.v,
        beta_inc(Scalar[f64](a0), Scalar[f64](b0), Scalar[f64](x0)),
        msg="beta_inc(2.5, 3.1, 0.42)",
    )
    var expected_deriv = exp(
        (a0 - 1.0) * log(x0)
        + (b0 - 1.0) * log(1.0 - x0)
        - lnbeta(Scalar[f64](a0), Scalar[f64](b0))
    )
    assert_almost_equal(
        result.deriv.v,
        expected_deriv,
        msg="d/dx I_x(a, b) = x^(a-1)*(1-x)^(b-1)/B(a, b)",
    )


def bessel_j3_fn[T: Numeric](x: T) -> T:
    return bessel_jn(3, x)


def test_dual_bessel_jn_derivative() raises:
    """`d/dx J_n(x) = J_{n-1}(x) - n*J_n(x)/x`, checked at `n = 3`."""
    var x0 = 4.0
    var x = variable(x0)
    var result = bessel_j3_fn(x)
    assert_almost_equal(result.value.v, bessel_jn(3, Scalar[f64](x0)))
    var expected = (
        bessel_jn(2, Scalar[f64](x0)) - 3.0 * bessel_jn(3, Scalar[f64](x0)) / x0
    )
    assert_almost_equal(result.deriv.v, expected)


def test_legendre_matches_oracle_and_order01() raises:
    assert_almost_equal(legendre(2, Scalar[f64](0.5)), -0.125, msg="P2(0.5)")
    assert_almost_equal(
        legendre(5, Scalar[f64](0.3)), 0.3453862499999999, msg="P5(0.3)"
    )
    assert_almost_equal(
        legendre(10, Scalar[f64](-0.7)), 0.08580579553164014, msg="P10(-0.7)"
    )
    assert_almost_equal(legendre(0, Scalar[f64](0.5)), 1.0, msg="P0(x) == 1")
    assert_almost_equal(legendre(1, Scalar[f64](0.5)), 0.5, msg="P1(x) == x")


def legendre3_fn[T: Numeric](x: T) -> T:
    return legendre(3, x)


def test_dual_legendre_derivative() raises:
    """`d/dx P_3(x) = (3*x*P_3(x) - 3*P_2(x)) / (x^2 - 1)`, Bonnet's
    derivative recurrence, checked at `n = 3`."""
    var x0 = 0.4
    var x = variable(x0)
    var result = legendre3_fn(x)
    assert_almost_equal(result.value.v, legendre(3, Scalar[f64](x0)))
    var expected = (
        3.0 * x0 * legendre(3, Scalar[f64](x0))
        - 3.0 * legendre(2, Scalar[f64](x0))
    ) / (x0 * x0 - 1.0)
    assert_almost_equal(result.deriv.v, expected)


def test_airy_matches_oracle_across_both_thresholds() raises:
    """Checked on both sides of the series/asymptotic split for each
    branch (`x < -9`, `-9 <= x < 6`, `x >= 6`)."""
    assert_almost_equal(
        airy_ai(Scalar[f64](-20.0)),
        -0.17640612707798434,
        msg="Ai(-20), oscillatory asymptotic",
    )
    assert_almost_equal(
        airy_ai(Scalar[f64](-5.0)), 0.3507610090241143, msg="Ai(-5), series"
    )
    assert_almost_equal(
        airy_ai(Scalar[f64](0.0)), 0.3550280538878172, msg="Ai(0)"
    )
    assert_almost_equal(
        airy_ai(Scalar[f64](10.0)),
        1.1047532552898654e-10,
        atol=1e-16,
        msg="Ai(10), decaying asymptotic",
    )
    assert_almost_equal(
        airy_bi(Scalar[f64](-20.0)),
        -0.20013930932265164,
        msg="Bi(-20), oscillatory asymptotic",
    )
    assert_almost_equal(
        airy_bi(Scalar[f64](0.0)), 0.6149266274460007, msg="Bi(0)"
    )
    assert_almost_equal(
        airy_bi(Scalar[f64](10.0)),
        455641153.54822654,
        rtol=1e-6,
        msg="Bi(10), growing asymptotic",
    )


def airy_ai_fn[T: Numeric](x: T) -> T:
    return airy_ai(x)


def test_dual_airy_ai_derivative() raises:
    """`d/dx Ai(x) = Ai'(x)`, which `scijo.special` has no closed form
    for - checked against the scipy oracle for `Ai'`, the whole point of
    `airy_ai` being generic: it falls out of the same algorithm for free."""
    var x0 = -5.0
    var x = variable(x0)
    var result = airy_ai_fn(x)
    assert_almost_equal(result.value.v, airy_ai(Scalar[f64](x0)), msg="Ai(-5)")
    assert_almost_equal(result.deriv.v, 0.3271928185544436, msg="Ai'(-5)")


# ===----------------------------------------------------------------------=== #
# Level 3: Multi-lane SIMD[f64, 4] and SIMD[f32, 4] with mixed regimes,
# direct Dual[Float64] / Dual[Float32] / Dual[SIMD[f32, 4]] (no Primal),
# and NaN propagation.
# ===----------------------------------------------------------------------=== #


def _assert_simd_matches_scalar[
    dtype: DType
](
    got: SIMD[dtype, 4],
    expected: SIMD[dtype, 4],
    atol: Float64 = 1e-12,
    rtol: Float64 = 1e-12,
    msg: String = "",
) raises:
    comptime for i in range(4):
        assert_almost_equal(
            Float64(got[i]),
            Float64(expected[i]),
            atol=atol,
            rtol=rtol,
            msg=msg + " lane " + String(i),
        )


def test_simd_f64_mixed_regimes() raises:
    # Gamma / lngamma / digamma / erf / erfc with mixed negative, small,
    # medium, and large regimes in one SIMD[f64, 4] vector.
    var x_all = SIMD[f64, 4](-2.5, 0.25, 2.5, 10.5)
    var exp_gamma = SIMD[f64, 4](
        gamma(x_all[0]), gamma(x_all[1]), gamma(x_all[2]), gamma(x_all[3])
    )
    _assert_simd_matches_scalar(gamma(x_all), exp_gamma, msg="gamma f64x4")

    var exp_lgamma = SIMD[f64, 4](
        lngamma(x_all[0]),
        lngamma(x_all[1]),
        lngamma(x_all[2]),
        lngamma(x_all[3]),
    )
    _assert_simd_matches_scalar(lngamma(x_all), exp_lgamma, msg="lngamma f64x4")

    var exp_digamma = SIMD[f64, 4](
        digamma(x_all[0]),
        digamma(x_all[1]),
        digamma(x_all[2]),
        digamma(x_all[3]),
    )
    _assert_simd_matches_scalar(
        digamma(x_all), exp_digamma, msg="digamma f64x4"
    )

    var x_erf = SIMD[f64, 4](-3.5, -0.5, 0.75, 4.5)
    var exp_erf = SIMD[f64, 4](
        erf(x_erf[0]), erf(x_erf[1]), erf(x_erf[2]), erf(x_erf[3])
    )
    var exp_erfc = SIMD[f64, 4](
        erfc(x_erf[0]), erfc(x_erf[1]), erfc(x_erf[2]), erfc(x_erf[3])
    )
    _assert_simd_matches_scalar(erf(x_erf), exp_erf, msg="erf f64x4")
    _assert_simd_matches_scalar(erfc(x_erf), exp_erfc, msg="erfc f64x4")

    # Polygamma (m=1) and beta on mixed positive regimes (below and above shift=15).
    var x_pos = SIMD[f64, 4](0.4, 2.5, 10.0, 20.0)
    var exp_pg1 = SIMD[f64, 4](
        polygamma(1, x_pos[0]),
        polygamma(1, x_pos[1]),
        polygamma(1, x_pos[2]),
        polygamma(1, x_pos[3]),
    )
    _assert_simd_matches_scalar(
        polygamma(1, x_pos), exp_pg1, msg="polygamma f64x4"
    )

    var b_vec = SIMD[f64, 4](1.5, 3.0, 0.7, 5.0)
    var exp_beta = SIMD[f64, 4](
        beta(x_pos[0], b_vec[0]),
        beta(x_pos[1], b_vec[1]),
        beta(x_pos[2], b_vec[2]),
        beta(x_pos[3], b_vec[3]),
    )
    _assert_simd_matches_scalar(beta(x_pos, b_vec), exp_beta, msg="beta f64x4")

    # Incomplete gamma: x = 0, x < a+1 (series), x >= a+1 (CF), large x.
    var a_gi = SIMD[f64, 4](2.0, 2.5, 2.0, 0.5)
    var x_gi = SIMD[f64, 4](0.0, 1.0, 4.0, 12.0)
    var exp_gi = SIMD[f64, 4](
        gamma_inc(a_gi[0], x_gi[0]),
        gamma_inc(a_gi[1], x_gi[1]),
        gamma_inc(a_gi[2], x_gi[2]),
        gamma_inc(a_gi[3], x_gi[3]),
    )
    var exp_gic = SIMD[f64, 4](
        gamma_incc(a_gi[0], x_gi[0]),
        gamma_incc(a_gi[1], x_gi[1]),
        gamma_incc(a_gi[2], x_gi[2]),
        gamma_incc(a_gi[3], x_gi[3]),
    )
    _assert_simd_matches_scalar(
        gamma_inc(a_gi, x_gi), exp_gi, msg="gamma_inc f64x4"
    )
    _assert_simd_matches_scalar(
        gamma_incc(a_gi, x_gi), exp_gic, msg="gamma_incc f64x4"
    )

    # Incomplete beta: x = 0, x < thresh, x >= thresh (symmetry), x = 1.
    var a_bi = SIMD[f64, 4](2.0, 2.0, 2.5, 3.0)
    var b_bi = SIMD[f64, 4](3.0, 3.0, 1.5, 2.0)
    var x_bi = SIMD[f64, 4](0.0, 0.2, 0.8, 1.0)
    var exp_bi = SIMD[f64, 4](
        beta_inc(a_bi[0], b_bi[0], x_bi[0]),
        beta_inc(a_bi[1], b_bi[1], x_bi[1]),
        beta_inc(a_bi[2], b_bi[2], x_bi[2]),
        beta_inc(a_bi[3], b_bi[3], x_bi[3]),
    )
    _assert_simd_matches_scalar(
        beta_inc(a_bi, b_bi, x_bi), exp_bi, msg="beta_inc f64x4"
    )

    # Bessel J0/J1/I0/I1: negative, small, medium, asymptotic (>= 15).
    var x_ji = SIMD[f64, 4](-20.0, -1.5, 2.0, 22.0)
    _assert_simd_matches_scalar(
        bessel_j0(x_ji),
        SIMD[f64, 4](
            bessel_j0(x_ji[0]),
            bessel_j0(x_ji[1]),
            bessel_j0(x_ji[2]),
            bessel_j0(x_ji[3]),
        ),
        msg="J0 f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_j1(x_ji),
        SIMD[f64, 4](
            bessel_j1(x_ji[0]),
            bessel_j1(x_ji[1]),
            bessel_j1(x_ji[2]),
            bessel_j1(x_ji[3]),
        ),
        msg="J1 f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_i0(x_ji),
        SIMD[f64, 4](
            bessel_i0(x_ji[0]),
            bessel_i0(x_ji[1]),
            bessel_i0(x_ji[2]),
            bessel_i0(x_ji[3]),
        ),
        rtol=1e-11,
        msg="I0 f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_i1(x_ji),
        SIMD[f64, 4](
            bessel_i1(x_ji[0]),
            bessel_i1(x_ji[1]),
            bessel_i1(x_ji[2]),
            bessel_i1(x_ji[3]),
        ),
        rtol=1e-11,
        msg="I1 f64x4",
    )

    # Bessel Y0/Y1/K0/K1: small, medium, past K threshold (8), past Y threshold (15).
    var x_yk = SIMD[f64, 4](0.5, 2.0, 10.0, 20.0)
    _assert_simd_matches_scalar(
        bessel_y0(x_yk),
        SIMD[f64, 4](
            bessel_y0(x_yk[0]),
            bessel_y0(x_yk[1]),
            bessel_y0(x_yk[2]),
            bessel_y0(x_yk[3]),
        ),
        msg="Y0 f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_y1(x_yk),
        SIMD[f64, 4](
            bessel_y1(x_yk[0]),
            bessel_y1(x_yk[1]),
            bessel_y1(x_yk[2]),
            bessel_y1(x_yk[3]),
        ),
        msg="Y1 f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_k0(x_yk),
        SIMD[f64, 4](
            bessel_k0(x_yk[0]),
            bessel_k0(x_yk[1]),
            bessel_k0(x_yk[2]),
            bessel_k0(x_yk[3]),
        ),
        msg="K0 f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_k1(x_yk),
        SIMD[f64, 4](
            bessel_k1(x_yk[0]),
            bessel_k1(x_yk[1]),
            bessel_k1(x_yk[2]),
            bessel_k1(x_yk[3]),
        ),
        msg="K1 f64x4",
    )

    # General-order Bessel: negative, zero, Miller (|x| <= n), forward (|x| > n).
    var x_jn = SIMD[f64, 4](-5.0, 0.0, 1.5, 10.0)
    _assert_simd_matches_scalar(
        bessel_jn(3, x_jn),
        SIMD[f64, 4](
            bessel_jn(3, x_jn[0]),
            bessel_jn(3, x_jn[1]),
            bessel_jn(3, x_jn[2]),
            bessel_jn(3, x_jn[3]),
        ),
        msg="Jn f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_in(3, x_jn),
        SIMD[f64, 4](
            bessel_in(3, x_jn[0]),
            bessel_in(3, x_jn[1]),
            bessel_in(3, x_jn[2]),
            bessel_in(3, x_jn[3]),
        ),
        rtol=1e-11,
        msg="In f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_yn(3, x_yk),
        SIMD[f64, 4](
            bessel_yn(3, x_yk[0]),
            bessel_yn(3, x_yk[1]),
            bessel_yn(3, x_yk[2]),
            bessel_yn(3, x_yk[3]),
        ),
        msg="Yn f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_kn(3, x_yk),
        SIMD[f64, 4](
            bessel_kn(3, x_yk[0]),
            bessel_kn(3, x_yk[1]),
            bessel_kn(3, x_yk[2]),
            bessel_kn(3, x_yk[3]),
        ),
        msg="Kn f64x4",
    )

    # Airy Ai/Bi: oscillatory (x < -9), series (-9 <= x < 6), exponential (x >= 6).
    var x_airy = SIMD[f64, 4](-15.0, -3.0, 2.0, 8.0)
    _assert_simd_matches_scalar(
        airy_ai(x_airy),
        SIMD[f64, 4](
            airy_ai(x_airy[0]),
            airy_ai(x_airy[1]),
            airy_ai(x_airy[2]),
            airy_ai(x_airy[3]),
        ),
        msg="Ai f64x4",
    )
    _assert_simd_matches_scalar(
        airy_bi(x_airy),
        SIMD[f64, 4](
            airy_bi(x_airy[0]),
            airy_bi(x_airy[1]),
            airy_bi(x_airy[2]),
            airy_bi(x_airy[3]),
        ),
        rtol=1e-11,
        msg="Bi f64x4",
    )

    # Legendre.
    var x_leg = SIMD[f64, 4](-0.8, -0.2, 0.3, 0.9)
    _assert_simd_matches_scalar(
        legendre(5, x_leg),
        SIMD[f64, 4](
            legendre(5, x_leg[0]),
            legendre(5, x_leg[1]),
            legendre(5, x_leg[2]),
            legendre(5, x_leg[3]),
        ),
        msg="legendre f64x4",
    )


def test_simd_f32_mixed_regimes_and_poles() raises:
    # Mixed valid + pole lanes in SIMD[f32, 4] for gamma/lngamma/digamma:
    # verify poles do not poison neighboring valid lanes.
    var x_poles = SIMD[f32, 4](-2.0, -0.5, 0.0, 5.0)
    var g = gamma(x_poles)
    assert_true(isnan(g[0]))
    assert_almost_equal(Float64(g[1]), -2.0 * sqrt(pi), atol=1e-5, rtol=1e-5)
    assert_true(g[2] == inf[f32]())
    assert_almost_equal(Float64(g[3]), 24.0, atol=1e-4, rtol=1e-5)

    var lg = lngamma(x_poles)
    assert_true(lg[0] == inf[f32]())
    assert_almost_equal(
        Float64(lg[1]), log(2.0 * sqrt(pi)), atol=1e-5, rtol=1e-5
    )
    assert_true(lg[2] == inf[f32]())
    assert_almost_equal(Float64(lg[3]), log(24.0), atol=1e-5, rtol=1e-5)

    var dg = digamma(x_poles)
    assert_true(isnan(dg[0]))
    assert_almost_equal(
        Float64(dg[1]),
        Float64(digamma(Float32(-0.5))),
        atol=1e-5,
        rtol=1e-5,
    )
    assert_true(isnan(dg[2]))
    assert_almost_equal(
        Float64(dg[3]),
        Float64(digamma(Float32(5.0))),
        atol=1e-5,
        rtol=1e-5,
    )

    # Mixed regimes in SIMD[f32, 4] for Airy, Bessel, incomplete gamma/beta.
    var x_airy = SIMD[f32, 4](-14.0, -2.0, 1.5, 7.0)
    _assert_simd_matches_scalar(
        airy_ai(x_airy),
        SIMD[f32, 4](
            airy_ai(x_airy[0]),
            airy_ai(x_airy[1]),
            airy_ai(x_airy[2]),
            airy_ai(x_airy[3]),
        ),
        atol=1e-5,
        rtol=1e-5,
        msg="Ai f32x4",
    )
    _assert_simd_matches_scalar(
        airy_bi(x_airy),
        SIMD[f32, 4](
            airy_bi(x_airy[0]),
            airy_bi(x_airy[1]),
            airy_bi(x_airy[2]),
            airy_bi(x_airy[3]),
        ),
        atol=1e-4,
        rtol=1e-5,
        msg="Bi f32x4",
    )

    var x_bess = SIMD[f32, 4](-18.0, 0.5, 4.0, 18.0)
    _assert_simd_matches_scalar(
        bessel_j0(x_bess),
        SIMD[f32, 4](
            bessel_j0(x_bess[0]),
            bessel_j0(x_bess[1]),
            bessel_j0(x_bess[2]),
            bessel_j0(x_bess[3]),
        ),
        atol=1e-5,
        rtol=1e-5,
        msg="J0 f32x4",
    )
    _assert_simd_matches_scalar(
        bessel_jn(3, x_bess),
        SIMD[f32, 4](
            bessel_jn(3, x_bess[0]),
            bessel_jn(3, x_bess[1]),
            bessel_jn(3, x_bess[2]),
            bessel_jn(3, x_bess[3]),
        ),
        atol=1e-5,
        rtol=1e-5,
        msg="Jn f32x4",
    )

    var a_gi = SIMD[f32, 4](2.0, 2.0, 1.5, 0.5)
    var x_gi = SIMD[f32, 4](0.0, 1.0, 4.0, 8.0)
    _assert_simd_matches_scalar(
        gamma_inc(a_gi, x_gi),
        SIMD[f32, 4](
            gamma_inc(a_gi[0], x_gi[0]),
            gamma_inc(a_gi[1], x_gi[1]),
            gamma_inc(a_gi[2], x_gi[2]),
            gamma_inc(a_gi[3], x_gi[3]),
        ),
        atol=1e-5,
        rtol=1e-5,
        msg="gamma_inc f32x4",
    )


def test_direct_dual_without_primal() raises:
    # Direct Dual[Float64] (no Primal wrapper).
    var d64 = Dual[Float64].variable(2.5)
    var g64 = gamma(d64)
    assert_almost_equal(g64.value, gamma(Float64(2.5)))
    assert_almost_equal(g64.deriv, gamma(Float64(2.5)) * digamma(Float64(2.5)))

    # Direct Dual[Float32].
    var d32 = Dual[Float32].variable(3.0)
    var j32 = bessel_j0(d32)
    assert_almost_equal(
        Float64(j32.value), Float64(bessel_j0(Float32(3.0))), atol=1e-5
    )
    assert_almost_equal(
        Float64(j32.deriv), Float64(-bessel_j1(Float32(3.0))), atol=1e-5
    )

    # Direct Dual[SIMD[f32, 4]] with mixed regimes in one vector.
    var vx = SIMD[f32, 4](-2.0, 0.5, 3.0, 18.0)
    var dv = Dual[SIMD[f32, 4]](vx, SIMD[f32, 4](1.0))

    var dj0 = bessel_j0(dv)
    var exp_j0_val = bessel_j0(vx)
    var exp_j0_der = -bessel_j1(vx)
    _assert_simd_matches_scalar(
        dj0.value, exp_j0_val, atol=1e-5, rtol=1e-5, msg="Dual[f32x4] J0 val"
    )
    _assert_simd_matches_scalar(
        dj0.deriv, exp_j0_der, atol=1e-5, rtol=1e-5, msg="Dual[f32x4] J0 deriv"
    )

    var vx_erf = SIMD[f32, 4](-2.5, -0.5, 0.5, 2.5)
    var dv_erf = Dual[SIMD[f32, 4]](vx_erf, SIMD[f32, 4](1.0))
    var derf = erf(dv_erf)
    comptime for i in range(4):
        var xi = Float64(vx_erf[i])
        assert_almost_equal(
            Float64(derf.deriv[i]),
            (2.0 / sqrt(pi)) * exp(-(xi * xi)),
            atol=1e-5,
            rtol=1e-5,
            msg="Dual[f32x4] erf deriv lane " + String(i),
        )

    var vx_pos = SIMD[f32, 4](0.5, 2.5, 8.0, 16.0)
    var dv_pos = Dual[SIMD[f32, 4]](vx_pos, SIMD[f32, 4](1.0))
    var dpsi = digamma(dv_pos)
    var exp_pg1 = polygamma(1, vx_pos)
    _assert_simd_matches_scalar(
        dpsi.deriv,
        exp_pg1,
        atol=1e-4,
        rtol=1e-4,
        msg="Dual[f32x4] digamma deriv",
    )


def test_nan_propagation() raises:
    var qnan = nan[f64]()
    assert_true(isnan(gamma(qnan)))
    assert_true(isnan(lngamma(qnan)))
    assert_true(isnan(erf(qnan)))
    assert_true(isnan(erfc(qnan)))
    assert_true(isnan(digamma(qnan)))
    assert_true(isnan(polygamma(1, qnan)))
    assert_true(isnan(beta(qnan, Float64(2.0))))
    assert_true(isnan(beta(Float64(2.0), qnan)))
    assert_true(isnan(gamma_inc(Float64(2.0), qnan)))
    assert_true(isnan(gamma_incc(Float64(2.0), qnan)))
    assert_true(isnan(beta_inc(Float64(2.0), Float64(3.0), qnan)))
    assert_true(isnan(bessel_j0(qnan)))
    assert_true(isnan(bessel_j1(qnan)))
    assert_true(isnan(bessel_y0(qnan)))
    assert_true(isnan(bessel_y1(qnan)))
    assert_true(isnan(bessel_i0(qnan)))
    assert_true(isnan(bessel_i1(qnan)))
    assert_true(isnan(bessel_k0(qnan)))
    assert_true(isnan(bessel_k1(qnan)))
    assert_true(isnan(bessel_jn(3, qnan)))
    assert_true(isnan(bessel_yn(3, qnan)))
    assert_true(isnan(bessel_in(3, qnan)))
    assert_true(isnan(bessel_kn(3, qnan)))
    assert_true(isnan(airy_ai(qnan)))
    assert_true(isnan(airy_bi(qnan)))
    assert_true(isnan(legendre(3, qnan)))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
