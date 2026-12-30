# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import cos, exp, isnan, log, pi, sin, sqrt
from std.testing import assert_almost_equal, assert_true, TestSuite
from std.utils.numerics import inf, nan, neg_inf

# ===----------------------------------------------------------------------=== #
# Third-party
# ===----------------------------------------------------------------------=== #
import numojo as nm

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo import f32, f64
from scijo.special import (
    airy_ai,
    airy_bi,
    beta,
    beta_inc,
    betaincc,
    betaincinv,
    bessel_i0,
    bessel_i0e,
    bessel_i1,
    bessel_i1e,
    bessel_in,
    bessel_iv,
    bessel_ive,
    bessel_j0,
    bessel_j1,
    bessel_jn,
    bessel_jv,
    bessel_k0,
    bessel_k0e,
    bessel_k1,
    bessel_k1e,
    bessel_kn,
    bessel_kv,
    bessel_kve,
    bessel_y0,
    bessel_y1,
    bessel_yn,
    bessel_yv,
    comb,
    dawsn,
    digamma,
    ellipe,
    ellipeinc,
    ellipk,
    ellipkinc,
    ellipkm1,
    elliprc,
    elliprd,
    elliprf,
    elliprj,
    entr,
    erf,
    erfc,
    erfcinv,
    erfinv,
    eval_chebyt,
    eval_chebyu,
    eval_gegenbauer,
    eval_genlaguerre,
    eval_hermite,
    eval_hermitenorm,
    eval_jacobi,
    eval_laguerre,
    exp1,
    expi,
    expit,
    expn,
    factorial,
    fresnel,
    gamma,
    gamma_inc,
    gamma_incc,
    gammainccinv,
    gammaincinv,
    gammasgn,
    hyp1f1,
    hyp2f1,
    kl_div,
    lambertw,
    legendre,
    lnbeta,
    lngamma,
    log_expit,
    log_ndtr,
    logit,
    logsumexp,
    modstruve,
    ndtr,
    ndtri,
    owens_t,
    perm,
    poch,
    polygamma,
    rel_entr,
    shichi,
    sici,
    spherical_jn,
    spherical_yn,
    struve,
    wofz,
    xlog1py,
    xlogy,
    zeta,
    zetac,
)
from scijo.types import Complex, Dual, Numeric, deriv, variable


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
    assert_true(isnan(gamma(variable(-2.0)).value))
    assert_true(lngamma(variable(-2.0)).value == inf[f64]())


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
    var a = Float32(2.0)
    var x = Float32(4.0)
    var expected_q = Float32(5.0) * exp(Float32(-4.0))
    assert_almost_equal(gamma_incc(a, x), expected_q, atol=2e-6)
    assert_almost_equal(gamma_inc(a, x), 1.0 - expected_q, atol=2e-6)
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
    assert_true(isnan(legendre(-1, x).value))
    assert_true(isnan(bessel_jn(-1, x).value))
    assert_true(isnan(bessel_in(-1, x).value))
    assert_true(isnan(bessel_yn(-1, x).value))
    assert_true(isnan(bessel_kn(-1, x).value))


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
    assert_almost_equal(result.value, erf(Scalar[f64](x0)), msg="erf(0.8)")
    var expected_deriv = (2.0 / sqrt(pi)) * exp(-(x0 * x0))
    assert_almost_equal(
        result.deriv,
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
    assert_almost_equal(result.value, gamma(Scalar[f64](x0)), msg="gamma(2.5)")
    var expected_deriv = gamma(Scalar[f64](x0)) * digamma(Scalar[f64](x0))
    assert_almost_equal(
        result.deriv, expected_deriv, msg="d/dx Gamma(x) = Gamma(x)*psi(x)"
    )


def test_dual_digamma_derivative() raises:
    """`d/dx psi(x) = trigamma(x) = polygamma(1, x)`, checked exactly now
    that `scijo.special` has a `polygamma` oracle - no finite difference
    needed."""
    var x0 = 2.5
    var x = variable(x0)
    var result = digamma_fn(x)
    assert_almost_equal(
        result.value, digamma(Scalar[f64](x0)), msg="digamma(2.5)"
    )
    var expected_deriv = polygamma(1, Scalar[f64](x0))
    assert_almost_equal(
        result.deriv, expected_deriv, msg="d/dx psi(x) = trigamma(x)"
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
        result.value, polygamma(1, Scalar[f64](x0)), msg="trigamma(2.5)"
    )
    var expected_deriv = polygamma(2, Scalar[f64](x0))
    assert_almost_equal(
        result.deriv, expected_deriv, msg="d/dx trigamma(x) = tetragamma(x)"
    )


def test_dual_bessel_j0_derivative() raises:
    """`d/dx J0(x) = -J1(x)`."""
    var x0 = 3.0
    var x = variable(x0)
    var result = bessel_j0_fn(x)
    assert_almost_equal(result.value, bessel_j0(Scalar[f64](x0)))
    assert_almost_equal(result.deriv, -bessel_j1(Scalar[f64](x0)))


def test_dual_bessel_j1_derivative() raises:
    """`d/dx J1(x) = J0(x) - J1(x)/x`."""
    var x0 = 3.0
    var x = variable(x0)
    var result = bessel_j1_fn(x)
    assert_almost_equal(result.value, bessel_j1(Scalar[f64](x0)))
    var expected = bessel_j0(Scalar[f64](x0)) - bessel_j1(Scalar[f64](x0)) / x0
    assert_almost_equal(result.deriv, expected)


def test_dual_bessel_y0_derivative() raises:
    """`d/dx Y0(x) = -Y1(x)`."""
    var x0 = 3.0
    var x = variable(x0)
    var result = bessel_y0_fn(x)
    assert_almost_equal(result.value, bessel_y0(Scalar[f64](x0)))
    assert_almost_equal(result.deriv, -bessel_y1(Scalar[f64](x0)))


def test_dual_bessel_i1_derivative() raises:
    """`d/dx I1(x) = I0(x) - I1(x)/x`."""
    var x0 = 2.0
    var x = variable(x0)
    var result = bessel_i1_fn(x)
    assert_almost_equal(result.value, bessel_i1(Scalar[f64](x0)))
    var expected = bessel_i0(Scalar[f64](x0)) - bessel_i1(Scalar[f64](x0)) / x0
    assert_almost_equal(result.deriv, expected)


def test_dual_bessel_k1_derivative() raises:
    """`d/dx K1(x) = -K0(x) - K1(x)/x`."""
    var x0 = 2.0
    var x = variable(x0)
    var result = bessel_k1_fn(x)
    assert_almost_equal(result.value, bessel_k1(Scalar[f64](x0)))
    var expected = -bessel_k0(Scalar[f64](x0)) - bessel_k1(Scalar[f64](x0)) / x0
    assert_almost_equal(result.deriv, expected)


def test_dual_gamma_inc_derivative() raises:
    """`d/dx P(a, x) = x^(a-1) * exp(-x) / Gamma(a)`, the gamma pdf, with
    `a` held fixed as a zero-derivative constant."""
    var a0 = 2.5
    var x0 = 1.3
    var a = Dual[Float64].constant(a0)
    var x = variable(x0)
    var result = gamma_inc_fn(a, x)
    assert_almost_equal(
        result.value,
        gamma_inc(Scalar[f64](a0), Scalar[f64](x0)),
        msg="gamma_inc(2.5, 1.3)",
    )
    var expected_deriv = exp(
        (a0 - 1.0) * log(x0) - x0 - lngamma(Scalar[f64](a0))
    )
    assert_almost_equal(
        result.deriv,
        expected_deriv,
        msg="d/dx P(a, x) = x^(a-1)*exp(-x)/Gamma(a)",
    )


def test_dual_incomplete_gamma_tail_derivative() raises:
    var a = Dual[Float32].constant(2.0)
    var x = Dual[Float32].variable(4.0)
    var p = gamma_inc(a, x)
    var q = gamma_incc(a, x)
    var expected = 4.0 * exp(Float32(-4.0))
    assert_almost_equal(p.deriv, expected, atol=2e-6)
    assert_almost_equal(q.deriv, -expected, atol=2e-6)

    var q64 = gamma_incc(Dual[Float64].constant(2.0), variable(4.0))
    assert_almost_equal(q64.deriv, -4.0 * exp(-4.0), atol=1e-13)


def test_dual_float32_beta_inc_value_and_derivative() raises:
    var a = Dual[Float32].constant(2.0)
    var b = Dual[Float32].constant(2.0)
    var points: List[Float64] = [0.25, 0.75]
    for x0 in points:
        var x = Dual[Float32].variable(x0)
        var result = beta_inc(a, b, x)
        var xf = Float32(x0)
        assert_almost_equal(result.value, xf * xf * (3.0 - 2.0 * xf), atol=2e-6)
        assert_almost_equal(result.deriv, 6.0 * xf * (1.0 - xf), atol=3e-6)


def test_dual_beta_inc_derivative() raises:
    """`d/dx I_x(a, b) = x^(a-1) * (1-x)^(b-1) / B(a, b)`, the beta pdf,
    with `a` and `b` held fixed as zero-derivative constants."""
    var a0 = 2.5
    var b0 = 3.1
    var x0 = 0.42
    var a = Dual[Float64].constant(a0)
    var b = Dual[Float64].constant(b0)
    var x = variable(x0)
    var result = beta_inc_fn(a, b, x)
    assert_almost_equal(
        result.value,
        beta_inc(Scalar[f64](a0), Scalar[f64](b0), Scalar[f64](x0)),
        msg="beta_inc(2.5, 3.1, 0.42)",
    )
    var expected_deriv = exp(
        (a0 - 1.0) * log(x0)
        + (b0 - 1.0) * log(1.0 - x0)
        - lnbeta(Scalar[f64](a0), Scalar[f64](b0))
    )
    assert_almost_equal(
        result.deriv,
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
    assert_almost_equal(result.value, bessel_jn(3, Scalar[f64](x0)))
    var expected = (
        bessel_jn(2, Scalar[f64](x0)) - 3.0 * bessel_jn(3, Scalar[f64](x0)) / x0
    )
    assert_almost_equal(result.deriv, expected)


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
    assert_almost_equal(result.value, legendre(3, Scalar[f64](x0)))
    var expected = (
        3.0 * x0 * legendre(3, Scalar[f64](x0))
        - 3.0 * legendre(2, Scalar[f64](x0))
    ) / (x0 * x0 - 1.0)
    assert_almost_equal(result.deriv, expected)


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
    assert_almost_equal(result.value, airy_ai(Scalar[f64](x0)), msg="Ai(-5)")
    assert_almost_equal(result.deriv, 0.3271928185544436, msg="Ai'(-5)")


# ===----------------------------------------------------------------------=== #
# Level 3: Multi-lane SIMD[f64, 4] and SIMD[f32, 4] with mixed regimes,
# direct Dual[Float64] / Dual[Float32] / Dual[SIMD[f32, 4]],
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


def test_direct_dual_types() raises:
    # Direct Dual[Float64].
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
    assert_true(isnan(erfinv(qnan)))
    assert_true(isnan(erfcinv(qnan)))
    assert_true(isnan(ndtr(qnan)))
    assert_true(isnan(log_ndtr(qnan)))
    assert_true(isnan(ndtri(qnan)))
    assert_true(isnan(gammaincinv(Float64(2.0), qnan)))
    assert_true(isnan(gammainccinv(Float64(2.0), qnan)))
    assert_true(isnan(betaincc(Float64(2.0), Float64(3.0), qnan)))
    assert_true(isnan(betaincinv(Float64(2.0), Float64(3.0), qnan)))
    assert_true(isnan(gammasgn(qnan)))
    assert_true(isnan(factorial(qnan)))
    assert_true(isnan(comb(Float64(5.0), qnan)))
    assert_true(isnan(perm(Float64(5.0), qnan)))
    assert_true(isnan(poch(qnan, Float64(2.0))))
    assert_true(isnan(xlogy(Float64(0.0), qnan)))
    assert_true(isnan(xlog1py(Float64(0.0), qnan)))
    assert_true(isnan(entr(qnan)))
    assert_true(isnan(rel_entr(qnan, Float64(1.0))))
    assert_true(isnan(kl_div(Float64(1.0), qnan)))
    assert_true(isnan(expit(qnan)))
    assert_true(isnan(logit(qnan)))
    assert_true(isnan(log_expit(qnan)))
    assert_true(isnan(bessel_i0e(qnan)))
    assert_true(isnan(bessel_i1e(qnan)))
    assert_true(isnan(bessel_k0e(qnan)))
    assert_true(isnan(bessel_k1e(qnan)))
    assert_true(isnan(spherical_jn(2, qnan)))
    assert_true(isnan(spherical_yn(2, qnan)))
    # Special Functions PR B
    assert_true(isnan(exp1(qnan)))
    assert_true(isnan(expi(qnan)))
    assert_true(isnan(expn(2, qnan)))
    var (si_n, ci_n) = sici(qnan)
    assert_true(isnan(si_n) and isnan(ci_n))
    var (shi_n, chi_n) = shichi(qnan)
    assert_true(isnan(shi_n) and isnan(chi_n))
    var (fs_n, fc_n) = fresnel(qnan)
    assert_true(isnan(fs_n) and isnan(fc_n))
    assert_true(isnan(elliprf(qnan, Float64(1.0), Float64(2.0))))
    assert_true(isnan(elliprd(Float64(1.0), qnan, Float64(2.0))))
    assert_true(isnan(elliprc(qnan, Float64(1.0))))
    assert_true(isnan(elliprj(Float64(1.0), Float64(2.0), Float64(3.0), qnan)))
    assert_true(isnan(ellipk(qnan)))
    assert_true(isnan(ellipkm1(qnan)))
    assert_true(isnan(ellipe(qnan)))
    assert_true(isnan(ellipkinc(qnan, Float64(0.5))))
    assert_true(isnan(ellipeinc(Float64(0.5), qnan)))
    assert_true(isnan(eval_chebyt(3, qnan)))
    assert_true(isnan(eval_chebyu(3, qnan)))
    assert_true(isnan(eval_hermite(3, qnan)))
    assert_true(isnan(eval_hermitenorm(3, qnan)))
    assert_true(isnan(eval_laguerre(3, qnan)))
    assert_true(isnan(eval_genlaguerre(3, Float64(1.5), qnan)))
    assert_true(isnan(eval_jacobi(3, Float64(1.0), Float64(2.0), qnan)))
    assert_true(isnan(eval_gegenbauer(3, Float64(1.5), qnan)))
    assert_true(isnan(lambertw(qnan)))
    assert_true(isnan(lambertw(qnan, -1)))
    assert_true(isnan(zeta(qnan)))
    assert_true(isnan(zeta(qnan, Float64(1.0))))
    assert_true(isnan(zeta(Float64(2.0), qnan)))
    assert_true(isnan(zetac(qnan)))
    assert_true(isnan(owens_t(qnan, Float64(1.0))))
    assert_true(isnan(owens_t(Float64(1.0), qnan)))
    var w_n = wofz(Complex[f64](qnan, Float64(0.0)))
    assert_true(isnan(w_n.re) and isnan(w_n.im))
    assert_true(isnan(dawsn(qnan)))
    assert_true(isnan(hyp1f1(Float64(1.0), Float64(2.0), qnan)))
    assert_true(isnan(hyp2f1(Float64(1.0), Float64(2.0), Float64(3.0), qnan)))
    assert_true(isnan(struve(Float64(1.5), qnan)))
    assert_true(isnan(modstruve(Float64(1.5), qnan)))
    assert_true(isnan(bessel_jv(Float64(1.5), qnan)))
    assert_true(isnan(bessel_yv(Float64(1.5), qnan)))
    assert_true(isnan(bessel_iv(Float64(1.5), qnan)))
    assert_true(isnan(bessel_ive(Float64(1.5), qnan)))
    assert_true(isnan(bessel_kv(Float64(1.5), qnan)))
    assert_true(isnan(bessel_kve(Float64(1.5), qnan)))


def test_erfinv_erfcinv_and_ndtr_suite() raises:
    # erfinv round-trip and boundaries
    assert_almost_equal(erfinv(Float64(0.0)), 0.0, atol=1e-15)
    assert_almost_equal(erfinv(Float64(0.5)), 0.4769362762044699, rtol=1e-13)
    assert_almost_equal(erfinv(Float64(-0.5)), -0.4769362762044699, rtol=1e-13)
    assert_true(erfinv(Float64(1.0)) == inf[f64]())
    assert_true(erfinv(Float64(-1.0)) == neg_inf[f64]())
    assert_true(isnan(erfinv(Float64(1.5))))
    assert_true(isnan(erfinv(Float64(-1.5))))

    # erfcinv deep tail down to 1e-300 and boundaries
    assert_almost_equal(erfcinv(Float64(1.0)), 0.0, atol=1e-15)
    assert_almost_equal(erfcinv(Float64(0.5)), 0.4769362762044699, rtol=1e-13)
    assert_almost_equal(erfcinv(Float64(1.5)), -0.4769362762044699, rtol=1e-13)
    var x_tail = erfcinv(Float64(1e-300))
    assert_almost_equal(x_tail, 26.209469960516124, rtol=1e-13)
    assert_true(erfcinv(Float64(0.0)) == inf[f64]())
    assert_true(erfcinv(Float64(2.0)) == neg_inf[f64]())
    assert_true(isnan(erfcinv(Float64(-0.1))))
    assert_true(isnan(erfcinv(Float64(2.1))))

    # ndtr, log_ndtr, ndtri
    assert_almost_equal(ndtr(Float64(0.0)), 0.5, rtol=1e-14)
    assert_almost_equal(ndtr(Float64(1.959963984540054)), 0.975, rtol=1e-13)
    assert_almost_equal(ndtri(Float64(0.5)), 0.0, atol=1e-15)
    assert_almost_equal(ndtri(Float64(0.975)), 1.959963984540054, rtol=1e-13)
    assert_almost_equal(ndtri(Float64(0.025)), -1.959963984540054, rtol=1e-13)
    assert_true(ndtri(Float64(0.0)) == neg_inf[f64]())
    assert_true(ndtri(Float64(1.0)) == inf[f64]())
    assert_true(isnan(ndtri(Float64(-0.1))))
    assert_true(isnan(ndtri(Float64(1.1))))

    # log_ndtr across all 3 regimes including deep left tail
    assert_almost_equal(log_ndtr(Float64(0.0)), -log(2.0), rtol=1e-14)
    assert_almost_equal(
        log_ndtr(Float64(-100.0)), -5005.524208694205, rtol=1e-13
    )
    assert_almost_equal(
        log_ndtr(Float64(8.0)), -6.220960574271785e-16, rtol=1e-11
    )

    # Dual derivatives: d/dy erfinv(y) = sqrt(pi)/2 * exp(erfinv(y)^2),
    # including y == 0 (where sqrt(radicand) must not produce 0/0 NaN),
    # d/dx ndtr(x) = phi(x), d/dp ndtri(p) = 1 / phi(ndtri(p))
    assert_almost_equal(deriv[erfinv](Float64(0.0)), 0.5 * sqrt(pi), rtol=1e-13)
    assert_almost_equal(
        deriv[erfcinv](Float64(1.0)), -0.5 * sqrt(pi), rtol=1e-13
    )
    assert_almost_equal(deriv[ndtri](Float64(0.5)), sqrt(2.0 * pi), rtol=1e-13)
    var y0 = Float64(0.6)
    var x0 = erfinv(y0)
    assert_almost_equal(
        deriv[erfinv](y0), 0.5 * sqrt(pi) * exp(x0 * x0), rtol=1e-13
    )
    var z0 = Float64(1.2)
    var phi_z0 = exp(-0.5 * z0 * z0) / sqrt(2.0 * pi)
    assert_almost_equal(deriv[ndtr](z0), phi_z0, rtol=1e-13)
    assert_almost_equal(
        deriv[log_ndtr](Float64(-15.0)),
        exp(-0.5 * 225.0 - log_ndtr(Float64(-15.0))) / sqrt(2.0 * pi),
        rtol=1e-12,
    )
    var p0 = Float64(0.85)
    var q0 = ndtri(p0)
    assert_almost_equal(
        deriv[ndtri](p0), sqrt(2.0 * pi) * exp(0.5 * q0 * q0), rtol=1e-13
    )

    # SIMD multi-lane mixed regimes
    var vy = SIMD[f64, 4](-0.9, -0.2, 0.3, 0.99)
    _assert_simd_matches_scalar(
        erfinv(vy),
        SIMD[f64, 4](
            erfinv(vy[0]), erfinv(vy[1]), erfinv(vy[2]), erfinv(vy[3])
        ),
        atol=1e-14,
        rtol=1e-13,
        msg="erfinv f64x4",
    )
    var vx = SIMD[f64, 4](-50.0, -5.0, 0.5, 5.0)
    _assert_simd_matches_scalar(
        log_ndtr(vx),
        SIMD[f64, 4](
            log_ndtr(vx[0]),
            log_ndtr(vx[1]),
            log_ndtr(vx[2]),
            log_ndtr(vx[3]),
        ),
        atol=1e-14,
        rtol=1e-13,
        msg="log_ndtr f64x4",
    )


def test_gamma_beta_inverses_and_complement() raises:
    # gammaincinv / gammainccinv round-trip and boundaries
    var x1 = gammaincinv(Float64(2.5), Float64(0.3))
    assert_almost_equal(gamma_inc(Float64(2.5), x1), 0.3, rtol=1e-12)
    var x2 = gammainccinv(Float64(2.5), Float64(1e-8))
    assert_almost_equal(gamma_incc(Float64(2.5), x2), 1e-8, rtol=1e-11)
    assert_almost_equal(
        gammaincinv(Float64(2.0), Float64(0.0)), 0.0, atol=1e-15
    )
    assert_true(gammaincinv(Float64(2.0), Float64(1.0)) == inf[f64]())
    assert_true(isnan(gammaincinv(Float64(2.0), Float64(-0.1))))
    assert_true(gammainccinv(Float64(2.0), Float64(0.0)) == inf[f64]())
    assert_almost_equal(
        gammainccinv(Float64(2.0), Float64(1.0)), 0.0, atol=1e-15
    )

    # betaincc & betaincinv round-trip and boundaries
    assert_almost_equal(
        beta_inc(Float64(2.0), Float64(3.0), Float64(0.4))
        + betaincc(Float64(2.0), Float64(3.0), Float64(0.4)),
        1.0,
        rtol=1e-14,
    )
    var xb = betaincinv(Float64(2.0), Float64(5.0), Float64(0.7))
    assert_almost_equal(
        beta_inc(Float64(2.0), Float64(5.0), xb), 0.7, rtol=1e-12
    )
    assert_almost_equal(
        betaincinv(Float64(2.0), Float64(3.0), Float64(0.0)), 0.0, atol=1e-15
    )
    assert_almost_equal(
        betaincinv(Float64(2.0), Float64(3.0), Float64(1.0)), 1.0, atol=1e-15
    )
    assert_true(isnan(betaincinv(Float64(2.0), Float64(3.0), Float64(1.2))))

    # Dual derivatives via inverse function theorem: dx/dy = 1 / P'(a, x)
    var dg = gammaincinv(Dual[Float64].constant(2.5), variable(Float64(0.4)))
    var expected_dg_deriv = 1.0 / exp(
        1.5 * log(dg.value) - dg.value - lngamma(Float64(2.5))
    )
    assert_almost_equal(dg.deriv, expected_dg_deriv, rtol=1e-11)

    var db = betaincinv(
        Dual[Float64].constant(2.0),
        Dual[Float64].constant(3.0),
        variable(Float64(0.4)),
    )
    var expected_db_deriv = 1.0 / exp(
        log(db.value)
        + 2.0 * log(1.0 - db.value)
        - lnbeta(Float64(2.0), Float64(3.0))
    )
    assert_almost_equal(db.deriv, expected_db_deriv, rtol=1e-11)


def test_combinatorics_and_gammasgn() raises:
    assert_almost_equal(gammasgn(Float64(2.5)), 1.0, atol=1e-15)
    assert_almost_equal(gammasgn(Float64(0.0)), 1.0, atol=1e-15)
    assert_almost_equal(gammasgn(Float64(-0.0)), -1.0, atol=1e-15)
    assert_almost_equal(gammasgn(Float64(-0.5)), -1.0, atol=1e-15)
    assert_almost_equal(gammasgn(Float64(-1.5)), 1.0, atol=1e-15)
    assert_almost_equal(gammasgn(Float64(-2.5)), -1.0, atol=1e-15)
    assert_true(isnan(gammasgn(Float64(-1.0))))
    assert_true(isnan(gammasgn(Float64(-3.0))))

    assert_almost_equal(factorial(Float64(5.0)), 120.0, rtol=1e-13)
    assert_almost_equal(comb(Float64(5.0), Float64(2.0)), 10.0, rtol=1e-13)
    assert_almost_equal(comb(Float64(5.0), Float64(-1.0)), 0.0, atol=1e-15)
    assert_almost_equal(comb(Float64(5.0), Float64(6.0)), 0.0, atol=1e-15)
    assert_true(isnan(comb(Float64(-1.0), Float64(0.0))))

    assert_almost_equal(perm(Float64(5.0), Float64(2.0)), 20.0, rtol=1e-13)
    assert_almost_equal(perm(Float64(5.0), Float64(-1.0)), 0.0, atol=1e-15)
    assert_almost_equal(perm(Float64(5.0), Float64(6.0)), 0.0, atol=1e-15)
    assert_true(isnan(perm(Float64(-1.0), Float64(0.0))))

    assert_almost_equal(poch(Float64(2.0), Float64(3.0)), 24.0, rtol=1e-13)
    assert_almost_equal(poch(Float64(-2.0), Float64(0.0)), 1.0, atol=1e-15)
    assert_almost_equal(poch(Float64(-2.0), Float64(1.0)), -2.0, rtol=1e-13)
    assert_almost_equal(poch(Float64(-2.0), Float64(2.0)), 2.0, rtol=1e-13)
    assert_almost_equal(poch(Float64(-2.0), Float64(3.0)), 0.0, atol=1e-15)
    assert_almost_equal(poch(Float64(-2.5), Float64(2.0)), 3.75, rtol=1e-13)
    assert_true(poch(Float64(-2.5), Float64(1.5)) == inf[f64]())


def test_info_and_ml_primitives() raises:
    assert_almost_equal(xlogy(Float64(0.0), Float64(0.0)), 0.0, atol=1e-15)
    assert_almost_equal(
        xlogy(Float64(2.0), Float64(3.0)), 2.0 * log(3.0), rtol=1e-14
    )
    assert_almost_equal(xlog1py(Float64(0.0), Float64(-1.0)), 0.0, atol=1e-15)
    assert_almost_equal(
        xlog1py(Float64(2.0), Float64(1e-12)), 2e-12, rtol=1e-12
    )

    assert_almost_equal(entr(Float64(0.0)), 0.0, atol=1e-15)
    assert_almost_equal(entr(Float64(0.5)), 0.5 * log(2.0), rtol=1e-14)
    assert_true(entr(Float64(-1.0)) == neg_inf[f64]())

    assert_almost_equal(rel_entr(Float64(0.0), Float64(0.0)), 0.0, atol=1e-15)
    assert_almost_equal(rel_entr(Float64(0.0), Float64(2.0)), 0.0, atol=1e-15)
    assert_true(rel_entr(Float64(0.0), Float64(-1.0)) == inf[f64]())
    assert_true(rel_entr(Float64(1.0), Float64(0.0)) == inf[f64]())
    assert_almost_equal(
        rel_entr(Float64(2.0), Float64(3.0)), 2.0 * log(2.0 / 3.0), rtol=1e-14
    )

    assert_almost_equal(kl_div(Float64(0.0), Float64(1.5)), 1.5, atol=1e-15)
    assert_true(kl_div(Float64(1.0), Float64(0.0)) == inf[f64]())

    # expit / logit / log_expit overflow safety and derivatives
    assert_almost_equal(expit(Float64(0.0)), 0.5, rtol=1e-15)
    assert_almost_equal(expit(Float64(1000.0)), 1.0, rtol=1e-15)
    assert_almost_equal(expit(Float64(-1000.0)), 0.0, atol=1e-15)
    assert_almost_equal(logit(Float64(0.5)), 0.0, atol=1e-15)
    assert_true(logit(Float64(0.0)) == neg_inf[f64]())
    assert_true(logit(Float64(1.0)) == inf[f64]())
    assert_true(isnan(logit(Float64(-0.1))))
    assert_true(isnan(logit(Float64(1.1))))
    assert_almost_equal(log_expit(Float64(-1000.0)), -1000.0, rtol=1e-15)
    assert_almost_equal(log_expit(Float64(1000.0)), 0.0, atol=1e-15)

    var s = expit(Float64(1.5))
    assert_almost_equal(deriv[expit](Float64(1.5)), s * (1.0 - s), rtol=1e-14)
    assert_almost_equal(
        deriv[log_expit](Float64(-2.0)), expit(Float64(2.0)), rtol=1e-14
    )
    assert_almost_equal(
        deriv[logit](Float64(0.25)), 1.0 / (0.25 * 0.75), rtol=1e-14
    )

    # logsumexp
    var a = nm.array[DType.float64]("[1000.0, 1001.0, 1002.0]")
    assert_almost_equal(
        logsumexp(a), 1002.0 + log(exp(-2.0) + exp(-1.0) + 1.0), rtol=1e-14
    )
    var empty = nm.zeros[DType.float64](nm.Shape(0))
    assert_true(logsumexp(empty) == neg_inf[f64]())


def test_scaled_and_spherical_bessel() raises:
    # Exponentially scaled Bessel stays finite at x = 1000
    var i0e_big = bessel_i0e(Float64(1000.0))
    var i1e_big = bessel_i1e(Float64(1000.0))
    var k0e_big = bessel_k0e(Float64(1000.0))
    var k1e_big = bessel_k1e(Float64(1000.0))
    assert_almost_equal(i0e_big, 1.0 / sqrt(2000.0 * pi), rtol=1e-3)
    assert_almost_equal(i1e_big, 1.0 / sqrt(2000.0 * pi), rtol=1e-3)
    assert_almost_equal(k0e_big, sqrt(pi / 2000.0), rtol=1e-3)
    assert_almost_equal(k1e_big, sqrt(pi / 2000.0), rtol=1e-3)
    # Odd symmetry of i1e, even symmetry of i0e
    assert_almost_equal(
        bessel_i0e(Float64(-5.0)), bessel_i0e(Float64(5.0)), rtol=1e-14
    )
    assert_almost_equal(
        bessel_i1e(Float64(-5.0)), -bessel_i1e(Float64(5.0)), rtol=1e-14
    )

    # Spherical Bessel j_n, y_n values, zeros of j_0 (x = pi), and Dual derivatives
    assert_almost_equal(spherical_jn(0, Float64(0.0)), 1.0, atol=1e-15)
    assert_almost_equal(spherical_jn(1, Float64(0.0)), 0.0, atol=1e-15)
    assert_almost_equal(spherical_jn(3, Float64(0.0)), 0.0, atol=1e-15)
    # At x = pi, j_0(pi) == 0; Miller's normalization must still succeed for n = 5
    assert_almost_equal(
        spherical_jn(5, Float64(pi)), 0.01993541338329357, rtol=1e-12
    )
    assert_true(isnan(spherical_jn(-1, Float64(1.0))))
    assert_true(isnan(spherical_yn(-1, Float64(1.0))))

    # Derivative identity: d/dx j_0(x) = -j_1(x), d/dx y_0(x) = -y_1(x)
    var x_s = Float64(2.5)
    assert_almost_equal(
        spherical_jn(0, variable(x_s)).deriv,
        -spherical_jn(1, x_s),
        rtol=1e-13,
    )
    assert_almost_equal(
        spherical_yn(0, variable(x_s)).deriv,
        -spherical_yn(1, x_s),
        rtol=1e-13,
    )
    # Derivative at x = 0 via Taylor branch: j_0'(0) = 0, j_1'(0) = 1/3
    assert_almost_equal(
        spherical_jn(0, variable(Float64(0.0))).deriv, 0.0, atol=1e-15
    )
    assert_almost_equal(
        spherical_jn(1, variable(Float64(0.0))).deriv, 1.0 / 3.0, rtol=1e-14
    )

    # SIMD multi-lane spherical_jn crossing Taylor/direct and Miller/forward
    var vs = SIMD[f64, 4](0.0, 0.01, 2.0, 8.0)
    _assert_simd_matches_scalar(
        spherical_jn(3, vs),
        SIMD[f64, 4](
            spherical_jn(3, vs[0]),
            spherical_jn(3, vs[1]),
            spherical_jn(3, vs[2]),
            spherical_jn(3, vs[3]),
        ),
        atol=1e-13,
        rtol=1e-12,
        msg="spherical_jn(3) f64x4",
    )


def test_integrals_exp_trig_fresnel() raises:
    # exp1: series (x <= 1), CF (x > 1), pole at 0, NaN for x < 0
    assert_almost_equal(exp1(Float64(0.5)), 0.55977359477616084, rtol=1e-13)
    assert_almost_equal(exp1(Float64(1.0)), 0.21938393439552029, rtol=1e-13)
    assert_almost_equal(exp1(Float64(5.0)), 0.0011482955912753257, rtol=1e-13)
    assert_true(exp1(Float64(0.0)) == inf[f64]())
    assert_true(isnan(exp1(Float64(-1.0))))

    # expi: negative, small positive, moderate, large positive, pole at 0
    assert_almost_equal(expi(Float64(-2.0)), -0.048900510708061118, rtol=1e-13)
    assert_almost_equal(expi(Float64(0.5)), 0.4542199048631736, rtol=1e-13)
    assert_almost_equal(expi(Float64(2.0)), 4.9542343560018898, rtol=1e-13)
    assert_almost_equal(expi(Float64(10.0)), 2492.2289762418777, rtol=1e-12)
    assert_true(expi(Float64(0.0)) == neg_inf[f64]())

    # expn: n=0, n=1 (matches exp1), n>1 across series/CF, negative n -> NaN
    assert_almost_equal(expn(0, Float64(1.5)), 0.14875344009895322, rtol=1e-13)
    assert_almost_equal(expn(1, Float64(1.0)), exp1(Float64(1.0)), rtol=1e-14)
    assert_almost_equal(expn(2, Float64(0.5)), 0.326643862324553, rtol=1e-13)
    assert_almost_equal(expn(3, Float64(2.0)), 0.030133379797815892, rtol=1e-13)
    assert_almost_equal(expn(5, Float64(0.2)), 0.19221032675857866, rtol=1e-13)
    assert_true(isnan(expn(-1, Float64(1.0))))
    assert_true(isnan(expn(2, Float64(-0.5))))

    # sici: series (|x| < 4) & CF (|x| >= 4), odd Si, Ci(0)=-Inf, Ci(<0)=NaN
    var (si05, ci05) = sici(Float64(0.5))
    assert_almost_equal(si05, 0.49310741804306668, rtol=1e-13)
    assert_almost_equal(ci05, -0.1777840788066129, rtol=1e-13)
    var (si6, ci6) = sici(Float64(6.0))
    assert_almost_equal(si6, 1.4246875512805066, rtol=1e-13)
    assert_almost_equal(ci6, -0.068057243893247132, rtol=1e-12)
    var (si_neg, ci_neg) = sici(Float64(-2.0))
    assert_almost_equal(si_neg, -1.6054129768026948, rtol=1e-13)
    assert_true(isnan(ci_neg))
    var (si0, ci0) = sici(Float64(0.0))
    assert_almost_equal(si0, 0.0, atol=1e-15)
    assert_true(ci0 == neg_inf[f64]())

    # shichi: series and large x, odd Shi, Chi(0)=-Inf
    var (shi05, chi05) = shichi(Float64(0.5))
    assert_almost_equal(shi05, 0.50699674981966725, rtol=1e-13)
    assert_almost_equal(chi05, -0.052776844956493617, rtol=1e-13)
    var (shi6, chi6) = shichi(Float64(6.0))
    assert_almost_equal(shi6, 42.995061112445683, rtol=1e-12)
    assert_almost_equal(chi6, 42.994701029993522, rtol=1e-12)
    var (shi0, chi0) = shichi(Float64(0.0))
    assert_almost_equal(shi0, 0.0, atol=1e-15)
    assert_true(chi0 == neg_inf[f64]())

    # fresnel: series (|x| < 1.8) and CF (|x| >= 1.8), odd symmetry
    var (fs05, fc05) = fresnel(Float64(0.5))
    assert_almost_equal(fs05, 0.064732432859999273, rtol=1e-13)
    assert_almost_equal(fc05, 0.49234422587144638, rtol=1e-13)
    var (fs3, fc3) = fresnel(Float64(3.0))
    assert_almost_equal(fs3, 0.49631299896737502, rtol=1e-13)
    assert_almost_equal(fc3, 0.60572078929768558, rtol=1e-13)
    var (fs_neg, fc_neg) = fresnel(Float64(-1.5))
    assert_almost_equal(fs_neg, -0.69750496008209306, rtol=1e-13)
    assert_almost_equal(fc_neg, -0.44526117603982152, rtol=1e-13)

    # Dual derivatives
    var x0 = Float64(1.5)
    assert_almost_equal(
        exp1(variable(x0)).deriv, -exp(-x0) / x0, rtol=1e-13, msg="d/dx exp1"
    )
    assert_almost_equal(
        expi(variable(x0)).deriv, exp(x0) / x0, rtol=1e-13, msg="d/dx expi"
    )
    assert_almost_equal(
        expn(3, variable(x0)).deriv, -expn(2, x0), rtol=1e-13, msg="d/dx E_3"
    )
    var (dsi, dci) = sici(variable(x0))
    assert_almost_equal(dsi.deriv, sin(x0) / x0, rtol=1e-13, msg="d/dx Si")
    assert_almost_equal(dci.deriv, cos(x0) / x0, rtol=1e-13, msg="d/dx Ci")
    var (dfs, dfc) = fresnel(variable(x0))
    assert_almost_equal(
        dfs.deriv, sin(0.5 * pi * x0 * x0), rtol=1e-13, msg="d/dx S(x)"
    )
    assert_almost_equal(
        dfc.deriv, cos(0.5 * pi * x0 * x0), rtol=1e-13, msg="d/dx C(x)"
    )

    # SIMD f64x4 crossing series/CF thresholds
    var vx = SIMD[f64, 4](0.3, 0.9, 1.5, 5.0)
    _assert_simd_matches_scalar(
        exp1(vx),
        SIMD[f64, 4](exp1(vx[0]), exp1(vx[1]), exp1(vx[2]), exp1(vx[3])),
        msg="exp1 f64x4",
    )
    var (vsi, vci) = sici(SIMD[f64, 4](0.5, 2.0, 4.5, 8.0))
    _assert_simd_matches_scalar(
        vsi,
        SIMD[f64, 4](
            sici(Float64(0.5))[0],
            sici(Float64(2.0))[0],
            sici(Float64(4.5))[0],
            sici(Float64(8.0))[0],
        ),
        msg="Si f64x4",
    )
    _assert_simd_matches_scalar(
        vci,
        SIMD[f64, 4](
            sici(Float64(0.5))[1],
            sici(Float64(2.0))[1],
            sici(Float64(4.5))[1],
            sici(Float64(8.0))[1],
        ),
        msg="Ci f64x4",
    )
    var (vfs, vfc) = fresnel(SIMD[f64, 4](-2.5, -0.5, 1.0, 3.0))
    _assert_simd_matches_scalar(
        vfs,
        SIMD[f64, 4](
            fresnel(Float64(-2.5))[0],
            fresnel(Float64(-0.5))[0],
            fresnel(Float64(1.0))[0],
            fresnel(Float64(3.0))[0],
        ),
        msg="fresnel S f64x4",
    )
    _assert_simd_matches_scalar(
        vfc,
        SIMD[f64, 4](
            fresnel(Float64(-2.5))[1],
            fresnel(Float64(-0.5))[1],
            fresnel(Float64(1.0))[1],
            fresnel(Float64(3.0))[1],
        ),
        msg="fresnel C f64x4",
    )


def test_elliptic_carlson_and_legendre() raises:
    # Carlson symmetric integrals
    assert_almost_equal(
        elliprf(Float64(0.0), Float64(1.0), Float64(2.0)),
        1.3110287771460598,
        rtol=1e-13,
    )
    assert_almost_equal(
        elliprf(Float64(1.0), Float64(2.0), Float64(3.0)),
        0.72694593546890818,
        rtol=1e-13,
    )
    assert_almost_equal(
        elliprd(Float64(0.0), Float64(2.0), Float64(1.0)),
        1.7972103521033884,
        rtol=1e-13,
    )
    assert_almost_equal(
        elliprc(Float64(0.0), Float64(1.0)), 0.5 * pi, rtol=1e-13
    )
    assert_almost_equal(
        elliprc(Float64(2.0), Float64(1.0)), 0.88137358701954305, rtol=1e-13
    )
    assert_almost_equal(
        elliprj(Float64(0.0), Float64(1.0), Float64(2.0), Float64(3.0)),
        0.77688623778582333,
        rtol=1e-13,
    )
    assert_true(elliprf(Float64(0.0), Float64(0.0), Float64(1.0)) == inf[f64]())
    assert_true(isnan(elliprf(Float64(-1.0), Float64(1.0), Float64(2.0))))

    # Legendre complete integrals: exact identities & oracle values
    assert_almost_equal(ellipk(Float64(0.0)), 0.5 * pi, rtol=1e-14)
    assert_almost_equal(ellipk(Float64(0.5)), 1.8540746773013719, rtol=1e-13)
    assert_true(ellipk(Float64(1.0)) == inf[f64]())
    assert_true(isnan(ellipk(Float64(1.5))))
    assert_almost_equal(ellipkm1(Float64(1e-6)), 8.2940514636154408, rtol=1e-13)
    assert_almost_equal(ellipe(Float64(0.0)), 0.5 * pi, rtol=1e-14)
    assert_almost_equal(ellipe(Float64(1.0)), 1.0, rtol=1e-14)
    assert_almost_equal(ellipe(Float64(0.5)), 1.3506438810476755, rtol=1e-13)
    assert_true(isnan(ellipe(Float64(1.5))))

    # Legendre incomplete integrals including period reduction (phi > pi/2)
    assert_almost_equal(
        ellipkinc(Float64(0.8), Float64(0.5)), 0.84291985581000684, rtol=1e-13
    )
    assert_almost_equal(
        ellipkinc(Float64(4.0), Float64(0.5)), 4.6195206162571072, rtol=1e-13
    )
    assert_almost_equal(
        ellipeinc(Float64(0.8), Float64(0.5)), 0.76080124296320162, rtol=1e-13
    )
    assert_almost_equal(
        ellipeinc(Float64(4.0), Float64(0.5)), 3.5119277404827929, rtol=1e-13
    )

    # Dual derivatives:
    # dK/dm = (E(m) - (1-m)*K(m)) / (2*m*(1-m)), dE/dm = (E(m) - K(m)) / (2*m)
    var m0 = Float64(0.4)
    var km0 = ellipk(m0)
    var em0 = ellipe(m0)
    assert_almost_equal(
        ellipk(variable(m0)).deriv,
        (em0 - (1.0 - m0) * km0) / (2.0 * m0 * (1.0 - m0)),
        rtol=1e-12,
        msg="d/dm K(m)",
    )
    assert_almost_equal(
        ellipe(variable(m0)).deriv,
        (em0 - km0) / (2.0 * m0),
        rtol=1e-12,
        msg="d/dm E(m)",
    )
    # d/dphi F(phi, m) = 1 / sqrt(1 - m*sin^2(phi))
    var phi0 = Float64(0.8)
    var s_phi = sin(phi0)
    assert_almost_equal(
        ellipkinc(variable(phi0), Dual[Float64].constant(m0)).deriv,
        1.0 / sqrt(1.0 - m0 * s_phi * s_phi),
        rtol=1e-12,
        msg="d/dphi F(phi, m)",
    )
    assert_almost_equal(
        ellipeinc(variable(phi0), Dual[Float64].constant(m0)).deriv,
        sqrt(1.0 - m0 * s_phi * s_phi),
        rtol=1e-12,
        msg="d/dphi E(phi, m)",
    )

    # SIMD f64x4
    var vm = SIMD[f64, 4](-2.0, 0.0, 0.3, 0.85)
    _assert_simd_matches_scalar(
        ellipk(vm),
        SIMD[f64, 4](
            ellipk(vm[0]), ellipk(vm[1]), ellipk(vm[2]), ellipk(vm[3])
        ),
        msg="ellipk f64x4",
    )
    _assert_simd_matches_scalar(
        ellipe(vm),
        SIMD[f64, 4](
            ellipe(vm[0]), ellipe(vm[1]), ellipe(vm[2]), ellipe(vm[3])
        ),
        msg="ellipe f64x4",
    )


def test_orthogonal_polynomials() raises:
    # Exact values against 50-digit mpmath / scipy oracles
    assert_almost_equal(
        eval_chebyt(5, Float64(0.4)), 0.88383999999999996, rtol=1e-13
    )
    assert_almost_equal(
        eval_chebyu(5, Float64(0.4)), 0.67967999999999984, rtol=1e-13
    )
    assert_almost_equal(eval_hermite(4, Float64(1.5)), -15.0, rtol=1e-13)
    assert_almost_equal(eval_hermitenorm(4, Float64(1.5)), -5.4375, rtol=1e-13)
    assert_almost_equal(eval_laguerre(4, Float64(1.5)), -0.2890625, rtol=1e-13)
    assert_almost_equal(
        eval_genlaguerre(4, Float64(2.5), Float64(1.5)), -0.09375, rtol=1e-13
    )
    assert_almost_equal(
        eval_jacobi(4, Float64(1.5), Float64(2.5), Float64(0.3)),
        0.28153125000000007,
        rtol=1e-13,
    )
    assert_almost_equal(
        eval_gegenbauer(4, Float64(1.5), Float64(0.3)),
        -0.16856249999999987,
        rtol=1e-13,
    )

    # Exact identities: T_n(cos t) = cos(n*t), P_n^(0,0)(x) = P_n(x),
    # C_n^(0.5)(x) = P_n(x), L_n^(0)(x) = L_n(x)
    var theta = Float64(0.7)
    assert_almost_equal(
        eval_chebyt(6, cos(theta)), cos(6.0 * theta), rtol=1e-13
    )
    assert_almost_equal(
        eval_jacobi(5, Float64(0.0), Float64(0.0), Float64(0.3)),
        legendre(5, Float64(0.3)),
        rtol=1e-13,
    )
    assert_almost_equal(
        eval_gegenbauer(5, Float64(0.5), Float64(0.3)),
        legendre(5, Float64(0.3)),
        rtol=1e-13,
    )
    assert_almost_equal(
        eval_genlaguerre(5, Float64(0.0), Float64(1.2)),
        eval_laguerre(5, Float64(1.2)),
        rtol=1e-13,
    )

    # Negative degree -> NaN
    assert_true(isnan(eval_chebyt(-1, Float64(0.5))))
    assert_true(isnan(eval_chebyu(-1, Float64(0.5))))
    assert_true(isnan(eval_hermite(-1, Float64(0.5))))
    assert_true(isnan(eval_hermitenorm(-1, Float64(0.5))))
    assert_true(isnan(eval_laguerre(-1, Float64(0.5))))
    assert_true(isnan(eval_genlaguerre(-1, Float64(1.0), Float64(0.5))))
    assert_true(
        isnan(eval_jacobi(-1, Float64(1.0), Float64(1.0), Float64(0.5)))
    )
    assert_true(isnan(eval_gegenbauer(-1, Float64(1.0), Float64(0.5))))

    # Dual derivatives:
    # d/dx T_n(x) = n * U_{n-1}(x), d/dx H_n(x) = 2*n * H_{n-1}(x),
    # d/dx He_n(x) = n * He_{n-1}(x), d/dx L_n(x) = -L_{n-1}^(1)(x)
    var x0 = Float64(0.6)
    assert_almost_equal(
        eval_chebyt(5, variable(x0)).deriv,
        5.0 * eval_chebyu(4, x0),
        rtol=1e-13,
    )
    assert_almost_equal(
        eval_hermite(4, variable(x0)).deriv,
        8.0 * eval_hermite(3, x0),
        rtol=1e-13,
    )
    assert_almost_equal(
        eval_hermitenorm(4, variable(x0)).deriv,
        4.0 * eval_hermitenorm(3, x0),
        rtol=1e-13,
    )
    assert_almost_equal(
        eval_laguerre(4, variable(x0)).deriv,
        -eval_genlaguerre(3, Float64(1.0), x0),
        rtol=1e-13,
    )

    # SIMD f64x4
    var vx = SIMD[f64, 4](-0.8, -0.1, 0.4, 0.9)
    _assert_simd_matches_scalar(
        eval_chebyt(5, vx),
        SIMD[f64, 4](
            eval_chebyt(5, vx[0]),
            eval_chebyt(5, vx[1]),
            eval_chebyt(5, vx[2]),
            eval_chebyt(5, vx[3]),
        ),
        msg="eval_chebyt f64x4",
    )
    _assert_simd_matches_scalar(
        eval_jacobi(4, SIMD[f64, 4](1.5), SIMD[f64, 4](2.5), vx),
        SIMD[f64, 4](
            eval_jacobi(4, Float64(1.5), Float64(2.5), vx[0]),
            eval_jacobi(4, Float64(1.5), Float64(2.5), vx[1]),
            eval_jacobi(4, Float64(1.5), Float64(2.5), vx[2]),
            eval_jacobi(4, Float64(1.5), Float64(2.5), vx[3]),
        ),
        msg="eval_jacobi f64x4",
    )


def test_lambertw_zeta_owens_t() raises:
    # lambertw: k=0 and k=-1, defining equation w * exp(w) == x, domain checks
    assert_almost_equal(lambertw(Float64(1.0)), 0.56714329040978384, rtol=1e-14)
    assert_almost_equal(
        lambertw(Float64(-0.2), 0), -0.25917110181907377, rtol=1e-14
    )
    assert_almost_equal(
        lambertw(Float64(-0.2), -1), -2.5426413577735265, rtol=1e-14
    )
    var w0 = lambertw(Float64(5.0))
    assert_almost_equal(w0 * exp(w0), 5.0, rtol=1e-14)
    var wm1 = lambertw(Float64(-0.05), -1)
    assert_almost_equal(wm1 * exp(wm1), -0.05, rtol=1e-13)
    assert_true(lambertw(Float64(0.0), -1) == neg_inf[f64]())
    assert_true(isnan(lambertw(Float64(-0.5), 0)))
    assert_true(isnan(lambertw(Float64(0.5), -1)))
    assert_true(isnan(lambertw(Float64(1.0), 1)))

    # Dual derivative: W'(x) = W(x) / (x * (1 + W(x)))
    var xw = Float64(2.0)
    var dw = lambertw(variable(xw))
    assert_almost_equal(
        dw.deriv, dw.value / (xw * (1.0 + dw.value)), rtol=1e-13
    )

    # zeta (1-arg and 2-arg) and zetac
    assert_almost_equal(zeta(Float64(2.0)), pi * pi / 6.0, rtol=1e-13)
    assert_almost_equal(zeta(Float64(0.0)), -0.5, rtol=1e-13)
    assert_almost_equal(zeta(Float64(-1.0)), -1.0 / 12.0, rtol=1e-13)
    assert_almost_equal(zeta(Float64(-2.0)), 0.0, atol=1e-14)
    assert_true(zeta(Float64(1.0)) == inf[f64]())
    assert_almost_equal(
        zeta(Float64(2.0), Float64(1.5)), 0.93480220054467933, rtol=1e-13
    )
    assert_true(zeta(Float64(1.0), Float64(1.5)) == inf[f64]())
    assert_true(isnan(zeta(Float64(0.5), Float64(1.5))))
    assert_true(isnan(zeta(Float64(2.0), Float64(0.0))))
    assert_almost_equal(
        zetac(Float64(20.0)), 9.5396203387279621e-07, rtol=1e-13
    )
    assert_true(zetac(Float64(1.0)) == inf[f64]())

    # owens_t: values across |a| <= 1 and |a| > 1, symmetries, Dual derivative
    assert_almost_equal(
        owens_t(Float64(1.0), Float64(0.5)), 0.04306469112078537, rtol=1e-13
    )
    assert_almost_equal(
        owens_t(Float64(1.0), Float64(2.5)), 0.079156380206954868, rtol=1e-13
    )
    assert_almost_equal(owens_t(Float64(0.0), Float64(1.0)), 0.125, rtol=1e-14)
    # Even in h, odd in a
    assert_almost_equal(
        owens_t(Float64(-1.0), Float64(0.5)),
        owens_t(Float64(1.0), Float64(0.5)),
        rtol=1e-14,
    )
    assert_almost_equal(
        owens_t(Float64(1.0), Float64(-2.5)),
        -owens_t(Float64(1.0), Float64(2.5)),
        rtol=1e-14,
    )
    # d/da T(h, a) = exp(-0.5*h^2*(1+a^2)) / (2*pi*(1+a^2))
    var h0 = Float64(1.2)
    var a0 = Float64(0.7)
    var dt = owens_t(Dual[Float64].constant(h0), variable(a0))
    var expected_dt = exp(-0.5 * h0 * h0 * (1.0 + a0 * a0)) / (
        2.0 * pi * (1.0 + a0 * a0)
    )
    assert_almost_equal(dt.deriv, expected_dt, rtol=1e-13)

    # SIMD f64x4
    var vw = SIMD[f64, 4](-0.35, 0.0, 1.0, 10.0)
    _assert_simd_matches_scalar(
        lambertw(vw),
        SIMD[f64, 4](
            lambertw(vw[0]), lambertw(vw[1]), lambertw(vw[2]), lambertw(vw[3])
        ),
        msg="lambertw f64x4",
    )
    var vz = SIMD[f64, 4](-2.5, 0.5, 2.0, 10.0)
    _assert_simd_matches_scalar(
        zeta(vz),
        SIMD[f64, 4](zeta(vz[0]), zeta(vz[1]), zeta(vz[2]), zeta(vz[3])),
        msg="zeta f64x4",
    )


def test_faddeeva_dawsn_hypergeom_struve() raises:
    # wofz: upper & lower half-planes, real-axis relation to exp(-x^2) and dawsn
    var w_uhp = wofz(Complex[f64](1.0, 1.0))
    assert_almost_equal(w_uhp.re, 0.30474420525691259, rtol=1e-12)
    assert_almost_equal(w_uhp.im, 0.20821893820283163, rtol=1e-12)
    var w_lhp = wofz(Complex[f64](1.0, -1.0))
    assert_almost_equal(w_lhp.re, -1.1370378783511974, rtol=1e-12)
    assert_almost_equal(w_lhp.im, 2.0268137918541949, rtol=1e-12)
    var xr = Float64(1.5)
    var w_real = wofz(Complex[f64](xr, 0.0))
    assert_almost_equal(w_real.re, exp(-(xr * xr)), rtol=1e-13)
    assert_almost_equal(w_real.im, (2.0 / sqrt(pi)) * dawsn(xr), rtol=1e-13)

    # dawsn: values, odd symmetry, Dual derivative F'(x) = 1 - 2x*F(x)
    assert_almost_equal(dawsn(Float64(1.0)), 0.5380795069127684, rtol=1e-13)
    assert_almost_equal(dawsn(Float64(5.0)), 0.10213407442427686, rtol=1e-12)
    assert_almost_equal(dawsn(Float64(-1.0)), -dawsn(Float64(1.0)), rtol=1e-14)
    var dd = dawsn(variable(xr))
    assert_almost_equal(dd.deriv, 1.0 - 2.0 * xr * dd.value, rtol=1e-12)

    # hyp1f1: 1F1(a, a, x) = exp(x), negative x Kummer transform, pole, Dual deriv
    assert_almost_equal(
        hyp1f1(Float64(2.5), Float64(2.5), Float64(1.8)), exp(1.8), rtol=1e-13
    )
    assert_almost_equal(
        hyp1f1(Float64(1.5), Float64(2.5), Float64(2.0)),
        3.7684516545940805,
        rtol=1e-13,
    )
    assert_almost_equal(
        hyp1f1(Float64(1.5), Float64(2.5), Float64(-3.0)),
        0.22727824593178744,
        rtol=1e-13,
    )
    assert_true(isnan(hyp1f1(Float64(1.0), Float64(0.0), Float64(1.0))))
    # d/dx 1F1(a; b; x) = (a/b) * 1F1(a+1; b+1; x)
    var d1f1 = hyp1f1(
        Dual[Float64].constant(1.5),
        Dual[Float64].constant(2.5),
        variable(Float64(1.2)),
    )
    assert_almost_equal(
        d1f1.deriv,
        (1.5 / 2.5) * hyp1f1(Float64(2.5), Float64(3.5), Float64(1.2)),
        rtol=1e-12,
    )

    # hyp2f1: elementary identity 2F1(1, 1; 2; -x) = ln(1+x)/x, Pfaff (x < -0.5),
    # 0.5 < x < 1 with non-integer and integer c-a-b, Dual deriv
    assert_almost_equal(
        hyp2f1(Float64(1.0), Float64(1.0), Float64(2.0), Float64(-0.4)),
        log(1.4) / 0.4,
        rtol=1e-13,
    )
    assert_almost_equal(
        hyp2f1(Float64(0.5), Float64(1.5), Float64(2.5), Float64(-2.0)),
        0.69116536356909264,
        rtol=1e-12,
    )
    assert_almost_equal(
        hyp2f1(Float64(0.5), Float64(1.5), Float64(2.5), Float64(0.75)),
        1.4183991523122905,
        rtol=1e-12,
    )
    assert_almost_equal(
        hyp2f1(Float64(1.0), Float64(2.0), Float64(3.0), Float64(0.75)),
        2.2623799506485001,
        rtol=1e-10,
    )
    assert_true(
        isnan(hyp2f1(Float64(1.0), Float64(1.0), Float64(2.0), Float64(1.0)))
    )
    # d/dx 2F1(a, b; c; x) = (a*b/c) * 2F1(a+1, b+1; c+1; x)
    var d2f1 = hyp2f1(
        Dual[Float64].constant(0.5),
        Dual[Float64].constant(1.5),
        Dual[Float64].constant(2.5),
        variable(Float64(0.3)),
    )
    assert_almost_equal(
        d2f1.deriv,
        (0.5 * 1.5 / 2.5)
        * hyp2f1(Float64(1.5), Float64(2.5), Float64(3.5), Float64(0.3)),
        rtol=1e-12,
    )

    # struve & modstruve: series, asymptotic, negative half-integer orders, Dual deriv
    assert_almost_equal(
        struve(Float64(1.5), Float64(2.0)), 0.45066109396293091, rtol=1e-12
    )
    assert_almost_equal(
        struve(Float64(1.5), Float64(25.0)), 2.0158878387315546, rtol=1e-10
    )
    assert_almost_equal(
        modstruve(Float64(1.5), Float64(2.0)), 0.70284626122635829, rtol=1e-12
    )
    assert_almost_equal(
        modstruve(Float64(1.5), Float64(25.0)), 5515353356.4242792, rtol=1e-9
    )
    # H_{-3/2}(x) == Y_{-3/2}(x), L_{-3/2}(x) == I_{3/2}(x)
    assert_almost_equal(
        struve(Float64(-1.5), Float64(2.0)),
        bessel_yv(Float64(-1.5), Float64(2.0)),
        rtol=1e-11,
    )
    assert_almost_equal(
        modstruve(Float64(-1.5), Float64(2.0)),
        bessel_iv(Float64(1.5), Float64(2.0)),
        rtol=1e-11,
    )
    # d/dx H_0(x) = 2/pi - H_1(x)
    var dh0 = struve(Dual[Float64].constant(0.0), variable(Float64(2.0)))
    assert_almost_equal(
        dh0.deriv, 2.0 / pi - struve(Float64(1.0), Float64(2.0)), rtol=1e-11
    )


def test_real_order_bessel_v() raises:
    # Exact half-integer identities:
    # J_{1/2}(x) = sqrt(2/(pi*x))*sin(x), K_{1/2}(x) = sqrt(pi/(2*x))*exp(-x)
    var x = Float64(3.0)
    assert_almost_equal(
        bessel_jv(Float64(0.5), x), sqrt(2.0 / (pi * x)) * sin(x), rtol=1e-13
    )
    assert_almost_equal(
        bessel_yv(Float64(0.5), x), -sqrt(2.0 / (pi * x)) * cos(x), rtol=1e-13
    )
    assert_almost_equal(
        bessel_kv(Float64(0.5), x), sqrt(pi / (2.0 * x)) * exp(-x), rtol=1e-12
    )
    assert_almost_equal(
        bessel_kve(Float64(0.5), x), sqrt(pi / (2.0 * x)), rtol=1e-12
    )

    # Oracle values at v = 2.5, x = 3.0
    assert_almost_equal(
        bessel_jv(Float64(2.5), x), 0.41271003220971597, rtol=1e-12
    )
    assert_almost_equal(
        bessel_yv(Float64(2.5), x), -0.3690407300737979, rtol=1e-11
    )
    assert_almost_equal(
        bessel_iv(Float64(2.5), x), 1.5153394466819652, rtol=1e-12
    )
    assert_almost_equal(
        bessel_kv(Float64(2.5), x), 0.084060631974117381, rtol=1e-11
    )

    # Negative orders and integer orders matching bessel_jn/yn/in/kn
    assert_almost_equal(
        bessel_jv(Float64(-2.0), x), bessel_jv(Float64(2.0), x), rtol=1e-13
    )
    assert_almost_equal(
        bessel_jv(Float64(-3.0), x), -bessel_jv(Float64(3.0), x), rtol=1e-13
    )
    assert_almost_equal(
        bessel_jv(Float64(-3.0), x), -bessel_jn(3, x), rtol=1e-6
    )
    assert_almost_equal(bessel_yv(Float64(2.0), x), bessel_yn(2, x), rtol=1e-8)
    assert_almost_equal(bessel_iv(Float64(-2.0), x), bessel_in(2, x), rtol=1e-8)
    assert_almost_equal(bessel_kv(Float64(-2.0), x), bessel_kn(2, x), rtol=1e-7)

    # Large-x scaled ive / kve stay finite at x = 1000
    assert_almost_equal(
        bessel_ive(Float64(2.5), Float64(1000.0)),
        1.0 / sqrt(2000.0 * pi),
        rtol=1e-2,
    )
    assert_almost_equal(
        bessel_kve(Float64(2.5), Float64(1000.0)),
        sqrt(pi / 2000.0),
        rtol=1e-2,
    )

    # Dual derivatives: d/dx J_v(x) = J_{v-1}(x) - (v/x)*J_v(x),
    # d/dx K_v(x) = -K_{v-1}(x) - (v/x)*K_v(x)
    var djv = bessel_jv(Dual[Float64].constant(1.5), variable(x))
    assert_almost_equal(
        djv.deriv,
        bessel_jv(Float64(0.5), x) - (1.5 / x) * bessel_jv(Float64(1.5), x),
        rtol=1e-12,
    )
    var dkv = bessel_kv(Dual[Float64].constant(1.5), variable(x))
    assert_almost_equal(
        dkv.deriv,
        -bessel_kv(Float64(0.5), x) - (1.5 / x) * bessel_kv(Float64(1.5), x),
        rtol=1e-10,
    )

    # SIMD f64x4 crossing series & Hankel asymptotic regimes
    var vv = SIMD[f64, 4](0.5, 1.5, 2.5, -1.5)
    var vx = SIMD[f64, 4](1.0, 5.0, 20.0, 25.0)
    _assert_simd_matches_scalar(
        bessel_jv(vv, vx),
        SIMD[f64, 4](
            bessel_jv(vv[0], vx[0]),
            bessel_jv(vv[1], vx[1]),
            bessel_jv(vv[2], vx[2]),
            bessel_jv(vv[3], vx[3]),
        ),
        msg="bessel_jv f64x4",
    )
    _assert_simd_matches_scalar(
        bessel_kve(vv, vx),
        SIMD[f64, 4](
            bessel_kve(vv[0], vx[0]),
            bessel_kve(vv[1], vx[1]),
            bessel_kve(vv[2], vx[2]),
            bessel_kve(vv[3], vx[3]),
        ),
        msg="bessel_kve f64x4",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
