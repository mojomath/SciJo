# ===----------------------------------------------------------------------=== #
# SciJo: 50-digit mpmath accuracy harness for scijo.types._libm & scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Evaluates every function in `scijo.types._libm` and `scijo.special` against
50-digit `mpmath` reference values across representative grids spanning all
numerical regimes, reports IEEE-754 ULP, relative, and absolute error in a
formatted table, and asserts per-function accuracy bounds.

Run via:
    pixi run --locked -e test accuracy
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import abs, isinf, isnan
from std.memory import bitcast
from std.python import Python, PythonObject

# ===----------------------------------------------------------------------=== #
# Third-party
# ===----------------------------------------------------------------------=== #
import numojo as nm

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
import scijo.types._libm as _libm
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
    bessel_j0,
    bessel_j1,
    bessel_jn,
    bessel_k0,
    bessel_k0e,
    bessel_k1,
    bessel_k1e,
    bessel_kn,
    bessel_y0,
    bessel_y1,
    bessel_yn,
    comb,
    digamma,
    entr,
    erf,
    erfc,
    erfcinv,
    erfinv,
    expit,
    factorial,
    gamma,
    gamma_inc,
    gamma_incc,
    gammainccinv,
    gammaincinv,
    gammasgn,
    kl_div,
    legendre,
    lnbeta,
    lngamma,
    log_expit,
    log_ndtr,
    logit,
    logsumexp,
    ndtr,
    ndtri,
    perm,
    poch,
    polygamma,
    rel_entr,
    spherical_jn,
    spherical_yn,
    xlog1py,
    xlogy,
)


def _to_ordered_u64(x: Float64) -> UInt64:
    """Maps finite IEEE-754 Float64 to a monotonically ordered UInt64."""
    # Normalize -0.0 to +0.0 before bitcasting.
    var norm = x + 0.0
    var bits = bitcast[DType.uint64](norm)
    comptime SIGN_BIT: UInt64 = UInt64(1) << 63
    if (bits & SIGN_BIT) != 0:
        return ~bits
    return bits | SIGN_BIT


def _ulp_diff(a: Float64, b: Float64) -> UInt64:
    """Exact IEEE-754 ULP distance between two finite Float64 values."""
    if a == b:
        return 0
    var oa = _to_ordered_u64(a)
    var ob = _to_ordered_u64(b)
    var diff = oa - ob if oa >= ob else ob - oa
    # Account for the 1-code gap between -0.0 (~0x8000...) and +0.0 (0x8000...).
    if (a < 0.0 and b > 0.0) or (a > 0.0 and b < 0.0):
        diff -= 1
    return diff


@fieldwise_init
struct AccuracyStats(Copyable, Movable):
    var name: String
    var count: Int
    var max_ulp: UInt64
    var max_rel: Float64
    var max_abs: Float64
    var has_nonfinite: Bool

    def __init__(out self, name: String):
        self.name = name
        self.count = 0
        self.max_ulp = 0
        self.max_rel = 0.0
        self.max_abs = 0.0
        self.has_nonfinite = False

    def record(mut self, got: Float64, ref_val: Float64):
        self.count += 1
        if isnan(got) or isinf(got) or isnan(ref_val) or isinf(ref_val):
            self.has_nonfinite = True
            return
        var ulp = _ulp_diff(got, ref_val)
        if ulp > self.max_ulp:
            self.max_ulp = ulp
        var abs_err = abs(got - ref_val)
        if abs_err > self.max_abs:
            self.max_abs = abs_err
        var rel_err = Float64(0.0)
        if ref_val != 0.0:
            rel_err = abs_err / abs(ref_val)
        elif got != 0.0:
            rel_err = abs_err
        if rel_err > self.max_rel:
            self.max_rel = rel_err


def _pad_right(s: String, width: Int) -> String:
    var out = s
    var n = out.byte_length()
    while n < width:
        out += " "
        n += 1
    return out


def _pad_left(s: String, width: Int) -> String:
    var n = s.byte_length()
    if n >= width:
        return s
    var pad = String("")
    for _ in range(width - n):
        pad += " "
    return pad + s


def _fmt_sci(py_fmt: PythonObject, x: Float64) raises -> String:
    return String(py=py_fmt(x, ".2e"))


def _check_and_print(
    stats: AccuracyStats,
    max_ulp_bound: UInt64,
    max_rel_bound: Float64,
    max_abs_bound: Float64,
    py_fmt: PythonObject,
    mut failures: List[String],
) raises:
    var ok = not stats.has_nonfinite
    if max_ulp_bound > 0 and stats.max_ulp > max_ulp_bound:
        ok = False
    if max_rel_bound > 0.0 and stats.max_rel > max_rel_bound:
        ok = False
    if max_abs_bound > 0.0 and stats.max_abs > max_abs_bound:
        ok = False

    var status = "PASS" if ok else "FAIL"
    var bound_str: String
    if max_ulp_bound > 0:
        bound_str = "<=" + String(max_ulp_bound) + " ULP"
    elif max_rel_bound > 0.0 and max_abs_bound > 0.0:
        bound_str = (
            "rel<="
            + _fmt_sci(py_fmt, max_rel_bound)
            + ", abs<="
            + _fmt_sci(py_fmt, max_abs_bound)
        )
    elif max_rel_bound > 0.0:
        bound_str = "rel<=" + _fmt_sci(py_fmt, max_rel_bound)
    else:
        bound_str = "abs<=" + _fmt_sci(py_fmt, max_abs_bound)

    var ulp_str = "NONFINITE" if stats.has_nonfinite else String(stats.max_ulp)
    var line = (
        _pad_right(stats.name, 20)
        + " | "
        + _pad_left(String(stats.count), 4)
        + " | "
        + _pad_left(ulp_str, 12)
        + " | "
        + _pad_left(_fmt_sci(py_fmt, stats.max_rel), 11)
        + " | "
        + _pad_left(_fmt_sci(py_fmt, stats.max_abs), 11)
        + " | "
        + _pad_right(bound_str, 26)
        + " | "
        + status
    )
    print(line)
    if not ok:
        failures.append(
            stats.name
            + " (max_ulp="
            + ulp_str
            + ", max_rel="
            + _fmt_sci(py_fmt, stats.max_rel)
            + ", max_abs="
            + _fmt_sci(py_fmt, stats.max_abs)
            + ", bound="
            + bound_str
            + ")"
        )


def _linspace(start: Float64, stop: Float64, n: Int) -> List[Float64]:
    var xs = List[Float64](capacity=n)
    if n <= 1:
        xs.append(start)
        return xs^
    var step = (stop - start) / Float64(n - 1)
    for i in range(n):
        xs.append(start + Float64(i) * step)
    return xs^


def main() raises:
    var mp = Python.import_module("mpmath")
    var builtins = Python.import_module("builtins")
    mp.mp.dps = 50
    var py_fmt = builtins.format

    var failures = List[String]()

    print("=" * 114)
    print(
        "SciJo 50-digit mpmath Accuracy Harness (Float64, mpmath.mp.dps = 50)"
    )
    print("=" * 114)
    print(
        _pad_right("Function", 20)
        + " | "
        + _pad_left("N", 4)
        + " | "
        + _pad_left("Max ULP", 12)
        + " | "
        + _pad_left("Max Rel Err", 11)
        + " | "
        + _pad_left("Max Abs Err", 11)
        + " | "
        + _pad_right("Bound", 26)
        + " | Status"
    )
    print("-" * 114)

    # ------------------------------------------------------------------
    # 1. scijo.types._libm (strict <= 2 ULP)
    # ------------------------------------------------------------------
    var st_exp = AccuracyStats("_libm.exp")
    var exp_grid: List[Float64] = [
        -744.0,
        -720.0,
        -708.0,
        -500.0,
        -100.0,
        -10.0,
        -2.5,
        -1.0,
        -0.34657359027997264,
        -1e-6,
        -1e-12,
        0.0,
        1e-12,
        1e-6,
        0.34657359027997264,
        1.0,
        2.5,
        10.0,
        100.0,
        500.0,
        709.0,
        709.78,
    ]
    for x in _linspace(-20.0, 20.0, 41):
        exp_grid.append(x)
    for x in exp_grid:
        var r = Float64(py=builtins.float(mp.exp(mp.mpf(x))))
        st_exp.record(_libm.exp_f64(x), r)
    _check_and_print(st_exp, 2, 0.0, 0.0, py_fmt, failures)

    var st_log = AccuracyStats("_libm.log")
    var log_grid: List[Float64] = [
        1e-320,
        1e-310,
        1e-300,
        1e-100,
        1e-20,
        1e-10,
        1e-3,
        0.5,
        0.7071067811865475,
        0.99999999,
        1.0,
        1.00000001,
        1.4142135623730951,
        2.0,
        10.0,
        1e10,
        1e100,
        1e300,
    ]
    for x in _linspace(0.05, 5.0, 40):
        log_grid.append(x)
    for x in log_grid:
        var r = Float64(py=builtins.float(mp.log(mp.mpf(x))))
        st_log.record(_libm.log_f64(x), r)
    _check_and_print(st_log, 2, 0.0, 0.0, py_fmt, failures)

    var st_libm_erf = AccuracyStats("_libm.erf")
    var st_libm_erfc = AccuracyStats("_libm.erfc")
    var erf_grid: List[Float64] = [
        -10.0,
        -6.0,
        -3.0,
        -2.85,
        -1.25,
        -0.84375,
        -0.25,
        -1e-6,
        0.0,
        1e-6,
        0.24,
        0.25,
        0.84375,
        1.25,
        2.85,
        3.0,
        6.0,
        10.0,
        15.0,
        20.0,
        26.0,
    ]
    for x in _linspace(-5.0, 5.0, 41):
        erf_grid.append(x)
    for x in erf_grid:
        var r_erf = Float64(py=builtins.float(mp.erf(mp.mpf(x))))
        var r_erfc = Float64(py=builtins.float(mp.erfc(mp.mpf(x))))
        st_libm_erf.record(_libm.erf_f64(x), r_erf)
        st_libm_erfc.record(_libm.erfc_f64(x), r_erfc)
    _check_and_print(st_libm_erf, 2, 0.0, 0.0, py_fmt, failures)
    _check_and_print(st_libm_erfc, 2, 0.0, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 2. scijo.special: erf, erfc
    # ------------------------------------------------------------------
    var st_erf = AccuracyStats("special.erf")
    var st_erfc = AccuracyStats("special.erfc")
    for x in erf_grid:
        var r_erf = Float64(py=builtins.float(mp.erf(mp.mpf(x))))
        var r_erfc = Float64(py=builtins.float(mp.erfc(mp.mpf(x))))
        st_erf.record(erf(x), r_erf)
        st_erfc.record(erfc(x), r_erfc)
    _check_and_print(st_erf, 2, 0.0, 0.0, py_fmt, failures)
    _check_and_print(st_erfc, 2, 0.0, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 3. gamma, lngamma (reflection x < 0.5 and Lanczos x >= 0.5)
    # ------------------------------------------------------------------
    var st_gamma = AccuracyStats("special.gamma")
    var st_lngamma = AccuracyStats("special.lngamma")
    var gamma_grid: List[Float64] = [
        -10.3,
        -5.7,
        -3.5,
        -2.25,
        -1.5,
        -0.75,
        -0.5,
        -0.1,
        0.01,
        0.1,
        0.25,
        0.49,
        0.5,
        0.51,
        1.0,
        1.5,
        2.0,
        2.5,
        5.0,
        10.0,
        20.0,
        50.0,
        100.0,
        150.0,
        170.0,
    ]
    for x in gamma_grid:
        var g_ref = mp.gamma(mp.mpf(x))
        st_gamma.record(gamma(x), Float64(py=builtins.float(g_ref)))
        st_lngamma.record(
            lngamma(x), Float64(py=builtins.float(mp.log(mp.fabs(g_ref))))
        )
    # Extra large-x points for lngamma where gamma overflows
    for x in [Float64(200.0), Float64(500.0), Float64(1000.0), Float64(1e6)]:
        var lg_ref = mp.log(mp.fabs(mp.gamma(mp.mpf(x))))
        st_lngamma.record(lngamma(x), Float64(py=builtins.float(lg_ref)))
    _check_and_print(st_gamma, 0, 1e-12, 0.0, py_fmt, failures)
    _check_and_print(st_lngamma, 0, 1e-12, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 4. beta, lnbeta
    # ------------------------------------------------------------------
    var st_beta = AccuracyStats("special.beta")
    var st_lnbeta = AccuracyStats("special.lnbeta")
    var ab_vals: List[Float64] = [0.25, 0.5, 1.0, 2.5, 5.0, 12.0, 30.0]
    for a in ab_vals:
        for b in ab_vals:
            var b_ref = mp.beta(mp.mpf(a), mp.mpf(b))
            st_beta.record(beta(a, b), Float64(py=builtins.float(b_ref)))
            st_lnbeta.record(
                lnbeta(a, b), Float64(py=builtins.float(mp.log(b_ref)))
            )
    _check_and_print(st_beta, 0, 1e-12, 0.0, py_fmt, failures)
    _check_and_print(st_lnbeta, 0, 1e-12, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 5. digamma, polygamma (m = 1, 2, 3)
    # ------------------------------------------------------------------
    var st_digamma = AccuracyStats("special.digamma")
    var digamma_grid: List[Float64] = [
        -10.3,
        -5.5,
        -2.25,
        -0.5,
        -0.1,
        0.05,
        0.25,
        0.5,
        1.0,
        1.5,
        2.5,
        5.5,
        6.0,
        6.5,
        10.0,
        50.0,
        200.0,
    ]
    for x in digamma_grid:
        var r = Float64(py=builtins.float(mp.psi(0, mp.mpf(x))))
        st_digamma.record(digamma(x), r)
    # Upgraded digamma shifts to x>=10 with 6 Bernoulli terms (B2..B12).
    _check_and_print(st_digamma, 0, 1e-13, 0.0, py_fmt, failures)

    var st_polygamma = AccuracyStats("special.polygamma")
    var pg_grid: List[Float64] = [
        0.1,
        0.5,
        1.0,
        1.5,
        2.5,
        5.0,
        10.0,
        14.5,
        15.0,
        15.5,
        25.0,
        100.0,
    ]
    for m in [1, 2, 3]:
        for x in pg_grid:
            var r = Float64(py=builtins.float(mp.psi(m, mp.mpf(x))))
            st_polygamma.record(polygamma(m, x), r)
    _check_and_print(st_polygamma, 0, 1e-11, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 6. gamma_inc, gamma_incc (series x < a+1 and CF x >= a+1)
    # ------------------------------------------------------------------
    var st_ginc = AccuracyStats("special.gamma_inc")
    var st_gincc = AccuracyStats("special.gamma_incc")
    var gi_as: List[Float64] = [0.25, 0.5, 1.0, 2.5, 5.0, 15.0]
    var gi_xs: List[Float64] = [0.0, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0]
    for a in gi_as:
        for x in gi_xs:
            var r_p = Float64(
                py=builtins.float(
                    mp.gammainc(mp.mpf(a), 0, mp.mpf(x), regularized=True)
                )
            )
            var r_q = Float64(
                py=builtins.float(
                    mp.gammainc(mp.mpf(a), mp.mpf(x), mp.inf, regularized=True)
                )
            )
            st_ginc.record(gamma_inc(a, x), r_p)
            st_gincc.record(gamma_incc(a, x), r_q)
    _check_and_print(st_ginc, 0, 1e-11, 1e-12, py_fmt, failures)
    _check_and_print(st_gincc, 0, 1e-11, 1e-12, py_fmt, failures)

    # ------------------------------------------------------------------
    # 7. beta_inc (direct CF and symmetry complement, plus boundaries)
    # ------------------------------------------------------------------
    var st_binc = AccuracyStats("special.beta_inc")
    var bi_as: List[Float64] = [0.5, 1.0, 2.0, 5.0, 12.0]
    var bi_bs: List[Float64] = [0.5, 1.0, 3.0, 8.0]
    var bi_xs: List[Float64] = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
    for a in bi_as:
        for b in bi_bs:
            for x in bi_xs:
                var r = Float64(
                    py=builtins.float(
                        mp.betainc(
                            mp.mpf(a), mp.mpf(b), 0, mp.mpf(x), regularized=True
                        )
                    )
                )
                st_binc.record(beta_inc(a, b, x), r)
    _check_and_print(st_binc, 0, 1e-11, 1e-12, py_fmt, failures)

    # ------------------------------------------------------------------
    # 8. Bessel order 0/1 (series < 15 / < 8 and asymptotic >= 15 / >= 8)
    # ------------------------------------------------------------------
    var st_j0 = AccuracyStats("special.bessel_j0")
    var st_j1 = AccuracyStats("special.bessel_j1")
    var st_i0 = AccuracyStats("special.bessel_i0")
    var st_i1 = AccuracyStats("special.bessel_i1")
    var bessel_ji_grid: List[Float64] = [
        -25.0,
        -15.5,
        -14.5,
        -5.0,
        -1.0,
        -0.1,
        0.0,
        0.1,
        1.0,
        2.0,
        5.0,
        10.0,
        14.5,
        15.0,
        15.5,
        20.0,
        30.0,
        50.0,
    ]
    for x in bessel_ji_grid:
        st_j0.record(
            bessel_j0(x), Float64(py=builtins.float(mp.besselj(0, mp.mpf(x))))
        )
        st_j1.record(
            bessel_j1(x), Float64(py=builtins.float(mp.besselj(1, mp.mpf(x))))
        )
        st_i0.record(
            bessel_i0(x), Float64(py=builtins.float(mp.besseli(0, mp.mpf(x))))
        )
        st_i1.record(
            bessel_i1(x), Float64(py=builtins.float(mp.besseli(1, mp.mpf(x))))
        )
    # Baseline: current order-0/1 Bessel splits series/8-term asymptotic at x=15.
    _check_and_print(st_j0, 0, 0.0, 5e-10, py_fmt, failures)
    _check_and_print(st_j1, 0, 0.0, 1e-10, py_fmt, failures)
    _check_and_print(st_i0, 0, 5e-9, 0.0, py_fmt, failures)
    _check_and_print(st_i1, 0, 5e-9, 0.0, py_fmt, failures)

    var st_y0 = AccuracyStats("special.bessel_y0")
    var st_y1 = AccuracyStats("special.bessel_y1")
    var st_k0 = AccuracyStats("special.bessel_k0")
    var st_k1 = AccuracyStats("special.bessel_k1")
    var bessel_yk_grid: List[Float64] = [
        0.05,
        0.2,
        0.5,
        1.0,
        2.0,
        5.0,
        7.5,
        8.0,
        8.5,
        12.0,
        14.5,
        15.0,
        15.5,
        20.0,
        30.0,
        50.0,
    ]
    for x in bessel_yk_grid:
        st_y0.record(
            bessel_y0(x), Float64(py=builtins.float(mp.bessely(0, mp.mpf(x))))
        )
        st_y1.record(
            bessel_y1(x), Float64(py=builtins.float(mp.bessely(1, mp.mpf(x))))
        )
        st_k0.record(
            bessel_k0(x), Float64(py=builtins.float(mp.besselk(0, mp.mpf(x))))
        )
        st_k1.record(
            bessel_k1(x), Float64(py=builtins.float(mp.besselk(1, mp.mpf(x))))
        )
    # Baseline: current Y0/Y1 split at x=15; K0/K1 split at x=8 (~1.3e-7 rel).
    _check_and_print(st_y0, 0, 0.0, 1e-10, py_fmt, failures)
    _check_and_print(st_y1, 0, 0.0, 5e-10, py_fmt, failures)
    _check_and_print(st_k0, 0, 5e-7, 0.0, py_fmt, failures)
    _check_and_print(st_k1, 0, 5e-7, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 9. General-order Bessel Jn, Yn, In, Kn
    # ------------------------------------------------------------------
    var st_jn = AccuracyStats("special.bessel_jn")
    var st_in = AccuracyStats("special.bessel_in")
    var bn_ji_grid: List[Float64] = [
        -12.0,
        -2.0,
        0.0,
        0.5,
        2.0,
        5.0,
        12.0,
        25.0,
    ]
    for n in [2, 5, 10]:
        for x in bn_ji_grid:
            st_jn.record(
                bessel_jn(n, x),
                Float64(py=builtins.float(mp.besselj(n, mp.mpf(x)))),
            )
            st_in.record(
                bessel_in(n, x),
                Float64(py=builtins.float(mp.besseli(n, mp.mpf(x)))),
            )
    # Baseline: current Miller/forward recurrence on top of order-0/1 Bessel.
    _check_and_print(st_jn, 0, 0.0, 5e-7, py_fmt, failures)
    _check_and_print(st_in, 0, 5e-8, 0.0, py_fmt, failures)

    var st_yn = AccuracyStats("special.bessel_yn")
    var st_kn = AccuracyStats("special.bessel_kn")
    var bn_yk_grid: List[Float64] = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
    for n in [2, 5]:
        for x in bn_yk_grid:
            st_yn.record(
                bessel_yn(n, x),
                Float64(py=builtins.float(mp.bessely(n, mp.mpf(x)))),
            )
            st_kn.record(
                bessel_kn(n, x),
                Float64(py=builtins.float(mp.besselk(n, mp.mpf(x)))),
            )
    _check_and_print(st_yn, 0, 0.0, 1e-9, py_fmt, failures)
    _check_and_print(st_kn, 0, 5e-8, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 10. Airy Ai, Bi (oscillatory < -9, series [-9, 6), exponential >= 6)
    # ------------------------------------------------------------------
    var st_ai = AccuracyStats("special.airy_ai")
    var st_bi = AccuracyStats("special.airy_bi")
    var airy_grid: List[Float64] = [
        -30.0,
        -20.0,
        -12.0,
        -9.5,
        -9.0,
        -8.5,
        -5.0,
        -2.0,
        0.0,
        1.0,
        3.0,
        5.5,
        6.0,
        6.5,
        10.0,
        15.0,
        25.0,
    ]
    for x in airy_grid:
        st_ai.record(
            airy_ai(x), Float64(py=builtins.float(mp.airyai(mp.mpf(x))))
        )
        st_bi.record(
            airy_bi(x), Float64(py=builtins.float(mp.airybi(mp.mpf(x))))
        )
    _check_and_print(st_ai, 0, 0.0, 1e-10, py_fmt, failures)
    _check_and_print(st_bi, 0, 1e-6, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 11. Legendre polynomials P_n(x)
    # ------------------------------------------------------------------
    var st_leg = AccuracyStats("special.legendre")
    var leg_grid = _linspace(-1.0, 1.0, 21)
    for n in [0, 1, 2, 5, 10, 20]:
        for x in leg_grid:
            st_leg.record(
                legendre(n, x),
                Float64(py=builtins.float(mp.legendre(n, mp.mpf(x)))),
            )
    _check_and_print(st_leg, 0, 0.0, 1e-12, py_fmt, failures)

    # ------------------------------------------------------------------
    # 12. Inverse error & standard normal distributions
    # ------------------------------------------------------------------
    var st_erfinv = AccuracyStats("special.erfinv")
    var erfinv_grid: List[Float64] = [
        -0.999999999,
        -0.9999,
        -0.9,
        -0.5,
        -0.1,
        -1e-6,
        -1e-12,
        0.0,
        1e-12,
        1e-6,
        0.1,
        0.5,
        0.9,
        0.9999,
        0.999999999,
        1.0 - 1e-15,
    ]
    for y in erfinv_grid:
        var r = Float64(py=builtins.float(mp.erfinv(mp.mpf(y))))
        st_erfinv.record(erfinv(y), r)
    _check_and_print(st_erfinv, 0, 1e-13, 0.0, py_fmt, failures)

    var st_erfcinv = AccuracyStats("special.erfcinv")
    var erfcinv_grid: List[Float64] = [
        1e-40,
        1e-20,
        1e-10,
        1e-4,
        1e-2,
        0.1,
        0.5,
        0.9,
        1.0,
        1.1,
        1.5,
        1.9,
        1.9999,
        2.0 - 1e-12,
    ]
    for y in erfcinv_grid:
        var r = Float64(py=builtins.float(mp.erfinv(mp.mpf(1) - mp.mpf(y))))
        st_erfcinv.record(erfcinv(y), r)
    _check_and_print(st_erfcinv, 0, 1e-13, 0.0, py_fmt, failures)

    var st_ndtr = AccuracyStats("special.ndtr")
    var st_log_ndtr = AccuracyStats("special.log_ndtr")
    var ndtr_grid: List[Float64] = [
        -35.0,
        -20.0,
        -10.5,
        -10.0,
        -9.5,
        -5.0,
        -2.0,
        -1.0,
        0.0,
        1.0,
        1.95,
        2.0,
        2.05,
        5.0,
        8.0,
        20.0,
    ]
    for x in ndtr_grid:
        var phi = mp.mpf("0.5") * mp.erfc(-mp.mpf(x) / mp.sqrt(2))
        st_ndtr.record(ndtr(x), Float64(py=builtins.float(phi)))
        st_log_ndtr.record(log_ndtr(x), Float64(py=builtins.float(mp.log(phi))))
    # Deep left tail for log_ndtr where ndtr underflows to 0
    for x in [Float64(-50.0), Float64(-100.0), Float64(-1000.0)]:
        var phi = mp.mpf("0.5") * mp.erfc(-mp.mpf(x) / mp.sqrt(2))
        st_log_ndtr.record(log_ndtr(x), Float64(py=builtins.float(mp.log(phi))))
    _check_and_print(st_ndtr, 0, 1e-13, 1e-15, py_fmt, failures)
    _check_and_print(st_log_ndtr, 0, 1e-13, 0.0, py_fmt, failures)

    var st_ndtri = AccuracyStats("special.ndtri")
    var ndtri_grid: List[Float64] = [
        1e-40,
        1e-20,
        1e-10,
        1e-4,
        0.01,
        0.1,
        0.25,
        0.5,
        0.75,
        0.9,
        0.99,
        1.0 - 1e-4,
        1.0 - 1e-10,
        1.0 - 1e-15,
    ]
    for p in ndtri_grid:
        var r = Float64(
            py=builtins.float(
                mp.sqrt(2) * mp.erfinv(mp.mpf(2) * mp.mpf(p) - mp.mpf(1))
            )
        )
        st_ndtri.record(ndtri(p), r)
    _check_and_print(st_ndtri, 0, 1e-13, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 13. Incomplete gamma/beta inverses & complement
    # ------------------------------------------------------------------
    var sp = Python.import_module("scipy.special")
    var st_ginv = AccuracyStats("special.gammaincinv")
    var st_gcinv = AccuracyStats("special.gammainccinv")
    var gi_inv_as: List[Float64] = [0.25, 0.5, 1.0, 2.5, 5.0, 15.0]
    var gi_inv_ys: List[Float64] = [
        1e-8,
        1e-4,
        0.05,
        0.25,
        0.5,
        0.75,
        0.95,
        1.0 - 1e-4,
        1.0 - 1e-8,
    ]
    for a in gi_inv_as:
        for y in gi_inv_ys:
            var r_p = Float64(py=builtins.float(sp.gammaincinv(a, y)))
            var r_q = Float64(py=builtins.float(sp.gammainccinv(a, y)))
            st_ginv.record(gammaincinv(a, y), r_p)
            st_gcinv.record(gammainccinv(a, y), r_q)
    _check_and_print(st_ginv, 0, 1e-11, 0.0, py_fmt, failures)
    _check_and_print(st_gcinv, 0, 1e-11, 0.0, py_fmt, failures)

    var st_bincc = AccuracyStats("special.betaincc")
    var st_binv = AccuracyStats("special.betaincinv")
    for a in bi_as:
        for b in bi_bs:
            for x in bi_xs:
                var r_c = Float64(
                    py=builtins.float(
                        mp.betainc(
                            mp.mpf(b),
                            mp.mpf(a),
                            0,
                            mp.mpf(1) - mp.mpf(x),
                            regularized=True,
                        )
                    )
                )
                st_bincc.record(betaincc(a, b, x), r_c)
    var bi_inv_ys: List[Float64] = [
        1e-6,
        0.01,
        0.1,
        0.25,
        0.5,
        0.75,
        0.9,
        0.99,
        1.0 - 1e-6,
    ]
    for a in [Float64(0.5), Float64(1.0), Float64(2.0), Float64(5.0)]:
        for b in [Float64(0.5), Float64(1.0), Float64(3.0), Float64(8.0)]:
            for y in bi_inv_ys:
                var r_inv = Float64(py=builtins.float(sp.betaincinv(a, b, y)))
                st_binv.record(betaincinv(a, b, y), r_inv)
    _check_and_print(st_bincc, 0, 1e-11, 1e-12, py_fmt, failures)
    _check_and_print(st_binv, 0, 1e-11, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 14. Combinatorics & Gamma helpers
    # ------------------------------------------------------------------
    var st_gsgn = AccuracyStats("special.gammasgn")
    for x in gamma_grid:
        var g_ref = mp.gamma(mp.mpf(x))
        var s_ref = Float64(1.0) if g_ref > 0 else Float64(-1.0)
        st_gsgn.record(gammasgn(x), s_ref)
    _check_and_print(st_gsgn, 0, 0.0, 1e-15, py_fmt, failures)

    var st_fact = AccuracyStats("special.factorial")
    for x in [
        Float64(-0.5),
        Float64(0.0),
        Float64(0.5),
        Float64(1.0),
        Float64(5.0),
        Float64(10.0),
        Float64(20.0),
        Float64(100.0),
    ]:
        var r = Float64(py=builtins.float(mp.gamma(mp.mpf(x) + 1)))
        st_fact.record(factorial(x), r)
    _check_and_print(st_fact, 0, 1e-12, 0.0, py_fmt, failures)

    var st_comb = AccuracyStats("special.comb")
    var st_perm = AccuracyStats("special.perm")
    for n in [Float64(5.0), Float64(10.0), Float64(20.0), Float64(5.5)]:
        for k in [Float64(0.0), Float64(1.0), Float64(2.5), Float64(5.0)]:
            var rc = Float64(
                py=builtins.float(mp.binomial(mp.mpf(n), mp.mpf(k)))
            )
            var rp = Float64(
                py=builtins.float(
                    mp.gamma(mp.mpf(n) + 1)
                    / mp.gamma(mp.mpf(n) - mp.mpf(k) + 1)
                )
            )
            st_comb.record(comb(n, k), rc)
            st_perm.record(perm(n, k), rp)
    _check_and_print(st_comb, 0, 1e-12, 0.0, py_fmt, failures)
    _check_and_print(st_perm, 0, 1e-12, 0.0, py_fmt, failures)

    var st_poch = AccuracyStats("special.poch")
    for z in [
        Float64(-3.5),
        Float64(-0.5),
        Float64(0.5),
        Float64(2.0),
        Float64(5.0),
    ]:
        for m in [
            Float64(-1.25),
            Float64(0.0),
            Float64(1.0),
            Float64(2.25),
            Float64(4.0),
        ]:
            var r = Float64(py=builtins.float(mp.rf(mp.mpf(z), mp.mpf(m))))
            st_poch.record(poch(z, m), r)
    _check_and_print(st_poch, 0, 1e-11, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 15. Information theory & ML primitives
    # ------------------------------------------------------------------
    var st_xlogy = AccuracyStats("special.xlogy")
    var st_xlog1py = AccuracyStats("special.xlog1py")
    var st_entr = AccuracyStats("special.entr")
    var st_rel_entr = AccuracyStats("special.rel_entr")
    var st_kl_div = AccuracyStats("special.kl_div")
    for x in [
        Float64(0.0),
        Float64(1e-6),
        Float64(0.25),
        Float64(1.0),
        Float64(5.0),
    ]:
        var r_e = Float64(0.0) if x == 0.0 else Float64(
            py=builtins.float(-mp.mpf(x) * mp.log(mp.mpf(x)))
        )
        st_entr.record(entr(x), r_e)
        for y in [Float64(1e-8), Float64(0.1), Float64(1.0), Float64(10.0)]:
            var r_xy = Float64(0.0) if x == 0.0 else Float64(
                py=builtins.float(mp.mpf(x) * mp.log(mp.mpf(y)))
            )
            var r_x1y = Float64(0.0) if x == 0.0 else Float64(
                py=builtins.float(mp.mpf(x) * mp.log1p(mp.mpf(y)))
            )
            var r_re = Float64(0.0) if x == 0.0 else Float64(
                py=builtins.float(mp.mpf(x) * mp.log(mp.mpf(x) / mp.mpf(y)))
            )
            var r_kl = y if x == 0.0 else Float64(
                py=builtins.float(
                    mp.mpf(x) * mp.log(mp.mpf(x) / mp.mpf(y))
                    - mp.mpf(x)
                    + mp.mpf(y)
                )
            )
            st_xlogy.record(xlogy(x, y), r_xy)
            st_xlog1py.record(xlog1py(x, y), r_x1y)
            st_rel_entr.record(rel_entr(x, y), r_re)
            st_kl_div.record(kl_div(x, y), r_kl)
    _check_and_print(st_xlogy, 0, 1e-13, 0.0, py_fmt, failures)
    _check_and_print(st_xlog1py, 0, 1e-13, 0.0, py_fmt, failures)
    _check_and_print(st_entr, 0, 1e-13, 0.0, py_fmt, failures)
    _check_and_print(st_rel_entr, 0, 1e-13, 0.0, py_fmt, failures)
    _check_and_print(st_kl_div, 0, 1e-13, 0.0, py_fmt, failures)

    var st_expit = AccuracyStats("special.expit")
    var st_log_expit = AccuracyStats("special.log_expit")
    for x in [
        Float64(-500.0),
        Float64(-50.0),
        Float64(-10.0),
        Float64(-1.0),
        Float64(0.0),
        Float64(1.0),
        Float64(10.0),
        Float64(50.0),
        Float64(500.0),
    ]:
        var mx = mp.mpf(x)
        var r_ep = Float64(py=builtins.float(1 / (1 + mp.exp(-mx))))
        var r_le = Float64(py=builtins.float(-mp.log1p(mp.exp(-mx))))
        st_expit.record(expit(x), r_ep)
        st_log_expit.record(log_expit(x), r_le)
    _check_and_print(st_expit, 0, 1e-13, 0.0, py_fmt, failures)
    _check_and_print(st_log_expit, 0, 1e-13, 0.0, py_fmt, failures)

    var st_logit = AccuracyStats("special.logit")
    for p in [
        Float64(1e-12),
        Float64(1e-6),
        Float64(0.1),
        Float64(0.5),
        Float64(0.9),
        Float64(1.0 - 1e-6),
        Float64(1.0 - 1e-12),
    ]:
        var mp_p = mp.mpf(p)
        var r = Float64(py=builtins.float(mp.log(mp_p / (1 - mp_p))))
        st_logit.record(logit(p), r)
    _check_and_print(st_logit, 0, 1e-13, 0.0, py_fmt, failures)

    var st_lse = AccuracyStats("special.logsumexp")
    var lse_arr = nm.array[DType.float64]("[-1000.0, -999.0, -998.0]")
    var lse_ref = Float64(
        py=builtins.float(mp.log(mp.exp(-1000) + mp.exp(-999) + mp.exp(-998)))
    )
    st_lse.record(logsumexp(lse_arr), lse_ref)
    var lse_arr2 = nm.array[DType.float64]("[1000.0, 1001.0, 1002.0]")
    var lse_ref2 = Float64(
        py=builtins.float(mp.log(mp.exp(1000) + mp.exp(1001) + mp.exp(1002)))
    )
    st_lse.record(logsumexp(lse_arr2), lse_ref2)
    _check_and_print(st_lse, 0, 1e-13, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 16. Exponentially scaled modified Bessel (I0e, I1e, K0e, K1e)
    # ------------------------------------------------------------------
    var st_i0e = AccuracyStats("special.bessel_i0e")
    var st_i1e = AccuracyStats("special.bessel_i1e")
    var scaled_i_grid: List[Float64] = [
        -1000.0,
        -50.0,
        -15.5,
        -14.5,
        -5.0,
        -1.0,
        0.0,
        1.0,
        5.0,
        14.5,
        15.0,
        15.5,
        50.0,
        1000.0,
    ]
    for x in scaled_i_grid:
        var mx = mp.mpf(x)
        var scale = mp.exp(-mp.fabs(mx))
        st_i0e.record(
            bessel_i0e(x), Float64(py=builtins.float(scale * mp.besseli(0, mx)))
        )
        st_i1e.record(
            bessel_i1e(x), Float64(py=builtins.float(scale * mp.besseli(1, mx)))
        )
    _check_and_print(st_i0e, 0, 5e-9, 0.0, py_fmt, failures)
    _check_and_print(st_i1e, 0, 5e-9, 0.0, py_fmt, failures)

    var st_k0e = AccuracyStats("special.bessel_k0e")
    var st_k1e = AccuracyStats("special.bessel_k1e")
    var scaled_k_grid: List[Float64] = [
        0.05,
        0.5,
        2.0,
        7.5,
        8.0,
        8.5,
        15.0,
        50.0,
        1000.0,
    ]
    for x in scaled_k_grid:
        var mx = mp.mpf(x)
        var scale = mp.exp(mx)
        st_k0e.record(
            bessel_k0e(x), Float64(py=builtins.float(scale * mp.besselk(0, mx)))
        )
        st_k1e.record(
            bessel_k1e(x), Float64(py=builtins.float(scale * mp.besselk(1, mx)))
        )
    _check_and_print(st_k0e, 0, 5e-7, 0.0, py_fmt, failures)
    _check_and_print(st_k1e, 0, 5e-7, 0.0, py_fmt, failures)

    # ------------------------------------------------------------------
    # 17. Spherical Bessel functions j_n(x) and y_n(x)
    # ------------------------------------------------------------------
    var st_sjn = AccuracyStats("special.spherical_jn")
    var st_syn = AccuracyStats("special.spherical_yn")
    var sph_j_grid: List[Float64] = [
        -10.0,
        -1.5,
        -0.01,
        0.0,
        1e-5,
        0.02,
        0.5,
        1.5,
        3.141592653589793,
        5.0,
        15.0,
    ]
    for n in [0, 1, 2, 5, 10]:
        for x in sph_j_grid:
            var rj = Float64(py=builtins.float(sp.spherical_jn(n, x)))
            st_sjn.record(spherical_jn(n, x), rj)
    var sph_y_grid: List[Float64] = [
        0.2,
        0.5,
        1.5,
        3.141592653589793,
        5.0,
        15.0,
    ]
    for n in [0, 1, 2, 5]:
        for x in sph_y_grid:
            var ry = Float64(py=builtins.float(sp.spherical_yn(n, x)))
            st_syn.record(spherical_yn(n, x), ry)
    _check_and_print(st_sjn, 0, 0.0, 1e-12, py_fmt, failures)
    _check_and_print(st_syn, 0, 1e-11, 0.0, py_fmt, failures)

    print("=" * 114)
    if len(failures) > 0:
        print("ACCURACY HARNESS FAILED:")
        for msg in failures:
            print("  -", msg)
        raise Error(
            "Accuracy harness failed for "
            + String(len(failures))
            + " function(s)"
        )
    print("ALL ACCURACY CHECKS PASSED.")
