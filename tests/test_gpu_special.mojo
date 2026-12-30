# ===----------------------------------------------------------------------=== #
# SciJo: GPU test suite for scijo.special (Float32 and Dual[Float32])
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #

# ===----------------------------------------------------------------------=== #
# Stdlib & GPU
# ===----------------------------------------------------------------------=== #
from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import has_accelerator
from std.testing import assert_almost_equal, TestSuite

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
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
    lngamma,
    log_expit,
    log_ndtr,
    logit,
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
    xlog1py,
    xlogy,
    zeta,
    zetac,
)
from scijo.types import Dual, Numeric

comptime N = 32
comptime BLOCK = 32
comptime layout_1d = row_major[N]()


# ===----------------------------------------------------------------------=== #
# Group 1: Gamma, lngamma, erf, erfc, digamma, polygamma, beta,
#          gamma_inc, gamma_incc, beta_inc
# ===----------------------------------------------------------------------=== #


def _special_group1[T: Numeric](x: T) -> T:
    """Combines gamma/erf/psi/beta/incomplete functions across regimes."""
    # x is in (0.1, 6.5); map to each function's well-conditioned domain.
    var u = x * T.constant(0.12)  # in (0.012, 0.78) -> inside (0, 1)
    return (
        lngamma(x)
        + erf(x - T.constant(3.0))
        + erfc(x)
        + digamma(x)
        + polygamma(1, x)
        + beta(x, T.constant(2.5))
        + gamma_inc(T.constant(2.0), x)
        + gamma_incc(T.constant(2.0), x)
        + beta_inc(T.constant(2.0), T.constant(3.0), u)
    )


def _special_gamma_refl[T: Numeric](x: T) -> T:
    """Exercises gamma across reflection (x < 0.5) and Lanczos (x >= 0.5)."""
    return gamma(x)


# ===----------------------------------------------------------------------=== #
# Group 2: Bessel J0/J1/Y0/Y1/I0/I1/K0/K1 and Jn/Yn/In/Kn
# ===----------------------------------------------------------------------=== #


def _special_bessel[T: Numeric](x: T) -> T:
    """Exercises all order-0/1 and general-order Bessel functions across
    series and asymptotic regimes (x spans 0.5 to 19.1)."""
    var x_small = x * T.constant(
        0.25
    )  # spans 0.125 to 4.775 (avoid I overflow)
    return (
        bessel_j0(x)
        + bessel_j1(x)
        + bessel_y0(x)
        + bessel_y1(x)
        + bessel_i0(x_small)
        + bessel_i1(x_small)
        + bessel_k0(x)
        + bessel_k1(x)
        + bessel_jn(3, x)
        + bessel_yn(3, x)
        + bessel_in(3, x_small)
        + bessel_kn(3, x)
    )


# ===----------------------------------------------------------------------=== #
# Group 3: Airy Ai/Bi and Legendre
# ===----------------------------------------------------------------------=== #


def _special_airy_legendre[T: Numeric](x: T) -> T:
    """Exercises Airy across oscillatory (< -9), series (-9..6), and
    exponential (>= 6) regimes plus Legendre P_4."""
    var x_bi = x * T.constant(0.5)  # keeps Bi finite in f32
    var x_leg = x * T.constant(0.05)  # in [-0.7, 0.5]
    return airy_ai(x) + airy_bi(x_bi) + legendre(4, x_leg)


# ===----------------------------------------------------------------------=== #
# Group 4: Error/Normal inverses, incomplete gamma/beta inverses, combinatorics,
#          information theory / ML primitives, scaled & spherical Bessel
# ===----------------------------------------------------------------------=== #


def _special_pr_a_prob_info[T: Numeric](x: T) -> T:
    """Exercises erfinv, erfcinv, ndtr, log_ndtr, ndtri, gammaincinv,
    gammainccinv, betaincc, betaincinv, and info/ML primitives on p in (0.05, 0.95).
    """
    var two = T.constant(2.0)
    var three = T.constant(3.0)
    var y = two * x - T.one()  # in (-0.9, 0.9)
    var z = T.constant(10.0) * y  # in (-9.0, 9.0)
    return (
        erfinv(y)
        + erfcinv(x)
        + ndtr(z)
        + log_ndtr(z - T.constant(5.0))
        + ndtri(x)
        + gammaincinv(two, x)
        + gammainccinv(two, x)
        + betaincc(two, three, x)
        + betaincinv(two, three, x)
        + xlogy(x, x + T.one())
        + xlog1py(x, x)
        + entr(x)
        + rel_entr(x, T.constant(0.5))
        + kl_div(x, T.constant(0.5))
        + expit(z)
        + logit(x)
        + log_expit(z)
    )


def _special_pr_a_comb_bessel[T: Numeric](x: T) -> T:
    """Exercises gammasgn, factorial, comb, perm, poch, scaled Bessel
    (I0e, I1e, K0e, K1e), and spherical Bessel (j_n, y_n) on x in (0.5, 19.1).
    """
    var x_small = x * T.constant(0.2)  # in (0.1, 3.82)
    return (
        gammasgn(x_small - T.constant(2.25))
        + factorial(x_small)
        + comb(x_small + T.constant(2.0), T.constant(1.5))
        + perm(x_small + T.constant(2.0), T.constant(1.5))
        + poch(x_small, T.constant(2.0))
        + bessel_i0e(x)
        + bessel_i1e(x)
        + bessel_k0e(x)
        + bessel_k1e(x)
        + spherical_jn(3, x)
        + spherical_yn(3, x)
    )


# ===----------------------------------------------------------------------=== #
# Group 5: PR B Batch 1 (integrals, elliptic, orthogonal, lambertw, zeta,
#          owens_t) and Batch 2 (dawsn, hyp1f1, hyp2f1, struve, modstruve,
#          real-order Bessel)
# ===----------------------------------------------------------------------=== #


def _special_pr_b_integrals[T: Numeric](x: T) -> T:
    """Exercises exp1, expi, expn, sici, shichi, and fresnel on x in [0.2, 3.3].
    """
    var (si, ci) = sici(x * T.constant(2.0))
    var (shi, chi) = shichi(x)
    var (fs, fc) = fresnel(x)
    return exp1(x) + expi(x) + expn(3, x) + si + ci + shi + chi + fs + fc


def _special_pr_b_elliptic[T: Numeric](x: T) -> T:
    """Exercises Carlson and Legendre elliptic integrals on x in [0.2, 3.3]."""
    var one = T.one()
    var two = T.constant(2.0)
    var three = T.constant(3.0)
    var m = x * T.constant(0.25)  # in [0.05, 0.825]
    return (
        elliprf(x, x + one, x + two)
        + elliprd(x, x + one, x + two)
        + elliprc(x, x + one)
        + elliprj(x, x + one, x + two, x + three)
        + ellipk(m)
        + ellipkm1(one - m)
        + ellipe(m)
        + ellipkinc(x, m)
        + ellipeinc(x, m)
    )


def _special_pr_b_orth_lw_zeta_owens[T: Numeric](x: T) -> T:
    """Exercises orthogonal polynomials, lambertw, zeta/zetac, and owens_t."""
    var two = T.constant(2.0)
    var u = x * T.constant(0.25) - T.constant(0.3)
    var z_arg = x + T.constant(1.2)
    return (
        eval_chebyt(4, u)
        + eval_chebyu(4, u)
        + eval_hermite(3, u)
        + eval_hermitenorm(3, u)
        + eval_laguerre(3, x)
        + eval_genlaguerre(3, T.constant(1.5), x)
        + eval_jacobi(3, T.constant(1.5), two, u)
        + eval_gegenbauer(3, T.constant(1.5), u)
        + lambertw(x, 0)
        + lambertw(-x * T.constant(0.1), -1)
        + zeta(z_arg)
        + zeta(z_arg, T.constant(1.5))
        + zetac(z_arg)
        + owens_t(x, x * T.constant(0.5))
    )


def _special_pr_b_dawsn_hypergeom[T: Numeric](x: T) -> T:
    """Exercises dawsn, hyp1f1, and hyp2f1 on x in [0.4, 9.7]."""
    var v = T.constant(1.5)
    var z_2f1 = x * T.constant(0.15) - T.constant(0.6)  # in [-0.54, 0.855]
    return (
        dawsn(x)
        + hyp1f1(v, T.constant(2.5), x * T.constant(0.5))
        + hyp2f1(T.constant(0.5), v, T.constant(2.5), z_2f1)
    )


def _special_pr_b_bessel_v_struve[T: Numeric](x: T) -> T:
    """Exercises struve, modstruve, and real-order Bessel functions."""
    var v = T.constant(1.5)
    var x_big = x * T.constant(2.5)
    return (
        struve(v, x_big)
        + modstruve(v, x)
        + bessel_jv(v, x * T.constant(2.0))
        + bessel_yv(v, x * T.constant(2.0))
        + bessel_iv(v, x)
        + bessel_ive(v, x_big)
        + bessel_kv(v, x)
        + bessel_kve(v, x_big)
    )


# ===----------------------------------------------------------------------=== #
# Generic GPU kernel runners (bound via comptime for enqueue_function)
# ===----------------------------------------------------------------------=== #


def _eval_f32_kernel[
    func: def[T: Numeric](T) thin -> T
](
    inp: ImmTileTensor[
        DType.float32, type_of(layout_1d), ImmUnsafeUntrackedOrigin
    ],
    output: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    size: Int32,
):
    comptime assert inp.flat_rank == 1 and output.flat_rank == 1
    var tid = global_idx.x
    if tid < Int(size):
        var x = rebind[SIMD[DType.float32, 1]](inp[tid])
        var y = func(x)
        output[tid] = rebind[output.ElementType](y)


def _eval_dual_f32_kernel[
    func: def[T: Numeric](T) thin -> T
](
    inp: ImmTileTensor[
        DType.float32, type_of(layout_1d), ImmUnsafeUntrackedOrigin
    ],
    out_val: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    out_der: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    size: Int32,
):
    comptime assert (
        inp.flat_rank == 1 and out_val.flat_rank == 1 and out_der.flat_rank == 1
    )
    var tid = global_idx.x
    if tid < Int(size):
        var x = rebind[SIMD[DType.float32, 1]](inp[tid])
        var d = Dual[SIMD[DType.float32, 1]](x, SIMD[DType.float32, 1](1.0))
        var res = func(d)
        out_val[tid] = rebind[out_val.ElementType](res.value)
        out_der[tid] = rebind[out_der.ElementType](res.deriv)


def _run_and_verify[
    func: def[T: Numeric](T) thin -> T
](
    ctx: DeviceContext,
    inputs: List[Float32],
    atol: Float64,
    rtol: Float64,
    label: String,
) raises:
    var host_in = ctx.enqueue_create_host_buffer[DType.float32](N)
    for i in range(N):
        host_in[i] = inputs[i]

    var dev_in = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_out = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_val = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_der = ctx.enqueue_create_buffer[DType.float32](N)

    ctx.enqueue_copy(dst_buf=dev_in, src_buf=host_in)

    var in_t = TileTensor(dev_in, layout_1d)
    var out_t = TileTensor(dev_out, layout_1d)
    var val_t = TileTensor(dev_val, layout_1d)
    var der_t = TileTensor(dev_der, layout_1d)

    comptime f32_k = _eval_f32_kernel[func]
    comptime dual_k = _eval_dual_f32_kernel[func]

    ctx.enqueue_function[f32_k](
        in_t.as_imm(),
        out_t,
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.enqueue_function[dual_k](
        in_t.as_imm(),
        val_t,
        der_t,
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.synchronize()

    with dev_out.map_to_host() as h_out:
        with dev_val.map_to_host() as h_val:
            with dev_der.map_to_host() as h_der:
                for i in range(N):
                    var x = host_in[i]
                    var expected_val = func(x)
                    var expected_dual = func(
                        Dual[SIMD[DType.float32, 1]](
                            x, SIMD[DType.float32, 1](1.0)
                        )
                    )
                    assert_almost_equal(
                        Float64(h_out[i]),
                        Float64(expected_val),
                        atol=atol,
                        rtol=rtol,
                        msg=label + " GPU f32 mismatch at i=" + String(i),
                    )
                    assert_almost_equal(
                        Float64(h_val[i]),
                        Float64(expected_dual.value),
                        atol=atol,
                        rtol=rtol,
                        msg=label + " GPU Dual val mismatch at i=" + String(i),
                    )
                    assert_almost_equal(
                        Float64(h_der[i]),
                        Float64(expected_dual.deriv),
                        atol=atol,
                        rtol=rtol,
                        msg=label + " GPU Dual der mismatch at i=" + String(i),
                    )


def test_gpu_special_gamma_erf_psi_inc() raises:
    comptime if not has_accelerator():
        print("Skipping GPU special test: no accelerator available.")
        return

    var ctx = DeviceContext()

    var xs1 = List[Float32](capacity=N)
    for i in range(N):
        xs1.append(Float32(0.2) + Float32(i) * Float32(0.2))
    _run_and_verify[_special_group1](ctx, xs1, 1e-4, 1e-4, "group1")

    var xs_gamma = List[Float32](capacity=N)
    for i in range(N):
        # Non-integers spanning reflection (-2.5..0.5) and Lanczos (0.5..6.8)
        xs_gamma.append(Float32(-2.75) + Float32(i) * Float32(0.3))
    _run_and_verify[_special_gamma_refl](ctx, xs_gamma, 1e-4, 1e-4, "gamma")


def test_gpu_special_bessel() raises:
    comptime if not has_accelerator():
        print("Skipping GPU special Bessel test: no accelerator available.")
        return

    var ctx = DeviceContext()

    var xs = List[Float32](capacity=N)
    for i in range(N):
        # Spans 0.5 to 19.1: covers series (<8, <15) and asymptotic (>=8, >=15),
        # plus Miller (<=3) and forward (>3) regimes for order-3.
        xs.append(Float32(0.5) + Float32(i) * Float32(0.6))
    _run_and_verify[_special_bessel](ctx, xs, 1e-3, 1e-4, "bessel")


def test_gpu_special_airy_legendre() raises:
    comptime if not has_accelerator():
        print("Skipping GPU special Airy/Legendre test: no accelerator.")
        return

    var ctx = DeviceContext()

    var xs = List[Float32](capacity=N)
    for i in range(N):
        # Spans -14.0 to +10.8: covers oscillatory (< -9), series (-9..6),
        # and exponential (>= 6) regimes.
        xs.append(Float32(-14.0) + Float32(i) * Float32(0.8))
    # Float32 Airy derivative at x=-14 (oscillatory phase ~34) and x_bi=-7
    # (alternating power series) has ~1e-3 FMA/trig difference between Metal
    # GPU and CPU.
    _run_and_verify[_special_airy_legendre](ctx, xs, 2e-3, 2e-3, "airy_leg")


def test_gpu_special_pr_a() raises:
    comptime if not has_accelerator():
        print("Skipping GPU special PR A test: no accelerator available.")
        return

    var ctx = DeviceContext()

    var ps = List[Float32](capacity=N)
    for i in range(N):
        # Spans 0.05 to 0.918 inside (0, 1)
        ps.append(Float32(0.05) + Float32(i) * Float32(0.028))
    _run_and_verify[_special_pr_a_prob_info](
        ctx, ps, 2e-3, 1e-3, "pr_a_prob_info"
    )

    var xs = List[Float32](capacity=N)
    for i in range(N):
        xs.append(Float32(0.5) + Float32(i) * Float32(0.6))
    _run_and_verify[_special_pr_a_comb_bessel](
        ctx, xs, 2e-3, 1e-3, "pr_a_comb_bessel"
    )


def test_gpu_special_pr_b_batch1() raises:
    comptime if not has_accelerator():
        print("Skipping GPU special PR B batch 1 test: no accelerator.")
        return

    var ctx = DeviceContext()

    var xs = List[Float32](capacity=N)
    for i in range(N):
        # Spans 0.2 to 3.3
        xs.append(Float32(0.2) + Float32(i) * Float32(0.1))
    _run_and_verify[_special_pr_b_integrals](ctx, xs, 5e-3, 2e-3, "pr_b_int")
    _run_and_verify[_special_pr_b_elliptic](ctx, xs, 5e-3, 2e-3, "pr_b_ellip")
    _run_and_verify[_special_pr_b_orth_lw_zeta_owens](
        ctx, xs, 5e-3, 2e-3, "pr_b_orth_lw_zeta_owens"
    )


def test_gpu_special_pr_b_batch2() raises:
    comptime if not has_accelerator():
        print("Skipping GPU special PR B batch 2 test: no accelerator.")
        return

    var ctx = DeviceContext()

    var xs = List[Float32](capacity=N)
    for i in range(N):
        # Spans 0.4 to 9.7
        xs.append(Float32(0.4) + Float32(i) * Float32(0.3))
    _run_and_verify[_special_pr_b_dawsn_hypergeom](
        ctx, xs, 5e-3, 2e-3, "pr_b_dawsn_hyp"
    )
    _run_and_verify[_special_pr_b_bessel_v_struve](
        ctx, xs, 5e-3, 2e-3, "pr_b_bessel_v_struve"
    )


def main() raises:
    var suite = TestSuite()
    suite.test[test_gpu_special_gamma_erf_psi_inc]()
    suite.test[test_gpu_special_bessel]()
    suite.test[test_gpu_special_airy_legendre]()
    suite.test[test_gpu_special_pr_a]()
    suite.test[test_gpu_special_pr_b_batch1]()
    suite.test[test_gpu_special_pr_b_batch2]()
    suite^.run()
