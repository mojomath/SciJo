# ===----------------------------------------------------------------------=== #
# SciJo: Faddeeva function and Dawson's integral for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Faddeeva Function and Dawson's Integral (`scijo.special.faddeeva`)
=====================================================================
The Faddeeva (scaled complementary error) function
`w(z) = exp(-z^2) * erfc(-i*z)` on the complex plane and Dawson's integral
`F(x) = exp(-x^2) * int_0^x exp(t^2) dt = (sqrt(pi)/2) * Im(w(x))` on the
real line.

Both functions use the `N = 40` rational expansion of Weideman (1994),
Eqs. (38a)-(38b), in the Cayley-transformed variable `Z = (L + i*z)/(L - i*z)`
with `L = sqrt(N / sqrt(2))`. In the upper half-plane `Im(z) >= 0`, this
single Horner evaluation achieves full `Float64` precision (`< 1e-15` relative
error) without region splitting; the lower half-plane uses the exact
reflection identity `w(z) = 2*exp(-z^2) - w(-z)`.

`dawsn` evaluates the same rational expansion purely in real `[T: Numeric]`
arithmetic on the real axis (with the asymptotic form `1/(2x) + 1/(4x^3)`
for `|x| >= 1e4` to avoid squaring overflow), so it is branchless,
SIMD-wide, GPU-safe, and `Dual`-differentiable (`F'(x) = 1 - 2*x*F(x)`).

References
----------
- Weideman, J. A. C. (1994). "Computation of the Complex Error Function."
  *SIAM Journal on Numerical Analysis*, 31(5), 1497-1518, Eqs. (38a)-(38b).
- DLMF (https://dlmf.nist.gov/), 7.2.3 (Faddeeva function), 7.2.5 (Dawson's
  integral), 7.4.3 (reflection), 7.12.1 (asymptotic expansion).
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import (
    Complex,
    Numeric,
    mask_ge,
    select,
)

# ===----------------------------------------------------------------------=== #
# Precomputed Weideman (1994) N = 40 constants (Eqs. 38a-38b).
# Computed at 50-digit precision via the exact DFT of (L^2 + t^2) * exp(-t^2)
# on t_k = L * tan(k * pi / (4*N)), k = -(2N-1)..(2N-1), L = sqrt(N / sqrt(2)).
# ===----------------------------------------------------------------------=== #
comptime _WEIDEMAN_L: Float64 = 5.3182958969449885  # sqrt(40 / sqrt(2))
comptime _WEIDEMAN_L2: Float64 = 28.284271247461902  # 40 / sqrt(2)
comptime _WEIDEMAN_2L: Float64 = 10.636591793889977  # 2 * L
comptime _INV_SQRT_PI: Float64 = 0.56418958354775628695  # 1 / sqrt(pi)
comptime _SQRT_PI_OVER_2: Float64 = 0.88622692545275801365  # sqrt(pi) / 2
comptime _DAWSN_ASYM_THRESHOLD: Float64 = 1.0e4

comptime _W0: Float64 = 2.8996245093897053
comptime _W1: Float64 = 2.61605415276186
comptime _W2: Float64 = 2.201513794878312
comptime _W3: Float64 = 1.7253830848179779
comptime _W4: Float64 = 1.2563815675765133
comptime _W5: Float64 = 0.8472174576593818
comptime _W6: Float64 = 0.5266528988277086
comptime _W7: Float64 = 0.29989437996150065
comptime _W8: Float64 = 0.15504263802479495
comptime _W9: Float64 = 0.07182361779074337
comptime _W10: Float64 = 0.029202916471241867
comptime _W11: Float64 = 0.010048186242783424
comptime _W12: Float64 = 0.0027054056330737914
comptime _W13: Float64 = 0.0004398070159869668
comptime _W14: Float64 = -3.939363145489569e-05
comptime _W15: Float64 = -5.591309264248318e-05
comptime _W16: Float64 = -1.8007447144750956e-05
comptime _W17: Float64 = -1.0660138984947143e-06
comptime _W18: Float64 = 1.483566113220078e-06
comptime _W19: Float64 = 5.912136951899494e-07
comptime _W20: Float64 = 1.4198642399935674e-08
comptime _W21: Float64 = -6.35177348504429e-08
comptime _W22: Float64 = -1.8315616783040462e-08
comptime _W23: Float64 = 3.2497465180436973e-09
comptime _W24: Float64 = 3.0177805400090707e-09
comptime _W25: Float64 = 2.1086006347066517e-10
comptime _W26: Float64 = -3.5632339865976533e-10
comptime _W27: Float64 = -9.055124450928292e-11
comptime _W28: Float64 = 3.47272670930455e-11
comptime _W29: Float64 = 1.7714495214011192e-11
comptime _W30: Float64 = -2.7276023158200452e-12
comptime _W31: Float64 = -2.907688342182867e-12
comptime _W32: Float64 = 1.2031458219387989e-13
comptime _W33: Float64 = 4.5329666782606727e-13
comptime _W34: Float64 = 1.37256205867155e-14
comptime _W35: Float64 = -7.074086260286855e-14
comptime _W36: Float64 = -5.409310282882142e-15
comptime _W37: Float64 = 1.1357687198999241e-14
comptime _W38: Float64 = 1.128073562364402e-15
comptime _W39: Float64 = -1.899694947394927e-15


def _weideman_poly_complex[
    dtype: DType
](z: Complex[dtype]) -> Complex[dtype] where dtype.is_floating_point():
    """Horner evaluation of the 40-term Weideman polynomial `sum_{n=0}^{39} a_n Z^n`.
    """
    var zero = Scalar[dtype](0.0)
    var p = Complex[dtype](Scalar[dtype](_W39), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W38), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W37), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W36), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W35), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W34), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W33), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W32), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W31), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W30), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W29), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W28), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W27), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W26), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W25), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W24), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W23), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W22), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W21), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W20), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W19), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W18), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W17), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W16), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W15), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W14), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W13), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W12), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W11), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W10), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W9), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W8), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W7), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W6), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W5), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W4), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W3), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W2), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W1), zero)
    p = p * z + Complex[dtype](Scalar[dtype](_W0), zero)
    return p


@inline(.always)
def _horner_step_real[
    coeff: Float64, T: Numeric
](p_re: T, p_im: T, z_re: T, z_im: T) -> Tuple[T, T]:
    """One complex Horner step `(p_re + i*p_im) * (z_re + i*z_im) + coeff`."""
    var next_re = p_re * z_re - p_im * z_im + T.constant(coeff)
    var next_im = p_re * z_im + p_im * z_re
    return (next_re^, next_im^)


def _weideman_poly_real[T: Numeric](z_re: T, z_im: T) -> Tuple[T, T]:
    """Horner evaluation of the 40-term Weideman polynomial in real `[T: Numeric]`
    arithmetic, returning `(Re(p), Im(p))`.
    """
    var p_re = T.constant(_W39)
    var p_im = T.constant(0.0)
    p_re, p_im = _horner_step_real[_W38](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W37](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W36](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W35](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W34](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W33](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W32](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W31](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W30](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W29](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W28](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W27](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W26](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W25](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W24](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W23](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W22](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W21](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W20](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W19](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W18](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W17](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W16](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W15](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W14](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W13](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W12](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W11](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W10](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W9](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W8](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W7](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W6](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W5](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W4](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W3](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W2](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W1](p_re, p_im, z_re, z_im)
    p_re, p_im = _horner_step_real[_W0](p_re, p_im, z_re, z_im)
    return (p_re^, p_im^)


def wofz[
    dtype: DType
](z: Complex[dtype]) -> Complex[dtype] where dtype.is_floating_point():
    """The Faddeeva function, `w(z) = exp(-z^2) * erfc(-i*z)`.

    Evaluated via Weideman's (1994) `N = 40` rational expansion in the upper
    half-plane `Im(z) >= 0` and reflected via `w(z) = 2*exp(-z^2) - w(-z)` for
    `Im(z) < 0`.

    Parameters:
        dtype: A floating-point `DType` (`DType.float64`, `DType.float32`).

    Args:
        z: Complex argument at which to evaluate `w(z)`.

    Returns:
        `w(z) = exp(-z^2) * erfc(-i*z)`.

    Examples:
        ```mojo
        from scijo.types import Complex
        from scijo.special import wofz

        var w = wofz(Complex[DType.float64](1.0, 1.0))
        ```
    """
    var zero = Scalar[dtype](0.0)
    var two = Complex[dtype](Scalar[dtype](2.0), zero)
    var inv_sqrt_pi = Complex[dtype](Scalar[dtype](_INV_SQRT_PI), zero)
    var l_val = Scalar[dtype](_WEIDEMAN_L)

    # Fold lower half-plane into Im(z_uhp) >= 0 via z_uhp = -z when Im(z) < 0.
    var is_lower = z.im.lt(zero)
    var z_uhp = Complex[dtype](
        is_lower.select(-z.re, z.re),
        is_lower.select(-z.im, z.im),
    )

    # Cayley transform: Z = (L + i*z_uhp) / (L - i*z_uhp).
    # Since i*(x + i*y) = -y + i*x:
    #   L + i*z_uhp = (L - y) + i*x
    #   L - i*z_uhp = (L + y) - i*x
    var numer = Complex[dtype](l_val - z_uhp.im, z_uhp.re)
    var denom = Complex[dtype](l_val + z_uhp.im, -z_uhp.re)
    var cayley = numer / denom

    var poly = _weideman_poly_complex(cayley)
    var w_uhp = (two * poly) / (denom * denom) + inv_sqrt_pi / denom

    # Guard exp(-z^2) so upper-half-plane inputs never overflow the reflection term.
    var z_refl = Complex[dtype](
        is_lower.select(z.re, zero),
        is_lower.select(z.im, zero),
    )
    var w_lower = two * (-(z_refl * z_refl)).exp() - w_uhp

    return Complex[dtype](
        is_lower.select(w_lower.re, w_uhp.re),
        is_lower.select(w_lower.im, w_uhp.im),
    )


def dawsn[T: Numeric](x: T) -> T:
    """Dawson's integral, `F(x) = exp(-x^2) * integral_0^x exp(t^2) dt`.

    Equivalently `F(x) = (sqrt(pi)/2) * Im(w(x))`. Uses the real-axis form of
    Weideman's (1994) `N = 40` rational expansion for `|x| < 1e4` and the
    two-term asymptotic expansion `1/(2x) + 1/(4x^3)` (DLMF 7.12.1) for
    `|x| >= 1e4` to avoid intermediate squaring overflow.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate Dawson's integral.

    Returns:
        `F(x)`, an odd function satisfying `F'(x) = 1 - 2*x*F(x)`.

    Examples:
        ```mojo
        from scijo.special import dawsn

        var y = dawsn(Float64(1.0))  # 0.5380795069127684...
        ```
    """
    var one = T.one()
    var two = T.constant(2.0)
    var ax = x.abs()

    # Branchless mask selecting the asymptotic branch for |x| >= 1e4.
    var is_large = mask_ge(ax, T.constant(_DAWSN_ASYM_THRESHOLD))
    var x_main = select(is_large, one, x)
    var x_asym = select(is_large, x, one)

    # On the real axis z = x:
    #   denom = L - i*x,  |denom|^2 = L^2 + x^2
    #   Z = (L + i*x)/(L - i*x) = ((L^2 - x^2) + i*(2*L*x)) / (L^2 + x^2)
    var l2 = T.constant(_WEIDEMAN_L2)
    var x2 = x_main * x_main
    var denom_sq = l2 + x2
    var inv_denom_sq = one / denom_sq
    var z_re = (l2 - x2) * inv_denom_sq
    var z_im = (T.constant(_WEIDEMAN_2L) * x_main) * inv_denom_sq

    var p_re: T
    var p_im: T
    p_re, p_im = _weideman_poly_real(z_re, z_im)

    # 1 / denom^2 = (z_re + i*z_im) / denom_sq,  Im(1 / denom) = x / denom_sq.
    var im_w = (
        two * (p_re * z_im + p_im * z_re) + T.constant(_INV_SQRT_PI) * x_main
    ) * inv_denom_sq
    var main_val = T.constant(_SQRT_PI_OVER_2) * im_w

    # Asymptotic expansion for |x| >= 1e4 (DLMF 7.12.1): 1/(2x) * (1 + 1/(2x^2)).
    var inv_x = one / x_asym
    var asym_val = (
        T.constant(0.5) * inv_x * (one + T.constant(0.5) * inv_x * inv_x)
    )

    return select(is_large, asym_val, main_val)
