# ===----------------------------------------------------------------------=== #
# SciJo: Signal module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Filter Design (`scijo.signal.design`)
========================================
`butter`, Butterworth digital filter design via an analog lowpass
prototype, an analog frequency transform, and the bilinear transform.

Scoped simplification, noted explicitly rather than left as an oversight:
only `btype in {"low", "high"}` - bandpass/bandstop need a pair of cutoffs
and a different (order-doubling) frequency transform, deferred along with
other filter families (`cheby1`/`cheby2`/`ellip`) and FIR design
(`firwin`).
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import cos, pi, sin, tan

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.complex import ComplexSIMD
from numojo.core.dtype import ComplexDType
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.signal.utility import FilterCoeffs

# ===----------------------------------------------------------------------=== #
# Analog prototype and frequency transforms
# ===----------------------------------------------------------------------=== #


def _buttap[
    cdtype: ComplexDType
](N: Int) -> List[ComplexSIMD[cdtype]] where cdtype.dtype.is_floating_point():
    """Computes the poles of the `N`-th order analog Butterworth lowpass
    prototype (unity cutoff, unity gain, no zeros).

    `p_k = -exp(i * pi * (2k - N + 1) / (2N))` for `k = 0 .. N-1`, i.e.
    `N` points equally spaced on the left half of the unit circle.
    """
    var poles = List[ComplexSIMD[cdtype]](capacity=N)
    for k in range(N):
        var m = -N + 1 + 2 * k
        var theta: Scalar[cdtype.dtype] = (
            pi * Scalar[cdtype.dtype](m) / Scalar[cdtype.dtype](2 * N)
        )
        poles.append(ComplexSIMD[cdtype](-cos(theta), -sin(theta)))
    return poles^


def _lp2lp[
    dtype: DType, cdtype: ComplexDType
](
    var poles: List[ComplexSIMD[cdtype]], k: Scalar[dtype], wo: Scalar[dtype]
) -> Tuple[List[ComplexSIMD[cdtype]], Scalar[dtype]]:
    """Transforms an analog lowpass prototype (cutoff 1) to cutoff `wo`."""
    var N = len(poles)
    var wo_c = wo.cast[cdtype.dtype]()
    for i in range(N):
        poles[i] = poles[i] * wo_c
    var k_new = k * wo**N
    return poles^, k_new


def _lp2hp[
    dtype: DType, cdtype: ComplexDType
](
    var poles: List[ComplexSIMD[cdtype]], k: Scalar[dtype], wo: Scalar[dtype]
) -> Tuple[
    List[ComplexSIMD[cdtype]],
    List[ComplexSIMD[cdtype]],
    Scalar[dtype],
]:
    """Transforms an analog lowpass prototype (cutoff 1) to a highpass
    filter with cutoff `wo`.

    Every pole `p` maps to `wo / p`; `N` zeros appear at the origin
    (the prototype's zeros, all at infinity, map to the origin).
    """
    var N = len(poles)
    var wo_c = wo.cast[cdtype.dtype]()
    var zeros = List[ComplexSIMD[cdtype]](capacity=N)
    var prod = ComplexSIMD[cdtype](1, 0)
    for i in range(N):
        prod = prod * (-poles[i])
        poles[i] = wo_c / poles[i]
        zeros.append(ComplexSIMD[cdtype](0, 0))
    var k_new = k / prod.re.cast[dtype]()
    return zeros^, poles^, k_new


def _bilinear[
    dtype: DType, cdtype: ComplexDType
](
    var zeros: List[ComplexSIMD[cdtype]],
    var poles: List[ComplexSIMD[cdtype]],
    k: Scalar[dtype],
    fs: Scalar[dtype],
) -> Tuple[List[ComplexSIMD[cdtype]], List[ComplexSIMD[cdtype]], Scalar[dtype]]:
    """Transforms analog zeros/poles/gain to the digital z-plane via the
    bilinear transform `z = (2*fs + s) / (2*fs - s)`.

    Zeros at infinity (the degree gap between poles and zeros) map to
    `z = -1`.
    """
    var fs2c = Scalar[cdtype.dtype](2 * fs)
    var n_degree = len(poles) - len(zeros)

    var num_prod = ComplexSIMD[cdtype](1, 0)
    for z in zeros:
        num_prod = num_prod * (ComplexSIMD[cdtype](fs2c, 0) - z)
    var den_prod = ComplexSIMD[cdtype](1, 0)
    for p in poles:
        den_prod = den_prod * (ComplexSIMD[cdtype](fs2c, 0) - p)

    var zeros_z = List[ComplexSIMD[cdtype]](capacity=len(zeros) + n_degree)
    for z in zeros:
        zeros_z.append(
            (ComplexSIMD[cdtype](fs2c, 0) + z)
            / (ComplexSIMD[cdtype](fs2c, 0) - z)
        )
    for _ in range(n_degree):
        zeros_z.append(ComplexSIMD[cdtype](-1, 0))

    var poles_z = List[ComplexSIMD[cdtype]](capacity=len(poles))
    for p in poles:
        poles_z.append(
            (ComplexSIMD[cdtype](fs2c, 0) + p)
            / (ComplexSIMD[cdtype](fs2c, 0) - p)
        )

    var k_z = k * (num_prod / den_prod).re.cast[dtype]()
    return zeros_z^, poles_z^, k_z


# ===----------------------------------------------------------------------=== #
# Zeros/poles/gain -> transfer-function coefficients
# ===----------------------------------------------------------------------=== #


def _poly_from_roots[
    cdtype: ComplexDType
](roots: List[ComplexSIMD[cdtype]]) -> List[ComplexSIMD[cdtype]]:
    """Expands `prod_i (x - roots[i])` into its coefficients, highest
    degree first (the `numpy.poly` convention)."""
    var coeffs = List[ComplexSIMD[cdtype]]()
    coeffs.append(ComplexSIMD[cdtype](1, 0))
    for r in roots:
        var new_coeffs = List[ComplexSIMD[cdtype]](capacity=len(coeffs) + 1)
        new_coeffs.append(coeffs[0])
        for i in range(1, len(coeffs)):
            new_coeffs.append(coeffs[i] - r * coeffs[i - 1])
        new_coeffs.append(
            ComplexSIMD[cdtype](0, 0) - r * coeffs[len(coeffs) - 1]
        )
        coeffs = new_coeffs^
    return coeffs^


def _zpk_to_tf_real[
    dtype: DType, cdtype: ComplexDType
](
    zeros: List[ComplexSIMD[cdtype]],
    poles: List[ComplexSIMD[cdtype]],
    k: Scalar[dtype],
) raises -> Tuple[NDArray[dtype], NDArray[dtype]]:
    """Expands zeros/poles/gain into real-valued `(b, a)` transfer-function
    coefficients.

    Poles and zeros come in conjugate pairs by construction, so the
    expanded polynomials are real; this is checked (not silently assumed)
    before truncating the imaginary part.
    """
    var tol = Scalar[dtype](1e-9)
    var b_complex = _poly_from_roots(zeros)
    var a_complex = _poly_from_roots(poles)
    var k_c = k.cast[cdtype.dtype]()

    var b = NDArray[dtype](Shape(len(b_complex)))
    for i in range(len(b_complex)):
        var c = b_complex[i] * k_c
        if Scalar[dtype](abs(c.im.cast[dtype]())) > tol * max(
            Scalar[dtype](1), Scalar[dtype](abs(c.re.cast[dtype]()))
        ):
            raise ScijoError.numerical(
                (
                    "internal error - non-negligible imaginary part in"
                    " numerator coefficients"
                ),
                "butter",
            )
        b.store(i, val=c.re.cast[dtype]())

    var a = NDArray[dtype](Shape(len(a_complex)))
    for i in range(len(a_complex)):
        var c = a_complex[i]
        if Scalar[dtype](abs(c.im.cast[dtype]())) > tol * max(
            Scalar[dtype](1), Scalar[dtype](abs(c.re.cast[dtype]()))
        ):
            raise ScijoError.numerical(
                (
                    "internal error - non-negligible imaginary part in"
                    " denominator coefficients"
                ),
                "butter",
            )
        a.store(i, val=c.re.cast[dtype]())

    return b^, a^


# ===----------------------------------------------------------------------=== #
# butter
# ===----------------------------------------------------------------------=== #


def butter[
    dtype: DType,
    *,
    cdtype: ComplexDType = ComplexDType(mlir_value=dtype._mlir_value),
](N: Int, Wn: Scalar[dtype], btype: String = "low") raises -> FilterCoeffs[
    dtype
] where (dtype.is_floating_point() and cdtype.dtype.is_floating_point()):
    """Designs an `N`-th order digital Butterworth filter.

    Example: coeffs = butter(4, 0.3, btype="low")

    Builds the analog Butterworth lowpass prototype's poles, transforms
    them to the requested cutoff and band type (lowpass/highpass only),
    then applies the bilinear transform to get digital poles/zeros, and
    expands those into transfer-function coefficients.

    Parameters:
        dtype: The floating-point data type.
        cdtype: The complex data type used internally. Defaults to the
            `ComplexDType` matching `dtype`.

    Args:
        N: Filter order, `N >= 1`.
        Wn: Critical frequency, as a fraction of the Nyquist frequency,
            `0 < Wn < 1`.
        btype: One of `"low"` (default) or `"high"`. Bandpass/bandstop are
            not implemented.

    Returns:
        The `(b, a)` transfer-function coefficients, as a `FilterCoeffs`.

    Raises:
        ScijoError: If `N < 1`.
        ScijoError: If `Wn` is not in `(0, 1)`.
        ScijoError: If `btype` is not `"low"` or `"high"`.

    Examples:
        ```mojo
        from scijo.signal import butter
        from scijo.prelude import *

        var coeffs = butter(4, 0.3, btype="low")
        ```
    """
    if N < 1:
        raise ScijoError.invalid_argument("N must be >= 1", "butter")
    if not (Wn > 0 and Wn < 1):
        raise ScijoError.domain("Wn must be in (0, 1)", "butter")
    if btype != "low" and btype != "high":
        raise ScijoError.invalid_argument(
            "btype must be 'low' or 'high' (bandpass/bandstop are not"
            " implemented), got '"
            + btype
            + "'",
            "butter",
        )

    var poles = _buttap[cdtype](N)
    var k: Scalar[dtype] = 1.0
    var fs: Scalar[dtype] = 2.0
    var warped = Scalar[dtype](4.0) * tan(pi * Wn / Scalar[dtype](2.0))

    var zeros_a: List[ComplexSIMD[cdtype]]
    var poles_a: List[ComplexSIMD[cdtype]]
    var k_a: Scalar[dtype]
    if btype == "low":
        var lp_result = _lp2lp(poles^, k, warped)
        poles_a = lp_result[0].copy()
        k_a = lp_result[1]
        zeros_a = List[ComplexSIMD[cdtype]]()
    else:
        var hp_result = _lp2hp(poles^, k, warped)
        zeros_a = hp_result[0].copy()
        poles_a = hp_result[1].copy()
        k_a = hp_result[2]

    var bil_result = _bilinear(zeros_a^, poles_a^, k_a, fs)
    var zeros_z = bil_result[0].copy()
    var poles_z = bil_result[1].copy()
    var k_z = bil_result[2]

    var tf_result = _zpk_to_tf_real(zeros_z, poles_z, k_z)
    var b = tf_result[0].copy()
    var a = tf_result[1].copy()

    return FilterCoeffs[dtype](b^, a^)
