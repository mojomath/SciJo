# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Hessenberg and Real Schur Decompositions (`scijo.linalg.schur`)
===================================================================
Householder reduction to upper Hessenberg form and the real Schur
decomposition via the Francis implicit double-shift QR algorithm
(Golub & Van Loan, *Matrix Computations*; Francis, 1961/1962).

`hessenberg` reduces a real square matrix `A` to `(H, Q)` with
`A == Q @ H @ Q.T`, `Q` orthogonal, and `H` upper Hessenberg.

`schur` computes `(T, Z)` with `A == Z @ T @ Z.T`, `Z` orthogonal, and
`T` quasi-upper-triangular: real eigenvalues appear on 1x1 diagonal
entries, and complex-conjugate pairs appear on standardized 2x2 diagonal
blocks `[[a, b], [c, d]]` with `a == d` and `b * c < 0` (following LAPACK
`dlanv2` standardization). Exceptional shifts are injected on stagnation
so cyclic, permutation, and orthogonal matrices converge reliably.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite, sqrt

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import eye, zeros

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from ._jacobi import _hypot


def _eps[dtype: DType]() -> Scalar[dtype]:
    """Return machine epsilon for a floating-point `dtype`."""
    comptime if dtype == DType.float64:
        return Scalar[dtype](2.220446049250313e-16)
    elif dtype == DType.float32:
        return Scalar[dtype](1.1920928955078125e-7)
    elif dtype == DType.float16:
        return Scalar[dtype](0.0009765625)
    elif dtype == DType.bfloat16:
        return Scalar[dtype](0.0078125)
    else:
        return Scalar[dtype](2.220446049250313e-16)


def _validate_real_square[
    dtype: DType
](A: NDArray[dtype], location: String) raises -> Tuple[Int, NDArray[dtype]]:
    """Validate that `A` is 2-D, square, and finite, returning `(n, copy)`."""
    if A.ndim != 2:
        raise ScijoError.shape("The array is not 2-dimensional.", location)
    if A.shape[0] != A.shape[1]:
        raise ScijoError.shape("The matrix is not square.", location)

    var n = A.shape[0]
    var work = zeros[dtype](Shape(n, n))
    for i in range(n):
        for j in range(n):
            var value = A.item(i, j)
            if not isfinite(value):
                raise ScijoError.domain(
                    "matrix entries must be finite", location
                )
            work.store(i * n + j, val=value)
    return n, work^


def _standardize_2x2[
    dtype: DType
](mut H: NDArray[dtype], mut Z: NDArray[dtype], idx: Int, n: Int) raises:
    """Standardize a 2x2 diagonal block of `H` at `(idx, idx + 1)`.

    Applies an orthogonal 2x2 Givens rotation `G` (LAPACK `dlanv2`-style)
    so that either the block splits into two real 1x1 eigenvalues with
    `H[idx + 1, idx] == 0`, or `H[idx, idx] == H[idx + 1, idx + 1]` and
    `H[idx, idx + 1] * H[idx + 1, idx] < 0`. Accumulates `G` into `Z`
    and updates the coupled off-diagonal rows and columns of `H`.
    """
    var a = H.load(idx * n + idx)
    var b = H.load(idx * n + idx + 1)
    var c = H.load((idx + 1) * n + idx)
    var d = H.load((idx + 1) * n + idx + 1)

    var cs: Scalar[dtype] = 1
    var sn: Scalar[dtype] = 0
    var split_real = False

    if c == 0:
        split_real = True
    elif b == 0:
        cs = 0
        sn = 1
        split_real = True
    elif a == d and ((b > 0 and c < 0) or (b < 0 and c > 0)):
        # Already in canonical complex-conjugate 2x2 Schur form.
        return
    else:
        var p = Scalar[dtype](0.5) * (a - d)
        var bcmax = max(abs(b), abs(c))
        var bcmis = min(abs(b), abs(c))
        var same_sign = (b >= 0 and c >= 0) or (b < 0 and c < 0)
        if not same_sign:
            bcmis = -bcmis
        var scale = max(abs(p), bcmax)
        var z = (p / scale) * p + (bcmax / scale) * bcmis

        if z >= 0:
            # Real eigenvalues: compute rotation eliminating H[idx + 1, idx].
            var root = sqrt(scale) * sqrt(z)
            var tau = p + (root if p >= 0 else -root)
            var r = _hypot[dtype](tau, c)
            cs = tau / r
            sn = c / r
            split_real = True
        else:
            # Complex conjugate pair: rotate to equalize the diagonal entries.
            var sigma = b + c
            var two_p = a - d
            var r2 = _hypot[dtype](sigma, two_p)
            if r2 > 0:
                var cos2 = abs(sigma) / r2
                var sin2 = -two_p / r2 if sigma >= 0 else two_p / r2
                cs = sqrt(Scalar[dtype](0.5) * (Scalar[dtype](1) + cos2))
                sn = sin2 / (Scalar[dtype](2) * cs)

    # Apply G^T from the left to rows (idx, idx + 1), cols idx .. n - 1.
    for j in range(idx, n):
        var h0 = H.load(idx * n + j)
        var h1 = H.load((idx + 1) * n + j)
        H.store(idx * n + j, val=cs * h0 + sn * h1)
        H.store((idx + 1) * n + j, val=-sn * h0 + cs * h1)

    # Apply G from the right to rows 0 .. idx + 1, cols (idx, idx + 1).
    for i in range(idx + 2):
        var h0 = H.load(i * n + idx)
        var h1 = H.load(i * n + idx + 1)
        H.store(i * n + idx, val=cs * h0 + sn * h1)
        H.store(i * n + idx + 1, val=-sn * h0 + cs * h1)

    # Accumulate Z[:, idx:idx+2] := Z[:, idx:idx+2] @ G.
    for i in range(n):
        var z0 = Z.load(i * n + idx)
        var z1 = Z.load(i * n + idx + 1)
        Z.store(i * n + idx, val=cs * z0 + sn * z1)
        Z.store(i * n + idx + 1, val=-sn * z0 + cs * z1)

    if split_real:
        H.store((idx + 1) * n + idx, val=Scalar[dtype](0))
        return

    # Canonicalize equal diagonals and guard against borderline real-split rounding.
    var aa = H.load(idx * n + idx)
    var bb = H.load(idx * n + idx + 1)
    var cc = H.load((idx + 1) * n + idx)
    var dd = H.load((idx + 1) * n + idx + 1)
    var avg = Scalar[dtype](0.5) * aa + Scalar[dtype](0.5) * dd
    H.store(idx * n + idx, val=avg)
    H.store((idx + 1) * n + idx + 1, val=avg)

    if (bb > 0 and cc < 0) or (bb < 0 and cc > 0):
        return

    # Roundoff produced bb * cc >= 0 on an equal-diagonal block; split as real.
    var cs2: Scalar[dtype] = 1
    var sn2: Scalar[dtype] = 0
    if cc == 0:
        H.store((idx + 1) * n + idx, val=Scalar[dtype](0))
        return
    elif bb == 0:
        cs2 = 0
        sn2 = 1
    elif bb * cc > 0:
        var s_root = sqrt(abs(cc))
        var b_root = sqrt(abs(bb))
        var r_root = _hypot[dtype](b_root, s_root)
        cs2 = b_root / r_root
        sn2 = s_root / r_root

    for j in range(idx, n):
        var h0 = H.load(idx * n + j)
        var h1 = H.load((idx + 1) * n + j)
        H.store(idx * n + j, val=cs2 * h0 + sn2 * h1)
        H.store((idx + 1) * n + j, val=-sn2 * h0 + cs2 * h1)

    for i in range(idx + 2):
        var h0 = H.load(i * n + idx)
        var h1 = H.load(i * n + idx + 1)
        H.store(i * n + idx, val=cs2 * h0 + sn2 * h1)
        H.store(i * n + idx + 1, val=-sn2 * h0 + cs2 * h1)

    for i in range(n):
        var z0 = Z.load(i * n + idx)
        var z1 = Z.load(i * n + idx + 1)
        Z.store(i * n + idx, val=cs2 * z0 + sn2 * z1)
        Z.store(i * n + idx + 1, val=-sn2 * z0 + cs2 * z1)

    H.store((idx + 1) * n + idx, val=Scalar[dtype](0))


def _francis_double_shift_step[
    dtype: DType
](
    mut H: NDArray[dtype],
    mut Z: NDArray[dtype],
    il: Int,
    ih: Int,
    n: Int,
    use_exceptional: Bool,
    use_top_exceptional: Bool,
) raises:
    """Perform one Francis implicit double-shift QR bulge chase on
    `H[il:ih+1, il:ih+1]`, accumulating orthogonal transforms into `Z`.
    """
    var h11: Scalar[dtype]
    var h12: Scalar[dtype]
    var h21: Scalar[dtype]
    var h22: Scalar[dtype]

    if use_exceptional:
        # Ad-hoc exceptional shift (LAPACK dlahqr style) to break stagnation
        # on cyclic, permutation, or orthogonal matrices.
        comptime dat1 = 0.75
        comptime dat2 = -0.4375
        var s_norm: Scalar[dtype]
        var diag_ref: Scalar[dtype]
        if use_top_exceptional:
            s_norm = abs(H.load((il + 1) * n + il)) + abs(
                H.load((il + 2) * n + il + 1)
            )
            diag_ref = H.load(il * n + il)
        else:
            s_norm = abs(H.load(ih * n + ih - 1)) + abs(
                H.load((ih - 1) * n + ih - 2)
            )
            diag_ref = H.load(ih * n + ih)
        h11 = Scalar[dtype](dat1) * s_norm + diag_ref
        h12 = Scalar[dtype](dat2) * s_norm
        h21 = s_norm
        h22 = h11
    else:
        h11 = H.load((ih - 1) * n + ih - 1)
        h12 = H.load((ih - 1) * n + ih)
        h21 = H.load(ih * n + ih - 1)
        h22 = H.load(ih * n + ih)

    # First column (p, q, r)^T of (H - s1 I)(H - s2 I) scaled to avoid overflow.
    var h00 = H.load(il * n + il)
    var h01 = H.load(il * n + il + 1)
    var h10 = H.load((il + 1) * n + il)
    var h11_0 = H.load((il + 1) * n + il + 1)
    var h21_0 = H.load((il + 2) * n + il + 1)

    var d1 = h00 - h11
    var d2 = h00 - h22
    var d3 = h11_0 - h22
    var sc = (
        abs(d1)
        + abs(d2)
        + abs(h12)
        + abs(h21)
        + abs(h01)
        + abs(h10)
        + abs(h21_0)
    )
    var p: Scalar[dtype] = 0
    var q: Scalar[dtype] = 0
    var r: Scalar[dtype] = 0
    if sc > 0:
        p = (d1 / sc) * d2 - (h12 / sc) * h21 + (h01 / sc) * h10
        q = (h10 / sc) * (d1 + d3)
        r = (h10 / sc) * h21_0

    for k in range(il, ih):
        var nr = 3 if (k + 2 <= ih) else 2
        var x: Scalar[dtype]
        var y: Scalar[dtype]
        var z: Scalar[dtype]
        if k == il:
            x = p
            y = q
            z = r if nr == 3 else Scalar[dtype](0)
        else:
            x = H.load(k * n + k - 1)
            y = H.load((k + 1) * n + k - 1)
            z = H.load((k + 2) * n + k - 1) if nr == 3 else Scalar[dtype](0)

        var s_max = max(abs(x), max(abs(y), abs(z)))
        if s_max == 0:
            continue
        if (nr == 2 and y == 0) or (nr == 3 and y == 0 and z == 0):
            continue

        var ux = x / s_max
        var uy = y / s_max
        var uz = z / s_max
        var norm_u = sqrt(ux * ux + uy * uy + uz * uz)
        var alpha_u = -norm_u if ux >= 0 else norm_u
        var v0 = ux - alpha_u
        var v1 = uy
        var v2 = uz
        var vnorm = sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        if vnorm == 0:
            continue
        v0 /= vnorm
        v1 /= vnorm
        v2 /= vnorm

        var c_start = il if k == il else k - 1
        var r_end = ih if (k + nr >= ih) else (k + nr)

        # Apply Householder reflection P_k from the left to H[k:k+nr, c_start:n].
        if nr == 3:
            for j in range(c_start, n):
                var h_0 = H.load(k * n + j)
                var h_1 = H.load((k + 1) * n + j)
                var h_2 = H.load((k + 2) * n + j)
                var dot2 = Scalar[dtype](2) * (v0 * h_0 + v1 * h_1 + v2 * h_2)
                H.store(k * n + j, val=h_0 - dot2 * v0)
                H.store((k + 1) * n + j, val=h_1 - dot2 * v1)
                H.store((k + 2) * n + j, val=h_2 - dot2 * v2)
            if k > il:
                H.store(k * n + k - 1, val=alpha_u * s_max)
                H.store((k + 1) * n + k - 1, val=Scalar[dtype](0))
                H.store((k + 2) * n + k - 1, val=Scalar[dtype](0))

            # Apply P_k from the right to H[0:r_end+1, k:k+3].
            for i in range(r_end + 1):
                var h_0 = H.load(i * n + k)
                var h_1 = H.load(i * n + k + 1)
                var h_2 = H.load(i * n + k + 2)
                var dot2 = Scalar[dtype](2) * (h_0 * v0 + h_1 * v1 + h_2 * v2)
                H.store(i * n + k, val=h_0 - dot2 * v0)
                H.store(i * n + k + 1, val=h_1 - dot2 * v1)
                H.store(i * n + k + 2, val=h_2 - dot2 * v2)

            # Accumulate Z[:, k:k+3] := Z[:, k:k+3] @ P_k.
            for i in range(n):
                var z_0 = Z.load(i * n + k)
                var z_1 = Z.load(i * n + k + 1)
                var z_2 = Z.load(i * n + k + 2)
                var dot2 = Scalar[dtype](2) * (z_0 * v0 + z_1 * v1 + z_2 * v2)
                Z.store(i * n + k, val=z_0 - dot2 * v0)
                Z.store(i * n + k + 1, val=z_1 - dot2 * v1)
                Z.store(i * n + k + 2, val=z_2 - dot2 * v2)
        else:
            for j in range(c_start, n):
                var h_0 = H.load(k * n + j)
                var h_1 = H.load((k + 1) * n + j)
                var dot2 = Scalar[dtype](2) * (v0 * h_0 + v1 * h_1)
                H.store(k * n + j, val=h_0 - dot2 * v0)
                H.store((k + 1) * n + j, val=h_1 - dot2 * v1)
            if k > il:
                H.store(k * n + k - 1, val=alpha_u * s_max)
                H.store((k + 1) * n + k - 1, val=Scalar[dtype](0))

            for i in range(r_end + 1):
                var h_0 = H.load(i * n + k)
                var h_1 = H.load(i * n + k + 1)
                var dot2 = Scalar[dtype](2) * (h_0 * v0 + h_1 * v1)
                H.store(i * n + k, val=h_0 - dot2 * v0)
                H.store(i * n + k + 1, val=h_1 - dot2 * v1)

            for i in range(n):
                var z_0 = Z.load(i * n + k)
                var z_1 = Z.load(i * n + k + 1)
                var dot2 = Scalar[dtype](2) * (z_0 * v0 + z_1 * v1)
                Z.store(i * n + k, val=z_0 - dot2 * v0)
                Z.store(i * n + k + 1, val=z_1 - dot2 * v1)


def hessenberg[
    dtype: DType
](A: NDArray[dtype]) raises -> Tuple[NDArray[dtype], NDArray[dtype]]:
    """Reduce a real square matrix to upper Hessenberg form.

    Computes `(H, Q)` via Householder reflections (Golub & Van Loan,
    *Matrix Computations*) such that `A == Q @ H @ Q.T`, `Q` is
    orthogonal (`Q.T @ Q == I`), and `H[i, j] == 0` for `i > j + 1`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)`.

    Returns:
        A tuple `(H, Q)` of shapes `(n, n)` and `(n, n)`.

    Raises:
        ScijoError: If `A` is not 2-dimensional, not square, or contains
            nonfinite entries.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [hessenberg]: dtype must be floating-point"

    var validated = _validate_real_square[dtype](A, "hessenberg")
    var n = validated[0]
    var H = validated[1].copy()

    if n == 0:
        return H^, zeros[dtype](Shape(0, 0))

    var Q = eye[dtype](n, n)
    if n <= 2:
        return H^, Q^

    var v = List[Scalar[dtype]](capacity=n)
    for _ in range(n):
        v.append(Scalar[dtype](0))

    for k in range(n - 2):
        var m = n - (k + 1)
        var s_max: Scalar[dtype] = 0
        for i in range(m):
            s_max = max(s_max, abs(H.load((k + 1 + i) * n + k)))
        if s_max == 0:
            continue

        var tail_nonzero = False
        for i in range(1, m):
            if H.load((k + 1 + i) * n + k) != 0:
                tail_nonzero = True
                break
        if not tail_nonzero:
            continue

        var norm_sq: Scalar[dtype] = 0
        for i in range(m):
            var u = H.load((k + 1 + i) * n + k) / s_max
            v[i] = u
            norm_sq += u * u

        var norm_u = sqrt(norm_sq)
        var alpha_u = -norm_u if v[0] >= 0 else norm_u
        v[0] = v[0] - alpha_u

        var v_norm_sq: Scalar[dtype] = 0
        for i in range(m):
            v_norm_sq += v[i] * v[i]
        var v_norm = sqrt(v_norm_sq)
        if v_norm == 0:
            continue
        for i in range(m):
            v[i] /= v_norm

        # Left-apply P_k = I - 2 v v^T to H[k+1:n, k:n].
        for j in range(k, n):
            var dot: Scalar[dtype] = 0
            for i in range(m):
                dot += v[i] * H.load((k + 1 + i) * n + j)
            var scale2 = Scalar[dtype](2) * dot
            for i in range(m):
                H.store(
                    (k + 1 + i) * n + j,
                    val=H.load((k + 1 + i) * n + j) - scale2 * v[i],
                )

        H.store((k + 1) * n + k, val=alpha_u * s_max)
        for i in range(k + 2, n):
            H.store(i * n + k, val=Scalar[dtype](0))

        # Right-apply P_k to H[0:n, k+1:n].
        for i in range(n):
            var dot: Scalar[dtype] = 0
            for j in range(m):
                dot += H.load(i * n + k + 1 + j) * v[j]
            var scale2 = Scalar[dtype](2) * dot
            for j in range(m):
                H.store(
                    i * n + k + 1 + j,
                    val=H.load(i * n + k + 1 + j) - scale2 * v[j],
                )

        # Accumulate Q := Q @ P_k on columns k+1:n.
        for i in range(n):
            var dot: Scalar[dtype] = 0
            for j in range(m):
                dot += Q.load(i * n + k + 1 + j) * v[j]
            var scale2 = Scalar[dtype](2) * dot
            for j in range(m):
                Q.store(
                    i * n + k + 1 + j,
                    val=Q.load(i * n + k + 1 + j) - scale2 * v[j],
                )

    return H^, Q^


def schur[
    dtype: DType
](
    A: NDArray[dtype],
    tol: Scalar[dtype] = 0,
    maxiter: Int = 0,
) raises -> Tuple[
    NDArray[dtype], NDArray[dtype]
]:
    """Compute the real Schur decomposition of a real square matrix.

    Computes `(T, Z)` such that `A == Z @ T @ Z.T`, `Z` is orthogonal
    (`Z.T @ Z == I`), and `T` is quasi-upper-triangular: real eigenvalues
    lie on 1x1 diagonal entries, and complex-conjugate pairs lie on
    standardized 2x2 diagonal blocks `[[a, b], [c, d]]` with `a == d`
    and `b * c < 0`.

    Reduces `A` to upper Hessenberg form via `hessenberg` and runs the
    Francis implicit double-shift QR algorithm (Francis, 1961/1962;
    Golub & Van Loan, *Matrix Computations*) with exceptional shifts on
    stagnation and LAPACK `dlanv2`-style 2x2 standardization.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)`.
        tol: Nonnegative convergence tolerance used in subdiagonal
            deflation. Defaults to machine epsilon for `dtype` when
            `tol <= 0`.
        maxiter: Nonnegative maximum number of QR bulge-chase iterations.
            Defaults to `max(30 * n, 60)` when `maxiter <= 0`.

    Returns:
        A tuple `(T, Z)` of shapes `(n, n)` and `(n, n)`.

    Raises:
        ScijoError: If `A` is not 2-dimensional, not square, or contains
            nonfinite entries; if `tol` or `maxiter` is invalid; or if
            the QR iteration fails to converge within `maxiter`.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [schur]: dtype must be floating-point"

    if not isfinite(tol) or tol < 0:
        raise ScijoError.invalid_argument(
            "tol must be finite and nonnegative", "schur"
        )
    if maxiter < 0:
        raise ScijoError.invalid_argument(
            "maxiter must be nonnegative", "schur"
        )

    var hess = hessenberg[dtype](A)
    var T = hess[0].copy()
    var Z = hess[1].copy()
    var n = T.shape[0]

    if n <= 1:
        return T^, Z^

    var eps = tol if tol > 0 else _eps[dtype]()
    var iter_limit = maxiter if maxiter > 0 else max(30 * n, 60)
    var total_iter = 0
    var its_since_deflation = 0
    var ih = n - 1

    while ih > 0:
        var il = 0
        for k in range(ih, 0, -1):
            var h_sub = abs(T.load(k * n + k - 1))
            var tst = abs(T.load((k - 1) * n + k - 1)) + abs(T.load(k * n + k))
            if tst == 0:
                tst = abs(T.load((k - 1) * n + k))
                if k > 1:
                    tst += abs(T.load((k - 1) * n + k - 2))
                if k < ih:
                    tst += abs(T.load((k + 1) * n + k))
            if h_sub <= eps * tst:
                T.store(k * n + k - 1, val=Scalar[dtype](0))
                il = k
                break

        if il == ih:
            ih -= 1
            its_since_deflation = 0
            continue

        if il == ih - 1:
            _standardize_2x2[dtype](T, Z, il, n)
            ih -= 2
            its_since_deflation = 0
            continue

        if total_iter >= iter_limit:
            raise ScijoError.convergence(
                "QR iteration failed to converge within maxiter ("
                + String(iter_limit)
                + ")",
                "schur",
            )

        total_iter += 1
        its_since_deflation += 1
        var use_exceptional = (its_since_deflation % 10) == 0
        var use_top_exceptional = (its_since_deflation % 20) == 0
        _francis_double_shift_step[dtype](
            T, Z, il, ih, n, use_exceptional, use_top_exceptional
        )

    return T^, Z^
