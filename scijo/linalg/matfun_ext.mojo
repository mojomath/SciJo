# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Extended Matrix Functions (`scijo.linalg.matfun_ext`)
========================================================
Real principal matrix square root (`sqrtm`), real principal matrix
logarithm (`logm`), matrix cosine and sine (`cosm`, `sinm`), and real
fractional matrix powers (`fractional_matrix_power`).

References
----------
- Björck & Hammarling (1983), "A Schur method for the square root of a
  matrix", *Linear Algebra and its Applications*.
- Kenney & Laub (1989), "Condition estimates for matrix functions",
  *SIAM Journal on Matrix Analysis and Applications*.
- Higham (2008), *Functions of Matrices: Theory and Computation*, SIAM.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import ceil, cos, isfinite, log, log2, sin, sqrt

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import eye, zeros
from numojo.routines.linalg.products import matmul
from numojo.routines.manipulation import transpose

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from ._jacobi import _hypot
from .matrix_fns import expm
from .norms import norm
from .schur import _validate_real_square, schur


# ===----------------------------------------------------------------------=== #
# Internal helpers
# ===----------------------------------------------------------------------=== #


def _solve_small[
    dtype: DType
](
    mut mat: List[Scalar[dtype]],
    mut rhs: List[Scalar[dtype]],
    dim: Int,
    location: String,
) raises:
    """Solve a small dense `dim x dim` linear system in-place using partial
    pivoting. The solution overwrites `rhs`.
    """
    for col in range(dim):
        var pivot_row = col
        var pivot_abs = abs(mat[col * dim + col])
        for row in range(col + 1, dim):
            var cand = abs(mat[row * dim + col])
            if cand > pivot_abs:
                pivot_abs = cand
                pivot_row = row

        if pivot_abs == 0:
            raise ScijoError.singular(
                "singular block system encountered", location
            )

        if pivot_row != col:
            for j in range(col, dim):
                var tmp = mat[col * dim + j]
                mat[col * dim + j] = mat[pivot_row * dim + j]
                mat[pivot_row * dim + j] = tmp
            var tmp_b = rhs[col]
            rhs[col] = rhs[pivot_row]
            rhs[pivot_row] = tmp_b

        var diag = mat[col * dim + col]
        for row in range(col + 1, dim):
            var factor = mat[row * dim + col] / diag
            if factor != 0:
                for j in range(col + 1, dim):
                    mat[row * dim + j] -= factor * mat[col * dim + j]
                rhs[row] -= factor * rhs[col]

    for row in range(dim - 1, -1, -1):
        var acc = rhs[row]
        for j in range(row + 1, dim):
            acc -= mat[row * dim + j] * rhs[j]
        rhs[row] = acc / mat[row * dim + row]


def _extract_schur_blocks[
    dtype: DType
](T: NDArray[dtype], n: Int) raises -> Tuple[List[Int], List[Int]]:
    """Partition quasi-upper-triangular `T` into 1x1 and 2x2 diagonal blocks."""
    var starts = List[Int]()
    var sizes = List[Int]()
    var k = 0
    while k < n:
        if k + 1 < n and T.load((k + 1) * n + k) != 0:
            starts.append(k)
            sizes.append(2)
            k += 2
        else:
            starts.append(k)
            sizes.append(1)
            k += 1
    return starts^, sizes^


def _solve_sylvester_1x1[
    dtype: DType
](u: Scalar[dtype], v: Scalar[dtype], r: Scalar[dtype]) raises -> Scalar[dtype]:
    """Solve `u * x + x * v = r` for scalars `u, v >= 0`."""
    if r == 0:
        return Scalar[dtype](0)
    var denom = u + v
    if denom == 0:
        raise ScijoError.singular(
            "singular Sylvester block; matrix has a defective zero eigenvalue",
            "sqrtm",
        )
    return r / denom


def _solve_sylvester_block[
    dtype: DType
](
    U: NDArray[dtype],
    n: Int,
    r_i: Int,
    p: Int,
    c_j: Int,
    q: Int,
    R: List[Scalar[dtype]],
) raises -> List[Scalar[dtype]]:
    """Solve `U_ii @ X + X @ U_jj = R` for `p, q` in `{1, 2}`."""
    var num_entries = p * q
    var all_zero = True
    for idx in range(num_entries):
        if R[idx] != 0:
            all_zero = False
            break
    if all_zero:
        var out = List[Scalar[dtype]](capacity=num_entries)
        for _ in range(num_entries):
            out.append(Scalar[dtype](0))
        return out^

    if p == 1 and q == 1:
        var out = List[Scalar[dtype]](capacity=1)
        out.append(
            _solve_sylvester_1x1[dtype](
                U.load(r_i * n + r_i), U.load(c_j * n + c_j), R[0]
            )
        )
        return out^

    if p == 1 and q == 2:
        var u0 = U.load(r_i * n + r_i)
        var v00 = U.load(c_j * n + c_j)
        var v01 = U.load(c_j * n + c_j + 1)
        var v10 = U.load((c_j + 1) * n + c_j)
        var v11 = U.load((c_j + 1) * n + c_j + 1)
        var mat: List[Scalar[dtype]] = [
            u0 + v00,
            v10,
            v01,
            u0 + v11,
        ]
        var rhs: List[Scalar[dtype]] = [R[0], R[1]]
        _solve_small[dtype](mat, rhs, 2, "sqrtm")
        return rhs^

    if p == 2 and q == 1:
        var u00 = U.load(r_i * n + r_i)
        var u01 = U.load(r_i * n + r_i + 1)
        var u10 = U.load((r_i + 1) * n + r_i)
        var u11 = U.load((r_i + 1) * n + r_i + 1)
        var v0 = U.load(c_j * n + c_j)
        var mat: List[Scalar[dtype]] = [
            u00 + v0,
            u01,
            u10,
            u11 + v0,
        ]
        var rhs: List[Scalar[dtype]] = [R[0], R[1]]
        _solve_small[dtype](mat, rhs, 2, "sqrtm")
        return rhs^

    # p == 2 and q == 2
    var u00 = U.load(r_i * n + r_i)
    var u01 = U.load(r_i * n + r_i + 1)
    var u10 = U.load((r_i + 1) * n + r_i)
    var u11 = U.load((r_i + 1) * n + r_i + 1)
    var v00 = U.load(c_j * n + c_j)
    var v01 = U.load(c_j * n + c_j + 1)
    var v10 = U.load((c_j + 1) * n + c_j)
    var v11 = U.load((c_j + 1) * n + c_j + 1)
    var z = Scalar[dtype](0)
    var mat: List[Scalar[dtype]] = [
        u00 + v00,
        v10,
        u01,
        z,
        v01,
        u00 + v11,
        z,
        u01,
        u10,
        z,
        u11 + v00,
        v10,
        z,
        u10,
        v01,
        u11 + v11,
    ]
    var rhs: List[Scalar[dtype]] = [R[0], R[1], R[2], R[3]]
    _solve_small[dtype](mat, rhs, 4, "sqrtm")
    return rhs^


def _sqrtm_quasitri[
    dtype: DType
](T: NDArray[dtype]) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Compute the principal real square root of quasi-upper-triangular `T`
    via the real Björck–Hammarling blocked recurrence (Björck & Hammarling,
    1983; Higham, 2008).
    """
    var n = T.shape[0]
    if n == 0:
        return zeros[dtype](Shape(0, 0))
    if n == 1:
        var t00 = T.load(0)
        if t00 < 0:
            raise ScijoError.domain(
                (
                    "matrix has a negative real eigenvalue; real square root"
                    " does not exist"
                ),
                "sqrtm",
            )
        var out = zeros[dtype](Shape(1, 1))
        out.store(0, val=sqrt(t00))
        return out^

    var blocks = _extract_schur_blocks[dtype](T, n)
    var b_starts = blocks[0].copy()
    var b_sizes = blocks[1].copy()
    var num_blocks = len(b_starts)

    var U = zeros[dtype](Shape(n, n))

    # Diagonal blocks U_ii.
    for i in range(num_blocks):
        var k = b_starts[i]
        var sz = b_sizes[i]
        if sz == 1:
            var lam = T.load(k * n + k)
            if lam < 0:
                raise ScijoError.domain(
                    (
                        "matrix has a negative real eigenvalue; real square"
                        " root does not exist"
                    ),
                    "sqrtm",
                )
            U.store(k * n + k, val=sqrt(lam))
        else:
            var a = T.load(k * n + k)
            var b = T.load(k * n + k + 1)
            var c = T.load((k + 1) * n + k)
            var d = T.load((k + 1) * n + k + 1)

            var half = Scalar[dtype](0.5)
            var theta = half * (a + d)
            var diff = a - d
            var disc = diff * diff + Scalar[dtype](4) * b * c

            var alpha: Scalar[dtype]
            if disc < 0:
                var mu = half * sqrt(-disc)
                var r = _hypot[dtype](theta, mu)
                if theta >= 0:
                    alpha = sqrt(half * (r + theta))
                else:
                    var beta = sqrt(half * (r - theta))
                    alpha = mu / (Scalar[dtype](2) * beta)
            else:
                var root_disc = half * sqrt(disc)
                var lam1 = theta + root_disc
                var lam2 = theta - root_disc
                if lam1 < 0 or lam2 < 0:
                    raise ScijoError.domain(
                        (
                            "matrix has a negative real eigenvalue; real square"
                            " root does not exist"
                        ),
                        "sqrtm",
                    )
                if lam1 == 0 and lam2 == 0:
                    if a != 0 or b != 0 or c != 0 or d != 0:
                        raise ScijoError.singular(
                            (
                                "singular matrix with defective zero eigenvalue"
                                " has no square root"
                            ),
                            "sqrtm",
                        )
                    continue
                alpha = half * (sqrt(lam1) + sqrt(lam2))

            var diag_off = diff / (Scalar[dtype](4) * alpha)
            var two_alpha = Scalar[dtype](2) * alpha
            U.store(k * n + k, val=alpha + diag_off)
            U.store(k * n + k + 1, val=b / two_alpha)
            U.store((k + 1) * n + k, val=c / two_alpha)
            U.store((k + 1) * n + k + 1, val=alpha - diag_off)

    # Superdiagonal blocks U_ij.
    for j in range(1, num_blocks):
        var c_j = b_starts[j]
        var q = b_sizes[j]
        for i in range(j - 1, -1, -1):
            var r_i = b_starts[i]
            var p = b_sizes[i]

            var R = List[Scalar[dtype]](capacity=p * q)
            for row_off in range(p):
                for col_off in range(q):
                    var acc = T.load((r_i + row_off) * n + (c_j + col_off))
                    for k_idx in range(r_i + p, c_j):
                        acc -= U.load((r_i + row_off) * n + k_idx) * U.load(
                            k_idx * n + (c_j + col_off)
                        )
                    R.append(acc)

            var X = _solve_sylvester_block[dtype](U, n, r_i, p, c_j, q, R)
            for row_off in range(p):
                for col_off in range(q):
                    U.store(
                        (r_i + row_off) * n + (c_j + col_off),
                        val=X[row_off * q + col_off],
                    )

    return U^


def _check_positive_real_spectrum[
    dtype: DType
](T: NDArray[dtype], location: String) raises:
    """Raise if quasi-upper-triangular `T` has any non-positive real
    eigenvalue (`<= 0`).
    """
    var n = T.shape[0]
    var k = 0
    while k < n:
        if k + 1 < n and T.load((k + 1) * n + k) != 0:
            var a = T.load(k * n + k)
            var b = T.load(k * n + k + 1)
            var c = T.load((k + 1) * n + k)
            var d = T.load((k + 1) * n + k + 1)
            var diff = a - d
            var disc = diff * diff + Scalar[dtype](4) * b * c
            if disc >= 0:
                var half = Scalar[dtype](0.5)
                var theta = half * (a + d)
                var root_disc = half * sqrt(disc)
                if theta + root_disc <= 0 or theta - root_disc <= 0:
                    raise ScijoError.domain(
                        "matrix has a non-positive real eigenvalue", location
                    )
            k += 2
        else:
            if T.load(k * n + k) <= 0:
                raise ScijoError.domain(
                    "matrix has a non-positive real eigenvalue", location
                )
            k += 1


def _inf_norm_minus_I[
    dtype: DType
](T: NDArray[dtype], n: Int) raises -> Float64:
    """Compute `||T - I||_inf` for an `n x n` matrix `T`."""
    var best = 0.0
    for i in range(n):
        var row_sum = 0.0
        for j in range(n):
            var v = Float64(T.load(i * n + j))
            if i == j:
                v -= 1.0
            row_sum += abs(v)
        if row_sum > best:
            best = row_sum
    return best


def _solve_quasitri_system[
    dtype: DType
](
    M: NDArray[dtype],
    X: NDArray[dtype],
    b_starts: List[Int],
    b_sizes: List[Int],
    n: Int,
) raises -> NDArray[dtype]:
    """Solve `M @ Y = X` where `M` and `X` share quasi-upper-triangular block
    structure.
    """
    var num_blocks = len(b_starts)
    var Y = zeros[dtype](Shape(n, n))

    for i in range(num_blocks - 1, -1, -1):
        var r_i = b_starts[i]
        var p = b_sizes[i]
        if p == 1:
            var m00 = M.load(r_i * n + r_i)
            for col in range(r_i, n):
                var acc = X.load(r_i * n + col)
                for k_idx in range(r_i + 1, n):
                    acc -= M.load(r_i * n + k_idx) * Y.load(k_idx * n + col)
                Y.store(r_i * n + col, val=acc / m00)
        else:
            var m00 = M.load(r_i * n + r_i)
            var m01 = M.load(r_i * n + r_i + 1)
            var m10 = M.load((r_i + 1) * n + r_i)
            var m11 = M.load((r_i + 1) * n + r_i + 1)
            for col in range(r_i, n):
                var r0 = X.load(r_i * n + col)
                var r1 = X.load((r_i + 1) * n + col)
                for k_idx in range(r_i + 2, n):
                    var y_kc = Y.load(k_idx * n + col)
                    r0 -= M.load(r_i * n + k_idx) * y_kc
                    r1 -= M.load((r_i + 1) * n + k_idx) * y_kc
                var mat: List[Scalar[dtype]] = [m00, m01, m10, m11]
                var rhs: List[Scalar[dtype]] = [r0, r1]
                _solve_small[dtype](mat, rhs, 2, "logm")
                Y.store(r_i * n + col, val=rhs[0])
                Y.store((r_i + 1) * n + col, val=rhs[1])

    return Y^


def _logm_quasitri[
    dtype: DType
](T: NDArray[dtype]) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Compute the principal real logarithm of quasi-upper-triangular `T` via
    inverse scaling and squaring with Gauss-Legendre `[8/8]` Padé quadrature
    (Kenney & Laub, 1989; Higham, 2008).
    """
    var n = T.shape[0]
    if n == 0:
        return zeros[dtype](Shape(0, 0))

    _check_positive_real_spectrum[dtype](T, "logm")

    if n == 1:
        var out = zeros[dtype](Shape(1, 1))
        out.store(0, val=log(T.load(0)))
        return out^

    var T_cur = T.copy()
    var s = 0
    while _inf_norm_minus_I[dtype](T_cur, n) > 0.25 and s < 100:
        T_cur = _sqrtm_quasitri[dtype](T_cur)
        s += 1

    # X = T_cur - I (quasi-upper-triangular).
    var X = T_cur.copy()
    for i in range(n):
        X.store(i * n + i, val=X.load(i * n + i) - Scalar[dtype](1))

    var blocks = _extract_schur_blocks[dtype](T_cur, n)
    var b_starts = blocks[0].copy()
    var b_sizes = blocks[1].copy()

    # 8-point Gauss-Legendre quadrature nodes and weights on [0, 1].
    comptime gl_nodes: List[Float64] = [
        0.019855071751231912,
        0.10166676129318664,
        0.2372337950418355,
        0.40828267875217505,
        0.59171732124782495,
        0.7627662049581645,
        0.89833323870681336,
        0.98014492824876809,
    ]
    comptime gl_weights: List[Float64] = [
        0.050614268145188261,
        0.11119051722668723,
        0.15685332293894358,
        0.18134189168918091,
        0.18134189168918091,
        0.15685332293894358,
        0.11119051722668723,
        0.050614268145188261,
    ]
    ref nodes = materialize[gl_nodes]()
    ref weights = materialize[gl_weights]()

    var L = zeros[dtype](Shape(n, n))
    for q in range(8):
        var t_q = Scalar[dtype](nodes[q])
        var w_q = Scalar[dtype](weights[q])

        var M = zeros[dtype](Shape(n, n))
        for idx in range(n * n):
            M.store(idx, val=t_q * X.load(idx))
        for i in range(n):
            M.store(i * n + i, val=M.load(i * n + i) + Scalar[dtype](1))

        var Y = _solve_quasitri_system[dtype](M, X, b_starts, b_sizes, n)
        for idx in range(n * n):
            L.store(idx, val=L.load(idx) + w_q * Y.load(idx))

    if s > 0:
        var scale = Scalar[dtype](2.0 ** Float64(s))
        for idx in range(n * n):
            L.store(idx, val=scale * L.load(idx))

    return L^


def _scale_halvings[
    dtype: DType
](A: NDArray[dtype], n: Int) raises -> Tuple[NDArray[dtype], Int]:
    """Scale `A` by `2^(-s)` until `||B||_1 <= 0.5`, returning `(B, s)`."""
    var norm1 = Float64(norm[dtype](A, ord="1"))
    var s = 0
    if norm1 > 0.5:
        s = Int(ceil(log2(norm1 * 2.0)))
        if s < 0:
            s = 0
        while norm1 / (2.0 ** Float64(s)) > 0.5:
            s += 1

    var B = A.copy()
    if s > 0:
        var inv_scale = Scalar[dtype](2.0 ** Float64(-s))
        for idx in range(n * n):
            B.store(idx, val=B.load(idx) * inv_scale)
    return B^, s


def _cos_taylor_coeffs() -> List[Float64]:
    """Taylor coefficients `(-1)^k / (2k)!` for `k = 0 .. 12` (degree 24)."""
    return [
        1.0,
        -1.0 / 2.0,
        1.0 / 24.0,
        -1.0 / 720.0,
        1.0 / 40320.0,
        -1.0 / 3628800.0,
        1.0 / 479001600.0,
        -1.0 / 87178291200.0,
        1.0 / 20922789888000.0,
        -1.0 / 6402373705728000.0,
        1.0 / 2432902008176640000.0,
        -1.0 / 1124000727777607680000.0,
        1.0 / 620448401733239439360000.0,
    ]


def _sin_taylor_coeffs() -> List[Float64]:
    """Taylor coefficients `(-1)^k / (2k+1)!` for `k = 0 .. 12` (degree 25)."""
    return [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5040.0,
        1.0 / 362880.0,
        -1.0 / 39916800.0,
        1.0 / 6227020800.0,
        -1.0 / 1307674368000.0,
        1.0 / 355687428096000.0,
        -1.0 / 121645100408832000.0,
        1.0 / 51090942171709440000.0,
        -1.0 / 25852016738884976640000.0,
        1.0 / 15511210043330985984000000.0,
    ]


def _horner_even_poly[
    dtype: DType
](B2: NDArray[dtype], coeffs: List[Float64], n: Int) raises -> NDArray[dtype]:
    """Evaluate `sum_k coeffs[k] * B2^k` via Horner's method."""
    var k_last = len(coeffs) - 1
    var acc = eye[dtype](n, n)
    var c_last = Scalar[dtype](coeffs[k_last])
    for i in range(n):
        acc.store(i * n + i, val=c_last)

    for k in range(k_last - 1, -1, -1):
        acc = matmul(B2, acc)
        var c_k = Scalar[dtype](coeffs[k])
        for i in range(n):
            acc.store(i * n + i, val=acc.load(i * n + i) + c_k)

    return acc^


# ===----------------------------------------------------------------------=== #
# Public Matrix Functions
# ===----------------------------------------------------------------------=== #


def sqrtm[
    dtype: DType
](A: NDArray[dtype]) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Compute the real principal matrix square root `A^(1/2)`.

    Computes the real Schur decomposition `A = Z @ T @ Z.T`, solves for the
    principal square root `U` of the quasi-upper-triangular factor `T` via
    the Björck–Hammarling blocked recurrence (Björck & Hammarling, 1983;
    Higham, 2008), and back-transforms `Z @ U @ Z.T`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)` with no negative real
            eigenvalues.

    Returns:
        The real principal matrix square root of `A`, of shape `(n, n)`.

    Raises:
        ScijoError: If `A` is not a square 2-D matrix, contains nonfinite
            entries, has any negative real eigenvalue, or has a defective
            zero eigenvalue with no square root.
    """
    var validated = _validate_real_square[dtype](A, "sqrtm")
    var n = validated[0]
    var work = validated[1].copy()

    if n == 0:
        return zeros[dtype](Shape(0, 0))
    if n == 1:
        var a00 = work.load(0)
        if a00 < 0:
            raise ScijoError.domain(
                (
                    "matrix has a negative real eigenvalue; real square root"
                    " does not exist"
                ),
                "sqrtm",
            )
        var out = zeros[dtype](Shape(1, 1))
        out.store(0, val=sqrt(a00))
        return out^

    var schur_res = schur[dtype](work)
    var T = schur_res[0].copy()
    var Z = schur_res[1].copy()
    var U = _sqrtm_quasitri[dtype](T)
    return matmul(matmul(Z, U), transpose(Z))


def logm[
    dtype: DType
](A: NDArray[dtype]) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Compute the real principal matrix logarithm `log(A)`.

    Computes the real Schur decomposition `A = Z @ T @ Z.T`, applies inverse
    scaling and squaring on `T` using repeated principal square roots until
    `||T - I||_inf <= 0.25`, evaluates an 8-point Gauss-Legendre `[8/8]`
    Padé quadrature (Kenney & Laub, 1989; Higham, 2008), rescales, and
    back-transforms `Z @ L @ Z.T`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)` with no non-positive real
            eigenvalues (`<= 0`).

    Returns:
        The real principal matrix logarithm of `A`, of shape `(n, n)`.

    Raises:
        ScijoError: If `A` is not a square 2-D matrix, contains nonfinite
            entries, or has any non-positive real eigenvalue (`<= 0`).
    """
    var validated = _validate_real_square[dtype](A, "logm")
    var n = validated[0]
    var work = validated[1].copy()

    if n == 0:
        return zeros[dtype](Shape(0, 0))
    if n == 1:
        var a00 = work.load(0)
        if a00 <= 0:
            raise ScijoError.domain(
                "matrix has a non-positive real eigenvalue", "logm"
            )
        var out = zeros[dtype](Shape(1, 1))
        out.store(0, val=log(a00))
        return out^

    var schur_res = schur[dtype](work)
    var T = schur_res[0].copy()
    var Z = schur_res[1].copy()
    var L = _logm_quasitri[dtype](T)
    return matmul(matmul(Z, L), transpose(Z))


def cosm[
    dtype: DType
](A: NDArray[dtype]) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Compute the matrix cosine `cos(A)`.

    Uses scaling (`B = A / 2^s` until `||B||_1 <= 0.5`), a Taylor polynomial
    in `B^2` of degree 24 (Higham, 2008), and `s` double-angle steps
    `C = 2 C^2 - I`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)`.

    Returns:
        The matrix cosine `cos(A)` of shape `(n, n)`.

    Raises:
        ScijoError: If `A` is not a square 2-D matrix or contains nonfinite
            entries.
    """
    var validated = _validate_real_square[dtype](A, "cosm")
    var n = validated[0]
    var work = validated[1].copy()

    if n == 0:
        return zeros[dtype](Shape(0, 0))
    if n == 1:
        var out = zeros[dtype](Shape(1, 1))
        out.store(0, val=cos(work.load(0)))
        return out^

    var scaled = _scale_halvings[dtype](work, n)
    var B = scaled[0].copy()
    var s = scaled[1]
    var B2 = matmul(B, B)

    var C = _horner_even_poly[dtype](B2, _cos_taylor_coeffs(), n)
    for _ in range(s):
        C = Scalar[dtype](2) * matmul(C, C)
        for i in range(n):
            C.store(i * n + i, val=C.load(i * n + i) - Scalar[dtype](1))

    return C^


def sinm[
    dtype: DType
](A: NDArray[dtype]) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Compute the matrix sine `sin(A)`.

    Uses scaling (`B = A / 2^s` until `||B||_1 <= 0.5`), simultaneous Taylor
    polynomials for `sin(B)` and `cos(B)` in `B^2` (degree >= 24; Higham,
    2008), and `s` double-angle steps `S_new = 2 S C`, `C_new = 2 C^2 - I`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)`.

    Returns:
        The matrix sine `sin(A)` of shape `(n, n)`.

    Raises:
        ScijoError: If `A` is not a square 2-D matrix or contains nonfinite
            entries.
    """
    var validated = _validate_real_square[dtype](A, "sinm")
    var n = validated[0]
    var work = validated[1].copy()

    if n == 0:
        return zeros[dtype](Shape(0, 0))
    if n == 1:
        var out = zeros[dtype](Shape(1, 1))
        out.store(0, val=sin(work.load(0)))
        return out^

    var scaled = _scale_halvings[dtype](work, n)
    var B = scaled[0].copy()
    var s = scaled[1]
    var B2 = matmul(B, B)

    var C = _horner_even_poly[dtype](B2, _cos_taylor_coeffs(), n)
    var S = matmul(B, _horner_even_poly[dtype](B2, _sin_taylor_coeffs(), n))

    for _ in range(s):
        var S_next = Scalar[dtype](2) * matmul(S, C)
        C = Scalar[dtype](2) * matmul(C, C)
        for i in range(n):
            C.store(i * n + i, val=C.load(i * n + i) - Scalar[dtype](1))
        S = S_next^

    return S^


def fractional_matrix_power[
    dtype: DType
](A: NDArray[dtype], t: Float64) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Compute the real fractional matrix power `A^t`.

    Handles `t == 0.0` (identity), `t == 1.0` (copy of `A`), and `t == 0.5`
    (`sqrtm(A)`). For general real `t`, computes the real Schur decomposition
    `A = Z @ T @ Z.T`, evaluates `L = _logm_quasitri(T)`, computes
    `expm(t * L)`, and back-transforms `Z @ expm(t * L) @ Z.T` (Higham,
    2008).

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)`.
        t: Finite real exponent.

    Returns:
        The fractional matrix power `A^t`, of shape `(n, n)`.

    Raises:
        ScijoError: If `A` is not a square 2-D matrix, contains nonfinite
            entries, `t` is nonfinite, or `A` has an incompatible spectrum
            (negative real eigenvalue for `t == 0.5`, or non-positive real
            eigenvalue for general real `t`).
    """
    if not isfinite(t):
        raise ScijoError.invalid_argument(
            "exponent t must be finite", "fractional_matrix_power"
        )

    var validated = _validate_real_square[dtype](A, "fractional_matrix_power")
    var n = validated[0]
    var work = validated[1].copy()

    if n == 0:
        return zeros[dtype](Shape(0, 0))
    if t == 0.0:
        return eye[dtype](n, n)
    if t == 1.0:
        return work^
    if t == 0.5:
        return sqrtm[dtype](work)

    if n == 1:
        var a00 = work.load(0)
        if a00 <= 0:
            raise ScijoError.domain(
                "matrix has a non-positive real eigenvalue",
                "fractional_matrix_power",
            )
        var out = zeros[dtype](Shape(1, 1))
        out.store(0, val=Scalar[dtype](Float64(a00) ** t))
        return out^

    var schur_res = schur[dtype](work)
    var T = schur_res[0].copy()
    var Z = schur_res[1].copy()
    var L = _logm_quasitri[dtype](T)
    var t_scalar = Scalar[dtype](t)
    var tL = zeros[dtype](Shape(n, n))
    for idx in range(n * n):
        tL.store(idx, val=t_scalar * L.load(idx))
    var P = expm[dtype](tL)
    return matmul(matmul(Z, P), transpose(Z))
