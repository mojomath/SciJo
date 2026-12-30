# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Additional Matrix Factorizations (`scijo.linalg.factorizations`)
==================================================================
Symmetric indefinite Bunch-Kaufman factorization (`ldl`), polar
decomposition (`polar`), and overflow-safe sign/log-determinant
(`slogdet`).

References:
- Bunch & Kaufman (1977), *Some stable methods for calculating inertia
  and solving symmetric linear systems*, Mathematics of Computation.
- Higham (1986), *Computing the polar decomposition—with applications*,
  SIAM Journal on Scientific and Statistical Computing.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite, log, sqrt
from std.utils.numerics import inf

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.error import NumojoError
from numojo.core.ndarray import NDArray
from numojo.routines.creation import zeros

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .svd import svd as _svd


@always_inline
def _swap_rows_cols_sym[
    dtype: DType
](mut W: NDArray[dtype], n: Int, p: Int, q: Int) raises:
    """Symmetrically swap rows `p`, `q` and columns `p`, `q` of `W`."""
    if p == q:
        return
    for j in range(n):
        var tmp = W.load(p * n + j)
        W.store(p * n + j, val=W.load(q * n + j))
        W.store(q * n + j, val=tmp)
    for i in range(n):
        var tmp = W.load(i * n + p)
        W.store(i * n + p, val=W.load(i * n + q))
        W.store(i * n + q, val=tmp)


@always_inline
def _swap_row_prefix[
    dtype: DType
](mut L: NDArray[dtype], n: Int, p: Int, q: Int, ncols: Int) raises:
    """Swap rows `p` and `q` in columns `[0, ncols)` of `L`."""
    if p == q or ncols == 0:
        return
    for j in range(ncols):
        var tmp = L.load(p * n + j)
        L.store(p * n + j, val=L.load(q * n + j))
        L.store(q * n + j, val=tmp)


def ldl[
    dtype: DType
](A: NDArray[dtype], lower: Bool = True) raises -> Tuple[
    NDArray[dtype], NDArray[dtype], NDArray[DType.int64]
]:
    """Compute the Bunch-Kaufman symmetric indefinite factorization of a matrix.

    Factors a real symmetric matrix `A` into `A == lu @ d @ lu.T`, where
    `d` is symmetric block-diagonal with 1x1 and 2x2 diagonal blocks, and
    `lu` is a row-permuted unit triangular matrix such that `lu[perm, :]` is
    unit lower triangular when `lower=True`, or unit upper triangular when
    `lower=False`.

    Uses Bunch-Kaufman partial pivoting (Bunch & Kaufman, 1977) with
    threshold `alpha = (1 + sqrt(17)) / 8` to select 1x1 or 2x2 pivots
    stably, including for indefinite, zero-diagonal, and singular symmetric
    matrices.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Symmetric square matrix of shape `(n, n)`. Only the lower
            triangle is read when `lower=True`; only the upper triangle is
            read when `lower=False`.
        lower: If `True` (default), read the lower triangle of `A` and
            return `lu` such that `lu[perm, :]` is unit lower triangular.
            If `False`, read the upper triangle of `A` and return `lu` such
            that `lu[perm, :]` is unit upper triangular.

    Returns:
        A tuple `(lu, d, perm)` where `lu` and `d` have shape `(n, n)` and
        `perm` is a 1-D `int64` permutation array of length `n`.

    Raises:
        Error: If `A` is not a square 2-D matrix or contains non-finite
            entries in the triangle read.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [ldl]: dtype must be floating-point"

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise Error(
            NumojoError(
                category="shape",
                message="A must be a square 2-dimensional matrix!",
                location="ldl",
            )
        )

    var n = A.shape[0]
    if n == 0:
        return (
            zeros[dtype](Shape(0, 0)),
            zeros[dtype](Shape(0, 0)),
            zeros[DType.int64](Shape(0)),
        )

    # Build a full symmetric working copy `W` from the selected triangle.
    # For `lower=False`, reverse both axes (`W = J @ A @ J`) so the upper
    # triangle of `A` becomes the lower triangle of `W`; un-reversing the
    # resulting `(lu, d, perm)` yields a unit upper-triangular `lu[perm, :]`
    # with `lu @ d @ lu.T == A`.
    var W = zeros[dtype](Shape(n, n))
    if lower:
        for i in range(n):
            for j in range(i + 1):
                var v = A.item(i, j)
                if not isfinite(v):
                    raise Error("SciJo [ldl]: matrix entries must be finite")
                W.store(i * n + j, val=v)
                W.store(j * n + i, val=v)
    else:
        for i in range(n):
            for j in range(i, n):
                var v = A.item(i, j)
                if not isfinite(v):
                    raise Error("SciJo [ldl]: matrix entries must be finite")
                var ri = n - 1 - i
                var rj = n - 1 - j
                W.store(ri * n + rj, val=v)
                W.store(rj * n + ri, val=v)

    if n == 1:
        var lu = zeros[dtype](Shape(1, 1))
        lu.store(0, val=Scalar[dtype](1.0))
        var perm = zeros[DType.int64](Shape(1))
        return lu^, W^, perm^

    var L_tri = zeros[dtype](Shape(n, n))
    var D_work = zeros[dtype](Shape(n, n))
    var perm_work = zeros[DType.int64](Shape(n))
    for i in range(n):
        L_tri.store(i * n + i, val=Scalar[dtype](1.0))
        perm_work.store(i, val=Int64(i))

    # Bunch-Kaufman partial pivoting threshold (Bunch & Kaufman, 1977).
    var alpha = (Scalar[dtype](1.0) + sqrt(Scalar[dtype](17.0))) / Scalar[
        dtype
    ](8.0)

    var k = 0
    while k < n:
        if k == n - 1:
            D_work.store(k * n + k, val=W.load(k * n + k))
            k += 1
            break

        # Largest off-diagonal magnitude in column `k` below the diagonal.
        var omega_1: Scalar[dtype] = 0.0
        var r = k + 1
        for i in range(k + 1, n):
            var mag = abs(W.load(i * n + k))
            if mag > omega_1:
                omega_1 = mag
                r = i

        var abs_akk = abs(W.load(k * n + k))

        if max(abs_akk, omega_1) == 0:
            # Zero column/row in trailing submatrix; skip elimination.
            D_work.store(k * n + k, val=Scalar[dtype](0.0))
            k += 1
            continue

        var pivot_size: Int
        if abs_akk >= alpha * omega_1:
            pivot_size = 1
        else:
            # Largest off-diagonal magnitude in column `r` of trailing block.
            var omega_r: Scalar[dtype] = 0.0
            for i in range(k, n):
                if i == r:
                    continue
                var mag = abs(W.load(i * n + r))
                if mag > omega_r:
                    omega_r = mag

            # Written without squaring `omega_1` to avoid overflow/underflow.
            if abs_akk >= alpha * omega_1 * (omega_1 / omega_r):
                pivot_size = 1
            elif abs(W.load(r * n + r)) >= alpha * omega_r:
                _swap_rows_cols_sym(W, n, k, r)
                _swap_row_prefix(L_tri, n, k, r, k)
                var tmp_p = perm_work.load(k)
                perm_work.store(k, val=perm_work.load(r))
                perm_work.store(r, val=tmp_p)
                pivot_size = 1
            else:
                _swap_rows_cols_sym(W, n, k + 1, r)
                _swap_row_prefix(L_tri, n, k + 1, r, k)
                var tmp_p = perm_work.load(k + 1)
                perm_work.store(k + 1, val=perm_work.load(r))
                perm_work.store(r, val=tmp_p)
                pivot_size = 2

        if pivot_size == 1:
            var d11 = W.load(k * n + k)
            D_work.store(k * n + k, val=d11)
            for i in range(k + 1, n):
                L_tri.store(i * n + k, val=W.load(i * n + k) / d11)
            for i in range(k + 1, n):
                var lik = L_tri.load(i * n + k)
                for j in range(k + 1, i + 1):
                    var updated = W.load(i * n + j) - lik * W.load(j * n + k)
                    W.store(i * n + j, val=updated)
                    W.store(j * n + i, val=updated)
            k += 1
        else:
            var d11 = W.load(k * n + k)
            var d21 = W.load((k + 1) * n + k)
            var d22 = W.load((k + 1) * n + (k + 1))
            D_work.store(k * n + k, val=d11)
            D_work.store((k + 1) * n + k, val=d21)
            D_work.store(k * n + (k + 1), val=d21)
            D_work.store((k + 1) * n + (k + 1), val=d22)

            # Scale the 2x2 pivot block by `d21` so `denom = t1*t2 - 1` is
            # bounded away from zero (since `|d11*d22| < alpha^2 * d21^2`).
            var t1 = d11 / d21
            var t2 = d22 / d21
            var denom = t1 * t2 - Scalar[dtype](1.0)
            for i in range(k + 2, n):
                var w1 = W.load(i * n + k) / d21
                var w2 = W.load(i * n + (k + 1)) / d21
                var l1 = (t2 * w1 - w2) / denom
                var l2 = (t1 * w2 - w1) / denom
                L_tri.store(i * n + k, val=l1)
                L_tri.store(i * n + (k + 1), val=l2)
            for i in range(k + 2, n):
                var li1 = L_tri.load(i * n + k)
                var li2 = L_tri.load(i * n + (k + 1))
                for j in range(k + 2, i + 1):
                    var updated = (
                        W.load(i * n + j)
                        - li1 * W.load(j * n + k)
                        - li2 * W.load(j * n + (k + 1))
                    )
                    W.store(i * n + j, val=updated)
                    W.store(j * n + i, val=updated)
            k += 2

    # Unpermute `L_tri` into `lu` so that `lu[perm, :] == L_tri` and
    # `lu @ d @ lu.T == A`.
    var lu = zeros[dtype](Shape(n, n))
    var d = zeros[dtype](Shape(n, n))
    var perm = zeros[DType.int64](Shape(n))
    if lower:
        for i in range(n):
            var pi = Int(perm_work.load(i))
            perm.store(i, val=Int64(pi))
            for j in range(n):
                lu.store(pi * n + j, val=L_tri.load(i * n + j))
                d.store(i * n + j, val=D_work.load(i * n + j))
    else:
        for i in range(n):
            var ri = n - 1 - i
            var pi = n - 1 - Int(perm_work.load(ri))
            perm.store(i, val=Int64(pi))
            for j in range(n):
                var rj = n - 1 - j
                lu.store(pi * n + j, val=L_tri.load(ri * n + rj))
                d.store(i * n + j, val=D_work.load(ri * n + rj))

    return lu^, d^, perm^


def polar[
    dtype: DType
](A: NDArray[dtype], side: String = "right") raises -> Tuple[
    NDArray[dtype], NDArray[dtype]
]:
    """Compute the polar decomposition of a matrix.

    Computes `(u, p)` via the thin SVD (Higham, 1986):
    - If `side == "right"` (default): `A == u @ p`, where `u` has shape
      `(m, n)` with orthonormal rows or columns, and `p` has shape `(n, n)`
      and is symmetric positive semi-definite.
    - If `side == "left"`: `A == p @ u`, where `u` has shape `(m, n)` with
      orthonormal rows or columns, and `p` has shape `(m, m)` and is
      symmetric positive semi-definite.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Input matrix of shape `(m, n)`.
        side: Decomposition side, either `"right"` (default) or `"left"`.

    Returns:
        A tuple `(u, p)` containing the orthogonal/unitary factor `u` and
        the symmetric positive semi-definite factor `p`.

    Raises:
        Error: If `A` is not 2-dimensional, `side` is not `"right"` or
            `"left"`, entries are non-finite, or the underlying SVD fails.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [polar]: dtype must be floating-point"

    if A.ndim != 2:
        raise Error(
            NumojoError(
                category="shape",
                message="The array is not 2-dimensional!",
                location="polar",
            )
        )
    if side != "right" and side != "left":
        raise Error("SciJo [polar]: side must be 'right' or 'left'")

    var m = A.shape[0]
    var n = A.shape[1]
    if m == 0 or n == 0:
        var p_dim = n if side == "right" else m
        return (
            zeros[dtype](Shape(m, n)),
            zeros[dtype](Shape(p_dim, p_dim)),
        )

    var result = _svd[dtype](A)
    var U_svd = result[0].copy()
    var s = result[1].copy()
    var Vt_svd = result[2].copy()
    var k = len(s)

    # Complete any zero-norm columns of `U_svd` (produced by `svd` for zero
    # singular values) to an orthonormal basis via modified Gram-Schmidt so
    # `U = U_svd @ Vt_svd` is strictly orthogonal/semi-orthogonal even for
    # rank-deficient matrices, without affecting `U @ P == A` or `P @ U == A`.
    for r in range(k):
        var col_norm_sq: Scalar[dtype] = 0.0
        for i in range(m):
            var v = U_svd.load(i * k + r)
            col_norm_sq += v * v
        if col_norm_sq > Scalar[dtype](1e-24):
            continue
        for cand in range(m):
            var vec = zeros[dtype](Shape(m))
            vec.store(cand, val=Scalar[dtype](1.0))
            for _ in range(2):
                for prev in range(k):
                    if prev == r:
                        continue
                    var dot: Scalar[dtype] = 0.0
                    for i in range(m):
                        dot += U_svd.load(i * k + prev) * vec.load(i)
                    for i in range(m):
                        vec.store(
                            i, val=vec.load(i) - dot * U_svd.load(i * k + prev)
                        )
            var nrm_sq: Scalar[dtype] = 0.0
            for i in range(m):
                var vi = vec.load(i)
                nrm_sq += vi * vi
            if nrm_sq > Scalar[dtype](1e-12):
                var inv_nrm = Scalar[dtype](1.0) / sqrt(nrm_sq)
                for i in range(m):
                    U_svd.store(i * k + r, val=vec.load(i) * inv_nrm)
                break

    # U = U_svd @ Vt_svd, shape (m, n).
    var U = zeros[dtype](Shape(m, n))
    for i in range(m):
        for j in range(n):
            var acc: Scalar[dtype] = 0.0
            for r in range(k):
                acc += U_svd.load(i * k + r) * Vt_svd.load(r * n + j)
            U.store(i * n + j, val=acc)

    if side == "right":
        # P = V_svd @ diag(s) @ Vt_svd, shape (n, n), filled symmetrically.
        var P = zeros[dtype](Shape(n, n))
        for i in range(n):
            for j in range(i + 1):
                var acc: Scalar[dtype] = 0.0
                for r in range(k):
                    acc += (
                        s.load(r)
                        * Vt_svd.load(r * n + i)
                        * Vt_svd.load(r * n + j)
                    )
                P.store(i * n + j, val=acc)
                P.store(j * n + i, val=acc)
        return U^, P^

    # side == "left": P = U_svd @ diag(s) @ U_svd.T, shape (m, m).
    var P = zeros[dtype](Shape(m, m))
    for i in range(m):
        for j in range(i + 1):
            var acc: Scalar[dtype] = 0.0
            for r in range(k):
                acc += s.load(r) * U_svd.load(i * k + r) * U_svd.load(j * k + r)
            P.store(i * m + j, val=acc)
            P.store(j * m + i, val=acc)
    return U^, P^


def slogdet[
    dtype: DType
](A: NDArray[dtype]) raises -> Tuple[Scalar[dtype], Scalar[dtype]]:
    """Compute the sign and natural logarithm of the determinant of a matrix.

    Returns `(sign, logabsdet)` such that `det(A) == sign * exp(logabsdet)`.
    Uses partial-pivoting LU elimination directly, accumulating the sign
    from row swaps and pivot signs and summing `log(|U[i, i]|)` to avoid
    overflow and underflow.

    For an empty `(0, 0)` matrix, returns `(1.0, 0.0)`. For a singular
    matrix, returns `(0.0, -inf)`.

    Parameters:
        dtype: Floating-point data type of the input matrix and outputs.

    Args:
        A: Square input matrix of shape `(n, n)`.

    Returns:
        A tuple `(sign, logabsdet)` of scalars of type `Scalar[dtype]`.

    Raises:
        Error: If `A` is not a square 2-D matrix or contains non-finite
            entries.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [slogdet]: dtype must be floating-point"

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise Error(
            NumojoError(
                category="shape",
                message="A must be a square 2-dimensional matrix!",
                location="slogdet",
            )
        )

    var n = A.shape[0]
    if n == 0:
        return Scalar[dtype](1.0), Scalar[dtype](0.0)

    var U = zeros[dtype](Shape(n, n))
    for i in range(n):
        for j in range(n):
            var v = A.item(i, j)
            if not isfinite(v):
                raise Error("SciJo [slogdet]: matrix entries must be finite")
            U.store(i * n + j, val=v)

    var sign: Scalar[dtype] = 1.0
    var logabsdet: Scalar[dtype] = 0.0

    for k in range(n):
        var pivot = k
        var max_abs = abs(U.load(k * n + k))
        for i in range(k + 1, n):
            var cand = abs(U.load(i * n + k))
            if cand > max_abs:
                max_abs = cand
                pivot = i

        if max_abs == 0:
            return Scalar[dtype](0.0), -inf[dtype]()

        if pivot != k:
            for j in range(k, n):
                var tmp = U.load(k * n + j)
                U.store(k * n + j, val=U.load(pivot * n + j))
                U.store(pivot * n + j, val=tmp)
            sign = -sign

        var diag = U.load(k * n + k)
        if diag < 0:
            sign = -sign
        logabsdet += log(abs(diag))

        for i in range(k + 1, n):
            var factor = U.load(i * n + k) / diag
            for j in range(k + 1, n):
                U.store(
                    i * n + j,
                    val=U.load(i * n + j) - factor * U.load(k * n + j),
                )

    return sign, logabsdet
