# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Extended Linear System and Eigenvalue Solvers (`scijo.linalg.solvers_ext`)
============================================================================
Reusable factor-and-solve routines, banded linear solvers, and symmetric-
definite generalized eigenvalue solvers built on SciJo and NuMojo primitives.

Available Functions
--------------------
- `lu_factor`              — Packed LU factorization with partial pivoting.
- `lu_solve`               — Solve `A x = b` or `A^T x = b` from `lu_factor`.
- `cho_factor`             — Cholesky factor paired with triangle flag.
- `cho_solve`              — Solve `A x = b` from `cho_factor`.
- `solve_banded`           — Banded linear solver with partial pivoting.
- `eigh_generalized`       — Generalized symmetric-definite eigensolver.
- `eigvalsh_generalized`   — Eigenvalues of symmetric-definite `A v = lambda B v`.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core.error import NumojoError
from numojo.core.ndarray import NDArray
from numojo.core.type_aliases import Shape
from numojo.routines.creation import zeros
from numojo.routines.manipulation import transpose

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.linalg.decompositions import cholesky
from scijo.linalg.eigen import eigh
from scijo.linalg.solving import solve_triangular


# ===----------------------------------------------------------------------=== #
# Internal validation helpers
# ===----------------------------------------------------------------------=== #


def _check_square_2d[dtype: DType](A: NDArray[dtype], location: String) raises:
    """Raise unless `A` is a square 2-D matrix."""
    if A.ndim != 2:
        raise Error(
            NumojoError(
                category="shape",
                message="The array is not 2-dimensional!",
                location=location,
            )
        )
    if A.shape[0] != A.shape[1]:
        raise Error(
            NumojoError(
                category="shape",
                message="The matrix is not square!",
                location=location,
            )
        )


def _check_rhs[
    dtype: DType
](b: NDArray[dtype], n: Int, location: String) raises:
    """Raise unless `b` is 1-D or 2-D with leading dimension `n`."""
    if (b.ndim != 1 and b.ndim != 2) or b.shape[0] != n:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "b must be a 1-D or 2-D array with leading dimension"
                    " matching A!"
                ),
                location=location,
            )
        )


def _check_finite_2d[dtype: DType](A: NDArray[dtype], location: String) raises:
    """Raise if any entry of 2-D matrix `A` is nonfinite."""
    var rows = A.shape[0]
    var cols = A.shape[1]
    for i in range(rows):
        for j in range(cols):
            if not isfinite(A.item(i, j)):
                raise Error(
                    "SciJo [" + location + "]: matrix entries must be finite"
                )


def _check_finite_rhs[dtype: DType](b: NDArray[dtype], location: String) raises:
    """Raise if any entry of 1-D or 2-D array `b` is nonfinite."""
    if b.ndim == 1:
        var n = b.shape[0]
        for i in range(n):
            if not isfinite(b.item(i)):
                raise Error(
                    "SciJo [" + location + "]: rhs entries must be finite"
                )
    else:
        var rows = b.shape[0]
        var cols = b.shape[1]
        for i in range(rows):
            for j in range(cols):
                if not isfinite(b.item(i, j)):
                    raise Error(
                        "SciJo [" + location + "]: rhs entries must be finite"
                    )


def _copy_rhs_to_2d[dtype: DType](b: NDArray[dtype]) raises -> NDArray[dtype]:
    """Copy a 1-D or 2-D right-hand side into a contiguous 2-D array."""
    var n = b.shape[0]
    if b.ndim == 1:
        var out = zeros[dtype](Shape(n, 1))
        for i in range(n):
            out.store(i, val=b.item(i))
        return out^
    var nrhs = b.shape[1]
    var out = zeros[dtype](Shape(n, nrhs))
    for i in range(n):
        for j in range(nrhs):
            out.store(i * nrhs + j, val=b.item(i, j))
    return out^


# ===----------------------------------------------------------------------=== #
# Packed LU factor / solve
# ===----------------------------------------------------------------------=== #


def lu_factor[
    dtype: DType
](A: NDArray[dtype]) raises -> Tuple[NDArray[dtype], NDArray[DType.int64]]:
    """Compute a packed LU factorization with partial pivoting.

    Factors a square matrix `A` into `P @ L @ U` using Gaussian elimination
    with partial pivoting (standard LAPACK packed storage convention, as
    exposed by `scipy.linalg.lu_factor`).

    The returned matrix `lu` stores `U` on and above the main diagonal and
    the multipliers of `L` strictly below the main diagonal (the unit
    diagonal of `L` is implicit). The pivot vector `piv` records
    sequential row swaps: at step `k`, row `k` was swapped with row
    `piv[k]`.

    Zero pivots are left in place without raising so that callers can
    inspect the factor; `lu_solve` raises if a diagonal entry of `U` is
    zero.

    Parameters:
        dtype: Data type of the input and factor matrices.

    Args:
        A: Square matrix of shape `(n, n)`.

    Returns:
        A tuple `(lu, piv)` where `lu` has shape `(n, n)` and `piv` is a
        1-D `int64` array of shape `(n,)`.

    Raises:
        Error: If `A` is not a square 2-D matrix or contains nonfinite
            entries.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [lu_factor]: dtype must be floating-point"
    _check_square_2d[dtype](A, "lu_factor")
    _check_finite_2d[dtype](A, "lu_factor")

    var n = A.shape[0]
    var lu = zeros[dtype](Shape(n, n))
    for i in range(n):
        for j in range(n):
            lu.store(i * n + j, val=A.item(i, j))

    var piv = zeros[DType.int64](Shape(n))
    for k in range(n):
        var p = k
        var max_abs = abs(lu.load(k * n + k))
        for i in range(k + 1, n):
            var cand = abs(lu.load(i * n + k))
            if cand > max_abs:
                max_abs = cand
                p = i

        piv.store(k, val=Int64(p))
        if p != k:
            # Swap full rows so earlier L multipliers stay aligned with piv.
            for j in range(n):
                var tmp = lu.load(k * n + j)
                lu.store(k * n + j, val=lu.load(p * n + j))
                lu.store(p * n + j, val=tmp)

        var pivot = lu.load(k * n + k)
        if pivot != 0:
            for i in range(k + 1, n):
                var factor = lu.load(i * n + k) / pivot
                lu.store(i * n + k, val=factor)
                for j in range(k + 1, n):
                    lu.store(
                        i * n + j,
                        val=lu.load(i * n + j) - factor * lu.load(k * n + j),
                    )

    return lu^, piv^


def lu_solve[
    dtype: DType
](
    lu_and_piv: Tuple[NDArray[dtype], NDArray[DType.int64]],
    b: NDArray[dtype],
    trans: Int = 0,
) raises -> NDArray[dtype]:
    """Solve `A x = b` or `A^T x = b` using a packed LU factorization.

    Consumes the `(lu, piv)` pair returned by `lu_factor`. When
    `trans == 0`, solves `A x = b` via `L U x = P b`. When `trans == 1`,
    solves `A^T x = b` via `U^T L^T P x = b`.

    Parameters:
        dtype: Data type of the factor and right-hand side.

    Args:
        lu_and_piv: Tuple `(lu, piv)` produced by `lu_factor`.
        b: Right-hand side of shape `(n,)` or `(n, nrhs)`.
        trans: System selector: `0` for `A x = b` (default), `1` for
            `A^T x = b`.

    Returns:
        The solution `x`, matching the shape of `b`.

    Raises:
        Error: If `lu` is not a square 2-D matrix, `piv` is not a 1-D
            array of length `n` with in-range indices, `b` has an invalid
            shape, `trans` is not `0` or `1`, inputs contain nonfinite
            values, or a diagonal entry of `U` is zero.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [lu_solve]: dtype must be floating-point"
    if trans != 0 and trans != 1:
        raise Error("SciJo [lu_solve]: trans must be 0 or 1")

    ref lu = lu_and_piv[0]
    ref piv = lu_and_piv[1]

    _check_square_2d[dtype](lu, "lu_solve")
    var n = lu.shape[0]
    if piv.ndim != 1 or piv.shape[0] != n:
        raise Error(
            NumojoError(
                category="shape",
                message="piv must be a 1-D array with length matching lu!",
                location="lu_solve",
            )
        )
    _check_rhs[dtype](b, n, "lu_solve")
    _check_finite_2d[dtype](lu, "lu_solve")
    _check_finite_rhs[dtype](b, "lu_solve")

    for i in range(n):
        var p = Int(piv.item(i))
        if p < 0 or p >= n:
            raise Error("SciJo [lu_solve]: pivot index out of bounds")
        if lu.item(i, i) == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message=(
                        "Matrix is singular because a diagonal element of U is"
                        " zero!"
                    ),
                    location="lu_solve",
                )
            )

    var b_was_1d = b.ndim == 1
    var nrhs = 1 if b_was_1d else b.shape[1]
    if n == 0:
        if b_was_1d:
            return zeros[dtype](Shape(0))
        return zeros[dtype](Shape(0, nrhs))

    var x = _copy_rhs_to_2d[dtype](b)

    if trans == 0:
        # Apply P: forward sequence of row swaps from piv.
        for k in range(n):
            var p = Int(piv.item(k))
            if p != k:
                for col in range(nrhs):
                    var tmp = x.load(k * nrhs + col)
                    x.store(k * nrhs + col, val=x.load(p * nrhs + col))
                    x.store(p * nrhs + col, val=tmp)

        # Forward substitution: solve L y = P b (unit diagonal).
        for col in range(nrhs):
            for i in range(n):
                var acc = x.load(i * nrhs + col)
                for j in range(i):
                    acc -= lu.item(i, j) * x.load(j * nrhs + col)
                x.store(i * nrhs + col, val=acc)

        # Back substitution: solve U x = y.
        for col in range(nrhs):
            for i in range(n - 1, -1, -1):
                var acc = x.load(i * nrhs + col)
                for j in range(i + 1, n):
                    acc -= lu.item(i, j) * x.load(j * nrhs + col)
                x.store(i * nrhs + col, val=acc / lu.item(i, i))
    else:
        # Forward substitution: solve U^T y = b.
        for col in range(nrhs):
            for i in range(n):
                var acc = x.load(i * nrhs + col)
                for j in range(i):
                    acc -= lu.item(j, i) * x.load(j * nrhs + col)
                x.store(i * nrhs + col, val=acc / lu.item(i, i))

        # Back substitution: solve L^T z = y (unit diagonal).
        for col in range(nrhs):
            for i in range(n - 1, -1, -1):
                var acc = x.load(i * nrhs + col)
                for j in range(i + 1, n):
                    acc -= lu.item(j, i) * x.load(j * nrhs + col)
                x.store(i * nrhs + col, val=acc)

        # Apply P^T: reverse sequence of row swaps from piv.
        for k in range(n - 1, -1, -1):
            var p = Int(piv.item(k))
            if p != k:
                for col in range(nrhs):
                    var tmp = x.load(k * nrhs + col)
                    x.store(k * nrhs + col, val=x.load(p * nrhs + col))
                    x.store(p * nrhs + col, val=tmp)

    if b_was_1d:
        return x.reshape(Shape(n))
    return x^


# ===----------------------------------------------------------------------=== #
# Cholesky factor / solve
# ===----------------------------------------------------------------------=== #


def cho_factor[
    dtype: DType
](A: NDArray[dtype], lower: Bool = True) raises -> Tuple[NDArray[dtype], Bool]:
    """Compute the Cholesky factor of a symmetric positive-definite matrix.

    Returns `(c, lower)` ready to be passed directly to `cho_solve`,
    mirroring `scipy.linalg.cho_factor`.

    Parameters:
        dtype: Data type of the input and factor matrices.

    Args:
        A: Symmetric positive-definite matrix of shape `(n, n)`.
        lower: If `True` (default), return lower-triangular factor `L`
            such that `A == L @ L.T`. If `False`, return upper-triangular
            factor `U` such that `A == U.T @ U`.

    Returns:
        A tuple `(c, lower)` containing the Cholesky factor and the
        triangle flag.

    Raises:
        Error: If `A` is not a square 2-D matrix, contains nonfinite
            entries, or is not positive-definite.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [cho_factor]: dtype must be floating-point"
    _check_square_2d[dtype](A, "cho_factor")
    _check_finite_2d[dtype](A, "cho_factor")

    var n = A.shape[0]
    if n == 0:
        return zeros[dtype](Shape(0, 0)), lower

    var c = cholesky[dtype](A, lower=lower)
    for i in range(n):
        var diag = c.item(i, i)
        if not isfinite(diag) or diag <= 0:
            raise Error("SciJo [cho_factor]: matrix is not positive-definite")
    return c^, lower


def cho_solve[
    dtype: DType
](
    c_and_lower: Tuple[NDArray[dtype], Bool], b: NDArray[dtype]
) raises -> NDArray[dtype]:
    """Solve `A x = b` using a Cholesky factorization from `cho_factor`.

    Solves `L y = b`, `L^T x = y` when `lower=True`, or `U^T y = b`,
    `U x = y` when `lower=False`, using `solve_triangular`.

    Parameters:
        dtype: Data type of the factor and right-hand side.

    Args:
        c_and_lower: Tuple `(c, lower)` returned by `cho_factor`.
        b: Right-hand side of shape `(n,)` or `(n, nrhs)`.

    Returns:
        The solution `x`, matching the shape of `b`.

    Raises:
        Error: If `c` is not a square 2-D matrix, `b` has an invalid
            shape, relevant entries are nonfinite, or `c` has a zero
            diagonal element.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [cho_solve]: dtype must be floating-point"
    ref c = c_and_lower[0]
    var lower = c_and_lower[1]

    _check_square_2d[dtype](c, "cho_solve")
    var n = c.shape[0]
    _check_rhs[dtype](b, n, "cho_solve")

    if lower:
        for i in range(n):
            for j in range(i + 1):
                if not isfinite(c.item(i, j)):
                    raise Error(
                        "SciJo [cho_solve]: factor entries must be finite"
                    )
    else:
        for i in range(n):
            for j in range(i, n):
                if not isfinite(c.item(i, j)):
                    raise Error(
                        "SciJo [cho_solve]: factor entries must be finite"
                    )
    _check_finite_rhs[dtype](b, "cho_solve")

    if n == 0:
        if b.ndim == 1:
            return zeros[dtype](Shape(0))
        return zeros[dtype](Shape(0, b.shape[1]))

    if lower:
        var y = solve_triangular[dtype](c, b, lower=True)
        return solve_triangular[dtype](transpose(c), y, lower=False)
    var y = solve_triangular[dtype](transpose(c), b, lower=True)
    return solve_triangular[dtype](c, y, lower=False)


# ===----------------------------------------------------------------------=== #
# Banded linear solver
# ===----------------------------------------------------------------------=== #


def solve_banded[
    dtype: DType
](
    l_and_u: Tuple[Int, Int],
    ab: NDArray[dtype],
    b: NDArray[dtype],
) raises -> NDArray[dtype]:
    """Solve a banded linear system `A x = b`.

    Uses SciPy's matrix ordered band format: `l_and_u = (l, u)` where `l`
    is the number of lower diagonals and `u` is the number of upper
    diagonals, and `ab` has shape `(l + u + 1, n)` with
    `ab[u + i - j, j] == A[i, j]`.

    Performs banded Gaussian elimination with partial pivoting inside a
    `(2 * l + u + 1, n)` work band to accommodate pivoting fill-in without
    ever allocating a dense `(n, n)` matrix. Out-of-band padding entries in
    `ab` are ignored.

    Parameters:
        dtype: Data type of the band matrix and right-hand side.

    Args:
        l_and_u: Tuple `(l, u)` of nonnegative lower and upper bandwidths.
        ab: Banded matrix of shape `(l + u + 1, n)`.
        b: Right-hand side of shape `(n,)` or `(n, nrhs)`.

    Returns:
        The solution `x`, matching the shape of `b`.

    Raises:
        Error: If `l < 0` or `u < 0`, `ab` is not 2-D with shape
            `(l + u + 1, n)`, `b` has an invalid shape, in-band entries of
            `ab` or entries of `b` are nonfinite, or a zero pivot is
            encountered.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [solve_banded]: dtype must be floating-point"
    var l = l_and_u[0]
    var u = l_and_u[1]
    if l < 0 or u < 0:
        raise Error("SciJo [solve_banded]: bandwidths l and u must be >= 0")

    if ab.ndim != 2 or ab.shape[0] != l + u + 1:
        raise Error(
            NumojoError(
                category="shape",
                message="ab must be 2-D with shape (l + u + 1, n)!",
                location="solve_banded",
            )
        )

    var n = ab.shape[1]
    _check_rhs[dtype](b, n, "solve_banded")
    _check_finite_rhs[dtype](b, "solve_banded")

    var b_was_1d = b.ndim == 1
    var nrhs = 1 if b_was_1d else b.shape[1]
    if n == 0:
        if b_was_1d:
            return zeros[dtype](Shape(0))
        return zeros[dtype](Shape(0, nrhs))

    # Copy only in-band entries into a (2*l + u + 1, n) work band where
    # entry (i, j) lives at work[diag + i - j, j] with diag = l + u.
    var work_rows = 2 * l + u + 1
    var diag = l + u
    var work = zeros[dtype](Shape(work_rows, n))
    for j in range(n):
        var i_start = max(0, j - u)
        var i_end = min(n, j + l + 1)
        for i in range(i_start, i_end):
            var val = ab.item(u + i - j, j)
            if not isfinite(val):
                raise Error(
                    "SciJo [solve_banded]: in-band entries of ab must be finite"
                )
            work.store((diag + i - j) * n + j, val=val)

    var x = _copy_rhs_to_2d[dtype](b)

    # Banded Gaussian elimination with partial pivoting.
    for k in range(n):
        var last_row = min(n - 1, k + l)
        var last_col = min(n - 1, k + l + u)

        var p = k
        var max_abs = abs(work.load(diag * n + k))
        for i in range(k + 1, last_row + 1):
            var cand = abs(work.load((diag + i - k) * n + k))
            if cand > max_abs:
                max_abs = cand
                p = i

        if max_abs == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="Banded matrix is singular!",
                    location="solve_banded",
                )
            )

        if p != k:
            for j in range(k, last_col + 1):
                var idx_k = (diag + k - j) * n + j
                var idx_p = (diag + p - j) * n + j
                var tmp = work.load(idx_k)
                work.store(idx_k, val=work.load(idx_p))
                work.store(idx_p, val=tmp)
            for col in range(nrhs):
                var tmp_b = x.load(k * nrhs + col)
                x.store(k * nrhs + col, val=x.load(p * nrhs + col))
                x.store(p * nrhs + col, val=tmp_b)

        var pivot = work.load(diag * n + k)
        for i in range(k + 1, last_row + 1):
            var factor = work.load((diag + i - k) * n + k) / pivot
            work.store((diag + i - k) * n + k, val=Scalar[dtype](0))
            if factor == 0:
                continue
            for j in range(k + 1, last_col + 1):
                var idx_i = (diag + i - j) * n + j
                var idx_k = (diag + k - j) * n + j
                work.store(
                    idx_i, val=work.load(idx_i) - factor * work.load(idx_k)
                )
            for col in range(nrhs):
                x.store(
                    i * nrhs + col,
                    val=x.load(i * nrhs + col)
                    - factor * x.load(k * nrhs + col),
                )

    # Back substitution within the pivoted upper band (width <= l + u).
    for k in range(n - 1, -1, -1):
        var piv = work.load(diag * n + k)
        if piv == 0:
            raise Error(
                NumojoError(
                    category="value",
                    message="Banded matrix is singular!",
                    location="solve_banded",
                )
            )
        var col_end = min(n, k + l + u + 1)
        for col in range(nrhs):
            var acc = x.load(k * nrhs + col)
            for j in range(k + 1, col_end):
                acc -= work.load((diag + k - j) * n + j) * x.load(
                    j * nrhs + col
                )
            x.store(k * nrhs + col, val=acc / piv)

    if b_was_1d:
        return x.reshape(Shape(n))
    return x^


# ===----------------------------------------------------------------------=== #
# Generalized symmetric-definite eigenvalue solver
# ===----------------------------------------------------------------------=== #


def _symmetrize_from_triangle[
    dtype: DType
](M: NDArray[dtype], lower: Bool, location: String) raises -> NDArray[dtype]:
    """Build a finite symmetric copy of `M` reading only the chosen triangle."""
    var n = M.shape[0]
    var out = zeros[dtype](Shape(n, n))
    if lower:
        for i in range(n):
            for j in range(i + 1):
                var value = M.item(i, j)
                if not isfinite(value):
                    raise Error(
                        "SciJo ["
                        + location
                        + "]: matrix entries must be finite"
                    )
                out.store(i * n + j, val=value)
                out.store(j * n + i, val=value)
    else:
        for i in range(n):
            for j in range(i, n):
                var value = M.item(i, j)
                if not isfinite(value):
                    raise Error(
                        "SciJo ["
                        + location
                        + "]: matrix entries must be finite"
                    )
                out.store(i * n + j, val=value)
                out.store(j * n + i, val=value)
    return out^


def eigh_generalized[
    dtype: DType
](
    A: NDArray[dtype],
    B: NDArray[dtype],
    lower: Bool = True,
    tol: Scalar[dtype] = 1e-12,
    maxsweeps: Int = 100,
) raises -> Tuple[NDArray[dtype], NDArray[dtype]]:
    """Solve the generalized symmetric-definite eigenvalue problem.

    Computes eigenvalues `w` (ascending) and eigenvectors `v` (as columns)
    satisfying `A @ v[:, i] == w[i] * B @ v[:, i]`, normalized so that
    `v.T @ B @ v == I`.

    Reduces the problem via the Cholesky factorization `B = L @ L.T`,
    forms the symmetric matrix `C = L^{-1} @ A @ L^{-T}` using triangular
    solves, solves `C @ y = lambda * y` with `eigh`, and back-transforms
    `v = L^{-T} @ y`.

    Only the triangle selected by `lower` is read from `A` and `B`.

    Parameters:
        dtype: Data type of the input and output matrices.

    Args:
        A: Symmetric matrix of shape `(n, n)`.
        B: Symmetric positive-definite matrix of shape `(n, n)`.
        lower: If `True` (default), read the lower triangles of `A` and
            `B`. If `False`, read their upper triangles.
        tol: Finite positive tolerance forwarded to `eigh`.
        maxsweeps: Positive maximum number of Jacobi sweeps forwarded to
            `eigh`.

    Returns:
        A tuple `(w, v)` with ascending eigenvalues `w` of shape `(n,)` and
        `B`-orthonormal eigenvectors as columns of `v` of shape `(n, n)`.

    Raises:
        Error: If `A` or `B` is not 2-D, square, or matching in shape; if
            any entry read is nonfinite; if `B` is not positive-definite;
            or if `eigh` rejects `tol`/`maxsweeps` or fails to converge.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [eigh_generalized]: dtype must be floating-point"
    _check_square_2d[dtype](A, "eigh_generalized")
    _check_square_2d[dtype](B, "eigh_generalized")

    var n = A.shape[0]
    if B.shape[0] != n:
        raise Error(
            NumojoError(
                category="shape",
                message="A and B must have the same shape!",
                location="eigh_generalized",
            )
        )

    if maxsweeps <= 0:
        raise Error("SciJo [eigh_generalized]: maxsweeps must be positive")
    if not isfinite(tol) or tol <= 0:
        raise Error("SciJo [eigh_generalized]: tol must be finite and positive")

    if n == 0:
        return zeros[dtype](Shape(0)), zeros[dtype](Shape(0, 0))

    var A_sym = _symmetrize_from_triangle[dtype](A, lower, "eigh_generalized")
    var B_sym = _symmetrize_from_triangle[dtype](B, lower, "eigh_generalized")

    var L: NDArray[dtype]
    try:
        L = cholesky[dtype](B_sym, lower=True)
    except e:
        raise Error(
            "SciJo [eigh_generalized]: B must be symmetric positive-definite ("
            + String(e)
            + ")"
        )

    for i in range(n):
        var diag = L.item(i, i)
        if not isfinite(diag) or diag <= 0:
            raise Error(
                "SciJo [eigh_generalized]: B must be symmetric"
                " positive-definite"
            )

    # Form C = L^{-1} A L^{-T} using two triangular solves.
    var Z = solve_triangular[dtype](L, A_sym, lower=True)
    var C_raw = transpose(solve_triangular[dtype](L, transpose(Z), lower=True))

    # Symmetrize C explicitly to remove floating-point asymmetry.
    var C = zeros[dtype](Shape(n, n))
    var half = Scalar[dtype](0.5)
    for i in range(n):
        for j in range(i + 1):
            var avg = (C_raw.item(i, j) + C_raw.item(j, i)) * half
            if not isfinite(avg):
                raise Error(
                    "SciJo [eigh_generalized]: reduced matrix C is nonfinite"
                )
            C.store(i * n + j, val=avg)
            C.store(j * n + i, val=avg)

    var eig_res = eigh[dtype](C, lower=lower, tol=tol, maxsweeps=maxsweeps)
    var w = eig_res[0].copy()
    var y = eig_res[1].copy()

    # Back-transform v = L^{-T} y so that v.T @ B @ v == I.
    var v = solve_triangular[dtype](transpose(L), y, lower=False)
    return w^, v^


def eigvalsh_generalized[
    dtype: DType
](
    A: NDArray[dtype],
    B: NDArray[dtype],
    lower: Bool = True,
    tol: Scalar[dtype] = 1e-12,
    maxsweeps: Int = 100,
) raises -> NDArray[dtype]:
    """Compute eigenvalues of the generalized symmetric-definite problem.

    Computes the ascending eigenvalues `w` of `A @ v = w * B @ v` for
    symmetric `A` and symmetric positive-definite `B`, equivalent to
    `eigh_generalized(A, B, lower, tol, maxsweeps)[0]`.

    Parameters:
        dtype: Data type of the input and output arrays.

    Args:
        A: Symmetric matrix of shape `(n, n)`.
        B: Symmetric positive-definite matrix of shape `(n, n)`.
        lower: If `True` (default), read the lower triangles of `A` and
            `B`. If `False`, read their upper triangles.
        tol: Finite positive tolerance forwarded to `eigh`.
        maxsweeps: Positive maximum number of Jacobi sweeps forwarded to
            `eigh`.

    Returns:
        Ascending eigenvalues `w` of shape `(n,)`.

    Raises:
        Error: If `A` or `B` is not 2-D, square, or matching in shape; if
            any entry read is nonfinite; if `B` is not positive-definite;
            or if `eigh` rejects `tol`/`maxsweeps` or fails to converge.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [eigvalsh_generalized]: dtype must be floating-point"
    var result = eigh_generalized[dtype](A, B, lower, tol, maxsweeps)
    return result[0].copy()
