# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Matrix Control Equations (`scijo.linalg.control`)
===================================================
Linear matrix equation and algebraic Riccati equation solvers matching
SciPy conventions.

Functions:
- `solve_sylvester`           — Continuous-time Sylvester equation
                                `A @ X + X @ B = Q`.
- `solve_continuous_lyapunov` — Continuous-time Lyapunov equation
                                `A @ X + X @ A.T = Q`.
- `solve_discrete_lyapunov`   — Discrete-time Lyapunov (Stein) equation
                                `A @ X @ A.T - X + Q = 0`.
- `solve_continuous_are`      — Continuous-time algebraic Riccati equation
                                `A.T @ X + X @ A - X @ B @ inv(R) @ B.T @ X + Q = 0`.
- `solve_discrete_are`        — Discrete-time algebraic Riccati equation
                                `A.T @ X @ A - X - A.T @ X @ B @ inv(R + B.T @ X @ B) @ B.T @ X @ A + Q = 0`.

References:
- Bartels & Stewart (1972), *Algorithm 432: Solution of the matrix equation
  AX + XB = C*, Communications of the ACM.
- Laub (1979), *A Schur method for solving algebraic Riccati equations*,
  IEEE Transactions on Automatic Control.
- Bai & Demmel (1993), *On swapping diagonal blocks in real Schur form*,
  Linear Algebra and its Applications.
- Chu, Fan, Lin & Wang (2004), *Structure-preserving algorithms for periodic
  discrete-time algebraic Riccati equations*, International Journal of Control.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite, sqrt

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.error import NumojoError
from numojo.core.ndarray import NDArray
from numojo.routines.creation import eye, zeros
from numojo.routines.linalg.products import matmul
from numojo.routines.manipulation import transpose

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .schur import _standardize_2x2, schur
from .solvers_ext import lu_factor, lu_solve


# ===----------------------------------------------------------------------=== #
# Internal helpers
# ===----------------------------------------------------------------------=== #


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


def _check_2d_square[
    dtype: DType
](A: NDArray[dtype], name: String, location: String) raises -> Int:
    """Validate that `A` is 2-D, square, and finite, returning its size."""
    if A.ndim != 2:
        raise Error(
            NumojoError(
                category="shape",
                message=name + " must be a 2-dimensional array!",
                location=location,
            )
        )
    if A.shape[0] != A.shape[1]:
        raise Error(
            NumojoError(
                category="shape",
                message=name + " must be a square matrix!",
                location=location,
            )
        )
    var n = A.shape[0]
    for i in range(n):
        for j in range(n):
            if not isfinite(A.item(i, j)):
                raise Error(
                    "SciJo ["
                    + location
                    + "]: "
                    + name
                    + " entries must be finite"
                )
    return n


def _check_2d_shape[
    dtype: DType
](
    M: NDArray[dtype],
    rows: Int,
    cols: Int,
    name: String,
    location: String,
) raises:
    """Validate that `M` is 2-D with shape `(rows, cols)` and finite."""
    if M.ndim != 2 or M.shape[0] != rows or M.shape[1] != cols:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    name
                    + " must be a 2-D array with shape ("
                    + String(rows)
                    + ", "
                    + String(cols)
                    + ")!"
                ),
                location=location,
            )
        )
    for i in range(rows):
        for j in range(cols):
            if not isfinite(M.item(i, j)):
                raise Error(
                    "SciJo ["
                    + location
                    + "]: "
                    + name
                    + " entries must be finite"
                )


def _copy_2d[dtype: DType](A: NDArray[dtype]) raises -> NDArray[dtype]:
    """Return a contiguous row-major copy of a 2-D array."""
    var rows = A.shape[0]
    var cols = A.shape[1]
    var out = zeros[dtype](Shape(rows, cols))
    for i in range(rows):
        for j in range(cols):
            out.store(i * cols + j, val=A.item(i, j))
    return out^


def _symmetrize[dtype: DType](A: NDArray[dtype]) raises -> NDArray[dtype]:
    """Return `0.5 * (A + A.T)` for a square 2-D matrix."""
    var n = A.shape[0]
    var out = zeros[dtype](Shape(n, n))
    var half = Scalar[dtype](0.5)
    for i in range(n):
        for j in range(i + 1):
            var avg = (A.item(i, j) + A.item(j, i)) * half
            out.store(i * n + j, val=avg)
            out.store(j * n + i, val=avg)
    return out^


def _frobenius_norm[dtype: DType](A: NDArray[dtype]) raises -> Scalar[dtype]:
    """Compute the Frobenius norm of a 2-D matrix `A`."""
    var rows = A.shape[0]
    var cols = A.shape[1]
    var max_abs: Scalar[dtype] = 0
    for i in range(rows):
        for j in range(cols):
            var v = abs(A.item(i, j))
            if v > max_abs:
                max_abs = v
    if max_abs == 0:
        return Scalar[dtype](0)
    var acc: Scalar[dtype] = 0
    for i in range(rows):
        for j in range(cols):
            var s = A.item(i, j) / max_abs
            acc += s * s
    return max_abs * sqrt(acc)


def _inf_norm[dtype: DType](A: NDArray[dtype]) raises -> Scalar[dtype]:
    """Compute the matrix infinity norm (maximum absolute row sum)."""
    var rows = A.shape[0]
    var cols = A.shape[1]
    var best: Scalar[dtype] = 0
    for i in range(rows):
        var row_sum: Scalar[dtype] = 0
        for j in range(cols):
            row_sum += abs(A.item(i, j))
        if row_sum > best:
            best = row_sum
    return best


def _schur_blocks[
    dtype: DType
](T: NDArray[dtype], n: Int) raises -> Tuple[List[Int], List[Int]]:
    """Return `(starts, sizes)` of the 1x1 and 2x2 diagonal blocks of `T`."""
    var starts = List[Int]()
    var sizes = List[Int]()
    var idx = 0
    while idx < n:
        starts.append(idx)
        if idx + 1 < n and T.load((idx + 1) * n + idx) != 0:
            sizes.append(2)
            idx += 2
        else:
            sizes.append(1)
            idx += 1
    return starts^, sizes^


def _solve_small[
    dtype: DType
](
    mut mat: List[Scalar[dtype]],
    mut rhs: List[Scalar[dtype]],
    dim: Int,
    sing_tol: Scalar[dtype],
    location: String,
    message: String,
) raises:
    """Solve a small `dim x dim` dense system in place with partial pivoting."""
    for k in range(dim):
        var p = k
        var max_abs = abs(mat[k * dim + k])
        for i in range(k + 1, dim):
            var cand = abs(mat[i * dim + k])
            if cand > max_abs:
                max_abs = cand
                p = i

        if not isfinite(max_abs) or max_abs <= sing_tol:
            raise Error("SciJo [" + location + "]: " + message)

        if p != k:
            for j in range(k, dim):
                var tmp = mat[k * dim + j]
                mat[k * dim + j] = mat[p * dim + j]
                mat[p * dim + j] = tmp
            var tmp_r = rhs[k]
            rhs[k] = rhs[p]
            rhs[p] = tmp_r

        var pivot = mat[k * dim + k]
        for i in range(k + 1, dim):
            var factor = mat[i * dim + k] / pivot
            mat[i * dim + k] = Scalar[dtype](0)
            for j in range(k + 1, dim):
                mat[i * dim + j] -= factor * mat[k * dim + j]
            rhs[i] -= factor * rhs[k]

    for i in range(dim - 1, -1, -1):
        var acc = rhs[i]
        for j in range(i + 1, dim):
            acc -= mat[i * dim + j] * rhs[j]
        rhs[i] = acc / mat[i * dim + i]


def _solve_tiny_sylvester_block[
    dtype: DType
](
    A_blk: List[Scalar[dtype]],
    mb: Int,
    B_blk: List[Scalar[dtype]],
    nb: Int,
    rhs: List[Scalar[dtype]],
    sing_tol: Scalar[dtype],
    location: String,
    message: String,
) raises -> List[Scalar[dtype]]:
    """Solve `A_blk @ Y + Y @ B_blk = rhs` for `mb, nb in {1, 2}`."""
    var dim = mb * nb
    var mat = List[Scalar[dtype]](length=dim * dim, fill=Scalar[dtype](0))
    var rhs_work = List[Scalar[dtype]](length=dim, fill=Scalar[dtype](0))

    for p in range(mb):
        for q in range(nb):
            var row = p * nb + q
            rhs_work[row] = rhs[row]
            for r in range(mb):
                mat[row * dim + r * nb + q] += A_blk[p * mb + r]
            for c in range(nb):
                mat[row * dim + p * nb + c] += B_blk[c * nb + q]

    _solve_small[dtype](mat, rhs_work, dim, sing_tol, location, message)
    return rhs_work^


def _swap_adjacent_schur_blocks[
    dtype: DType
](
    mut T: NDArray[dtype],
    mut U: NDArray[dtype],
    j1: Int,
    n1: Int,
    n2: Int,
    dim: Int,
    eps: Scalar[dtype],
) raises:
    """Swap adjacent diagonal blocks of sizes `n1`, `n2` at `j1` in `(T, U)`.

    Implements direct orthogonal swapping of 1x1 and 2x2 diagonal blocks
    in real Schur form (Bai & Demmel, 1993) via solving the local Sylvester
    equation `T11 @ X - X @ T22 = -T12` and computing an orthogonal basis
    for `col([[X], [I]])` using Householder reflections.
    """
    var nb = n1 + n2
    var j2 = j1 + n1

    # Extract local blocks scaled by their maximum magnitude.
    var diag_max: Scalar[dtype] = 0
    for r in range(n1):
        for c in range(n1):
            var v = abs(T.load((j1 + r) * dim + j1 + c))
            if v > diag_max:
                diag_max = v
    for r in range(n2):
        for c in range(n2):
            var v = abs(T.load((j2 + r) * dim + j2 + c))
            if v > diag_max:
                diag_max = v

    var local_max = diag_max
    for r in range(n1):
        for c in range(n2):
            var v = abs(T.load((j1 + r) * dim + j2 + c))
            if v > local_max:
                local_max = v
    if local_max == 0:
        return

    var T11 = List[Scalar[dtype]](length=n1 * n1, fill=Scalar[dtype](0))
    var minus_T22 = List[Scalar[dtype]](length=n2 * n2, fill=Scalar[dtype](0))
    var minus_T12 = List[Scalar[dtype]](length=n1 * n2, fill=Scalar[dtype](0))

    for r in range(n1):
        for c in range(n1):
            T11[r * n1 + c] = T.load((j1 + r) * dim + j1 + c) / local_max
    for r in range(n2):
        for c in range(n2):
            minus_T22[r * n2 + c] = -T.load((j2 + r) * dim + j2 + c) / local_max
    for r in range(n1):
        for c in range(n2):
            minus_T12[r * n2 + c] = -T.load((j1 + r) * dim + j2 + c) / local_max

    var sing_tol = Scalar[dtype](16) * eps * (diag_max / local_max)
    var X = _solve_tiny_sylvester_block[dtype](
        T11,
        n1,
        minus_T22,
        n2,
        minus_T12,
        sing_tol,
        "solve_continuous_are",
        "Failed to reorder Schur form: adjacent blocks share an eigenvalue",
    )

    # Form M = [[X], [I_{n2}]] of shape (nb, n2) and scale for QR stability.
    var m_max: Scalar[dtype] = 1
    for i in range(n1 * n2):
        var v = abs(X[i])
        if v > m_max:
            m_max = v

    var M = List[Scalar[dtype]](length=nb * n2, fill=Scalar[dtype](0))
    for r in range(n1):
        for c in range(n2):
            M[r * n2 + c] = X[r * n2 + c] / m_max
    for r in range(n2):
        M[(n1 + r) * n2 + r] = Scalar[dtype](1) / m_max

    # Householder QR on M to build full orthogonal Q (nb x nb) whose first
    # n2 columns span col(M).
    var Q = List[Scalar[dtype]](length=nb * nb, fill=Scalar[dtype](0))
    for i in range(nb):
        Q[i * nb + i] = Scalar[dtype](1)

    var v = List[Scalar[dtype]](length=nb, fill=Scalar[dtype](0))
    for k in range(n2):
        var m_len = nb - k
        var s_max: Scalar[dtype] = 0
        for i in range(m_len):
            var val = abs(M[(k + i) * n2 + k])
            if val > s_max:
                s_max = val
        if s_max == 0:
            continue

        var norm_sq: Scalar[dtype] = 0
        for i in range(m_len):
            var u = M[(k + i) * n2 + k] / s_max
            v[i] = u
            norm_sq += u * u

        var norm_u = sqrt(norm_sq)
        var alpha_u = -norm_u if v[0] >= 0 else norm_u
        v[0] -= alpha_u

        var v_norm_sq: Scalar[dtype] = 0
        for i in range(m_len):
            v_norm_sq += v[i] * v[i]
        var v_norm = sqrt(v_norm_sq)
        if v_norm == 0:
            continue
        for i in range(m_len):
            v[i] /= v_norm

        # Left-apply P_k = I - 2 v v^T to M[k:nb, k:n2].
        for j in range(k, n2):
            var dot: Scalar[dtype] = 0
            for i in range(m_len):
                dot += v[i] * M[(k + i) * n2 + j]
            var scale2 = Scalar[dtype](2) * dot
            for i in range(m_len):
                M[(k + i) * n2 + j] -= scale2 * v[i]

        # Right-apply P_k to Q[0:nb, k:nb].
        for i in range(nb):
            var dot: Scalar[dtype] = 0
            for j in range(m_len):
                dot += Q[i * nb + k + j] * v[j]
            var scale2 = Scalar[dtype](2) * dot
            for j in range(m_len):
                Q[i * nb + k + j] -= scale2 * v[j]

    # Left-apply Q^T to T[j1:j1+nb, j1:dim].
    var buf = List[Scalar[dtype]](length=nb, fill=Scalar[dtype](0))
    for j in range(j1, dim):
        for r in range(nb):
            var acc: Scalar[dtype] = 0
            for s in range(nb):
                acc += Q[s * nb + r] * T.load((j1 + s) * dim + j)
            buf[r] = acc
        for r in range(nb):
            T.store((j1 + r) * dim + j, val=buf[r])

    # Right-apply Q to T[0:j1+nb, j1:j1+nb].
    for i in range(j1 + nb):
        for c in range(nb):
            var acc: Scalar[dtype] = 0
            for s in range(nb):
                acc += T.load(i * dim + j1 + s) * Q[s * nb + c]
            buf[c] = acc
        for c in range(nb):
            T.store(i * dim + j1 + c, val=buf[c])

    # Accumulate U[0:dim, j1:j1+nb] := U[0:dim, j1:j1+nb] @ Q.
    for i in range(dim):
        for c in range(nb):
            var acc: Scalar[dtype] = 0
            for s in range(nb):
                acc += U.load(i * dim + j1 + s) * Q[s * nb + c]
            buf[c] = acc
        for c in range(nb):
            U.store(i * dim + j1 + c, val=buf[c])

    # Clean the strictly lower-triangular swapped subblock.
    for r in range(n1):
        for c in range(n2):
            T.store((j1 + n2 + r) * dim + j1 + c, val=Scalar[dtype](0))

    # Re-standardize any moved 2x2 blocks.
    if n2 == 2:
        _standardize_2x2[dtype](T, U, j1, dim)
    if n1 == 2:
        _standardize_2x2[dtype](T, U, j1 + n2, dim)


# ===----------------------------------------------------------------------=== #
# Public API
# ===----------------------------------------------------------------------=== #


def solve_sylvester[
    dtype: DType
](
    A: NDArray[dtype],
    B: NDArray[dtype],
    Q: NDArray[dtype],
) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Solve the continuous-time Sylvester equation `A @ X + X @ B = Q`.

    Uses the Bartels-Stewart algorithm (Bartels & Stewart, 1972): computes
    real Schur decompositions `A = U @ R @ U.T` and `B = V @ S @ V.T` via
    `scijo.linalg.schur.schur`, transforms `C = U.T @ Q @ V`, solves the
    quasi-upper-triangular equation `R @ Y + Y @ S = C` block by block over
    1x1 and 2x2 diagonal blocks, and returns `X = U @ Y @ V.T`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(m, m)`.
        B: Real square matrix of shape `(n, n)`.
        Q: Right-hand side matrix of shape `(m, n)`.

    Returns:
        Solution matrix `X` of shape `(m, n)` satisfying `A @ X + X @ B = Q`.

    Raises:
        Error: If inputs are not 2-D, have incompatible shapes, or contain
            nonfinite entries; if `schur` fails to converge; or if `A` and
            `-B` share an eigenvalue (singular Sylvester operator).
    """
    var m = _check_2d_square[dtype](A, "A", "solve_sylvester")
    var n = _check_2d_square[dtype](B, "B", "solve_sylvester")
    _check_2d_shape[dtype](Q, m, n, "Q", "solve_sylvester")

    if m == 0 or n == 0:
        return zeros[dtype](Shape(m, n))

    var schur_a = schur[dtype](A)
    var R = schur_a[0].copy()
    var U = schur_a[1].copy()

    var schur_b = schur[dtype](B)
    var S = schur_b[0].copy()
    var V = schur_b[1].copy()

    var C = matmul(matmul(transpose(U), Q), V)
    var Y = zeros[dtype](Shape(m, n))

    var r_blocks = _schur_blocks[dtype](R, m)
    var r_starts = r_blocks[0].copy()
    var r_sizes = r_blocks[1].copy()
    var num_r = len(r_starts)

    var s_blocks = _schur_blocks[dtype](S, n)
    var s_starts = s_blocks[0].copy()
    var s_sizes = s_blocks[1].copy()
    var num_s = len(s_starts)

    var scale = _frobenius_norm[dtype](R) + _frobenius_norm[dtype](S)
    if scale == 0:
        raise Error(
            "SciJo [solve_sylvester]: system is singular (A and -B share an"
            " eigenvalue)"
        )
    var sing_tol = Scalar[dtype](max(16, 4 * (m + n))) * _eps[dtype]() * scale

    var a_blk = List[Scalar[dtype]](capacity=4)
    var b_blk = List[Scalar[dtype]](capacity=4)
    var rhs_blk = List[Scalar[dtype]](capacity=4)

    for bi in range(num_r - 1, -1, -1):
        var i0 = r_starts[bi]
        var mb = r_sizes[bi]
        a_blk.clear()
        for p in range(mb):
            for r in range(mb):
                a_blk.append(R.load((i0 + p) * m + i0 + r))

        for bj in range(num_s):
            var j0 = s_starts[bj]
            var nb = s_sizes[bj]
            b_blk.clear()
            for r in range(nb):
                for q in range(nb):
                    b_blk.append(S.load((j0 + r) * n + j0 + q))

            rhs_blk.clear()
            for p in range(mb):
                for q in range(nb):
                    var acc = C.load((i0 + p) * n + j0 + q)
                    for k in range(i0 + mb, m):
                        acc -= R.load((i0 + p) * m + k) * Y.load(k * n + j0 + q)
                    for l in range(j0):
                        acc -= Y.load((i0 + p) * n + l) * S.load(l * n + j0 + q)
                    rhs_blk.append(acc)

            var y_blk = _solve_tiny_sylvester_block[dtype](
                a_blk,
                mb,
                b_blk,
                nb,
                rhs_blk,
                sing_tol,
                "solve_sylvester",
                "system is singular (A and -B share an eigenvalue)",
            )
            for p in range(mb):
                for q in range(nb):
                    Y.store((i0 + p) * n + j0 + q, val=y_blk[p * nb + q])

    return matmul(matmul(U, Y), transpose(V))


def solve_continuous_lyapunov[
    dtype: DType
](
    A: NDArray[dtype],
    Q: NDArray[dtype],
) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Solve the continuous-time Lyapunov equation `A @ X + X @ A.T = Q`.

    Matches `scipy.linalg.solve_continuous_lyapunov(a, q)` using a single
    real Schur decomposition `A = U @ R @ U.T` (Bartels & Stewart, 1972).
    Transforms `C = U.T @ Q @ U`, solves `R @ Y + Y @ R.T = C` block by
    block over 1x1 and 2x2 diagonal blocks, and returns `X = U @ Y @ U.T`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)`.
        Q: Right-hand side square matrix of shape `(n, n)`.

    Returns:
        Solution matrix `X` of shape `(n, n)` satisfying
        `A @ X + X @ A.T = Q`.

    Raises:
        Error: If inputs are not 2-D, square, matching in shape, or finite;
            if `schur` fails to converge; or if `A` and `-A` share an
            eigenvalue (singular Lyapunov operator).
    """
    var n = _check_2d_square[dtype](A, "A", "solve_continuous_lyapunov")
    _check_2d_shape[dtype](Q, n, n, "Q", "solve_continuous_lyapunov")

    if n == 0:
        return zeros[dtype](Shape(0, 0))

    var schur_a = schur[dtype](A)
    var R = schur_a[0].copy()
    var U = schur_a[1].copy()

    var C = matmul(matmul(transpose(U), Q), U)
    var Y = zeros[dtype](Shape(n, n))

    var blocks = _schur_blocks[dtype](R, n)
    var starts = blocks[0].copy()
    var sizes = blocks[1].copy()
    var num_b = len(starts)

    var scale = Scalar[dtype](2) * _frobenius_norm[dtype](R)
    if scale == 0:
        raise Error(
            "SciJo [solve_continuous_lyapunov]: system is singular (A and -A"
            " share an eigenvalue)"
        )
    var sing_tol = Scalar[dtype](max(16, 8 * n)) * _eps[dtype]() * scale

    var a_blk = List[Scalar[dtype]](capacity=4)
    var rt_blk = List[Scalar[dtype]](capacity=4)
    var rhs_blk = List[Scalar[dtype]](capacity=4)

    # R is quasi-upper-triangular and R.T is quasi-lower-triangular, so
    # sweep block rows bottom-to-top and block columns right-to-left.
    for bi in range(num_b - 1, -1, -1):
        var i0 = starts[bi]
        var mb = sizes[bi]
        a_blk.clear()
        for p in range(mb):
            for r in range(mb):
                a_blk.append(R.load((i0 + p) * n + i0 + r))

        for bj in range(num_b - 1, -1, -1):
            var j0 = starts[bj]
            var nb = sizes[bj]
            rt_blk.clear()
            for r in range(nb):
                for q in range(nb):
                    rt_blk.append(R.load((j0 + q) * n + j0 + r))

            rhs_blk.clear()
            for p in range(mb):
                for q in range(nb):
                    var acc = C.load((i0 + p) * n + j0 + q)
                    for k in range(i0 + mb, n):
                        acc -= R.load((i0 + p) * n + k) * Y.load(k * n + j0 + q)
                    for l in range(j0 + nb, n):
                        acc -= Y.load((i0 + p) * n + l) * R.load(
                            (j0 + q) * n + l
                        )
                    rhs_blk.append(acc)

            var y_blk = _solve_tiny_sylvester_block[dtype](
                a_blk,
                mb,
                rt_blk,
                nb,
                rhs_blk,
                sing_tol,
                "solve_continuous_lyapunov",
                "system is singular (A and -A share an eigenvalue)",
            )
            for p in range(mb):
                for q in range(nb):
                    Y.store((i0 + p) * n + j0 + q, val=y_blk[p * nb + q])

    return matmul(matmul(U, Y), transpose(U))


def solve_discrete_lyapunov[
    dtype: DType
](
    A: NDArray[dtype],
    Q: NDArray[dtype],
) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Solve the discrete-time Lyapunov equation `A @ X @ A.T - X + Q = 0`.

    Equivalently solves `X - A @ X @ A.T = Q`, matching
    `scipy.linalg.solve_discrete_lyapunov(a, q)`. Computes the real Schur
    decomposition `A = U @ R @ U.T`, transforms `C = U.T @ Q @ U`, solves
    `Y - R @ Y @ R.T = C` block by block from bottom-right to top-left
    using small 1x1, 2x2, and 4x4 Kronecker systems
    `(I - R_ii ⊗ R_jj) vec(Y_ij) = vec(rhs_ij)`, and returns
    `X = U @ Y @ U.T`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: Real square matrix of shape `(n, n)`.
        Q: Right-hand side square matrix of shape `(n, n)`.

    Returns:
        Solution matrix `X` of shape `(n, n)` satisfying
        `A @ X @ A.T - X + Q = 0`.

    Raises:
        Error: If inputs are not 2-D, square, matching in shape, or finite;
            if `schur` fails to converge; or if any pair of eigenvalues of
            `A` satisfies `lambda_i * lambda_j == 1`.
    """
    var n = _check_2d_square[dtype](A, "A", "solve_discrete_lyapunov")
    _check_2d_shape[dtype](Q, n, n, "Q", "solve_discrete_lyapunov")

    if n == 0:
        return zeros[dtype](Shape(0, 0))

    var schur_a = schur[dtype](A)
    var R = schur_a[0].copy()
    var U = schur_a[1].copy()

    var C = matmul(matmul(transpose(U), Q), U)
    var Y = zeros[dtype](Shape(n, n))
    # Incrementally maintained partial product Y @ R.T for solved blocks.
    var W = zeros[dtype](Shape(n, n))

    var blocks = _schur_blocks[dtype](R, n)
    var starts = blocks[0].copy()
    var sizes = blocks[1].copy()
    var num_b = len(starts)

    var norm_r = _frobenius_norm[dtype](R)
    var scale = max(Scalar[dtype](1), norm_r * norm_r)
    var sing_tol = Scalar[dtype](max(16, 4 * n)) * _eps[dtype]() * scale

    var mat = List[Scalar[dtype]](capacity=16)
    var rhs = List[Scalar[dtype]](capacity=4)

    for bi in range(num_b - 1, -1, -1):
        var i0 = starts[bi]
        var mb = sizes[bi]

        for bj in range(num_b - 1, -1, -1):
            var j0 = starts[bj]
            var nb = sizes[bj]
            var dim = mb * nb

            rhs.clear()
            for p in range(mb):
                for q in range(nb):
                    var acc = C.load((i0 + p) * n + j0 + q)
                    for k in range(i0, n):
                        acc += R.load((i0 + p) * n + k) * W.load(k * n + j0 + q)
                    rhs.append(acc)

            mat.clear()
            for _ in range(dim * dim):
                mat.append(Scalar[dtype](0))
            for idx in range(dim):
                mat[idx * dim + idx] = Scalar[dtype](1)

            for p in range(mb):
                for q in range(nb):
                    var row = p * nb + q
                    for r in range(mb):
                        var r_pr = R.load((i0 + p) * n + i0 + r)
                        for c in range(nb):
                            var col = r * nb + c
                            mat[row * dim + col] -= r_pr * R.load(
                                (j0 + q) * n + j0 + c
                            )

            _solve_small[dtype](
                mat,
                rhs,
                dim,
                sing_tol,
                "solve_discrete_lyapunov",
                "system is singular (eigenvalue product equals 1)",
            )

            for p in range(mb):
                for q in range(nb):
                    Y.store((i0 + p) * n + j0 + q, val=rhs[p * nb + q])

            # Update W[k, j] += sum_c Y[k, j0+c] * R[j, j0+c] for j < j0 + nb.
            for p in range(mb):
                var k = i0 + p
                for j in range(j0 + nb):
                    var add: Scalar[dtype] = 0
                    for c in range(nb):
                        add += rhs[p * nb + c] * R.load(j * n + j0 + c)
                    W.store(k * n + j, val=W.load(k * n + j) + add)

    return matmul(matmul(U, Y), transpose(U))


def solve_continuous_are[
    dtype: DType
](
    A: NDArray[dtype],
    B: NDArray[dtype],
    Q: NDArray[dtype],
    R: NDArray[dtype],
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Solve the continuous-time algebraic Riccati equation (CARE).

    Solves
    `A.T @ X + X @ A - X @ B @ inv(R) @ B.T @ X + Q = 0`,
    matching `scipy.linalg.solve_continuous_are(a, b, q, r)`.

    Uses Laub's Schur method (Laub, 1979): forms the `2n x 2n` Hamiltonian
    matrix `H = [[A, -B @ inv(R) @ B.T], [-Q, -A.T]]`, computes its real
    Schur decomposition `H = U @ T @ U.T`, reorders `T` and `U` by
    orthogonal adjacent block swaps (Bai & Demmel, 1993) so all `n`
    eigenvalues with strictly negative real part occupy the top-left
    `n x n` block, and solves `U11.T @ X.T = U21.T` for the symmetric
    stabilizing solution `X = 0.5 * (X + X.T)`.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: State matrix of shape `(n, n)`.
        B: Input matrix of shape `(n, m)`.
        Q: Symmetric state cost matrix of shape `(n, n)`.
        R: Nonsingular symmetric control cost matrix of shape `(m, m)`.

    Returns:
        Symmetric stabilizing solution matrix `X` of shape `(n, n)`.

    Raises:
        Error: If inputs are not 2-D, have incompatible shapes, or contain
            nonfinite entries; if `R` is singular; if `schur` fails to
            converge; if `H` does not have exactly `n` eigenvalues with
            strictly negative real part; or if `U11` is singular.
    """
    var n = _check_2d_square[dtype](A, "A", "solve_continuous_are")
    if B.ndim != 2 or B.shape[0] != n:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "B must be a 2-D array with leading dimension matching A!"
                ),
                location="solve_continuous_are",
            )
        )
    var m = B.shape[1]
    _check_2d_shape[dtype](B, n, m, "B", "solve_continuous_are")
    _check_2d_shape[dtype](Q, n, n, "Q", "solve_continuous_are")
    _check_2d_shape[dtype](R, m, m, "R", "solve_continuous_are")

    if n == 0:
        return zeros[dtype](Shape(0, 0))
    if m == 0:
        raise Error(
            "SciJo [solve_continuous_are]: B must have at least 1 column"
        )

    var S = zeros[dtype](Shape(n, n))
    var lu_r = lu_factor[dtype](R)
    var r_inv_bt = lu_solve[dtype](lu_r, transpose(B))
    S = _symmetrize[dtype](matmul(B, r_inv_bt))

    var Q_sym = _symmetrize[dtype](Q)

    # Form 2n x 2n Hamiltonian H = [[A, -S], [-Q, -A.T]].
    var dim = 2 * n
    var H = zeros[dtype](Shape(dim, dim))
    for i in range(n):
        for j in range(n):
            H.store(i * dim + j, val=A.item(i, j))
            H.store(i * dim + n + j, val=-S.load(i * n + j))
            H.store((n + i) * dim + j, val=-Q_sym.load(i * n + j))
            H.store((n + i) * dim + n + j, val=-A.item(j, i))

    var schur_h = schur[dtype](H)
    var T = schur_h[0].copy()
    var U = schur_h[1].copy()

    var eps = _eps[dtype]()
    var h_norm = max(Scalar[dtype](1), _frobenius_norm[dtype](H))
    var imag_tol = Scalar[dtype](max(16, 4 * dim)) * eps * h_norm

    var blocks = _schur_blocks[dtype](T, dim)
    var starts = blocks[0].copy()
    var sizes = blocks[1].copy()
    var num_b = len(starts)

    var is_neg = List[Bool](capacity=num_b)
    var neg_count = 0
    for b in range(num_b):
        var s0 = starts[b]
        var sz = sizes[b]
        var real_part: Scalar[dtype]
        if sz == 1:
            real_part = T.load(s0 * dim + s0)
        else:
            real_part = Scalar[dtype](0.5) * (
                T.load(s0 * dim + s0) + T.load((s0 + 1) * dim + s0 + 1)
            )
        if abs(real_part) <= imag_tol:
            raise Error(
                "SciJo [solve_continuous_are]: Hamiltonian has an eigenvalue"
                " on or too close to the imaginary axis"
            )
        if real_part < 0:
            is_neg.append(True)
            neg_count += sz
        else:
            is_neg.append(False)

    if neg_count != n:
        raise Error(
            "SciJo [solve_continuous_are]: expected exactly "
            + String(n)
            + " eigenvalues with negative real part, found "
            + String(neg_count)
        )

    # Bubble all negative-real-part blocks to the top-left n x n corner.
    var target_idx = 0
    for b in range(num_b):
        if is_neg[b]:
            var cur = b
            while cur > target_idx:
                var s_prev = starts[cur - 1]
                var sz_left = sizes[cur - 1]
                var sz_right = sizes[cur]
                _swap_adjacent_schur_blocks[dtype](
                    T, U, s_prev, sz_left, sz_right, dim, eps
                )
                sizes[cur - 1] = sz_right
                sizes[cur] = sz_left
                starts[cur] = s_prev + sz_right
                var neg_tmp = is_neg[cur - 1]
                is_neg[cur - 1] = is_neg[cur]
                is_neg[cur] = neg_tmp
                cur -= 1
            target_idx += 1

    # Partition U into U11 = U[:n, :n] and U21 = U[n:, :n].
    var U11 = zeros[dtype](Shape(n, n))
    var U21_t = zeros[dtype](Shape(n, n))
    for i in range(n):
        for j in range(n):
            U11.store(i * n + j, val=U.load(i * dim + j))
            U21_t.store(j * n + i, val=U.load((n + i) * dim + j))

    # Solve U11.T @ X.T = U21.T, then symmetrize X = 0.5 * (X + X.T).
    var lu_u11 = lu_factor[dtype](U11)
    var X_t = lu_solve[dtype](lu_u11, U21_t, trans=1)
    return _symmetrize[dtype](transpose(X_t))


def solve_discrete_are[
    dtype: DType
](
    A: NDArray[dtype],
    B: NDArray[dtype],
    Q: NDArray[dtype],
    R: NDArray[dtype],
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Solve the discrete-time algebraic Riccati equation (DARE).

    Solves
    `A.T @ X @ A - X - A.T @ X @ B @ inv(R + B.T @ X @ B) @ B.T @ X @ A + Q = 0`,
    matching `scipy.linalg.solve_discrete_are(a, b, q, r)`.

    Uses the structure-preserving doubling algorithm (SDA; Chu, Fan, Lin &
    Wang, 2004): initializes `A_0 = A`, `G_0 = B @ inv(R) @ B.T`,
    `H_0 = Q`, and iterates with `W = I + G_k @ H_k` until
    `||H_{k+1} - H_k||_inf <= tol * (1 + ||H_{k+1}||_inf)`. Both `G_k` and
    `H_k` are symmetrized each step to prevent numerical drift. Unlike
    Hamiltonian-inverse methods, SDA naturally handles singular `A`.

    Note:
        When `Q == 0`, SDA converges immediately to the fixed point
        `X = 0` rather than a nonzero stabilizing solution if `A` has
        eigenvalues outside the unit disk.

    Parameters:
        dtype: Floating-point data type of the input and output matrices.

    Args:
        A: State matrix of shape `(n, n)`.
        B: Input matrix of shape `(n, m)`.
        Q: Symmetric state cost matrix of shape `(n, n)`.
        R: Nonsingular symmetric control cost matrix of shape `(m, m)`.

    Returns:
        Symmetric solution matrix `X` of shape `(n, n)`.

    Raises:
        Error: If inputs are not 2-D, have incompatible shapes, or contain
            nonfinite entries; if `R` or an iteration matrix
            `I + G_k @ H_k` is singular; if iterates become nonfinite; or
            if SDA fails to converge within 60 iterations.
    """
    var n = _check_2d_square[dtype](A, "A", "solve_discrete_are")
    if B.ndim != 2 or B.shape[0] != n:
        raise Error(
            NumojoError(
                category="shape",
                message=(
                    "B must be a 2-D array with leading dimension matching A!"
                ),
                location="solve_discrete_are",
            )
        )
    var m = B.shape[1]
    _check_2d_shape[dtype](B, n, m, "B", "solve_discrete_are")
    _check_2d_shape[dtype](Q, n, n, "Q", "solve_discrete_are")
    _check_2d_shape[dtype](R, m, m, "R", "solve_discrete_are")

    if n == 0:
        return zeros[dtype](Shape(0, 0))
    if m == 0:
        raise Error("SciJo [solve_discrete_are]: B must have at least 1 column")

    var lu_r = lu_factor[dtype](R)
    var r_inv_bt = lu_solve[dtype](lu_r, transpose(B))

    var A_k = _copy_2d[dtype](A)
    var G_k = _symmetrize[dtype](matmul(B, r_inv_bt))
    var H_k = _symmetrize[dtype](Q)
    var I_n = eye[dtype](n, n)

    comptime maxiter = 60
    var tol = Scalar[dtype](100) * _eps[dtype]()

    for _ in range(maxiter):
        var W = I_n + matmul(G_k, H_k)
        var lu_w = lu_factor[dtype](W)
        var W_inv_A = lu_solve[dtype](lu_w, A_k)
        var W_inv_G = lu_solve[dtype](lu_w, G_k)

        var A_next = matmul(A_k, W_inv_A)
        var G_next = _symmetrize[dtype](
            G_k + matmul(matmul(A_k, W_inv_G), transpose(A_k))
        )
        var H_next = _symmetrize[dtype](
            H_k + matmul(matmul(transpose(A_k), H_k), W_inv_A)
        )

        for i in range(n):
            for j in range(n):
                if (
                    not isfinite(A_next.load(i * n + j))
                    or not isfinite(G_next.load(i * n + j))
                    or not isfinite(H_next.load(i * n + j))
                ):
                    raise Error(
                        "SciJo [solve_discrete_are]: SDA iterates became"
                        " nonfinite"
                    )

        var diff_norm = _inf_norm[dtype](H_next - H_k)
        var h_norm = _inf_norm[dtype](H_next)
        if diff_norm <= tol * (Scalar[dtype](1) + h_norm):
            return H_next^

        A_k = A_next^
        G_k = G_next^
        H_k = H_next^

    raise Error(
        "SciJo [solve_discrete_are]: SDA failed to converge within "
        + String(maxiter)
        + " iterations"
    )
