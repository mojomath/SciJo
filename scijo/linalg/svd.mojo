# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Singular Value Decomposition (`scijo.linalg.svd`)
====================================================
Singular value decomposition via one-sided Jacobi orthogonalization
(Hestenes, 1958): rotates pairs of columns of `A` until they are
mutually orthogonal, accumulating the rotations into `V`. The column
norms are then the singular values and the normalized columns are `U`.

Chosen over forming `A.T @ A` and calling an eigensolver on it, which
squares the condition number and loses up to half the significant digits
of the small singular values.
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
from numojo.routines.creation import zeros

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from ._jacobi import _hypot
from ._validation import _validate_rcond
from std.utils.numerics import inf


def _svd_tall[
    dtype: DType
](X: NDArray[dtype], maxsweeps: Int, tol: Scalar[dtype]) raises -> Tuple[
    NDArray[dtype], NDArray[dtype], NDArray[dtype]
]:
    """One-sided Jacobi SVD of a matrix with at least as many rows as
    columns. Returns `(U, s, V)`, descending by singular value, such that
    `X == U @ diag(s) @ V.T`.
    """
    var p = X.shape[0]
    var q = X.shape[1]
    var work = X.copy()
    var V = zeros[dtype](Shape(q, q))
    for i in range(q):
        V.store(i * q + i, val=Scalar[dtype](1.0))

    var sweeps = 0
    while True:
        var converged = True
        for a in range(q - 1):
            for b in range(a + 1, q):
                var a_scale: Scalar[dtype] = 0.0
                var b_scale: Scalar[dtype] = 0.0
                for i in range(p):
                    a_scale = max(a_scale, abs(work.load(i * q + a)))
                    b_scale = max(b_scale, abs(work.load(i * q + b)))
                if a_scale == 0 or b_scale == 0:
                    continue

                # Normalize each column independently before taking dot products.
                var alpha: Scalar[dtype] = 0.0
                var beta: Scalar[dtype] = 0.0
                var gamma: Scalar[dtype] = 0.0
                for i in range(p):
                    var ia = work.load(i * q + a) / a_scale
                    var ib = work.load(i * q + b) / b_scale
                    alpha += ia * ia
                    beta += ib * ib
                    gamma += ia * ib
                if abs(gamma) / (sqrt(alpha) * sqrt(beta)) <= tol:
                    continue

                converged = False
                if sweeps == maxsweeps:
                    raise ScijoError.convergence(
                        "Jacobi failed to converge within maxsweeps", "svd"
                    )

                # A common scale cancels from the rotation formula.
                var scale = max(a_scale, b_scale)
                var ra = a_scale / scale
                var rb = b_scale / scale
                var delta = beta * rb * rb - alpha * ra * ra
                var cross = Scalar[dtype](2.0) * gamma * ra * rb
                var denominator = abs(delta) + _hypot[dtype](delta, cross)
                if denominator == 0:
                    continue
                var t = cross / denominator
                if delta < 0:
                    t = -t
                var c = Scalar[dtype](1.0) / sqrt(Scalar[dtype](1.0) + t * t)
                var s = t * c

                for i in range(p):
                    var ia = work.load(i * q + a)
                    var ib = work.load(i * q + b)
                    work.store(i * q + a, val=c * ia - s * ib)
                    work.store(i * q + b, val=s * ia + c * ib)
                for i in range(q):
                    var va = V.load(i * q + a)
                    var vb = V.load(i * q + b)
                    V.store(i * q + a, val=c * va - s * vb)
                    V.store(i * q + b, val=s * va + c * vb)

        if converged:
            break
        sweeps += 1

    var values = zeros[dtype](Shape(q))
    var U = zeros[dtype](Shape(p, q))
    for j in range(q):
        var sigma: Scalar[dtype] = 0.0
        for i in range(p):
            sigma = _hypot[dtype](sigma, work.load(i * q + j))
        values.store(j, val=sigma)
        if sigma != 0:
            for i in range(p):
                U.store(i * q + j, val=work.load(i * q + j) / sigma)

    # Descending sort, permuting the matching
    # columns of `U` and `V` alongside each singular value.
    var order = List[Int]()
    for i in range(q):
        order.append(i)
    for i in range(1, q):
        var key = order[i]
        var key_val = values.load(key)
        var j = i - 1
        while j >= 0 and values.load(order[j]) < key_val:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = key

    var sorted_values = zeros[dtype](Shape(q))
    var sorted_U = zeros[dtype](Shape(p, q))
    var sorted_V = zeros[dtype](Shape(q, q))
    for i in range(q):
        var src = order[i]
        sorted_values.store(i, val=values.load(src))
        for k in range(p):
            sorted_U.store(k * q + i, val=U.load(k * q + src))
        for k in range(q):
            sorted_V.store(k * q + i, val=V.load(k * q + src))

    return sorted_U^, sorted_values^, sorted_V^


def svd[
    dtype: DType
](
    A: NDArray[dtype],
    maxsweeps: Int = 60,
    tol: Scalar[dtype] = Scalar[dtype](
        1e-6 if dtype == DType.float32 else 1e-12
    ),
) raises -> Tuple[NDArray[dtype], NDArray[dtype], NDArray[dtype]]:
    """Compute the (thin) singular value decomposition of a matrix.

    Returns the economy-sized (thin) factors `(U, s, Vt)` with
    `k = min(m, n)`, such that `A == U @ diag(s) @ Vt`. Singular values
    are descending.

    Parameters:
        dtype: Data type of the input and output matrices.

    Args:
        A: Matrix of shape `(m, n)`.
        maxsweeps: Positive maximum number of full Jacobi sweeps.
        tol: Finite positive tolerance on the absolute normalized dot
            product between column pairs. Defaults to 1e-6 for Float32
            and 1e-12 otherwise.

    Returns:
        A tuple `(U, s, Vt)` of shapes `(m, k)`, `(k,)`, `(k, n)`.

    Raises:
        ScijoError: If the shape or settings are invalid, an entry read from
            the matrix is nonfinite, or Jacobi fails to converge within
            the sweep budget.
    """
    if A.ndim != 2:
        raise ScijoError.shape("The array is not 2-dimensional.", "svd")

    if maxsweeps <= 0:
        raise ScijoError.invalid_argument("maxsweeps must be positive", "svd")
    if not isfinite(tol) or tol <= 0:
        raise ScijoError.invalid_argument(
            "tol must be finite and positive", "svd"
        )

    var m = A.shape[0]
    var n = A.shape[1]

    for i in range(m):
        for j in range(n):
            if not isfinite(A.item(i, j)):
                raise ScijoError.domain("matrix entries must be finite", "svd")

    if m >= n:
        var result = _svd_tall[dtype](A, maxsweeps, tol)
        var U = result[0].copy()
        var s = result[1].copy()
        var V = result[2].copy()
        var Vt = zeros[dtype](Shape(n, n))
        for i in range(n):
            for j in range(n):
                Vt.store(i * n + j, val=V.load(j * n + i))
        return U^, s^, Vt^
    else:
        var At = zeros[dtype](Shape(n, m))
        for i in range(m):
            for j in range(n):
                At.store(j * m + i, val=A.item(i, j))
        var result = _svd_tall[dtype](At, maxsweeps, tol)
        var Ut = result[0].copy()
        var s = result[1].copy()
        var V = result[2].copy()
        # A == At.T == (U' diag(s) V'.T).T == V' diag(s) U'.T
        var Vt = zeros[dtype](Shape(m, n))
        for i in range(m):
            for j in range(n):
                Vt.store(i * n + j, val=Ut.load(j * m + i))
        return V^, s^, Vt^


def svdvals[
    dtype: DType
](
    A: NDArray[dtype],
    maxsweeps: Int = 60,
    tol: Scalar[dtype] = Scalar[dtype](
        1e-6 if dtype == DType.float32 else 1e-12
    ),
) raises -> NDArray[dtype]:
    """Compute the singular values of a matrix, without either set of
    vectors.

    `svd(A)[1]`: the Jacobi sweeps are the work, and dropping `U` and
    `Vt` does not shorten them. Exists for the caller who only wants the
    singular values.

    Parameters:
        dtype: Data type of the input and output.

    Args:
        A: Matrix of shape `(m, n)`.
        maxsweeps: Positive maximum number of full Jacobi sweeps.
        tol: Finite positive tolerance on the absolute normalized dot
            product between column pairs. Defaults to 1e-6 for Float32
            and 1e-12 otherwise.

    Returns:
        Singular values, descending, of shape `(min(m, n),)`.
    """
    var result = svd[dtype](A, maxsweeps, tol)
    return result[1].copy()


def matrix_rank[
    dtype: DType
](A: NDArray[dtype], rcond: Scalar[dtype] = 1e-12) raises -> Int:
    """Estimate the rank of a matrix.

    Counts the singular values that exceed `rcond` times the largest
    singular value. The cutoff must be finite and nonnegative.

    Parameters:
        dtype: Data type of the input.

    Args:
        A: Matrix of shape `(m, n)`.
        rcond: Relative threshold, as a fraction of the largest singular
            value.

    Returns:
        The estimated rank.
    """
    _validate_rcond("matrix_rank", rcond)
    var s = svdvals[dtype](A)
    var k = len(s)
    var largest: Scalar[dtype] = 0.0
    for i in range(k):
        var v = s.load(i)
        if v > largest:
            largest = v
    var threshold = largest * rcond
    var rank = 0
    for i in range(k):
        if s.load(i) > threshold:
            rank += 1
    return rank


def cond[dtype: DType](A: NDArray[dtype]) raises -> Scalar[dtype]:
    """Compute the 2-norm condition number of a matrix.

    The ratio of the largest to the smallest singular value (the 2-norm
    condition number).

    Parameters:
        dtype: Data type of the input and output.

    Args:
        A: Matrix of shape `(m, n)`.

    Returns:
        The ratio `smax / smin`, or infinity if the smallest singular
        value is zero.

    Raises:
        ScijoError: If the matrix has no singular values or the SVD fails.
    """
    if A.ndim != 2 or A.size == 0:
        raise ScijoError.shape("expected a nonempty 2-D matrix", "cond")
    var s = svdvals[dtype](A)
    # svdvals returns values in descending order.
    var smallest = s.load(len(s) - 1)
    if smallest == 0:
        return inf[dtype]()
    return s.load(0) / smallest
