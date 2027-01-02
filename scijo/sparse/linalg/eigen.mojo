# ===----------------------------------------------------------------------=== #
# SciJo: Sparse linalg module - partial symmetric eigen- and singular values
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Sparse Eigensolvers (`scijo.sparse.linalg.eigen`)
====================================================
- `eigsh` — `k` eigenpairs of a symmetric `LinearOperator` by thick-restart
  Lanczos (Wu & Simon 2000) with full reorthogonalization.
- `svds`  — `k` singular triplets of a rectangular `LinearOperator` by
  thick-restart Golub-Kahan-Lanczos bidiagonalization (Baglama & Reichel
  2005) with full two-sided reorthogonalization.

Both build a Krylov basis of dimension `ncv`, solve the small projected
problem with the dense `scijo.linalg.eigh` / `scijo.linalg.svd`, test the
wanted Ritz pairs, and restart keeping `p` Ritz vectors plus the current
residual direction, which preserves the Krylov structure as an "arrowhead"
projected matrix. Every new basis vector is orthogonalized against the
whole basis (MGS with a DGKS second pass), so no spurious copies of
converged pairs appear; this costs `O(n * ncv)` per step, which is
adequate for the moderate `ncv` used here.

A Ritz pair `(theta, y)` is accepted when its residual
`||A y - theta y||_2 = |beta_m s_{m,i}|` satisfies
`|beta_m s_{m,i}| <= tol_eff * max(|theta|, 1)`, with
`tol_eff = eps^(2/3)` when `tol = 0`. The `max(., 1)` makes the test
absolute for `|theta| < 1`, so it is not invariant under scaling of `A`
by a small factor; pass an explicit `tol` for badly scaled operators.

Start vectors come from a fixed-seed SplitMix64 generator, so results are
reproducible; supply `v0` to control them. Eigenvalues and singular values
are returned in ascending order, as in SciPy.

References:
    - Lanczos, C. (1950). An Iteration Method for the Solution of the
      Eigenvalue Problem of Linear Differential and Integral Operators.
      J. Res. Nat. Bur. Standards, 45(4), 255-282.
    - Wu, K., & Simon, H. (2000). Thick-Restart Lanczos Method for Large
      Symmetric Eigenvalue Problems. SIAM J. Matrix Anal. Appl., 22(2),
      602-616. DOI: 10.1137/S0895479898334605.
    - Golub, G., & Kahan, W. (1965). Calculating the Singular Values and
      Pseudo-Inverse of a Matrix. J. SIAM Numer. Anal. Ser. B, 2(2),
      205-224. DOI: 10.1137/0702016.
    - Baglama, J., & Reichel, L. (2005). Augmented Implicitly Restarted
      Lanczos Bidiagonalization Methods. SIAM J. Sci. Comput., 27(1),
      19-42. DOI: 10.1137/04060593X.
    - Daniel, J. W., Gragg, W. B., Kaufman, L., & Stewart, G. W. (1976).
      Reorthogonalization and stable algorithms for updating the
      Gram-Schmidt QR factorization. Math. Comp., 30(136), 772-795.
      DOI: 10.1090/S0025-5718-1976-0431641-8.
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
from scijo.linalg.eigen import eigh
from scijo.linalg.svd import svd
from scijo.sparse.operator import LinearOperator
from ._helpers import (
    _SplitMix64,
    _axpy,
    _check_nonneg,
    _eps,
    _load_vector,
    _nrm2,
    _orthogonalize,
    _own,
    _random_orthonormal,
    _scal,
    _vec,
)

comptime _SEED: UInt64 = 0x5C105EED
"""Fixed seed of the start-vector generator (an arbitrary constant)."""


# ===----------------------------------------------------------------------=== #
# Shared helpers
# ===----------------------------------------------------------------------=== #


def _pow_two_thirds[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    """Return `x^(2/3)` for `x > 0`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Positive value.

    Returns:
        `x^(2/3)`.
    """
    return Scalar[dtype](Float64(x) ** (2.0 / 3.0))


def _start_vector[
    dtype: DType
](
    v0: Optional[NDArray[dtype]],
    n: Int,
    mut rng: _SplitMix64,
    fname: String,
) raises -> NDArray[dtype]:
    """Return a unit start vector from `v0` or the generator.

    Parameters:
        dtype: The floating-point data type.

    Args:
        v0: Optional caller start vector.
        n: Length.
        rng: Generator.
        fname: Function name reported as the error location.

    Returns:
        A unit vector.

    Raises:
        ScijoError: `shape`/`domain` for a bad `v0`; `invalid_argument`
            for `v0 == 0`.
    """
    var q: NDArray[dtype]
    if v0:
        q = _load_vector[dtype](v0.value(), n, "v0", fname)
    else:
        q = _vec[dtype](n)
        for i in range(n):
            q.unsafe_store(i, rng.uniform[dtype]())
    var nrm = _nrm2[dtype](q, n)
    if nrm == 0:
        raise ScijoError.invalid_argument("v0 must be nonzero", fname)
    _scal[dtype](q, Scalar[dtype](1) / nrm, n)
    return q^


def _combine[
    dtype: DType
](
    basis: List[NDArray[dtype]], coef: List[Scalar[dtype]], n: Int
) raises -> NDArray[dtype]:
    """Return `sum_j coef[j] * basis[j]`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        basis: Vectors.
        coef: Coefficients (one per vector).
        n: Vector length.

    Returns:
        The linear combination.
    """
    var y = _vec[dtype](n)
    for j in range(len(coef)):
        _axpy[dtype](y, coef[j], basis[j], n)
    return y^


def _check_which(which: String, allowed: List[String], fname: String) raises:
    """Require `which` to be one of `allowed`.

    Args:
        which: Requested mode.
        allowed: Valid modes.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `invalid_argument` for an unknown mode.
    """
    for a in allowed:
        if which == a:
            return
    var msg = String("which must be one of ")
    for i in range(len(allowed)):
        msg += ("" if i == 0 else ", ") + allowed[i]
    raise ScijoError.invalid_argument(msg + "; got '" + which + "'", fname)


def _priority[
    dtype: DType
](vals: List[Scalar[dtype]], which: String) -> List[Int]:
    """Order Ritz values from most to least wanted.

    `vals` must be ascending. LA/LM: largest first, SA/SM: smallest first
    (by value for LA/SA, by magnitude for LM/SM); BE alternates between the
    high and low ends, starting high (so `k` odd takes one extra from the
    high end, as ARPACK's `BE`).

    Parameters:
        dtype: The floating-point data type.

    Args:
        vals: Ascending values.
        which: Selection mode.

    Returns:
        A permutation of `range(len(vals))`.
    """
    var m = len(vals)
    var order = List[Int](capacity=m)
    if which == "LA":
        for i in range(m - 1, -1, -1):
            order.append(i)
    elif which == "SA":
        for i in range(m):
            order.append(i)
    elif which == "BE":
        var lo = 0
        var hi = m - 1
        var high = True
        while lo <= hi:
            if high:
                order.append(hi)
                hi -= 1
            else:
                order.append(lo)
                lo += 1
            high = not high
    else:
        for i in range(m):
            order.append(i)
        # Insertion sort on |value| (m is small).
        var descending = which == "LM"
        for i in range(1, m):
            var key = order[i]
            var j = i - 1
            while j >= 0:
                var a = abs(vals[order[j]])
                var b = abs(vals[key])
                var swap = (a < b) if descending else (a > b)
                if not swap:
                    break
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = key
    return order^


def _sort_ascending[
    dtype: DType
](vals: List[Scalar[dtype]], idx: List[Int]) -> List[Int]:
    """Return `idx` reordered so that `vals[idx]` is ascending.

    Parameters:
        dtype: The floating-point data type.

    Args:
        vals: Values.
        idx: Indices into `vals`.

    Returns:
        The sorted indices.
    """
    var out = idx.copy()
    for i in range(1, len(out)):
        var key = out[i]
        var j = i - 1
        while j >= 0 and vals[out[j]] > vals[key]:
            out[j + 1] = out[j]
            j -= 1
        out[j + 1] = key
    return out^


def _restart_size(k: Int, m: Int) -> Int:
    """Return the number of Ritz vectors kept at a restart.

    `p = min(k + max(2, (m - k) // 2), m - 2)`, at least `1`: half of the
    unwanted space beyond `k` is kept to speed convergence (the
    heuristic of Wu & Simon 2000, Sec. 4), leaving room for at least two
    new Krylov steps.

    Args:
        k: Number of wanted pairs.
        m: Basis size `ncv`.

    Returns:
        The restart size.
    """
    return max(1, min(k + max(2, (m - k) // 2), m - 2))


def _dense_tol[dtype: DType](T: List[Scalar[dtype]], m: Int) -> Scalar[dtype]:
    """Return an absolute Jacobi tolerance `m * eps * ||T||_F` (or `1` for
    `T = 0`).

    Parameters:
        dtype: The floating-point data type.

    Args:
        T: Row-major `m x m` matrix.
        m: Order.

    Returns:
        A positive tolerance for `scijo.linalg.eigh`.
    """
    var s: Scalar[dtype] = 0
    for i in range(m * m):
        s += T[i] * T[i]
    var tol = Scalar[dtype](m) * _eps[dtype]() * sqrt(s)
    return tol if tol > 0 else Scalar[dtype](1)


# ===----------------------------------------------------------------------=== #
# eigsh
# ===----------------------------------------------------------------------=== #


def eigsh[
    Op: LinearOperator
](
    A: Op,
    k: Int = 6,
    which: String = "LM",
    v0: Optional[NDArray[Op.element_dtype]] = None,
    ncv: Int = -1,
    maxiter: Int = -1,
    tol: Scalar[Op.element_dtype] = 0.0,
) raises -> Tuple[NDArray[Op.element_dtype], NDArray[Op.element_dtype]]:
    """Compute `k` eigenpairs of a real symmetric operator.

    Thick-restart Lanczos with full reorthogonalization (see the module
    docstring). Only `A.matvec` is used; `A` must be symmetric (this is not
    checked).

    Parameters:
        Op: Inferred operator type.

    Args:
        A: Square symmetric operator of order `n >= 2`.
        k: Number of eigenpairs, `1 <= k < n`.
        which: `"LM"` / `"SM"` largest / smallest magnitude, `"LA"` /
            `"SA"` largest / smallest algebraic, `"BE"` both ends.
        v0: Start vector of length `n` (default: fixed-seed pseudo-random).
        ncv: Basis size, `k < ncv <= n` (default `min(n, max(2k+1, 20))`).
        maxiter: Maximum number of restarts (`<= 0` means `10 * n`).
        tol: Relative residual tolerance (`0` means `eps^(2/3)`).

    Returns:
        `(w, V)`: eigenvalues `w` (shape `(k,)`, ascending) and
        orthonormal eigenvectors as the columns of `V` (shape `(n, k)`).

    Raises:
        ScijoError: `shape` if `A` is not square, `n < 2`, or `v0` has the
            wrong shape; `invalid_argument` for bad `k`, `which`, `ncv`,
            `tol`, or `v0 == 0`; `domain` for non-finite `v0`;
            `convergence` if the pairs do not converge within `maxiter`
            restarts.
    """
    comptime dt = Op.element_dtype
    comptime fname = "eigsh"
    var shp = A.shape()
    if shp[0] != shp[1]:
        raise ScijoError.shape(
            "Operator must be square, got ("
            + String(shp[0])
            + ", "
            + String(shp[1])
            + ")",
            fname,
        )
    var n = shp[0]
    if n < 2:
        raise ScijoError.shape("eigsh requires n >= 2", fname)
    if k < 1 or k >= n:
        raise ScijoError.invalid_argument(
            "k must satisfy 1 <= k < n = " + String(n) + ", got " + String(k),
            fname,
        )
    _check_which(which, ["LM", "SM", "LA", "SA", "BE"], fname)
    _check_nonneg[dt](tol, "tol", fname)
    var m = ncv if ncv > 0 else min(n, max(2 * k + 1, 20))
    if m <= k or m > n:
        raise ScijoError.invalid_argument(
            "ncv must satisfy k < ncv <= n, got ncv=" + String(m), fname
        )
    var max_restarts = maxiter if maxiter > 0 else 10 * n
    var eps = _eps[dt]()
    var tol_eff = tol if tol > 0 else _pow_two_thirds[dt](eps)
    var p = _restart_size(k, m)

    var rng = _SplitMix64(_SEED)
    var Q = List[NDArray[dt]]()
    Q.append(_start_vector[dt](v0, n, rng, fname))
    # Row-major m x m projected matrix (tridiagonal, arrowhead after a
    # restart).
    var T = List[Scalar[dt]](length=m * m, fill=0)
    var coeffs = List[Scalar[dt]]()
    var start = 0
    var anorm: Scalar[dt] = 0
    var resid = _vec[dt](n)
    var beta_last: Scalar[dt] = 0

    for _ in range(max_restarts + 1):
        for j in range(start, m):
            var w = _own(A.matvec(Q[j]), n)
            _orthogonalize[dt](w, Q, j + 1, n, coeffs)
            var alpha = coeffs[j]
            T[j * m + j] = alpha
            var beta = _nrm2[dt](w, n)
            if not isfinite(beta) or not isfinite(alpha):
                raise ScijoError.numerical(
                    "Lanczos vector became non-finite", fname
                )
            anorm = max(anorm, abs(alpha) + beta)
            var invariant = beta <= Scalar[dt](m) * eps * anorm
            if j < m - 1:
                if invariant:
                    # Krylov space is invariant: continue with a fresh
                    # direction orthogonal to the basis (beta = 0 keeps T
                    # block diagonal).
                    var q = _random_orthonormal[dt](rng, Q, j + 1, n)
                    if not q:
                        raise ScijoError.numerical(
                            "could not extend the Lanczos basis", fname
                        )
                    beta = 0
                    Q.append(q.take())
                else:
                    _scal[dt](w, Scalar[dt](1) / beta, n)
                    Q.append(w^)
                T[j * m + j + 1] = beta
                T[(j + 1) * m + j] = beta
            else:
                beta_last = 0 if invariant else beta
                resid = w^

        # Projected problem T S = S diag(theta).
        var Tm = zeros[dt](Shape(m, m))
        for i in range(m * m):
            Tm.unsafe_store(i, T[i])
        var dec = eigh(Tm, tol=_dense_tol[dt](T, m))
        var theta = List[Scalar[dt]](capacity=m)
        for i in range(m):
            theta.append(dec[0].item(i))
        var order = _priority[dt](theta, which)

        var all_ok = True
        for t in range(k):
            var i = order[t]
            var res = abs(beta_last * dec[1].item(m - 1, i))
            if res > tol_eff * max(abs(theta[i]), Scalar[dt](1)):
                all_ok = False
                break

        if all_ok:
            var wanted = List[Int](capacity=k)
            for t in range(k):
                wanted.append(order[t])
            var asc = _sort_ascending[dt](theta, wanted)
            var w_out = zeros[dt](Shape(k))
            var V_out = zeros[dt](Shape(n, k))
            var coef = List[Scalar[dt]](length=m, fill=0)
            for c in range(k):
                var i = asc[c]
                w_out.unsafe_store(c, theta[i])
                for j in range(m):
                    coef[j] = dec[1].item(j, i)
                var y = _combine[dt](Q, coef, n)
                for r in range(n):
                    V_out.unsafe_store(r * k + c, y.unsafe_load(r))
            return (w_out^, V_out^)

        # Thick restart (Wu & Simon 2000, Sec. 3): keep p Ritz vectors and
        # the normalized residual; T becomes diag(theta) plus the arrow
        # column s_i = beta_last * S[m-1, i].
        var newQ = List[NDArray[dt]]()
        var coef = List[Scalar[dt]](length=m, fill=0)
        for i in range(m * m):
            T[i] = 0
        for t in range(p):
            var i = order[t]
            for j in range(m):
                coef[j] = dec[1].item(j, i)
            newQ.append(_combine[dt](Q, coef, n))
            T[t * m + t] = theta[i]
            var s = beta_last * dec[1].item(m - 1, i)
            T[t * m + p] = s
            T[p * m + t] = s
        if beta_last > 0:
            _scal[dt](resid, Scalar[dt](1) / beta_last, n)
            newQ.append(resid^)
            resid = _vec[dt](n)
        else:
            var q = _random_orthonormal[dt](rng, newQ, p, n)
            if not q:
                raise ScijoError.numerical(
                    "could not extend the Lanczos basis", fname
                )
            newQ.append(q.take())
        Q = newQ^
        start = p

    raise ScijoError.convergence(
        "eigsh did not converge within maxiter="
        + String(max_restarts)
        + " restarts",
        fname,
    )


# ===----------------------------------------------------------------------=== #
# svds
# ===----------------------------------------------------------------------=== #


def _apply[
    Op: LinearOperator
](
    A: Op, x: NDArray[Op.element_dtype], adjoint: Bool, n_out: Int
) raises -> NDArray[Op.element_dtype]:
    """Return `A x` or `A^T x` as a C-contiguous vector.

    Parameters:
        Op: The operator type.

    Args:
        A: Operator.
        x: Input vector.
        adjoint: Apply `A^T` instead of `A`.
        n_out: Output length.

    Returns:
        The product.
    """
    if adjoint:
        return _own(A.rmatvec(x), n_out)
    return _own(A.matvec(x), n_out)


def svds[
    Op: LinearOperator
](
    A: Op,
    k: Int = 6,
    ncv: Int = -1,
    tol: Scalar[Op.element_dtype] = 0.0,
    which: String = "LM",
    v0: Optional[NDArray[Op.element_dtype]] = None,
    maxiter: Int = -1,
) raises -> Tuple[
    NDArray[Op.element_dtype],
    NDArray[Op.element_dtype],
    NDArray[Op.element_dtype],
]:
    """Compute `k` singular triplets of a real operator.

    Thick-restart Golub-Kahan-Lanczos bidiagonalization with full
    reorthogonalization of both bases (see the module docstring). When
    `m < n` the recurrence runs on `A^T`, so the start vector and the
    right basis live in the smaller space `R^min(m, n)`; this keeps the
    null space of the wider side out of the projected problem (which
    would otherwise produce spurious zero singular values for `"SM"`).

    Parameters:
        Op: Inferred operator type.

    Args:
        A: Operator of shape `(m, n)`.
        k: Number of triplets, `1 <= k < min(m, n)`.
        ncv: Basis size, `k < ncv <= min(m, n)` (default
            `min(min(m, n), max(2k+1, 20))`).
        tol: Relative residual tolerance (`0` means `eps^(2/3)`).
        which: `"LM"` largest or `"SM"` smallest singular values.
        v0: Start vector of length `min(m, n)` (default: fixed-seed
            pseudo-random).
        maxiter: Maximum number of restarts (`<= 0` means
            `10 * min(m, n)`).

    Returns:
        `(U, s, Vt)`: left singular vectors as the columns of `U` (shape
        `(m, k)`), singular values `s` (shape `(k,)`, ascending), and
        right singular vectors as the rows of `Vt` (shape `(k, n)`).

    Raises:
        ScijoError: `shape` if `v0` has the wrong shape; `invalid_argument`
            for bad `k`, `which`, `ncv`, `tol`, or `v0 == 0`; `domain` for
            non-finite `v0`; `convergence` if the triplets do not converge
            within `maxiter` restarts.
    """
    comptime dt = Op.element_dtype
    comptime fname = "svds"
    var shp = A.shape()
    var mrows = shp[0]
    var ncols = shp[1]
    var flip = mrows < ncols
    # Work operator C is A (flip=False) or A^T (flip=True): C is (nl, nr)
    # with nr = min(m, n).
    var nr = ncols if not flip else mrows
    var nl = mrows if not flip else ncols
    if k < 1 or k >= nr:
        raise ScijoError.invalid_argument(
            "k must satisfy 1 <= k < min(m, n) = "
            + String(nr)
            + ", got "
            + String(k),
            fname,
        )
    _check_which(which, ["LM", "SM"], fname)
    _check_nonneg[dt](tol, "tol", fname)
    var l = ncv if ncv > 0 else min(nr, max(2 * k + 1, 20))
    if l <= k or l > nr:
        raise ScijoError.invalid_argument(
            "ncv must satisfy k < ncv <= min(m, n), got ncv=" + String(l),
            fname,
        )
    var max_restarts = maxiter if maxiter > 0 else 10 * nr
    var eps = _eps[dt]()
    var tol_eff = tol if tol > 0 else _pow_two_thirds[dt](eps)
    var p = _restart_size(k, l)

    var rng = _SplitMix64(_SEED)
    var V = List[NDArray[dt]]()
    var P = List[NDArray[dt]]()
    V.append(_start_vector[dt](v0, nr, rng, fname))
    # Row-major l x l projected matrix B = P^T C V: upper bidiagonal, with
    # an extra column p of arrow entries after a restart.
    var B = List[Scalar[dt]](length=l * l, fill=0)
    var coeffs = List[Scalar[dt]]()
    var start = 0
    var anorm: Scalar[dt] = 0
    var resid = _vec[dt](nr)
    var beta_last: Scalar[dt] = 0

    for _ in range(max_restarts + 1):
        for j in range(start, l):
            # alpha_j p_j = C v_j - (components along P)  (Golub & Kahan
            # 1965; arrow entries after a restart are already in B).
            var w = _apply(A, V[j], flip, nl)
            _orthogonalize[dt](w, P, j, nl, coeffs)
            var alpha = _nrm2[dt](w, nl)
            anorm = max(anorm, alpha)
            if alpha <= Scalar[dt](l) * eps * anorm:
                var q = _random_orthonormal[dt](rng, P, j, nl)
                if not q:
                    raise ScijoError.numerical(
                        "could not extend the left basis", fname
                    )
                alpha = 0
                P.append(q.take())
            else:
                _scal[dt](w, Scalar[dt](1) / alpha, nl)
                P.append(w^)
            B[j * l + j] = alpha

            # beta_j v_{j+1} = C^T p_j - alpha_j v_j - (components along V).
            var z = _apply(A, P[j], not flip, nr)
            _orthogonalize[dt](z, V, j + 1, nr, coeffs)
            var beta = _nrm2[dt](z, nr)
            if not isfinite(beta) or not isfinite(alpha):
                raise ScijoError.numerical(
                    "Lanczos vector became non-finite", fname
                )
            anorm = max(anorm, beta)
            var invariant = beta <= Scalar[dt](l) * eps * anorm
            if j < l - 1:
                if invariant:
                    var q = _random_orthonormal[dt](rng, V, j + 1, nr)
                    if not q:
                        raise ScijoError.numerical(
                            "could not extend the right basis", fname
                        )
                    beta = 0
                    V.append(q.take())
                else:
                    _scal[dt](z, Scalar[dt](1) / beta, nr)
                    V.append(z^)
                B[j * l + j + 1] = beta
            else:
                beta_last = 0 if invariant else beta
                resid = z^

        # Projected problem B = U_B diag(sigma) V_B^T (sigma descending).
        var Bm = zeros[dt](Shape(l, l))
        for i in range(l * l):
            Bm.unsafe_store(i, B[i])
        var dec = svd(Bm)
        var sig_desc = List[Scalar[dt]](capacity=l)
        for i in range(l):
            sig_desc.append(dec[1].item(i))
        # Order by preference: LM takes svd's descending order, SM reverses.
        var order = List[Int](capacity=l)
        for t in range(l):
            order.append(t if which == "LM" else l - 1 - t)

        # Residual of triplet i: ||C^T u_i - sigma_i v_i|| =
        # |beta_last * U_B[l-1, i]| (C v_i = sigma_i u_i holds exactly).
        var all_ok = True
        for t in range(k):
            var i = order[t]
            var res = abs(beta_last * dec[0].item(l - 1, i))
            if res > tol_eff * max(sig_desc[i], Scalar[dt](1)):
                all_ok = False
                break

        if all_ok:
            var wanted = List[Int](capacity=k)
            for t in range(k):
                wanted.append(order[t])
            var asc = _sort_ascending[dt](sig_desc, wanted)
            var U_out = zeros[dt](Shape(mrows, k))
            var s_out = zeros[dt](Shape(k))
            var Vt_out = zeros[dt](Shape(k, ncols))
            var cu = List[Scalar[dt]](length=l, fill=0)
            var cv = List[Scalar[dt]](length=l, fill=0)
            for c in range(k):
                var i = asc[c]
                s_out.unsafe_store(c, sig_desc[i])
                for j in range(l):
                    cu[j] = dec[0].item(j, i)
                    cv[j] = dec[2].item(i, j)
                var left = _combine[dt](P, cu, nl)
                var right = _combine[dt](V, cv, nr)
                # For C = A^T the roles of the two bases swap.
                for r in range(mrows):
                    var val = left.unsafe_load(
                        r
                    ) if not flip else right.unsafe_load(r)
                    U_out.unsafe_store(r * k + c, val)
                for r in range(ncols):
                    var val = right.unsafe_load(
                        r
                    ) if not flip else left.unsafe_load(r)
                    Vt_out.unsafe_store(c * ncols + r, val)
            return (U_out^, s_out^, Vt_out^)

        # Thick restart (Baglama & Reichel 2005, Sec. 2): keep p Ritz
        # triplets; B becomes diag(sigma) with the arrow column
        # rho_i = beta_last * U_B[l-1, i], and v_p is the residual.
        var newV = List[NDArray[dt]]()
        var newP = List[NDArray[dt]]()
        var cu = List[Scalar[dt]](length=l, fill=0)
        var cv = List[Scalar[dt]](length=l, fill=0)
        for i in range(l * l):
            B[i] = 0
        for t in range(p):
            var i = order[t]
            for j in range(l):
                cu[j] = dec[0].item(j, i)
                cv[j] = dec[2].item(i, j)
            newP.append(_combine[dt](P, cu, nl))
            newV.append(_combine[dt](V, cv, nr))
            B[t * l + t] = sig_desc[i]
            B[t * l + p] = beta_last * dec[0].item(l - 1, i)
        if beta_last > 0:
            _scal[dt](resid, Scalar[dt](1) / beta_last, nr)
            newV.append(resid^)
            resid = _vec[dt](nr)
        else:
            var q = _random_orthonormal[dt](rng, newV, p, nr)
            if not q:
                raise ScijoError.numerical(
                    "could not extend the right basis", fname
                )
            newV.append(q.take())
        V = newV^
        P = newP^
        start = p

    raise ScijoError.convergence(
        "svds did not converge within maxiter="
        + String(max_restarts)
        + " restarts",
        fname,
    )
