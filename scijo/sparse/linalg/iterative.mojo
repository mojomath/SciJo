# ===----------------------------------------------------------------------=== #
# SciJo: Sparse linalg module - Krylov solvers for square systems
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Krylov Solvers (`scijo.sparse.linalg.iterative`)
===================================================
Iterative solvers for `A x = b` with a square `LinearOperator` `A`.

- `cg`       — Preconditioned conjugate gradient (SPD `A`).
- `minres`   — Preconditioned MINRES for symmetric, possibly indefinite `A`,
  optionally shifted: `(A - shift * I) x = b`.
- `bicgstab` — Right-preconditioned BiCGSTAB for nonsymmetric `A`.
- `gmres`    — Restarted, right-preconditioned GMRES(m).

Each has an unpreconditioned overload and one taking a preconditioner `M`
(a `LinearOperator` approximating `A^{-1}`, e.g. a Jacobi
`DiagonalLinearOperator`). The stopping rule of `cg`, `bicgstab` and
`gmres` is SciPy's: `||b - A x||_2 <= max(rtol * ||b||_2, atol)`. `minres`
uses `||b - (A - shift I) x||_2 <= rtol * ||b||_2`, confirmed on the true
residual (SciPy's `minres` uses a looser `||r|| / (||A|| ||x|| + ||b||)`
test, so SciJo's answer is at least as accurate).

Convergence is always declared on the true residual: when the recursive
residual of `cg` / `bicgstab` meets the target, `b - A x` is recomputed,
and if rounding has made the two drift apart the iteration continues from
the true residual (residual replacement). `info = 0` therefore guarantees
`residual_norm <= tol` for the returned `x`.

`info` follows SciPy: `0` converged, `> 0` iteration limit reached, `< 0`
breakdown (non-SPD curvature in `cg`, a vanishing BiCGSTAB scalar, an
indefinite preconditioner in `minres`, an exact Krylov breakdown in `gmres`
that did not meet the tolerance, or a non-finite iterate). The returned
`residual_norm` is always recomputed from the final `x`.

References:
    - Hestenes, M. R., & Stiefel, E. (1952). Methods of Conjugate Gradients
      for Solving Linear Systems. Journal of Research of the National
      Bureau of Standards, 49(6), 409-436.
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.
      SIAM. Algorithms 6.9 (GMRES with MGS), 9.1 (PCG), 9.5
      (right-preconditioned GMRES).
    - Paige, C. C., & Saunders, M. A. (1975). Solution of Sparse
      Indefinite Systems of Linear Equations. SIAM Journal on Numerical
      Analysis, 12(4), 617-629. DOI: 10.1137/0712047.
    - van der Vorst, H. A. (1992). Bi-CGSTAB: A Fast and Smoothly
      Converging Variant of Bi-CG for the Solution of Nonsymmetric Linear
      Systems. SIAM J. Sci. Stat. Comput., 13(2), 631-644.
      DOI: 10.1137/0913035.
    - Barrett, R., et al. (1994). Templates for the Solution of Linear
      Systems: Building Blocks for Iterative Methods. SIAM. Section 2.3.8
      (preconditioned BiCGSTAB).
    - Saad, Y., & Schultz, M. H. (1986). GMRES: A Generalized Minimal
      Residual Algorithm for Solving Nonsymmetric Linear Systems. SIAM J.
      Sci. Stat. Comput., 7(3), 856-869. DOI: 10.1137/0907058.
    - van der Vorst, H. A., & Ye, Q. (2000). Residual Replacement
      Strategies for Krylov Subspace Iterative Methods for the Convergence
      of True Residuals. SIAM J. Sci. Comput., 22(3), 835-852.
      DOI: 10.1137/S1064827599353865.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite, sqrt

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.sparse.operator import IdentityLinearOperator, LinearOperator
from ._helpers import (
    IterativeResult,
    _axpy,
    _check_nonneg,
    _check_square,
    _dot,
    _eps,
    _hypot,
    _load_vector,
    _nrm2,
    _orthogonalize,
    _own,
    _residual,
    _scal,
    _vec,
)


# ===----------------------------------------------------------------------=== #
# Shared setup
# ===----------------------------------------------------------------------=== #


struct _Setup[dtype: DType](Movable):
    """Validated inputs of a Krylov solve.

    Parameters:
        dtype: The floating-point data type.
    """

    var n: Int
    """Order of the system."""
    var b: NDArray[Self.dtype]
    """Solver-owned copy of the right-hand side."""
    var x: NDArray[Self.dtype]
    """Initial iterate (`x0` or zeros)."""
    var bnorm: Scalar[Self.dtype]
    """`||b||_2`."""
    var tol: Scalar[Self.dtype]
    """Absolute residual target."""
    var maxiter: Int
    """Effective iteration limit."""

    def __init__(
        out self,
        n: Int,
        var b: NDArray[Self.dtype],
        var x: NDArray[Self.dtype],
        bnorm: Scalar[Self.dtype],
        tol: Scalar[Self.dtype],
        maxiter: Int,
    ):
        """Store validated inputs.

        Args:
            n: Order of the system.
            b: Right-hand side.
            x: Initial iterate.
            bnorm: `||b||_2`.
            tol: Absolute residual target.
            maxiter: Iteration limit.
        """
        self.n = n
        self.b = b^
        self.x = x^
        self.bnorm = bnorm
        self.tol = tol
        self.maxiter = maxiter

    def take_x(deinit self) -> NDArray[Self.dtype]:
        """Consume the setup and return the current iterate.

        Returns:
            The iterate `x`.
        """
        return self.x^


def _setup[
    Op: LinearOperator, Precond: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    M: Precond,
    x0: Optional[NDArray[Op.element_dtype]],
    rtol: Scalar[Op.element_dtype],
    atol: Scalar[Op.element_dtype],
    maxiter: Int,
    maxiter_factor: Int,
    fname: String,
) raises -> _Setup[Op.element_dtype]:
    """Validate a Krylov solve and build its starting state.

    Parameters:
        Op: The operator type.
        Precond: The preconditioner type.

    Args:
        A: Square operator.
        b: Right-hand side.
        M: Preconditioner.
        x0: Optional initial guess.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        maxiter: Requested iteration limit (`<= 0` for the default).
        maxiter_factor: Default limit is `maxiter_factor * n`.
        fname: Function name reported as the error location.

    Returns:
        The validated setup.

    Raises:
        ScijoError: `shape`, `domain`, or `invalid_argument` on bad input.
    """
    comptime dt = Op.element_dtype
    var n = _check_square(A, fname)
    var bb = _load_vector[dt](b, n, "b", fname)
    var x = _vec[dt](n)
    if x0:
        x = _load_vector[dt](x0.value(), n, "x0", fname)
    _check_nonneg[dt](rtol, "rtol", fname)
    _check_nonneg[dt](atol, "atol", fname)
    var mshape = M.shape()
    if mshape[0] != n or mshape[1] != n:
        raise ScijoError.shape(
            "Preconditioner must be ("
            + String(n)
            + ", "
            + String(n)
            + "), got ("
            + String(mshape[0])
            + ", "
            + String(mshape[1])
            + ")",
            fname,
        )
    var bnorm = _nrm2[dt](bb, n)
    var tol = max(rtol * bnorm, atol)
    var limit = maxiter if maxiter > 0 else maxiter_factor * n
    return _Setup[dt](n, bb^, x^, bnorm, tol, limit)


def _precond[
    dtype: DType, Precond: LinearOperator
](M: Precond, x: NDArray[dtype], n: Int) raises -> NDArray[dtype]:
    """Apply the preconditioner, `z = M @ x`.

    Parameters:
        dtype: The floating-point data type.
        Precond: The preconditioner type.

    Args:
        M: Preconditioner.
        x: Input vector.
        n: Vector length.

    Returns:
        `M @ x` as a C-contiguous vector.
    """
    comptime assert (
        dtype == Precond.element_dtype
    ), "SciJo [sparse.linalg]: preconditioner dtype must match A"
    var y = M.matvec(rebind[NDArray[Precond.element_dtype]](x))
    return _own[dtype](rebind_var[NDArray[dtype]](y^), n)


def _finish[
    Op: LinearOperator
](
    A: Op,
    var st: _Setup[Op.element_dtype],
    info: Int,
    iterations: Int,
    shift: Scalar[Op.element_dtype] = 0,
) raises -> IterativeResult[Op.element_dtype]:
    """Build the result, recomputing the true residual norm.

    Parameters:
        Op: The operator type.

    Args:
        A: Square operator.
        st: Solve state (consumed).
        info: Convergence status.
        iterations: Iterations performed.
        shift: Diagonal shift (`minres`).

    Returns:
        The result.
    """
    var r = _residual(A, st.b, st.x, st.n, shift)
    var rnorm = _nrm2[Op.element_dtype](r, st.n)
    return IterativeResult[Op.element_dtype](
        st^.take_x(), info, iterations, rnorm
    )


def _zero_rhs[dtype: DType](n: Int) raises -> IterativeResult[dtype]:
    """Return the exact answer `x = 0` for `b = 0`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n: Order of the system.

    Returns:
        A converged result with `x = 0`.
    """
    return IterativeResult[dtype](_vec[dtype](n), 0, 0, Scalar[dtype](0))


# ===----------------------------------------------------------------------=== #
# Conjugate gradient
# ===----------------------------------------------------------------------=== #


def cg[
    Op: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    x0: Optional[NDArray[Op.element_dtype]] = None,
    rtol: Scalar[Op.element_dtype] = 1e-5,
    atol: Scalar[Op.element_dtype] = 0.0,
    maxiter: Int = -1,
) raises -> IterativeResult[Op.element_dtype]:
    """Solve `A x = b` for symmetric positive-definite `A` by conjugate
    gradients.

    Parameters:
        Op: Inferred operator type.

    Args:
        A: Square SPD operator.
        b: Right-hand side of length `n`.
        x0: Initial guess (default zeros).
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        maxiter: Iteration limit (`<= 0` means `10 * n`).

    Returns:
        The `IterativeResult`.

    Raises:
        ScijoError: `shape` for a non-square `A` or mismatched vectors,
            `domain` for non-finite `b`/`x0`, `invalid_argument` for bad
            tolerances.
    """
    var n = _check_square(A, "cg")
    return cg(
        A,
        b,
        IdentityLinearOperator[Op.element_dtype](n),
        x0,
        rtol,
        atol,
        maxiter,
    )


def cg[
    Op: LinearOperator, Precond: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    M: Precond,
    x0: Optional[NDArray[Op.element_dtype]] = None,
    rtol: Scalar[Op.element_dtype] = 1e-5,
    atol: Scalar[Op.element_dtype] = 0.0,
    maxiter: Int = -1,
) raises -> IterativeResult[Op.element_dtype]:
    """Solve `A x = b` for SPD `A` by preconditioned conjugate gradients.

    Standard PCG (Hestenes & Stiefel 1952; Saad 2003, Alg. 9.1). Returns
    `info = -1` if a curvature `p^T A p` or `rho = r^T M r` is not positive
    or not finite.

    Parameters:
        Op: Inferred operator type.
        Precond: Inferred preconditioner type.

    Args:
        A: Square SPD operator.
        b: Right-hand side of length `n`.
        M: SPD preconditioner approximating `A^{-1}`, shape `(n, n)`.
        x0: Initial guess (default zeros).
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        maxiter: Iteration limit (`<= 0` means `10 * n`).

    Returns:
        The `IterativeResult`.

    Raises:
        ScijoError: `shape` for a non-square `A` or mismatched vectors or
            preconditioner, `domain` for non-finite `b`/`x0`,
            `invalid_argument` for bad tolerances.
    """
    comptime dt = Op.element_dtype
    var st = _setup(A, b, M, x0, rtol, atol, maxiter, 10, "cg")
    var n = st.n
    if st.bnorm == 0:
        return _zero_rhs[dt](n)
    var r = _residual(A, st.b, st.x, n)
    if _nrm2[dt](r, n) <= st.tol:
        return _finish(A, st^, 0, 0)
    var z = _precond[dt](M, r, n)
    var rho = _dot[dt](r, z, n)
    var p = z^
    for it in range(1, st.maxiter + 1):
        if not (rho > 0) or not isfinite(rho):
            return _finish(A, st^, -1, it - 1)
        var q = _own(A.matvec(p), n)
        var pq = _dot[dt](p, q, n)
        if not (pq > 0) or not isfinite(pq):
            return _finish(A, st^, -1, it - 1)
        var alpha = rho / pq
        _axpy[dt](st.x, alpha, p, n)
        _axpy[dt](r, -alpha, q, n)
        var rnorm = _nrm2[dt](r, n)
        if not isfinite(rnorm):
            return _finish(A, st^, -1, it)
        if rnorm <= st.tol:
            # Confirm on the true residual; on drift, replace the recursive
            # residual and keep iterating (van der Vorst & Ye 2000).
            r = _residual(A, st.b, st.x, n)
            if _nrm2[dt](r, n) <= st.tol:
                return _finish(A, st^, 0, it)
        var zn = _precond[dt](M, r, n)
        var rho_new = _dot[dt](r, zn, n)
        var beta = rho_new / rho
        for i in range(n):
            p.unsafe_store(i, zn.unsafe_load(i) + beta * p.unsafe_load(i))
        rho = rho_new
    var limit = st.maxiter
    return _finish(A, st^, limit, limit)


# ===----------------------------------------------------------------------=== #
# MINRES
# ===----------------------------------------------------------------------=== #


def minres[
    Op: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    x0: Optional[NDArray[Op.element_dtype]] = None,
    rtol: Scalar[Op.element_dtype] = 1e-5,
    shift: Scalar[Op.element_dtype] = 0.0,
    maxiter: Int = -1,
) raises -> IterativeResult[Op.element_dtype]:
    """Solve `(A - shift * I) x = b` for symmetric `A` by MINRES.

    Parameters:
        Op: Inferred operator type.

    Args:
        A: Square symmetric (possibly indefinite) operator.
        b: Right-hand side of length `n`.
        x0: Initial guess (default zeros).
        rtol: Relative tolerance on `||b - (A - shift I) x|| / ||b||`.
        shift: Diagonal shift.
        maxiter: Iteration limit (`<= 0` means `5 * n`).

    Returns:
        The `IterativeResult`.

    Raises:
        ScijoError: `shape` for a non-square `A` or mismatched vectors,
            `domain` for non-finite `b`/`x0`, `invalid_argument` for a bad
            `rtol` or non-finite `shift`.
    """
    var n = _check_square(A, "minres")
    return minres(
        A,
        b,
        IdentityLinearOperator[Op.element_dtype](n),
        x0,
        rtol,
        shift,
        maxiter,
    )


def minres[
    Op: LinearOperator, Precond: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    M: Precond,
    x0: Optional[NDArray[Op.element_dtype]] = None,
    rtol: Scalar[Op.element_dtype] = 1e-5,
    shift: Scalar[Op.element_dtype] = 0.0,
    maxiter: Int = -1,
) raises -> IterativeResult[Op.element_dtype]:
    """Solve `(A - shift * I) x = b` for symmetric `A` by preconditioned
    MINRES.

    Lanczos three-term recurrence on `M^{1/2} (A - shift I) M^{1/2}` with
    the QR factorization of the tridiagonal matrix by Givens rotations and
    short-recurrence iterate updates (Paige & Saunders 1975). The
    preconditioned residual estimate triggers a check of the true residual
    `||b - (A - shift I) x||_2 <= rtol * ||b||_2`, which decides
    convergence. Returns `info = -1` if `M` is found not to be positive
    definite or an iterate becomes non-finite.

    Parameters:
        Op: Inferred operator type.
        Precond: Inferred preconditioner type.

    Args:
        A: Square symmetric operator.
        b: Right-hand side of length `n`.
        M: Symmetric positive-definite preconditioner, shape `(n, n)`.
        x0: Initial guess (default zeros).
        rtol: Relative tolerance.
        shift: Diagonal shift.
        maxiter: Iteration limit (`<= 0` means `5 * n`).

    Returns:
        The `IterativeResult`.

    Raises:
        ScijoError: `shape` for a non-square `A` or mismatched vectors or
            preconditioner, `domain` for non-finite `b`/`x0`,
            `invalid_argument` for a bad `rtol` or non-finite `shift`.
    """
    comptime dt = Op.element_dtype
    if not isfinite(shift):
        raise ScijoError.invalid_argument("shift must be finite", "minres")
    var st = _setup(A, b, M, x0, rtol, Scalar[dt](0), maxiter, 5, "minres")
    var n = st.n
    if st.bnorm == 0:
        return _zero_rhs[dt](n)
    var eps = _eps[dt]()

    var r1 = _residual(A, st.b, st.x, n, shift)
    if _nrm2[dt](r1, n) <= st.tol:
        return _finish(A, st^, 0, 0, shift)
    var y = _precond[dt](M, r1, n)
    var beta1 = _dot[dt](r1, y, n)
    if not (beta1 > 0) or not isfinite(beta1):
        return _finish(A, st^, -1, 0, shift)
    beta1 = sqrt(beta1)

    var oldb: Scalar[dt] = 0
    var beta = beta1
    var dbar: Scalar[dt] = 0
    var epsln: Scalar[dt] = 0
    var phibar = beta1
    var cs: Scalar[dt] = -1
    var sn: Scalar[dt] = 0
    var w = _vec[dt](n)
    var w2 = _vec[dt](n)
    var r2 = r1.copy()

    for it in range(1, st.maxiter + 1):
        var v = y.copy()
        _scal[dt](v, Scalar[dt](1) / beta, n)
        var yn = _own(A.matvec(v), n)
        _axpy[dt](yn, -shift, v, n)
        if it >= 2:
            _axpy[dt](yn, -(beta / oldb), r1, n)
        var alfa = _dot[dt](v, yn, n)
        _axpy[dt](yn, -(alfa / beta), r2, n)
        r1 = r2^
        r2 = yn^
        y = _precond[dt](M, r2, n)
        oldb = beta
        var beta_sq = _dot[dt](r2, y, n)
        if beta_sq < 0 or not isfinite(beta_sq):
            return _finish(A, st^, -1, it, shift)
        beta = sqrt(beta_sq)

        var oldeps = epsln
        var delta = cs * dbar + sn * alfa
        var gbar = sn * dbar - cs * alfa
        epsln = sn * beta
        dbar = -cs * beta
        var gamma = max(_hypot[dt](gbar, beta), eps)
        cs = gbar / gamma
        sn = beta / gamma
        var phi = cs * phibar
        phibar = sn * phibar

        var w1 = w2^
        w2 = w^
        w = _vec[dt](n)
        var inv = Scalar[dt](1) / gamma
        for i in range(n):
            w.unsafe_store(
                i,
                (
                    v.unsafe_load(i)
                    - oldeps * w1.unsafe_load(i)
                    - delta * w2.unsafe_load(i)
                )
                * inv,
            )
        _axpy[dt](st.x, phi, w, n)
        if not isfinite(phibar) or not isfinite(phi):
            return _finish(A, st^, -1, it, shift)

        # The recursive estimate is the M-norm of the residual; confirm on
        # the true 2-norm before declaring convergence.
        if phibar <= rtol * beta1 or beta == 0:
            var rt = _residual(A, st.b, st.x, n, shift)
            if _nrm2[dt](rt, n) <= st.tol:
                return _finish(A, st^, 0, it, shift)
            if beta == 0:
                return _finish(A, st^, -1, it, shift)
    var limit = st.maxiter
    return _finish(A, st^, limit, limit, shift)


# ===----------------------------------------------------------------------=== #
# BiCGSTAB
# ===----------------------------------------------------------------------=== #


def bicgstab[
    Op: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    x0: Optional[NDArray[Op.element_dtype]] = None,
    rtol: Scalar[Op.element_dtype] = 1e-5,
    atol: Scalar[Op.element_dtype] = 0.0,
    maxiter: Int = -1,
) raises -> IterativeResult[Op.element_dtype]:
    """Solve `A x = b` for general square `A` by BiCGSTAB.

    Parameters:
        Op: Inferred operator type.

    Args:
        A: Square operator.
        b: Right-hand side of length `n`.
        x0: Initial guess (default zeros).
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        maxiter: Iteration limit (`<= 0` means `10 * n`).

    Returns:
        The `IterativeResult`.

    Raises:
        ScijoError: `shape` for a non-square `A` or mismatched vectors,
            `domain` for non-finite `b`/`x0`, `invalid_argument` for bad
            tolerances.
    """
    var n = _check_square(A, "bicgstab")
    return bicgstab(
        A,
        b,
        IdentityLinearOperator[Op.element_dtype](n),
        x0,
        rtol,
        atol,
        maxiter,
    )


def bicgstab[
    Op: LinearOperator, Precond: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    M: Precond,
    x0: Optional[NDArray[Op.element_dtype]] = None,
    rtol: Scalar[Op.element_dtype] = 1e-5,
    atol: Scalar[Op.element_dtype] = 0.0,
    maxiter: Int = -1,
) raises -> IterativeResult[Op.element_dtype]:
    """Solve `A x = b` for general square `A` by right-preconditioned
    BiCGSTAB.

    van der Vorst (1992), in the preconditioned form of Barrett et al.
    (1994, Sec. 2.3.8). Convergence is tested on the half-step residual
    `s` (skipping the second product when it already meets the tolerance)
    and on the full-step residual `r`. Returns `info = -1` when
    `rho = r_hat^T r`, `r_hat^T v`, or `t^T t` vanishes, or `omega == 0`,
    or an iterate becomes non-finite.

    Parameters:
        Op: Inferred operator type.
        Precond: Inferred preconditioner type.

    Args:
        A: Square operator.
        b: Right-hand side of length `n`.
        M: Preconditioner approximating `A^{-1}`, shape `(n, n)`.
        x0: Initial guess (default zeros).
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        maxiter: Iteration limit (`<= 0` means `10 * n`).

    Returns:
        The `IterativeResult`.

    Raises:
        ScijoError: `shape` for a non-square `A` or mismatched vectors or
            preconditioner, `domain` for non-finite `b`/`x0`,
            `invalid_argument` for bad tolerances.
    """
    comptime dt = Op.element_dtype
    var st = _setup(A, b, M, x0, rtol, atol, maxiter, 10, "bicgstab")
    var n = st.n
    if st.bnorm == 0:
        return _zero_rhs[dt](n)
    var r = _residual(A, st.b, st.x, n)
    if _nrm2[dt](r, n) <= st.tol:
        return _finish(A, st^, 0, 0)
    var r_hat = r.copy()
    var p = _vec[dt](n)
    var v = _vec[dt](n)
    var rho_old: Scalar[dt] = 1
    var alpha: Scalar[dt] = 1
    var omega: Scalar[dt] = 1

    for it in range(1, st.maxiter + 1):
        var rho = _dot[dt](r_hat, r, n)
        if rho == 0 or not isfinite(rho):
            return _finish(A, st^, -1, it - 1)
        if it == 1:
            p = r.copy()
        else:
            var beta = (rho / rho_old) * (alpha / omega)
            for i in range(n):
                p.unsafe_store(
                    i,
                    r.unsafe_load(i)
                    + beta * (p.unsafe_load(i) - omega * v.unsafe_load(i)),
                )
        var phat = _precond[dt](M, p, n)
        v = _own(A.matvec(phat), n)
        var rv = _dot[dt](r_hat, v, n)
        if rv == 0 or not isfinite(rv):
            return _finish(A, st^, -1, it - 1)
        alpha = rho / rv
        var s = r.copy()
        _axpy[dt](s, -alpha, v, n)
        if _nrm2[dt](s, n) <= st.tol:
            # Half-step exit, accepted only if the true residual agrees.
            var xh = st.x.copy()
            _axpy[dt](xh, alpha, phat, n)
            var rh = _residual(A, st.b, xh, n)
            if _nrm2[dt](rh, n) <= st.tol:
                st.x = xh^
                return _finish(A, st^, 0, it)
        var shat = _precond[dt](M, s, n)
        var t = _own(A.matvec(shat), n)
        var tt = _dot[dt](t, t, n)
        if tt == 0 or not isfinite(tt):
            return _finish(A, st^, -1, it - 1)
        omega = _dot[dt](t, s, n) / tt
        _axpy[dt](st.x, alpha, phat, n)
        _axpy[dt](st.x, omega, shat, n)
        r = s^
        _axpy[dt](r, -omega, t, n)
        var rnorm = _nrm2[dt](r, n)
        if not isfinite(rnorm):
            return _finish(A, st^, -1, it)
        if rnorm <= st.tol:
            # Confirm on the true residual; on drift, continue from it
            # (residual replacement, van der Vorst & Ye 2000).
            r = _residual(A, st.b, st.x, n)
            if _nrm2[dt](r, n) <= st.tol:
                return _finish(A, st^, 0, it)
        if omega == 0:
            return _finish(A, st^, -1, it)
        rho_old = rho
    var limit = st.maxiter
    return _finish(A, st^, limit, limit)


# ===----------------------------------------------------------------------=== #
# GMRES
# ===----------------------------------------------------------------------=== #


def gmres[
    Op: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    x0: Optional[NDArray[Op.element_dtype]] = None,
    rtol: Scalar[Op.element_dtype] = 1e-5,
    atol: Scalar[Op.element_dtype] = 0.0,
    restart: Int = 20,
    maxiter: Int = -1,
) raises -> IterativeResult[Op.element_dtype]:
    """Solve `A x = b` for general square `A` by restarted GMRES(m).

    Parameters:
        Op: Inferred operator type.

    Args:
        A: Square operator.
        b: Right-hand side of length `n`.
        x0: Initial guess (default zeros).
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        restart: Krylov dimension between restarts (`>= 1`, clamped to
            `n`).
        maxiter: Limit on restart cycles (`<= 0` means `10 * n`).

    Returns:
        The `IterativeResult`.

    Raises:
        ScijoError: `shape` for a non-square `A` or mismatched vectors,
            `domain` for non-finite `b`/`x0`, `invalid_argument` for bad
            tolerances or `restart < 1`.
    """
    var n = _check_square(A, "gmres")
    return gmres(
        A,
        b,
        IdentityLinearOperator[Op.element_dtype](n),
        x0,
        rtol,
        atol,
        restart,
        maxiter,
    )


def gmres[
    Op: LinearOperator, Precond: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    M: Precond,
    x0: Optional[NDArray[Op.element_dtype]] = None,
    rtol: Scalar[Op.element_dtype] = 1e-5,
    atol: Scalar[Op.element_dtype] = 0.0,
    restart: Int = 20,
    maxiter: Int = -1,
) raises -> IterativeResult[Op.element_dtype]:
    """Solve `A x = b` for general square `A` by right-preconditioned,
    restarted GMRES(m).

    Arnoldi on `A M` with modified Gram-Schmidt plus a DGKS second pass
    when cancellation is detected, and progressive Givens rotations of the
    Hessenberg matrix (Saad & Schultz 1986; Saad 2003, Alg. 9.5). With
    right preconditioning the rotated residual `|g_{j+1}|` is the true
    residual `||b - A x_j||_2` in exact arithmetic, so the inner loop stops
    on the actual target; each cycle ends with `x <- x + M (V y)` and a
    recomputed residual.

    `maxiter` bounds the number of restart cycles, as in SciPy;
    `iterations` counts the total inner (Arnoldi) steps. An exact Krylov
    breakdown that does not meet the tolerance returns `info = -1`.

    Parameters:
        Op: Inferred operator type.
        Precond: Inferred preconditioner type.

    Args:
        A: Square operator.
        b: Right-hand side of length `n`.
        M: Preconditioner approximating `A^{-1}`, shape `(n, n)`.
        x0: Initial guess (default zeros).
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        restart: Krylov dimension between restarts (`>= 1`, clamped to
            `n`).
        maxiter: Limit on restart cycles (`<= 0` means `10 * n`).

    Returns:
        The `IterativeResult`.

    Raises:
        ScijoError: `shape` for a non-square `A` or mismatched vectors or
            preconditioner, `domain` for non-finite `b`/`x0`,
            `invalid_argument` for bad tolerances or `restart < 1`.
    """
    comptime dt = Op.element_dtype
    if restart < 1:
        raise ScijoError.invalid_argument(
            "restart must be >= 1, got " + String(restart), "gmres"
        )
    var st = _setup(A, b, M, x0, rtol, atol, maxiter, 10, "gmres")
    var n = st.n
    if st.bnorm == 0:
        return _zero_rhs[dt](n)
    var eps = _eps[dt]()
    var m = min(restart, n)
    var r = _residual(A, st.b, st.x, n)
    var rnorm = _nrm2[dt](r, n)
    if rnorm <= st.tol:
        return _finish(A, st^, 0, 0)

    var inner = 0
    var coeffs = List[Scalar[dt]]()
    for _ in range(st.maxiter):
        var V = List[NDArray[dt]]()
        var v0 = r.copy()
        _scal[dt](v0, Scalar[dt](1) / rnorm, n)
        V.append(v0^)
        # Row-major (m + 1) x m Hessenberg matrix.
        var H = List[Scalar[dt]](length=(m + 1) * m, fill=0)
        var cs = List[Scalar[dt]](length=m, fill=0)
        var sn = List[Scalar[dt]](length=m, fill=0)
        var g = List[Scalar[dt]](length=m + 1, fill=0)
        g[0] = rnorm
        var k = 0
        var lucky = False
        for j in range(m):
            var z = _precond[dt](M, V[j], n)
            var w = _own(A.matvec(z), n)
            var wnorm0 = _nrm2[dt](w, n)
            _orthogonalize[dt](w, V, j + 1, n, coeffs)
            for i in range(j + 1):
                H[i * m + j] = coeffs[i]
            var hnext = _nrm2[dt](w, n)
            H[(j + 1) * m + j] = hnext
            for i in range(j):
                var a = H[i * m + j]
                var c = H[(i + 1) * m + j]
                H[i * m + j] = cs[i] * a + sn[i] * c
                H[(i + 1) * m + j] = -sn[i] * a + cs[i] * c
            var a = H[j * m + j]
            var c = H[(j + 1) * m + j]
            var rr = _hypot[dt](a, c)
            if rr == 0:
                cs[j] = 1
                sn[j] = 0
            else:
                cs[j] = a / rr
                sn[j] = c / rr
            H[j * m + j] = rr
            H[(j + 1) * m + j] = 0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            k = j + 1
            inner += 1
            if not isfinite(rr) or not isfinite(g[j + 1]):
                return _finish(A, st^, -1, inner)
            if hnext <= eps * wnorm0:
                lucky = True
            if abs(g[j + 1]) <= st.tol or lucky:
                break
            _scal[dt](w, Scalar[dt](1) / hnext, n)
            V.append(w^)

        var y = List[Scalar[dt]](length=k, fill=0)
        for i in range(k - 1, -1, -1):
            var acc = g[i]
            for l in range(i + 1, k):
                acc -= H[i * m + l] * y[l]
            var d = H[i * m + i]
            y[i] = acc / d if d != 0 else Scalar[dt](0)
        var u = _vec[dt](n)
        for i in range(k):
            _axpy[dt](u, y[i], V[i], n)
        var du = _precond[dt](M, u, n)
        _axpy[dt](st.x, Scalar[dt](1), du, n)
        r = _residual(A, st.b, st.x, n)
        rnorm = _nrm2[dt](r, n)
        if not isfinite(rnorm):
            return _finish(A, st^, -1, inner)
        if rnorm <= st.tol:
            return _finish(A, st^, 0, inner)
        if lucky:
            return _finish(A, st^, -1, inner)
    var limit = st.maxiter
    return _finish(A, st^, limit, inner)
