# ===----------------------------------------------------------------------=== #
# SciJo: Sparse linalg module - LSQR least-squares solver
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""LSQR (`scijo.sparse.linalg.lsqr`)
====================================
`lsqr` solves `min ||A x - b||_2` (optionally damped, `min ||A x - b||^2 +
damp^2 ||x||^2`) for a rectangular `LinearOperator` `A` of shape `(m, n)`
using Golub-Kahan bidiagonalization and the QR factorization of the
bidiagonal matrix by Givens rotations (Paige & Saunders 1982).

The stopping tests and the `istop` codes are those of the reference LSQR
and `scipy.sparse.linalg.lsqr`:

| istop | meaning                                                         |
|-------|-----------------------------------------------------------------|
| 0     | `x = 0` (or `x0`) is the exact solution                         |
| 1     | `x` approximately solves `A x = b` (test on `btol`, `atol`)     |
| 2     | `x` approximately solves the least-squares problem (`atol`)     |
| 3     | the condition estimate exceeded `conlim`                        |
| 4     | as 1, at machine precision                                      |
| 5     | as 2, at machine precision                                      |
| 6     | the condition estimate exceeded `1 / eps`                       |
| 7     | the iteration limit was reached                                 |

The returned `r1norm` (`||b - A x||`) and `xnorm` (`||x||`) are recomputed
from the final iterate, `r2norm = sqrt(r1norm^2 + damp^2 xnorm^2)`, and
`anorm`, `acond`, `arnorm` are LSQR's running estimates.

With `x0`, LSQR solves for the correction `dx` on `b - A x0`, so `damp`
penalises `||x - x0||` (SciPy semantics) while `r2norm` above uses
`||x||`; the two coincide when `x0` is omitted.

References:
    - Paige, C. C., & Saunders, M. A. (1982). LSQR: An Algorithm for Sparse
      Linear Equations and Sparse Least Squares. ACM Transactions on
      Mathematical Software, 8(1), 43-71. DOI: 10.1145/355984.355989
      (Sec. 4 recurrences; Sec. 5 estimates of `||A||`, `cond(A)`,
      `||r||`, `||A^T r||`, `||x||`; Sec. 6 stopping rules S1-S3).
    - Choi, S.-C. T. (2006). Iterative Methods for Singular Linear
      Equations and Least-Squares Problems. PhD thesis, Stanford
      University (`SymOrtho`, the stable Givens rotation; as cited by
      SciPy's `lsqr`; table number not verified).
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
from scijo.sparse.operator import LinearOperator
from ._helpers import (
    _axpy,
    _check_nonneg,
    _dot,
    _eps,
    _load_vector,
    _nrm2,
    _own,
    _scal,
    _vec,
)


struct LSQRResult[dtype: DType = DType.float64](Copyable, Movable, Writable):
    """Result of `lsqr`, mirroring `scipy.sparse.linalg.lsqr`'s outputs.

    Parameters:
        dtype: The floating-point data type.
    """

    var x: NDArray[Self.dtype]
    """Approximate solution of length `n`."""
    var istop: Int
    """Stopping reason, `0`-`7` (see the module docstring)."""
    var itn: Int
    """Number of iterations performed."""
    var r1norm: Scalar[Self.dtype]
    """`||b - A x||_2` of the returned `x`."""
    var r2norm: Scalar[Self.dtype]
    """`sqrt(r1norm^2 + damp^2 ||x||^2)`."""
    var anorm: Scalar[Self.dtype]
    """Estimate of the Frobenius norm of `[A; damp I]`."""
    var acond: Scalar[Self.dtype]
    """Estimate of the condition number of `[A; damp I]`."""
    var arnorm: Scalar[Self.dtype]
    """Estimate of `||A^T r - damp^2 x||_2`."""
    var xnorm: Scalar[Self.dtype]
    """`||x||_2` of the returned `x`."""

    def __init__(
        out self,
        var x: NDArray[Self.dtype],
        istop: Int,
        itn: Int,
        r1norm: Scalar[Self.dtype],
        r2norm: Scalar[Self.dtype],
        anorm: Scalar[Self.dtype],
        acond: Scalar[Self.dtype],
        arnorm: Scalar[Self.dtype],
        xnorm: Scalar[Self.dtype],
    ):
        """Build a result.

        Args:
            x: Solution.
            istop: Stopping reason.
            itn: Iterations.
            r1norm: Residual norm.
            r2norm: Damped residual norm.
            anorm: Norm estimate.
            acond: Condition estimate.
            arnorm: Normal-equation residual estimate.
            xnorm: Solution norm.
        """
        self.x = x^
        self.istop = istop
        self.itn = itn
        self.r1norm = r1norm
        self.r2norm = r2norm
        self.anorm = anorm
        self.acond = acond
        self.arnorm = arnorm
        self.xnorm = xnorm

    def converged(self) -> Bool:
        """Return whether a tolerance test was met (`istop` in
        `{0, 1, 2, 4, 5}`).

        Returns:
            `False` for the `conlim`, `1 / eps` condition, and
            iteration-limit stops (`3`, `6`, `7`).
        """
        return (
            self.istop == 0
            or self.istop == 1
            or self.istop == 2
            or self.istop == 4
            or self.istop == 5
        )

    def write_to(self, mut writer: Some[Writer]):
        """Write a one-line summary of the result.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write(
            "LSQRResult(istop=",
            self.istop,
            ", itn=",
            self.itn,
            ", r1norm=",
            self.r1norm,
            ", r2norm=",
            self.r2norm,
            ", anorm=",
            self.anorm,
            ", acond=",
            self.acond,
            ", arnorm=",
            self.arnorm,
            ", xnorm=",
            self.xnorm,
            ")",
        )


def _sym_ortho[
    dtype: DType
](a: Scalar[dtype], b: Scalar[dtype]) -> Tuple[
    Scalar[dtype], Scalar[dtype], Scalar[dtype]
]:
    """Return `(c, s, r)` with `[c s; -s c] [a; b] = [r; 0]` (SymOrtho,
    Choi 2006).

    Parameters:
        dtype: The floating-point data type.

    Args:
        a: First component.
        b: Component to eliminate.

    Returns:
        Cosine, sine, and `r = sqrt(a^2 + b^2)` (signed as in SymOrtho).
    """
    comptime one = Scalar[dtype](1)

    @always_inline
    def sign(v: Scalar[dtype]) -> Scalar[dtype]:
        return one if v > 0 else (-one if v < 0 else Scalar[dtype](0))

    if b == 0:
        return (sign(a), Scalar[dtype](0), abs(a))
    if a == 0:
        return (Scalar[dtype](0), sign(b), abs(b))
    if abs(b) > abs(a):
        var tau = a / b
        var s = sign(b) / sqrt(one + tau * tau)
        var c = s * tau
        return (c, s, b / s)
    var tau = b / a
    var c = sign(a) / sqrt(one + tau * tau)
    var s = c * tau
    return (c, s, a / c)


def lsqr[
    Op: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    damp: Scalar[Op.element_dtype] = 0.0,
    atol: Scalar[Op.element_dtype] = 1e-6,
    btol: Scalar[Op.element_dtype] = 1e-6,
    conlim: Scalar[Op.element_dtype] = 1e8,
    iter_lim: Int = -1,
    x0: Optional[NDArray[Op.element_dtype]] = None,
) raises -> LSQRResult[Op.element_dtype]:
    """Solve `min ||A x - b||_2^2 + damp^2 ||x||_2^2` by LSQR.

    Works for square, overdetermined, and underdetermined `A`; for a
    consistent underdetermined system from `x0 = 0` it converges to the
    minimum-norm solution. Only `A.matvec` and `A.rmatvec` are used.

    Parameters:
        Op: Inferred operator type.

    Args:
        A: Operator of shape `(m, n)`.
        b: Right-hand side of length `m`.
        damp: Tikhonov damping factor (`>= 0`).
        atol: Relative tolerance on `A` (stopping rules S1, S2).
        btol: Relative tolerance on `b` (stopping rule S1).
        conlim: Stop when the condition estimate exceeds this (`0`
            disables the test).
        iter_lim: Iteration limit (`<= 0` means `2 * n`).
        x0: Initial guess of length `n` (default zeros).

    Returns:
        The `LSQRResult`.

    Raises:
        ScijoError: `shape` if `b` or `x0` has the wrong shape, `domain`
            for non-finite `b`/`x0`, `invalid_argument` for negative or
            non-finite `damp`, `atol`, `btol`, `conlim`; `numerical` if
            an iterate overflows to a non-finite value (no `istop` code
            describes this).
    """
    comptime dt = Op.element_dtype
    comptime fname = "lsqr"
    var shp = A.shape()
    var m = shp[0]
    var n = shp[1]
    var bb = _load_vector[dt](b, m, "b", fname)
    _check_nonneg[dt](damp, "damp", fname)
    _check_nonneg[dt](atol, "atol", fname)
    _check_nonneg[dt](btol, "btol", fname)
    _check_nonneg[dt](conlim, "conlim", fname)
    var x = _vec[dt](n)
    if x0:
        x = _load_vector[dt](x0.value(), n, "x0", fname)
    var limit = iter_lim if iter_lim > 0 else 2 * n
    var eps = _eps[dt]()
    comptime zero = Scalar[dt](0)
    comptime one = Scalar[dt](1)

    var ctol = one / conlim if conlim > 0 else zero
    var anorm = zero
    var acond = zero
    var dampsq = damp * damp
    var ddnorm = zero
    var res2 = zero
    var xxnorm = zero
    var z = zero
    var cs2 = -one
    var sn2 = zero

    var u = bb.copy()
    if x0:
        var ax = _own(A.matvec(x), m)
        _axpy[dt](u, -one, ax, m)
    var beta = _nrm2[dt](u, m)
    # Use the norm of the shifted RHS `b - A x0` (matching SciPy's `lsqr`),
    # so `bnorm > 0` whenever `arnorm != 0` even when `b == 0` and `x0 != 0`.
    var bnorm = beta
    var v = _vec[dt](n)
    var alfa = zero
    if beta > 0:
        _scal[dt](u, one / beta, m)
        v = _own(A.rmatvec(u), n)
        alfa = _nrm2[dt](v, n)
    if alfa > 0:
        _scal[dt](v, one / alfa, n)
    var w = v.copy()
    var rhobar = alfa
    var phibar = beta
    var arnorm = alfa * beta
    var istop = 0
    var itn = 0

    if arnorm != 0:
        while itn < limit:
            itn += 1
            # Bidiagonalization: beta u = A v - alfa u,
            # alfa v = A^T u - beta v (Paige & Saunders 1982, Sec. 3).
            var av = _own(A.matvec(v), m)
            _scal[dt](u, -alfa, m)
            _axpy[dt](u, one, av, m)
            beta = _nrm2[dt](u, m)
            if beta > 0:
                _scal[dt](u, one / beta, m)
                anorm = sqrt(anorm * anorm + alfa * alfa + beta * beta + dampsq)
                var atu = _own(A.rmatvec(u), n)
                _scal[dt](v, -beta, n)
                _axpy[dt](v, one, atu, n)
                alfa = _nrm2[dt](v, n)
                if alfa > 0:
                    _scal[dt](v, one / alfa, n)

            # Eliminate the damping term (Sec. 4, eq. 4.12 with damp).
            var rhobar1 = rhobar
            var psi = zero
            if damp > 0:
                rhobar1 = sqrt(rhobar * rhobar + dampsq)
                var cs1 = rhobar / rhobar1
                var sn1 = damp / rhobar1
                psi = sn1 * phibar
                phibar = cs1 * phibar

            # Eliminate beta: plane rotation on the lower bidiagonal.
            var rot = _sym_ortho[dt](rhobar1, beta)
            var cs = rot[0]
            var sn = rot[1]
            var rho = rot[2]
            var theta = sn * alfa
            rhobar = -cs * alfa
            var phi = cs * phibar
            phibar = sn * phibar
            var tau = sn * phi

            # Update x and w (Sec. 4, eq. 4.13).
            var t1 = phi / rho
            var t2 = -theta / rho
            var dk2 = zero
            for i in range(n):
                var wi = w.unsafe_load(i)
                var dki = wi / rho
                dk2 += dki * dki
                x.unsafe_store(i, x.unsafe_load(i) + t1 * wi)
                w.unsafe_store(i, v.unsafe_load(i) + t2 * wi)
            ddnorm += dk2

            # Estimate ||x|| by the rotation of Sec. 5.4 (used by rule S1).
            var delta = sn2 * rho
            var gambar = -cs2 * rho
            var rhs = phi - delta * z
            var zbar = rhs / gambar
            var xnorm_est = sqrt(xxnorm + zbar * zbar)
            var gamma = sqrt(gambar * gambar + theta * theta)
            cs2 = gambar / gamma
            sn2 = theta / gamma
            z = rhs / gamma
            xxnorm += z * z

            # Estimates of cond(A), ||r||, ||A^T r|| (Sec. 5.1-5.3).
            acond = anorm * sqrt(ddnorm)
            var res1 = phibar * phibar
            res2 += psi * psi
            var rnorm = sqrt(res1 + res2)
            arnorm = alfa * abs(tau)

            if not isfinite(rnorm) or not isfinite(t1):
                raise ScijoError.numerical(
                    "LSQR iterate became non-finite", fname
                )

            # Stopping rules S1-S3 (Sec. 6).
            var test1 = rnorm / bnorm
            var test2 = arnorm / (anorm * rnorm + eps)
            var test3 = one / (acond + eps)
            var t1s = test1 / (one + anorm * xnorm_est / bnorm)
            var rtol = btol + atol * anorm * xnorm_est / bnorm

            if itn >= limit:
                istop = 7
            if one + test3 <= one:
                istop = 6
            if one + test2 <= one:
                istop = 5
            if one + t1s <= one:
                istop = 4
            if test3 <= ctol:
                istop = 3
            if test2 <= atol:
                istop = 2
            if test1 <= rtol:
                istop = 1
            if istop != 0:
                break

    var r = bb^
    var ax = _own(A.matvec(x), m)
    _axpy[dt](r, -one, ax, m)
    var r1norm = _nrm2[dt](r, m)
    var xnorm = _nrm2[dt](x, n)
    var r2norm = sqrt(r1norm * r1norm + dampsq * xnorm * xnorm)
    return LSQRResult[dt](
        x^, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm
    )
