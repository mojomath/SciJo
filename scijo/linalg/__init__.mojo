# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Linalg Module (`scijo.linalg`)
=================================
Linear algebra: matrix decompositions, eigenvalue/SVD problems, linear
system solvers, and norms. Built on top of NuMojo's linear algebra
primitives (`numojo.linalg`).

Available Functions
--------------------
- `lu`                — Pivoted LU decomposition, `A == P @ L @ U`.
- `lu_factor`         — Packed LU factorization with partial pivoting.
- `lu_solve`          — Solve `Ax = b` or `A^T x = b` from `lu_factor`.
- `qr`                — Reduced QR decomposition.
- `cholesky`          — Cholesky decomposition of a positive-definite matrix.
- `cho_factor`        — Cholesky factor paired with triangle flag.
- `cho_solve`         — Solve `Ax = b` from `cho_factor`.
- `hessenberg`        — Householder reduction to upper Hessenberg form.
- `schur`             — Real Schur decomposition, `A == Z @ T @ Z.T`.
- `ldl`               — Bunch-Kaufman symmetric indefinite `L D L^T`.
- `polar`             — Polar decomposition `A == U @ P` or `A == P @ U`.
- `slogdet`           — Overflow-safe sign and log-determinant.
- `solve_banded`      — Banded linear system solver with partial pivoting.
- `eigh`              — Eigenvalues/eigenvectors of a symmetric matrix.
- `eigvalsh`          — Eigenvalues of a symmetric matrix.
- `eigh_generalized`  — Generalized symmetric-definite `A v = lambda B v`.
- `eigvalsh_generalized` — Eigenvalues of generalized `A v = lambda B v`.
- `eig`                — Eigenvalues/eigenvectors of a general (non-symmetric) matrix.
- `eigvals`            — Eigenvalues of a general (non-symmetric) matrix.
- `svd`                — Singular value decomposition, `A == U @ diag(s) @ Vt`.
- `svdvals`            — Singular values only.
- `matrix_rank`        — Estimated rank, via SVD.
- `cond`               — 2-norm condition number, via SVD.
- `solve`              — Solve `Ax = b` for a square, non-singular `A`.
- `solve_triangular`   — Solve `Ax = b` for triangular `A`.
- `inv`                — Matrix inverse.
- `pinv`               — Moore-Penrose pseudo-inverse, via SVD (rank-deficient OK).
- `lstsq`              — Least-squares solution to `Ax = b`.
- `norm`               — Vector/matrix norms.
- `det`                — Determinant.
- `trace`              — Sum of the diagonal elements.
- `expm`               — Matrix exponential (scaling-and-squaring, Padé[6/6]).
- `sqrtm`              — Real principal matrix square root (Schur / Björck–Hammarling).
- `logm`               — Real principal matrix logarithm (Schur / inverse scaling-and-squaring).
- `cosm`               — Matrix cosine (scaling + double-angle recurrence).
- `sinm`               — Matrix sine (scaling + double-angle recurrence).
- `fractional_matrix_power` — Real fractional matrix power `A^t`.
- `solve_sylvester`    — Continuous-time Sylvester equation `A X + X B = Q`.
- `solve_continuous_lyapunov` — Continuous-time Lyapunov equation `A X + X A^T = Q`.
- `solve_discrete_lyapunov`   — Discrete-time Lyapunov equation `A X A^T - X + Q = 0`.
- `solve_continuous_are`      — Continuous-time algebraic Riccati equation (CARE).
- `solve_discrete_are`        — Discrete-time algebraic Riccati equation (DARE).
- `block_diag`         — Block-diagonal matrix from a list of matrices.
- `toeplitz`           — Toeplitz matrix from its first column/row.
- `null_space`         — Orthonormal basis for the null space.
- `orth`               — Orthonormal basis for the column space (range).

Also re-exported from `numojo.linalg` for convenience: `matmul`, `dot`,
`outer`, `kron`, `tensordot`, `cross`, `diagonal`.

Examples
--------
    ```mojo
    from scijo.linalg import solve, lu, norm
    import numojo as nm

    var A = nm.fromstring[nm.f64]("[[3, 1], [1, 2]]")
    var b = nm.fromstring[nm.f64]("[9, 8]")
    var x = solve(A, b)
    print(norm(x))
    ```
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.routines.linalg.misc import diagonal
from numojo.routines.linalg.norms import (
    det,
    trace,
)
from numojo.routines.linalg.products import (
    cross,
    dot,
    kron,
    matmul,
    outer,
    tensordot,
)

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .control import (
    solve_continuous_are,
    solve_continuous_lyapunov,
    solve_discrete_are,
    solve_discrete_lyapunov,
    solve_sylvester,
)
from .decompositions import (
    cholesky,
    lu,
    qr,
)
from .eigen import (
    eig,
    eigh,
    eigvals,
    eigvalsh,
)
from .factorizations import (
    ldl,
    polar,
    slogdet,
)
from .matfun_ext import (
    cosm,
    fractional_matrix_power,
    logm,
    sinm,
    sqrtm,
)
from .matrix_fns import (
    block_diag,
    expm,
    null_space,
    orth,
    toeplitz,
)
from .norms import norm
from .schur import (
    hessenberg,
    schur,
)
from .solvers_ext import (
    cho_factor,
    cho_solve,
    eigh_generalized,
    eigvalsh_generalized,
    lu_factor,
    lu_solve,
    solve_banded,
)
from .solving import (
    inv,
    lstsq,
    pinv,
    solve,
    solve_triangular,
)
from .svd import (
    cond,
    matrix_rank,
    svd,
    svdvals,
)
