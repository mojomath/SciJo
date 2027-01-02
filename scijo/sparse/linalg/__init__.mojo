# ===----------------------------------------------------------------------=== #
# SciJo: Sparse linear algebra module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Sparse Linear Algebra (`scijo.sparse.linalg`)
================================================
Solvers for sparse and matrix-free problems, following the
`scipy.sparse.linalg` API. Every iterative solver accepts any
`scijo.sparse.LinearOperator` (CSR/CSC arrays, dense, diagonal,
function-based, or lazy compositions); preconditioned overloads take a
second operator `M` approximating `A^{-1}`.

Iterative Linear Solvers
------------------------
- `cg`       — Preconditioned conjugate gradient (SPD).
- `minres`   — MINRES for symmetric indefinite, optionally shifted, systems.
- `bicgstab` — Right-preconditioned BiCGSTAB (nonsymmetric).
- `gmres`    — Restarted right-preconditioned GMRES(m) (nonsymmetric).
- `lsqr`     — LSQR for (damped) least squares on rectangular operators.

They return `IterativeResult` (`x`, `info`, `iterations`,
`residual_norm`) or `LSQRResult`, and report non-convergence through
`info` / `istop` rather than raising.

Direct Solvers
--------------
- `splu`      — Sparse LU `P_r A P_c = L U` (Gilbert-Peierls, threshold
  partial pivoting), returned as `SparseLU` with `solve(b, trans)`.
- `spsolve`   — Solve `A x = b` with a CSR/CSC matrix through `splu`.

Eigen / Singular Value Solvers
------------------------------
- `eigsh` — `k` eigenpairs of a symmetric operator (thick-restart
  Lanczos; `which` in `LM`, `SM`, `LA`, `SA`, `BE`).
- `svds`  — `k` singular triplets (thick-restart Golub-Kahan-Lanczos;
  `which` in `LM`, `SM`).

Examples
--------
    ```mojo
    import numojo as nm
    from scijo.sparse import COOArray
    from scijo.sparse.linalg import cg, eigsh, spsolve

    # 1-D Laplacian tridiag(-1, 2, -1) of order 3.
    var A = COOArray[nm.f64](
        3, 3, [0, 0, 1, 1, 1, 2, 2], [0, 1, 0, 1, 2, 1, 2],
        [2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0],
    ).to_csr()
    var b = nm.ones[nm.f64](nm.Shape(3))
    var res = cg(A, b, rtol=1e-10)      # res.converged(), res.x
    var x = spsolve(A, b)
    var w, V = eigsh(A, k=1, which="SA")
    ```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from ._helpers import IterativeResult
from .direct import SparseLU, splu, spsolve
from .eigen import eigsh, svds
from .iterative import bicgstab, cg, gmres, minres
from .lsqr import LSQRResult, lsqr
