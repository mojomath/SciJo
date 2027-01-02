# ===----------------------------------------------------------------------=== #
# SciJo: Sparse module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Sparse Module (`scijo.sparse`)
=================================
Sparse array storage formats, conversions, arithmetic with operator
overloading (`A @ x`, `A @ B`, `A + B`, `alpha * A`, `A[i, j]`), and a
composable `LinearOperator` abstraction for matrix-free algorithms. Semantics follow
`scipy.sparse` (duplicates in COO represent their sum; `diagonal(k)` out of
range gives an empty array; sparse products and sums do not store exact
zeros).

Available Types
---------------
- `COOArray`        — Coordinate (triplet) format, for assembly.
- `CSRArray`        — Compressed Sparse Row format.
- `CSCArray`        — Compressed Sparse Column format.
- `LinearOperator`   — Trait for linear maps (`matvec`, `rmatvec`, and
  default column-wise `matmat` / `rmatmat`).
- `MatrixLinearOperator`   — `LinearOperator` over a dense 2-D `NDArray`.
- `DiagonalLinearOperator` — `LinearOperator` for `diag(d)`.
- `IdentityLinearOperator` — `LinearOperator` for the identity.
- `FunctionLinearOperator` — Matrix-free operator from `matvec` / `rmatvec`
  functions.
- `AdjointLinearOperator`, `ScaledLinearOperator`, `SumLinearOperator`,
  `ProductLinearOperator` — Lazy `A^T`, `alpha * A`, `A ± B`, `A @ B`.

Available Functions
-------------------
- `eye`, `identity`  — Sparse (shifted) identity matrices.
- `diags`            — Sparse matrix from diagonals at given offsets.
- `block_diag`       — Block-diagonal stack of CSR matrices.
- `matvec`, `rmatvec` — `A @ x`, `A^T @ x` for any `LinearOperator`.
- `matmat`, `rmatmat` — `A @ X`, `A^T @ X` for any `LinearOperator`.
- `aslinearoperator` — Wrap a dense 2-D array as a `LinearOperator`.
- `adjoint_operator`, `scaled_operator`, `sum_operator`,
  `product_operator` — Build lazy compositions.
- `matmul`           — Sparse x sparse product (Gustavson's algorithm).
- `add`, `sub`, `scale` — Elementwise arithmetic.
- `norm`             — Frobenius, 1-, and infinity norms.

Submodules
----------
- `scijo.sparse.linalg` — Krylov solvers (`cg`, `minres`, `bicgstab`,
  `gmres`, `lsqr`), sparse LU (`splu`, `spsolve`), and partial
  eigen/singular value solvers (`eigsh`, `svds`).

Examples
--------
    ```mojo
    from scijo.sparse import COOArray, CSRArray
    import numojo as nm

    var A = COOArray[nm.f64](
        3, 3, [0, 1, 2, 0], [0, 1, 2, 0], [1.0, 2.0, 3.0, 4.0]
    )
    var B = A.to_csr()  # duplicates at (0, 0) summed to 5.0
    var y = B @ nm.fromstring[nm.f64]("[1, 1, 1]")  # SpMV
    var C = B @ B + 2.0 * B
    ```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .constructors import (
    block_diag,
    diags,
    eye,
    identity,
)
from .coo import COOArray
from .csc import CSCArray
from .csr import CSRArray
from .operator import (
    AdjointLinearOperator,
    DiagonalLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    LinearOperator,
    MatrixLinearOperator,
    ProductLinearOperator,
    ScaledLinearOperator,
    SumLinearOperator,
    adjoint_operator,
    aslinearoperator,
    product_operator,
    scaled_operator,
    sum_operator,
)
from .ops import (
    add,
    matmat,
    matmul,
    matvec,
    norm,
    rmatmat,
    rmatvec,
    scale,
    sub,
)
