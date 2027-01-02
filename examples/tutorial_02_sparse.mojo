"""
Tutorial 2: Sparse Arrays, Preconditioned Krylov Solvers, and Matrix-Free Operators.

Covers:
  - Constructing sparse matrices (`diags`, `CSRArray`) and `A @ x`
  - Direct sparse LU (`spsolve`)
  - Preconditioned `cg` and `gmres`
  - Matrix-free `FunctionLinearOperator` and lazy `LinearOperator` compositions
  - Partial eigensolver (`eigsh`) and SVD (`svds`)

Note: `scijo.sparse` and `scijo.sparse.linalg` run on CPU via NuMojo arrays.

```bash
mojo run -I . -I tests/ examples/tutorial_02_sparse.mojo
```
"""

import numojo as nm
from scijo.prelude import f64
from scijo.sparse import (
    DiagonalLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    diags,
    scaled_operator,
    sum_operator,
)
from scijo.sparse.linalg import cg, eigsh, gmres, spsolve, svds


def laplacian_1d_matvec(x: nm.NDArray[f64]) raises -> nm.NDArray[f64]:
    """Matrix-free 1-D Dirichlet Laplacian: (Lx)_i = 2 x_i - x_{i-1} - x_{i+1}.
    """
    var n = x.size
    var y = nm.zeros[f64](nm.Shape(n))
    for i in range(n):
        var val = 2.0 * x.item(i)
        if i > 0:
            val -= x.item(i - 1)
        if i + 1 < n:
            val -= x.item(i + 1)
        y.store(i, val)
    return y^


def main() raises:
    var n = 50

    # 1. Build a tridiagonal CSR matrix with `diags` and compute `A @ x`
    var main_diag = nm.linspace[f64](2.0, 20.0, n)
    var off_diag = nm.full[f64](nm.Shape(n - 1), -1.0)
    var A = diags[f64](
        [off_diag.copy(), main_diag.copy(), off_diag^], [-1, 0, 1]
    )
    var b = nm.ones[f64](nm.Shape(n))
    var Ax = A @ b
    print(
        "A.shape = (",
        A.nrows,
        ",",
        A.ncols,
        ") nnz =",
        A.nnz(),
        " (A @ 1)[0] =",
        Ax.item(0),
    )

    # 2. Direct sparse LU (`spsolve`)
    var x_dir = spsolve(A, b)
    print("spsolve x[0] =", x_dir.item(0))

    # 3. Conjugate Gradient: plain vs. Jacobi-preconditioned
    var res_plain = cg(A, b, rtol=1e-10)
    var inv_diag = nm.full[f64](nm.Shape(n), 1.0) / main_diag
    var M_jacobi = DiagonalLinearOperator[f64](inv_diag)
    var res_pre = cg(A, b, M_jacobi, rtol=1e-10)
    print(
        "CG plain iters =",
        res_plain.iterations,
        " preconditioned iters =",
        res_pre.iterations,
        " residual =",
        res_pre.residual_norm,
    )

    # 4. Nonsymmetric system with GMRES and lazy LinearOperator composition
    var shift = scaled_operator(0.5, IdentityLinearOperator[f64](n))
    var A_shifted = sum_operator(A, shift)
    var res_gmres = gmres(A_shifted, b, rtol=1e-10, restart=20)
    print(
        "GMRES converged =",
        res_gmres.converged(),
        " iters =",
        res_gmres.iterations,
    )

    # 5. Matrix-free FunctionLinearOperator + CG & eigsh
    var L = FunctionLinearOperator[
        f64, laplacian_1d_matvec, laplacian_1d_matvec
    ](n, n)
    var res_mf = cg(L, b, rtol=1e-10)
    print(
        "Matrix-free CG iters =", res_mf.iterations, " x[0] =", res_mf.x.item(0)
    )

    var evals, _ = eigsh(L, k=3, which="SA")
    print("Smallest 3 eigenvalues of 1-D Laplacian:", evals)

    # 6. Partial SVD (`svds`) of the CSR matrix
    var _, s, _ = svds(A, k=2, which="LM")
    print("Largest 2 singular values of A:", s)
