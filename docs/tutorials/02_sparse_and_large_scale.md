# Tutorial 2: Sparse Arrays and Large-Scale Linear Algebra

**Runnable example:** [examples/tutorial_02_sparse.mojo](../../examples/tutorial_02_sparse.mojo)
**Previous:** [Tutorial 1: Getting Started](01_getting_started.md)

When systems grow to thousands or millions of unknowns, dense $O(n^2)$ storage and $O(n^3)$ factorizations become impractical. `scijo.sparse` and `scijo.sparse.linalg` provide compressed sparse formats, direct sparse LU, preconditioned Krylov solvers, and matrix-free operators.

> **Execution model:** `scijo.sparse` and `scijo.sparse.linalg` currently run on **CPU** via NuMojo arrays.

---

## Why This Layer Exists

1. **Sparse Storage (`COOArray`, `CSRArray`, `CSCArray`)**: Store only nonzeros and compute `A @ x`, `A @ B` (Gustavson SpGEMM), and `A + B` without dense blowup.
2. **Direct & Iterative Solvers**: Use `splu`/`spsolve` (Gilbert-Peierls sparse LU) for moderate-sized systems, or preconditioned Krylov methods (`cg`, `minres`, `bicgstab`, `gmres`, `lsqr`) for large systems.
3. **Matrix-Free `LinearOperator`**: Many PDE and inverse problems never need an explicit matrix—only the action $x \mapsto Ax$. `FunctionLinearOperator` and lazy operator compositions (`sum_operator`, `scaled_operator`, `product_operator`) plug directly into every iterative solver, `eigsh`, and `svds`.

---

## 1. Building Sparse Matrices & Direct Solves

```mojo
var A = diags[f64]([off_diag.copy(), main_diag.copy(), off_diag^], [-1, 0, 1])
var Ax = A @ b
var x_dir = spsolve(A, b)
```

`diags` returns a `CSRArray` directly, supporting `@` for sparse matrix-vector and matrix-matrix products and `spsolve` for direct LU solves.

## 2. Preconditioned Krylov Solvers (`cg`, `gmres`)

For symmetric positive definite systems with varying diagonal scale, a Jacobi preconditioner $M = \operatorname{diag}(A)^{-1}$ cuts CG iteration counts dramatically:

```mojo
var res_plain = cg(A, b, rtol=1e-10)
var M_jacobi = DiagonalLinearOperator[f64](inv_diag^)
var res_pre = cg(A, b, M_jacobi, rtol=1e-10)
```

For nonsymmetric or shifted systems, use `gmres` (or `bicgstab` / `minres`) with lazy operator compositions such as `sum_operator` and `scaled_operator`:

```mojo
var shift = scaled_operator(0.5, IdentityLinearOperator[f64](n))
var A_shifted = sum_operator(A, shift)
var res_gmres = gmres(A_shifted, b, rtol=1e-10, restart=20)
```

## 3. Matrix-Free Operators, `eigsh`, and `svds`

Wrap any `matvec` / `rmatvec` function as a `FunctionLinearOperator` and pass it to `cg`, `eigsh`, or `svds`:

```mojo
var L = FunctionLinearOperator[f64, laplacian_1d_matvec, laplacian_1d_matvec](n, n)
var res_mf = cg(L, b, rtol=1e-10)
var evals, _ = eigsh(L, k=3, which="SA")
var _, s, _ = svds(A, k=2, which="LM")
```

---

## Running the Example

```bash
pixi run --environment default package
pixi run --environment default mojo run -I . -I tests/ examples/tutorial_02_sparse.mojo
```

**Next:** [Tutorial 3: Generic Numeric Programming and Automatic Differentiation](03_generic_numeric_and_autodiff.md)
