# Changelog

All notable changes to this project will be documented in this file.

The format is based on "Keep a Changelog" and follows Semantic Versioning.

## [Unreleased]
### Added
- **`scijo.integrate`**:
  - `solve_ivp` methods `RK23` (Bogacki–Shampine 3(2)), `DOP853`
    (Dormand–Prince 8(5,3)), and the implicit stiff solvers `Radau`
    (3-stage Radau IIA, order 5) and `BDF` (variable-order 1–5 NDF with the
    Shampine–Reichelt κ coefficients), alongside the existing `RK45`.
  - Analytic Jacobian overloads `solve_ivp(rhs, jac, t_span, y0[, args])` for
    `Radau`/`BDF`; without `jac`, a forward-difference Jacobian is used.
  - Dense output: `dense_output=True` fills `OdeResult.sol` with an
    `OdeSolution` callable at a scalar time or a 1-D array of times
    (continuous extensions of every method, extrapolating outside the span).
  - `OdeResult` gains `njev`, `nlu`, and `sol`.
  - `quad_vec` and `QuadVecResult`: adaptive Gauss–Kronrod (`gk21`/`gk15`)
    integration of array-valued functions with `"2"`/`"max"` error norms,
    breakpoints (`points`), semi-infinite and infinite ranges, and `args`.

### Changed
- `solve_ivp` with `RK45` now evaluates `t_eval` samples from the
  Dormand–Prince continuous extension instead of cubic Hermite
  interpolation, and applies SciPy's minimum-step and post-rejection
  step-growth rules.

## [v0.6.0] - 2027-01-02
### Added
- **`scijo.errors`**:
  - Unified enum-based `ScijoErrorKind` (`invalid_argument`, `shape`, `domain`,
    `numerical`, `convergence`, `singular`, `index`) and `ScijoError` struct
    with static constructors and optional source `location`, mirroring NuMojo's
    `numojo.core.typed_error` design; re-exported from `scijo`.
- **`scijo.linalg`**:
  - `hessenberg` (Householder reduction to upper Hessenberg form) and `schur`
    (real Schur decomposition via Francis implicit double-shift QR with
    exceptional shifts and canonical 2×2 block standardization).
  - `ldl` (Bunch-Kaufman symmetric indefinite `L D L^T`), `polar` (`A == U @ P`
    / `A == P @ U`), and `slogdet` (overflow-safe sign and log-determinant).
  - `lu_factor`/`lu_solve`, `cho_factor`/`cho_solve`, `solve_banded`
    (SciPy-compatible banded solver with partial pivoting), and
    `eigh_generalized`/`eigvalsh_generalized` (`A v = lambda B v` for SPD `B`).
  - Extended matrix functions: `sqrtm`, `logm`, `cosm`, `sinm`, and
    `fractional_matrix_power` (Schur / Björck–Hammarling, inverse scaling and
    squaring with Gauss-Legendre Padé quadrature, and double-angle recurrences).
  - Control equations: `solve_sylvester` (Bartels–Stewart),
    `solve_continuous_lyapunov`, `solve_discrete_lyapunov`,
    `solve_continuous_are` (Laub's Schur method with block reordering), and
    `solve_discrete_are` (Structure-preserving Doubling Algorithm, supporting
    singular `A`).
- **`scijo.sparse`**:
  - `COOArray`, `CSRArray`, and `CSCArray` with validated construction,
    `from_dense`, conversions in O(nnz + m + n) (counting sort), canonical
    form (`sort_indices`, `sum_duplicates`, `eliminate_zeros`), `transpose`,
    `diagonal(k)`, `trace`, and `get`.
  - Sparse products and arithmetic: `matvec`, `rmatvec`, `matmat`,
    `rmatmat`, Gustavson SpGEMM `matmul`, `add`, `sub`, `scale`, and `norm`
    (`"fro"`, `"1"`, `"inf"`), following `scipy.sparse` semantics. Products
    read and write `NDArray` operands directly, with no intermediate copies.
  - Operator overloading on `CSRArray` / `CSCArray`: `A @ x` (1-D) and
    `A @ X` (2-D), sparse `A @ B`, `A + B`, `A - B`, `-A`, `A * alpha`,
    `alpha * A`, and `A[i, j]`; `COOArray` supports `@`, unary `-`, and
    scalar `*`.
  - Constructors `eye`, `identity`, `diags`, and `block_diag`.
  - Composable `LinearOperator` trait modelled on
    `scipy.sparse.linalg.LinearOperator`: `matvec` / `rmatvec` plus default
    column-wise `matmat` / `rmatmat`. Concrete `MatrixLinearOperator`
    (`aslinearoperator`), `DiagonalLinearOperator`,
    `IdentityLinearOperator`, and matrix-free `FunctionLinearOperator`;
    lazy `AdjointLinearOperator`, `ScaledLinearOperator`,
    `SumLinearOperator`, and `ProductLinearOperator` with helpers
    `adjoint_operator`, `scaled_operator`, `sum_operator`, and
    `product_operator`. All sparse formats conform.
- **`scijo.sparse.linalg`**:
  - Krylov solvers over any `LinearOperator`, each with an optional
    preconditioner `M`: `cg` (PCG), `minres` (Paige–Saunders, with `shift`),
    `bicgstab` (right-preconditioned), and restarted `gmres` (right
    preconditioning, MGS Arnoldi with DGKS reorthogonalization, Givens
    rotations). They return `IterativeResult` (`x`, `info`, `iterations`,
    `residual_norm`) using SciPy's `info` convention and stopping rule
    `||r|| <= max(rtol * ||b||, atol)`.
  - `lsqr` (Paige–Saunders 1982) for damped least squares on rectangular
    operators, returning `LSQRResult` with SciPy's `istop` codes.
  - `splu` / `SparseLU` (left-looking Gilbert–Peierls LU with threshold
    partial pivoting, `solve(b, trans="N"|"T")` for 1-D and 2-D `b`) and
    `spsolve` for CSR and CSC matrices.
  - `eigsh` (thick-restart Lanczos, `which` in `LM`/`SM`/`LA`/`SA`/`BE`) and
    `svds` (thick-restart Golub–Kahan–Lanczos bidiagonalization, `LM`/`SM`),
    both with full reorthogonalization and reusing `scijo.linalg.eigh` /
    `scijo.linalg.svd` for the projected problems.

## [v0.5.1] - 2026-12-31
### Added
- **`scijo.types`**:
  - `DoubleFloat[dtype, width]` (and `DoubleDouble` alias): extended-precision
    `(hi, lo)` pair arithmetic (~106-bit significand for `Float64`, ~48-bit for
    `Float32`) with full `Numeric` conformance, branchless and GPU-safe.
  - `Interval[dtype, width]`: closed interval `[lo, hi]` arithmetic with
    portable branchless outward ULP widening, monotonicity-aware
    transcendentals, and GPU safety.
  - `Gradient[N, Inner]` plus `seed_gradient`, `grad`, and `value_and_grad`:
    vector forward-mode AD computing `f(x)` and all `N` partial derivatives in
    a single pass, GPU-safe.

### Fixed
- **`scijo.types` raw-source import & LSP compatibility**: Made `variable`,
  `variable2`, `deriv`, `value_and_deriv`, `deriv2`, `value_deriv_deriv2`,
  `seed_gradient`, `grad`, and `value_and_grad` generic over `T: Numeric`
  instead of hardcoding `Scalar[dtype]`. This resolves a Mojo 1.3.0 cross-file
  `__extension SIMD(Numeric)` resolution error when importing `scijo` directly
  from source (`-I .`) or type-checking `dual.mojo` in the LSP, and generalizes
  all AD helpers to any `Numeric` type (`SIMD`, `Complex`, `DoubleFloat`,
  `Interval`).
- **`examples/special_examples.mojo`**: Removed stale `.v` attribute accesses
  left over from before `Primal` was removed.

## [v0.5.0] - 2026-12-30
### Changed
- **Packaging & Release**: Published to [Mojo Forge](https://forge.mojolang.org)
  via `.github/workflows/publish.yml`; pinned `numojo ==0.13.0` from Mojo Forge,
  `mojo ==1.3.0`, and `max-core ==26.8.0`.
- **Breaking change for `scijo.types`**: Removed `Primal` and
  `NumericComparable`. Expanded `Numeric` with `abs`, `copysign`, `floor`,
  `ceil`, `trunc`, `erf`, and `erfc`, and added retroactive
  `__extension SIMD(Numeric)` so `Float64`, `Float32`, and multi-lane `SIMD`
  conform directly without wrappers. `variable` and `variable2` now wrap
  `Scalar[dtype]` directly (no `.v` unwrapping).
- **`scijo.special` GPU/SIMD migration**: Migrated all existing special-function
  modules to branchless, allocation-free, SIMD-wide, GPU-safe `Numeric`
  (verified live on Apple Silicon Metal for `Float32` and `Dual[Float32]`).
  Improved `digamma` accuracy from `1.45e-9` to `7.99e-15` (shift to `x >= 10`
  with `B10`/`B12`).
- **`scijo.optimize.minimize`**: Fused scaled vector updates in CG, BFGS, and
  Powell to eliminate temporary array allocations.
- Regular-grid interpolation raises for NaN query coordinates by default.
  With `bounds_error=False`, affected rows return NaN even in nearest mode.
- `fftfreq` and `rfftfreq` reject integer dtypes at compile time.
  `fft` and `ifft` reject empty inputs. With explicit positive output length,
  `irfftn` zero-fills an empty final spectrum axis.
- Negative Legendre degrees and negative integer Bessel orders return NaN.
- `find_peaks` now prioritizes the rightmost equal-height peak when enforcing
  the minimum distance.
- Jacobi eigenvalue and SVD routines raise on invalid settings, nonfinite
  input or failure to converge. Float32 SVD defaults to `tol=1e-6`.
- Matrix routines validate shapes and cutoffs and handle empty spaces.
  `cond` raises for empty inputs and returns infinity for a zero singular value.
- `gamma` respects signed zero and returns NaN at negative integers.
  Incomplete beta and gamma functions use precision-aware convergence tests.
- Complex division, logarithm and square root handle extreme finite values
  and preserve small components near the real axis.
- QNG reports unmet tolerance with `ier=7`. Code 1 now describes an
  adaptive subdivision limit. Invalid quadrature selectors fail at compile
  time. `minimize` rejects bounds for methods other than Powell and L-BFGS-B.
- Vector roots and least squares expose `njev` and count all residual calls
  in `nfev`, including numerical Jacobian base evaluations.
- **Breaking change for differentiation**. `derivative` returns
  `DerivativeResult` in place of `DiffResult`. Use `success()`, `message()`
  and `info` for diagnostics. The optional `error` retains the last measured
  change on exhaustion and is unavailable before the second completed round.
  Invalid inputs raise `InvalidArgumentError`. Unsupported step directions
  fail at compile time.
- **Scalar root results** now expose `success()` and `message()` as methods.
  Read `info.status`, `info.nit`, `info.nfev` and `info.njev` for diagnostics.
  Newton counts derivative calls separately. Invalid runtime inputs raise
  `InvalidArgumentError`. Unsupported methods and missing Newton derivatives
  fail at compile time. Vector roots and minimization retain their existing API.
- **Breaking change for Mojo 1.3**. Differentiation, integration and optimization
  now take callbacks as values. Change `derivative[f64, f](x)` to
  `derivative[f64](f[f64], x)` for a generic function or
  `derivative[f64](f, x)` for a concrete function or closure.
  Keep algorithm selectors in brackets. Existing `args` overloads remain available.
  See [Passing a function to SciJo](MANUAL.md#passing-a-function-to-scijo).

### Fixed
- **`scijo.optimize.minimize` (`method="L-BFGS-B"`)**: Fixed bounded
  line-search stall via Bertsekas (1982) two-metric projection, one-shot
  history reset, and scale-invariant curvature guards.
- Use the requested 31-, 41-, 51- or 61-point Gauss–Kronrod rule. Correct
  two quadrature weights and keep QAGS extrapolation separate from the
  subdivision error sum.
- Count rejected RK45 attempts against the step budget and return only
  reached samples on failure. Status -3 identifies non-finite stages.
- Distinguish stalled iterations and non-finite evaluations from exhausted
  budgets. Keep bounded finite-difference probes inside the box.
- Correct the sign of first-order backward derivatives. One-sided methods
  now default to their highest supported order (6). Central differences
  keep order 8.
- **`scijo.fft`** arbitrary-length support: `fft`/`ifft` (and the axes they
  drive in `fftn`/`ifftn`/`fft2`/`ifft2`) no longer require a power-of-2
  length - every other length now goes through Bluestein's algorithm
  (still `O(n log n)`, reusing the existing radix-2 engine for the
  convolution it reduces to). `rfft` no longer zero-pads a non-power-of-2
  input to the next power of 2; it now transforms the exact input length,
  matching NumPy/SciPy. `irfft` no longer rounds its output length up to
  a power of 2, and its conjugate-symmetry mirroring is now correct for
  odd output lengths too (previously only exercised with even lengths,
  since every length was rounded up to a power of 2 beforehand).

### Added
- **`scijo.types`**:
  - Clean-room FDLIBM 5.3 float64 `exp`, `log`, `erf`, and `erfc`
    (`<= 1 ULP` vs 50-digit `mpmath`) in `scijo.types._libm`, bypassing
    Mojo 1.3.0 `std.math` float64 accuracy issues.
  - Branchless SIMD/GPU-safe helpers `mask_ge`, `select`, `nonzero_or`,
    `max_of`, and `min_of`.
  - Ergonomic functional AD wrappers `deriv`, `value_and_deriv`, `deriv2`,
    and `value_deriv_deriv2`.
- **`scijo.special` expansion (~68 new functions, 98 total verified)**:
  - Error & normal distributions: `erfinv`, `erfcinv`, `ndtr`, `log_ndtr`,
    `ndtri`.
  - Incomplete gamma & beta inverses and complement: `gammaincinv`,
    `gammainccinv`, `betaincc`, `betaincinv`.
  - Gamma sign & combinatorics: `gammasgn`, `factorial`, `comb`, `perm`,
    `poch`.
  - Information theory & ML: `xlogy`, `xlog1py`, `entr`, `rel_entr`,
    `kl_div`, `expit`, `logit`, `log_expit`, `logsumexp`.
  - Scaled, spherical, real-order Bessel & Struve: `bessel_i0e`/`i1e`/`k0e`/
    `k1e`, `spherical_jn`/`yn`, `bessel_jv`/`yv`/`iv`/`ive`/`kv`/`kve`,
    `struve`, `modstruve`.
  - Exponential, trigonometric, Fresnel & elliptic integrals: `exp1`,
    `expi`, `expn`, `sici`, `shichi`, `fresnel`, `elliprf`, `elliprd`,
    `elliprc`, `elliprj`, `ellipk`, `ellipkm1`, `ellipe`, `ellipkinc`,
    `ellipeinc`.
  - Faddeeva & Dawson: `wofz`, `dawsn`.
  - Hypergeometric, Lambert W, zeta & Owen's T: `hyp1f1`, `hyp2f1`,
    `lambertw`, `zeta`, `zetac`, `owens_t`.
  - Orthogonal polynomials: `eval_chebyt`, `eval_chebyu`, `eval_hermite`,
    `eval_hermitenorm`, `eval_laguerre`, `eval_genlaguerre`, `eval_jacobi`,
    `eval_gegenbauer`.
  - 50-digit `mpmath` accuracy harness (`pixi run -e test accuracy`) and
    strict doc check (`pixi run -e test docs`).
- **`scijo.signal.lfilter`** and **`filtfilt`**, Direct Form II Transposed
  application of an IIR/FIR digital filter (zero initial conditions only
  - no `zi`/`zf`) and zero-phase forward-backward filtering (`method=
  "pad"`, `padtype="odd"` only). **`scijo.signal.butter`**, Butterworth
  digital filter design via an analog prototype and the bilinear
  transform, `btype="low"`/`"high"` only - bandpass/bandstop and other
  filter families (Chebyshev, elliptic) are not yet implemented.
  **`scijo.signal.utility.FilterCoeffs`**, the `(b, a)` result type
  returned by `butter`.
- **`scijo.signal`**, a new module for basic 1-D signal processing:
  `convolve`/`correlate` (direct, `O(n*m)`), `fftconvolve` (FFT-based,
  via `scijo.fft`), `detrend` (`type="constant"`/`"linear"`), and
  `find_peaks` (`height`/`threshold`/`distance`/`prominence` selectors,
  plateau-aware). 2-D convolution, FIR design (`firwin`), windowing, and
  spectral estimation are not yet implemented.
- **`scijo.interpolate.PchipInterpolator`** and **`pchip_interpolate`**,
  a shape-preserving piecewise cubic Hermite interpolator (Fritsch-Carlson
  slopes): unlike `CubicSpline`, it never overshoots or introduces a local
  extremum between two points that isn't already in the data. Also
  reachable via `interp[type="pchip"]`.
- **`scijo.optimize.least_squares`**, nonlinear least squares via
  Levenberg-Marquardt (`method="lm"`, the only method currently
  supported), with a finite-difference Jacobian. Bounds, analytic
  Jacobians, and robust loss functions are not yet implemented.
- **`scijo.optimize.curve_fit`**, fitting a parametric model to
  `(xdata, ydata)` data; a thin wrapper around `least_squares`.
- **`scijo.optimize.utility.LeastSquaresResult`**, the result type returned
  by both of the above.
- **`scijo.integrate.solve_ivp`**, an initial value problem solver:
  - `method="RK45"` (Dormand-Prince 5(4)), with adaptive step-size control
    and FSAL (first-same-as-last) stage reuse.
  - `t_eval` support via cheap cubic-Hermite interpolation within each
    accepted step, instead of forcing the stepper to land on exact times.
  - `first_step` auto-estimation (Hairer, Norsett & Wanner's heuristic) and
    an explicit `max_step` cap.
  - `OdeResult` (`scijo.integrate.ode_utility`), the returned result type.
  - Other methods (RK23, DOP853, Radau, BDF, LSODA), event functions, and
    a standalone queryable dense-output object are not yet implemented.
- **`scijo.optimize.minimize`**: `method="Powell"` and `method="L-BFGS-B"`.
  - `"Powell"`: derivative-free sequential line minimization along a
    rotating set of conjugate directions, with the classic acceleration
    test (Press et al., *Numerical Recipes*) deciding whether to replace
    a direction.
  - `"L-BFGS-B"`: a projected-gradient variant of limited-memory BFGS
    (two-loop recursion, projected Armijo line search, convergence on the
    projected-gradient norm) - not the full active-set algorithm of Byrd,
    Lu, Nocedal & Zhu (1995). Gradient estimated via finite differences,
    as for `"BFGS"`/`"CG"`.
  - Both accept a new `bounds=(lo, hi)` argument for simple box
    constraints; every other method ignores it.
- **`scijo.linalg.eig`** and **`scijo.linalg.eigvals`**, the general
  (non-symmetric) eigenvalue problem:
  - A shifted-QR iteration (Wilkinson shift from the trailing 2x2
    submatrix) carried out entirely in complex arithmetic, so a complex
    eigenvalue converges to its own 1x1 diagonal entry the same way a
    real one does - no separate real/complex case split.
  - `eig`'s eigenvectors come from shifted inverse iteration against the
    converged eigenvalues, on the original matrix cast to complex.
  - Deliberately not implemented: Hessenberg reduction as a pre-step (an
    `O(n^3)` -> `O(n^2)` per-iteration speedup, not a correctness gap;
    NuMojo's own real-only `eig` also skips it).
- **`scijo.interpolate.RegularGridInterpolator`** and **`interpn`**, N-D
  interpolation on a regular (rectilinear) grid:
  - `method="linear"` (multilinear) or `"nearest"`.
  - Supports ascending or descending axes, singleton axes, and batched
    queries of arbitrary leading shape (`xi.shape == (..., ndim)`).
  - Out-of-bounds control via `bounds_error`/`fill_value` (default `nan`);
    `fill_value=None` extrapolates through the nearest boundary interval
    instead of raising or filling.
- **`scijo.integrate.fixed_quad`**, fixed-order (no adaptivity, no error
  estimate) Gauss-Legendre quadrature, plus **`dblquad`**, **`tplquad`**,
  and **`nquad`** for multidimensional integration:
  - `dblquad`/`tplquad` bound the inner variable(s) by functions of the
    outer variable(s) (`gfun`/`hfun`, `qfun`/`rfun`), matching SciPy's
    argument order (innermost variable first).
  - `nquad` integrates over a hyperrectangle of constant per-axis bounds;
    unlike SciPy's `nquad`, bounds given as callables of the outer
    variables are not supported here (`dblquad`/`tplquad` already cover
    that for 2 and 3 dimensions).
  - All three use fixed-order tensor-product Gauss-Legendre quadrature
    (`n` points per axis), not SciPy's adaptive QUADPACK-based nested
    quadrature - `quad`'s own integrand-function type is non-raising, so
    an adaptive `quad` call can't be nested inside a closure passed back
    into `quad` for an outer axis.
- **`scijo.linalg.expm`**, the matrix exponential, via scaling-and-squaring
  with a diagonal Padé[6/6] approximant (Moler & Van Loan) - not SciPy's
  higher-order Padé[13/13].
- **`scijo.linalg.block_diag`** and **`scijo.linalg.toeplitz`**, structured
  matrix construction. `block_diag` takes a `List[NDArray[dtype]]` rather
  than SciPy's variadic `*arrs`.
- **`scijo.linalg.null_space`** and **`scijo.linalg.orth`**, orthonormal
  bases for a matrix's null space and column space, via the
  eigendecomposition of the Gram matrix (`A^T @ A`/`A @ A^T`, using the
  existing `eigh`) rather than the SVD - simpler, but squares the
  condition number relative to an SVD-based implementation.
- **`scijo.fft.rfftn`/`irfftn`** and **`rfft2`/`irfft2`**, N-dimensional
  real-input FFT: the real-FFT trick (`rfft`) is applied to the last
  requested axis while the input is still real, matching NumPy's own
  `rfftn` algorithm; every other requested axis uses the ordinary complex
  `fft`/`ifft`. `irfftn`'s `s` parameter only controls the last axis's
  output length, unlike NumPy's per-axis `s`.

## [v0.4.0] - 2026-10-26
### Added
- **Types module** (`scijo.types`), an opt-in trait-based layer used by
  `scijo.special` (below) and available for any future module that wants
  the same pattern:
  - `Numeric` - the minimal arithmetic/transcendental trait
    (`+`/`-`/`*`/`/`/`exp`/`log`/`sqrt`/`sin`/`cos`, `one()`/`constant()`)
    a differentiable scalar kernel needs.
  - `NumericComparable` - `Numeric` plus `<`/`<=`/`>`/`==`/`floor()`, for
    algorithms that branch by magnitude (series vs. asymptotic expansion,
    reflection formulas, convergence cutoffs) without the branch ever
    depending on a conformer's derivative.
  - `Primal` - a zero-cost wrapper over `SIMD[dtype, width]` conforming to
    both traits.
  - `Complex` - `re + im*i` with the usual complex arithmetic and
    transcendentals (principal branch for `log`/`sqrt`).
  - `Dual` - forward-mode automatic differentiation: a `(value, derivative)`
    pair that differentiates any kernel written generically over `Numeric`
    via its own chain-rule arithmetic, with nesting
    (`Dual[Dual[Primal[f64]]]`) for higher-order derivatives and
    `Dual[Complex[f64]]` for complex-valued kernels. `variable`/`variable2`
    build a seeded `Dual`/nested `Dual` without naming the nested generic
    type.
  - `examples/types_examples.mojo` and `tests/test_types.mojo`.
- **Special functions module** (`scijo.special`), the first consumer of
  the pattern above: every function has a concrete `Scalar[dtype]`
  overload for ordinary use, backed by a single generic implementation
  over `NumericComparable` - so calling that same generic function on a
  `Dual` instead of a `Primal` gives an exact derivative for free, with no
  separate hand-written derivative formula anywhere in the module:
  - `gamma` / `lngamma` - the gamma function and its log, via the Lanczos
    approximation (`x >= 0.5`) and the reflection formula (`x < 0.5`).
  - `erf` / `erfc` - the error function and its complement, via a power
    series (`|x| < 2`) and a continued fraction (`|x| >= 2`).
  - `beta` / `lnbeta` - `Gamma(a)*Gamma(b)/Gamma(a+b)` and its log, built
    on `lngamma`.
  - `digamma` - `d/dx[ln(Gamma(x))]`, via the shift recurrence into an
    asymptotic series, with the reflection formula for `x <= 0`.
  - `gamma_inc` / `gamma_incc` - the regularized lower/upper incomplete
    gamma functions `P(a, x)`/`Q(a, x)`, via a power series and a
    continued fraction depending on how `x` compares to `a`.
  - `beta_inc` - the regularized incomplete beta function `I_x(a, b)`, via
    Lentz's modified continued fraction.
  - `bessel_j0`/`bessel_j1`/`bessel_y0`/`bessel_y1` (first/second kind) and
    `bessel_i0`/`bessel_i1`/`bessel_k0`/`bessel_k1` (modified first/second
    kind) - order-0/1 Bessel functions, via a convergent power series for
    small `|x|` and a shared asymptotic expansion for large `|x|`.
  - `examples/special_examples.mojo` and `tests/test_special.mojo`.
- **Developer guide**: new "Progressive Disclosure" section
  (`docs/developer_guide.md`) documenting the concrete-`Scalar`-first,
  `Numeric`-generic-second pattern `scijo.types`/`scijo.special` establish,
  as the template for any future module.
- README and Manual sections for both new modules.

### Changed
- Bumped the `mojo` dependency to `>=1.2.0` (from `>=1.1.0`) and `numojo`
  to the `v0.12.0` tag (from `v0.11.0`).

## [v0.3.0] - 2026-10-22
### Added
- **Linear algebra module** (`scijo.linalg`), built on NuMojo 0.11.0's linalg primitives (LU/QR/Cholesky decompositions, `solve`/`lstsq`/`inv`):
  - `lu` - pivoted LU decomposition, scipy-style `(P, L, U)` with `A == P @ L @ U`.
  - `qr` - reduced QR decomposition (thin wrapper over NuMojo's Householder implementation).
  - `cholesky` - Cholesky decomposition, with a `lower` flag for the lower/upper factor.
  - `solve` - solve `Ax = b`, accepting a 1-D or 2-D right-hand side.
  - `solve_triangular` - forward/back substitution for triangular systems.
  - `inv` - matrix inverse (thin wrapper over NuMojo's `inv`).
  - `pinv` - Moore-Penrose pseudo-inverse for full-rank matrices (via least-squares).
  - `lstsq` - least-squares solution to `Ax = b` (thin wrapper over NuMojo's `lstsq`).
  - `norm` - vector (`1`/`2`/`inf`) and matrix (`fro`/`1`/`inf`) norms.
  - `det`, `trace` - re-exported from NuMojo.
  - `matmul`, `dot`, `outer`, `kron`, `tensordot`, `cross`, `diagonal` - re-exported from NuMojo for convenience.
  - The general (non-symmetric) eigenvalue problem, where eigenvalues may be complex, is not yet implemented (tracked as future work).
  - `examples/linalg_examples.mojo` and `tests/test_linalg.mojo` covering the new module.
- **Eigenvalues and SVD** (`scijo.linalg`):
  - `eigh` / `eigvalsh` - eigenvalues and eigenvectors of a real symmetric matrix, via the classic cyclic Jacobi eigenvalue algorithm, iterating to a convergence tolerance (not a fixed sweep count).
  - `svd` / `svdvals` - singular value decomposition via one-sided Jacobi column orthogonalization, supporting rectangular matrices.
  - `matrix_rank`, `cond` - built on `svdvals`.
  - `norm`'s matrix `ord="2"` (induced 2-norm / largest singular value) is now implemented, using `svdvals`.
  - `pinv` rewritten on top of `svd`: now a proper rank-revealing Moore-Penrose pseudo-inverse (`V @ diag(1/s) @ U.T`, zeroing singular values below `rcond` times the largest), rather than full-rank-only.
  - `examples/linalg_examples.mojo` and `tests/test_linalg.mojo` extended to cover the new functions, including comparisons against NumPy's `eigh`/`svd`.
- **Multi-dimensional root finding** (`scijo.optimize.root`), for `f: R^n -> R^n`, matching `scipy.optimize.root`'s frontend signature:
  - `method="newton"` (default): `root[dtype, f](x0, ...)` estimates the Jacobian with `scijo.differentiate.jacobian` at every iteration; `root[dtype, f, jac](x0, ...)` takes an analytic Jacobian instead and skips that cost. Solves the Newton linear system at each step with `scijo.linalg.solve`.
  - `method="broyden1"`: Broyden's "good" method, derivative-free - maintains a running approximation of the inverse Jacobian, starting at the identity and refined after every step by a rank-1 (Sherman-Morrison) correction, so `f` is the only function ever evaluated (no finite-difference Jacobian columns, no analytic derivative).
  - `RootResultVector` - the vector-valued analog of `RootResult` (`x`, `fun`, `nit`, `nfev`, `success`, `message`, `method`).
  - `examples/root_examples.mojo` and `tests/test_root.mojo` covering both methods, including a comparison against `scipy.optimize.root(method="broyden1")` on a linear system with a single, unambiguous root.
- **Args-free callback overloads** for every callback-taking public function: `derivative`, `jacobian`, `hessian`, `quad`, `root_scalar`, `bisect`, `brent`, `secant`, `newton`, `root`, `minimize_scalar`. Each now has a `def(x) -> ...` overload alongside the existing `def(x, args) -> ...` one, so a callback that doesn't need extra parameters no longer has to carry an unused `args` argument - capture what you need from the enclosing scope instead. The `args`-taking overloads are unchanged and still the right tool for a function reused across call sites with different parameter values (a module-level `def` can't `capturing`-capture, since it has no enclosing scope).
- **N-dimensional FFT** (`scijo.fft`):
  - `fftn` / `ifftn` - forward/inverse FFT over one or more axes of an N-dimensional `ComplexNDArray`, matching `scipy.fft.fftn`/`ifftn`. Applies the existing 1-D Cooley-Tukey `fft`/`ifft` to every line along each requested axis; every transformed axis's length must be a power of 2.
  - `fft2` / `ifft2` - convenience wrappers over `fftn`/`ifftn` defaulting to the last two axes, matching `scipy.fft.fft2`/`ifft2`.
  - `examples/fft_examples.mojo` extended and `tests/test_fftn.mojo` added covering the new functions.
- **Multi-dimensional minimization** (`scijo.optimize`):
  - `minimize` - minimize a scalar-valued function of several variables (`f: R^n -> R`), matching `scipy.optimize.minimize`'s frontend signature. Three methods:
    - `method="Nelder-Mead"` (default): derivative-free simplex method. Never evaluates a gradient or Hessian; convergence checked on both the simplex's point-to-point spread (`xatol`) and function-value spread (`fatol`), matching SciPy's own criteria.
    - `method="BFGS"`: quasi-Newton method maintaining a running inverse-Hessian approximation (BFGS secant update) and a backtracking line search satisfying the Armijo condition. Gradient estimated with central finite differences (`fd_step`); converges once `||grad f(x)|| <= gtol`.
    - `method="CG"`: nonlinear conjugate gradient (Polak-Ribiere, with periodic restarts), same gradient/line-search machinery as BFGS but O(n) memory per iteration instead of O(n^2).
  - `OptimizeResultVector` - the vector-valued analog of `OptimizeResult` (`x`, `fun`, `nit`, `nfev`, `success`, `message`, `method`).
  - `examples/minimize_examples.mojo` and `tests/test_minimize.mojo` covering all three methods.
- **Hessian for vector-valued functions** (`scijo.differentiate`):
  - `hessian` overload for `f: R^n -> R^m` (a callback returning `NDArray`
    instead of `Scalar`): applies the existing central-difference stencil
    to every output component and stacks the results into an `(m, n, n)`
    tensor, `H[k, i, j] = ∂²f_k/∂x_i∂x_j`. Args-taking and args-free
    variants, matching the existing scalar-valued `hessian`.
  - `examples/differentiate_examples.mojo` and `tests/test_differentiate.mojo`
    extended to cover the new overloads.

### Changed
- **Removed the MSL dependency**: `scijo.integrate.quad` (`qng`/`qag`/`qags`)
  and `scijo.optimize.root_scalar`'s `bisect`/`brent`/`newton`/`secant` were
  the last functions backed by the external MSL library; both are now native:
  - `quad` is built on the Gauss-Kronrod rules and adaptive-subdivision
    priority queue already present in `scijo.integrate.utility` (15/21/43/87
    point rules, QUADPACK-style). `qng` runs the same accuracy cascade as
    before; `qag` adaptively subdivides using the requested `qag_rule` (the
    31/41/51/61-point requests are served by the next larger tabulated rule,
    43 or 87); `qags` adds Wynn epsilon extrapolation on the running integral
    estimate.
  - `bisect`, `brent` (root-finding), `newton`, and `secant` in
    `scijo.optimize.root_scalar` are now independent implementations of the
    standard algorithms, matching the existing native `minimize_scalar`
    solvers in style.
  - SciJo now depends only on NuMojo; `msl` is removed from `pixi.toml`.
- The `numojo` dependency, temporarily pinned earlier in development to a feature branch adding `qr`/`cholesky`/`lstsq`, now targets the NuMojo v0.11.0 release.

### Fixed
- **`rfft` zero-padding for non-power-of-two inputs**: explicitly initialize
  the padded tail before transforming. Previously those elements contained
  uninitialized data, producing an incorrect spectrum and inverse round trip.
- **Closure-capture miscompile with generic callback parameters**, across every public callback-taking function (`scijo.differentiate.derivative`/`jacobian`/`hessian`, `scijo.integrate.quad`, `scijo.optimize.root_scalar`/`minimize_scalar`/`root`/`minimize`): a closure capturing outer-scope runtime state, passed as a generic `capturing`-effect closure-type parameter and called from inside the receiving generic function (or a further generic helper it forwards to), was silently computing garbage (e.g. a Jacobian of all zeros, or a BFGS gradient of NaN) on the current Mojo toolchain - no error raised. Closures that only read their own `args` parameter (the common, recommended pattern) were unaffected; this only bit a closure that actually captured a variable from its enclosing scope. Fixed everywhere by declaring those closure-type parameters with the parameterized `capturing[_]` effect instead of bare `capturing` (ordering: `raises thin capturing[_] -> ReturnType where ...`, or `raises capturing[_] -> ReturnType` where no `where`-constraint is needed), which lets the compiler track the closure's origin per call site instead of miscomputing it.
- **Test suite correctness audit**: several test files wrapped their entire
  body - including the actual `assert_*` comparisons against SciPy/NumPy -
  in a single bare `try: ... except: print("SciPy not available, skipping
  ...")`. A genuine assertion failure inside that block was indistinguishable
  from a missing import and was silently swallowed, so the test still
  reported PASS. Restructured every such function (`test_fft.mojo`,
  `test_fftn.mojo`, `test_interpolate.mojo`, `test_trapezoid.mojo`) so only
  the import call is protected (with an early `return` on failure) and the
  assertions run unprotected. Two "expect this to raise" tests
  (`test_differentiate.mojo::test_error_conditions`,
  `test_root_scalar.mojo::test_bisect_invalid_bracket_raises`) had the same
  flaw in miniature - a failing `assert_false`/`assert_equal` placed *inside*
  the `try` was itself caught by the following bare `except: pass` - fixed to
  the standard raised-flag-checked-after-the-try pattern already used
  elsewhere in the suite. Restructuring surfaced four real bugs that had been
  masked this way (see below); a fifth (`test_trapezoid.mojo`'s
  `test_scipy_compatibility`) turned out to be a bug in the test itself
  (`python.list(...)` called on the `numpy` module object, which has no such
  attribute - fixed to `Python.list(...)`).
- **`fftfreq`** (`scijo.fft`): wrong split point between positive and
  negative frequencies for odd `n` (used `n // 2` for both parities; the
  positive/zero block needs `(n + 1) // 2` entries, since index `n // 2`
  itself is the last positive frequency, not the first negative one - e.g.
  `fftfreq(7)` returned `[0, 1, 2, -4, -3, -2, -1]` instead of
  `[0, 1, 2, 3, -3, -2, -1]`). `fftshift`/`ifftshift` inherited this via their
  own odd-`n` tests, which reused `fftfreq`.
- **`cumulative_simpson`** and **`simpson`** (`scijo.integrate`): the
  even-length fallback for the last, unpaired interval used a plain
  trapezoid estimate instead of the correct sub-panel integral of the
  quadratic interpolant through the last three points, undercounting that
  interval's curvature (e.g. `simpson([1,4,1,4], dx=1)` returned `8.5`
  instead of scipy's `8.0`). Fixed both the `dx`- and `x`-based `simpson`
  overloads; the `x`-based (non-uniform spacing) overload additionally had
  the main-loop panel formula silently assume the two intervals within each
  Simpson panel were equal length, which is not guaranteed for arbitrary
  `x` - replaced with the general unequal-spacing formula, verified against
  `scipy.integrate.simpson` for several non-uniform cases including spacing
  that varies within a single panel.
- **Golden-section search** (`scijo.optimize.minimize_scalar`,
  `method="Golden"`): the interval-update branches in `_golden_minimize` had
  `a`/`b` assigned to the wrong side, so the search could converge to the
  wrong point outright (for a bracket symmetric about the minimum, the
  minimum was discarded from *both* candidate sub-intervals on the very
  first step). Found while validating the native `root_scalar` solvers above,
  since `"Brent"` and `"Bounded"` were unaffected.
- **`Akima1DInterpolator`** (`scijo.interpolate`), and the functional
  `interp[..., type="akima"]` entry point (previously a second,
  independently-buggy copy of the same logic, now delegating to
  `Akima1DInterpolator`): the weighted-slope formula was only applied to
  interior points; the two points nearest each boundary used ad hoc
  formulas (the raw edge slope, and a plain average of the two nearest
  slopes) instead of Akima's actual boundary rule - extending the slope
  sequence at each end with two quadratically-extrapolated "phantom"
  slopes and applying the same weighted formula everywhere. Verified against
  `scipy.interpolate.Akima1DInterpolator`'s derivative values at every knot
  for several data sets (up to a few `1e-15`).
- Data-entry typo in `scijo.integrate.utility`'s 21-point Gauss-Kronrod
  weight table (`0.0325816230796473` should have been `0.0325581623079647`
  - a digit transposition), found while validating the native `quad`
  above against known integrals; this table backs both
  `gk21_kronrod_weights`/`gk21_gauss_weights` and (via the shared
  embedded-rule values) `gk43_gauss21_weights`.
- **Release packaging** (`pixi.toml`, `pixi.lock`): `pixi.lock` had drifted
  from `pixi.toml` (still locked to a local `../numojo` path checkout from
  development, rather than the `numojo` git dependency `pixi.toml` declares)
  - regenerated via `pixi lock`. The `feature.test` `python` pin
  (`>=3.15.0,<3.16`) was narrowed to `>=3.13,<3.15`: conda-forge's current
  `cpython 3.15.0` build for `osx-arm64` ships no shared `libpython`,
  which crashes every test that imports `numpy`/`scipy` for comparison
  (`dlopen failed`) rather than raising a catchable Mojo error.
- `tests/test_linalg.mojo::test_trace`: `trace` (re-exported from NuMojo)
  now returns a 0-D array; indexing it with `.item(0)` raises
  (`Cannot index a 0-D array ... Call .item() with no arguments`) on the
  NuMojo v0.11.0 release. Fixed to `.item()`.

## [v0.2.0] - 2026-09-04
### Added
- **Optimization module** (`scijo.optimize`):
  - `root_scalar` - Unified scalar root-finding interface with method dispatch.
  - `newton` - Newton-Raphson root-finding method.
  - `bisect` - Bisection method for bracketed roots.
  - `secant` - Derivative-free secant method.
  - `minimize_scalar` - Scalar function minimization (Brent's method, golden section, bounded).
  - `OptimizeResult` struct for minimization results.
  - `RootResults` struct for root-finding results.
- **Interpolation** (`scijo.interpolate`):
  - `CubicSpline` - callable natural cubic spline interpolator struct, matching `scipy.interpolate.CubicSpline` API (compile-time `bc_type` param, scalar and array `__call__`).
  - `Akima1DInterpolator` - callable Akima piecewise cubic interpolator struct, matching `scipy.interpolate.Akima1DInterpolator` API (scalar and array `__call__`).
  - `interp[..., type="cubic"]` and `interp[..., type="akima"]` - functional interface for cubic spline and Akima interpolation.
  - Both callable structs exported from `scijo.interpolate` alongside `LinearInterpolator`.
- **Integration** (`scijo.integrate`):
  - `quad[..., method="qag"]` and `quad[..., method="qags"]` - adaptive Gauss-Kronrod integration via MSL backend.
  - `QAG_GK15`, `QAG_GK21`, `QAG_GK31`, `QAG_GK41`, `QAG_GK51`, `QAG_GK61` - compile-time rule constants for the `qag_rule` parameter, mirroring MSL's `MSL_INTEG_GAUSS*` values. All exported from `scijo.integrate`.
- **Optimization** (`scijo.optimize`):
  - `brent` - direct Brent bracketed root-finding wrapper (MSL backend).
  - `root_scalar[..., method="brent"]` - Brent method via unified `root_scalar` interface.
- **Differentiation**:
  - `jacobian` - Jacobian matrix computation for vector-valued functions with parallelized column evaluation.
- **Integration**:
  - `simpson` - Simpson's rule for discrete data (uniform and non-uniform grids).
  - `romb` - Romberg integration with Richardson extrapolation.
- **Constants**:
  - `precision()` - Get relative precision of a physical constant.
  - `find()` - Search constants by substring.
  - `list_all_constants()` - List all available constant names.
  - `get_constant_tuple()` - Get (value, unit, uncertainty) tuple.
  - `convert_temperature()` - Convert between Celsius, Fahrenheit, and Kelvin.
  - `lambdanu()` / `nulambda()` - Frequency-wavelength conversions.
- Developer guide (`docs/developer_guide.md`) covering file headers, docstrings, naming, testing, and contribution conventions.
- Module-level docstrings to all `__init__.mojo` and implementation files.
- Per-field docstrings to all result structs (`DiffResult`, `IntegralResult`, `RootResults`, `OptimizeResult`).
- **Documentation**: `docs/MANUAL.md`, a full prose tour of every module (getting
  started, per-module sections with gotchas, an Errors section, and appendices
  on the NuMojo backend and unimplemented features).
- **Examples**: an `examples/` directory with one runnable `.mojo` file per
  module (`differentiate`, `integrate`, `interpolate`, `fft`, `constants`,
  `optimize`) plus `examples/run_all.sh` to run them all.
- Re-exported NuMojo's dtype aliases (`f16`, `f32`, `f64`, `i8`...`i256`,
  `u8`...`u256`, `int`, `uint`, `boolean`, `bf16`) from the top-level `scijo`
  package, so `scijo.f64` (or `sj.f64` under `import scijo as sj`) works
  without a separate `numojo` import.

### Changed
- Standardized license header block across all files (`# SciJo: <module> module for Mojo`).
- Rewrote all function and struct docstrings to follow the Mojo docstring style guide (consistent `Parameters:`, `Args:`, `Returns:`, `Raises:`, `Constraints:`, `Examples:` sections).
- Standardized `Args:` label everywhere (replaced `Arguments:` in `integrate.fixed_sample`).
- Standardized parameter descriptions (e.g., `"The floating-point data type."` across all modules).
- Renamed misleading `central_diff` variable to `diff_estimate` in forward/backward derivative functions.
- Updated README with new modules (Optimization, Jacobian, Simpson, Romberg) and quick-start examples.
- Updated roadmap to mark completed items.
- Bumped Mojo requirement to the stable `1.0.0` release (from `1.0.0b2`).
- Pinned the NuMojo dependency to its `main` branch (from `pre-0.10`).
- Reorganized and standardized file headers and imports across the codebase.
- Linked the new Manual and Examples from the README.

### Fixed
- Fixed `simpson` loop bounds in `fixed_sample.mojo` to prevent out-of-bounds access for even-sized arrays; added trapezoidal fallback.
- Fixed error messages in `root_scalar.mojo` incorrectly referencing "newton" in `bisect` and `secant` functions.
- Fixed backward difference loop counter in `deriv.mojo` from `Scalar[dtype]` to `Int`.
- Fixed `Scalar[Self.dtype]` typo in `generate_backward_finite_difference_table` return docstring.
- Removed duplicate `value` import in `constants/__init__.mojo`.
- Fixed coefficient table creation in `generate_central_finite_difference_table` and related functions for Dict literal syntax.
- Fixed README installation examples: corrected GitHub URLs to `mojomath/SciJo`.
- Fixed docstring format in `convert_temperature()`: removed `Parameters:` section, added `Examples:` with concrete conversions.
- Fixed README code examples: removed undefined `sj` alias, standardized dtype notation from `Float64` to `f64`.
- Replaced all direct `._buf.ptr[i]` NDArray buffer access with `.unsafe_load(i)` /
  `.unsafe_store(i, value)` throughout `scijo.interpolate`, `scijo.integrate`,
  and `scijo.fft`, eliminating the deprecation warnings raised by `pixi run package`.
- Fixed `sj.f64`-style calls failing to compile in the test suite - `scijo` did
  not re-export any dtype alias (see Added, above).
- Fixed every code sample in the README Quick Start: `fn` was removed from Mojo
  in favor of `def`; `method=` on `root_scalar`/`minimize_scalar` is a
  compile-time keyword parameter and must go in the brackets, not the call
  arguments; `minimize_scalar`'s bracket argument is `bracket=`, not `Bracket=`;
  `derivative`/`quad` take `atol=`/`rtol=` directly, not a `tolerance=` dict;
  variadic-style `List[Scalar[f64]](2.0)` construction was replaced with the
  list-literal form; the Integration sample's import path was corrected from
  `scijo.integrate.quad` to `scijo.integrate`. All six samples now compile and
  run as written.
- Fixed callback-taking public functions (`derivative`, `jacobian`, `hessian`,
  `root_scalar` and its individual solvers, `minimize_scalar`, `root`) so a
  callback that itself requires `where dtype.is_floating_point()` (e.g. one
  that calls `sin`/`cos`/`exp`) can be passed to them. Previously their
  generic callback-parameter type lacked that constraint, so the
  supplied-closure's type and the expected parameter type disagreed and the
  call failed to type-check, even though the constraint holds trivially once
  the outer `dtype` is fixed to a concrete floating-point type.
- Removed stray "matching `scipy.X`"-style references scattered through
  docstrings and module headers across `scijo/`; genuinely useful
  attributions (e.g. the CODATA data source, the Akima/Simpson algorithmic
  rationale) were kept, reworded to describe behavior directly rather than
  by comparison.

### Removed
- No removals in this release.

### Security
- No security-related changes in this release.

## [v0.1.0] - initial release
- Initial public release (baseline for v0.2)
