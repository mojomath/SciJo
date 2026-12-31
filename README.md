# SciJo

<div align="center">
    <img src="./assets/scijo.png" alt="SciJo Logo" width="200" style="border-radius: 32px; margin-bottom: 200px; display: block; border: 3px solid rgba(0, 0, 0, 0.15); box-shadow: 0 20px 45px rgba(0, 0, 0, 0.25); background: #fff;"/>
  <p style="font-size: 1.2em; color: #666; margin: 0; padding: 10px 20px; line-height: 1.5;">
    <em>SciJo is a high-performance scientific computing library written in Mojo🔥, inspired by SciPy.</em>
  </p>
</div>

**[Manual»](docs/MANUAL.md)** | **[Changelog»](docs/changelog.md)** | **[Examples»](examples/)**

## Overview

SciJo is a high-performance scientific computing library for Mojo that brings the power and familiarity of SciPy to the Mojo ecosystem. Written in pure Mojo and built on top of **[NuMojo](https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo)**, SciJo combines the performance benefits of native compilation with the type safety guarantees of Mojo's advanced type system.

## Features

- **Pure Mojo**: Native implementation for maximum performance
- **Familiar APIs**: SciPy-inspired interfaces for easy adoption
- **Type Safe**: Compile-time guarantees with Mojo's type system
- **NuMojo Backend**: Efficient array operations and complex number support

## Current Modules

### Numerical Differentiation (`scijo.differentiate`)
Accurate derivatives using finite difference methods:
- **`derivative`**: Central, forward, and backward differences
- **`jacobian`**: Jacobian matrix computation for vector-valued functions
- **`hessian`**: Hessian matrix for scalar-valued functions, or Hessian tensor (one matrix per output component) for vector-valued functions
- **Order control**: Specify accuracy order (1-6 for forward/backward, 2, 4, 6 or 8 for central)
- **Adaptive stepping**: Step size refinement using successive estimates
- **Error estimation**: Optional change between successive estimates

### Integration (`scijo.integrate`)
Numerical integration with adaptive algorithms:
- **`quad`**: Adaptive quadrature via native Gauss-Kronrod rules (QUADPACK-style)
  - `method="qng"` - non-adaptive Gauss-Kronrod-Patterson (10, 21, 43, 87 point rules)
  - `method="qag"` - adaptive Gauss-Kronrod with configurable rule (`qag_rule=`)
  - `method="qags"` - adaptive + Wynn epsilon extrapolation
  - QAG and QAGS use the exact point count selected by `QAG_GK15`, `QAG_GK21` (default), `QAG_GK31`, `QAG_GK41`, `QAG_GK51`, `QAG_GK61`
- **`fixed_quad`**: Fixed-order Gauss-Legendre quadrature (no adaptivity, no error estimate)
- **`dblquad`** / **`tplquad`**: Double/triple integrals over regions bounded by functions of the outer variable(s)
- **`nquad`**: Integral of an N-variable function over a hyperrectangle (constant bounds)
  - `dblquad`/`tplquad`/`nquad` use fixed-order tensor-product Gauss-Legendre quadrature, not adaptive QUADPACK
- **`trapezoid`**: Composite trapezoidal rule for uniform or non-uniform grids
- **`simpson`**: Simpson's rule for discrete data
- **`romb`**: Romberg integration with Richardson extrapolation
- **`solve_ivp`**: Initial value problem solver (`method="RK45"`, Dormand-Prince),
  with adaptive step-size control, `t_eval` support, and partial trajectories on failure

### Interpolation (`scijo.interpolate`)
1D data interpolation:
- **`LinearInterpolator`** / **`interp1d`**: Linear interpolation, callable object and functional interface
- **`CubicSpline`**: Natural cubic spline interpolator (`scipy.interpolate.CubicSpline`-compatible)
- **`Akima1DInterpolator`**: Akima piecewise cubic interpolator (`scipy.interpolate.Akima1DInterpolator`-compatible)
- **`PchipInterpolator`** / **`pchip_interpolate`**: Shape-preserving piecewise cubic Hermite interpolator (`scipy.interpolate.PchipInterpolator`-compatible), callable object and functional interface
- **`interp`**: Functional interface supporting `type="linear"`, `"cubic"`, `"akima"`, `"pchip"`
- Out-of-bounds control via `bounds_error` / `fill_value`
- Compatible with NuMojo arrays

N-D data interpolation on a regular (rectilinear) grid:
- **`RegularGridInterpolator`** / **`interpn`**: `method="linear"` or `"nearest"`
  on data sampled on an N-dimensional regular grid (`scipy.interpolate.RegularGridInterpolator`/
  `interpn`-compatible), supporting ascending or descending axes, singleton
  axes, and batched queries of arbitrary leading shape
- Out-of-bounds control via `bounds_error` / `fill_value` (defaults to `nan`);
  `fill_value=None` extrapolates through the nearest boundary interval

### FFT (`scijo.fft`)
Fast Fourier Transform operations:
- **`fft`** / **`ifft`**: Forward/inverse FFT using the Cooley-Tukey algorithm
- **`fftn`** / **`ifftn`**: N-dimensional forward/inverse FFT over one or more axes
- **`fft2`** / **`ifft2`**: 2-dimensional forward/inverse FFT (convenience wrapper over `fftn`/`ifftn`)
- **`rfft`** / **`irfft`**: Real-input FFT and its inverse
- **`rfftn`** / **`irfftn`**: N-dimensional real-input FFT over one or more axes
- **`rfft2`** / **`irfft2`**: 2-dimensional real-input FFT (convenience wrapper over `rfftn`/`irfftn`)
- Arbitrary-length support: power-of-2 lengths use the Cooley-Tukey radix-2
  algorithm directly; every other length uses Bluestein's algorithm
  (still `O(n log n)`) - no length is silently padded
- Compatible with NumPy's FFT conventions

### Physical Constants (`scijo.constants`)
Access fundamental physical constants from CODATA 2022:
- Comprehensive physical constants with values, units, and uncertainties
- Mathematical constants (pi, golden ratio, etc.)
- SI prefixes, binary prefixes, and unit conversions
- Helper functions: `value()`, `unit()`, `precision()`, `find()`
- Temperature conversion utilities
- Compatible with `scipy.constants` structure

### Linear Algebra (`scijo.linalg`)
Linear algebra, built on NuMojo's linalg primitives:
- **Decompositions**: `lu` (pivoted, `A == P @ L @ U`), `qr` (reduced, Householder), `cholesky` (lower/upper)
- **Eigenvalues/SVD**: `eigh`/`eigvalsh` (symmetric, via cyclic Jacobi), `eig`/`eigvals` (general non-symmetric, via complex-arithmetic shifted QR), `svd`/`svdvals` (via one-sided Jacobi), `matrix_rank`, `cond`
- **Solvers**: `solve`, `solve_triangular`, `inv`, `pinv` (SVD-based, rank-deficient OK), `lstsq` — all accept 1-D or 2-D right-hand sides
- **Norms**: `norm` (vector `1`/`2`/`inf`, matrix `fro`/`1`/`2`/`inf`), `det`, `trace`
- **Matrix functions/structured matrices**: `expm` (scaling-and-squaring, Padé[6/6]), `block_diag`, `toeplitz`, `null_space`/`orth` (via the Gram matrix's eigendecomposition)
- Re-exports `matmul`, `dot`, `outer`, `kron`, `tensordot`, `cross`, `diagonal` from NuMojo for convenience

### Optimization (`scijo.optimize`)
Scalar and multi-dimensional root-finding, and scalar and multi-dimensional
minimization:
- **`root_scalar`**: Unified interface for scalar root finding
  - **`newton`**: Newton-Raphson method
  - **`bisect`**: Bisection method
  - **`secant`**: Secant method (derivative-free)
  - **`brent`**: Brent's bracketed method
- **`root`**: Multi-dimensional root finding (`f: R^n -> R^n`)
  - `method="newton"` (default): finite-difference Jacobian, or supply an analytic one: `root[f64](f[f64], jac[f64], x0)`
  - `method="broyden1"`: Broyden's quasi-Newton method, derivative-free (never forms a Jacobian)
- **`minimize_scalar`**: Scalar function minimization
  - Brent's method, golden section search, bounded minimization
- **`minimize`**: Multi-dimensional minimization (`f: R^n -> R`)
  - `method="Nelder-Mead"` (default): derivative-free simplex method
  - `method="BFGS"` / `method="CG"`: gradient-based, with the gradient estimated via finite differences
  - `method="Powell"`: derivative-free, sequential line minimization along a rotating set of conjugate directions
  - `method="L-BFGS-B"`: limited-memory BFGS (projected-gradient variant), gradient via finite differences
  - `method="Powell"` and `method="L-BFGS-B"` accept simple box constraints via `bounds=(lo, hi)`
- **`least_squares`**: Nonlinear least squares (`f: R^n -> R^m`, minimizes `0.5 * sum(f(x)**2)`)
  - `method="lm"` (default and only method): Levenberg-Marquardt with a finite-difference Jacobian
- **`curve_fit`**: Fits a parametric model to `(xdata, ydata)` data, via `least_squares`

### Types (`scijo.types`)
A `Numeric` trait and its conformers, for code that runs generically over plain
`Float64`/`Float32`/`SIMD` values, complex values, or values that carry their
own exact derivatives:
- **`Numeric`**: the trait (`+`, `-`, `*`, `/`, `exp`, `log`, `sqrt`, `sin`, `cos`, `abs`, `copysign`, `floor`, `ceil`, `trunc`, `erf`, `erfc`, `one()`, `constant()`) with retroactive `__extension SIMD(Numeric)` so `Float64`, `Float32`, and multi-lane `SIMD` conform directly with no wrapper
- **Branchless GPU-safe helpers**: `mask_ge`, `select`, `nonzero_or`, `max_of`, `min_of`
- **`Complex`**: `re + im*i`, with complex arithmetic and transcendentals
- **`Dual`**: forward-mode automatic differentiation — `(value, derivative)`, with nesting for higher-order derivatives
- **`Gradient`**: vector forward-mode AD — `(value, derivs)` for computing a full `N`-component gradient in a single pass, with `seed_gradient`, `grad`, and `value_and_grad`
- **`DoubleFloat`** (`DoubleDouble`): extended-precision `(hi, lo)` pair arithmetic (~106-bit significand for `Float64`, ~48-bit for `Float32`), branchless and GPU-safe
- **`Interval`**: closed interval `[lo, hi]` arithmetic with branchless outward ULP widening, monotonicity-aware transcendentals, and GPU safety
- **`variable`** / **`variable2`**: build a seeded `Dual[T]` or nested `Dual[Dual[T]]` for any `T: Numeric` without naming the nested generic type
- **Functional AD wrappers**: `deriv`, `value_and_deriv`, `deriv2`, `value_deriv_deriv2`

### Special Functions (`scijo.special`)
All 98 scalar special functions are written generically over `scijo.types.Numeric`
— branchless, zero-allocation, SIMD-wide, `Dual`-differentiable, and GPU-safe
(verified on Apple Silicon Metal and against 50-digit `mpmath`):
- **Gamma, beta, digamma & polygamma**: `gamma`, `lngamma`, `gammasgn`, `beta`, `lnbeta`, `digamma`, `polygamma`
- **Error & normal distributions**: `erf`, `erfc`, `erfinv`, `erfcinv`, `ndtr`, `log_ndtr`, `ndtri`
- **Incomplete gamma & beta**: `gamma_inc`, `gamma_incc`, `gammaincinv`, `gammainccinv`, `beta_inc`, `betaincc`, `betaincinv`
- **Combinatorics**: `factorial`, `comb`, `perm`, `poch`
- **Information theory & ML**: `xlogy`, `xlog1py`, `entr`, `rel_entr`, `kl_div`, `expit`, `logit`, `log_expit`, `logsumexp`
- **Bessel & Struve**: `bessel_j0/j1/y0/y1/i0/i1/k0/k1`, `bessel_i0e/i1e/k0e/k1e`, `bessel_jn/yn/in/kn`, `bessel_jv/yv/iv/ive/kv/kve`, `spherical_jn/yn`, `struve`, `modstruve`
- **Airy, Faddeeva & Dawson**: `airy_ai`, `airy_bi`, `wofz`, `dawsn`
- **Integrals**: `exp1`, `expi`, `expn`, `sici`, `shichi`, `fresnel`, Carlson/Legendre elliptic (`elliprf`, `elliprd`, `elliprc`, `elliprj`, `ellipk`, `ellipkm1`, `ellipe`, `ellipkinc`, `ellipeinc`)
- **Hypergeometric, Lambert W, Zeta & Owen's T**: `hyp1f1`, `hyp2f1`, `lambertw`, `zeta`, `zetac`, `owens_t`
- **Orthogonal polynomials**: `legendre`, `eval_chebyt`, `eval_chebyu`, `eval_hermite`, `eval_hermitenorm`, `eval_laguerre`, `eval_genlaguerre`, `eval_jacobi`, `eval_gegenbauer`

### Signal Processing (`scijo.signal`)
Basic 1-D signal-processing tools:
- **`convolve`** / **`correlate`**: direct (`O(n*m)`) linear convolution and cross-correlation, `mode="full"`/`"same"`/`"valid"`
- **`fftconvolve`**: FFT-based linear convolution via `scijo.fft`, same modes, agrees with `convolve` up to floating-point error
- **`detrend`**: remove a constant or linear trend from 1-D data (`type="constant"`/`"linear"`)
- **`find_peaks`**: locate local maxima, with `height`/`threshold`/`distance`/`prominence` selectors (plateau-aware)
- **`lfilter`**: apply a digital IIR/FIR filter (Direct Form II Transposed, zero initial conditions)
- **`filtfilt`**: zero-phase forward-backward filtering (odd-reflection padding, steady-state initial conditions)
- **`butter`**: design a Butterworth digital filter via the bilinear transform (`btype="low"`/`"high"`)

## Installation

### Version Compatibility

| SciJo  | Mojo      | NuMojo  |
|--------|-----------|---------|
| Development | `==1.3.0` | v0.13.0 |
| v0.5.1 | `==1.3.0` | v0.13.0 |
| v0.5.0 | `==1.3.0` | v0.13.0 |
| v0.4.0 | `>=1.2.0` | v0.12.0 |
| v0.3.0 | `>=1.1.0` | v0.11.0 |

### Method 1 (Recommended): Mojo Forge via Pixi
For most users, we recommend installing a stable release from [Mojo Forge](https://forge.mojolang.org) through Pixi for guaranteed compatibility and reproducibility.

Add the following to your `pixi.toml`:
```toml
[workspace]
channels = [
    "https://forge.mojolang.org",
    "https://conda.modular.com/max",
    "conda-forge",
]
platforms = ["osx-arm64", "linux-64"]

[dependencies]
scijo = "==0.5.1"
```

Then run:
```bash
pixi install
```

SciJo v0.5.1 requires Mojo 1.3.0, MAX Core 26.8.0, and NuMojo 0.13.0 (installed automatically from Mojo Forge).

### Method 2: Git Installation with pixi-build-mojo
Install the SciJo v0.5.1 release directly from GitHub.

Add to your `pixi.toml`:
```toml
[workspace]
channels = [
    "https://forge.mojolang.org",
    "https://conda.modular.com/max",
    "conda-forge",
]
platforms = ["osx-arm64", "linux-64"]
preview = ["pixi-build"]

[dependencies]
scijo = { git = "https://github.com/mojomath/SciJo.git", tag = "v0.5.1" }
```

Then run:
```bash
pixi install
```

### Method 3: Build from Source

The development checkout uses stable Mojo 1.3.0, MAX Core 26.8.0, and
NuMojo 0.13.0 from Mojo Forge. Use the committed lockfile to reproduce the
tested environment.

```bash
# Clone and build
git clone https://github.com/mojomath/SciJo.git
cd SciJo
pixi install --locked
pixi run --environment default package   # mojo precompile scijo && cp scijo.mojoc tests/

# Point your program at the precompiled package
pixi run --environment default mojo run -I . my_program.mojo
```

## Quick Start

These examples use the v0.5.1 API. Pass callbacks as the first argument,
for example `derivative[f64](f[f64], x)`. When migrating a solver call, name
tolerances, limits, and settings that were passed positionally, as in
`derivative[f64](f[f64], x, atol=1e-8)`. Pass method selectors by keyword
inside brackets, as in `quad[f64, method="qags"](f[f64], a, b, limit=100)`.
Unsupported method strings cause a compile-time error. For v0.5.1, see the
[release examples](https://github.com/mojomath/SciJo/tree/v0.5.1/examples).

### Numerical Differentiation
```mojo
from scijo.differentiate import derivative
from scijo.prelude import *

def simple_function[
    dtype: DType
](x: Scalar[dtype]) -> Scalar[dtype]:
    return 2.0 * x * x + 2.0 * x + 1.0

def main() raises:
    var result = derivative[f64, step_direction=0](
        simple_function[f64],
        x0=1.0,
        atol=1e-8,
        rtol=1e-8,
        order=6,
    )
    print("Derivative result:", result.df, result.info)
```

### Integration
```mojo
from scijo.integrate import quad
from scijo.prelude import *

def simple_function[
    dtype: DType
](x: Scalar[dtype]) -> Scalar[dtype]:
    """A simple function for testing."""
    return 2.0 * x * x + 2.0 * x + 1.0

def main() raises:
    var result = quad[f64](
        simple_function[f64],
        a=0.0,
        b=1.0,
        atol=1e-6,
        rtol=1e-6,
    )
    print("Integral value:", result.integral)
```

### Interpolation
```mojo
from scijo.interpolate import interp1d, CubicSpline, Akima1DInterpolator, PchipInterpolator
import numojo as nm

def main() raises:
    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = x * x

    # Linear (callable object)
    var li = interp1d(x, y, bounds_error=False)
    print(li(Scalar[nm.f64](3.7)))

    # Natural cubic spline
    var cs = CubicSpline(x, y)
    print(cs(nm.linspace[nm.f64](0.5, 9.5, 5)))

    # Akima
    var ak = Akima1DInterpolator(x, y)
    print(ak(Scalar[nm.f64](3.7)))

    # PCHIP (shape-preserving: won't overshoot monotonic data)
    var pc = PchipInterpolator(x, y)
    print(pc(Scalar[nm.f64](3.7)))
```

### FFT
```mojo
from scijo.fft import fft, ifft, fftn, ifftn
import numojo as nm

def main() raises:
    # Create complex array
    var arr = nm.arange[nm.cf64](nm.CScalar[nm.cf64](0), nm.CScalar[nm.cf64](8))

    # Forward FFT
    var y_fft = fft[nm.cf64](arr)
    print("FFT result:", y_fft)

    # Inverse FFT
    var y_ifft = ifft[nm.cf64](y_fft)
    print("IFFT result:", y_ifft)

    # N-dimensional FFT: transforms over every axis by default
    var arr2d = nm.arange[nm.cf64](
        nm.CScalar[nm.cf64](0), nm.CScalar[nm.cf64](16)
    ).reshape(nm.Shape(4, 4))
    var y_fftn = fftn[nm.cf64](arr2d)
    print("FFTN result:", y_fftn)
    var y_ifftn = ifftn[nm.cf64](y_fftn)
    print("IFFTN result:", y_ifftn)
```

### Physical Constants
```mojo
from scijo.constants import physical_constants, value, unit

def main() raises:
    print("Speed of light:", value("speed_of_light_in_vacuum"), "m/s")
    print("Planck constant:", value("Planck_constant"), unit("Planck_constant"))
```

### Optimization
```mojo
from scijo.optimize import root_scalar, minimize_scalar
from scijo.prelude import *

def f[
    dtype: DType
](x: Scalar[dtype]) -> Scalar[dtype]:
    return x * x - 2.0

def objective[
    dtype: DType
](x: Scalar[dtype]) -> Scalar[dtype]:
    return (x - 2.0) * (x - 2.0) + 1.0

def main() raises:
    # Root finding - `method` is a compile-time parameter, so it goes in the brackets
    var root = root_scalar[f64, method="bisect"](f[f64], bracket=(1.0, 2.0))
    print("Root:", root.root, "status:", root.info.status)

    # Minimization
    var result = minimize_scalar[f64, method="Brent"](
        objective[f64],
        bracket=(0.0, 4.0),
        atol=1e-8,
        maxiter=100,
    )
    print("Minimum at:", result.x)
```

### Multi-Dimensional Root Finding
```mojo
from scijo.optimize import root
from scijo.linalg import matmul
import numojo as nm

def f[dtype: DType](x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
    var A = nm.fromstring[dtype]("[[3, 1], [1, 2]]")
    var b = nm.fromstring[dtype]("[9, 8]")
    return matmul(A, x) - b

def main() raises:
    var x0 = nm.fromstring[nm.f64]("[0, 0]")
    var result = root[nm.f64](f[nm.f64], x0)
    print("Root:", result.x)
```

### Multi-Dimensional Minimization
```mojo
from scijo.optimize import BFGSOptions, NelderMeadOptions, minimize
import numojo as nm

def rosenbrock[
    dtype: DType
](x: nm.NDArray[dtype]) raises -> Scalar[dtype]:
    var a = 1.0 - x.item(0)
    var b = x.item(1) - x.item(0) * x.item(0)
    return a * a + 100.0 * b * b

def main() raises:
    var x0 = nm.fromstring[nm.f64]("[-1.2, 1.0]")
    var result = minimize[nm.f64](
        rosenbrock[nm.f64], x0, options=NelderMeadOptions(maxiter=2000)
    )
    print("Minimum at:", result.x)

    # Or a gradient-based method (gradient estimated via finite differences):
    var result_bfgs = minimize[nm.f64, method="BFGS"](
        rosenbrock[nm.f64], x0, options=BFGSOptions(gtol=1e-6, maxiter=500)
    )
    print("Minimum at:", result_bfgs.x)
```

### Curve Fitting
```mojo
from scijo.optimize import curve_fit
import numojo as nm

def line[
    dtype: DType
](xdata: nm.NDArray[dtype], params: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
    return params.item(0) * xdata + params.item(1)

def main() raises:
    var xdata = nm.fromstring[nm.f64]("[0, 1, 2, 3, 4]")
    var ydata = nm.fromstring[nm.f64]("[1, 3, 5, 7, 9]")
    var p0 = nm.fromstring[nm.f64]("[1, 1]")
    var result = curve_fit[nm.f64](line[nm.f64], xdata, ydata, p0)
    print("Fitted params:", result.x)  # ~= [2, 1]
```

### Linear Algebra
```mojo
from scijo.linalg import eigh, solve, lu, matmul
import numojo as nm

def main() raises:
    var A = nm.fromstring[nm.f64]("[[3, 1], [1, 2]]")
    var b = nm.fromstring[nm.f64]("[9, 8]")
    print("x:", solve(A, b))

    var PLU = lu(A)
    var P = PLU[0].copy()
    var L = PLU[1].copy()
    var U = PLU[2].copy()
    print("A == P @ L @ U:", matmul(P, matmul(L, U)))

    var w_v = eigh(A)
    print("eigenvalues:", w_v[0])
```

### Types and Automatic Differentiation
```mojo
from scijo.types import Numeric, deriv, variable

def f[T: Numeric](x: T) -> T:
    return x * x + T.constant(2.0) * x

def main() raises:
    print(f(Float64(3.0)))                    # f(3)  = 15.0 (direct SIMD conformance)
    print(f(variable(Float64(3.0))).deriv)    # f'(3) = 2*3 + 2 = 8.0
    print(deriv[f](Float64(3.0)))             # f'(3) = 8.0 via functional AD wrapper
```

### Special Functions
```mojo
from scijo.special import bessel_j0, bessel_j1, gamma
from scijo.types import Numeric, variable
from scijo.prelude import *

def j0_kernel[T: Numeric](x: T) -> T:
    return bessel_j0(x)

def main() raises:
    print("gamma(5.0):", gamma(Scalar[f64](5.0)))  # 24.0 == 4!

    # Call the same function on a `Dual` for an exact derivative, no
    # separate derivative formula needed:
    var result = j0_kernel(variable(Float64(3.0)))
    print("J0(3.0):", result.value)
    print("J0'(3.0):", result.deriv, " (expect -J1(3.0) =", -bessel_j1(Scalar[f64](3.0)), ")")
```

See the **[Manual»](docs/MANUAL.md)** for a full prose tour of every module, and
**[examples/»](examples/)** for runnable, longer versions of the snippets above
(run them all with `examples/run_all.sh`, after `pixi run --environment default package`).

## Roadmap

### Near Term
- An analytic-gradient overload for `scijo.optimize.minimize`'s BFGS/CG methods (finite differences only today)

### Future
- **Signal Processing**: Bandpass/bandstop filters, other filter families (Chebyshev, elliptic), `firwin`, windowing, spectral estimation, 2-D convolution
- **Sparse Matrices**: Efficient storage and operations

## Contributing

Contributions are most welcome! Feel free to add a functionality and open a PR!

Priority areas:
- Algorithm implementations (see Roadmap)
- Performance benchmarks and optimization
- Tests and documentation
- Bug reports and feature requests

## License

Distributed under the Apache 2.0 License with LLVM Exceptions. See [LICENSE](LICENSE) for more information.

## Acknowledgements

SciJo's API is directly inspired by [SciPy](https://scipy.org), and its test
suite validates numerical results against SciPy and NumPy throughout. Many
thanks to the SciPy and NumPy maintainers and communities for decades of
work on the algorithms, APIs, and documentation that SciJo draws on.

## Citation
Feel free to cite SciJo in your work, helps with visibility :)
```bibtex
@software{scijo,
  author = {Shivasankar K.A. and SciJo Contributors},
  title = {SciJo: High-Performance Scientific Computing in Mojo},
  url = {https://github.com/mojomath/SciJo},
  year = {2026}
}
```

---

⚠️ **Note**: This library is in early development and may introduce breaking changes between versions.
