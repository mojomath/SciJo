# SciJo User Manual

A working guide to the library: what the functions are, what they expect, and
why a few things are spelled the way they are.

This manual is written for someone who already knows SciPy and is meeting
Mojo's idioms for the first time. Most of SciJo can be guessed at from
`scipy.optimize`, `scipy.integrate` and friends - the module names, the
argument names and the algorithms are deliberately familiar. What is not
obvious from SciPy alone is how a callback is spelled in Mojo, which is a
recurring shape across every module here and is worth reading once, in
[Passing a function to SciJo](#passing-a-function-to-scijo), before the rest.

The per-symbol reference lives in the docstrings on every public function -
each one documents its `Parameters:`, `Args:`, `Returns:` and `Raises:` in
full. This manual is the prose half: the shape of the API and the gotchas,
not an enumeration of every signature.

- [SciJo User Manual](#scijo-user-manual)
  - [Getting started](#getting-started)
    - [Passing a function to SciJo](#passing-a-function-to-scijo)
  - [Differentiation (`scijo.differentiate`)](#differentiation-scijodifferentiate)
    - [`derivative`](#derivative)
    - [`jacobian` and `hessian`](#jacobian-and-hessian)
  - [Integration (`scijo.integrate`)](#integration-scijointegrate)
    - [`quad` - adaptive quadrature of a function](#quad--adaptive-quadrature-of-a-function)
    - [Fixed-sample rules for discrete data](#fixed-sample-rules-for-discrete-data)
    - [Cumulative integration](#cumulative-integration)
  - [Interpolation (`scijo.interpolate`)](#interpolation-scijointerpolate)
    - [`interp1d` and `LinearInterpolator`](#interp1d-and-linearinterpolator)
    - [`CubicSpline` and `Akima1DInterpolator`](#cubicspline-and-akima1dinterpolator)
    - [The functional `interp`](#the-functional-interp)
  - [FFT (`scijo.fft`)](#fft-scijofft)
    - [`fft` and `ifft`](#fft-and-ifft)
    - [`fftn`, `ifftn`, `fft2`, and `ifft2`](#fftn-ifftn-fft2-and-ifft2)
    - [`rfft` and `irfft`](#rfft-and-irfft)
    - [Frequency helpers](#frequency-helpers)
  - [Signal processing (`scijo.signal`)](#signal-processing-scijosignal)
  - [Constants (`scijo.constants`)](#constants-scijoconstants)
    - [Named constants vs. the CODATA table](#named-constants-vs-the-codata-table)
    - [Temperature and optics helpers](#temperature-and-optics-helpers)
  - [Linear Algebra (`scijo.linalg`)](#linear-algebra-scijolinalg)
    - [Decompositions](#decompositions)
    - [Eigenvalues and SVD](#eigenvalues-and-svd)
    - [Solving](#solving)
    - [Norms, determinant, trace](#norms-determinant-trace)
  - [Sparse Arrays & Linear Algebra (`scijo.sparse`)](#sparse-arrays--linear-algebra-scijosparse)
    - [Sparse formats and operators](#sparse-formats-and-operators)
    - [Direct, Krylov, and eigen/SVD solvers (`scijo.sparse.linalg`)](#direct-krylov-and-eigensvd-solvers-scijosparselinalg)
  - [Optimization (`scijo.optimize`)](#optimization-scijooptimize)
    - [`root_scalar` and the individual solvers](#root_scalar-and-the-individual-solvers)
    - [`minimize_scalar`](#minimize_scalar)
    - [`root` - multi-dimensional root finding](#root---multi-dimensional-root-finding)
    - [`minimize` - multi-dimensional minimization](#minimize---multi-dimensional-minimization)
  - [Types (`scijo.types`)](#types-scijotypes)
    - [`Numeric` and direct `SIMD` conformance](#numeric-and-direct-simd-conformance)
    - [Branchless GPU-safe helpers](#branchless-gpu-safe-helpers)
    - [`Complex`, `Dual`, and functional AD wrappers](#complex-dual-and-functional-ad-wrappers)
  - [Special Functions (`scijo.special`)](#special-functions-scijospecial)
    - [Gamma, beta, error, and normal functions](#gamma-beta-error-and-normal-functions)
    - [Incomplete gamma and beta functions](#incomplete-gamma-and-beta-functions)
    - [Combinatorics, information theory, and ML](#combinatorics-information-theory-and-ml)
    - [Bessel, spherical Bessel, and Struve functions](#bessel-spherical-bessel-and-struve-functions)
    - [Airy, Faddeeva, Dawson, and integral functions](#airy-faddeeva-dawson-and-integral-functions)
    - [Hypergeometric, Lambert W, zeta, Owen's T, and orthogonal polynomials](#hypergeometric-lambert-w-zeta-owens-t-and-orthogonal-polynomials)
  - [GPU Acceleration (`scijo.types` & `scijo.special`)](#gpu-acceleration-scijotypes--scijospecial)
  - [Errors](#errors)
  - [Appendix: NuMojo is the array backend](#appendix-numojo-is-the-array-backend)
  - [Appendix: what is not here yet](#appendix-what-is-not-here-yet)

---

## Getting started

SciJo is built on [NuMojo](https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo)
(`0.13.0` from [Mojo Forge](https://forge.mojolang.org)) and uses stable Mojo
`1.3.0` with MAX Core `26.8.0`. Use the committed lockfile to reproduce the
tested environment:

```bash
pixi install --locked
pixi run --environment default package     # mojo precompile scijo && cp scijo.mojoc tests/
```

A program compiles against the source tree, or the precompiled `.mojoc`,
with the package directory on the import path:

```bash
pixi run --environment default mojo run -I . my_program.mojo
```

One import gets you a module's public names:

```mojo
from scijo.differentiate import derivative
from scijo.integrate import quad, trapezoid
```

Everything that also needs a NuMojo array type or dtype alias - `NDArray`,
`f64`, `nm.linspace`, and so on - should additionally import the SciJo
prelude, which simply re-exports NuMojo's own prelude:

```mojo
from scijo.prelude import *    # f64, i32, NDArray, ... come from numojo.prelude
```

You can also use `import scijo as sj` for dtype aliases such as `sj.f64`.
The prelude additionally provides array types and the `nm` namespace.

A first program:

```mojo
from scijo.differentiate import derivative
from scijo.prelude import *

def f[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return x * x

def main() raises:
    var result = derivative[f64](f[f64], 1.0)
    print(result.df)      # 2.0
```

### Passing a function to SciJo

Pass a function as the first runtime argument. Keep the dtype and
algorithm selectors in brackets. Name the selector, for example
`quad[f64, method="qags"]`. Unsupported method strings cause a compile-time
error. Across differentiation, integration, and optimization, pass solver
settings such as tolerances, iteration limits, and quadrature order by
keyword. A concrete function can close over state using an explicit
capture list.

```mojo
from scijo.differentiate import derivative
from scijo.prelude import f64

def main() raises:
    var scale = Float64(2)
    def parabola(x: Float64) {scale} -> Float64:
        return scale * x * x

    var d = derivative[f64](parabola, 1.0, atol=1e-8)
    print(d.df)  # approximately 4
```

For a function generic over dtype, pass a specialization such as
`parabola[f64]`. Existing functions that accept a separate list of scalar
parameters can still use the `args` overload.

```mojo
def parabola[dtype: DType](
    x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
) -> Scalar[dtype]:
    return args.value()[0] * x * x

var d = derivative[f64](parabola[f64], 1.0, args=List[Float64](2.0))
```

Array callbacks can raise errors. Pass an analytic Jacobian or derivative
immediately after the objective, as in `root[f64](f[f64], jac[f64], x0)`.
The parallel Jacobian requires a thread-safe callback that returns a
one-dimensional vector of consistent length. If several columns fail,
the error reports the lowest failing zero-based index and underlying message.

---

## Differentiation (`scijo.differentiate`)

`scijo.differentiate` computes derivatives of scalar and vector-valued
functions using finite differences - there is no symbolic or automatic
differentiation here, only numerical approximation with adaptive step
control.

### `derivative`

`derivative` computes the first derivative of a scalar function at a point,
using central, forward, or backward finite differences, refining the step
size until two successive estimates agree within tolerance (or `maxiter`
is reached).

```mojo
from scijo.differentiate import derivative
from scijo.prelude import *

def f[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return x * x + 2.0 * x + 1.0

def main() raises:
    # Central differences (the default), order 8.
    var res = derivative[f64](f[f64], x0=1.0)
    print(res.df, res.success(), res.info.nit, res.info.nfev)
    if res.error:
        print("Change between estimates", res.error.value())

    # Forward differences, for a left boundary point.
    var res_fwd = derivative[f64, step_direction=1](f[f64], x0=0.0, order=4)

    # Backward differences, for a right boundary point.
    var res_bwd = derivative[f64, step_direction=-1](f[f64], x0=5.0, order=4)
```

`step_direction` is a compile-time keyword. Choose the direction according
to where the function can be evaluated. An unsupported direction fails
at compile time.

| Direction | `step_direction` | Supported orders | Default order |
|---|---|---|---|
| Central | 0 | 2, 4, 6, 8 | 8 |
| Forward | 1 | 1 through 6 | 6 |
| Backward | -1 | 1 through 6 | 6 |

`DerivativeResult[dtype]` holds the evaluation point in `x` and the last
completed estimate in `df`. Its optional `error` is the absolute change
between the last two completed estimates. It is unavailable until two
rounds finish. This change is a convergence indicator, not an error bound.

Check `result.success()` or compare `result.info.status` with a value from
`scijo.solver.SolverStatus`. The solver reports `converged` when the change
is strictly below `atol + rtol * abs(df)`. Setting both tolerances to zero
disables early convergence. If the budget runs out, `max_iterations`
retains the last estimate and any measured change. A non-finite evaluation
or an unrepresentable step stops refinement with `non_finite` or
`step_too_small`. If no round completed, `df` is NaN.

`info.nit` counts completed rounds. `info.nfev` includes every callback,
even in an interrupted round. Each full round uses `order + 1` calls.
`info.njev` is zero because the solver only calls the supplied function.

Invalid runtime arguments raise `ScijoError` before any callback.
Use a supported order, a finite `x0`, finite nonnegative tolerances,
a positive `maxiter`, a finite positive `initial_step` and a finite
`step_factor` greater than one. The default budget is 10 iterations.
The legacy keyword `max_iter` still works. Supplying both spellings raises
`ScijoError` before the first evaluation.

### `jacobian` and `hessian`

`jacobian` computes the Jacobian of a vector-valued function using central
differences, one column per input dimension, evaluated in parallel:

```mojo
import numojo as nm
from scijo.differentiate import jacobian
from scijo.prelude import *

def f[dtype: DType](x: NDArray[dtype]) raises -> NDArray[dtype]:
    return x * x

def main() raises:
    var x = nm.fromstring[f64]("[1.0, 2.0]")
    var J = jacobian[f64](f[f64], x)     # 2x2, diagonal ≈ [2.0, 4.0]
    print(J)
```

`jacobian` takes a single `step` argument (default `0.5`) rather than the
adaptive tolerance loop `derivative` uses - there is no Richardson
refinement here, so a step that is too large will show visibly in the
result on a curved function. `hessian` computes the full second-derivative
matrix of a scalar-valued function, using the standard central formula on
the diagonal and the mixed-partial four-point stencil off it:

```mojo
def g[dtype: DType](x: NDArray[dtype]) raises -> Scalar[dtype]:
    return x.item(0) * x.item(0) + x.item(1) * x.item(1)

var x = nm.fromstring[f64]("[1.0, 2.0]")
var H = hessian[f64](g[f64], x)          # ≈ [[2, 0], [0, 2]]
```

`hessian`'s default `step` is `1e-5`, much smaller than `jacobian`'s `0.5`
- a second-derivative stencil divides by `step * step`, so the truncation
error scales differently and the right step size is not the same one.

`hessian` also has an overload for vector-valued functions (`f: R^n -> R^m`):
when the callback returns an `NDArray` instead of a `Scalar`, `hessian`
applies the same stencil to every output component and stacks the `m`
resulting `(n, n)` matrices into a single `(m, n, n)` tensor, `H[k, i, j] =
∂²f_k/∂x_i∂x_j`:

```mojo
def h[dtype: DType](x: NDArray[dtype]) raises -> NDArray[dtype]:
    return x * x   # f_0 = x0^2, f_1 = x1^2

var x = nm.fromstring[f64]("[1.0, 2.0]")
var H = hessian[f64](h[f64], x)   # shape (2, 2, 2)
# H[0] ≈ [[2, 0], [0, 0]], H[1] ≈ [[0, 0], [0, 2]]
```

Both functions propagate callback errors. After all parallel workers finish,
`jacobian` reports the lowest failing column and the original error message.

---

## Integration (`scijo.integrate`)

`scijo.integrate` has two distinct kinds of routine: `quad`, which
integrates a *function* you supply (adaptive quadrature, like
`scipy.integrate.quad`), and the fixed-sample family - `trapezoid`,
`simpson`, `romb`, and their cumulative variants - which integrate
*discrete data* you already have, as `NDArray` samples (like
`scipy.integrate.trapezoid`).

### `quad` - adaptive quadrature of a function

```mojo
from scijo.integrate import quad, QAG_GK61
from scijo.prelude import *

def integrand[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return x * x

def main() raises:
    var result = quad[f64](integrand[f64], a=0.0, b=1.0)
    print(result.integral, result.abserr)        # ≈ 0.3333..., tiny

    # A higher-order Gauss-Kronrod rule under the adaptive "qag" method.
    var result_hi = quad[f64, method="qag", qag_rule=QAG_GK61](
        integrand[f64],
        a=0.0, b=1.0, atol=1e-10, rtol=1e-10
    )
```

`method` (a compile-time, keyword-only parameter defaulting to `"qng"`)
selects the algorithm, all built natively on the Gauss-Kronrod rules and
adaptive-subdivision priority queue in `scijo.integrate.utility`
(QUADPACK-style, no external backend):

| `method` | What it does |
| --- | --- |
| `"qng"` | Non-adaptive Gauss-Kronrod-Patterson cascade (21, then 43, then 87-point rules, stopping at the first that meets tolerance); the default. |
| `"qag"` | Adaptive Gauss–Kronrod. Split the subinterval with the largest estimated error until tolerance is met or `limit` subintervals are in use. |
| `"qags"` | The same adaptive subdivision with Wynn epsilon extrapolation for slow convergence. |

Both adaptive methods accept `qag_rule=`. Choose `QAG_GK15`, `QAG_GK21`
(the default), `QAG_GK31`, `QAG_GK41`, `QAG_GK51` or `QAG_GK61`. The suffix
gives the exact number of integrand calls per interval. With GK31,
the initial interval costs 31 calls and each bisection adds 62.
QNG evaluates its fixed rules separately, so the cumulative counts are
21, 64 and 151. A zero-width interval needs no evaluations. Reversing
the endpoints changes the sign of the integral and preserves the error estimate.

`IntegralResult` contains `integral`, `abserr`, `nfev` and `ier`.
Check `success()` and `message()` or inspect the status code.

| `ier` | Meaning |
|---|---|
| 0 | The estimated error meets the requested tolerance. |
| 1 | QAG or QAGS reached the subinterval limit. |
| 3 | The integrand or estimate became non-finite. |
| 7 | QNG exhausted its fixed rules. Try an adaptive method. |

Invalid methods, unknown rule keys and nondefault rule keys for QNG
fail at compile time. Provide finite bounds, finite nonnegative tolerances
and a positive `limit`. These checks run before the first callback.

### Initial value problems with `solve_ivp`

`solve_ivp` accepts both `method="RK45"` and `method="rk45"`.
RK45 counts every attempted step against `maxiter`, including rejected
steps. `nsteps` records those attempts and `nfev` counts calls to the
right-hand side. Without `t_eval`, the trajectory contains the initial
state and accepted steps. With `t_eval`, supply strictly ordered times
in the integration direction inside `t_span`.

On failure, `t` and the columns of `y` contain only the points reached.
If the first requested time was never reached, both contain zero samples.
Check `status` for success (0), step underflow (-1), an exhausted attempt
budget (-2) or a non-finite state or derivative (-3). Exceptions raised
by the callback propagate to the caller.

### Fixed-sample rules for discrete data

`trapezoid`, `simpson` and `romb` all take an already-sampled `NDArray` and
integrate it - either against a uniform spacing `dx`, or against an
explicit array of sample points `x` (only `trapezoid` and `simpson` have
the `x`-taking overload; `romb` requires uniform spacing):

```mojo
import numojo as nm
from scijo.integrate import trapezoid, simpson, romb
from scijo.prelude import *

def main() raises:
    var y = nm.linspace[f64](0.0, 10.0, 100) ** 2

    var area_trap = trapezoid(y, dx=0.1)
    var area_sim  = simpson(y, dx=0.1)

    # romb requires 2^k + 1 points for some integer k >= 1.
    var y_romb = nm.linspace[f64](0.0, 1.0, 9) ** 2     # 9 = 2^3 + 1
    var area_rom = romb(y_romb, dx=0.125)

    # Non-uniform spacing: pass x explicitly instead of dx.
    var x = nm.linspace[f64](0.0, 10.0, 100)
    var area_trap_x = trapezoid(y, x)
    var area_sim_x  = simpson(y, x)
```

All three currently require **1-D input** - every routine raises a
`ScijoError` (`ScijoErrorKind.shape`) if `y.ndim != 1`, there is no `axis` argument that does
anything yet despite the parameter existing in the signature for
SciPy-compatibility. `trapezoid` and `simpson` on an empty or single-point
array return `0.0` rather than raising (for `trapezoid`); `romb` raises if
`y.size` is not of the form `2^k + 1`, naming the size it received.

`simpson` on an **even-length** array (an odd number of intervals) applies
Simpson's rule to as many interior pairs as it can and falls back to a
trapezoidal estimate on the final leftover interval - this matches
`scipy.integrate.simpson`'s behaviour for even-length input, but it means
the accuracy on that last panel drops to `O(h^2)` from `O(h^4)`.

### Cumulative integration

`cumulative_trapezoid` and `cumulative_simpson` return the running integral
as an array rather than a single number, matching
`scipy.integrate.cumulative_trapezoid` / `cumulative_simpson`:

```mojo
import numojo as nm
from scijo.integrate import cumulative_trapezoid, cumulative_simpson
from scijo.prelude import *

def main() raises:
    var y = nm.fromstring[f64]("[1.0, 2.0, 3.0, 4.0]")

    var cum = cumulative_trapezoid(y, dx=1.0, initial=0.0)
    print(cum)     # [0.0, 1.5, 4.0, 7.5]

    # Without `initial`, the result is one element shorter than `y`.
    var cum_short = cumulative_trapezoid(y, dx=1.0)
    print(cum_short)  # [1.5, 4.0, 7.5]
```

**The output length depends on whether `initial` is given.** With
`initial=None` (the default) the result has `n - 1` elements - there is no
"integral up to the first point" to report. Passing `initial=0.0` (or any
other starting value) prepends it, so the result has the same length `n` as
the input and lines up index-for-index with `y`. Both cumulative routines
also accept an `x` array in place of `dx` for non-uniform spacing, the same
way `trapezoid` and `simpson` do.

---

## Interpolation (`scijo.interpolate`)

For 1-D data, choose linear, natural cubic spline, Akima or
shape-preserving PCHIP interpolation. A NaN query to `interp1d`
returns NaN regardless of the bounds and fill settings.

For N-D rectilinear grids, use `RegularGridInterpolator` for repeated
calls or `interpn` for a single batch. Both support `method="linear"`
and `method="nearest"`. Each coordinate axis must be finite and strictly
ascending or descending. Singleton axes are allowed.

A grid query containing a NaN coordinate raises `Error` by default.
With `bounds_error=False`, that point returns NaN even with a custom
fill value or `fill_value=None`. Other rows in the batch are evaluated
normally. For finite points outside the grid, `fill_value=None` enables
extrapolation.

### `interp1d` and `LinearInterpolator`

```mojo
import numojo as nm
from scijo.interpolate import interp1d
from scijo.prelude import *

def main() raises:
    var x = nm.fromstring[f64]("[0.0, 0.5, 1.0]")
    var y = nm.fromstring[f64]("[0.0, 0.25, 1.0]")

    var li = interp1d(x, y, bounds_error=False, fill_value=0.0)
    print(li(Scalar[f64](0.25)))                    # a single point
    print(li(nm.fromstring[f64]("[0.1, 0.5, 0.9]")))        # an array of points
```

`interp1d(x, y, ...)` is a convenience constructor for `LinearInterpolator`
- both take the same arguments and `interp1d` just forwards to
`LinearInterpolator[dtype](x, y, bounds_error, fill_value)`. Once built, the
object is callable on either a `Scalar[dtype]` or an `NDArray[dtype]`;
both sample arrays must be 1-D and have the same length. The coordinates
in `x` must be finite and strictly increasing.

**Out-of-bounds behaviour is controlled by `bounds_error` and
`fill_value`, and the two interact in a specific order:**

| `bounds_error` | `fill_value` | Behaviour outside `[x.min(), x.max()]` |
| --- | --- | --- |
| `True` (default) | (ignored) | Raises `Error` naming the point and the valid range. |
| `False` | a value | Returns that constant value. |
| `False` | `None` (default) | Clamps to the nearest boundary `y` value - **not** linear extrapolation. |

For linear extrapolation use `interp` with `fill_method="extrapolate"`.

### `CubicSpline` and `Akima1DInterpolator`

```mojo
import numojo as nm
from scijo.interpolate import CubicSpline, Akima1DInterpolator
from scijo.prelude import *

def main() raises:
    var x = nm.linspace[f64](0.0, 10.0, 11)
    var y = x * x

    var cs = CubicSpline(x, y)
    print(cs(nm.linspace[f64](0.5, 9.5, 5)))

    var ak = Akima1DInterpolator(x, y)
    print(ak(Scalar[f64](3.7)))
```

`CubicSpline` builds a natural cubic spline - second derivatives at both
endpoints are pinned to zero - matching `scipy.interpolate.CubicSpline`
with `bc_type="natural"`. It is the only boundary condition SciJo currently
supports: `CubicSpline[bc_type="not-a-knot"](...)` compiles (the parameter
exists for SciPy-compatibility) but raises at construction, since only
`"natural"` has an implementation. `Akima1DInterpolator` builds the
Akima piecewise-cubic interpolant, which resists the oscillation near
outliers that a global cubic spline can show; with fewer than 5 points it
falls back to `CubicSpline` internally rather than raising.

Both objects clamp to the boundary `y` value outside `[x.min(), x.max()]`
rather than raising or extrapolating - there is no `bounds_error` option on
these two types, unlike `LinearInterpolator`.

### The functional `interp`

`interp` is the one-shot equivalent of building an interpolator object and
calling it once, similar to `numpy.interp` but generalised to more than
linear:

```mojo
import numojo as nm
from scijo.interpolate import interp
from scijo.prelude import *

def main() raises:
    var x = nm.arange[f64](0.0, 1.0, 0.5)
    var y = x * x
    var xq = nm.fromstring[f64]("[0.1, 0.5, 0.9]")

    var yq = interp[f64, type="linear", fill_method="interpolate"](xq, x, y)
    var yq_extrap = interp[f64, type="linear", fill_method="extrapolate"](xq, x, y)
    var yq_cubic = interp[f64, type="cubic"](xq, x, y)
    var yq_akima = interp[f64, type="akima"](xq, x, y)
```

`type` and `fill_method` are both compile-time, keyword-only parameters.
**`fill_method="extrapolate"` is only implemented for `type="linear"`** -
combining it with `"cubic"` or `"akima"` raises `Error` at call time naming
the unsupported combination; those two methods only support
`fill_method="interpolate"` (boundary clamping). Reach for a
`LinearInterpolator` directly, rather than `interp`, when you need to
evaluate the same data repeatedly - building the interpolator once and
calling it many times avoids repeating the input validation on every call.

---

## FFT (`scijo.fft`)

SciJo uses the radix-2 FFT for power-of-two lengths and Bluestein’s
algorithm for other positive lengths. Each transform preserves the
requested length. The internal padding used by Bluestein’s algorithm
does not change the frequency grid.

Transformed axes must have positive length. An empty batch axis is
allowed. For an empty final spectrum axis, specify a positive output
length with `irfft(..., n=...)` or `irfftn(..., s=...)` to get zeros.
Inferring the length from an empty spectrum raises `Error`.

### `fft` and `ifft`

```mojo
import numojo as nm
from scijo.fft import fft, ifft
from scijo.prelude import *

def main() raises:
    var arr = nm.arange[cf64](CScalar[cf64](0), CScalar[cf64](8))

    var freq = fft(arr)      # forward transform
    var time = ifft(freq)    # inverse - recovers arr, up to floating-point error
```

`fft` and `ifft` both operate on `ComplexNDArray[cdtype]`, parameterised on
a `ComplexDType` (default `ComplexDType.float64`) rather than a plain
`DType` - a real-valued signal has to be lifted into a complex array with a
zero imaginary part before calling `fft` directly, which is what `rfft`
does for you. `ifft` applies the `1/N` normalization internally, so
`ifft(fft(x))` recovers `x` without any manual rescaling.

Use `fft` and `ifft` for 1-D arrays. For example, five complex samples
produce five frequency bins.

### `fftn`, `ifftn`, `fft2`, and `ifft2`

`fftn`/`ifftn` transform an N-dimensional `ComplexNDArray` over one or more
axes by applying the 1-D `fft`/`ifft` to every line along each axis in
turn, matching `scipy.fft.fftn`/`ifftn`. `fft2`/`ifft2` are convenience
wrappers that default to the last two axes, matching `scipy.fft.fft2`/`ifft2`:

```mojo
import numojo as nm
from scijo.fft import fftn, ifftn, fft2, ifft2
from scijo.prelude import *

def main() raises:
    var arr = nm.arange[cf64](CScalar[cf64](0), CScalar[cf64](16)).reshape(
        Shape(4, 4)
    )

    var freq = fftn(arr)              # transform over every axis (default)
    var freq2 = fft2(arr)             # same result, via the fft2 wrapper

    var axis_1: List[Int] = [1]
    var freq_rows = fftn(arr, axes=axis_1^)  # transform along axis 1 only

    var time = ifftn(freq)            # recovers arr, up to floating-point error
```

By default, `fftn` and `ifftn` transform every axis. Negative axes count
from the end. Each selected axis must have positive length. The inverse
normalizes by the product of the transformed axis lengths.

### `rfft` and `irfft`

`rfft` computes the FFT of a real-valued array and returns only the
non-redundant half of the spectrum - `N // 2 + 1` bins - since the rest is
the complex-conjugate mirror of what is returned, exactly like
`scipy.fft.rfft` / `numpy.fft.rfft`:

```mojo
import numojo as nm
from scijo.fft import rfft, irfft
from scijo.prelude import *

def main() raises:
    var x = nm.linspace[f64](0.0, 1.0, 6)
    var freqs = rfft(x)          # 4 bins
    var x_rec = irfft(freqs, 6)  # 6 samples
```

For `m` bins, `irfft` defaults to an output length of `2 * (m - 1)`.
Pass the original length explicitly for odd signals, including a single
sample. The requested length must be positive. The inverse discards
extra frequency bins and fills missing bins with zeros.

`rfftn` and `rfft2` compress only the last selected axis. For example,
`rfft2` maps a real array of shape `(3, 6)` to a complex array of shape
`(3, 4)`. Use `irfft2(freqs, s=6)` to recover the original shape.
The `s` argument of `irfftn` and `irfft2` specifies the length of that
last selected axis.

### Frequency helpers

```mojo
from scijo.fft import fftfreq, rfftfreq, fftshift, ifftshift, next_fast_len

var freqs = fftfreq(8, d=0.1)      # bin centres for an 8-point fft, spacing 0.1
var rfreqs = rfftfreq(8, d=0.1)    # bin centres for an 8-point rfft (non-negative only)
var shifted = fftshift(freqs)      # zero-frequency moved to the centre
var restored = ifftshift(shifted)  # equals freqs again

print(next_fast_len(100))          # 128 - smallest power of 2 >= 100
```

`next_fast_len(n)` returns the smallest power of two at least as large
as `n`. It raises an error for nonpositive inputs or if the result would
overflow `Int`. Both frequency helpers require positive `n`, nonzero sample
spacing and a floating-point dtype. Integer dtypes fail at compile time.
`fftshift` and `ifftshift` are inverse operations on 1-D arrays.

---

## Signal processing (`scijo.signal`)

Use `detrend(data)` to subtract a least-squares line from a nonempty
1-D floating-point array. A single finite sample gives a single zero
residual. Use `type="constant"` to subtract the mean instead.

With `find_peaks(x, distance=d)`, taller peaks take priority. Equal-height
peaks are considered from right to left. Two peaks exactly `d` samples
apart can both survive. Results remain in ascending index order.

The module also exports `convolve`, `correlate`, `fftconvolve`,
`find_peaks`, `butter`, `lfilter`, and `filtfilt`. See the
[signal examples](../examples/signal_examples.mojo) for sample calls.

---

## Constants (`scijo.constants`)

`scijo.constants` mirrors `scipy.constants`: a set of named module-level
constants for the ones you reach for constantly (`pi`, `c`, `h`, ...), plus
a CODATA 2022 lookup table reachable by string key for everything else.

### Named constants vs. the CODATA table

```mojo
from scijo.constants import pi, c, h, hbar, golden, N_A, k
from scijo.constants import value, unit, precision, find

def main() raises:
    print(pi)                                    # 3.141592653589793
    print(c)                                      # 299792458.0 (speed of light)

    # The same constants, and hundreds more, via the CODATA table:
    print(value("speed_of_light_in_vacuum"))      # 299792458.0
    print(unit("Planck_constant"))                # "J Hz^-1"
    print(precision("Planck_constant"))            # relative uncertainty

    var names = find("electron")                  # every key containing "electron"
```

The named constants (`pi`, `c`, `h`, `hbar`, `G`, `g`, `e`, `R`, `alpha`,
`N_A`, `k`, `sigma`, `Wien`, `Rydberg`, `golden`, and more) are `comptime`
aliases in `scijo.constants.constants` - plain compile-time values, cheap
to use, with both a short SciPy-style name (`h`) and a long descriptive one
(`Planck`) for most of them. `value`, `unit`, `precision`, `find`,
`get_constant_tuple` and `list_all_constants` instead go through
`physical_constants`, a `Dict[String, PhysicalConstant[f64]]` keyed by the
CODATA name (`"speed_of_light_in_vacuum"`, not `"c"`) - the two spellings
are not interchangeable, and a lookup by the short name in the table raises
`Error: Unknown physical constant`.

`precision(key)` returns `uncertainty / value`, matching
`scipy.constants.precision`; it returns `0.0` rather than dividing by zero
for the handful of constants (like `c` itself) that are exact by
definition and so carry zero uncertainty.

### Temperature and optics helpers

```mojo
from scijo.constants import convert_temperature, lambdanu, nulambda

def main() raises:
    var k_temp = convert_temperature["Celsius", "Kelvin"](0.0)       # 273.15
    var c_temp = convert_temperature["Fahrenheit", "Celsius"](32.0)  # 0.0

    var wavelength = lambdanu(5e14)     # c / frequency
    var frequency  = nulambda(500e-9)   # c / wavelength
```

`convert_temperature` accepts the compile-time scale names `"Celsius"`,
`"Fahrenheit"` and `"Kelvin"`. Matching valid scales return the input
unchanged. Unknown scales raise `Error` even when the names match.
`lambdanu` and `nulambda` both compute `c / x`. Negative inputs retain
their sign, signed zero gives infinity of the same sign, and NaN propagates.

---

## Linear Algebra (`scijo.linalg`)

`scijo.linalg` is a SciPy-style layer on top of NuMojo's linalg primitives
(`numojo.linalg`): decompositions, solvers, and norms, with the small API
differences (1-D right-hand sides, `(P, L, U)` from `lu`, string `ord` on
`norm`) that make it read like `scipy.linalg` rather than `numpy.linalg`.

### Decompositions

```mojo
from scijo.linalg import lu, qr, cholesky
import numojo as nm

def main() raises:
    var A = nm.fromstring[nm.f64]("[[4, 3], [6, 3]]")
    var PLU = lu(A)                 # A == P @ L @ U
    var P = PLU[0].copy()
    var L = PLU[1].copy()
    var U = PLU[2].copy()

    var Q_R = qr(A)                 # reduced (economy) QR, matches numpy's mode="reduced"
    var C = nm.fromstring[nm.f64]("[[4, 2], [2, 3]]")
    var L2 = cholesky(C)            # lower factor by default; cholesky(C, lower=False) for upper
```

`lu` differs from NuMojo's own `lu_decomposition`: NuMojo's version factors
the matrix as-is and can blow up on a matrix that needs pivoting (e.g. a
zero in a pivot position). `scijo.linalg.lu` pivots first via NuMojo's
`partial_pivoting`, then returns `(P, L, U)` so `A == P @ L @ U` holds
directly, matching `scipy.linalg.lu`. `qr` and `cholesky` are thin
wrappers with no behavior change, offered here so the whole module has one
import path.

### Eigenvalues and SVD

```mojo
from scijo.linalg import eigh, eigvalsh, svd, svdvals, matrix_rank, cond
import numojo as nm

def main() raises:
    var A = nm.fromstring[nm.f64]("[[2, 1], [1, 2]]")
    var w_v = eigh(A)           # (eigenvalues ascending, eigenvectors as columns)
    var w = eigvalsh(A)         # eigenvalues only

    var B = nm.fromstring[nm.f64]("[[1, 2], [3, 4], [5, 6]]")
    var usvt = svd(B)           # (U, s, Vt), s descending, A == U @ diag(s) @ Vt
    var s = svdvals(B)          # singular values only
    var rank = matrix_rank(B)
    var c = cond(B)             # 2-norm condition number: smax / smin
```

`eigh` and `eigvalsh` treat the input as real and symmetric. Only the
triangle selected by `lower` is read. Jacobi sweeps stop when the norm
of the entries above the diagonal is at most `tol` (default `1e-12`).
Use `eig` or `eigvals` for general real matrices.

`svd` and `svdvals` orthogonalize columns directly, transposing wide
matrices first. This avoids squaring the condition number by forming
`A.T @ A`. Here `tol` limits the absolute normalized dot product between
nonzero columns. It defaults to `1e-6` for Float32 and `1e-12` otherwise.

All four Jacobi routines require finite entries in the part of the matrix
they read, a finite positive `tol` and a positive `maxsweeps`. They check
convergence after the last allowed sweep and raise `Error` if it fails.

`matrix_rank`, `pinv`, `orth` and `null_space` require a finite,
nonnegative relative cutoff `rcond`. For an empty `(m, n)` matrix, rank
is zero, the pseudoinverse has shape `(n, m)`, the column basis has shape
`(m, 0)` and the null basis is the `n`-dimensional identity. `cond` raises
on an empty matrix and returns positive infinity when the smallest
singular value is zero. `toeplitz` requires nonempty one-dimensional
inputs.

### Solving

```mojo
from scijo.linalg import solve, solve_triangular, inv, pinv, lstsq
import numojo as nm

def main() raises:
    var A = nm.fromstring[nm.f64]("[[3, 1], [1, 2]]")
    var b = nm.fromstring[nm.f64]("[9, 8]")     # 1-D right-hand side works directly
    var x = solve(A, b)

    var Lower = nm.fromstring[nm.f64]("[[2, 0], [1, 3]]")
    var y = solve_triangular(Lower, b, lower=True)   # forward/back substitution, no LU pass

    var A_inv = inv(A)

    var Tall = nm.fromstring[nm.f64]("[[1, 1], [1, 2], [1, 3]]")
    var target = nm.fromstring[nm.f64]("[6, 0, 0]")
    var coeffs = lstsq(Tall, target)      # least-squares fit
    var Tall_pinv = pinv(Tall)            # Moore-Penrose pseudo-inverse, via SVD
```

`solve` and `solve_triangular` both accept a 1-D `b` (shape `(m,)`) and
return a 1-D result, even though the underlying NuMojo `solve` only takes a
matrix right-hand side - the 1-D case is reshaped to a column and flattened
back on the way out. `solve_triangular` also accepts `b` of shape
`(m, k)` for multiple right-hand sides. It rejects incompatible shapes
and zero diagonal entries before forward or backward substitution.

`pinv` is computed from the SVD as `V @ diag(1/s) @ U.T`, with singular
values at or below `rcond` times the largest treated as zero, so it
handles rank-deficient input correctly. `lstsq` still only supports
full-rank matrices, since it goes through NuMojo's own `lstsq`, which
does not yet handle a rank-deficient `A`.

### Norms, determinant, trace

```mojo
from scijo.linalg import norm, det, trace
import numojo as nm

def main() raises:
    var x = nm.fromstring[nm.f64]("[3, 4]")
    print(norm(x))              # 5.0, Euclidean (default)
    print(norm(x, ord="1"))     # 7.0, sum of absolute values
    print(norm(x, ord="inf"))   # 4.0, max absolute value

    var A = nm.fromstring[nm.f64]("[[1, -2], [-3, 4]]")
    print(norm(A))               # Frobenius norm (default for a matrix)
    print(norm(A, ord="1"))      # max absolute column sum
    print(norm(A, ord="inf"))    # max absolute row sum
    print(norm(A, ord="2"))      # induced 2-norm (largest singular value), via svdvals
    print(det(A))
    print(trace(A))              # returns a length-1 NDArray, not a bare scalar
```

`norm`'s `ord` is a runtime `String`, not a Python-style `None`/number/`inf`
value, because Mojo has no convenient sentinel for "unset or infinity" in
one parameter. The default (`ord=""`) picks the Euclidean norm for a 1-D
array and the Frobenius norm for a 2-D array. `trace` is re-exported from
NuMojo as-is and returns a length-1 `NDArray`, unlike `det`, which
returns a bare `Scalar`.

---

## Optimization (`scijo.optimize`)

`scijo.optimize` covers scalar root-finding, multi-dimensional
root-finding, scalar minimization, and multi-dimensional minimization.
Every solver follows the callback shape from
[Passing a function to SciJo](#passing-a-function-to-scijo).

### `root_scalar` and the individual solvers

```mojo
from scijo.optimize import root_scalar
from scijo.prelude import *

def f[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return x * x - 2.0

def fprime[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return 2.0 * x

def main() raises:
    var r_bisect = root_scalar[f64, method="bisect"](f[f64], bracket=(0.0, 2.0))
    var r_brent  = root_scalar[f64, method="brent"](f[f64], bracket=(0.0, 2.0))
    var r_secant = root_scalar[f64, method="secant"](f[f64], x0=1.0, x1=2.0)

    # Newton needs a derivative, so it is a different overload of root_scalar,
    # pass fprime as the second argument.
    var r_newton = root_scalar[f64, method="newton"](f[f64], fprime[f64], x0=1.0)

    print(r_bisect.root, r_bisect.success(), r_bisect.info.nfev)
```

`method` is a keyword-only compile-time parameter. Pass a bracket for
bisection and Brent, two initial guesses for secant, or a derivative
callback and one initial guess for Newton.

`bisect`, `brent`, `secant` and `newton` are also directly
importable and callable without going through `root_scalar` at all, if you
already know which method you want.

Scalar solvers return a `RootResult[dtype]` with the estimate in `root`,
the algorithm name in `method`, and a `SolverInfo` in `info`.
Check `result.success()` before using the estimate. For programmatic
decisions, import `SolverStatus` from `scijo.solver` and compare
`result.info.status` with one of its named values.

| Status | Meaning |
|---|---|
| `converged` | An exact root or the method's stopping criterion was reached. |
| `max_iterations` | The iteration budget ran out. |
| `zero_derivative` | Newton encountered a zero derivative away from a root. |
| `stalled` | Secant obtained equal function values and could not take a step. |
| `non_finite` | An evaluation or proposed iterate was not finite. |

`result.message()` describes the status. On failure, `root` is an estimate
without a convergence guarantee. The counters in `result.info` distinguish
completed iterations (`nit`), objective calls (`nfev`) and derivative calls
(`njev`). Initial evaluations count toward `nfev`. An exact initial Newton
root costs one objective call, zero derivative calls and zero iterations.
A failed derivative check counts toward `njev` but does not complete a step.

All four solvers require finite starting values, a positive iteration budget
and finite, nonnegative tolerances with at least one positive. A bracket
may be reversed. Unless an endpoint is a root, finite endpoint values
must have opposite signs. See [Errors](#errors) for validation failures.

### `minimize_scalar`

```mojo
from scijo.optimize import minimize_scalar
from scijo.prelude import *

def objective[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return (x - 2.0) * (x - 2.0) + 1.0

def main() raises:
    var result = minimize_scalar[f64, method="Brent"](
        objective[f64],
        bracket=(0.0, 4.0), atol=1e-8, maxiter=100
    )
    print(result)          # multi-line report via write_to
    print(result.x, result.fun, result.success)
```

### `root` - multi-dimensional root finding

```mojo
from scijo.optimize import root
from scijo.linalg import matmul
import numojo as nm

def f[dtype: DType](x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
    var A = nm.fromstring[dtype]("[[3, 1], [1, 2]]")
    var b = nm.fromstring[dtype]("[9, 8]")
    return matmul(A, x) - b            # root at the solution of Ax = b

def jac[dtype: DType](x: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
    return nm.fromstring[dtype]("[[3, 1], [1, 2]]")

def main() raises:
    var x0 = nm.fromstring[nm.f64]("[0, 0]")

    # Finite-difference Jacobian, re-estimated every iteration:
    var r1 = root[nm.f64](f[nm.f64], x0)

    # Analytic Jacobian - skips the finite-difference cost, and converges
    # in one Newton step here since the system is already linear:
    var r2 = root[nm.f64](f[nm.f64], jac[nm.f64], x0)

    # Broyden's method - never forms a Jacobian at all, finite-difference
    # or analytic; approximates the inverse Jacobian from successive steps:
    var r3 = root[nm.f64, method="broyden1"](f[nm.f64], x0)

    print(r1.x, r1.success, r1.nit)
```

`root` mirrors `scipy.optimize.root`'s frontend: `f` maps `R^n -> R^n` (as
many equations as unknowns), and the result is the vector where all of
them are simultaneously zero. Like `root_scalar`, `method` is a
compile-time, keyword-only parameter, accepting `"newton"` (the default)
or `"broyden1"`. Unlike `root_scalar`, there is a single unified entry
point `root` (no separately-callable `newton`/`broyden1` function at this
level - the scalar `newton` already has that name, and the multivariate
solvers are only reachable through `root`).

A numerical Newton Jacobian in `n` dimensions costs `1 + 2n` residual
calls, one at the base point and two per column. These count toward
`nfev`, in addition to the initial residual and trial evaluations.
`njev` counts Jacobians. Supplying `jac` replaces the numerical probes
with a single analytic Jacobian call that increments only `njev`.
The residual must match the length of `x0` and the Jacobian must have
shape `(n, n)`.

`method="broyden1"` (Broyden's "good" method) sidesteps the Jacobian
question entirely: it maintains a running `n x n` approximation of the
*inverse* Jacobian, starting at the identity and refined after every step
by a rank-1 correction built from that step and the resulting change in
`f` - so `f` is the only function ever evaluated, at the cost of usually
needing more iterations than Newton's method (with a good Jacobian) to
reach the same tolerance. It only takes the `root[dtype](f, x0)` /
`root[dtype](f, x0, args=...)` overloads - there is no analytic-derivative
variant to skip, so it never appears alongside `jac`.

Convergence uses two independent checks per iteration, mirroring
`root_scalar`'s `atol`/`rtol`: `||f(x)|| <= atol` (residual small enough)
and `||dx|| <= rtol * (||x|| + atol)` (Newton step no longer moving `x`
meaningfully), using `scijo.linalg.norm`'s default (Euclidean) norm for
both. `result.success` reflects only the first check, evaluated once more
after the loop exits - so a run that stops on `maxiter` with a genuinely
small residual is still reported as converged, and one that stalls on a
tiny step far from a root is correctly reported as not.

`root` returns `RootResultVector[dtype]`: `x` (the root vector), `fun`
(the residual `f(x)` there - near-zero at a true root, informative when
`success` is `False`), `nit`, `nfev`, `njev`, `success`, `message`, and `method` -
the vector-valued counterpart of `RootResult`, printable the same way via
`write_to`.

`method` (default `"Brent"`) accepts `"Brent"`, `"Golden"` or `"Bounded"`,
case-insensitively (`"brent"` and `"Brent"` both work). Brent and Golden
take a `bracket=(a, b)` **or** a `bounds=(a, b)` - either is accepted and
used the same way, since both methods bracket the minimum themselves -
while Bounded requires `bounds=` specifically and searches strictly within
`[a, b]`, never evaluating outside it. Omitting the argument the chosen
method needs raises `Error` naming it. The result is an
`OptimizeResult[dtype]` with `x`, `fun` (the value at `x`), `success`,
`message`, `nit` and `nfev`; printing it directly (`print(result)`) runs
its `write_to`, producing a multi-line report rather than the compact
`__str__` form.

### `minimize` - multi-dimensional minimization

```mojo
from scijo.optimize import BFGSOptions, NelderMeadOptions, minimize
import numojo as nm

def rosenbrock[dtype: DType](x: nm.NDArray[dtype]) raises -> Scalar[dtype]:
    var a = 1.0 - x.item(0)
    var b = x.item(1) - x.item(0) * x.item(0)
    return a * a + 100.0 * b * b       # minimum at (1, 1)

def main() raises:
    var x0 = nm.fromstring[nm.f64]("[-1.2, 1.0]")
    var result = minimize[nm.f64](
        rosenbrock[nm.f64], x0, options=NelderMeadOptions(maxiter=2000)
    )
    print(result)
    var bfgs = minimize[nm.f64, method="BFGS"](
        rosenbrock[nm.f64], x0, options=BFGSOptions(gtol=1e-6, maxiter=500)
    )
    print(bfgs)
```

`minimize` searches for a local minimum of a scalar function of a vector.
Choose `method` at compile time. Omit `options` to use the defaults, or
move settings such as `maxiter` into the matching options constructor.
Mojo rejects mismatched options and unsupported fields at compile time.
For example, `BFGSOptions(xatol=1e-6)` fails because BFGS uses `gtol`.

| Method | Options type | Accepted settings |
|---|---|---|
| `Nelder-Mead` (default) | `NelderMeadOptions` | `maxiter`, `xatol`, `fatol`, `initial_step` |
| `Powell` | `PowellOptions` | `maxiter`, `xatol`, `fatol` |
| `BFGS` | `BFGSOptions` | `maxiter`, `gtol`, `fd_step` |
| `CG` | `CGOptions` | `maxiter`, `gtol`, `fd_step` |
| `L-BFGS-B` | `LBFGSBOptions` | `maxiter`, `gtol`, `fd_step` |

All five methods default to 1,000 iterations. Lowercase spellings such as
`"bfgs"` and `"l-bfgs-b"` also work. The result uses the spelling in the
table. Pass `bounds` directly to `minimize` for Powell or L-BFGS-B.

Options store tolerances and step sizes as Float64. The solver converts
them to the input dtype before validation. For Float32, choose an
`fd_step` large enough to change the coordinates when added or subtracted.
For coordinates near 1, try `BFGSOptions(fd_step=1e-3, gtol=1e-4)`.

- `"Nelder-Mead"` (the default), the derivative-free simplex method. It
  never evaluates a gradient or Hessian, only `f` itself, which makes it
  the right default when `f` is not (easily) differentiable, at the cost
  of typically needing more function evaluations than a gradient-based
  method would for a smooth, well-scaled problem. The algorithm maintains
  a simplex of `n + 1` points (`n` = `len(x0)`), built by perturbing `x0`
  by `initial_step * x0[i]` along each coordinate (default
  `initial_step=0.05`; a small fixed step if `x0[i] == 0`), and repeatedly
  reflects, expands, or contracts it around the worst point, shrinking the
  whole simplex toward the best point when none of those help. Convergence
  is checked the way SciPy checks it: both the simplex's point-to-point
  spread (`xatol`, default `1e-4`) and its function-value spread (`fatol`,
  default `1e-4`) must fall below tolerance.
- `"BFGS"`, a quasi-Newton method that maintains a running approximation
  of the inverse Hessian (updated at every step via the BFGS secant
  formula) and a backtracking line search satisfying the Armijo
  sufficient-decrease condition. The gradient is estimated with central
  finite differences (`fd_step`, default matching SciPy's own
  `sqrt(machine epsilon)`); there is no overload accepting an analytic
  gradient yet. Converges once `||grad f(x)|| <= gtol` (default `1e-5`).
- `"CG"`, nonlinear conjugate gradient (Polak-Ribiere, with periodic
  restarts along steepest descent), using the same finite-difference
  gradient and line search as `"BFGS"` but O(n) memory per iteration
  instead of O(n^2), so it scales better to large `n` at the cost of
  usually needing more iterations to reach the same tolerance.
- `"Powell"` uses derivative-free line searches along a set of directions.
- `"L-BFGS-B"` uses limited-memory quasi-Newton updates and a projected
  gradient. Its finite-difference probes stay inside the supplied bounds.

Only Powell and L-BFGS-B accept `bounds=(lo, hi)`. Both endpoints must
be finite vectors matching `x0`, with `lo[i] <= hi[i]`. Equal endpoints
fix a coordinate. Other methods reject bounds before calling the objective.

`minimize` returns `OptimizeResultVector[dtype]`: `x` (the minimizer),
`fun` (the objective value there), `nit`, `nfev`, `success`, `message`, and
`method` - the vector-valued counterpart of `OptimizeResult`, printable the
same way via `write_to`.

### Nonlinear least squares

`least_squares` uses a numerical Jacobian and the same `nfev` and
`njev` convention as vector Newton. Rejected trial evaluations count
toward `nfev`. A stalled solve, a non-finite cost or an unusable linear
step returns an unsuccessful result with a diagnostic in `message`.
Inspect `success` before using the estimate. `curve_fit` returns the
same result type.

---

## Types (`scijo.types`)

`scijo.types` is the opt-in half of a pattern used throughout `scijo.special`
and available to any user kernel: every ordinary function takes and returns a
plain `Scalar`/`SIMD` value directly, with no wrapper type and no `scijo.types`
import required. A power user who wants an exact derivative, or who wants to
run the same code over a complex value, opts into this module instead of
hand-deriving a formula.

### `Numeric` and direct `SIMD` conformance

`Numeric` is a single trait capturing the arithmetic and elementary operations
a differentiable, branchless scalar kernel needs: `+`, `-`, `*`, `/`, `exp`,
`log`, `sqrt`, `sin`, `cos`, `abs`, `copysign`, `floor`, `ceil`, `trunc`,
`erf`, `erfc`, and the `one()` / `constant()` factories every conformer
provides. Use `T.constant(...)` to lift compile-time or runtime floating-point
constants into any `Numeric` type `T`.

Through Mojo's retroactive `__extension SIMD(Numeric)`, plain `Float64`,
`Float32`, and multi-lane `SIMD[dtype, width]` conform directly to `Numeric`
with zero wrapper overhead. A function written once, generically over
`T: Numeric`, works unchanged on a plain scalar, a SIMD vector, a `Complex`, or
a `Dual`:

```mojo
from scijo.types import Numeric, deriv, variable

def f[T: Numeric](x: T) -> T:
    return x * x + T.constant(2.0) * x

def main() raises:
    print(f(Float64(3.0)))                  # 15.0, plain Float64 (no wrapper)
    print(f(variable(Float64(3.0))).deriv)  # 8.0, exact derivative via Dual
    print(deriv[f](Float64(3.0)))           # 8.0, via functional AD wrapper
```

### Branchless GPU-safe helpers

To keep generic kernels SIMD-wide and GPU-safe (avoiding divergent scalar
branches and working uniformly across `SIMD` and `Dual`), `scijo.types`
provides five branchless selection helpers built on `Numeric`:

- **`mask_ge(a, b)`** — returns a `0`/`1` mask (`1` where `a >= b`, `0`
  otherwise), inspecting primal values only for `Dual`.
- **`select(mask, when_true, when_false)`** — blends two branches without
  control-flow divergence while propagating derivatives cleanly.
- **`nonzero_or(x, fallback)`** — substitutes `fallback` where `x == 0`,
  preventing `0/0` NaNs in inactive branches.
- **`max_of(a, b)`** / **`min_of(a, b)`** — branchless elementwise maximum
  and minimum.

### `Complex`, `Dual`, `Gradient`, `DoubleFloat`, and `Interval`

- **`Complex[dtype, width]`** — `re + im*i`, with the usual complex
  arithmetic and transcendentals (`log`/`sqrt` use the principal branch,
  the same convention as NumPy). Division, logarithm, and square root
  scale extreme finite inputs to avoid overflow and underflow in
  intermediate products. Signed imaginary zero selects the side of the
  negative real axis.
- **`Dual[Inner: Numeric]`** — forward-mode automatic differentiation:
  a `(value, derivative)` pair, both of type `Inner`. Arithmetic on a
  `Dual` applies the chain rule automatically (`(f*g)' = f'*g + f*g'`, and
  so on through `exp`/`log`/`sin`/`cos`/`erf`/`erfc`), so a kernel written
  once, generically over `Numeric`, gets an exact derivative for free by
  simply being called on a `Dual` instead of a plain `Float64` — no separate
  derivative formula to write or maintain. Nesting `Dual[Dual[Float64]]`
  tracks a second derivative with the same chain rule applied twice, and
  `Dual[Complex[f64]]` differentiates a complex-valued kernel the same way.
- **`Gradient[N, Inner: Numeric]`** — vector forward-mode AD storing
  `(value, derivs)` where `derivs` is a stack-allocated `Array[Inner, N]`,
  computing `f(x)` and all `N` partial derivatives in a single pass. Use
  `seed_gradient(x)`, `grad[N, f](x)`, or `value_and_grad[N, f](x)`.
- **`DoubleFloat[dtype, width]`** (`DoubleDouble`) — extended-precision
  `(hi, lo)` pair arithmetic (~106-bit significand for `Float64`, ~48-bit
  for `Float32`) with full `Numeric` conformance, branchless and GPU-safe.
- **`Interval[dtype, width]`** — closed interval `[lo, hi]` arithmetic with
  portable branchless outward ULP widening, monotonicity-aware
  transcendentals, and GPU safety (`point`, `midpoint`, `diameter`, `radius`,
  `contains`, `hull`).
- **`variable(x)`** / **`variable2(x)`** — generic over `T: Numeric`, build a
  `Dual[T]` or nested `Dual[Dual[T]]` seeded at `x` (derivative `T.one()`),
  without having to name the nested generic type by hand.
- **Functional AD wrappers** — generic over `T: Numeric`, for concise
  call-site differentiation of any `def[U: Numeric](x: U) -> U` kernel without
  constructing `Dual` values by hand:
  - `deriv[f](x)` — returns `f'(x)`.
  - `value_and_deriv[f](x)` — returns `(f(x), f'(x))`.
  - `deriv2[f](x)` — returns `f''(x)`.
  - `value_deriv_deriv2[f](x)` — returns `(f(x), f'(x), f''(x))`.

---

## Special Functions (`scijo.special`)

Every scalar function in `scijo.special` is written once, generically over
`scijo.types.Numeric`, using branchless `mask_ge`/`select`/`nonzero_or`
arithmetic with zero heap allocations. Because `SIMD` conforms directly to
`Numeric`, calling any function on a plain `Float64`, `Float32`, or multi-lane
`SIMD` runs directly without a wrapper, and calling the exact same function on
a `Dual` yields exact derivatives automatically — with no separate hand-written
derivative table anywhere in the module. All 98 functions are SIMD-wide,
GPU-safe (verified live on Apple Silicon Metal for `Float32` and
`Dual[Float32]`), and validated against 50-digit `mpmath`:

```mojo
from scijo.special import bessel_j0, bessel_j1
from scijo.types import Numeric, variable

def j0_kernel[T: Numeric](x: T) -> T:
    return bessel_j0(x)

def main() raises:
    var result = j0_kernel(variable(Float64(3.0)))
    print(result.value)   # J0(3.0)
    print(result.deriv)   # J0'(3.0) == -J1(3.0), exact
```

### Gamma, beta, error, and normal functions

- **`gamma(x)`** / **`lngamma(x)`** / **`gammasgn(x)`** — `Gamma(x)`,
  `ln(|Gamma(x)|)`, and `sign(Gamma(x))`, via the Lanczos approximation for
  `x >= 0.5` and the reflection formula `Gamma(x)*Gamma(1-x) = pi/sin(pi*x)`
  for `x < 0.5`. At signed zero, `gamma` returns infinity with the same sign;
  at negative integers it returns NaN. `lngamma` returns positive infinity at
  both kinds of pole.
- **`digamma(x)`** / **`polygamma(m, x)`** — `d/dx[ln(Gamma(x))]` (shifted to
  `x >= 10` with `B10`/`B12` Bernoulli terms for `~8e-15` float64 accuracy)
  and its order-`m` derivative. Order zero delegates to `digamma`; negative
  orders, and nonpositive inputs at positive orders, return NaN.
- **`beta(a, b)`** / **`lnbeta(a, b)`** — `Gamma(a)*Gamma(b)/Gamma(a+b)` and
  its log, built on `lngamma` so it stays accurate where `Gamma` itself would
  overflow. Domain: `a > 0`, `b > 0`.
- **`erf(x)`** / **`erfc(x)`** / **`erfinv(y)`** / **`erfcinv(y)`** — the
  error function, its complement (computed directly for accuracy at large `x`),
  and their inverses.
- **`ndtr(x)`** / **`log_ndtr(x)`** / **`ndtri(p)`** — the standard normal
  CDF, its log (tail-accurate for large negative `x`), and its inverse
  (probit / quantile function).

### Incomplete gamma and beta functions

The continued fractions use separate tolerances and denominator floors
for Float32 and Float64. Dual inputs use the precision of the primal value.

- **`gamma_inc(a, x)`** / **`gamma_incc(a, x)`** — the regularized lower
  `P(a, x)` and upper `Q(a, x) = 1 - P(a, x)` incomplete gamma functions
  (`a > 0`, `x >= 0`), plus their inverses **`gammaincinv(a, y)`** and
  **`gammainccinv(a, y)`**.
- **`beta_inc(a, b, x)`** / **`betaincc(a, b, x)`** — the regularized
  incomplete beta function `I_x(a, b)` and its complement `1 - I_x(a, b)`
  (`a > 0`, `b > 0`, `0 <= x <= 1`), plus the inverse
  **`betaincinv(a, b, y)`**.

These are the functions behind the CDFs and quantiles of the gamma,
chi-squared, F, and beta distributions.

### Combinatorics, information theory, and ML

- **Combinatorics**: `factorial(n)` (and continuous gamma extension),
  `comb(n, k)` (binomial coefficients), `perm(n, k)` (permutations), and
  `poch(z, m)` (Pochhammer rising factorial `(z)_m`).
- **Information theory**: `xlogy(x, y)`, `xlog1py(x, y)`, `entr(x)`,
  `rel_entr(x, y)`, and `kl_div(x, y)`, all handling `x = 0` cleanly without
  `0 * (-inf)` NaNs.
- **ML activations & reductions**: `expit(x)` (logistic sigmoid), `logit(p)`
  (log-odds inverse), `log_expit(x)` (overflow-safe `log(expit(x))`), and
  `logsumexp` (numerically stable log-sum-exp).

### Bessel, spherical Bessel, and Struve functions

- **Order-0/1 and exponentially scaled**: `bessel_j0`, `bessel_j1`,
  `bessel_y0`, `bessel_y1`, `bessel_i0`, `bessel_i1`, `bessel_k0`,
  `bessel_k1`, plus exponentially scaled modified Bessel functions
  `bessel_i0e`, `bessel_i1e`, `bessel_k0e`, `bessel_k1e`.
- **Integer-order**: `bessel_jn`, `bessel_yn`, `bessel_in`, `bessel_kn`
  (negative integer orders return NaN).
- **Real-order**: `bessel_jv`, `bessel_yv`, `bessel_iv`, `bessel_ive`,
  `bessel_kv`, `bessel_kve`.
- **Spherical Bessel**: `spherical_jn`, `spherical_yn`.
- **Struve**: `struve(v, x)` (Struve `H_v(x)`) and `modstruve(v, x)`
  (modified Struve `L_v(x)`).

### Airy, Faddeeva, Dawson, and integral functions

- **Airy, Faddeeva & Dawson**: `airy_ai`, `airy_bi`, `wofz` (Faddeeva
  function), and `dawsn` (Dawson's integral).
- **Exponential, trigonometric & Fresnel integrals**: `exp1` (`E_1(x)`),
  `expi` (`Ei(x)`), `expn` (`E_n(x)`), `sici` (`(Si(x), Ci(x))`), `shichi`
  (`(Shi(x), Chi(x))`), and `fresnel` (`(S(x), C(x))`).
- **Elliptic integrals**: Carlson symmetric forms (`elliprf`, `elliprd`,
  `elliprc`, `elliprj`) and Legendre complete/incomplete forms (`ellipk`,
  `ellipkm1`, `ellipe`, `ellipkinc`, `ellipeinc`).

### Hypergeometric, Lambert W, zeta, Owen's T, and orthogonal polynomials

- **Hypergeometric**: `hyp1f1(a, b, x)` (confluent hypergeometric `_1F_1`)
  and `hyp2f1(a, b, c, x)` (Gauss hypergeometric `_2F_1`).
- **Lambert W, zeta & Owen's T**: `lambertw` (principal and `-1` branches),
  `zeta(x, q)` (Hurwitz/Riemann zeta), `zetac(x)` (`zeta(x) - 1`), and
  `owens_t(h, a)` (Owen's T function).
- **Orthogonal polynomials**: `legendre` (negative degrees return NaN),
  `eval_chebyt`, `eval_chebyu`, `eval_hermite`, `eval_hermitenorm`,
  `eval_laguerre`, `eval_genlaguerre`, `eval_jacobi`, and `eval_gegenbauer`.

---

## Sparse Arrays & Linear Algebra (`scijo.sparse`)

`scijo.sparse` and `scijo.sparse.linalg` run on **CPU** via NuMojo arrays and
mirror `scipy.sparse` and `scipy.sparse.linalg`.

### Sparse formats and operators

- **Storage formats**: `COOArray` (triplet assembly, duplicate summation on
  conversion), `CSRArray` (row-major arithmetic, `A @ x`, Gustavson `A @ B`),
  and `CSCArray` (column-major).
- **Constructors**: `eye`, `identity`, `diags`, `block_diag`.
- **Composable `LinearOperator`s**: `MatrixLinearOperator` (or
  `aslinearoperator`), `DiagonalLinearOperator`, `IdentityLinearOperator`,
  `FunctionLinearOperator` (matrix-free `matvec` / `rmatvec`), and lazy
  compositions (`adjoint_operator`, `scaled_operator`, `sum_operator`,
  `product_operator`).

### Direct, Krylov, and eigen/SVD solvers (`scijo.sparse.linalg`)

- **Direct**: `splu` (Gilbert-Peierls sparse LU with threshold partial pivoting)
  and `spsolve(A, b)`.
- **Iterative**: `cg`, `minres`, `bicgstab`, `gmres` (all accept any
  `LinearOperator` and an optional preconditioner `M`), and `lsqr` for
  rectangular/damped least squares.
- **Eigenvalues & SVD**: `eigsh` (thick-restart Lanczos for symmetric operators;
  `which` in `"LM"`, `"SM"`, `"LA"`, `"SA"`, `"BE"`) and `svds` (thick-restart
  Golub-Kahan-Lanczos; `which` in `"LM"`, `"SM"`).

See [Tutorial 2](tutorials/02_sparse_and_large_scale.md) and
[`examples/tutorial_02_sparse.mojo`](../examples/tutorial_02_sparse.mojo).

---

## GPU Acceleration (`scijo.types` & `scijo.special`)

GPU execution currently covers **`scijo.types`** (`SIMD`, `Complex`, `Dual`,
`Gradient`, `DoubleFloat`, `Interval`) and all **98 branchless scalar
functions in `scijo.special`** (verified on Apple Silicon Metal). Array-level
modules (`linalg`, `sparse`, `integrate`, `optimize`, `fft`, `signal`,
`interpolate`) currently run on CPU via NuMojo arrays.

Because `scijo.special` functions use only `Numeric` operations and branchless
selection (`select`, `mask_ge`) with zero heap allocations and zero `Float64`
runtime ops when instantiated at `Float32`, any `[T: Numeric]` kernel can be
launched on GPU threads via `max.gpu.host.DeviceContext` and
`enqueue_function`—including `Dual[SIMD[DType.float32, 1]]` for exact
on-device forward-mode derivatives. Guard GPU launches with
`comptime if not has_accelerator():` for CPU portability.

See [Tutorial 4](tutorials/04_gpu_acceleration.md),
[`examples/tutorial_04_gpu.mojo`](../examples/tutorial_04_gpu.mojo), and
[`tests/test_gpu_special.mojo`](../tests/test_gpu_special.mojo).

---

## Errors

SciJo uses a unified enum-based error system in `scijo.errors` (re-exported
from `scijo`), mirroring NuMojo's `numojo.core.typed_error` design:

- `ScijoErrorKind`: `invalid_argument`, `shape`, `domain`, `numerical`,
  `convergence`, `singular`, and `index`.
- `ScijoError`: carries `kind: ScijoErrorKind`, `message: String`, and
  `location: Optional[String]`, with static constructors
  (`ScijoError.invalid_argument(...)`, `ScijoError.shape(...)`,
  `ScijoError.domain(...)`, `ScijoError.numerical(...)`,
  `ScijoError.convergence(...)`, `ScijoError.singular(...)`,
  `ScijoError.index(...)`).

Scalar root solvers and `derivative` declare `raises ScijoError`. Unsupported
methods and a Newton call without a derivative fail at compile time.
Invalid runtime inputs raise before the first objective call, except that
a sign check needs both endpoint evaluations. Inspect `e.kind`, `e.message`,
and `e.location` directly at the call site.

```mojo
from scijo.errors import ScijoError, ScijoErrorKind
from scijo.optimize import bisect

def main() raises:
    def f(x: Float64) -> Float64:
        return x * x - 2

    try:
        _ = bisect[DType.float64](f, (0.0, 2.0), maxiter=0)
    except e:
        if e.kind == ScijoErrorKind.invalid_argument:
            print(e.message, e.location.or_else(""))
```

Use `from scijo.errors import ScijoError` to preserve the typed error in a
wrapper's `raises ScijoError` declaration. Functions that also propagate
NuMojo or user callback errors use a generic `raises` declaration and still
raise `ScijoError` formatted as `<Kind>: <message> [at <location>]`.
A valid solve that stalls or exhausts its budget returns a result instead.

---

## Appendix: NuMojo is the array backend

SciJo does not define its own array type. Every `NDArray[dtype]`,
`ComplexNDArray[cdtype]`, `Shape`, and every array-construction routine
(`nm.linspace`, `nm.arange`, `nm.array`, `nm.zeros`, ...) that appears in
this manual and in SciJo's source comes directly from
[NuMojo](https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo).
SciJo's `scijo.prelude` module is nothing more than `from numojo.prelude
import *`, re-exported under SciJo's own name for convenience - there is
no SciJo-specific array API layered on top, and NuMojo's own documentation
is the reference for everything array-shaped: indexing, slicing, dtypes,
complex arrays, and array construction.

What SciJo adds on top is the numerical routines themselves - the finite
differences, the quadrature, the interpolants, the FFT, the solvers - all
written to take and return NuMojo's own types.

---

## Appendix: what is not here yet

The [README](../README.md) tracks the roadmap. Current limitations include

- Analytic gradients for the BFGS and CG minimizers.
- Higher-order Jacobians.
- Rank-deficient least squares with `lstsq`.
- Complex-valued special functions (beyond `wofz`).
