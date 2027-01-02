# Tutorial 3: Generic Numeric Programming and Automatic Differentiation

**Runnable example:** [examples/tutorial_03_numeric_ad.mojo](../../examples/tutorial_03_numeric_ad.mojo)
**Previous:** [Tutorial 2: Sparse Arrays and Large-Scale Linear Algebra](02_sparse_and_large_scale.md)

In SciJo, scalar math is decoupled from concrete number representations through the `scijo.types.Numeric` trait. Write a mathematical kernel **once** against `[T: Numeric]`—including any of the 98 functions in `scijo.special`—and run it unchanged across SIMD vectors, complex numbers, forward-mode AD (`Dual` and `Gradient`), ~106-bit `DoubleFloat`, and rigorous `Interval` enclosures.

---

## Why This Layer Exists

Normally, evaluating a special-function expression, computing its exact 1st/2nd derivatives or gradients, checking sensitivity in extended precision, and bounding rounding error require four separate implementations or external libraries. In SciJo, all of those behaviors emerge from **one generic kernel** because `Numeric` types carry their own algebra:

| Type | What It Computes from the Same `[T: Numeric]` Kernel |
| --- | --- |
| `Float64` / `SIMD[DType.float64, W]` | Hardware scalar and SIMD vector evaluation |
| `Complex[dtype, W]` | Complex-plane evaluation |
| `Dual[T]` | Exact value and 1st derivative (or 2nd derivative when nested via `variable2` / `deriv2`) |
| `Gradient[N, T]` | Exact value and all $N$ partial derivatives in a single forward pass |
| `DoubleFloat[dtype, W]` | `(hi, lo)` pair arithmetic (~106-bit significand for `Float64`) |
| `Interval[dtype, W]` | Closed `[lo, hi]` bounds with outward ULP widening |

---

## The Single Kernel

```mojo
def physics_kernel[T: Numeric](x: T) -> T:
    return bessel_j0(x) + T.constant(0.5) * erf(x) * T.exp(-T.constant(0.2) * x)
```

Notice there are no `Float64` casts or `if` branches: literals use `T.constant(...)` and elementary math uses `T.*` or `scijo.special.*`.

## Running the Kernel Across All 6 Type Families

1. **Scalar & SIMD**: `physics_kernel(Float64(1.5))` and `physics_kernel(SIMD[DType.float64, 4](...))`
2. **Complex**: `physics_kernel(Complex[DType.float64, 1](1.5, 0.25))`
3. **1st & 2nd Derivatives (`Dual`)**:
   - `variable(1.5)` seeds a `Dual[Float64]` -> `.value` and `.deriv`.
   - `variable2(1.5)` seeds a nested `Dual[Dual[Float64]]` -> `.value.value`, `.deriv.value`, and `.deriv.deriv`.
   - Or use the functional helpers `deriv[physics_kernel](1.5)` and `deriv2[physics_kernel](1.5)`.
4. **Multi-Variable Gradients (`Gradient`)**:
   - `value_and_grad[2, multi_var_kernel](pt)` and `grad[2, multi_var_kernel](pt)` compute all partial derivatives in one pass.
5. **Extended Precision (`DoubleFloat`)**:
   - `physics_kernel(DoubleFloat[DType.float64, 1].constant(1.5))` returns `(hi, lo)`.
6. **Rigorous Enclosures (`Interval`)**:
   - `physics_kernel(Interval[DType.float64, 1](lo, hi))` returns guaranteed `[lo, hi]` bounds.

---

## Running the Example

```bash
pixi run --environment default package
pixi run --environment default mojo run -I . -I tests/ examples/tutorial_03_numeric_ad.mojo
```

**Next:** [Tutorial 4: GPU Acceleration](04_gpu_acceleration.md)
