# Tutorial 4: GPU Acceleration with `scijo.types` and `scijo.special`

**Runnable example:** [examples/tutorial_04_gpu.mojo](../../examples/tutorial_04_gpu.mojo)
**Previous:** [Tutorial 3: Generic Numeric Programming and Automatic Differentiation](03_generic_numeric_and_autodiff.md)

Every type in `scijo.types` (`SIMD`, `Complex`, `Dual`, `Gradient`, `DoubleFloat`, `Interval`) and all **98 branchless scalar functions in `scijo.special`** are GPU-safe and can run directly inside MAX GPU kernels (verified on Apple Silicon Metal).

> **Scope of GPU support:** GPU execution currently covers `scijo.types` and the 98 scalar functions in `scijo.special`. Array-level modules (`linalg`, `sparse`, `integrate`, `optimize`, `fft`, `signal`, `interpolate`) currently run on CPU via NuMojo arrays.

---

## Why This Layer Exists

Because `scijo.special` functions are written purely against `Numeric` using branchless selection (`select`, `mask_ge`) and compile-time dispatch—with zero heap allocations and zero `Float64` runtime ops when instantiated at `Float32`—they compile directly into GPU device code. Even better, `Dual[SIMD[DType.float32, 1]]` also compiles on-device, so you can compute **exact forward-mode derivatives inside GPU threads** without writing a separate adjoint kernel.

---

## 1. Launching the Same `[T: Numeric]` Kernel on GPU

In `examples/tutorial_04_gpu.mojo`, we take the exact same `physics_kernel[T: Numeric]` from Tutorial 3 and bind it to two GPU kernels using `max.gpu.host.DeviceContext` and `TileTensor`:

1. **`gpu_eval_f32[physics_kernel]`**: Evaluates `physics_kernel(x)` in `Float32` across GPU threads.
2. **`gpu_eval_dual_f32[physics_kernel]`**: Seeds `Dual[SIMD[DType.float32, 1]](x, 1.0)` inside each GPU thread and writes both `res.value` and `res.deriv` to device buffers.

```mojo
comptime f32_k = gpu_eval_f32[physics_kernel]
comptime dual_k = gpu_eval_dual_f32[physics_kernel]

ctx.enqueue_function[f32_k](
    in_t.as_imm(), out_t, Int32(N),
    grid_dim=ceildiv(N, BLOCK), block_dim=BLOCK,
)
ctx.enqueue_function[dual_k](
    in_t.as_imm(), val_t, der_t, Int32(N),
    grid_dim=ceildiv(N, BLOCK), block_dim=BLOCK,
)
ctx.synchronize()
```

## 2. Portable CPU Fallback Guard

To keep scripts runnable on CPU-only machines (such as CI runners without a GPU), guard the `DeviceContext` launch with `comptime if not has_accelerator():`:

```mojo
comptime if not has_accelerator():
    print("No GPU accelerator detected; skipping GPU launch.")
    return
```

---

## Running the Example

```bash
pixi run --environment default package
pixi run --environment default mojo run -I . -I tests/ examples/tutorial_04_gpu.mojo
```
