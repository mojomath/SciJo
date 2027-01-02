"""
Tutorial 4: GPU Acceleration with `scijo.types` and `scijo.special`.

Takes the SAME `[T: Numeric]` kernel and launches it across GPU threads using
`max.gpu.host.DeviceContext` and `enqueue_function`:
  1. Evaluates the kernel in `Float32` on GPU and compares against CPU.
  2. Evaluates exact forward-mode derivatives (`Dual[SIMD[DType.float32, 1]]`)
     directly on GPU threads and verifies against CPU `Dual`.

Guards GPU execution with `comptime if not has_accelerator():` so this
example also exits cleanly on CPU-only machines.

```bash
mojo run -I . -I tests/ examples/tutorial_04_gpu.mojo
```
"""

from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.math import abs, ceildiv
from std.sys import has_accelerator

from scijo.special import bessel_j0, erf
from scijo.types import Dual, Numeric

comptime N = 32
comptime BLOCK = 32
comptime layout_1d = row_major[N]()


def physics_kernel[T: Numeric](x: T) -> T:
    """The exact same `Numeric`-generic kernel from Tutorial 3."""
    return bessel_j0(x) + T.constant(0.5) * erf(x) * T.exp(-T.constant(0.2) * x)


def gpu_eval_f32[
    func: def[T: Numeric](T) thin -> T
](
    inp: ImmTileTensor[
        DType.float32, type_of(layout_1d), ImmUnsafeUntrackedOrigin
    ],
    output: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    size: Int32,
):
    comptime assert inp.flat_rank == 1 and output.flat_rank == 1
    var tid = global_idx.x
    if tid < Int(size):
        var x = rebind[SIMD[DType.float32, 1]](inp[tid])
        output[tid] = rebind[output.ElementType](func(x))


def gpu_eval_dual_f32[
    func: def[T: Numeric](T) thin -> T
](
    inp: ImmTileTensor[
        DType.float32, type_of(layout_1d), ImmUnsafeUntrackedOrigin
    ],
    out_val: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    out_der: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    size: Int32,
):
    comptime assert (
        inp.flat_rank == 1 and out_val.flat_rank == 1 and out_der.flat_rank == 1
    )
    var tid = global_idx.x
    if tid < Int(size):
        var x = rebind[SIMD[DType.float32, 1]](inp[tid])
        var d = Dual[SIMD[DType.float32, 1]](x, SIMD[DType.float32, 1](1.0))
        var res = func(d)
        out_val[tid] = rebind[out_val.ElementType](res.value)
        out_der[tid] = rebind[out_der.ElementType](res.deriv)


def main() raises:
    comptime if not has_accelerator():
        print("No GPU accelerator detected; skipping GPU launch.")
        var cpu_d = physics_kernel(
            Dual[SIMD[DType.float32, 1]](Float32(1.5), Float32(1.0))
        )
        print("CPU fallback f(1.5) =", cpu_d.value, " f'(1.5) =", cpu_d.deriv)
        return

    var ctx = DeviceContext()
    var host_in = ctx.enqueue_create_host_buffer[DType.float32](N)
    for i in range(N):
        host_in[i] = Float32(0.2) + Float32(i) * Float32(0.2)

    var dev_in = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_out = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_val = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_der = ctx.enqueue_create_buffer[DType.float32](N)

    ctx.enqueue_copy(dst_buf=dev_in, src_buf=host_in)

    var in_t = TileTensor(dev_in, layout_1d)
    var out_t = TileTensor(dev_out, layout_1d)
    var val_t = TileTensor(dev_val, layout_1d)
    var der_t = TileTensor(dev_der, layout_1d)

    comptime f32_k = gpu_eval_f32[physics_kernel]
    comptime dual_k = gpu_eval_dual_f32[physics_kernel]

    ctx.enqueue_function[f32_k](
        in_t.as_imm(),
        out_t,
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.enqueue_function[dual_k](
        in_t.as_imm(),
        val_t,
        der_t,
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.synchronize()

    var max_err_f32 = Float32(0.0)
    var max_err_der = Float32(0.0)
    with dev_out.map_to_host() as h_out:
        with dev_val.map_to_host() as h_val:
            with dev_der.map_to_host() as h_der:
                for i in range(N):
                    var x = host_in[i]
                    var cpu_val = physics_kernel(x)
                    var cpu_dual = physics_kernel(
                        Dual[SIMD[DType.float32, 1]](
                            x, SIMD[DType.float32, 1](1.0)
                        )
                    )
                    max_err_f32 = max(max_err_f32, abs(h_out[i] - cpu_val))
                    max_err_der = max(
                        max_err_der, abs(h_der[i] - cpu_dual.deriv)
                    )
                    if i < 3:
                        print(
                            "i =",
                            i,
                            " x =",
                            x,
                            " GPU f(x) =",
                            h_val[i],
                            " GPU f'(x) =",
                            h_der[i],
                        )
    print("Max |GPU - CPU| Float32 =", max_err_f32)
    print("Max |GPU - CPU| Dual'   =", max_err_der)
