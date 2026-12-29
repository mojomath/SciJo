# ===----------------------------------------------------------------------=== #
# SciJo: GPU smoke test for Numeric + Dual on device (Metal / CUDA / ROCm)
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #

# ===----------------------------------------------------------------------=== #
# Stdlib & GPU
# ===----------------------------------------------------------------------=== #
from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.math import ceildiv
from std.sys import has_accelerator
from std.testing import assert_almost_equal, TestSuite

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import Dual, Numeric, blend, ge_indicator, guard_nonzero

comptime N = 64
comptime BLOCK = 32
comptime layout_1d = row_major[N]()


def gpu_numeric_fn[T: Numeric](x: T) -> T:
    """Branchless `Numeric`-generic function exercising `exp`, `log`, `erf`,
    `ge_indicator`, `blend`, and `guard_nonzero` with zero Float64 ops when
    instantiated at Float32.
    """
    var is_nonneg = ge_indicator(x, T.constant(0.0))
    var pos_branch = x.erf() + (-x).exp()
    var neg_branch = (x * x + T.one()).log() / guard_nonzero(x - T.one())
    return blend(is_nonneg, pos_branch, neg_branch)


def eval_f32_kernel(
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
        var y = gpu_numeric_fn(x)
        output[tid] = rebind[output.ElementType](y)


def eval_dual_f32_kernel(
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
        var res = gpu_numeric_fn(d)
        out_val[tid] = rebind[out_val.ElementType](res.value)
        out_der[tid] = rebind[out_der.ElementType](res.deriv)


def test_gpu_numeric_and_dual_f32() raises:
    comptime if not has_accelerator():
        print("Skipping GPU basics test: no accelerator available.")
        return

    var ctx = DeviceContext()

    var host_in = ctx.enqueue_create_host_buffer[DType.float32](N)
    for i in range(N):
        # Spans negative, 0.0, 1.0 (singularity guard test), and positive values
        host_in[i] = Float32(-3.0) + Float32(i) * Float32(0.1)

    var dev_in = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_out = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_val = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_der = ctx.enqueue_create_buffer[DType.float32](N)

    ctx.enqueue_copy(dst_buf=dev_in, src_buf=host_in)

    var in_t = TileTensor(dev_in, layout_1d)
    var out_t = TileTensor(dev_out, layout_1d)
    var val_t = TileTensor(dev_val, layout_1d)
    var der_t = TileTensor(dev_der, layout_1d)

    ctx.enqueue_function[eval_f32_kernel](
        in_t.as_imm(),
        out_t,
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.enqueue_function[eval_dual_f32_kernel](
        in_t.as_imm(),
        val_t,
        der_t,
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.synchronize()

    with dev_out.map_to_host() as h_out:
        with dev_val.map_to_host() as h_val:
            with dev_der.map_to_host() as h_der:
                for i in range(N):
                    var x = host_in[i]
                    var expected_val = gpu_numeric_fn(x)
                    var expected_dual = gpu_numeric_fn(
                        Dual[SIMD[DType.float32, 1]](
                            x, SIMD[DType.float32, 1](1.0)
                        )
                    )
                    assert_almost_equal(
                        Float64(h_out[i]),
                        Float64(expected_val),
                        atol=1e-5,
                        rtol=1e-5,
                        msg="GPU f32 value mismatch at i=" + String(i),
                    )
                    assert_almost_equal(
                        Float64(h_val[i]),
                        Float64(expected_dual.value),
                        atol=1e-5,
                        rtol=1e-5,
                        msg="GPU Dual[f32] value mismatch at i=" + String(i),
                    )
                    assert_almost_equal(
                        Float64(h_der[i]),
                        Float64(expected_dual.deriv),
                        atol=1e-5,
                        rtol=1e-5,
                        msg="GPU Dual[f32] deriv mismatch at i=" + String(i),
                    )


def main() raises:
    var suite = TestSuite()
    suite.test[test_gpu_numeric_and_dual_f32]()
    suite^.run()
