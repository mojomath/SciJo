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
from scijo.types import (
    DoubleFloat,
    Dual,
    Gradient,
    Interval,
    Numeric,
    mask_ge,
    nonzero_or,
    select,
)

comptime N = 64
comptime BLOCK = 32
comptime layout_1d = row_major[N]()


def gpu_numeric_fn[T: Numeric](x: T) -> T:
    """Branchless `Numeric`-generic function exercising `exp`, `log`, `erf`,
    `mask_ge`, `select`, and `nonzero_or` with zero Float64 ops when
    instantiated at Float32.
    """
    var is_nonneg = mask_ge(x, T.constant(0.0))
    var pos_branch = x.erf() + (-x).exp()
    var neg_branch = (x * x + T.one()).log() / nonzero_or(x - T.one())
    return select(is_nonneg, pos_branch, neg_branch)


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


def gpu_multivar_fn[T: Numeric](x: T, y: T) -> T:
    """Two-variable GPU-safe function for testing `Gradient[2, Float32]`."""
    return (x * y).sin() + (-x).exp() + y.erf()


def eval_double_float_f32_kernel(
    inp: ImmTileTensor[
        DType.float32, type_of(layout_1d), ImmUnsafeUntrackedOrigin
    ],
    out_hi: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    out_lo: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    size: Int32,
):
    comptime assert (
        inp.flat_rank == 1 and out_hi.flat_rank == 1 and out_lo.flat_rank == 1
    )
    var tid = global_idx.x
    if tid < Int(size):
        var x = rebind[SIMD[DType.float32, 1]](inp[tid])
        var df = DoubleFloat[DType.float32](x, SIMD[DType.float32, 1](0.0))
        var res = gpu_numeric_fn(df)
        out_hi[tid] = rebind[out_hi.ElementType](res.hi)
        out_lo[tid] = rebind[out_lo.ElementType](res.lo)


def eval_interval_f32_kernel(
    inp: ImmTileTensor[
        DType.float32, type_of(layout_1d), ImmUnsafeUntrackedOrigin
    ],
    out_lo: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    out_hi: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    size: Int32,
):
    comptime assert (
        inp.flat_rank == 1 and out_lo.flat_rank == 1 and out_hi.flat_rank == 1
    )
    var tid = global_idx.x
    if tid < Int(size):
        var x = rebind[SIMD[DType.float32, 1]](inp[tid])
        var half = SIMD[DType.float32, 1](0.05)
        var iv = Interval[DType.float32](x - half, x + half)
        var res = (iv * iv + Interval[DType.float32].one()).sqrt() + iv.sin()
        out_lo[tid] = rebind[out_lo.ElementType](res.lo)
        out_hi[tid] = rebind[out_hi.ElementType](res.hi)


def eval_gradient_f32_kernel(
    inp: ImmTileTensor[
        DType.float32, type_of(layout_1d), ImmUnsafeUntrackedOrigin
    ],
    out_val: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    out_dx: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    out_dy: MutTileTensor[
        DType.float32, type_of(layout_1d), MutUnsafeUntrackedOrigin
    ],
    size: Int32,
):
    comptime assert (
        inp.flat_rank == 1
        and out_val.flat_rank == 1
        and out_dx.flat_rank == 1
        and out_dy.flat_rank == 1
    )
    var tid = global_idx.x
    if tid < Int(size):
        var x = rebind[SIMD[DType.float32, 1]](inp[tid])
        var y = x * SIMD[DType.float32, 1](0.5) + SIMD[DType.float32, 1](0.25)
        var gx = Gradient[2, SIMD[DType.float32, 1]].variable(0, x)
        var gy = Gradient[2, SIMD[DType.float32, 1]].variable(1, y)
        var res = gpu_multivar_fn(gx, gy)
        out_val[tid] = rebind[out_val.ElementType](res.value)
        out_dx[tid] = rebind[out_dx.ElementType](res.derivs[0])
        out_dy[tid] = rebind[out_dy.ElementType](res.derivs[1])


def test_gpu_double_float_interval_and_gradient_f32() raises:
    comptime if not has_accelerator():
        print("Skipping GPU extended types test: no accelerator available.")
        return

    var ctx = DeviceContext()

    var host_in = ctx.enqueue_create_host_buffer[DType.float32](N)
    for i in range(N):
        host_in[i] = Float32(-2.0) + Float32(i) * Float32(0.06)

    var dev_in = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_df_hi = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_df_lo = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_iv_lo = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_iv_hi = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_g_val = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_g_dx = ctx.enqueue_create_buffer[DType.float32](N)
    var dev_g_dy = ctx.enqueue_create_buffer[DType.float32](N)

    ctx.enqueue_copy(dst_buf=dev_in, src_buf=host_in)

    var in_t = TileTensor(dev_in, layout_1d)
    ctx.enqueue_function[eval_double_float_f32_kernel](
        in_t.as_imm(),
        TileTensor(dev_df_hi, layout_1d),
        TileTensor(dev_df_lo, layout_1d),
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.enqueue_function[eval_interval_f32_kernel](
        in_t.as_imm(),
        TileTensor(dev_iv_lo, layout_1d),
        TileTensor(dev_iv_hi, layout_1d),
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.enqueue_function[eval_gradient_f32_kernel](
        in_t.as_imm(),
        TileTensor(dev_g_val, layout_1d),
        TileTensor(dev_g_dx, layout_1d),
        TileTensor(dev_g_dy, layout_1d),
        Int32(N),
        grid_dim=ceildiv(N, BLOCK),
        block_dim=BLOCK,
    )
    ctx.synchronize()

    with dev_df_hi.map_to_host() as h_df_hi:
        with dev_df_lo.map_to_host() as h_df_lo:
            with dev_iv_lo.map_to_host() as h_iv_lo:
                with dev_iv_hi.map_to_host() as h_iv_hi:
                    with dev_g_val.map_to_host() as h_g_val:
                        with dev_g_dx.map_to_host() as h_g_dx:
                            with dev_g_dy.map_to_host() as h_g_dy:
                                for i in range(N):
                                    var x = host_in[i]
                                    var exp_df = gpu_numeric_fn(
                                        DoubleFloat[DType.float32](
                                            x, Float32(0.0)
                                        )
                                    )
                                    assert_almost_equal(
                                        Float64(h_df_hi[i]),
                                        Float64(exp_df.hi),
                                        atol=1e-5,
                                        rtol=1e-5,
                                        msg="GPU DoubleFloat[f32] hi at i="
                                        + String(i),
                                    )
                                    assert_almost_equal(
                                        Float64(h_df_hi[i])
                                        + Float64(h_df_lo[i]),
                                        Float64(exp_df.hi) + Float64(exp_df.lo),
                                        atol=1e-5,
                                        rtol=1e-5,
                                        msg="GPU DoubleFloat[f32] sum at i="
                                        + String(i),
                                    )

                                    var half = Float32(0.05)
                                    var iv = Interval[DType.float32](
                                        x - half, x + half
                                    )
                                    var exp_iv = (
                                        iv * iv + Interval[DType.float32].one()
                                    ).sqrt() + iv.sin()
                                    assert_almost_equal(
                                        Float64(h_iv_lo[i]),
                                        Float64(exp_iv.lo),
                                        atol=1e-5,
                                        rtol=1e-5,
                                        msg="GPU Interval[f32] lo at i="
                                        + String(i),
                                    )
                                    assert_almost_equal(
                                        Float64(h_iv_hi[i]),
                                        Float64(exp_iv.hi),
                                        atol=1e-5,
                                        rtol=1e-5,
                                        msg="GPU Interval[f32] hi at i="
                                        + String(i),
                                    )

                                    var y = x * Float32(0.5) + Float32(0.25)
                                    var exp_g = gpu_multivar_fn(
                                        Gradient[
                                            2, SIMD[DType.float32, 1]
                                        ].variable(0, x),
                                        Gradient[
                                            2, SIMD[DType.float32, 1]
                                        ].variable(1, y),
                                    )
                                    assert_almost_equal(
                                        Float64(h_g_val[i]),
                                        Float64(exp_g.value),
                                        atol=1e-5,
                                        rtol=1e-5,
                                        msg="GPU Gradient[2,f32] val at i="
                                        + String(i),
                                    )
                                    assert_almost_equal(
                                        Float64(h_g_dx[i]),
                                        Float64(exp_g.derivs[0]),
                                        atol=1e-5,
                                        rtol=1e-5,
                                        msg="GPU Gradient[2,f32] dx at i="
                                        + String(i),
                                    )
                                    assert_almost_equal(
                                        Float64(h_g_dy[i]),
                                        Float64(exp_g.derivs[1]),
                                        atol=1e-5,
                                        rtol=1e-5,
                                        msg="GPU Gradient[2,f32] dy at i="
                                        + String(i),
                                    )


def main() raises:
    var suite = TestSuite()
    suite.test[test_gpu_numeric_and_dual_f32]()
    suite.test[test_gpu_double_float_interval_and_gradient_f32]()
    suite^.run()
