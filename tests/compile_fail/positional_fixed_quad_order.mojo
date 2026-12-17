from scijo.integrate import fixed_quad


def f(x: Float64) -> Float64:
    return x * x


def main() raises:
    _ = fixed_quad[DType.float64](f, 0.0, 1.0, 8)
