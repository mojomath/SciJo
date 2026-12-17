from scijo.differentiate import derivative


def f(x: Float64) -> Float64:
    return x * x


def main() raises:
    _ = derivative[DType.float64](f, 2.0, 1e-8)
