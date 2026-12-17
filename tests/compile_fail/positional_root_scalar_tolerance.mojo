from scijo.optimize import bisect


def f(x: Float64) -> Float64:
    return x * x - 2.0


def main() raises:
    _ = bisect[DType.float64](f, (1.0, 2.0), 1e-8)
