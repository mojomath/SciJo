from scijo.optimize import root_scalar


def main() raises:
    def f(x: Float64) -> Float64:
        return x

    _ = root_scalar[DType.float64, method="unknown"](f, bracket=(-1.0, 1.0))
