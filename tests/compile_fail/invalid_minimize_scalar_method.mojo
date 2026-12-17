from scijo.optimize import minimize_scalar


def callback(x: Float64) -> Float64:
    return x * x


def main() raises:
    _ = minimize_scalar[DType.float64, method="unknown"](
        callback, bracket=(-1.0, 1.0)
    )
