from scijo.differentiate import derivative


def main() raises:
    def f(x: Float64) -> Float64:
        return x * x

    _ = derivative[DType.float64, step_direction=5](f, 1.0)
