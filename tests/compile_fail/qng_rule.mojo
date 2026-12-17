from scijo.integrate import quad


def main() raises:
    def f(x: Float64) -> Float64:
        return x

    _ = quad[DType.float64, method="qng", qag_rule=1](f, 0.0, 0.0)
