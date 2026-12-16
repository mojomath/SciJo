"""Time eighth-order differentiation at one point and on a ten-point grid."""

from std.math import sin
from std.time import perf_counter_ns
from scijo.differentiate import derivative


def polynomial(x: Float64) -> Float64:
    # Horner evaluation of 1 + 2x + ... + 50x^49.
    var y = Float64(50)
    for i in range(49, 0, -1):
        y = y * x + Float64(i)
    return y


def measure[F: def(Float64) -> Float64](f: F, points: Int) raises:
    comptime repeats = 100
    var xs = List[Float64]()
    for i in range(points):
        xs.append(
            1.0 if points
            == 1 else -1.0 + 2.0 * Float64(i) / Float64(points - 1)
        )

    var checksum = Float64(0)
    var start = perf_counter_ns()
    for _ in range(repeats):
        for x in xs:
            checksum += derivative[DType.float64](f, x, order=8).df
    var elapsed = perf_counter_ns() - start
    print(points, "points, ns/batch:", elapsed / repeats, "checksum:", checksum)


def main() raises:
    print("Polynomial")
    measure(polynomial, 1)
    measure(polynomial, 10)

    def sine(x: Float64) -> Float64:
        return sin(x)

    print("Sine")
    measure(sine, 10)
