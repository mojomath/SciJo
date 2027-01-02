from numojo import NDArray, fromstring
from scijo.integrate import solve_ivp


def callback(
    t: Float64, y: NDArray[DType.float64]
) raises -> NDArray[DType.float64]:
    return y.copy()


def main() raises:
    _ = solve_ivp[DType.float64, method="LSODA"](
        callback, (0.0, 1.0), fromstring[DType.float64]("[1]")
    )
