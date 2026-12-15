"""
A tour of `scijo.signal`: direct and FFT-based convolution/correlation
(`convolve`, `correlate`, `fftconvolve`), trend removal (`detrend`), and
peak finding (`find_peaks`).

Run with (from the repository root, after `pixi run package`):

```bash
mojo run -I . -I tests/ examples/signal_examples.mojo
```
"""

import numojo as nm
from scijo.signal import (
    convolve,
    correlate,
    detrend,
    find_peaks,
    fftconvolve,
)
from scijo.prelude import *


def main() raises:
    convolve_example()
    correlate_example()
    fftconvolve_example()
    detrend_example()
    find_peaks_example()


# ===----------------------------------------------------------------------=== #
# convolve
# ===----------------------------------------------------------------------=== #


def convolve_example() raises:
    print("=" * 80)
    print("CONVOLVE: direct linear convolution")
    print("=" * 80)

    var a = nm.fromstring[f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[f64]("[0.0, 1.0, 0.5, 2.0]")

    print("a =", a)
    print("b =", b)
    print("convolve(a, b, mode='full'):", convolve(a, b, mode="full"))
    print("convolve(a, b, mode='same'):", convolve(a, b, mode="same"))
    print("convolve(a, b, mode='valid'):", convolve(a, b, mode="valid"))


# ===----------------------------------------------------------------------=== #
# correlate
# ===----------------------------------------------------------------------=== #


def correlate_example() raises:
    print("=" * 80)
    print("CORRELATE: direct cross-correlation")
    print("=" * 80)

    var a = nm.fromstring[f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[f64]("[0.0, 1.0, 0.5, 2.0]")

    print("correlate(a, b, mode='full'):", correlate(a, b, mode="full"))


# ===----------------------------------------------------------------------=== #
# fftconvolve
# ===----------------------------------------------------------------------=== #


def fftconvolve_example() raises:
    print("=" * 80)
    print("FFTCONVOLVE: FFT-based linear convolution")
    print("=" * 80)

    var a = nm.fromstring[f64]("[1.0, 2.0, 3.0, 4.0, 5.0]")
    var b = nm.fromstring[f64]("[0.5, -1.0, 2.0]")

    print(
        "fftconvolve(a, b, mode='full'):     ", fftconvolve(a, b, mode="full")
    )
    print(
        "convolve(a, b, mode='full') (check):",
        convolve(a, b, mode="full"),
    )


# ===----------------------------------------------------------------------=== #
# detrend
# ===----------------------------------------------------------------------=== #


def detrend_example() raises:
    print("=" * 80)
    print("DETREND: remove a constant or linear trend")
    print("=" * 80)

    var y = nm.fromstring[f64]("[1.0, 3.0, 5.0, 7.0]")
    print("y =", y)
    print("detrend(y, type='linear'):  ", detrend(y, type="linear"))
    print("detrend(y, type='constant'):", detrend(y, type="constant"))


# ===----------------------------------------------------------------------=== #
# find_peaks
# ===----------------------------------------------------------------------=== #


def find_peaks_example() raises:
    print("=" * 80)
    print("FIND_PEAKS: locate local maxima in a 1-D signal")
    print("=" * 80)

    var x = nm.fromstring[f64]("[0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0]")
    print("x =", x)

    var result = find_peaks(x, height=0.5)
    print(result)
