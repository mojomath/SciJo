# ===----------------------------------------------------------------------=== #
# SciJo: Signal module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Signal Module (`scijo.signal`)
=================================
Provides basic 1-D signal-processing tools: convolution/correlation
(direct and FFT-based), trend removal, and peak finding.

Available Functions
--------------------
- `convolve`     — Direct linear convolution of two 1-D sequences.
- `correlate`    — Direct cross-correlation of two 1-D sequences.
- `fftconvolve`  — FFT-based linear convolution of two 1-D sequences.
- `detrend`      — Remove a constant or linear trend from 1-D data.
- `find_peaks`   — Locate local maxima in a 1-D signal.

Examples
--------
    ```mojo
    import numojo as nm
    from scijo.signal import convolve, correlate, fftconvolve, detrend, find_peaks
    from scijo.prelude import *

    var a = nm.fromstring[f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[f64]("[0.0, 1.0, 0.5]")
    var c = convolve(a, b)
    var r = correlate(a, b)
    var c_fft = fftconvolve(a, b)

    var y = nm.fromstring[f64]("[1.0, 3.0, 5.0, 7.0]")
    var flat = detrend(y, type="linear")

    var x = nm.fromstring[f64]("[0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0]")
    var peaks = find_peaks(x, height=0.5)
    ```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .convolve import (
    convolve,
    correlate,
)
from .detrend import detrend
from .fftconvolve import fftconvolve
from .peaks import find_peaks
from .utility import PeaksResult
