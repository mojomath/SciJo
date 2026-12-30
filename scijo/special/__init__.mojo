# ===----------------------------------------------------------------------=== #
# SciJo: Special functions module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Special Functions (`scijo.special`)
======================================
Gamma, error and normal distribution functions (and their inverses), beta,
digamma, polygamma, regularized incomplete gamma/beta (with complements and
inverses), combinatorics and Pochhammer symbol, information-theory and ML
primitives (`xlogy`, `entr`, `rel_entr`, `kl_div`, `expit`, `logit`,
`log_expit`, `logsumexp`), Bessel functions (order-0/1, exponentially scaled,
general integer order, and spherical), Airy functions, and Legendre
polynomials.

Every scalar function here is generic over `scijo.types.Numeric` and
implemented branchlessly with zero heap allocations, so a single
implementation works directly on plain floating-point scalars (`Float64`,
`Float32`), multi-lane `SIMD` vectors, `Dual` numbers for exact forward-mode
derivatives, and inside GPU kernels.

Examples
--------
    ```mojo
    from scijo.special import gamma
    from scijo.prelude import *

    var y = gamma(Float64(2.5))  # 1.3293403881791370...
    ```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .airy import (
    airy_ai,
    airy_bi,
)
from .bessel import (
    bessel_i0,
    bessel_i0e,
    bessel_i1,
    bessel_i1e,
    bessel_j0,
    bessel_j1,
    bessel_k0,
    bessel_k0e,
    bessel_k1,
    bessel_k1e,
    bessel_y0,
    bessel_y1,
)
from .bessel_n import (
    bessel_in,
    bessel_jn,
    bessel_kn,
    bessel_yn,
)
from .beta import (
    beta,
    lnbeta,
)
from .beta_inc import (
    beta_inc,
    betaincc,
    betaincinv,
)
from .combinatorics import (
    comb,
    factorial,
    perm,
    poch,
)
from .erf import (
    erf,
    erfc,
    erfcinv,
    erfinv,
)
from .gamma import (
    gamma,
    gammasgn,
    lngamma,
)
from .gamma_inc import (
    gamma_inc,
    gamma_incc,
    gammainccinv,
    gammaincinv,
)
from .info import (
    entr,
    expit,
    kl_div,
    log_expit,
    logit,
    logsumexp,
    rel_entr,
    xlog1py,
    xlogy,
)
from .legendre import legendre
from .ndtr import (
    log_ndtr,
    ndtr,
    ndtri,
)
from .polygamma import polygamma
from .psi import digamma
from .spherical_bessel import (
    spherical_jn,
    spherical_yn,
)
