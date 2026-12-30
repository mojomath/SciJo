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
general integer order, arbitrary real order, and spherical), Struve functions,
Airy functions, exponential/trigonometric/hyperbolic/Fresnel integrals,
Carlson and Legendre elliptic integrals, Faddeeva (`wofz`) and Dawson's
integral, confluent and Gauss hypergeometric functions (`hyp1f1`, `hyp2f1`),
Lambert W, Riemann/Hurwitz zeta, Owen's T, and orthogonal polynomials
(Legendre, Chebyshev, Hermite, Laguerre, Jacobi, Gegenbauer).

Every real scalar function here is generic over `scijo.types.Numeric` and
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
from .bessel_v import (
    bessel_iv,
    bessel_ive,
    bessel_jv,
    bessel_kv,
    bessel_kve,
    bessel_yv,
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
from .elliptic import (
    ellipe,
    ellipeinc,
    ellipk,
    ellipkinc,
    ellipkm1,
    elliprc,
    elliprd,
    elliprf,
    elliprj,
)
from .erf import (
    erf,
    erfc,
    erfcinv,
    erfinv,
)
from .faddeeva import (
    dawsn,
    wofz,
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
from .hypergeom import (
    hyp1f1,
    hyp2f1,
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
from .integrals import (
    exp1,
    expi,
    expn,
    fresnel,
    shichi,
    sici,
)
from .lambertw import lambertw
from .legendre import legendre
from .ndtr import (
    log_ndtr,
    ndtr,
    ndtri,
)
from .orthogonal import (
    eval_chebyt,
    eval_chebyu,
    eval_gegenbauer,
    eval_genlaguerre,
    eval_hermite,
    eval_hermitenorm,
    eval_jacobi,
    eval_laguerre,
)
from .owens_t import owens_t
from .polygamma import polygamma
from .psi import digamma
from .spherical_bessel import (
    spherical_jn,
    spherical_yn,
)
from .struve import (
    modstruve,
    struve,
)
from .zeta import (
    zeta,
    zetac,
)
