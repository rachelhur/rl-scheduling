"""Airmass and clean-air atmospheric extinction, following Neilsen et al. (2019).

    A.3  eq 16  eta = 10 ** (-0.4 * k * (X - 1))
    B    eq 28  Cassini airmass for a uniform spherical shell atmosphere
"""

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from skyway.data_quality.sky_brightness import read_sky_config

__all__ = ["airmass", "extinction_coefficient"]

# Ratio of the Earth's radius to the height of the Cassini uniform-shell
# atmosphere, appendix B eq 27. The paper adopts 470km, which matches measured
# airmass to ~1% out to a zenith distance of 70 deg and is never > 20%
# even at the horizon.
_CASSINI_A = 470.0 # R_Earth / h_C


def airmass(el: ArrayLike, a: float | None = _CASSINI_A) -> float | np.ndarray:
    """
    Airmass of a pointing under the Cassini uniform spherical shell model.

    Appendix B eq 28:

        X = sqrt(a ** 2 * mu ** 2 + 2 * a + 1) - a * mu,    mu = cos(z) = sin(el)

    At the horizon this gives sqrt(2 * a + 1), or 30.7 for the default a,
    against a measured value of roughly 38.

    Parameters
    ----------
    el : array-like of float
        Elevation of the pointing (in radians).
    a : float or None
        Ratio of the Earth's radius to the height of the modelled atmosphere. If None, falls back to the
        flat-slab approximation X = sec(z).

    Returns
    -------
    float or np.ndarray
        Airmass, dimensionless.
    """
    mu = np.sin(el)
    if a is None:
        return 1.0 / mu
    return np.sqrt(a**2 * mu**2 + 2 * a + 1) - a * mu


def extinction_coefficient(band: str | ArrayLike, config_path: str | Path | None = None) -> float | np.ndarray:
    """
    Per-band atmospheric extinction coefficient k of eq 16, in mag per airmass.

    Parameters
    ----------
    band : str or array-like of str
        Name of filter(s) ('u', 'g', 'r', 'i', 'z', or 'Y').
    config_path : str or Path, optional
        Path to the sky brightness configuration file. If not provided, uses the default 'decam_sky.conf'.

    Returns
    -------
    float or np.ndarray
        Extinction coefficient(s), mag per airmass.
    """
    k = read_sky_config("k", config_path)
    values = np.asarray([k[b] for b in np.atleast_1d(band)], dtype=float)
    return values.item() if np.ndim(band) == 0 else values
