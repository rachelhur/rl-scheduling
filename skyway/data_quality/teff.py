"""Teff as DES-DM computes it from the observed conditions, Morganson et al. (2018) eq 4-5.

Teff is the effective exposure time ratio: the factor by which observing conditions scale an exposure's
time relative to fiducial conditions. DES-DM is the Dark Energy Survey Data Management pipeline, which
writes the 'teff' and 'qc_*' columns of the DECam exposure table.

    teff = 10 ** (-0.8 * max(qc_cloud - 0.2, 0)) * (fwhm_fid(b) / qc_fwhm) ** 2 * 10 ** (-0.4 * qc_sky)

This is eq 12 of Neilsen et al. (2019), tau = eta ** 2 * (eps_o / fwhm) ** 2 * (b_dark / b), with the
transparency taken from 'qc_cloud' above a threshold and a fiducial FWHM that varies by band. Every teff
in skyway goes through teff_from_qc(); callers differ only in where their observed conditions come from
(docs/adr/0002-teff-is-des-dm-teff-with-kolmogorov-fiducial-fwhm.md).

Column mapping for ``d = load_and_process_historic_data(workspace().des_fits)``:

    d['filter']   -> band, feeds fiducial_fwhm()
    d['qc_fwhm']  -> delivered PSF FWHM in arcsec
    d['qc_sky']   -> sky surface brightness excess in mag, feeds sky_factor()
    d['qc_cloud'] -> atmospheric attenuation in mag, feeds measured_attenuation()
    d['teff']     -> DES-DM value, reproduced by teff_from_qc()

Fitting the three exponents of eq 12 freely over 77873 DES wide-survey exposures
returns -2.0 for the seeing, -0.40 for the sky, and -0.80 for the transparency
above the qc_cloud threshold, matching the paper.
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from skyway.data_quality.seeing import kolmogorov_ratio
from skyway.math import units
from skyway.telescope import get_telescope

__all__ = [
    "fiducial_fwhm",
    "measured_attenuation",
    "sky_factor",
    "teff_from_qc",
    "valid_qc",
]

# Fiducial FWHM in the i band; other bands scale it by kolmogorov_ratio(),
# following Morganson et al. (2018) section 4.7.
_FWHM_REF = 0.9 * units.arcsec

# Physical bounds outside which a data-quality column is a failed measurement
# rather than a bad night. A delivered FWHM at or below the instrumental floor
# is a failed measurement, having nothing left after removing eps_i in
# quadrature. From season 2015 on, qc_sky tracks the DES-DM teff column as a
# true delta-magnitude out to 3 mag (measured -0.480, -0.673, -0.855 dex against
# a predicted -0.468, -0.660, -0.832 in the 1.0-1.5, 1.5-2.0 and 2.0-3.0 bins),
# so the ceiling only has to reject nonsense. Values of 3-6 mag are real moonlit
# and twilight skies (the skybright model predicts them bright too); above 6 mag
# only a handful of sentinel values such as 99 remain.
_QC_FWHM_LIMITS = (get_telescope("blanco").parameters.instrument_fwhm_arcsec * units.arcsec, 5.0 * units.arcsec)
_QC_SKY_LIMITS = (-1.0, 6.0)
_QC_CLOUD_LIMITS = (-1.0, 5.0)

# First night on which qc_sky is on its final scale. The 37 nights from
# 2013-08-31 to 2013-10-30 report qc_sky up to 78 mag, overstating the sky by as
# much as 17 mag against their own teff column; every night from 2013-11-05 on is
# self-consistent, and there is no anomalous night anywhere later in the survey.
# The switch falls inside the 2013-10-31 to 2013-11-04 observing gap. No bound on
# the value separates the two populations, so the early epoch has to be excluded
# by date.
_QC_SKY_EPOCH_START = "2013-11-01"

# Threshold below which DES-DM treats an exposure as fully transparent, in mag.
# qc_cloud is the robust median offset of First Cut stellar magnitudes against
# APASS (g, r) or 2MASS J via NOMAD (i, z, Y), and Morganson et al. (2018) eq 5
# converts it to a transmission factor F_trans = 1 for qc_cloud <= 0.2 and
# 10 ** (-0.8 * (qc_cloud - 0.2)) above. Fitting a hinge to the DES-DM teff column
# recovers the break at 0.200 +- 0.002 in every band and season. The clear-sky
# mode of the column itself sits at 0.11-0.14 mag with a scatter of ~0.1 mag,
# so the threshold is not the photometric reading of the column.
_QC_CLOUD_THRESHOLD = 0.20


def fiducial_fwhm(band: str | ArrayLike, fwhm_ref: float = _FWHM_REF) -> float | np.ndarray:
    """
    Fiducial FWHM per band, Morganson et al. (2018) section 4.7: the i-band fiducial FWHM scaled by the
    Kolmogorov turbulence model.

        fwhm_fid(b) = fwhm_ref * (lambda_b / lambda_i) ** (-1/5)

    Parameters
    ----------
    band : str or array-like of str
        Name of filter(s) ('g', 'r', 'i', 'z', or 'Y').
    fwhm_ref : float
        Fiducial FWHM in the i band (in radians).

    Returns
    -------
    float or np.ndarray
        Fiducial FWHM (in radians).
    """
    return fwhm_ref * kolmogorov_ratio(band)


def measured_attenuation(qc_cloud: ArrayLike, threshold: float = _QC_CLOUD_THRESHOLD) -> np.ndarray:
    """
    Attenuation in magnitudes that DES-DM applies to teff for a 'qc_cloud' reading, Morganson et al. (2018)
    eq 5:

        attenuation = max(qc_cloud - threshold, 0)

    Parameters
    ----------
    qc_cloud : array-like of float
        Raw 'qc_cloud' reading (in mag).
    threshold : float
        Reading at or below which DES-DM sets the transmission to one (in mag).

    Returns
    -------
    np.ndarray
        Attenuation (in mag), zero at or below the threshold.
    """
    return np.clip(np.asarray(qc_cloud, dtype=float) - threshold, 0.0, None)


def sky_factor(sky_excess: ArrayLike) -> np.ndarray:
    """
    Sky brightness ratio from a surface brightness excess in magnitudes, the b_dark / b of eq 12:

        b_dark / b = 10 ** (-0.4 * sky_excess)

    Parameters
    ----------
    sky_excess : array-like of float
        Sky surface brightness relative to the fiducial dark sky (in mag), positive for a brighter sky.

    Returns
    -------
    np.ndarray
        Sky brightness ratio b_dark / b, equal to 1 at the fiducial dark sky.
    """
    return 10 ** (-0.4 * np.asarray(sky_excess, dtype=float))


def teff_from_qc(qc_fwhm: ArrayLike, qc_sky: ArrayLike, qc_cloud: ArrayLike, band: str | ArrayLike,
                 fwhm_ref: float = _FWHM_REF, threshold: float = _QC_CLOUD_THRESHOLD) -> float | np.ndarray:
    """
    Teff of exposures from their observed conditions, as DES-DM computes it.

        teff = 10 ** (-0.8 * max(qc_cloud - threshold, 0)) * (fwhm_fid(b) / qc_fwhm) ** 2 * 10 ** (-0.4 * qc_sky)

    'qc_cloud' is the whole transparency term; no separate eq-16 extinction term is added.

    Parameters
    ----------
    qc_fwhm : array-like of float
        Delivered PSF FWHM (in radians).
    qc_sky : array-like of float
        Sky surface brightness relative to the fiducial dark sky (in mag).
    qc_cloud : array-like of float
        Atmospheric attenuation reading (in mag).
    band : str or array-like of str
        Name of filter(s) ('g', 'r', 'i', 'z', or 'Y').
    fwhm_ref : float
        Fiducial FWHM in the i band (in radians).
    threshold : float
        qc_cloud reading at or below which the transmission is one (in mag).

    Returns
    -------
    float or np.ndarray
        Teff, one per exposure.
    """
    eta_sq = 10 ** (-0.8 * measured_attenuation(qc_cloud, threshold))
    seeing = (fiducial_fwhm(band, fwhm_ref) / np.asarray(qc_fwhm, dtype=float)) ** 2
    return eta_sq * seeing * sky_factor(qc_sky)


def valid_qc(d: pd.DataFrame, exclude_early_epoch: bool = True) -> np.ndarray:
    """
    Flag rows whose data-quality columns hold usable measurements: every 'qc_*' value finite and within
    _QC_FWHM_LIMITS, _QC_SKY_LIMITS, and _QC_CLOUD_LIMITS, and, when exclude_early_epoch is set and a 'night'
    column is present, a night on or after _QC_SKY_EPOCH_START.

    Parameters
    ----------
    d : pd.DataFrame
        Exposure table carrying 'qc_fwhm' (arcsec), 'qc_sky', and 'qc_cloud', and optionally 'night'.
    exclude_early_epoch : bool
        Also reject the 37 nights before 2013-11-01.

    Returns
    -------
    np.ndarray of bool
        True where the row's data-quality columns are usable, one per row.
    """
    fwhm = d["qc_fwhm"].to_numpy(dtype=float) * units.arcsec
    sky = d["qc_sky"].to_numpy(dtype=float)
    cloud = d["qc_cloud"].to_numpy(dtype=float)

    finite = np.isfinite(fwhm) & np.isfinite(sky) & np.isfinite(cloud)
    within = (
        (fwhm >= _QC_FWHM_LIMITS[0])
        & (fwhm <= _QC_FWHM_LIMITS[1])
        & (sky >= _QC_SKY_LIMITS[0])
        & (sky <= _QC_SKY_LIMITS[1])
        & (cloud >= _QC_CLOUD_LIMITS[0])
        & (cloud <= _QC_CLOUD_LIMITS[1])
    )
    if exclude_early_epoch and "night" in d:
        within &= pd.to_datetime(d["night"]).to_numpy() >= np.datetime64(
            _QC_SKY_EPOCH_START
        )
    return finite & within
