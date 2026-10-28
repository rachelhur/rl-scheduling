"""Site-conditions/weather timeline: the true weather conditions for the online-RL simulator.

The build step converts each valid-qc DECam exposure into site conditions with all pointing
dependence removed, then writes them to one file:

    seeing  = zenith i-band atmospheric seeing, instrument term removed (convert_seeing)
    sky_res = qc_sky - modelled_sky_excess(t, ra, dec, band)
    cloud_c = qc_cloud - k_b (X - 1),    measured attenuation - clean-air extinction

The loaded timeline re-projects them to the observed conditions (qc_fwhm, qc_sky, qc_cloud) of any
exposure at time t, pointing (ra, dec, el), and band b, and evaluates the DES-DM teff of those.
"""

import json
from datetime import date
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from pydantic import BaseModel

from skyway.configs.constants import ZENITH_EL
from skyway.data_quality import teff as tp
from skyway.data_quality.seeing import _DECAM_FWHM, convert_seeing
from skyway.data_quality.teff_des_qc import (
    fiducial_fwhm,
    measured_attenuation,
    modelled_sky_excess,
    valid_qc,
)
from skyway.ephemerides.ephemerides import equatorial_to_galactic
from skyway.math import units

__all__ = [
    "build_site_conditions",
    "SiteConditionsConfig",
    "INTERPOLATORS",
    "ObservedConditions",
    "NightConditions",
    "SiteConditionsTimeline",
]

_BANDS = ["g", "r", "i", "z", "Y"]

# Smallest |galactic latitude| of a kept measurement
_MIN_ABS_B = 5.0 * units.deg


def build_site_conditions(
    df: pd.DataFrame,
    path: str | Path,
    source_fits: str = "",
    instrument_fwhm: float = _DECAM_FWHM,
    config_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Convert exposures to site-conditions measurements and write them to the timeline file.

    Keeps exposures that pass valid_qc (early epoch excluded), are in grizY, lie at |b| >= 5 deg,
    and have qc_fwhm above instrument_fwhm, so that the seeing conversion is defined.

    Parameters
    ----------
    df : pd.DataFrame
        Exposure table in the skyway.data.preprocessing.preprocess_fits schema, with 'expnum',
        'night', 'timestamp', 'exptime', 'filter', 'ra', 'dec', 'zd' (degrees), and 'qc_fwhm'
        (arcsec), 'qc_sky', 'qc_cloud'.
    path : str or Path
        Timeline file to write.
    source_fits : str
        Name of the FITS file df was read from, recorded in the file metadata.
    instrument_fwhm : float
        Instrument term removed from qc_fwhm in quadrature (in radians). The loaded timeline adds
        the same term back.
    config_path : str or Path, optional
        Sky brightness configuration file holding the sky model and k_b. Defaults to
        'decam_sky.conf'.

    Returns
    -------
    pd.DataFrame
        Measurements table, one row per measurement: 'expnum', 'night', 't' (exposure midpoint,
        Unix s), 'band', 'seeing' (radians), 'sky_res' (mag), 'cloud_c' (mag).
    """
    band = df["filter"].astype(str)
    ra = df["ra"].to_numpy(dtype=float) * units.deg
    dec = df["dec"].to_numpy(dtype=float) * units.deg
    _, gal_b = equatorial_to_galactic(ra, dec)
    keep = valid_qc(df) & np.isin(band, _BANDS) & (np.abs(gal_b) >= _MIN_ABS_B)
    df, band, ra, dec = df[keep], band[keep], ra[keep], dec[keep]

    el = ZENITH_EL - df["zd"].to_numpy(dtype=float) * units.deg
    t = df["timestamp"].to_numpy(dtype=float) + df["exptime"].to_numpy(dtype=float) / 2 # XXX
    k_b = {b: tp.extinction_coefficient(b, config_path) for b in _BANDS}

    measurements = pd.DataFrame({
        "expnum": df["expnum"].to_numpy(dtype=np.int64),
        "night": pd.to_datetime(df["night"]).to_numpy(), # .astype("datetime64[D]"),
        "timestamp": t,
        "band": band,
        "seeing": convert_seeing(
            df["qc_fwhm"].to_numpy(dtype=float) * units.arcsec, to_band="i", to_el=ZENITH_EL,
            to_instrument=0.0, from_band=band, from_el=el, from_instrument=instrument_fwhm,
        ),
        "sky_res": df["qc_sky"].to_numpy(dtype=float) - modelled_sky_excess(t, ra, dec, band, config_path),
        "cloud_c": df["qc_cloud"].to_numpy(dtype=float) - tp._per_band(k_b, band) * (tp.airmass(el) - 1.0),
    })
    measurements = measurements[np.isfinite(measurements["seeing"])].sort_values("timestamp", ignore_index=True)

    metadata = {
        "build_date": date.today().isoformat(),
        "source_fits": source_fits,
        "instrument_fwhm": instrument_fwhm,
        "k_b": k_b,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        metadata=np.array(json.dumps(metadata)),
        measurements=measurements.to_records(index=False, column_dtypes={"band": "U1"}),
    )
    return measurements


def linear_interpolator(t_meas: np.ndarray, v_meas: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """
    Interpolate linearly in time, holding the end values outside the measured span.

    Parameters
    ----------
    t_meas : np.ndarray
        Measurement times, sorted (Unix s).
    v_meas : np.ndarray
        Measured values.
    t_query : np.ndarray
        Query times (Unix s).

    Returns
    -------
    np.ndarray
        Interpolated values, one per query time.
    """
    return np.interp(t_query, t_meas, v_meas)


# Pooled interpolators for seeing and cloud, (t_meas, v_meas, t_query) -> v_query, by config name
INTERPOLATORS = {"linear": linear_interpolator}


class SiteConditionsConfig(BaseModel):
    """
    Source of each truth quantity and the components of the loaded timeline.

    Parameters
    ----------
    interpolator : str
        Name in INTERPOLATORS of the pooled interpolator for seeing and cloud.
    seeing_source : {'timeline', 'nominal'}
        Interpolate seeing from the timeline, or use nominal_seeing.
    nominal_seeing : float
        Zenith i-band atmospheric seeing used when seeing_source is 'nominal' (in radians).
    sky_source : {'nominal'}
        Use nominal_sky as qc_sky.
    nominal_sky : float
        qc_sky used when sky_source is 'nominal' (in mag).
    cloud_source : {'nominal'}
        Use nominal_cloud as the cloud c.
    nominal_cloud : float
        Cloud c used when cloud_source is 'nominal' (in mag), re-projected as c + k_b (X - 1).
    """

    interpolator: str = "linear"
    seeing_source: Literal["timeline", "nominal"] = "timeline"
    nominal_seeing: float = 0.9 * units.arcsec
    sky_source: Literal["nominal"] = "nominal"
    nominal_sky: float = 0.0
    cloud_source: Literal["nominal"] = "nominal"
    nominal_cloud: float = 0.0


class ObservedConditions(NamedTuple):
    """
    Observed conditions an exposure would see, one value per queried exposure.

    Parameters
    ----------
    qc_fwhm : np.ndarray
        Delivered PSF FWHM (in radians).
    qc_sky : np.ndarray
        Sky surface brightness excess over the fiducial dark sky (in mag).
    qc_cloud : np.ndarray
        Total atmospheric attenuation as DES-DM measures it (in mag).
    """

    qc_fwhm: np.ndarray
    qc_sky: np.ndarray
    qc_cloud: np.ndarray


class NightConditions:
    """
    Site conditions of one night, queried as observed conditions at any exposure.

    Parameters
    ----------
    measurements : pd.DataFrame
        The night's rows of the measurements table, sorted by 't'.
    metadata : dict
        File metadata, holding the 'instrument_fwhm' and 'k_b' the measurements were built with.
    config : SiteConditionsConfig
        Source of each truth quantity.
    """

    def __init__(self, measurements: pd.DataFrame, metadata: dict, config: SiteConditionsConfig):
        self._t = measurements["timestamp"].to_numpy()
        self._seeing = measurements["seeing"].to_numpy()
        self._instrument_fwhm = metadata["instrument_fwhm"]
        self._k_b = metadata["k_b"]
        self._config = config
        self._interpolate = INTERPOLATORS[config.interpolator]

    def observed(self, t: ArrayLike, ra: ArrayLike, dec: ArrayLike, el: ArrayLike,
                 band: ArrayLike) -> ObservedConditions:
        """
        Re-project the night's site conditions to the observed conditions of exposures.

        Parameters
        ----------
        t : array-like of float
            Exposure midpoints (Unix s).
        ra, dec : array-like of float
            Pointings (in radians).
        el : array-like of float
            Elevations of the pointings (in radians).
        band : array-like of str
            Filters ('g', 'r', 'i', 'z', or 'Y').

        Returns
        -------
        ObservedConditions
            qc_fwhm, qc_sky, and qc_cloud, one per exposure.
        """
        t = np.asarray(t, dtype=float)
        el = np.asarray(el, dtype=float)
        band = np.asarray(band)
        cfg = self._config
        if cfg.seeing_source == "timeline":
            seeing = self._interpolate(self._t, self._seeing, t)
        else:
            seeing = np.full_like(t, cfg.nominal_seeing)
        qc_fwhm = convert_seeing(seeing, to_band=band, to_el=el, to_instrument=self._instrument_fwhm,
                                 from_band="i", from_el=ZENITH_EL, from_instrument=0.0)
        qc_sky = np.full_like(t, cfg.nominal_sky)
        qc_cloud = cfg.nominal_cloud + tp._per_band(self._k_b, band) * (tp.airmass(el) - 1.0)
        return ObservedConditions(qc_fwhm, qc_sky, qc_cloud)

    def teff(self, t: ArrayLike, ra: ArrayLike, dec: ArrayLike, el: ArrayLike, band: ArrayLike) -> np.ndarray:
        """
        Truth DES-DM teff of exposures, evaluated on their observed conditions.

            tau = 10 ** (-0.8 max(qc_cloud - 0.2, 0)) (fwhm_fid(b) / qc_fwhm) ** 2 10 ** (-0.4 qc_sky)

        Parameters
        ----------
        t : array-like of float
            Exposure midpoints (Unix s).
        ra, dec : array-like of float
            Pointings (in radians).
        el : array-like of float
            Elevations of the pointings (in radians).
        band : array-like of str
            Filters ('g', 'r', 'i', 'z', or 'Y').

        Returns
        -------
        np.ndarray
            Exposure time scaling factor tau, one per exposure.
        """
        band = np.asarray(band)
        observed = self.observed(t, ra, dec, el, band)
        return tp.predict_teff(
            t, ra, dec, band, el=el, fwhm=observed.qc_fwhm, sky_excess=observed.qc_sky,
            attenuation=measured_attenuation(observed.qc_cloud), fwhm_ref=fiducial_fwhm(band),
        )


class SiteConditionsTimeline:
    """
    Site-conditions timeline loaded from the file written by build_site_conditions.

    Parameters
    ----------
    measurements : pd.DataFrame
        Measurements table, sorted by 't'.
    metadata : dict
        File metadata.
    config : SiteConditionsConfig
        Source of each truth quantity.
    """

    def __init__(self, measurements: pd.DataFrame, metadata: dict, config: SiteConditionsConfig):
        self.metadata = metadata
        self._config = config
        self._by_night = dict(tuple(measurements.groupby("night", sort=False)))

    @classmethod
    def load(cls, path: str | Path, config: SiteConditionsConfig | None = None) -> "SiteConditionsTimeline":
        """
        Read a timeline file once.

        Parameters
        ----------
        path : str or Path
            File written by build_site_conditions.
        config : SiteConditionsConfig, optional
            Source of each truth quantity. Defaults to SiteConditionsConfig().

        Returns
        -------
        SiteConditionsTimeline
            The loaded timeline.
        """
        with np.load(path) as f:
            metadata = json.loads(f["metadata"].item())
            measurements = pd.DataFrame(f["measurements"])
        return cls(measurements, metadata, config or SiteConditionsConfig())

    def night(self, night: str | date | pd.Timestamp) -> NightConditions:
        """
        Site conditions of one night.

        Parameters
        ----------
        night : str, date, or pd.Timestamp
            Night date (evening), as preprocess_fits defines it.

        Returns
        -------
        NightConditions
            The night's conditions.
        """
        return NightConditions(self._by_night[pd.Timestamp(night)], self.metadata, self._config)
