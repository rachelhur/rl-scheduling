from pathlib import Path
from skybright.skybright import MoonSkyModel
from skyway.math import units
from astropy.time import Time
import numpy as np
from configparser import ConfigParser
from numpy.typing import ArrayLike

from skyway.configs.paths import DECAM_SKY_CONFIG


def estimate_sky_brightness(time, ra, dec, band, config_path=None):
    """
    Calculate the sky brightness at a particular time, sky location, and band. Wraps the
    MoonSkyModel from the skybright package.

    Arguments
    ---------
    time : float or list-like of float
        Time (Unix timestamp, in UTC) at which to define observer.
    ra, dec : float or list-like of float
        Right ascension and declination in radians of the target position(s).
    band : str or list-like of str
        Name of filter (e.g., 'u', 'g', 'r', 'i', 'z', 'Y').
    config_path : str or Path, optional
        Path to the sky brightness configuration file. If not provided, uses the default
        'decam_sky.conf' under 'skyway/blanco/'.

    Returns
    -------
    float or np.ndarray of float
        Sky brightness in units of mag/arcsec^2.
    """
    # check for scalar inputs to preserve output shape
    scalar_input = np.all([np.ndim(x) == 0 for x in [time, ra, dec, band]])

    # parse config file
    if config_path is None:
        config_path = DECAM_SKY_CONFIG
    else:
        config_path = Path(config_path)
    model_config = ConfigParser()
    model_config.read(str(config_path))

    # initiate sky brightness model with chosen model values
    sky_model = MoonSkyModel(model_config)

    # compute sky brightness
    brightness = sky_model(
        mjd=Time(time, format="unix").mjd,
        ra_deg=np.asarray(ra) / units.deg,
        decl_deg=np.asarray(dec) / units.deg,
        band=band,
    )  # * units.mag / units.arcsec**2
    return np.squeeze(brightness) if scalar_input else brightness


def read_sky_config(key: str, config_path: str | Path | None = None) -> dict[str, float]:
    """
    Read one per-band parameter row out of the sky brightness configuration.

    Parameters
    ----------
    key : str
        Name of the parameter row ('k', 'm_zen', 'h', ...).
    config_path : str or Path, optional
        Path to the sky brightness configuration file. If not provided, uses the default
        'decam_sky.conf'.

    Returns
    -------
    dict of str to float
        Parameter value keyed by band name.
    """
    config_path = DECAM_SKY_CONFIG if config_path is None else Path(config_path)
    config = ConfigParser()
    config.read(str(config_path))

    filters = config.get("sky", "filters").split()
    values = [float(x) for x in config.get("sky", key).split()]
    return dict(zip(filters, values))


def modelled_sky_excess(time: ArrayLike, ra: ArrayLike, dec: ArrayLike, band: str | ArrayLike,
                        config_path: str | Path | None = None) -> float | np.ndarray:
    """
    Modelled counterpart of the 'qc_sky' column: the sky surface brightness from
    estimate_sky_brightness() as an excess over the band's zenith dark sky 'm_zen':

        sky_excess = m_zen - m_sky

    Parameters
    ----------
    time : float or list-like of float
        Time (Unix timestamp, in UTC) of the observation.
    ra, dec : float or list-like of float
        Right ascension and declination of the pointing (in radians).
    band : str or list-like of str
        Observed filter ('g', 'r', 'i', 'z', or 'Y').
    config_path : str or Path, optional
        Path to the sky brightness configuration file. If not provided, uses the default
        'decam_sky.conf'.

    Returns
    -------
    float or np.ndarray of float
        Sky surface brightness relative to the fiducial dark sky (in mag), positive for a
        brighter sky.
    """
    m_zen = read_sky_config("m_zen", config_path)
    m_zen = np.asarray([m_zen[b] for b in np.atleast_1d(band)], dtype=float)
    m_zen = m_zen.item() if np.ndim(band) == 0 else m_zen
    return m_zen - np.asarray(estimate_sky_brightness(time, ra, dec, band, config_path), dtype=float)
