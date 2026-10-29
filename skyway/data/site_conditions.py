"""Site-conditions/weather timeline: the true weather conditions for the online-RL simulator.

The build step converts each valid-qc DECam exposure into site conditions with all pointing
dependence removed, then writes them to one file:

    seeing  = zenith i-band atmospheric seeing, instrument term removed (convert_seeing)
    sky_res = qc_sky - modelled_sky_excess(t, ra, dec, band)
    cloud_c = qc_cloud - k_b (X - 1),    measured attenuation - clean-air extinction

The file also holds the night's gaps. There are two types of gaps:
    (1) exposure gaps (no on-sky exposure) or
    (2) quality-control (QC) gaps (on-sky exposures but no qc measurements).

The loaded timeline re-projects them to the observed conditions (qc_fwhm, qc_sky, qc_cloud) of any
exposure at time t, pointing (ra, dec, el), and band b, and evaluates the DES-DM teff of those.
Interpolation stays inside the segments between skipped gaps. Seeing and cloud are pooled across
bands; the sky residual is interpolated per band (PerBandSkyInterpolator) and added to the sky model at the
target pointing and band.

Known biases, not corrected:
    - the sky residual's spatial term (about 0.023 mag at 1-3 deg, 0.06 mag at 10-30 deg) is not
      modelled.
    - qc_cloud on clear nights sits about 0.1 mag low from 2013-11 to 2014-09, so cloud_c does too.
"""

import json
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, Iterator, Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from pydantic import BaseModel

from skyway.configs.constants import ZENITH_EL
from skyway.data.features.glob_features import get_night_boundaries
from skyway.data.held_out_blocks import HELD_OUT_BLOCKS
from skyway.data_quality.seeing import convert_seeing
from skyway.data_quality.sky_brightness import modelled_sky_excess
from skyway.data_quality.sky_transmission import airmass, extinction_coefficient
from skyway.data_quality.teff import _QC_SKY_EPOCH_START, teff_from_qc, valid_qc
from skyway.ephemerides.ephemerides import equatorial_to_galactic
from skyway.math import units
from skyway.survey.profiles import DES

__all__ = [
    "build_site_conditions",
    "SiteConditionsTables",
    "SiteConditionsConfig",
    "INTERPOLATORS",
    "QC_GAP_RULES",
    "SKY_INTERPOLATORS",
    "ObservedConditions",
    "NightConditions",
    "SiteConditionsTimeline",
]

_BANDS = ["g", "r", "i", "z", "Y"]

# Smallest |galactic latitude| of a kept measurement
_MIN_ABS_B = 5.0 * units.deg


class SiteConditionsTables(NamedTuple):
    """
    Tables written to the timeline file.

    Parameters
    ----------
    measurements : pd.DataFrame
        One row per measurement: 'expnum', 'night', 't_mid' (exposure midpoint, Unix s), 'band',
        'seeing' (radians), 'sky_res' (mag), 'cloud_c' (mag), 'program_code' (index into the
        metadata's 'programs' list of [propid, program] pairs).
    gaps : pd.DataFrame
        One row per gap: 'night', 'start' and 'end' (Unix s), 'kind' ('exposure' or 'qc'), and
        'position' ('head', 'interior', 'tail', or 'whole').
    """

    measurements: pd.DataFrame
    gaps: pd.DataFrame


def _split_gap(g0: float, g1: float, start: np.ndarray, end: np.ndarray,
               gap_threshold: float) -> list[tuple[float, float, str]]:
    """
    Split one gap into exposure-gap and QC-gap spans.

    Dead stretches longer than gap_threshold between the on-sky exposures inside the gap are
    exposure gaps; the spans between them are QC gaps.

    Parameters
    ----------
    g0, g1 : float
        Gap bounds (Unix s).
    start, end : np.ndarray
        Start and end of the night's on-sky exposures that are not kept measurements (Unix s).
    gap_threshold : float
        Shortest dead stretch that is an exposure gap (in s).

    Returns
    -------
    list of (float, float, str)
        (start, end, kind) of each span, in time order, covering [g0, g1].
    """
    inside = (end > g0) & (start < g1)
    order = np.argsort(start[inside])
    e0 = np.clip(start[inside][order], g0, g1) # exposure start time
    e1 = np.maximum.accumulate(np.clip(end[inside][order], g0, g1))
    dead0, dead1 = np.insert(e1, 0, g0), np.append(e0, g1)
    is_dead = dead1 - dead0 > gap_threshold

    spans, t = [], g0
    for a, b in zip(dead0[is_dead], dead1[is_dead]):
        if a > t:
            spans.append((t, a, "qc"))
        spans.append((a, b, "exposure"))
        t = b
    if t < g1:
        spans.append((t, g1, "qc"))
    return spans


def _find_gaps(on_sky: pd.DataFrame, kept: np.ndarray, gap_threshold: float,
               sun_el_limit: float) -> pd.DataFrame:
    """
    Find each night's gaps longer than gap_threshold between kept measurements.

    A gap runs from a kept exposure's end to the next kept exposure's start, or from or to the
    night's bound, the time the sun crosses sun_el_limit.

    Parameters
    ----------
    on_sky : pd.DataFrame
        On-sky exposures, with 'night', 'timestamp' (start, Unix s), and 'exptime' (s).
    kept : np.ndarray of bool
        Whether each on-sky exposure is a kept measurement.
    gap_threshold : float
        Shortest gap (in s).
    sun_el_limit : float
        Sun elevation of the night's bounds (in degrees).

    Returns
    -------
    pd.DataFrame
        Gap table: 'night', 'start', 'end', 'kind', 'position'.
    """
    on_sky = on_sky.assign(night=pd.to_datetime(on_sky["night"]), kept=kept,
                           start=on_sky["timestamp"].to_numpy(dtype=float),
                           end=on_sky["timestamp"].to_numpy(dtype=float) + on_sky["exptime"].to_numpy(dtype=float))
    rows = []
    for night, nd in on_sky.groupby("night"):
        dusk, dawn = get_night_boundaries(night.date(), sun_el_limit)
        k = nd[nd["kept"]].sort_values("start")
        g1 = np.append(np.clip(k["start"].to_numpy(), dusk, dawn), dawn)
        g0 = np.maximum.accumulate(np.insert(np.clip(k["end"].to_numpy(), dusk, dawn), 0, dusk))
        others = nd[~nd["kept"]]
        for a, b in zip(g0[g1 - g0 > gap_threshold], g1[g1 - g0 > gap_threshold]):
            position = {(True, True): "whole", (True, False): "head", (False, True): "tail",
                        (False, False): "interior"}[(a == dusk, b == dawn)]
            rows += [(night, s, e, kind, position) for s, e, kind in _split_gap(
                a, b, others["start"].to_numpy(), others["end"].to_numpy(), gap_threshold)]
    gaps = pd.DataFrame(rows, columns=["night", "start", "end", "kind", "position"])
    return gaps.astype({"night": "datetime64[ns]", "start": float, "end": float})


def build_site_conditions(
    df: pd.DataFrame,
    path: str | Path,
    source_fits: str = "",
    instrument_fwhm: float = DES.telescope.parameters.instrument_fwhm_arcsec * units.arcsec,
    wavelength_exponent: float = DES.telescope.parameters.seeing_wavelength_exponent,
    config_path: str | Path | None = None,
    gap_threshold: float = 30.0 * 60.0,
    sun_el_limit: float = DES.sun_el_limit,
) -> SiteConditionsTables:
    """
    Convert exposures to site-conditions measurements, find the gaps between them, and write both
    to the timeline file.

    Keeps exposures that pass valid_qc (early epoch excluded), are in grizY, lie at |b| >= 5 deg,
    and have qc_fwhm above instrument_fwhm, so that the seeing conversion is defined. Every other
    on-sky exposure (exptime > 0) from the early epoch's end on counts as an on-sky exposure inside
    a gap.

    Parameters
    ----------
    df : pd.DataFrame
        Exposure table in the skyway.data.preprocessing.preprocess_fits schema, with 'expnum',
        'night', 'timestamp', 'exptime', 'filter', 'ra', 'dec', 'zd' (degrees), 'qc_fwhm'
        (arcsec), 'qc_sky', 'qc_cloud', 'propid', and 'program'.
    path : str or Path
        Timeline file to write.
    source_fits : str
        Name of the FITS file df was read from, recorded in the file metadata.
    instrument_fwhm : float
        Instrument term removed from qc_fwhm in quadrature (in radians). The loaded timeline adds
        the same term back.
    wavelength_exponent : float
        Wavelength exponent of the atmospheric seeing in the conversion to the i band. The loaded
        timeline converts back with the same exponent.
    config_path : str or Path, optional
        Sky brightness configuration file holding the sky model and k_b. Defaults to
        'decam_sky.conf'.
    gap_threshold : float
        Shortest gap, and shortest dead stretch inside a gap that is an exposure gap (in s).
    sun_el_limit : float
        Sun elevation of the night's bounds (in degrees). Defaults to the DES survey profile's
        sun limit.

    Returns
    -------
    SiteConditionsTables
        The measurements table and the gap table.
    """
    on_sky = df[(df["exptime"].to_numpy(dtype=float) > 0)
                & (pd.to_datetime(df["night"]).to_numpy() >= np.datetime64(_QC_SKY_EPOCH_START))]
    band = df["filter"].astype(str)
    ra = df["ra"].to_numpy(dtype=float) * units.deg
    dec = df["dec"].to_numpy(dtype=float) * units.deg
    _, gal_b = equatorial_to_galactic(ra, dec)
    keep = valid_qc(df) & np.isin(band, _BANDS) & (np.abs(gal_b) >= _MIN_ABS_B)
    df, band, ra, dec = df[keep], band[keep], ra[keep], dec[keep]

    el = ZENITH_EL - df["zd"].to_numpy(dtype=float) * units.deg
    t_mid = df["timestamp"].to_numpy(dtype=float) + df["exptime"].to_numpy(dtype=float) / 2
    k_b = {b: extinction_coefficient(b, config_path) for b in _BANDS}
    program_code, programs = pd.factorize(pd.MultiIndex.from_arrays(
        [df["propid"].astype(str).str.strip(), df["program"].astype(str).str.strip()]))

    measurements = pd.DataFrame({
        "expnum": df["expnum"].to_numpy(dtype=np.int64),
        "night": pd.to_datetime(df["night"]).to_numpy(), # .astype("datetime64[D]"),
        "t_mid": t_mid,
        "band": band,
        "seeing": convert_seeing(
            df["qc_fwhm"].to_numpy(dtype=float) * units.arcsec, to_band="i", to_el=ZENITH_EL,
            to_instrument=0.0, from_band=band, from_el=el, from_instrument=instrument_fwhm,
            wavelength_exponent=wavelength_exponent,
        ),
        "sky_res": df["qc_sky"].to_numpy(dtype=float) - modelled_sky_excess(t_mid, ra, dec, band, config_path),
        "cloud_c": df["qc_cloud"].to_numpy(dtype=float) - np.array([k_b[b] for b in band]) * (airmass(el) - 1.0),
        "program_code": program_code.astype(np.int16),
    })
    measurements = measurements[np.isfinite(measurements["seeing"])].sort_values("t_mid", ignore_index=True)
    gaps = _find_gaps(on_sky, on_sky["expnum"].isin(measurements["expnum"]).to_numpy(), gap_threshold, sun_el_limit)

    metadata = {
        "build_date": date.today().isoformat(),
        "source_fits": source_fits,
        "instrument_fwhm": instrument_fwhm,
        "wavelength_exponent": wavelength_exponent,
        "k_b": k_b,
        "gap_threshold": gap_threshold,
        "sun_el_limit": sun_el_limit,
        "config_path": None if config_path is None else str(config_path),
        "programs": [list(p) for p in programs],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        metadata=np.array(json.dumps(metadata)),
        measurements=measurements.to_records(index=False, column_dtypes={"band": "U1"}),
        gaps=gaps.to_records(index=False, column_dtypes={"kind": "U8", "position": "U8"}),
    )
    return SiteConditionsTables(measurements, gaps)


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


def skip_every_qc_gap(gap: tuple) -> Literal["skip", "bridge"]:
    """
    Skip every QC gap.

    Parameters
    ----------
    gap : tuple
        Gap row (from DataFrame.itertuples) with fields night, start, end, kind, and position.

    Returns
    -------
    {'skip', 'bridge'}
        Always 'skip'.
    """
    return "skip"


# QC-gap rules, (gap row) -> 'skip' | 'bridge', by config name
QC_GAP_RULES = {"skip": skip_every_qc_gap}

# Longest distance to a same-band measurement at which the sky residual is read from that band (in s)
_SAME_BAND_WINDOW = 3600.0


class PerBandSkyInterpolator:
    """
    Sky residual of band b.

    If the nearest band-b measurement lies within _SAME_BAND_WINDOW of t_mid, interpolates linearly
    between the band-b measurements on either side of t, holding the one side that exists.
    Otherwise interpolates linearly over all bands' residuals, band b included, and adds the
    band's offset o_b.

        o_b = median over band-b measurements of (sky_res - linear interpolation of the other
              bands' residuals in the same segment)

    o_b is 0 for a band without a fitting measurement beside another band's.

    Parameters
    ----------
    segments : iterable of pd.DataFrame
        Measurements of each segment of the fitting nights, with 't_mid' (sorted), 'band', and
        'sky_res'.

    Attributes
    ----------
    offsets : dict of str to float
        o_b per band (in mag).
    """

    def __init__(self, segments: Iterable[pd.DataFrame]) -> None:
        diffs = {}
        for seg in segments:
            t_mid, band, v = seg["t_mid"].to_numpy(), seg["band"].to_numpy(), seg["sky_res"].to_numpy()
            for b in np.unique(band):
                is_band = band == b
                if (~is_band).any():
                    diffs.setdefault(b, []).append(v[is_band] - np.interp(t_mid[is_band], t_mid[~is_band], v[~is_band]))
        self.offsets = {b: float(np.median(np.concatenate(d))) for b, d in diffs.items()}

    def __call__(self, t_band: np.ndarray, v_band: np.ndarray, t_all: np.ndarray, v_all: np.ndarray,
                 t_query: np.ndarray, band: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolate band b's sky residual at the query times from one segment's measurements.

        Parameters
        ----------
        t_band, v_band : np.ndarray
            Times (Unix s, sorted) and sky residuals (mag) of the segment's band-b measurements.
        t_all, v_all : np.ndarray
            Times (Unix s, sorted) and sky residuals (mag) of the segment's measurements in all bands.
        t_query : np.ndarray
            Query times (Unix s).
        band : str
            Band b.

        Returns
        -------
        value : np.ndarray
            Sky residual (in mag).
        sd : np.ndarray
            Predictive standard deviation, NaN under this interpolator.
        distance_min : np.ndarray
            Minutes to the nearest band-b measurement, inf if the segment has none.
        """
        distance = np.abs(t_query[:, None] - t_band[None, :]).min(axis=1, initial=np.inf)
        value = np.interp(t_query, t_all, v_all) + self.offsets.get(band, 0.0)
        near = distance <= _SAME_BAND_WINDOW
        if near.any():
            value[near] = np.interp(t_query[near], t_band, v_band)
        return value, np.full_like(t_query, np.nan), distance / 60.0


# Sky interpolators, by config name. Each is built at load from the fitting segments and called as
# (t_band, v_band, t_all, v_all, t_query, band) -> (value, sd or NaN, distance_min)
SKY_INTERPOLATORS = {"per_band": PerBandSkyInterpolator}


class SiteConditionsConfig(BaseModel):
    """
    Source of each truth quantity and the components of the loaded timeline.

    Parameters
    ----------
    interpolator : str
        Name in INTERPOLATORS of the pooled interpolator for seeing and cloud.
    qc_gap_rule : str
        Name in QC_GAP_RULES of the rule that skips or bridges each QC gap. Exposure gaps are
        always skipped.
    seeing_source : {'timeline', 'nominal'}
        Interpolate seeing from the timeline, or use nominal_seeing.
    nominal_seeing : float
        Zenith i-band atmospheric seeing used when seeing_source is 'nominal' (in radians).
    sky_interpolator : str
        Name in SKY_INTERPOLATORS of the interpolator of each band's sky residual.
    sky_fit_exclude : list of (date, date)
        Night ranges, inclusive, left out of the sky interpolator's fit. All other nights are
        fitting nights. Defaults to the held-out blocks.
    sky_source : {'timeline', 'model', 'nominal'}
        Add the interpolated sky residual to the sky model, use the sky model alone, or use
        nominal_sky as qc_sky.
    nominal_sky : float
        qc_sky used when sky_source is 'nominal' (in mag).
    cloud_source : {'timeline', 'nominal'}
        Interpolate the cloud c from the timeline, or use nominal_cloud.
    nominal_cloud : float
        Cloud c used when cloud_source is 'nominal' (in mag), re-projected as c + k_b (X - 1).
    """

    interpolator: str = "linear"
    qc_gap_rule: str = "skip"
    seeing_source: Literal["timeline", "nominal"] = "timeline"
    nominal_seeing: float = 0.9 * units.arcsec
    sky_interpolator: str = "per_band"
    sky_fit_exclude: list[tuple[date, date]] = [(b.first, b.last) for b in HELD_OUT_BLOCKS]
    sky_source: Literal["timeline", "model", "nominal"] = "timeline"
    nominal_sky: float = 0.0
    cloud_source: Literal["timeline", "nominal"] = "timeline"
    nominal_cloud: float = 0.0


def _skipped_spans(gaps: pd.DataFrame) -> np.ndarray:
    """
    Skipped spans of one night, adjacent skipped gaps merged.

    Parameters
    ----------
    gaps : pd.DataFrame
        The night's gaps, sorted by 'start', with 'start', 'end', and 'decision'.

    Returns
    -------
    np.ndarray
        (n_spans, 2) array of span [start, end) (Unix s), sorted.
    """
    spans = []
    for g in gaps[gaps["decision"] == "skip"].itertuples():
        if spans and spans[-1][1] == g.start:
            spans[-1][1] = g.end
        else:
            spans.append([g.start, g.end])
    return np.array(spans, dtype=float).reshape(-1, 2)


def _segment_index(skipped: np.ndarray, t: ArrayLike) -> np.ndarray:
    """
    Segment of each time: the number of skipped spans that end at or before it.

    Parameters
    ----------
    skipped : np.ndarray
        (n_spans, 2) array of skipped span [start, end) (Unix s), sorted, from _skipped_spans.
    t : array-like of float
        Times (Unix s).

    Returns
    -------
    np.ndarray of int
        Segment index of each time; a time inside a skipped span gets the segment after it.
    """
    return np.searchsorted(skipped[:, 1], t, side="right")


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
    sky_distance_min : np.ndarray
        Minutes to the nearest same-band sky measurement in the query's segment, from the gap's
        start inside a skipped gap; inf if none and NaN unless sky_source is 'timeline'.
    sky_sd : np.ndarray
        Predictive standard deviation of qc_sky (in mag), NaN if the sky interpolator gives none.
    """

    qc_fwhm: np.ndarray
    qc_sky: np.ndarray
    qc_cloud: np.ndarray
    sky_distance_min: np.ndarray
    sky_sd: np.ndarray


class NightConditions:
    """
    Site conditions of one night, queried as observed conditions at any exposure.

    Parameters
    ----------
    measurements : pd.DataFrame
        The night's rows of the measurements table, sorted by 't_mid'.
    gaps : pd.DataFrame
        The night's rows of the gap table, sorted by 'start', with the 'decision' ('skip' or
        'bridge') of each gap.
    metadata : dict
        File metadata, holding the 'instrument_fwhm', 'wavelength_exponent', 'k_b', and sky
        'config_path' the measurements were built with.
    config : SiteConditionsConfig
        Source of each truth quantity.
    interpolate : callable
        Pooled interpolator for seeing and cloud, (t_meas, v_meas, t_query) -> v_query.
    interpolate_sky : callable
        Sky interpolator, (t_band, v_band, t_all, v_all, t_query, band) -> (value, sd, distance_min).

    Attributes
    ----------
    gaps : pd.DataFrame
        The night's gaps: 'night', 'start', 'end', 'kind', 'position', and 'decision'.
    """

    def __init__(self, measurements: pd.DataFrame, gaps: pd.DataFrame, metadata: dict,
                 config: SiteConditionsConfig, interpolate: Callable, interpolate_sky: Callable):
        self.gaps = gaps.reset_index(drop=True)
        self._t = measurements["t_mid"].to_numpy()
        self._seeing = measurements["seeing"].to_numpy()
        self._cloud_c = measurements["cloud_c"].to_numpy()
        self._band = measurements["band"].to_numpy()
        self._sky_res = measurements["sky_res"].to_numpy()
        self._instrument_fwhm = metadata["instrument_fwhm"]
        self._wavelength_exponent = metadata["wavelength_exponent"]
        self._k_b = metadata["k_b"]
        self._sky_config_path = metadata.get("config_path")
        self._config = config
        self._interpolate = interpolate
        self._interpolate_sky = interpolate_sky

        self._skipped = _skipped_spans(self.gaps)
        self._segment = _segment_index(self._skipped, self._t)

    def skip_to(self, t: float) -> float | None:
        """
        Time to jump the clock to from t.

        Parameters
        ----------
        t : float
            Time (Unix s).

        Returns
        -------
        float or None
            End of the skipped gap containing t, or None if t is outside every skipped gap.
        """
        k = _segment_index(self._skipped, t)
        if k < len(self._skipped) and self._skipped[k, 0] <= t:
            return float(self._skipped[k, 1])
        return None

    def _query_segments(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Segment of each query time, and the time it reads its segment at.

        A query inside a skipped gap reads the segment before the gap at the gap's start.

        Parameters
        ----------
        t : np.ndarray
            Query times (Unix s).

        Returns
        -------
        segment : np.ndarray of int
            Segment index of each query.
        t_read : np.ndarray
            Query times, moved back to the gap's start inside a skipped gap (Unix s).
        """
        segment = _segment_index(self._skipped, t)
        return segment, np.minimum(t, np.append(self._skipped[:, 0], np.inf)[segment])

    def _in_segments(self, v_meas: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Interpolate measured values using only the measurements of each query's segment.

        Parameters
        ----------
        v_meas : np.ndarray
            Measured values, one per measurement.
        t : np.ndarray
            Query times (Unix s).

        Returns
        -------
        np.ndarray
            Interpolated values, NaN where the segment holds no measurement.
        """
        segment, t = self._query_segments(t)
        v = np.full_like(t, np.nan)
        for s in np.unique(segment):
            meas, query = self._segment == s, segment == s
            if meas.any():
                v[query] = self._interpolate(self._t[meas], v_meas[meas], t[query])
        return v

    def _sky_in_segments(self, t: np.ndarray, band: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolate the sky residual using only the measurements of each query's segment.

        Parameters
        ----------
        t : np.ndarray
            Query times (Unix s).
        band : np.ndarray of str
            Query bands.

        Returns
        -------
        value : np.ndarray
            Sky residual (in mag), NaN where the segment holds no measurement.
        sd : np.ndarray
            Predictive standard deviation (in mag), NaN if the interpolator gives none.
        distance_min : np.ndarray
            Minutes to the nearest same-band measurement in the segment, inf if none.
        """
        segment, t = self._query_segments(t)
        value, sd, distance = np.full_like(t, np.nan), np.full_like(t, np.nan), np.full_like(t, np.inf)
        for s in np.unique(segment):
            meas = self._segment == s
            if not meas.any():
                continue
            for b in np.unique(band[segment == s]):
                query, own = (segment == s) & (band == b), meas & (self._band == b)
                value[query], sd[query], distance[query] = self._interpolate_sky(
                    self._t[own], self._sky_res[own], self._t[meas], self._sky_res[meas], t[query], b)
        return value, sd, distance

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
            qc_fwhm, qc_sky, qc_cloud, sky_distance_min, and sky_sd, one per exposure.
        """
        t = np.asarray(t, dtype=float)
        ra = np.asarray(ra, dtype=float)
        dec = np.asarray(dec, dtype=float)
        el = np.asarray(el, dtype=float)
        band = np.asarray(band)
        cfg = self._config
        if cfg.seeing_source == "timeline":
            seeing = self._in_segments(self._seeing, t)
        else:
            seeing = np.full_like(t, cfg.nominal_seeing)
        qc_fwhm = convert_seeing(seeing, to_band=band, to_el=el, to_instrument=self._instrument_fwhm,
                                 from_band="i", from_el=ZENITH_EL, from_instrument=0.0,
                                 wavelength_exponent=self._wavelength_exponent)
        sky_sd, sky_distance = np.full_like(t, np.nan), np.full_like(t, np.nan)
        if cfg.sky_source == "nominal":
            qc_sky = np.full_like(t, cfg.nominal_sky)
        else:
            qc_sky = modelled_sky_excess(t, ra, dec, band, self._sky_config_path)
        if cfg.sky_source == "timeline":
            sky_res, sky_sd, sky_distance = self._sky_in_segments(t, band)
            qc_sky = qc_sky + sky_res
        if cfg.cloud_source == "timeline":
            cloud_c = self._in_segments(self._cloud_c, t)
        else:
            cloud_c = np.full_like(t, cfg.nominal_cloud)
        qc_cloud = cloud_c + np.array([self._k_b[b] for b in np.atleast_1d(band)]) * (airmass(el) - 1.0)
        return ObservedConditions(qc_fwhm, qc_sky, qc_cloud, sky_distance, sky_sd)

    def teff(self, t: ArrayLike, ra: ArrayLike, dec: ArrayLike, el: ArrayLike, band: ArrayLike) -> np.ndarray:
        """
        Truth DES-DM teff of exposures, evaluated on their observed conditions.

            teff = 10 ** (-0.8 max(qc_cloud - 0.2, 0)) (fwhm_fid(b) / qc_fwhm) ** 2 10 ** (-0.4 qc_sky)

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
            Teff, one per exposure.
        """
        band = np.asarray(band)
        observed = self.observed(t, ra, dec, el, band)
        return teff_from_qc(observed.qc_fwhm, observed.qc_sky, observed.qc_cloud, band)


class SiteConditionsTimeline:
    """
    Site-conditions timeline loaded from the file written by build_site_conditions.

    Parameters
    ----------
    measurements : pd.DataFrame
        Measurements table, sorted by 't_mid'.
    gaps : pd.DataFrame
        Gap table, sorted by 'start'.
    metadata : dict
        File metadata.
    config : SiteConditionsConfig
        Source of each truth quantity and the components to use.
    """

    def __init__(self, measurements: pd.DataFrame, gaps: pd.DataFrame, metadata: dict,
                 config: SiteConditionsConfig):
        self.metadata = metadata
        self._config = config
        self._interpolate = INTERPOLATORS[config.interpolator]
        qc_gap_rule = QC_GAP_RULES[config.qc_gap_rule]
        gaps = gaps.assign(decision=[qc_gap_rule(g) if g.kind == "qc" else "skip"
                                     for g in gaps.itertuples(index=False)])
        self._by_night = dict(tuple(measurements.groupby("night", sort=False)))
        self._gaps_by_night = dict(tuple(gaps.sort_values("start").groupby("night", sort=False)))
        self._no_measurements, self._no_gaps = measurements.iloc[:0], gaps.iloc[:0]
        self._interpolate_sky = SKY_INTERPOLATORS[config.sky_interpolator](self._fitting_segments())

    def _fitting_segments(self) -> Iterator[pd.DataFrame]:
        """
        Measurements of each segment between skipped gaps on the fitting nights.

        Yields
        ------
        pd.DataFrame
            One segment's measurements, sorted by 't_mid'.
        """
        excluded = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in self._config.sky_fit_exclude]
        for night, m in self._by_night.items():
            if any(a <= night <= b for a, b in excluded):
                continue
            skipped = _skipped_spans(self._gaps_by_night.get(night, self._no_gaps))
            yield from (seg for _, seg in m.groupby(_segment_index(skipped, m["t_mid"])))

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
            gaps = pd.DataFrame(f["gaps"])
        return cls(measurements, gaps, metadata, config or SiteConditionsConfig())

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

        Raises
        ------
        KeyError
            If the night has no on-sky exposure in the timeline.
        """
        night = pd.Timestamp(night)
        if night not in self._by_night and night not in self._gaps_by_night:
            raise KeyError(night)
        return NightConditions(self._by_night.get(night, self._no_measurements),
                               self._gaps_by_night.get(night, self._no_gaps),
                               self.metadata, self._config, self._interpolate, self._interpolate_sky)
