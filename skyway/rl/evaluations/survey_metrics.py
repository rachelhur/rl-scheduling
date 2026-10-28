"""Closed-loop degradation and survey depth against the DES record.

Scores offline policy rollouts on effective exposure time (t_eff) under the
weather DES actually observed on the same nights, and builds the two headline
diagnostics of the ML4PS paper (``ml4ps/main_plot_v1.py`` panel a and
``ml4ps/depth_map.py`` panel b):

* closed-loop degradation: the policy's fractional t_eff deficit relative to
  the DES expert, per fraction of the night;
* depth vs. uniformity: mean accumulated depth per footprint field against its
  fractional RMS variation, one point per scheduler. Depth counts t_eff * T_exp / 90 s
  per exposure by default (nominal exposures); `weight_exptime=False` gives the ml4ps
  per-exposure t_eff.

The arithmetic mirrors the paper scripts so the two agree to floating-point
tolerance on the policy and expert rows. The ``random`` and ``min_slew``
heuristic references observe during each night's DES window.

Typical entry point::

    record = load_des_record(fits_path, nights)
    scored, drops = score_schedulers({'BC': rollout}, record, lookups)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skyway.configs.experiment_schema import ActionConstraints, ExperimentConfig
from skyway.configs.paths import OfflineRunPaths, workspace
from skyway.data.lookup_tables import LookupTables
from skyway.data.preprocessing import load_and_process_historic_data, preprocess_fits
from skyway.data.rewards import NOMINAL_EXPTIME
from skyway.data_quality import teff_des_qc as des_qc
from skyway.data_quality.seeing import convert_seeing
from skyway.data_quality.teff import _INSTRUMENT_FWHM, predict_teff
from skyway.ephemerides import ephemerides
from skyway.io.file_io import read_schedule_csv
from skyway.math import units
from skyway.math.geometry import angular_separation, blanco_slew_time
from skyway.rl.evaluations.helpers import calc_airmass, calc_slew_distance
from skyway.rl.evaluations.plotters import PlotStyle

if TYPE_CHECKING:
    from skyway.rl.evaluations.evaluator import MultiStepEvaluator

import logging
logger = logging.getLogger(__name__)

# Paper defaults (ml4ps/config.py, ml4ps/main_plot_v2.py)
MIN_TEFF = 0.02
MIN_EXPERT_EXPOSURES = 0
GAP_MINUTES = 6.5
N_NIGHT_BINS = 6
N_BOOT = 2000
BOOT_SEED = 0
SEED = 42
N_DRAWS = 10
FILTERS = "grizY"
HEURISTIC_RULES = ("random", "min_slew")
_ACTION_CONSTRAINTS = ActionConstraints()
MAX_AIRMASS = min(_ACTION_CONSTRAINTS.airmass_limit, _ACTION_CONSTRAINTS.airmass_failsafe)
# Clock advance for a heuristic decision that produced no exposure.
_WAIT_TICK_S = 90.0

EXPERT = "expert"
HEURISTIC_COLORS = {"random": "#777777", "min_slew": "#b07aa1"}
HEURISTIC_LABELS = {"random": "random", "min_slew": "min slew"}


# ------------------------------------------------------------------ #
# Inputs                                                             #
# ------------------------------------------------------------------ #

def resolve_fits_path(cfg: ExperimentConfig) -> Path:
    """DES FITS record for scoring: the config's data path, else the workspace copy.

    Parameters
    ----------
    cfg : ExperimentConfig
        Validated experiment config.

    Returns
    -------
    Path
        Existing FITS path; the choice is logged.
    """
    path = Path(cfg.data.path)
    if not path.exists():
        logger.info(f"Config FITS path {path} not found; using workspace copy.")
        path = workspace().des_fits
    logger.info(f"Scoring against DES record {path}")
    return path


def night_label(timestamps: np.ndarray) -> np.ndarray:
    """Noon-to-noon observing night of each timestamp.

    Parameters
    ----------
    timestamps : np.ndarray
        Unix timestamps in seconds.

    Returns
    -------
    np.ndarray
        `datetime.date` per timestamp.
    """
    return (pd.to_datetime(timestamps, unit="s", utc=True) - pd.Timedelta(hours=12)).date


def load_policy_rollout(nights_dir: Path, eval_metrics: dict) -> pd.DataFrame | None:
    """Policy exposures from the night CSVs listed in the evaluation manifest.

    Only episode 0 is read. Nights without a CSV (no real exposure) are absent.

    Parameters
    ----------
    nights_dir : Path
        Directory holding the per-night CSVs (``<eval_dir>/ms/nights``).
    eval_metrics : dict
        Loaded ``eval_metrics.pkl``.

    Returns
    -------
    pd.DataFrame or None
        Rows with `timestamp`, `field_id`, `bin_id`, `filter`, `filter_idx`;
        None when the run predates the manifest format or has no exposures.
    """
    episode = eval_metrics.get("ep-0", {})
    manifest = episode.get("manifest") if isinstance(episode, dict) else None
    if manifest is None:
        return None
    paths = sorted(nights_dir / Path(v).name for v in manifest.values() if v is not None)
    if not paths:
        return None
    out = pd.concat([read_schedule_csv(p) for p in paths],
                    ignore_index=True)
    out["field_id"] = pd.to_numeric(out["field_id"], errors="coerce")
    return out


def attach_pointing(df: pd.DataFrame, lookups: LookupTables) -> pd.DataFrame:
    """Add ra/dec, az/el, airmass, slew distance and night to a (field, time) schedule.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with `field_id` and `timestamp`.
    lookups : LookupTables
        Field positions in radians.

    Returns
    -------
    pd.DataFrame
        Copy with `ra`, `dec`, `az`, `el`, `airmass`, `slew_dist`, `night`.
    """
    out = df.copy()
    out["ra"] = lookups.fields.loc[out["field_id"], "ra"].to_numpy()
    out["dec"] = lookups.fields.loc[out["field_id"], "dec"].to_numpy()

    az = np.empty(len(out))  # [n_exp]
    el = np.empty(len(out))  # [n_exp]
    for i, (t, ra, dec) in enumerate(
        zip(out["timestamp"].to_numpy(), out["ra"].to_numpy(), out["dec"].to_numpy())
    ):
        az[i], el[i] = ephemerides.equatorial_to_topographic(ra=ra, dec=dec, time=float(t))
    out["az"], out["el"] = az, el
    out["airmass"] = calc_airmass(el)

    radecs = out[["ra", "dec"]].to_numpy()  # [n_exp, 2]
    slew = np.full(len(out), np.nan)
    if len(out) > 1:
        slew[1:] = calc_slew_distance(radecs[:-1], radecs[1:])
    out["slew_dist"] = slew
    out["night"] = night_label(out["timestamp"].to_numpy())
    return out


# ------------------------------------------------------------------ #
# Conditions and t_eff                                               #
# ------------------------------------------------------------------ #

def nightly_interp(t_src: np.ndarray, v_src: np.ndarray, night_src: np.ndarray,
                   t_dst: np.ndarray, night_dst: np.ndarray,
                   leave_one_out: bool = False) -> np.ndarray:
    """Interpolate a conditions series within each night, never across daytime.

    Parameters
    ----------
    t_src, v_src, night_src : np.ndarray
        Reference timestamps, values and night labels.
    t_dst, night_dst : np.ndarray
        Evaluation timestamps and night labels.
    leave_one_out : bool
        Drop any reference point at exactly the destination timestamp.

    Returns
    -------
    np.ndarray
        Interpolated values; NaN where a night has fewer than two references.
    """
    out = np.full(len(t_dst), np.nan)
    for nt in np.unique(night_dst):
        dm, sm = night_dst == nt, night_src == nt
        if sm.sum() < 2:
            continue
        ts, vs = t_src[sm], v_src[sm]
        order = np.argsort(ts)
        ts, vs = ts[order], vs[order]
        idx = np.flatnonzero(dm)
        if leave_one_out:
            for j, tt in enumerate(t_dst[dm]):
                keep = ts != tt
                if keep.sum() >= 2:
                    out[idx[j]] = np.interp(tt, ts[keep], vs[keep])
        else:
            out[idx] = np.interp(t_dst[dm], ts, vs)
    return out


class ConditionsSeries:
    """Observed seeing and sky excess on a set of nights, ready for interpolation.

    Built from every quality-passing DES exposure on those nights, not only the
    wide survey, so interpolation rarely spans long holes.
    """

    def __init__(self, raw: pd.DataFrame, nights: set):
        """Build the reference series.

        Parameters
        ----------
        raw : pd.DataFrame
            Output of `preprocess_fits` (degrees, with `night`).
        nights : set
            Nights to retain.
        """
        d = raw[raw["night"].isin(nights)].copy()
        d["filter"] = d["filter"].astype(str).str.strip()
        d = d[d["filter"].isin(list("ugrizY"))]
        d["el"] = np.pi / 2 - d["zd"].to_numpy() * units.deg
        d["ra"] = d["ra"].to_numpy() * units.deg
        d["dec"] = d["dec"].to_numpy() * units.deg

        d = d[des_qc.valid_qc(d, exclude_early_epoch=False)].sort_values("timestamp").reset_index(drop=True)

        self.n_exposures = len(d)
        self.t = d["timestamp"].to_numpy()
        self.night = d["night"].to_numpy()
        band, el = d["filter"].to_numpy(), d["el"].to_numpy()

        self.zenith_seeing_i = convert_seeing(
            d["qc_fwhm"].to_numpy() * units.arcsec, to_band="i", to_el=np.pi / 2,
            to_instrument=0.0, from_band=band, from_el=el,
            from_instrument=_INSTRUMENT_FWHM,
        )
        self.sky_offset = d["qc_sky"].to_numpy() - des_qc.modelled_sky_excess(
            self.t, d["ra"].to_numpy(), d["dec"].to_numpy(), band
        )

    def score(self, df: pd.DataFrame, leave_one_out: bool = False) -> np.ndarray:
        """Predicted t_eff per exposure, scored as photometric.

        Parameters
        ----------
        df : pd.DataFrame
            Frame with `timestamp`, `ra`, `dec`, `filter`, `el`, `night`.
        leave_one_out : bool
            True when scoring the exposures that built the reference series.

        Returns
        -------
        np.ndarray
            t_eff per row; NaN where conditions could not be interpolated.
        """
        t = df["timestamp"].to_numpy()
        night = df["night"].to_numpy()
        band = df["filter"].to_numpy()

        eps_i = nightly_interp(self.t, self.zenith_seeing_i, self.night, t, night, leave_one_out)
        offset = nightly_interp(self.t, self.sky_offset, self.night, t, night, leave_one_out)
        eps = convert_seeing(eps_i, to_band=band, to_el=np.pi / 2, to_instrument=0.0,
                             from_band="i", from_el=np.pi / 2, from_instrument=0.0)

        ra, dec = df["ra"].to_numpy(), df["dec"].to_numpy()
        return predict_teff(
            t, ra, dec, band, el=df["el"].to_numpy(), zenith_seeing=eps,
            sky_excess=des_qc.modelled_sky_excess(t, ra, dec, band) + offset,
            cloud=0.0, fwhm_ref=des_qc.fiducial_fwhm(band),
        )


@dataclass
class DESRecord:
    """DES wide-survey exposures and the conditions series for a set of nights.

    Parameters
    ----------
    historic : pd.DataFrame
        `load_and_process_historic_data` rows on those nights (radians).
    conditions : ConditionsSeries
        Reference series on the same nights.
    nights : set
        Evaluated nights the record was built for.
    """

    historic: pd.DataFrame
    conditions: ConditionsSeries
    nights: set


def load_des_record(fits_path: Path, nights: set) -> DESRecord:
    """Read the FITS record once and build the expert rows and conditions.

    Parameters
    ----------
    fits_path : Path
        DES exposure FITS file.
    nights : set
        Evaluated nights (`datetime.date`).

    Returns
    -------
    DESRecord
        Historic rows and conditions restricted to `nights`.
    """
    raw = preprocess_fits(fits_path)
    historic = load_and_process_historic_data(df=raw.copy())
    historic = historic[historic["night"].isin(nights)].reset_index(drop=True)
    missing = sorted(set(nights) - set(historic["night"]))
    if missing:
        logger.warning(f"{len(missing)} evaluated nights absent from the DES record: {missing}")
    return DESRecord(historic=historic, conditions=ConditionsSeries(raw, set(nights)),
                     nights=set(nights))


# ------------------------------------------------------------------ #
# Gaps                                                               #
# ------------------------------------------------------------------ #

def gap_edges(expert_times: np.ndarray, gap_minutes: float = GAP_MINUTES) -> list:
    """Observing gaps in one night's expert record.

    Parameters
    ----------
    expert_times : np.ndarray
        Expert exposure timestamps for one night.
    gap_minutes : float
        Inter-exposure interval above which a break counts as a gap.

    Returns
    -------
    list
        (start, end) timestamps of each gap.
    """
    t = np.sort(expert_times)
    if len(t) < 2:
        return []
    is_gap = np.diff(t) > gap_minutes * 60.0
    return [(float(a), float(b)) for a, b in zip(t[:-1][is_gap], t[1:][is_gap])]


def drop_gap_exposures(df: pd.DataFrame, gap_minutes: float = GAP_MINUTES) -> tuple[pd.DataFrame, dict]:
    """Remove non-expert exposures that fall strictly inside a DES observing gap.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format scored frame with `source`, `night`, `timestamp`.
    gap_minutes : float
        Break length that counts as a gap.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Frame without in-gap non-expert rows, and rows dropped per source.
    """
    out = df.reset_index(drop=True)
    expert = out[out["source"] == EXPERT]
    edges = {n: gap_edges(g["timestamp"].to_numpy(), gap_minutes)
             for n, g in expert.groupby("night")}
    drop = np.zeros(len(out), dtype=bool)
    for night, g in out[out["source"] != EXPERT].groupby("night"):
        t = g["timestamp"].to_numpy()
        hit = np.zeros(len(t), dtype=bool)
        for a, b in edges.get(night, []):
            hit |= (t > a) & (t < b)
        drop[g.index] = hit
    counts = out.loc[drop, "source"].value_counts().to_dict()
    return out[~drop].reset_index(drop=True), counts


# ------------------------------------------------------------------ #
# Heuristic references                                               #
# ------------------------------------------------------------------ #

def _remaining_at_night(target: np.ndarray, history: dict | None, night: date) -> np.ndarray:
    if history is None or night not in history:
        return target.astype(int).copy()
    return np.maximum(target.astype(int) - np.asarray(history[night], dtype=int), 0)


def _observable(el: np.ndarray, max_airmass: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        am = calc_airmass(el)
    return (el > 0) & np.isfinite(am) & (am < max_airmass)


def run_heuristic(windows: pd.DataFrame, lookups: LookupTables, rule: str,
                  seed: int, history: dict | None = None,
                  max_airmass: float = MAX_AIRMASS, filters: str = FILTERS) -> pd.DataFrame:
    """Schedule each night on its own clock, choosing pointings by a fixed rule.

    The band is drawn uniformly at each decision; `random` picks any observable
    field with remaining need, `min_slew` the nearest one (highest first).

    Parameters
    ----------
    windows : pd.DataFrame
        Frame with `timestamp`; each night runs from its first to last entry.
    lookups : LookupTables
        Field positions, visit targets and exposure times.
    rule : str
        `random` or `min_slew`.
    seed : int
        Seed for this realisation.
    history : dict or None
        Per-night cumulative visit snapshots seeding the remaining need.
    max_airmass : float
        Observability limit (strict).
    filters : str
        Band order matching the columns of `target_fidfilt_counts`.

    Returns
    -------
    pd.DataFrame
        Rows with `timestamp`, `filter`, `night`, `field_id`, `ra`, `dec`, `el`,
        `airmass`, `slew_dist`.
    """
    if rule not in HEURISTIC_RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {HEURISTIC_RULES}")

    rng = np.random.default_rng(seed)
    fids = lookups.fields.index.to_numpy()
    ra_all = lookups.fields["ra"].to_numpy()  # [n_fields]
    dec_all = lookups.fields["dec"].to_numpy()  # [n_fields]
    target = lookups.target_fidfilt_counts  # [n_fields, n_filters]
    bands = list(filters)

    work = windows.copy()
    work["night"] = night_label(work["timestamp"].to_numpy())
    out = []

    for night, g in work.sort_values("timestamp").groupby("night"):
        prev = None
        remaining = _remaining_at_night(target, history, night)  # [n_fields, n_filters]
        times = g["timestamp"].to_numpy(dtype=float)
        ts, night_end = float(times[0]), float(times[-1])

        while ts <= night_end:
            col = int(rng.integers(len(bands)))
            band = bands[col]

            _, el = ephemerides.equatorial_to_topographic(ra_all, dec_all, time=ts)
            ok = _observable(el, max_airmass) & (remaining[:, col] > 0)
            if not ok.any():
                ts += _WAIT_TICK_S
                continue
            idx = np.flatnonzero(ok)

            if rule == "random":
                pick = int(rng.choice(idx))
            elif prev is None:
                pick = int(idx[np.argmax(el[idx])])
            else:
                seps = angular_separation(prev, (ra_all[idx], dec_all[idx]))  # [n_candidates]
                pick = int(idx[np.argmin(seps)])

            cur = (ra_all[pick], dec_all[pick])
            slew = np.nan if prev is None else angular_separation(prev, cur)
            prev = cur
            remaining[pick, col] -= 1
            out.append({
                "timestamp": ts, "filter": band, "night": night,
                "field_id": int(fids[pick]), "ra": cur[0], "dec": cur[1],
                "el": float(el[pick]), "airmass": float(calc_airmass(el[pick])),
                "slew_dist": slew,
            })

            step_s = float(lookups.fidfilt_exptime[pick, col])
            step_s += 0.0 if np.isnan(slew) else blanco_slew_time(slew)
            ts += max(step_s, _WAIT_TICK_S)

    return pd.DataFrame(out)


def score_heuristics(windows: pd.DataFrame, lookups: LookupTables,
                     conditions: ConditionsSeries, history: dict | None = None,
                     n_draws: int = N_DRAWS, seed: int = SEED) -> pd.DataFrame:
    """Run every heuristic rule `n_draws` times and score its t_eff.

    Parameters
    ----------
    windows : pd.DataFrame
        Frame with `timestamp` bounding each night's observing window.
    lookups : LookupTables
        Lookup tables.
    conditions : ConditionsSeries
        Conditions on the same nights.
    history : dict or None
        Per-night cumulative visit snapshots.
    n_draws : int
        Realisations per rule; draw r uses `seed + r`.
    seed : int
        First seed.

    Returns
    -------
    pd.DataFrame
        Long-format rows with `source` (rule) and `draw`.
    """
    frames = []
    for draw in range(n_draws):
        for rule in HEURISTIC_RULES:
            df = run_heuristic(windows, lookups, rule, seed=seed + draw, history=history)
            df["teff"] = conditions.score(df, leave_one_out=False)
            df["source"] = rule
            df["draw"] = draw
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------ #
# Scoring every scheduler                                            #
# ------------------------------------------------------------------ #

@dataclass
class DropReport:
    """What was removed before the figures, per scheduler.

    Parameters
    ----------
    wait_only_nights : list
        Evaluated nights excluded because a policy took no exposure on them.
    gap : dict
        Exposures dropped inside DES observing gaps, per source.
    nan_teff : dict
        Exposures whose t_eff could not be interpolated, per source.
    expert_qc : int
        DES exposures removed by the quality and `MIN_TEFF` cuts.
    expert_no_field : int
        Kept DES exposures whose field has no lookup id.
    """

    wait_only_nights: list = field(default_factory=list)
    gap: dict = field(default_factory=dict)
    nan_teff: dict = field(default_factory=dict)
    expert_qc: int = 0
    expert_no_field: int = 0

    def log(self) -> None:
        """Write the report to the module logger."""
        logger.info(f"Excluded wait-only nights: {self.wait_only_nights}")
        logger.info(f"Dropped in DES gaps: {self.gap}")
        logger.info(f"Undefined t_eff (kept out of the figures): {self.nan_teff}")
        logger.info(f"DES exposures removed by QC/MIN_TEFF: {self.expert_qc}; "
                    f"without a lookup field id: {self.expert_no_field}")


def _finish(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    df["source"] = source
    df = df.sort_values(["night", "timestamp"])
    df["step"] = df.groupby("night").cumcount()
    df["t_since_night_start"] = (
        df["timestamp"] - df.groupby("night")["timestamp"].transform("min")
    ) / 3600.0
    cols = ["source", "night", "step", "t_since_night_start", "timestamp", "filter",
            "teff", "airmass", "el", "ra", "dec", "field_id"]
    if "draw" in df:
        cols.append("draw")
    return df[cols]


def score_schedulers(rollouts: dict, record: DESRecord, lookups: LookupTables,
                     heuristics: bool = False,
                     min_expert_exposures: int = MIN_EXPERT_EXPOSURES) -> tuple[pd.DataFrame, DropReport]:
    """Score every policy, the DES expert and optionally the heuristics, gap-dropped.

    Nights on which any policy took no exposure are excluded for every source.

    Parameters
    ----------
    rollouts : dict
        Source key to policy rollout (`field_id`, `timestamp`, `filter`).
    record : DESRecord
        DES rows and conditions on the evaluated nights.
    lookups : LookupTables
        Lookup tables the policies were evaluated with.
    heuristics : bool
        Also run and score the `random` and `min_slew` references.
    min_expert_exposures : int
        Drop nights with fewer DES exposures than this.

    Returns
    -------
    tuple[pd.DataFrame, DropReport]
        Long-format frame (`source`, `night`, `timestamp`, `teff`, `field_id`, ...)
        and what was removed.
    """
    report = DropReport()
    historic = record.historic
    pointed = {k: attach_pointing(v, lookups) for k, v in rollouts.items()}

    keep = set.intersection(*(set(p["night"]) for p in pointed.values()))
    keep = {n for n in keep if (historic["night"] == n).sum() >= min_expert_exposures}
    report.wait_only_nights = sorted(record.nights - keep)
    if not keep:
        raise ValueError("No nights left to score after excluding wait-only nights; "
                         f"excluded {report.wait_only_nights}")

    frames = []
    for key, agent in pointed.items():
        agent = agent[agent["night"].isin(keep)].copy()
        agent["teff"] = record.conditions.score(agent, leave_one_out=False)
        frames.append(_finish(agent, key))

    expert = historic[historic["night"].isin(keep)].copy()
    if "field_id" not in expert and "field" in expert:
        name_to_id = {n: i for i, n in zip(lookups.fields.index, lookups.fields["field"])}
        expert["field_id"] = expert["field"].map(name_to_id)
    good = des_qc.valid_qc(expert) & (expert["teff"].to_numpy() > MIN_TEFF)
    report.expert_qc = int((~good).sum())
    expert = expert[good].sort_values("timestamp").reset_index(drop=True)
    report.expert_no_field = int(expert["field_id"].isna().sum())
    expert["teff"] = record.conditions.score(expert, leave_one_out=True)
    expert["airmass"] = calc_airmass(expert["el"].to_numpy())
    frames.append(_finish(expert, EXPERT))

    if heuristics:
        windows = historic[historic["night"].isin(keep)][["timestamp"]]
        base = score_heuristics(windows, lookups, record.conditions,
                                history=getattr(lookups, "night2fidfilt_visit_hist", None))
        frames.extend(_finish(g, rule) for rule, g in base.groupby("source"))

    scored = pd.concat(frames, ignore_index=True)
    scored["exptime"] = exposure_times(scored, lookups)
    scored, report.gap = drop_gap_exposures(scored)
    nan = scored["teff"].isna()
    report.nan_teff = scored.loc[nan, "source"].value_counts().to_dict()
    return scored, report


# ------------------------------------------------------------------ #
# Closed-loop degradation                                            #
# ------------------------------------------------------------------ #

def add_fraction(df: pd.DataFrame) -> pd.DataFrame:
    """Add `frac`, the fraction of its night (over all sources) each exposure falls at.

    frac = (t - t0) / (t1 - t0), with t0/t1 the first/last timestamp of the night.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with `night` and `timestamp`.

    Returns
    -------
    pd.DataFrame
        Copy with `frac`.
    """
    out = df.copy()
    g = out.groupby("night")["timestamp"]
    t0, t1 = g.transform("min"), g.transform("max")
    out["frac"] = (out["timestamp"] - t0) / (t1 - t0).replace(0, np.nan)
    return out


def degradation_curve(scored: pd.DataFrame, policy: str, n_bins: int = N_NIGHT_BINS,
                      n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> pd.DataFrame:
    """Policy-minus-expert t_eff per night-fraction bin, paired by night.

    rel = (t_policy - t_expert) / t_expert per bin, with a 95 percent band from a
    bootstrap over whole nights.

    Parameters
    ----------
    scored : pd.DataFrame
        Output of `score_schedulers`.
    policy : str
        Source key of the policy.
    n_bins : int
        Night-fraction bins.
    n_boot : int
        Bootstrap resamples.
    seed : int
        Resampling seed.

    Returns
    -------
    pd.DataFrame
        Columns `mid`, `diff`, `lo`, `hi`, `expert`, `rel`, `rel_lo`, `rel_hi`.
    """
    df = add_fraction(scored[scored["source"].isin([policy, EXPERT])])
    edges = np.linspace(0, 1, n_bins + 1)
    work = df.dropna(subset=["frac", "teff"]).copy()
    work["b"] = pd.cut(work["frac"], edges, include_lowest=True)

    def per_night(source: str) -> pd.DataFrame:
        sub = work[work["source"] == source]
        return sub.groupby(["night", "b"], observed=True)["teff"].mean().unstack()

    a, e = per_night(policy), per_night(EXPERT)
    common = a.index.intersection(e.index)
    cols = a.columns.intersection(e.columns)
    exp = e.loc[common, cols].to_numpy()  # [n_nights, n_bins]
    g = a.loc[common, cols].to_numpy() - exp  # [n_nights, n_bins]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), (n_boot, len(common)))
    with np.errstate(invalid="ignore"):
        draws = np.array([np.nanmean(g[i], axis=0) for i in idx])  # [n_boot, n_bins]
        base = np.array([np.nanmean(exp[i], axis=0) for i in idx])  # [n_boot, n_bins]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    rel_lo, rel_hi = np.nanpercentile(draws / base, [2.5, 97.5], axis=0)

    mids = [0.5 * (iv.left + iv.right) for iv in cols]
    with np.errstate(invalid="ignore"):
        diff, expert = np.nanmean(g, axis=0), np.nanmean(exp, axis=0)
    out = pd.DataFrame({"mid": mids, "diff": diff, "lo": lo, "hi": hi,
                        "expert": expert, "rel": diff / expert,
                        "rel_lo": rel_lo, "rel_hi": rel_hi})
    out.attrs["n_nights"] = len(common)
    return out.dropna(subset=["diff", "lo", "hi"]).reset_index(drop=True)


def plot_closed_loop_degradation(curve: pd.DataFrame, policy_label: str,
                                 style: PlotStyle = PlotStyle()) -> tuple:
    """Fractional t_eff deficit of the policy against fraction through the night.

    Parameters
    ----------
    curve : pd.DataFrame
        Output of `degradation_curve`.
    policy_label : str
        Algorithm name for the y-axis.
    style : PlotStyle
        Colours.

    Returns
    -------
    tuple
        (fig, ax).
    """
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.axhline(0, color="0.6", lw=0.8, ls="--", zorder=1)
    ax.fill_between(curve["mid"], 100 * curve["rel_lo"], 100 * curve["rel_hi"],
                    color=style.agent_color, alpha=0.22, lw=0, zorder=2)
    ax.plot(curve["mid"], 100 * curve["rel"], color=style.agent_color, marker="o", ms=4, zorder=3)
    ax.set_xlabel("fraction through night")
    ax.set_ylabel(rf"$(t_{{\rm eff}}^{{\rm {policy_label}}} - t_{{\rm eff}}^{{\rm DES}})"
                  r"\,/\,t_{\rm eff}^{\rm DES}$  [%]")
    ax.set_xlim(0, 1)
    ax.set_title(f"Closed-loop degradation ({curve.attrs.get('n_nights', '?')} nights)")
    ax.grid(True, alpha=0.35, lw=0.5)
    return fig, ax


# ------------------------------------------------------------------ #
# Depth vs. uniformity                                               #
# ------------------------------------------------------------------ #

def exposure_times(df: pd.DataFrame, lookups: LookupTables) -> np.ndarray:
    """Exposure time per row from the lookups (most common per field-filter); NaN without a field.

    Parameters
    ----------
    df : pd.DataFrame
        Rows with `field_id` and `filter`.
    lookups : LookupTables
        Lookups carrying `fidfilt_exptime` [n_fields, n_filters].

    Returns
    -------
    np.ndarray
        [n_rows] seconds.
    """
    pos = lookups.fields.index.get_indexer(pd.to_numeric(df["field_id"], errors="coerce").fillna(-1).astype(int))
    band = df["filter"].map(lookups.survey.filter2idx).fillna(-1).astype(int).to_numpy()
    ok = (pos >= 0) & (band >= 0)
    out = np.full(len(df), np.nan)
    out[ok] = lookups.fidfilt_exptime[pos[ok], band[ok]]
    return out


def footprint_mask(lookups: LookupTables) -> np.ndarray:
    """Fields with any DES target visit.

    Parameters
    ----------
    lookups : LookupTables
        Lookup tables carrying `target_fidfilt_counts`.

    Returns
    -------
    np.ndarray
        [n_fields] boolean mask.
    """
    return lookups.target_fidfilt_counts.astype(float).sum(axis=1) > 0


def field_depth_map(df: pd.DataFrame, lookups: LookupTables, weight_exptime: bool = True) -> np.ndarray:
    """t_eff summed per footprint field; fields absent from the lookups are dropped.

    With `weight_exptime`, each exposure counts t_eff * T_exp / 90 s, i.e. accumulated
    effective exposure time in nominal exposures; without it, t_eff per exposure (as ml4ps).

    Parameters
    ----------
    df : pd.DataFrame
        Schedule with `field_id`, `teff` and, when weighting, `exptime` (seconds).
    lookups : LookupTables
        Field index and footprint.
    weight_exptime : bool
        Weight each exposure by its exposure time.

    Returns
    -------
    np.ndarray
        [n_footprint_fields] accumulated depth.
    """
    m = np.zeros(len(lookups.fields))  # [n_fields]
    fid = df["field_id"].to_numpy(dtype=float)
    te = df["teff"].to_numpy(dtype=float)
    if weight_exptime:
        te = te * df["exptime"].to_numpy(dtype=float) / NOMINAL_EXPTIME
    ok = np.isfinite(fid) & np.isfinite(te)
    idx = lookups.fields.index.get_indexer(fid[ok].astype(int))
    te_ok = te[ok]
    known = idx >= 0
    np.add.at(m, idx[known], te_ok[known])
    return m[footprint_mask(lookups)]


def _stats(m: np.ndarray) -> tuple:
    """Mean depth and fractional RMS sigma / mean of one map."""
    mu = float(m.mean())
    return mu, (float(m.std(ddof=0) / mu) if mu > 0 else np.nan)


def _night_jackknife(night_maps: dict) -> dict:
    """Point estimates and delete-one-night jackknife standard errors.

    se = sqrt((n - 1) / n * sum_k (x_{-k} - mean(x_{-k}))^2)

    Parameters
    ----------
    night_maps : dict
        Night to that night's [n_footprint_fields] depth map.

    Returns
    -------
    dict
        `depth`, `depth_se`, `frac_rms`, `frac_rms_se`.
    """
    nights = sorted(night_maps)
    n = len(nights)
    total = np.sum([night_maps[k] for k in nights], axis=0)
    depth, frac = _stats(total)

    def _se(reps: list[float]) -> float:
        reps = np.asarray(reps, dtype=float)
        return float(np.sqrt((n - 1) / n * ((reps - reps.mean()) ** 2).sum()))

    reps = [_stats(total - night_maps[k]) for k in nights]
    return {"depth": depth, "depth_se": _se([r[0] for r in reps]),
            "frac_rms": frac, "frac_rms_se": _se([r[1] for r in reps])}


def _realisations(g: pd.DataFrame) -> list:
    if "draw" in g and g["draw"].notna().any():
        return [d for _, d in g.groupby("draw")]
    return [g]


def depth_table(scored: pd.DataFrame, lookups: LookupTables, labels: dict,
                report: DropReport | None = None, weight_exptime: bool = True) -> pd.DataFrame:
    """Accumulated depth and fractional RMS per scheduler, with errors.

    The error combines a night jackknife per realisation with the spread across
    realisations: se = hypot(sqrt(mean(se_night^2)), std(point)).

    Parameters
    ----------
    scored : pd.DataFrame
        Output of `score_schedulers`.
    lookups : LookupTables
        Lookup tables carrying fields and `target_fidfilt_counts`.
    labels : dict
        Source key to display label, in drawing order. Absent sources are skipped.
    report : DropReport or None
        When given, its per-source counts are added as columns.
    weight_exptime : bool
        Count each exposure as t_eff * T_exp / 90 s (nominal exposures) instead of t_eff.

    Returns
    -------
    pd.DataFrame
        One row per scheduler: `key`, `label`, `depth`, `depth_se`, `frac_rms`,
        `frac_rms_se`, the two error components, `f_covered`, `n_exp`,
        `teff_per_exp`, `n_draws`, `weight_exptime`, `depth_units`, and drop counts.
    """
    rows = []
    for key, label in labels.items():
        g = scored[scored["source"] == key].dropna(subset=["teff"])
        if g.empty:
            continue
        reps, cover, n_exp, per_exp = [], [], [], []
        for d in _realisations(g):
            night_maps = {n: field_depth_map(x, lookups, weight_exptime) for n, x in d.groupby("night")}
            reps.append(_night_jackknife(night_maps))
            total = np.sum(list(night_maps.values()), axis=0)
            cover.append(float((total > 0).mean()))
            n_exp.append(len(d))
            per_exp.append(float(d["teff"].mean()))

        row = {"key": key, "label": label,
               "f_covered": float(np.mean(cover)),
               "n_exp": float(np.mean(n_exp)),
               "teff_per_exp": float(np.mean(per_exp)),
               "n_draws": len(reps)}
        for name in ("depth", "frac_rms"):
            point = np.array([r[name] for r in reps], dtype=float)
            within = np.array([r[f"{name}_se"] for r in reps], dtype=float)
            across = float(np.nanstd(point, ddof=1)) if len(point) > 1 else 0.0
            se_nights = float(np.sqrt(np.nanmean(within ** 2)))
            row.update({
                name: float(np.nanmean(point)),
                f"{name}_se": float(np.hypot(se_nights, across)),
                f"{name}_se_nights": se_nights,
                f"{name}_se_draws": across,
            })
        row["weight_exptime"] = weight_exptime
        row["depth_units"] = (f"nominal {NOMINAL_EXPTIME:.0f} s exposures (t_eff * T_exp / {NOMINAL_EXPTIME:.0f} s)"
                              if weight_exptime else "t_eff per exposure")
        if report is not None:
            row["n_gap_dropped"] = report.gap.get(key, 0)
            row["n_nan_teff"] = report.nan_teff.get(key, 0)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_depth_uniformity(table: pd.DataFrame, colors: dict, style: PlotStyle = PlotStyle()) -> tuple:
    """Accumulated depth against fractional RMS, one point per scheduler, 95 percent bars.

    Parameters
    ----------
    table : pd.DataFrame
        Output of `depth_table`.
    colors : dict
        Source key to colour; missing keys fall back to the policy colour.
    style : PlotStyle
        Default colours.

    Returns
    -------
    tuple
        (fig, ax).
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    for r in table.itertuples():
        c = colors.get(r.key, style.agent_color)
        ax.errorbar(r.frac_rms, r.depth, yerr=1.96 * r.depth_se, xerr=1.96 * r.frac_rms_se,
                    fmt="o", ms=7, color=c, mec="white", mew=0.6, capsize=3, lw=1.0, zorder=3,
                    label=r.label)
    ax.legend(loc="best", fontsize="small")
    ax.set_xlabel(r"$\sigma(T_{\rm eff})\,/\,\langle T_{\rm eff}\rangle$")
    weighted = bool(table["weight_exptime"].iloc[0]) if "weight_exptime" in table and len(table) else False
    ax.set_ylabel(r"$\langle T_{\rm eff}\rangle_{\rm field}$" + ("  [nominal exposures]" if weighted else ""))
    ax.margins(0.22)
    ax.set_title("Accumulated depth and uniformity")
    ax.grid(True, alpha=0.35, lw=0.5)
    return fig, ax


def scheduler_colors(policy_keys: list, style: PlotStyle = PlotStyle()) -> dict:
    """Colour per source: one policy in the agent colour, several from tab10.

    Parameters
    ----------
    policy_keys : list
        Policy source keys.
    style : PlotStyle
        Agent and expert colours.

    Returns
    -------
    dict
        Source key to colour, including expert and heuristics.
    """
    colors = {EXPERT: style.expert_color, **HEURISTIC_COLORS}
    if len(policy_keys) == 1:
        colors[policy_keys[0]] = style.agent_color
    else:
        cmap = plt.get_cmap("tab10")
        colors.update({k: cmap(i) for i, k in enumerate(policy_keys)})
    return colors


def scheduler_labels(policy_labels: dict) -> dict:
    """Drawing order and labels: policies, then expert, then heuristics.

    Parameters
    ----------
    policy_labels : dict
        Policy source key to display label.

    Returns
    -------
    dict
        Source key to label, in drawing order.
    """
    return {**policy_labels, EXPERT: EXPERT, **HEURISTIC_LABELS}


# ------------------------------------------------------------------ #
# Model comparison                                                   #
# ------------------------------------------------------------------ #

def unique_labels(algorithms: list, experiments: list, run_dirs: list) -> list:
    """Algorithm name per model, extended until every label is unique.

    A shared algorithm adds the experiment name; a shared experiment name adds
    the run folder as `<parent>/<name>`.

    Parameters
    ----------
    algorithms, experiments : list
        Algorithm name and experiment name per model.
    run_dirs : list
        Run folder (`RunPaths.root`) per model.

    Returns
    -------
    list
        One label per model.
    """
    labels = list(algorithms)
    for i, a in enumerate(algorithms):
        if algorithms.count(a) == 1:
            continue
        tag = experiments[i]
        if sum(1 for j, b in enumerate(algorithms) if b == a and experiments[j] == tag) > 1:
            tag = f"{Path(run_dirs[i]).parent.name}/{Path(run_dirs[i]).name}"
        labels[i] = f"{a} ({tag})"
    return labels


def evaluated_nights(m_eval: MultiStepEvaluator) -> set:
    """Nights of a multi-step evaluator's split.

    Parameters
    ----------
    m_eval : MultiStepEvaluator
        Built (not necessarily run) evaluator.

    Returns
    -------
    set
        `datetime.date` per evaluated night.
    """
    return {pd.Timestamp(n).date() for n in m_eval.data.dataset.unique_nights}


def check_comparable(m_evals: list, labels: list) -> None:
    """Refuse models evaluated on different nights or field tables.

    Models built from different lookups (e.g. another acceptance rule) stay comparable when their
    field tables match; a different footprint is only logged, since scoring uses the first model's lookups.

    Parameters
    ----------
    m_evals : list
        Multi-step evaluators, built but not necessarily run.
    labels : list
        Label per evaluator, for the error message.

    Raises
    ------
    ValueError
        Naming the nights or field table that differ.
    """
    ref_nights, ref_lookups = evaluated_nights(m_evals[0]), m_evals[0].data.lookups
    ref_mask = footprint_mask(ref_lookups)
    for m, label in zip(m_evals[1:], labels[1:]):
        nights = evaluated_nights(m)
        if nights != ref_nights:
            raise ValueError(
                f"{label} was evaluated on different nights than {labels[0]}: "
                f"only in {labels[0]}: {sorted(ref_nights - nights)}; "
                f"only in {label}: {sorted(nights - ref_nights)}")
        lk = m.data.lookups
        same = (lk.fields.index.equals(ref_lookups.fields.index)
                and np.allclose(lk.fields[["ra", "dec"]].to_numpy(),
                                ref_lookups.fields[["ra", "dec"]].to_numpy()))
        if not same:
            raise ValueError(f"{label} uses a different field table than {labels[0]}.")
        n_diff = int((footprint_mask(lk) != ref_mask).sum())
        if n_diff:
            logger.warning(f"{label}'s lookups differ from {labels[0]}'s in {n_diff} footprint fields; "
                           f"all schedulers are scored against {labels[0]}'s lookups.")


# ------------------------------------------------------------------ #
# Script entry points                                                #
# ------------------------------------------------------------------ #

def policy_rollout(m_eval: MultiStepEvaluator) -> pd.DataFrame | None:
    """Policy rollout of a run multi-step evaluator.

    Parameters
    ----------
    m_eval : MultiStepEvaluator
        Evaluator after `run()`.

    Returns
    -------
    pd.DataFrame or None
        See `load_policy_rollout`; None for a legacy run without a manifest.
    """
    return load_policy_rollout(OfflineRunPaths(m_eval.outdir).nights, m_eval.eval_metrics)


def save_depth_uniformity(scored: pd.DataFrame, report: DropReport, lookups: LookupTables,
                          policy_labels: dict, outdir: Path) -> pd.DataFrame:
    """Write the depth-vs-uniformity figure and its table to `outdir`.

    Parameters
    ----------
    scored : pd.DataFrame
        Output of `score_schedulers`.
    report : DropReport
        Drops from the same call.
    lookups : LookupTables
        Lookup tables.
    policy_labels : dict
        Policy source key to display label.
    outdir : Path
        Destination directory.

    Returns
    -------
    pd.DataFrame
        The saved table.
    """
    table = depth_table(scored, lookups, scheduler_labels(policy_labels), report)
    fig, _ = plot_depth_uniformity(table, scheduler_colors(list(policy_labels)))
    fig.savefig(outdir / "depth_uniformity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    table.to_csv(outdir / "depth_uniformity.csv", index=False)
    return table


def save_closed_loop_degradation(scored: pd.DataFrame, policy: str, policy_label: str,
                                 outdir: Path) -> pd.DataFrame:
    """Write the closed-loop degradation figure and its curve to `outdir`.

    Parameters
    ----------
    scored : pd.DataFrame
        Output of `score_schedulers`.
    policy : str
        Policy source key.
    policy_label : str
        Algorithm name for the y-axis.
    outdir : Path
        Destination directory.

    Returns
    -------
    pd.DataFrame
        The saved curve.
    """
    curve = degradation_curve(scored, policy)
    fig, _ = plot_closed_loop_degradation(curve, policy_label)
    fig.savefig(outdir / "closed_loop_degradation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    curve.to_csv(outdir / "closed_loop_degradation.csv", index=False)
    return curve
