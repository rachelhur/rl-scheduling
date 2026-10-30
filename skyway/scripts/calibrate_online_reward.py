"""Calibrate the online reward's weights w_U and w_slew on DES's expert schedule, and plot the reward terms.

Replays DES's schedule, from the first night the site-conditions timeline holds, through `SimBlancoEnv` in the
config's online setup, and sets the weights so that, summed over training-night steps, the running-uniformity and
slew terms each equal the capped-depth term in magnitude:

    w_U = sum(capped_depth) / |sum(running_uniformity)|,    w_slew = sum(capped_depth) / sum(slew)

Writes the per-step terms, the weights, and the calibration plots to the run directory of the config.

Usage::

    calibrate-online-reward --config <online experiment yaml> --model cql_field

`--model` supplies only the observation setup (field-level features and NormStats); the terms do not depend on it.
"""
import argparse
import json
import logging
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skyway.configs.enums import RewardTerm
from skyway.configs.paths import RunPaths, config_template, field_feature_cache_dir, lookups_dir, workspace
from skyway.data.feature_cache import FieldFeatureCache
from skyway.data.lookup_tables import TrainLookupTables
from skyway.data.rewards import slew_reward
from skyway.data.site_conditions import SiteConditionsTimeline
from skyway.environment.sim_env import SimBlancoEnv
from skyway.experiment.held_out_blocks import training_nights
from skyway.experiment.schema import ActionConstraints, ExperimentConfig, load_and_validate
from skyway.io.logger_utils import configure_logger
from skyway.rl.agent_factory import AgentFactory
from skyway.rl.evaluations.plotters import FILTER_COLORS
from skyway.survey.definitions import SurveyDefinition
from skyway.survey.profiles import DES
from skyway.telescope.parameters import TelescopeParameters

logger = logging.getLogger(__name__)

TERMS = (RewardTerm.CAPPED_DEPTH.value, RewardTerm.RUNNING_UNIFORMITY.value, RewardTerm.SLEW.value)
SCHEDULE_COLUMNS = ["night", "timestamp", "field_id", "filter_idx", "exptime"]


def get_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     description="Calibrate w_U and w_slew on DES's schedule and plot the reward terms.")
    parser.add_argument("--config", type=str, default=str(config_template("online_s1")),
                        help="Experiment config with an online program section whose reward has capped_depth, "
                             "running_uniformity, and slew.")
    parser.add_argument("--model", type=str, default="cql_field",
                        help="Field-level model (alias or directory) giving the observation setup.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Replay and weights
# ---------------------------------------------------------------------------

def load_expert_schedule(timeline: SiteConditionsTimeline) -> pd.DataFrame:
    """DES's survey exposures from the field feature cache, on the nights the site-conditions timeline holds.

    Parameters
    ----------
    timeline : SiteConditionsTimeline
        Loaded site-conditions timeline.

    Returns
    -------
    pd.DataFrame
        `night` ('YYYY-MM-DD'), `timestamp` (exposure start, Unix s), `field_id`, `filter_idx`, `exptime` (s).
    """
    cache = FieldFeatureCache.load(field_feature_cache_dir(workspace().des_data), mmap=True)
    df = cache.global_df[SCHEDULE_COLUMNS]
    df = df[df["field_id"] >= 0].astype(dict(night=str, timestamp=float, field_id=int, filter_idx=int, exptime=float))
    held = {n for n in df["night"].unique() if _has_night(timeline, n)}
    dropped = df["night"].nunique() - len(held)
    if dropped:
        logger.info(f"Dropping {dropped} DES nights the site-conditions timeline does not hold.")
    return df[df["night"].isin(held)].reset_index(drop=True)


def _has_night(timeline: SiteConditionsTimeline, night: str) -> bool:
    """Whether the timeline holds a night."""
    try:
        timeline.night(night)
    except KeyError:
        return False
    return True


def calibration_weights(steps: pd.DataFrame) -> dict:
    """w_U and w_slew balancing the summed running-uniformity and slew terms against the capped-depth term.

    w_U = sum(capped_depth) / |sum(running_uniformity)| and w_slew = sum(capped_depth) / sum(slew), summed over
    training-night steps.

    Parameters
    ----------
    steps : pd.DataFrame
        Replay steps with the three unweighted terms and a boolean `training` column.

    Returns
    -------
    dict
        `w_U`, `w_slew`, the three training-night sums, and the number of training-night steps.
    """
    train = steps[steps["training"]]
    c, u, s = (float(train[term].sum()) for term in TERMS)
    return dict(w_U=c / abs(u), w_slew=c / s, capped_depth_sum=c, running_uniformity_sum=u, slew_sum=s,
                n_training_steps=int(len(train)))


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _weighted_terms(steps: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """The three terms as paid: capped depth, w_U * running uniformity, w_slew * slew."""
    return pd.DataFrame({TERMS[0]: steps[TERMS[0]], TERMS[1]: weights["w_U"] * steps[TERMS[1]],
                         TERMS[2]: weights["w_slew"] * steps[TERMS[2]]})


def plot_term_histograms(steps: pd.DataFrame, weights: dict, fig_outdir: Path) -> None:
    """Per-step histograms of the three weighted terms on training nights, one axis each, log counts."""
    terms = _weighted_terms(steps[steps["training"]], weights)
    labels = ["capped depth", "w_U * U * dt / T", "w_slew * r_slew"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, term, label in zip(axes, TERMS, labels):
        ax.hist(terms[term], bins=100, color="#2a78d6")
        ax.set_yscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("steps")
        ax.set_title(f"{label}: sum {terms[term].sum():.3g}")
    fig.suptitle("Per-step reward terms on DES's schedule, training nights")
    fig.tight_layout()
    fig.savefig(fig_outdir / "reward_calibration_term_histograms.png", dpi=150)
    plt.close(fig)


def plot_cumulative_terms(steps: pd.DataFrame, weights: dict, fig_outdir: Path) -> None:
    """Cumulative sums of the three weighted terms over the training month with the most steps, shared axes."""
    train = steps[steps["training"]]
    month = train["night"].str[:7]
    sample = train[month == month.value_counts().idxmax()]
    terms = _weighted_terms(sample, weights)
    fig, ax = plt.subplots(figsize=(9, 5))
    for term, label, color in zip(TERMS, ["capped depth", "w_U * U * dt / T", "w_slew * r_slew"],
                                  ["#2a78d6", "#eb6834", "#1baf7a"]):
        ax.plot(np.arange(len(terms)), terms[term].cumsum().to_numpy(), lw=2, color=color, label=label)
    ax.axhline(0.0, color="#52514e", lw=0.8)
    ax.set_xlabel(f"step in {sample['night'].iloc[0][:7]} ({sample['night'].nunique()} DES training nights)")
    ax.set_ylabel("cumulative reward")
    ax.legend(frameon=False)
    ax.set_title("Cumulative reward terms over one month of DES training nights")
    fig.tight_layout()
    fig.savefig(fig_outdir / "reward_calibration_cumulative_month.png", dpi=150)
    plt.close(fig)


def plot_slew_times(steps: pd.DataFrame, params: TelescopeParameters, decay_time: float, fig_outdir: Path) -> None:
    """DES's slew times, modelled dead time and measured gap between exposures, above the slew falloff curve.

    The measured gap is the next exposure's start minus the previous exposure's end on the same night.
    """
    overhead = float(params.visit_overhead(False))
    end = steps["timestamp"] + steps["exptime"]
    same_night = steps["night"].eq(steps["night"].shift())
    measured = (steps["timestamp"] - end.shift())[same_night]
    t_max = 180.0
    bins = np.linspace(0.0, t_max, 91)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, height_ratios=[2, 1])
    top.hist(steps["dead_time"], bins=bins, histtype="step", lw=2, color="#2a78d6",
             label="modelled dead time (what r_slew sees)")
    top.hist(measured.clip(upper=t_max), bins=bins, histtype="step", lw=2, color="#eb6834",
             label=f"DES measured gap ({(measured > t_max).mean():.1%} past {t_max:.0f} s, in last bin)")
    top.set_yscale("log")
    top.set_ylabel("steps")
    top.legend(frameon=False)
    t = np.linspace(0.0, t_max, 500)
    r = np.where(t >= overhead, slew_reward(np.maximum(t - overhead, 0.0), decay_time=decay_time), np.nan)
    bottom.plot(t, r, lw=2, color="#2a78d6",
                label=f"r_slew (a filter change adds {params.filter_change_time:.1f} s to the overhead)")
    for ax in (top, bottom):
        ax.axvline(overhead, color="#52514e", ls="--", lw=1)
        ax.axvline(overhead + decay_time, color="#52514e", ls=":", lw=1)
    bottom.text(overhead, 0.05, f" overhead {overhead:.1f} s", color="#52514e")
    bottom.text(overhead + decay_time, 0.5, f" overhead + decay {decay_time:.0f} s", color="#52514e")
    bottom.set_xlabel("time between exposures (s)")
    bottom.set_ylabel("r_slew")
    bottom.legend(frameon=False, loc="upper right")
    fig.suptitle("DES's slew times and the slew falloff")
    fig.tight_layout()
    fig.savefig(fig_outdir / "reward_calibration_slew_times.png", dpi=150)
    plt.close(fig)


def plot_uniformity_over_survey(steps: pd.DataFrame, fig_outdir: Path) -> None:
    """U(x_t) after each DES exposure over the survey, per band and summed."""
    date = pd.to_datetime(steps["timestamp"], unit="s")
    bands = [c.removeprefix("uniformity_") for c in steps if c.startswith("uniformity_")]
    fig, ax = plt.subplots(figsize=(11, 5))
    for band in bands:
        ax.plot(date, steps[f"uniformity_{band}"], lw=1.5, color=FILTER_COLORS[band], label=band)
    ax.plot(date, steps[[f"uniformity_{b}" for b in bands]].sum(axis=1), lw=2, color="#0b0b0b", label="U (sum)")
    ax.set_xlabel("date")
    ax.set_ylabel("U(x_t)")
    ax.legend(frameon=False, ncol=len(bands) + 1)
    ax.set_title("Depth-completion uniformity on DES's schedule")
    fig.tight_layout()
    fig.savefig(fig_outdir / "reward_calibration_uniformity.png", dpi=150)
    plt.close(fig)


def plot_slew_bonus_per_hour(steps: pd.DataFrame, weights: dict, fig_outdir: Path) -> None:
    """w_slew * r_slew per hour of a band's time (exposure plus dead time) on training nights, by band."""
    train = steps[steps["training"]]
    band = train["filter_idx"].map(DES.filters.__getitem__)
    hours = (train["exptime"] + train["dead_time"]).groupby(band).sum() / 3600.0
    per_hour = (weights["w_slew"] * train[TERMS[2]]).groupby(band).sum() / hours
    per_hour = per_hour.reindex([b for b in DES.filters if b in per_hour.index])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(per_hour.index, per_hour.to_numpy(), color=[FILTER_COLORS[b] for b in per_hour.index])
    for x, v in enumerate(per_hour.to_numpy()):
        ax.text(x, v, f"{v:.3g}", ha="center", va="bottom", color="#0b0b0b")
    ax.set_xlabel("band")
    ax.set_ylabel("w_slew * r_slew per hour")
    ax.set_title("Slew bonus per hour of band time, training nights")
    fig.tight_layout()
    fig.savefig(fig_outdir / "reward_calibration_slew_bonus_per_hour.png", dpi=150)
    plt.close(fig)


def plot_analytic_terms(steps: pd.DataFrame, weights: dict, params: TelescopeParameters, decay_time: float,
                        nominal_teff: Callable[[np.ndarray, str], np.ndarray], definition: SurveyDefinition,
                        fig_outdir: Path) -> None:
    """The weighted terms as functions of their inputs, apart from the replay.

    Slew bonus against slew distance; capped depth of one exposure below target against airmass, per band, at
    nominal teff and the definition's exposure times; and the running-uniformity term of one 90 s exposure step
    against U, with the range of U on DES's schedule shaded.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    d = np.linspace(0.0, 30.0, 300)
    excess = params.dead_time(d) - params.visit_overhead()
    axes[0].plot(d, weights["w_slew"] * slew_reward(excess, decay_time=decay_time), lw=2, color="#2a78d6")
    axes[0].set_xlabel("slew distance (deg), same filter")
    axes[0].set_ylabel("w_slew * r_slew")

    airmass = np.linspace(1.0, 2.0, 100)
    table = definition.fields_table
    total_target_depth = float((table["count"] * table["exptime"]).sum())
    for band, exptime in table.groupby("filter")["exptime"].first().reindex(DES.filters).items():
        teff = nominal_teff(np.arcsin(1.0 / airmass), band)
        axes[1].plot(airmass, teff * exptime / total_target_depth, lw=2, color=FILTER_COLORS[band],
                     label=f"{band} ({exptime:.0f} s)")
    axes[1].set_xlabel("airmass")
    axes[1].set_ylabel("capped depth of one exposure")
    axes[1].legend(frameon=False)

    total_u = steps[[c for c in steps if c.startswith("uniformity_")]].sum(axis=1)
    u = np.linspace(min(float(total_u.min()), -1e-6), 0.0, 100)
    dt = 90.0 + float(params.visit_overhead())
    axes[2].plot(u, weights["w_U"] * u * dt / definition.planned_observing_time, lw=2, color="#eb6834")
    axes[2].axvspan(float(total_u.min()), float(total_u.max()), color="#52514e", alpha=0.15,
                    label="U on DES's schedule")
    axes[2].set_xlabel("U(x_t)")
    axes[2].set_ylabel(f"w_U * U * dt / T, dt = {dt:.1f} s")
    axes[2].legend(frameon=False)
    fig.suptitle("Reward terms as functions of their inputs")
    fig.tight_layout()
    fig.savefig(fig_outdir / "reward_calibration_analytic_terms.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_env(cfg: ExperimentConfig, model: str) -> tuple[SimBlancoEnv, SiteConditionsTimeline]:
    """`SimBlancoEnv` on DES's schedule with the config's online program, the model's observation setup, and the
    DES telescope.

    Parameters
    ----------
    cfg : ExperimentConfig
        Config with an online program section.
    model : str
        Field-level model alias or directory.

    Returns
    -------
    env : SimBlancoEnv
        The env.
    timeline : SiteConditionsTimeline
        Its site-conditions timeline.
    """
    lookups = TrainLookupTables.load_from_dir(lookups_dir(workspace().des_data))
    fields = lookups.fields[["ra", "dec"]]
    timeline = SiteConditionsTimeline.load(workspace().site_conditions, config=cfg.online.site_conditions)
    schedule = load_expert_schedule(timeline)
    _, model_cfg, norm_stats = AgentFactory().build_agent(model_path_or_alias=model, lookups=lookups,
                                                          field_choice_method="interp")
    env_cfg = model_cfg.model_copy(update={"online": cfg.online})
    env = SimBlancoEnv(cfg=env_cfg, constraints_cfg=ActionConstraints(), norm_stats=norm_stats, fields=fields,
                       expert_schedule=schedule, timeline=timeline, telescope=DES.telescope)
    return env, timeline


def main() -> None:
    """Replay DES's schedule, write the per-step terms and the weights, and draw the calibration plots."""
    args = get_args()
    cfg = load_and_validate(args.config)
    if (cfg.online is None or set(cfg.online.reward.terms) != set(map(RewardTerm, TERMS))
            or "decay_time" not in cfg.online.reward.params.get(RewardTerm.SLEW, {})):
        raise ValueError(f"{args.config} needs an online reward with exactly the terms {list(TERMS)} and "
                         "reward.params.slew.decay_time.")
    run_paths = RunPaths(cfg.outdir)
    run_paths.make_dirs()
    configure_logger(level="info", log_to_stdout=True, log_to_file=True, outdir=run_paths.logs,
                     filename="reward_calibration.log")
    logger.info(f"Calibrating {args.config} into {run_paths.root}")

    env, timeline = build_env(cfg, args.model)
    steps = env.replay_expert_schedule()
    steps["training"] = steps["night"].isin(set(training_nights(steps["night"].unique(),
                                                                 cfg.online.held_out_blocks)))
    steps.to_parquet(run_paths.reward_calibration_steps, index=False)
    weights = calibration_weights(steps)
    with open(run_paths.reward_calibration_weights, "w") as f:
        json.dump(weights, f, indent=2)
    logger.info(f"Weights: {weights}")

    params = DES.telescope.parameters
    decay_time = cfg.online.reward.params[RewardTerm.SLEW]["decay_time"]
    first_night = timeline.night(steps["night"].iloc[0])
    t0 = float(steps["timestamp"].iloc[0])

    def nominal_teff(el: np.ndarray, band: str) -> np.ndarray:
        """Truth effective exposure time ratio (teff) at elevations el (radians) in a band, on the first night."""
        n = len(el)
        return first_night.teff(np.full(n, t0), np.zeros(n), np.zeros(n), el, np.full(n, band))

    fig_dir = run_paths.figures
    plot_term_histograms(steps, weights, fig_dir)
    plot_cumulative_terms(steps, weights, fig_dir)
    plot_slew_times(steps, params, decay_time, fig_dir)
    plot_uniformity_over_survey(steps, fig_dir)
    plot_slew_bonus_per_hour(steps, weights, fig_dir)
    plot_analytic_terms(steps, weights, params, decay_time, nominal_teff, env.survey_definition, fig_dir)
    logger.info(f"Plots written to {fig_dir}")


if __name__ == "__main__":
    main()
