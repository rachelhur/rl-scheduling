"""Online-RL simulation environment: one sampled multi-night episode per reset on DES's observing windows."""
from __future__ import annotations

import logging

from datetime import date
from typing import NamedTuple, Optional

import gymnasium as gym
import numpy as np
import pandas as pd

from skyway.configs.constants import ZENITH_EL, ZENITH_FIELD_ID, ZENITH_FILTER_IDX
from skyway.configs.enums import RewardTerm
from skyway.data.features.condition_features import build_condition_forecasters
from skyway.data.features.glob_features import get_night_boundaries
from skyway.data.lookup_tables import LookupTables
from skyway.data.norm_stats import NormStats
from skyway.data.rewards import reward_term_values
from skyway.data.site_conditions import NightConditions, SiteConditionsTimeline
from skyway.data_quality.seeing import convert_seeing
from skyway.environment.base import StateSnapshot
from skyway.environment.offline_base import BaseBlancoOfflineEnv
from skyway.environment.seeing_model import ConstantSeeingModel
from skyway.ephemerides import ephemerides
from skyway.ephemerides.time_utils import night_key
from skyway.experiment.held_out_blocks import is_held_out, training_nights
from skyway.experiment.schema import ActionConstraints, ExperimentConfig
from skyway.math import units
from skyway.survey.definitions import SURVEY_DEFINITION_SOURCES, EpisodeContext, SurveyDefinition
from skyway.survey.profiles import DES, SurveyProfile
from skyway.telescope.base import TelescopeProfile

logger = logging.getLogger(__name__)

# Clock step while no action is valid (s)
IDLE_STEP = 300.0


class _Night(NamedTuple):
    """One DES night: observing window, sun limits, observing-time (OT) clock at sunset, and window time of every
    earlier DES night (Unix s / s)."""
    window_start: float
    window_end: float
    sunset_ts: float
    sunrise_ts: float
    ot_at_sunset: float
    window_time_before: float


class SimBlancoEnv(BaseBlancoOfflineEnv):
    """
    Online-RL simulation over DES's observing windows, with the site-conditions timeline's skipped gaps jumped.

    Every `reset` draws a training episode from the env's generator: a uniform DES training night, a uniform switch
    time over that night's window outside skipped gaps, and the following DES nights in calendar order up to
    `k_nights`, cut before the first held-out night. The survey state at the switch time is DES's, replayed from
    the expert schedule: visit counts, depth under the stage's truth, last-visit times, and the pointing and filter
    of DES's last exposure that night. The first observation is at the switch time, or at the end of the DES
    exposure in progress then.

    `reset(options=...)` pins an episode: `start_night` ('YYYY-MM-DD', a DES night), optional `n_nights` (default
    `k_nights`) and `switch_ts` (default the window start). A pinned episode is not cut at held-out nights.

    Each night's observing window runs from DES's first exposure start to its last exposure end. `terminated` is
    true when every in-plan field-filter reaches its target depth; `truncated` is true on entering the night after
    the episode's last night (s' is that night's start state), or at the end of the schedule's last DES night.
    `info['dt']` is the step's duration on the window clock, which runs only inside DES's observing windows (skipped
    gaps included), so a step past a half night's window end counts nothing until the next window opens. The reward
    is unnormalized, `sum_k w_k * R_k` over `cfg.online.reward`'s terms, with each unweighted R_k in
    `info['reward_terms']`; running uniformity is integrated on the window clock over the survey definition's planned
    observing time, the summed window length of every DES night. The action mask is on depth, and the action set has
    no wait: while no action is valid, the clock moves forward by IDLE_STEP, inside the step (or the reset) that left
    the mask empty.

    Parameters
    ----------
    cfg : ExperimentConfig
        Field-level config with an online program section (`cfg.online`).
    constraints_cfg : ActionConstraints
        Airmass and sun limits.
    norm_stats : NormStats
        Feature normalization stats.
    fields : pd.DataFrame
        Wide-survey fields indexed by field_id 0..N-1, with `ra` and `dec` in radians; the survey-definition source
        is built from it.
    expert_schedule : pd.DataFrame
        DES's exposures, one row each: `night` (night date), `timestamp` (exposure start, Unix s), `field_id` (into
        `fields`), `filter_idx`, and `exptime` (s).
    timeline : SiteConditionsTimeline
        Site conditions, loaded with `cfg.online.site_conditions`; holds every DES night of the schedule.
    telescope : TelescopeProfile, optional
        Defaults to the survey's telescope.
    survey : SurveyProfile, optional
        Survey profile.
    """

    def __init__(self, *, cfg: ExperimentConfig, constraints_cfg: ActionConstraints, norm_stats: NormStats,
                 fields: pd.DataFrame, expert_schedule: pd.DataFrame, timeline: SiteConditionsTimeline,
                 telescope: Optional[TelescopeProfile] = None, survey: SurveyProfile = DES):
        if cfg.online is None:
            raise ValueError("SimBlancoEnv needs an experiment config with an online program section.")
        self._program = cfg.online
        if timeline.config != self._program.site_conditions:
            raise ValueError("The timeline was loaded with a site-conditions configuration other than cfg.online's.")
        self._timeline = timeline
        self._night_conditions: dict[str, NightConditions] = {}
        self._set_expert_schedule(expert_schedule, constraints_cfg.sun_el_limit)
        self._survey_source = SURVEY_DEFINITION_SOURCES[self._program.survey_definition](fields,
                                                                                          self._window_time_total)
        self._definition: SurveyDefinition = self._survey_source(self.np_random, None)
        self._survey_profile = survey
        lookups = self._lookups_for(self._definition)
        super().__init__(cfg=cfg, constraints_cfg=constraints_cfg, lookups=lookups, norm_stats=norm_stats,
                         telescope=telescope, survey=survey, max_nights=self._program.k_nights + 1)
        if not self.field_level:
            raise ValueError("SimBlancoEnv supports field-level action spaces only.")
        self._reward_cfg = self._program.reward
        self.action_space = gym.spaces.Dict({**self.action_space.spaces, "wait": gym.spaces.Discrete(1)})

        self._training_nights = training_nights(self._des_nights, self._program.held_out_blocks)
        self._replay = self._replay_arrays()
        self._reset_options: dict | None = None
        self._episode_nights: list[str] = []
        self._n_episode_nights = 0
        self._idled = False
        self._crossed_gap = False
        self._step_reward_terms: dict[str, float] = {}

        if cfg.data.condition_forecasters is not None:
            sc = self._program.site_conditions
            self._condition_forecasters = build_condition_forecasters(
                cfg.data.condition_forecasters,
                nominal=dict(seeing=self._nominal_fwhm(), sky=sc.nominal_sky, cloud=sc.nominal_cloud))
        elif "fwhm" in self.global_feature_names:
            self._seeing_model = self._nominal_seeing_model()
        self._validate_feature_config()

    # -----------------------------------------------------------------------
    # Construction helpers
    # -----------------------------------------------------------------------

    @property
    def survey_definition(self) -> SurveyDefinition:
        """The current episode's survey definition."""
        return self._definition

    def _lookups_for(self, definition: SurveyDefinition) -> LookupTables:
        """Lookup tables of a survey definition, in radians."""
        return LookupTables.from_fields_table(definition.fields_table, survey=self._survey_profile)

    def _set_expert_schedule(self, expert_schedule: pd.DataFrame, sun_el_limit: float) -> None:
        """Expert schedule arrays in time order, and every DES night's window, sun limits, OT clock, and window
        clock."""
        df = expert_schedule.sort_values("timestamp", kind="stable")
        self._x_night = np.array([night_key(n) for n in df["night"]])
        self._x_t = df["timestamp"].to_numpy(dtype=float)
        self._x_field = df["field_id"].to_numpy(dtype=int)
        self._x_filter = df["filter_idx"].to_numpy(dtype=int)
        self._x_exptime = df["exptime"].to_numpy(dtype=float)
        self._des_nights = sorted({str(n) for n in self._x_night})
        end = self._x_t + self._x_exptime
        self._nights: dict[str, _Night] = {}
        ot = window_time = 0.0
        for night in self._des_nights:
            is_night = self._x_night == night
            sunset_ts, sunrise_ts = get_night_boundaries(date.fromisoformat(night), sun_el_limit)
            window_start, window_end = float(self._x_t[is_night].min()), float(end[is_night].max())
            self._nights[night] = _Night(window_start, window_end, sunset_ts, sunrise_ts, ot, window_time)
            ot += sunrise_ts - sunset_ts
            window_time += window_end - window_start
        self._window_time_total = window_time

    def _replay_arrays(self) -> dict:
        """Per expert exposure: field-filter index, depth under the stage's truth, and visit time on the OT clock."""
        ra, dec = self._ra_arr[self._x_field], self._dec_arr[self._x_field]
        t_mid = self._x_t + self._x_exptime / 2
        el = np.array([ephemerides.equatorial_to_topographic(ra=r, dec=d, time=t)[1]
                       for r, d, t in zip(ra, dec, t_mid)], dtype=float)
        band = np.array([self.idx2filter[int(f)] for f in self._x_filter])
        teff = np.empty_like(t_mid)
        for night in self._des_nights:
            i = self._x_night == night
            teff[i] = self._conditions(night).teff(t_mid[i], ra[i], dec[i], el[i], band[i])
        accepted = teff > self._band_threshold[self._x_filter]
        night = [self._nights[n] for n in self._x_night]
        ot = np.array([n.ot_at_sunset - n.sunset_ts for n in night]) + self._x_t
        return dict(ff=self._x_field * self.nfilters + self._x_filter,
                    depth=np.where(accepted, teff * self._x_exptime, 0.0), ot=ot)

    def _nominal_fwhm(self) -> float:
        """Delivered i-band zenith FWHM of the nominal seeing (arcsec)."""
        meta = self._timeline.metadata
        fwhm = convert_seeing(self._program.site_conditions.nominal_seeing, to_band="i", to_el=ZENITH_EL,
                              to_instrument=meta["instrument_fwhm"], from_band="i", from_el=ZENITH_EL,
                              from_instrument=0.0, wavelength_exponent=meta["wavelength_exponent"])
        return float(fwhm) / units.arcsec

    def _nominal_seeing_model(self) -> ConstantSeeingModel:
        """Seeing model of the `fwhm` feature: the truth's delivered i-band zenith FWHM, held constant."""
        if self._program.site_conditions.seeing_source != "nominal":
            raise ValueError("SimBlancoEnv serves the 'fwhm' feature only under nominal seeing truth.")
        return ConstantSeeingModel(zenith_seeing=self._nominal_fwhm(), ref_band="i",
                                   wavelength_exponent=self._timeline.metadata["wavelength_exponent"])

    def _conditions(self, night: str) -> NightConditions:
        """Site conditions of a DES night, built once."""
        if night not in self._night_conditions:
            self._night_conditions[night] = self._timeline.night(night)
        return self._night_conditions[night]

    # -----------------------------------------------------------------------
    # Episode sampling
    # -----------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> tuple[dict, dict]:
        """Draw (or pin, through `options`) an episode and return its first observation and info."""
        self._reset_options = options
        return super().reset(seed=seed, options=options)

    def _begin_episode(self) -> None:
        rng = self.np_random
        opts = self._reset_options or {}
        pinned = "start_night" in opts
        if pinned:
            start = night_key(opts["start_night"])
            if start not in self._nights:
                raise ValueError(f"Pinned start night {start} is not a DES night of the expert schedule.")
        else:
            if not self._training_nights:
                raise ValueError("The expert schedule has no DES training night to start an episode on.")
            start = str(rng.choice(self._training_nights))
        i0 = self._des_nights.index(start)
        nights = self._des_nights[i0:i0 + int(opts.get("n_nights", self._program.k_nights))]
        if not pinned:
            held = [is_held_out(n, self._program.held_out_blocks) for n in nights]
            nights = nights[:held.index(True)] if any(held) else nights
        self._n_episode_nights = len(nights)
        self._episode_nights = self._des_nights[i0:i0 + len(nights) + 1]
        self.max_nights = len(self._episode_nights)

        window = self._nights[start]
        definition = self._survey_source(rng, EpisodeContext(start, window.window_start, window.window_end))
        if definition is not self._definition:
            self._definition = definition
            self.set_survey_definition(self._lookups_for(definition))
            self._replay = self._replay_arrays()

        switch = float(opts["switch_ts"]) if "switch_ts" in opts else (
            window.window_start if pinned else self._sample_switch_time(rng, start))
        self._switch_snapshot = self._replayed_state(start, switch)
        super()._begin_episode()
        self._idled = self._crossed_gap = False
        self._idle_until_valid()

    def _sample_switch_time(self, rng: np.random.Generator, night: str) -> float:
        """Uniform time over a night's observing window outside its skipped gaps."""
        w = self._nights[night]
        free, lo = [], w.window_start
        for a, b in self._conditions(night).skipped:
            a, b = max(a, w.window_start), min(b, w.window_end)
            if a > lo:
                free.append((lo, a))
            lo = max(lo, b)
        if lo < w.window_end:
            free.append((lo, w.window_end))
        free = np.array(free)
        lengths = free[:, 1] - free[:, 0]
        cum = np.cumsum(lengths)
        u = rng.uniform(0.0, cum[-1])
        k = min(int(np.searchsorted(cum, u, side="right")), len(free) - 1)
        return float(free[k, 1] - (cum[k] - u))

    def _replayed_state(self, night: str, switch: float) -> StateSnapshot:
        """DES's survey state at the switch time, from every expert exposure that starts before it."""
        n = int(np.searchsorted(self._x_t, switch, side="left"))
        size = self.nfields * self.nfilters
        ff = self._replay["ff"][:n]
        counts = np.bincount(ff, minlength=size).reshape(self.nfields, self.nfilters)
        depth = np.bincount(ff, weights=self._replay["depth"][:n], minlength=size).reshape(self.nfields, self.nfilters)
        last_visit_ot = np.full(size, np.nan)
        np.fmax.at(last_visit_ot, ff, self._replay["ot"][:n])
        clock, field_id, filter_idx, last_end = switch, ZENITH_FIELD_ID, ZENITH_FILTER_IDX, -np.inf
        if n > 0 and self._x_night[n - 1] == night:
            last_end = self._x_t[n - 1] + self._x_exptime[n - 1]
            clock = max(switch, last_end)
            field_id, filter_idx = int(self._x_field[n - 1]), int(self._x_filter[n - 1])
        start = self._skip(night, clock)
        if any(last_end < b <= start for _, b in self._conditions(night).skipped):   # parked across the gap
            field_id, filter_idx = ZENITH_FIELD_ID, ZENITH_FILTER_IDX
        return StateSnapshot(timestamp=start, field_id=field_id, filter_idx=filter_idx,
                             counts_cur=counts, last_visit_ot_cur=last_visit_ot.reshape(self.nfields, self.nfilters),
                             depth_cur=depth)

    def _skip(self, night: str, ts: float) -> float:
        """The end of the skipped gap holding ts, else ts."""
        t = self._conditions(night).skip_to(ts)
        return ts if t is None else t

    # -----------------------------------------------------------------------
    # BaseBlancoOfflineEnv hooks
    # -----------------------------------------------------------------------

    def night_label(self, night_idx: int) -> str:
        """The night's date, e.g. '2017-08-15'."""
        return self._episode_nights[night_idx]

    def _get_night_config(self, night_idx: int) -> dict:
        night = self._episode_nights[night_idx]
        w = self._nights[night]
        start_ts = (self._switch_snapshot.timestamp if night_idx == 0
                    else self._skip(night, w.window_start))
        return dict(start_ts=start_ts, end_ts=w.window_end, sunset_ts=w.sunset_ts, sunrise_ts=w.sunrise_ts,
                    ot_at_sunset=w.ot_at_sunset)

    def _build_night_start_snapshot(self, night_idx: int) -> StateSnapshot:
        if night_idx == 0:
            return self._switch_snapshot
        return StateSnapshot(timestamp=self._get_night_config(night_idx)["start_ts"])

    def _advance_after_action(self, action: dict) -> None:
        """Take the exposure, then move the clock forward while no action is valid."""
        self._idled = self._crossed_gap = False
        super()._advance_after_action(action)
        if not self._replay_mode:
            self._idle_until_valid()

    def _idle_until_valid(self) -> None:
        """Advance the clock by IDLE_STEP, jumping skipped gaps and rolling nights, until an action is valid or the
        episode ends; park the telescope at zenith if the clock jumped a skipped gap since the step or reset."""
        while not (self._update_action_masks().any() or self._episode_terminated() or self._episode_truncated()):
            self._idled = True
            self._ts = self._skip_downtime(self._ts + IDLE_STEP)
            if self._ts >= min(self._sunrise_ts, self._night_end_ts):
                if self._night_idx + 1 < self.max_nights:
                    self._start_new_night()
                    self._is_new_night = True
                else:
                    self._ts = self._night_end_ts
        if self._crossed_gap:
            self._apply_state_snapshot(StateSnapshot(timestamp=self._ts))

    def _state_timestamp(self) -> float:
        """The clock after idling, else the base env's state time."""
        return self._ts if self._idled else super()._state_timestamp()

    def _skip_downtime(self, ts: float) -> float:
        """Jump to the end of the timeline's skipped gap holding ts, and record the jump; no jump in replay mode."""
        if self._replay_mode:
            return ts
        t = self._skip(self._episode_nights[self._night_idx], ts)
        self._crossed_gap |= t != ts
        return t

    def _record_visit(self, field_id: int, filter_idx: int = None) -> None:
        """Count the visit and accrue the exposure's depth under the stage's truth."""
        super()._record_visit(field_id=field_id, filter_idx=filter_idx)
        self._survey_progress_tracker.accrue_depth(field_id, filter_idx, self._teff_pred(self._step_record),
                                                   self._get_exposure_time(field_id, filter_idx))

    def _cache_step_reward_inputs(self, s: dict) -> None:
        """Also store, for the configured terms, the exposed field-filter's depth, U, and the window clock at the
        step's start and the exposure's end, all before the exposure.

        Parameters
        ----------
        s : dict
            Step record with field_id, filter_idx, and t_start; gains depth_before, uniformity_before,
            window_time_start, and window_time_exposure_end.
        """
        super()._cache_step_reward_inputs(s)
        tracker = self._survey_progress_tracker
        if self._uses_reward_term(RewardTerm.CAPPED_DEPTH):
            s['depth_before'] = float(tracker.depth[s['field_id'], s['filter_idx']])
        if self._uses_reward_term(RewardTerm.RUNNING_UNIFORMITY):
            exposure_end = s['t_start'] + self._get_exposure_time(s['field_id'], s['filter_idx'])
            s['uniformity_before'] = tracker.depth_uniformity()
            s['window_time_start'] = self._window_time(self._ts)
            s['window_time_exposure_end'] = self._window_time(exposure_end)

    def _reward_term_inputs(self) -> dict:
        """The base env's term inputs plus capped depth and running uniformity, on the window clock."""
        s = self._step_record
        tracker = self._survey_progress_tracker
        ff = s['field_id'], s['filter_idx']
        return {
            **super()._reward_term_inputs(),
            RewardTerm.CAPPED_DEPTH: lambda: dict(
                depth_before=np.array([s['depth_before']]), depth_after=np.array([tracker.depth[ff]]),
                target_depth=np.array([tracker.target_depth[ff]]), total_target_depth=float(tracker.target_depth.sum())),
            RewardTerm.RUNNING_UNIFORMITY: lambda: dict(
                uniformity_before=np.array([s['uniformity_before']]),
                uniformity_after=np.array([tracker.depth_uniformity()]),
                time_before=np.array([s['window_time_exposure_end'] - s['window_time_start']]),
                time_after=np.array([self._window_time(self._ts) - s['window_time_exposure_end']]),
                planned_time=self._definition.planned_observing_time),
        }

    def _get_rewards(self) -> float:
        """Unnormalized reward of the last step, sum_k w_k * R_k, keeping each term's unweighted R_k.

        Returns
        -------
        float
            Reward; 0.0 when the step took no exposure.
        """
        self._step_reward_terms = {}
        if self._step_record is None:
            return 0.0
        values = reward_term_values(self._reward_cfg, self._reward_term_inputs())
        self._step_reward_terms = {term.value: float(v[0]) for term, v in values.items()}
        return float(sum(w * self._step_reward_terms[term.value] for term, w in self._reward_cfg.terms.items()))

    def _predict_teff(self, s: dict) -> float:
        """Truth teff of a step's exposure at its midpoint, `t_start + exptime / 2`, from the site-conditions timeline.

        Parameters
        ----------
        s : dict
            Step record with field_id, filter_idx, and t_start (Unix s).

        Returns
        -------
        float
            Teff.
        """
        t_mid = s['t_start'] + self._get_exposure_time(s['field_id'], s['filter_idx']) / 2
        ra, dec = self._ra_arr[s['field_id']], self._dec_arr[s['field_id']]
        _, el = ephemerides.equatorial_to_topographic(ra=ra, dec=dec, time=t_mid)
        night = self._conditions(self._episode_nights[self._night_idx])
        return float(night.teff([t_mid], [ra], [dec], [el], [self.idx2filter[s['filter_idx']]])[0])

    def _incomplete_mask(self) -> np.ndarray:
        """Field-filters whose depth is below target depth."""
        return self._survey_progress_tracker.get_depth_incomplete_mask()

    def _episode_terminated(self) -> bool:
        return self._survey_progress_tracker.check_depth_completion()

    def _episode_truncated(self) -> bool:
        """Entered the night after the episode's last night, or reached the end of the schedule's last night."""
        if self._night_idx >= self._n_episode_nights:
            return True
        no_next = len(self._episode_nights) == self._n_episode_nights
        return no_next and self._night_idx == self._n_episode_nights - 1 and self._ts >= self._night_end_ts

    def _window_time(self, ts: float) -> float:
        """Window clock: DES window time from the first DES night's window start to ts on the current night (s)."""
        w = self._nights[self._episode_nights[self._night_idx]]
        return w.window_time_before + min(max(ts - w.window_start, 0.0), w.window_end - w.window_start)

    def step(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        """Gymnasium step; `info['dt']` is the step's duration on the window clock, and `info['reward_terms']` each
        configured term's unweighted value."""
        window_time_before = self._window_time(self._ts)
        obs, reward, terminated, truncated, info = super().step(action)
        info["dt"] = self._window_time(self._ts) - window_time_before
        info["reward_terms"] = dict(self._step_reward_terms)
        return obs, reward, terminated, truncated, info

    def replay_expert_schedule(self, start_night: Optional[str] = None, n_nights: Optional[int] = None) -> pd.DataFrame:
        """Step DES's expert schedule in calendar order, each exposure starting at its archived time.

        Runs one pinned episode, from the start of `start_night`'s window (default the first DES night) over
        `n_nights` DES nights (default every DES night from it), from DES's survey state at its start, with the action
        mask, idling, and gap jumps off. Nights roll
        forward only: an exposure of a night the env has already left (one that ends after the env's sunrise rolls
        it) is stepped on the env's night, and their number is logged. Window time between one exposure's end and
        the next aligned step's start (DES's idle time; negative where DES started sooner than the modelled dead
        time), and after the last exposure, is added to the previous step's running uniformity at that step's U
        after its exposure.

        Returns
        -------
        pd.DataFrame
            One row per expert exposure: `night`, `timestamp` (exposure start, Unix s), `field_id`, `filter_idx`,
            `exptime` (DES's, s), `dead_time` (modelled, s), `window_time` (window clock at the step's end, s), each
            configured term's unweighted value, and `uniformity_<band>` (U's per-band terms after the exposure).
        """
        start = self._des_nights[0] if start_night is None else night_key(start_night)
        i0 = self._des_nights.index(start)
        nights = self._des_nights[i0:] if n_nights is None else self._des_nights[i0:i0 + n_nights]
        self.reset(options=dict(start_night=start, n_nights=len(nights), switch_ts=self._nights[start].window_start))
        in_episode = np.isin(self._x_night, nights)
        tracker = self._survey_progress_tracker
        fold = RewardTerm.RUNNING_UNIFORMITY.value if self._uses_reward_term(RewardTerm.RUNNING_UNIFORMITY) else None
        planned_time = self._definition.planned_observing_time
        rows = []
        n_off_night = 0
        self._replay_mode = True
        try:
            for night, t, field_id, filter_idx, exptime in zip(
                    self._x_night[in_episode], self._x_t[in_episode], self._x_field[in_episode],
                    self._x_filter[in_episode], self._x_exptime[in_episode]):
                window_time_end, uniformity_end = self._window_time(self._ts), tracker.depth_uniformity()
                while self._episode_nights[self._night_idx] < night:
                    self._start_new_night()
                n_off_night += self._episode_nights[self._night_idx] != night
                self.align_exposure_start(t, int(field_id), int(filter_idx))
                if rows and fold:
                    rows[-1][fold] += uniformity_end * (self._window_time(self._ts) - window_time_end) / planned_time
                command = {"pointing": np.array([self._ra_arr[field_id], self._dec_arr[field_id]]),
                           "filter": int(filter_idx), "wait": 0}
                _, _, _, _, info = self.step(command)
                per_band = tracker.depth_uniformity_per_filter()
                rows.append(dict(night=str(night), timestamp=float(t), field_id=int(field_id),
                                 filter_idx=int(filter_idx), exptime=float(exptime),
                                 dead_time=info["step_record"]["dead_time"], window_time=self._window_time(self._ts),
                                 **info["reward_terms"],
                                 **{f"uniformity_{self.idx2filter[k]}": float(u) for k, u in enumerate(per_band)}))
        finally:
            self._replay_mode = False
        if n_off_night:
            logger.warning(f"{n_off_night} expert exposures were stepped after the env rolled past their night.")
        last = self._nights[nights[-1]]
        if rows and fold:
            rows[-1][fold] += tracker.depth_uniformity() * (
                last.window_time_before + last.window_end - last.window_start - self._window_time(self._ts)) / planned_time
        return pd.DataFrame(rows)
