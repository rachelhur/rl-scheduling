"""`SimBlancoEnv` through `reset` and `step`, on synthetic DES nights, fields, and site-conditions timeline."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from skyway.configs.constants import ZENITH_EL, ZENITH_FIELD_ID
from skyway.configs.paths import PACKAGED_MODELS_DIR, config_template
from skyway.data.features.glob_features import get_night_boundaries, global_norm_stats
from skyway.data.features.normalizations import build_normalizer_kwargs, setup_feature_names
from skyway.data.lookup_tables import LookupTables
from skyway.data.norm_stats import NormStats
from skyway.data.site_conditions import SiteConditionsTimeline
from skyway.data_quality.sky_transmission import extinction_coefficient
from skyway.environment.sim_env import IDLE_STEP, SimBlancoEnv
from skyway.ephemerides import ephemerides
from skyway.experiment.schema import ActionConstraints, ExperimentConfig, OnlineProgramConfig, load_and_validate
from skyway.math import units
from skyway.math.geometry import angular_separation
from skyway.rl.agent_factory import AgentFactory
from skyway.survey.definitions import DES_NOMINAL_EXPTIME, DES_NOMINAL_VISITS
from skyway.survey.profiles import DES
from skyway.telescope.blanco import BLANCO

TRAIN_BEFORE = [date(2014, 11, 4) + timedelta(days=i) for i in range(7)]   # 11-04 .. 11-10
HELD_OUT = [date(2014, 11, 11), date(2014, 11, 12)]                          # validation block
TRAIN_AFTER = [date(2014, 11, 21), date(2014, 11, 22)]
NIGHTS = TRAIN_BEFORE + HELD_OUT + TRAIN_AFTER
N_EXPOSURES = 30
CADENCE = 120.0
GAP_NIGHT = "2014-11-05"
GAP_AFTER = 10   # exposures before the gap on GAP_NIGHT
GAP_LENGTH = 1200.0
NOMINAL = dict(seeing_source="nominal", sky_source="nominal", cloud_source="nominal")


def _window_start(night: date) -> float:
    """Synthetic DES window start: 30 min after sunset at the survey's sun limit."""
    return get_night_boundaries(night, DES.sun_el_limit)[0] + 1800.0


def _fields(n: int, seed: int = 0) -> pd.DataFrame:
    """Fields near the meridian during the first night's window, indexed by field_id, ra/dec in radians."""
    rng = np.random.default_rng(seed)
    lst = ephemerides.blanco_observer(time=_window_start(NIGHTS[0]) + 2400.0).radec_of("0", "90")[0]
    ra = (lst + rng.uniform(-15, 15, n) * units.deg) % (2 * np.pi)
    dec = rng.uniform(-45, -15, n) * units.deg
    return pd.DataFrame({"ra": ra, "dec": dec}, index=pd.RangeIndex(n, name="field_id"))


def _schedule(fields: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """DES-like exposures: N_EXPOSURES per night at CADENCE, none inside the gap on GAP_NIGHT."""
    rng = np.random.default_rng(seed)
    rows = []
    for night in NIGHTS:
        t0 = _window_start(night)
        for k in range(N_EXPOSURES):
            t = t0 + k * CADENCE + (GAP_LENGTH if str(night) == GAP_NIGHT and k >= GAP_AFTER else 0.0)
            f = int(rng.integers(len(DES.filters)))
            rows.append(dict(night=pd.Timestamp(night), timestamp=t, field_id=int(rng.integers(len(fields))),
                             filter_idx=f, exptime=DES_NOMINAL_EXPTIME[DES.filters[f]]))
    return pd.DataFrame(rows)


def _gap(schedule: pd.DataFrame) -> tuple[float, float]:
    """The skipped exposure gap on GAP_NIGHT: from the end of exposure GAP_AFTER - 1 to the next start."""
    night = schedule[schedule["night"] == pd.Timestamp(GAP_NIGHT)].sort_values("timestamp")
    last = night.iloc[GAP_AFTER - 1]
    return last.timestamp + last.exptime, night.iloc[GAP_AFTER].timestamp


def _timeline(schedule: pd.DataFrame, config) -> SiteConditionsTimeline:
    """One measurement per night, and one skipped exposure gap on GAP_NIGHT if the schedule has that night."""
    first = schedule.groupby("night")["timestamp"].min()
    measurements = pd.DataFrame(dict(night=first.index, t_mid=first.to_numpy() + 45.0, band="i",
                                     seeing=0.9 * units.arcsec, sky_res=0.0, cloud_c=0.0, program_code=0))
    spans = [_gap(schedule)] if pd.Timestamp(GAP_NIGHT) in first.index else []
    gaps = pd.DataFrame(dict(night=[pd.Timestamp(GAP_NIGHT)] * len(spans), start=[a for a, _ in spans],
                             end=[b for _, b in spans], kind=["exposure"] * len(spans),
                             position=["interior"] * len(spans)))
    metadata = dict(instrument_fwhm=BLANCO.parameters.instrument_fwhm_arcsec * units.arcsec,
                    wavelength_exponent=BLANCO.parameters.seeing_wavelength_exponent,
                    k_b={b: float(extinction_coefficient(b)) for b in DES.filters}, config_path=None)
    return SiteConditionsTimeline(measurements, gaps, metadata, config)


@pytest.fixture(scope="module")
def model():
    """The packaged cql_field config and NormStats."""
    factory = AgentFactory()
    model_dir = PACKAGED_MODELS_DIR / factory.packaged_aliases["cql_field"]
    lookups = LookupTables.from_fields_table(pd.DataFrame(dict(ra=[0.1], dec=[-0.5], filter=["g"], count=[1],
                                                               exptime=[90])))
    _, cfg, norm_stats = factory.build_agent(model_path_or_alias=str(model_dir), lookups=lookups,
                                             field_choice_method="interp")
    return cfg, norm_stats


def _env(model, fields=None, schedule=None, **online) -> SimBlancoEnv:
    cfg, norm_stats = model
    fields = _fields(50) if fields is None else fields
    schedule = _schedule(fields) if schedule is None else schedule
    program = OnlineProgramConfig(site_conditions=NOMINAL, **online)
    cfg = cfg.model_copy(update={"online": program})
    return SimBlancoEnv(cfg=cfg, constraints_cfg=ActionConstraints(), norm_stats=norm_stats, fields=fields,
                        expert_schedule=schedule, timeline=_timeline(schedule, program.site_conditions))


@pytest.fixture(scope="module")
def env(model):
    return _env(model)


def _command(env, info, action=None) -> dict:
    """The first valid action, or a given (field_id, filter_idx), as a command."""
    field_id, filter_idx = action or divmod(int(np.flatnonzero(info["action_mask"])[0]), env.nfilters)
    return {"pointing": np.array([env.lookups.fields["ra"][field_id], env.lookups.fields["dec"][field_id]]),
            "filter": filter_idx, "wait": 0}


def _nominal_teff(env, field_id, filter_idx, t_mid) -> float:
    """Truth teff at a pointing and time under the nominal site-conditions configuration."""
    ra, dec = env.lookups.fields["ra"][field_id], env.lookups.fields["dec"][field_id]
    _, el = ephemerides.equatorial_to_topographic(ra=ra, dec=dec, time=t_mid)
    night = env._timeline.night(str(pd.Timestamp(t_mid - 43200, unit="s").date()))
    return float(night.teff([t_mid], [ra], [dec], [el], [DES.filters[filter_idx]])[0])


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_configs_without_an_online_section_validate_unchanged(model):
    cfg, _ = model
    reloaded = ExperimentConfig(**cfg.model_dump(mode="json"))
    assert reloaded.online is None
    assert reloaded == cfg


@pytest.mark.parametrize("bad", [dict(survey_definition="des_wide"),
                                 dict(site_conditions=dict(interpolator="cubic")),
                                 dict(site_conditions=dict(sky_interpolator="nearest")),
                                 dict(site_conditions=dict(qc_gap_rule="bridge_all"))])
def test_unknown_source_and_interpolator_names_fail_at_validation(bad):
    with pytest.raises(ValueError):
        OnlineProgramConfig(**bad)


def test_an_online_program_with_a_normalized_reward_fails_at_validation():
    assert OnlineProgramConfig().reward.norm is None
    with pytest.raises(ValueError, match="unnormalized"):
        OnlineProgramConfig(reward=dict(terms={"slew": 1.0}, norm="minmax"))


# ---------------------------------------------------------------------------
# Survey definition and action set
# ---------------------------------------------------------------------------

def test_reset_sets_the_des_nominal_survey_definition(env):
    _, info = env.reset(seed=0)
    targets = info["survey_progress_tracker"].target_counts
    assert targets.shape == (50, len(DES.filters))
    assert (targets == DES_NOMINAL_VISITS).all()
    np.testing.assert_array_equal(env.lookups.fidfilt_exptime[0], [DES_NOMINAL_EXPTIME[b] for b in DES.filters])


def test_the_action_set_has_no_wait(env):
    _, info = env.reset(seed=0)
    command = _command(env, info)
    assert env.action_space.contains(command)
    assert not env.action_space.contains({**command, "wait": 1})
    with pytest.raises(AssertionError):
        env.step({**command, "wait": 1})


# ---------------------------------------------------------------------------
# Episode sampling
# ---------------------------------------------------------------------------

def test_the_same_seed_gives_the_same_episode(env):
    first_obs, first_info = env.reset(seed=7)
    labels = [env.night_label(i) for i in range(env.max_nights)]
    env.reset(seed=8)
    obs, info = env.reset(seed=7)
    assert [env.night_label(i) for i in range(env.max_nights)] == labels
    assert info["timestamp"] == first_info["timestamp"]
    np.testing.assert_array_equal(obs["global_state"], first_obs["global_state"])
    np.testing.assert_array_equal(obs["candidate_state"], first_obs["candidate_state"])


def test_episodes_start_only_on_training_nights_inside_their_windows(env):
    starts = set()
    schedule = _schedule(_fields(50))
    for seed in range(40):
        _, info = env.reset(seed=seed)
        start = env.night_label(0)
        starts.add(start)
        night = schedule[schedule["night"] == pd.Timestamp(start)]
        assert night["timestamp"].min() <= info["timestamp"] <= (night["timestamp"] + night["exptime"]).max()
    assert starts <= {str(n) for n in TRAIN_BEFORE + TRAIN_AFTER}
    assert len(starts) > 3


def test_an_episode_chains_k_nights_in_des_calendar_order(env):
    seed = next(s for s in range(200) if env.reset(seed=s) and env.night_label(0) == "2014-11-04")
    env.reset(seed=seed)
    assert [env.night_label(i) for i in range(env.max_nights)] == [str(n) for n in TRAIN_BEFORE[:6]]


def test_a_pinned_reset_runs_the_specified_episode(env):
    schedule = _schedule(_fields(50))
    night = schedule[schedule["night"] == pd.Timestamp("2014-11-06")].sort_values("timestamp")
    switch = night.iloc[5].timestamp + 100.0   # after exposure 5 ends, before exposure 6 starts
    _, info = env.reset(options=dict(start_night="2014-11-06", n_nights=2, switch_ts=switch))
    assert [env.night_label(i) for i in range(env.max_nights)] == ["2014-11-06", "2014-11-07", "2014-11-08"]
    assert info["timestamp"] == switch


# ---------------------------------------------------------------------------
# Replay to the switch time
# ---------------------------------------------------------------------------

def test_the_replay_reproduces_des_counts_depth_pointing_and_filter(env):
    schedule = _schedule(_fields(50)).sort_values("timestamp")
    night = schedule[schedule["night"] == pd.Timestamp("2014-11-06")]
    last = night.iloc[12]
    switch = last.timestamp + 30.0   # during exposure 12
    _, info = env.reset(options=dict(start_night="2014-11-06", switch_ts=switch))

    before = schedule[schedule["timestamp"] < switch]
    counts = np.zeros((50, len(DES.filters)), dtype=int)
    depth = np.zeros((50, len(DES.filters)))
    for r in before.itertuples():
        counts[r.field_id, r.filter_idx] += 1
        depth[r.field_id, r.filter_idx] += _nominal_teff(env, r.field_id, r.filter_idx,
                                                         r.timestamp + r.exptime / 2) * r.exptime
    tracker = info["survey_progress_tracker"]
    np.testing.assert_array_equal(tracker.raw_counts, counts)
    np.testing.assert_allclose(tracker.depth, depth, rtol=1e-10)

    assert info["field_id"] == last.field_id
    assert info["timestamp"] == last.timestamp + last.exptime   # first observation after the exposure in progress
    _, _, _, _, info = env.step(_command(env, info, (int(last.field_id), int(last.filter_idx))))
    assert info["step_record"]["filter_change"] is False


def test_a_step_accrues_depth_at_the_truth_teff_of_the_exposure_midpoint(env):
    _, info = env.reset(options=dict(start_night="2014-11-07"))
    field_id, filter_idx = divmod(int(np.flatnonzero(info["action_mask"])[0]), env.nfilters)
    before = info["survey_progress_tracker"].depth[field_id, filter_idx]
    _, _, _, _, info = env.step(_command(env, info, (field_id, filter_idx)))
    exptime = DES_NOMINAL_EXPTIME[DES.filters[filter_idx]]
    t_mid = info["step_record"]["t_start"] + exptime / 2
    expected = _nominal_teff(env, field_id, filter_idx, t_mid) * exptime
    assert info["survey_progress_tracker"].depth[field_id, filter_idx] - before == pytest.approx(expected)
    assert 0.3 < expected / exptime < 1.0


# ---------------------------------------------------------------------------
# Steps: gaps, truncation, termination
# ---------------------------------------------------------------------------

def test_a_step_into_a_skipped_gap_jumps_to_its_end_and_dt_includes_it(env):
    schedule = _schedule(_fields(50))
    start, end = _gap(schedule)
    last_before = schedule[schedule["timestamp"] < start]["timestamp"].max()
    switch = last_before - 10.0   # idle, before DES's last exposure ahead of the gap
    _, info = env.reset(options=dict(start_night=GAP_NIGHT, switch_ts=switch))
    t0 = info["timestamp"]
    assert t0 == switch
    _, _, _, _, info = env.step(_command(env, info))
    assert info["timestamp"] == end
    assert info["dt"] == pytest.approx(end - t0)

    _, info = env.reset(options=dict(start_night=GAP_NIGHT, switch_ts=start + 60.0))
    assert info["timestamp"] == end


def _zenith_dead_time(t: float, env, field_id: int) -> float:
    """Dead time of a slew from the zenith at time t to a field, without a filter change."""
    zenith = ephemerides.blanco_observer(time=t).radec_of('0', '90')
    field = env.lookups.fields["ra"][field_id], env.lookups.fields["dec"][field_id]
    return BLANCO.parameters.dead_time(np.degrees(angular_separation(zenith, field)), False)


def _first_valid(env, info) -> tuple[int, int]:
    return divmod(int(np.flatnonzero(info["action_mask"])[0]), env.nfilters)


def test_a_step_that_jumps_a_skipped_gap_parks_the_telescope_at_zenith(env):
    schedule = _schedule(_fields(50))
    start, end = _gap(schedule)
    switch = schedule[schedule["timestamp"] < start]["timestamp"].max() - 10.0
    _, info = env.reset(options=dict(start_night=GAP_NIGHT, switch_ts=switch))
    assert info["field_id"] != ZENITH_FIELD_ID
    _, _, _, _, info = env.step(_command(env, info))
    assert info["timestamp"] == end
    assert info["field_id"] == ZENITH_FIELD_ID
    field_id, filter_idx = _first_valid(env, info)
    _, _, _, _, info = env.step(_command(env, info, (field_id, filter_idx)))
    assert info["step_record"]["dead_time"] == pytest.approx(_zenith_dead_time(end, env, field_id))


@pytest.mark.parametrize("after_start", [60.0, None])   # switch inside the gap; at its end
def test_a_reset_after_a_skipped_gap_since_des_last_exposure_starts_at_zenith(env, after_start):
    schedule = _schedule(_fields(50))
    start, end = _gap(schedule)
    switch = end if after_start is None else start + after_start
    _, info = env.reset(options=dict(start_night=GAP_NIGHT, switch_ts=switch))
    assert info["timestamp"] == end
    assert info["field_id"] == ZENITH_FIELD_ID
    field_id, filter_idx = _first_valid(env, info)
    _, _, _, _, info = env.step(_command(env, info, (field_id, filter_idx)))
    assert info["step_record"]["dead_time"] == pytest.approx(_zenith_dead_time(end, env, field_id))


def _run(env, info, max_steps=2000):
    """Step the first valid action until the episode ends; return every step's outputs."""
    out = []
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(_command(env, info))
        out.append((obs, terminated, truncated, info))
        if terminated or truncated:
            return out
    raise AssertionError("episode did not end")


def test_truncation_at_the_end_of_the_episode_nights_with_the_next_nights_start_state(env):
    _, info = env.reset(options=dict(start_night="2014-11-07", n_nights=2))
    out = _run(env, info)
    assert all(env.observation_space.contains(obs) for obs, *_ in out)
    assert not any(terminated for _, terminated, _, _ in out)
    *_, (_, _, truncated, info) = out
    assert truncated and info["night_label"] == "2014-11-09" and info["is_new_night"]
    assert info["timestamp"] == _window_start(date(2014, 11, 9))
    assert [i["night_label"] for *_, i in out[:-1]] == sorted(i["night_label"] for *_, i in out[:-1])


def test_a_training_episode_is_truncated_on_reaching_the_first_held_out_night(env):
    seed = next(s for s in range(200) if env.reset(seed=s) and env.night_label(0) == "2014-11-10")
    _, info = env.reset(seed=seed)
    assert env.max_nights == 2
    *steps, (_, _, truncated, info) = _run(env, info)
    assert truncated and info["night_label"] == "2014-11-11"
    assert {i["night_label"] for *_, i in steps} == {"2014-11-10"}


def _nearly_complete_env(model, **online) -> SimBlancoEnv:
    """Two fields DES has completed except field 0 in Y, 5 of 10 exposures in; episode starts on 2014-11-21."""
    fields = _fields(2)
    exposures = [(0, f) for f in range(4) for _ in range(18)] + [(0, 4)] * 5 + [(1, f) for f in range(5) for _ in range(18)]
    nights = [n for n in TRAIN_BEFORE if str(n) != GAP_NIGHT]   # 40 exposures per night, near the meridian
    rows = [dict(night=pd.Timestamp(nights[k // 40]), timestamp=_window_start(nights[k // 40]) + (k % 40) * CADENCE,
                 field_id=field_id, filter_idx=f, exptime=DES_NOMINAL_EXPTIME[DES.filters[f]])
            for k, (field_id, f) in enumerate(exposures)]
    rows += [dict(night=pd.Timestamp(TRAIN_AFTER[0]), timestamp=_window_start(TRAIN_AFTER[0]) + dt, field_id=1,
                  filter_idx=0, exptime=90.0) for dt in (0.0, 7200.0)]   # a two-hour window
    return _env(model, fields=fields, schedule=pd.DataFrame(rows), **online)


def test_termination_only_at_survey_completion_on_depth(model):
    env = _nearly_complete_env(model)
    _, info = env.reset(options=dict(start_night=str(TRAIN_AFTER[0])))
    target_depth = DES_NOMINAL_VISITS * np.array([DES_NOMINAL_EXPTIME[b] for b in DES.filters])
    tracker = info["survey_progress_tracker"]
    assert (tracker.depth[0, :4] >= target_depth[:4]).all() and (tracker.depth[1] >= target_depth).all()
    assert tracker.depth[0, 4] < target_depth[4]
    np.testing.assert_array_equal(np.flatnonzero(info["action_mask"]), [4])

    out = _run(env, info)
    *steps, (_, terminated, truncated, info) = out
    assert terminated and not truncated
    assert info["survey_progress_tracker"].depth[0, 4] >= target_depth[4]
    assert info["survey_progress_tracker"].raw_counts[0, 4] > DES_NOMINAL_VISITS   # counts alone would have masked it
    assert all(i["survey_progress_tracker"].depth[0, 4] < target_depth[4] for *_, i in steps)
    assert not info["action_mask"].any()


def _rising_field_env(model, y_exposures: int):
    """Field 0 near the meridian, done by DES except for y_exposures of 16 in Y; field 1 rises about 40 min later."""
    t0 = _window_start(TRAIN_AFTER[0])
    lst = ephemerides.blanco_observer(time=t0).radec_of("0", "90")[0]
    fields = pd.DataFrame({"ra": [lst, (lst + 75 * units.deg) % (2 * np.pi)], "dec": [-30 * units.deg] * 2},
                          index=pd.RangeIndex(2, name="field_id"))
    filters = [f for f in range(4) for _ in range(16)] + [4] * y_exposures
    rows = [dict(night=pd.Timestamp(TRAIN_BEFORE[0]), timestamp=_window_start(TRAIN_BEFORE[0]) + k * CADENCE,
                 field_id=0, filter_idx=f, exptime=DES_NOMINAL_EXPTIME[DES.filters[f]]) for k, f in enumerate(filters)]
    rows += [dict(night=pd.Timestamp(TRAIN_AFTER[0]), timestamp=t0 + dt, field_id=0, filter_idx=0, exptime=90.0)
             for dt in (0.0, 6 * 3600.0)]
    return _env(model, fields=fields, schedule=pd.DataFrame(rows)), t0


def _airmass(env, field_id, t) -> float:
    _, el = ephemerides.equatorial_to_topographic(ra=env.lookups.fields["ra"][field_id],
                                                  dec=env.lookups.fields["dec"][field_id], time=t)
    return 1.0 / np.sin(el)


def test_with_no_valid_action_at_reset_the_clock_moves_forward_until_one_is_valid(model):
    env, t0 = _rising_field_env(model, y_exposures=16)
    _, info = env.reset(options=dict(start_night=str(TRAIN_AFTER[0])))

    assert (np.flatnonzero(info["action_mask"]) // env.nfilters == 1).all() and info["action_mask"].any()
    k = (info["timestamp"] - t0) / IDLE_STEP
    assert k >= 1 and k == round(k)
    assert _airmass(env, 1, info["timestamp"] - IDLE_STEP) > 1.8 >= _airmass(env, 1, info["timestamp"])


def test_a_step_that_leaves_no_valid_action_moves_the_clock_forward_inside_the_step(model):
    env, t0 = _rising_field_env(model, y_exposures=8)
    _, info = env.reset(options=dict(start_night=str(TRAIN_AFTER[0])))
    np.testing.assert_array_equal(np.flatnonzero(info["action_mask"]), [4])

    while (np.flatnonzero(info["action_mask"]) == 4).all():
        t_before = info["timestamp"]
        _, _, terminated, truncated, info = env.step(_command(env, info, (0, 4)))
        assert not (terminated or truncated)
    exposure_end = info["step_record"]["t_start"] + DES_NOMINAL_EXPTIME["Y"]
    assert info["timestamp"] > exposure_end
    assert info["dt"] == pytest.approx(info["timestamp"] - t_before)
    assert (np.flatnonzero(info["action_mask"]) // env.nfilters == 1).all()
    assert _airmass(env, 1, info["timestamp"]) <= 1.8


# ---------------------------------------------------------------------------
# Window clock and reward
# ---------------------------------------------------------------------------

def _window(schedule: pd.DataFrame, night: str) -> tuple[float, float]:
    """DES's observing window on a night: first exposure start to last exposure end."""
    n = schedule[schedule["night"] == pd.Timestamp(night)]
    return n["timestamp"].min(), (n["timestamp"] + n["exptime"]).max()


def test_dt_counts_only_time_inside_des_windows_across_a_half_night(env):
    schedule = _schedule(_fields(50))
    window_start, window_end = _window(schedule, "2014-11-06")
    switch = window_end - 100.0   # after DES's second-last exposure, before its last
    _, info = env.reset(options=dict(start_night="2014-11-06", n_nights=2, switch_ts=switch))
    assert info["timestamp"] == switch
    _, _, _, _, info = env.step(_command(env, info))
    assert info["night_label"] == "2014-11-07"
    assert info["timestamp"] == _window(schedule, "2014-11-07")[0]
    assert info["dt"] == pytest.approx(100.0)


REWARD_WEIGHTS = {"capped_depth": 1.0, "running_uniformity": 2.0, "slew": 0.5}
TARGET_DEPTH = DES_NOMINAL_VISITS * np.array([DES_NOMINAL_EXPTIME[b] for b in DES.filters])   # [n_filters] (s)


@pytest.fixture(scope="module")
def reward_env(model):
    return _env(model, reward=dict(terms=REWARD_WEIGHTS, norm=None, params={"slew": {"decay_time": 30.0}}))


def _uniformity(depth: np.ndarray) -> float:
    """U = -sum_b Var_f(x_fb) for equal target depths per filter, from depth per field-filter."""
    x = np.minimum(depth, TARGET_DEPTH) / TARGET_DEPTH
    return -float(x.var(axis=0).sum())


def _separation_deg(env, a: int, b: int) -> float:
    ra, dec = env.lookups.fields["ra"].to_numpy(), env.lookups.fields["dec"].to_numpy()
    cos = np.sin(dec[a]) * np.sin(dec[b]) + np.cos(dec[a]) * np.cos(dec[b]) * np.cos(ra[a] - ra[b])
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def test_reward_terms_on_a_step_that_skips_a_gap(reward_env):
    env = reward_env
    schedule = _schedule(_fields(50))
    gap_start, gap_end = _gap(schedule)
    t0 = schedule[schedule["timestamp"] < gap_start]["timestamp"].max() - 10.0
    _, info = env.reset(options=dict(start_night=GAP_NIGHT, switch_ts=t0))
    depth_before = info["survey_progress_tracker"].depth.copy()
    last = schedule[schedule["timestamp"] < t0].sort_values("timestamp").iloc[-1]   # DES's previous exposure
    last_field, last_filter = int(last.field_id), int(last.filter_idx)
    assert info["field_id"] == last_field
    field_id, filter_idx = divmod(int(np.flatnonzero(info["action_mask"])[1]), env.nfilters)

    _, reward, _, _, info = env.step(_command(env, info, (field_id, filter_idx)))
    depth_after = info["survey_progress_tracker"].depth
    assert info["timestamp"] == gap_end

    W = 50 * TARGET_DEPTH.sum()
    T = sum(np.subtract(*_window(schedule, str(n))[::-1]) for n in NIGHTS)
    exposure_end = info["step_record"]["t_start"] + DES_NOMINAL_EXPTIME[DES.filters[filter_idx]]
    gain = depth_after[field_id, filter_idx] - depth_before[field_id, filter_idx]
    u_term = (_uniformity(depth_before) * (exposure_end - t0) + _uniformity(depth_after) * (gap_end - exposure_end)) / T
    dead_time = BLANCO.parameters.dead_time(_separation_deg(env, last_field, field_id), last_filter != filter_idx)
    slew = np.exp(-(dead_time - 28.6) / 30.0)

    expected = {"capped_depth": gain / W, "running_uniformity": u_term, "slew": slew}
    assert info["reward_terms"] == pytest.approx(expected, rel=1e-6)
    assert reward == pytest.approx(sum(REWARD_WEIGHTS[k] * v for k, v in expected.items()), rel=1e-6)
    assert gain > 0 and u_term < 0 and 0 < slew <= 1


def test_capped_depth_pays_depth_up_to_target_and_nothing_past_it(model):
    env = _nearly_complete_env(model, reward=dict(terms={"capped_depth": 1.0}, norm=None))
    _, info = env.reset(options=dict(start_night=str(TRAIN_AFTER[0])))
    W = 2 * TARGET_DEPTH.sum()   # 8100 s
    target = TARGET_DEPTH[4]     # field 0 in Y: 450 s
    rewards, depths = [], [info["survey_progress_tracker"].depth[0, 4]]
    terminated = False
    while not terminated:
        _, reward, terminated, _, info = env.step(_command(env, info, (0, 4)))
        rewards.append(reward)
        depths.append(info["survey_progress_tracker"].depth[0, 4])
    np.testing.assert_allclose(np.array(rewards[:-1]) * W, np.diff(depths)[:-1], rtol=1e-9)
    assert rewards[-1] * W == pytest.approx(target - depths[-2], rel=1e-9)
    assert depths[-1] - depths[-2] > target - depths[-2] > 0   # the last exposure went past target
    assert info["reward_terms"] == {"capped_depth": rewards[-1]}


# ---------------------------------------------------------------------------
# Expert replay (weight calibration)
# ---------------------------------------------------------------------------

def test_the_expert_replay_steps_every_des_exposure_and_pays_its_capped_depth(model):
    env = _env(model, reward=dict(terms=REWARD_WEIGHTS, norm=None, params={"slew": {"decay_time": 30.0}}))
    schedule = _schedule(_fields(50)).sort_values("timestamp", kind="stable").reset_index(drop=True)
    steps = env.replay_expert_schedule()

    np.testing.assert_array_equal(steps["timestamp"].to_numpy(), schedule["timestamp"].to_numpy())
    np.testing.assert_array_equal(steps["field_id"].to_numpy(), schedule["field_id"].to_numpy())
    np.testing.assert_array_equal(steps["filter_idx"].to_numpy(), schedule["filter_idx"].to_numpy())

    depth = np.zeros((50, len(DES.filters)))
    for r in schedule.itertuples():
        depth[r.field_id, r.filter_idx] += _nominal_teff(env, r.field_id, r.filter_idx,
                                                         r.timestamp + r.exptime / 2) * r.exptime
    W = 50 * TARGET_DEPTH.sum()
    assert steps["capped_depth"].sum() == pytest.approx(np.minimum(depth, TARGET_DEPTH).sum() / W, rel=1e-9)


def test_a_pinned_expert_replay_steps_only_the_episode_nights_from_des_state_at_its_start(model):
    env = _env(model)
    schedule = _schedule(_fields(50)).sort_values("timestamp", kind="stable").reset_index(drop=True)
    block = schedule[schedule["night"].isin([pd.Timestamp(n) for n in HELD_OUT])]
    steps = env.replay_expert_schedule(start_night=str(HELD_OUT[0]), n_nights=len(HELD_OUT))

    np.testing.assert_array_equal(steps["timestamp"].to_numpy(), block["timestamp"].to_numpy())
    np.testing.assert_array_equal(steps["field_id"].to_numpy(), block["field_id"].to_numpy())
    # window clock at each step's end moves with DES's exposure ends inside a night
    first_night = steps[steps["night"] == str(HELD_OUT[0])]
    exposure_end = (first_night["timestamp"] + first_night["exptime"]).to_numpy()
    np.testing.assert_allclose(np.diff(first_night["window_time"].to_numpy()), np.diff(exposure_end))
    through_block = schedule[schedule["timestamp"] <= block["timestamp"].max()]
    counts = np.zeros((50, len(DES.filters)), dtype=int)
    np.add.at(counts, (through_block["field_id"], through_block["filter_idx"]), 1)
    np.testing.assert_array_equal(env.get_info()["survey_progress_tracker"].raw_counts, counts)


# ---------------------------------------------------------------------------
# S1 observation
# ---------------------------------------------------------------------------

S1_NEW_FEATURES = ["mean_completion", "mean_depth_completion", "t_window_left", "fwhm_age", "sky_residual",
                   "sky_residual_age", "cloud", "cloud_age"]


def _s1_model(model):
    """The packaged cql_field config with the S1 template's global features and forecasters, its NormStats, and
    the expanded names of the new features."""
    cfg, norm_stats = model
    template = load_and_validate(config_template("online_s1"))
    data = cfg.data.model_copy(update=dict(global_features=template.data.global_features,
                                           condition_forecasters=template.data.condition_forecasters))
    norm_kwargs = build_normalizer_kwargs(data.norm, survey=DES)
    names, _ = setup_feature_names(data.global_features, [], norm_kwargs["cyclical_feature_names"],
                                   norm_kwargs["do_cyclical_norm"], do_filt=True, survey=DES)
    data = data.model_copy(update=dict(state_dim=len(names)))
    new = [n for n in names if any(n == f or n.startswith(f"{f}_") for f in S1_NEW_FEATURES)]
    return cfg.model_copy(update={"data": data}), norm_stats, new


@pytest.fixture(scope="module")
def s1_env(model):
    """SimBlancoEnv with the S1 observation; identity stats for the new features, so their observed values are
    their raw values."""
    cfg, norm_stats, new = _s1_model(model)
    return _env((cfg, norm_stats.with_global_stats({n: {"mean": 0.0, "std": 1.0} for n in new})))


def _feature(env, obs, name) -> float:
    return float(obs["global_state"][env.global_feature_names.index(name)])


def test_the_s1_observation_drops_t_night_and_has_every_new_feature(s1_env):
    names = s1_env.global_feature_names
    assert "t_night" not in names
    for b in DES.filters:
        for f in ("mean_completion", "mean_depth_completion", "sky_residual", "sky_residual_age"):
            assert f"{f}_{b}" in names
    assert {"t_window_left", "fwhm", "fwhm_age", "cloud", "cloud_age"} <= set(names)


def test_mean_completion_per_band_is_des_target_weighted_mean_completion_at_the_switch(s1_env):
    schedule = _schedule(_fields(50)).sort_values("timestamp")
    night = schedule[schedule["night"] == pd.Timestamp("2014-11-06")]
    switch = night.iloc[12].timestamp + night.iloc[12].exptime + 1.0
    obs, _ = s1_env.reset(options=dict(start_night="2014-11-06", switch_ts=switch))

    before = schedule[schedule["timestamp"] < switch]
    depth = np.zeros((50, len(DES.filters)))
    for r in before.itertuples():
        depth[r.field_id, r.filter_idx] += _nominal_teff(s1_env, r.field_id, r.filter_idx,
                                                         r.timestamp + r.exptime / 2) * r.exptime
    for k, b in enumerate(DES.filters):
        visits = int((before["filter_idx"] == k).sum())
        assert _feature(s1_env, obs, f"mean_completion_{b}") == pytest.approx(visits / (50 * DES_NOMINAL_VISITS))
        capped = np.minimum(depth[:, k], TARGET_DEPTH[k]).sum()
        assert _feature(s1_env, obs, f"mean_depth_completion_{b}") == pytest.approx(
            capped / (50 * TARGET_DEPTH[k]), rel=1e-6)
        assert 0 < _feature(s1_env, obs, f"mean_depth_completion_{b}") < _feature(s1_env, obs, f"mean_completion_{b}")


def test_time_left_in_window_counts_hours_to_des_window_end(s1_env):
    schedule = _schedule(_fields(50))
    night = schedule[schedule["night"] == pd.Timestamp("2014-11-06")]
    end = _window_start(date(2014, 11, 6)) + (N_EXPOSURES - 1) * CADENCE + night["exptime"].iloc[-1]
    switch = _window_start(date(2014, 11, 6)) + 3000.0
    obs, info = s1_env.reset(options=dict(start_night="2014-11-06", switch_ts=switch))
    assert _feature(s1_env, obs, "t_window_left") == pytest.approx((end - info["timestamp"]) / 3600.0, rel=1e-6)


def test_nominal_forecasters_fill_the_condition_features_with_nominal_values_and_age_0(model, s1_env):
    obs, info = s1_env.reset(seed=3)
    _, _, _, _, info = s1_env.step(_command(s1_env, info))
    obs, *_ = s1_env.step(_command(s1_env, info))
    # 0.9" zenith i-band atmospheric seeing plus the 0.45" instrument term in quadrature; fwhm is log z-scored
    stats = model[1].z_score["global_features"]["fwhm"]
    expected = (np.log(np.hypot(0.9, 0.45)) - stats["mean"]) / stats["std"]
    assert _feature(s1_env, obs, "fwhm") == pytest.approx(expected, rel=1e-5)
    assert _feature(s1_env, obs, "cloud") == 0.0
    for name in ["fwhm_age", "cloud_age"] + [f"sky_residual{a}_{b}" for a in ("", "_age") for b in DES.filters]:
        assert _feature(s1_env, obs, name) == 0.0


def test_every_s1_observation_over_a_full_episode_lies_in_the_observation_space(s1_env):
    obs, info = s1_env.reset(options=dict(start_night="2014-11-07", n_nights=2))
    assert s1_env.observation_space.contains(obs)
    out = _run(s1_env, info)
    assert out[-1][2]   # truncated
    assert all(s1_env.observation_space.contains(o) for o, *_ in out)


def test_constant_ranges_keep_every_new_feature_within_unit_scale_over_an_episode(model):
    cfg, norm_stats, new = _s1_model(model)
    env = _env((cfg, norm_stats.with_global_stats(global_norm_stats(new))))
    obs, info = env.reset(options=dict(start_night="2014-11-07", n_nights=2))
    observations = [obs] + [o for o, *_ in _run(env, info)]
    idx = [env.global_feature_names.index(n) for n in new]
    values = np.array([o["global_state"][idx] for o in observations])   # [n_steps, n_new]
    assert np.all(np.abs(values) <= 1.0)
