"""Online-RL evaluation: the one-step greedy policy, episode scoring, and the evaluation driver."""
import numpy as np
import pandas as pd
import pytest
import torch

from skyway.configs.paths import PACKAGED_MODELS_DIR, RunPaths, config_template
from skyway.data.lookup_tables import LookupTables
from skyway.environment.survey_tracker import SurveyProgressTracker
from skyway.ephemerides import ephemerides
from skyway.experiment.schema import RewardConfig, load_and_validate
from skyway.experiment.held_out_blocks import HELD_OUT_BLOCKS, is_held_out
from skyway.rl.agent_factory import AgentFactory
from skyway.rl.evaluations.online_evaluation import (EpisodeTrace, GreedyAgent, OnlineEvaluator, masked_max_q,
                                                     q_trace, score_episode)
from skyway.rl.evaluations.pass_check import SCHEDULERS, SchedulerScore
from skyway.survey.profiles import DES
from tests.unit.test_environment.test_sim_env import HELD_OUT, _env, _fields, _schedule, model  # noqa: F401

N_FIELDS = 3
TARGET = 10


@pytest.fixture(scope="module")
def s1_cfg():
    return load_and_validate(config_template("online_s1"))


def _lookups() -> LookupTables:
    fields = pd.DataFrame(dict(ra=np.repeat([0.1, 0.2, 0.3], len(DES.filters)), dec=-0.5,
                               filter=list(DES.filters) * N_FIELDS, count=TARGET, exptime=90))
    return LookupTables.from_fields_table(fields, survey=DES)


def _info(counts: np.ndarray, mask: np.ndarray) -> dict:
    targets = np.full((N_FIELDS, len(DES.filters)), TARGET)
    tracker = SurveyProgressTracker(target_counts=targets, min_teff=np.zeros(len(DES.filters)),
                                    initial_counts=counts)
    return dict(action_mask=mask.ravel(), survey_progress_tracker=tracker, timestamp=1.4e9)


# ---------------------------------------------------------------------------
# Greedy policy
# ---------------------------------------------------------------------------

def test_greedy_takes_the_valid_field_filter_furthest_behind_its_bands_mean(s1_cfg):
    counts = np.full((N_FIELDS, len(DES.filters)), 5)
    counts[:, 0] = [4, 2, 8]   # g: completion 0.4, 0.2, 0.8 about a mean of 0.467
    mask = np.ones((N_FIELDS, len(DES.filters)), dtype=bool)
    agent = GreedyAgent(reward_cfg=s1_cfg.online.reward, cfg=s1_cfg, lookups=_lookups())
    grid = ephemerides.HealpixGrid(nside=s1_cfg.data.nside, is_azel=False)

    _, filter_idx, field_id = agent.choose_bin_filter_field({}, _info(counts, mask), grid)
    assert (field_id, filter_idx) == (1, 0)

    mask[1, 0] = False
    _, filter_idx, field_id = agent.choose_bin_filter_field({}, _info(counts, mask), grid)
    assert (field_id, filter_idx) == (0, 0)


def test_greedy_refuses_a_reward_it_cannot_score_from_visit_counts(s1_cfg):
    with pytest.raises(ValueError, match="teff"):
        GreedyAgent(reward_cfg=RewardConfig(terms={"teff": 1.0}, norm=None), cfg=s1_cfg, lookups=_lookups())


# ---------------------------------------------------------------------------
# Episode scoring
# ---------------------------------------------------------------------------

def _depth_tracker(depth_g: list) -> SurveyProgressTracker:
    """Two fields with target depth 100 s in g only, and the given g depth (s)."""
    targets = np.zeros((2, len(DES.filters)), dtype=int)
    targets[:, 0] = 1
    depth = np.zeros((2, len(DES.filters)))
    depth[:, 0] = depth_g
    return SurveyProgressTracker(target_counts=targets, min_teff=np.zeros(len(DES.filters)), initial_depth=depth,
                                 target_depth=targets * 100.0)


def test_an_episode_is_scored_on_j_with_uniformity_as_its_change_and_on_depth_and_dead_time():
    # g depth (50, 0) -> (50, 60) -> (110, 60) -> (110, 80); U = -0.0625 at the start, then -0.0025, -0.04, -0.01
    trace = EpisodeTrace(rewards=np.array([1.0, -2.0, 0.5]), dead_time=np.array([30.0, 40.0, 50.0]),
                         exposure_end=np.array([100.0, 300.0, 400.0]), uniformity=np.array([-0.0025, -0.04, -0.01]),
                         episode_end=1000.0, start=_depth_tracker([50.0, 0.0]), end=_depth_tracker([110.0, 80.0]))
    score = score_episode(trace, planned_time=2000.0, bands=list(DES.filters))

    assert score.stage_return == pytest.approx(-0.5)
    assert score.j_depth == pytest.approx(0.65)                    # capped 50 -> 180 over W = 200
    assert score.j_uniformity == pytest.approx(0.0922937625)       # 4.0347 * 45.75 / 2000
    assert score.j == pytest.approx(0.65 + 0.0922937625)
    assert score.total_depth == pytest.approx(140.0)
    assert score.depth_per_exposure == pytest.approx(140.0 / 3)
    assert score.depth_frac_rms["g"] == pytest.approx(15.0 / 95.0)   # end depth 110, 80
    assert np.isnan(score.depth_frac_rms["r"])                     # no field in plan
    assert score.completion == pytest.approx(0.9)
    assert score.dead_time == pytest.approx(120.0)
    assert score.median_dead_time == pytest.approx(40.0)


def test_the_q_trace_holds_each_states_realized_discounted_return_and_tail_weight():
    trace = q_trace(rewards=np.array([1.0, -2.0, 0.5]), dt=np.array([100.0, 200.0, 300.0]),
                    max_q=np.array([3.0, 2.0, 1.0]), q_end=4.0, timescale_s=200.0)

    np.testing.assert_allclose(trace.discounted_return, [-0.1014962393510519, -1.8160602794142788, 0.5])
    np.testing.assert_allclose(trace.tail_weight, np.exp([-3.0, -2.5, -1.5]))
    np.testing.assert_array_equal(trace.max_q, [3.0, 2.0, 1.0])
    assert trace.q_end == 4.0


class _FixedQ(torch.nn.Module):
    """Q-values 1, 5, 3 for every observation."""

    def __init__(self):
        super().__init__()
        self.q = torch.nn.Parameter(torch.tensor([[1.0, 5.0, 3.0]]))

    def get_q_values(self, x_glob, x_cand):
        return self.q.expand(len(x_glob), -1)


def test_max_q_is_taken_over_valid_actions_and_is_0_when_none_is_valid():
    obs = dict(global_state=np.zeros(2), candidate_state=np.zeros((3, 1)))
    assert masked_max_q(_FixedQ(), obs, np.array([True, False, True])) == 3.0
    assert masked_max_q(_FixedQ(), obs, np.zeros(3, dtype=bool)) == 0.0


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------

TEST_BLOCK_NIGHT = "2015-01-05"


def _schedule_with_a_test_block_night() -> pd.DataFrame:
    """The synthetic DES schedule plus a copy of its last validation night moved onto a test-block night."""
    schedule = _schedule(_fields(50))
    night = schedule[schedule["night"] == pd.Timestamp(HELD_OUT[-1])].copy()
    shift = (pd.Timestamp(TEST_BLOCK_NIGHT) - pd.Timestamp(HELD_OUT[-1])).days
    night["night"] = pd.Timestamp(TEST_BLOCK_NIGHT)
    night["timestamp"] += shift * 86400.0
    return pd.concat([schedule, night], ignore_index=True)


@pytest.fixture(scope="module")
def evaluation(model, tmp_path_factory):
    """Two evaluations of the packaged cql_field policy on the synthetic env under S1's reward."""
    schedule = _schedule_with_a_test_block_night()
    env = _env(model, schedule=schedule, reward=dict(terms={"uniformity": 1.0}, norm=None))
    policy = AgentFactory().build_agent(model_path_or_alias=str(PACKAGED_MODELS_DIR / AgentFactory().packaged_aliases[
        "cql_field"]), lookups=env.lookups, field_choice_method="interp")[0].policy
    run_paths = RunPaths(tmp_path_factory.mktemp("run"))
    evaluator = OnlineEvaluator(make_env=lambda: env, cfg=env.cfg,
                                des_nights=sorted({str(n.date()) for n in schedule["night"]}), run_paths=run_paths,
                                telescope=DES.telescope, timescale_s=120000.0)
    return evaluator.evaluate(policy, env_steps=100), evaluator.evaluate(policy, env_steps=200), run_paths


def test_each_validation_block_with_des_nights_is_evaluated_once_for_policy_des_and_greedy(evaluation):
    first, second, _ = evaluation
    assert [(r.env_steps, r.block) for r in first + second] == [(100, HELD_OUT[0]), (200, HELD_OUT[0])]
    for r in first:
        assert set(r.scores) == set(SCHEDULERS)
        assert all(isinstance(s, SchedulerScore) for s in r.scores.values())
        n = len(r.q_trace.max_q)
        assert n > 0 and len(r.q_trace.discounted_return) == len(r.q_trace.tail_weight) == n
    assert second[0].scores["des"] == first[0].scores["des"]
    assert second[0].scores["greedy"] == first[0].scores["greedy"]


def test_the_rollouts_cover_exactly_the_blocks_des_nights_and_never_a_test_block_night(evaluation):
    _, _, run_paths = evaluation
    nights = {p.stem for p in run_paths.evaluations.rglob("*.csv")}
    assert nights == {str(n) for n in HELD_OUT}
    assert not any(is_held_out(n, [b for b in HELD_OUT_BLOCKS if b.split == "test"]) for n in nights)
