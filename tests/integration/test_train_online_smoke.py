"""End to end: S1 template, shrunk -> run-train-online -> run layout -> agent factory -> one validation block of
`SimBlancoEnv` through the offline runner."""
import json
import logging
import pickle
import sys
from pathlib import Path

import gymnasium as gym
import pandas as pd
import pytest
import yaml

from skyway.configs.paths import (OfflineRunPaths, RunPaths, config_template, field_feature_cache_dir,
                                  lookups_dir, workspace)
from skyway.data.lookup_tables import TrainLookupTables
from skyway.data.norm_stats import NormStats
from skyway.data.site_conditions import SiteConditionsTimeline
from skyway.environment.sim_env import SimBlancoEnv
from skyway.experiment.held_out_blocks import HELD_OUT_BLOCKS
from skyway.experiment.schema import ActionConstraints, load_and_validate
from skyway.rl.agent_factory import AgentFactory
from skyway.rl.evaluations.pass_check import METRIC_COLUMNS, SCHEDULERS
from skyway.rl.offline_runner import OfflineRunner
from skyway.scripts import train_online
from skyway.scripts.calibrate_online_reward import load_expert_schedule
from skyway.survey.profiles import DES

TOTAL_STEPS = 2000
EVAL_INTERVAL = 1000
VALIDATION_BLOCK = min(b for b in HELD_OUT_BLOCKS if b.split == "validation")
BLOCK_NIGHTS = 1   # DES nights of the block rolled out


def _data_available() -> bool:
    w = workspace()
    return (field_feature_cache_dir(w.des_data).exists() and lookups_dir(w.des_data).exists()
            and w.site_conditions.exists())


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _data_available(), reason="workspace field feature cache or site conditions missing"),
]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    """A run of the S1 template on CPU, shrunk to TOTAL_STEPS policy steps over 2 workers, NormStats fitted on one
    month."""
    tmp = tmp_path_factory.mktemp("train_online")
    cfg = yaml.safe_load(config_template("online_s1").read_text())
    cfg.update(experiment_name="smoke", parent_dir=str(tmp), device="cpu")
    cfg["data"].update(start_date="2014-10-01", end_date="2014-10-31")
    cfg["train"].update(device="cpu", batch_size=64)
    cfg["online"]["train"].update(total_env_steps=TOTAL_STEPS, eval_interval=EVAL_INTERVAL, num_workers=2,
                                  buffer_capacity=5000, learning_starts=200, epsilon_decay_steps=1000)
    cfg_path = tmp / "online_smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    mp = pytest.MonkeyPatch()
    mp.setattr(sys, "argv", ["run-train-online", "-c", str(cfg_path)])
    try:
        train_online.main()
    finally:
        mp.undo()
        logger = logging.getLogger("skyway")
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
        logger.propagate = True
    (run,) = (tmp / "smoke").iterdir()
    return run


def test_the_run_layout_is_written(run_dir):
    paths = RunPaths(run_dir)
    for path in (paths.resolved_config, paths.norm_stats_json, paths.model_pt, paths.train_metrics):
        assert path.exists(), path
    assert len(list(paths.checkpoints.glob(RunPaths.STEP_CHECKPOINT_GLOB))) == TOTAL_STEPS // EVAL_INTERVAL
    with open(paths.train_metrics, "rb") as f:
        metrics = pickle.load(f)
    assert metrics["env_steps"][-1] >= TOTAL_STEPS
    assert metrics["updates"][-1] > 0


def test_every_evaluation_is_logged_and_the_report_lists_every_metric_for_policy_des_and_greedy(run_dir):
    paths = RunPaths(run_dir)
    validation = [b.first for b in HELD_OUT_BLOCKS if b.split == "validation"]
    with open(paths.evaluation_metrics, "rb") as f:
        evaluations = pickle.load(f)
    with open(paths.train_metrics, "rb") as f:
        checkpoints = pickle.load(f)["env_steps"]
    assert sorted((r.env_steps, r.block) for r in evaluations) == sorted(
        (s, b) for s in checkpoints for b in validation)

    report = paths.pass_check_report.read_text()
    header = next(line for line in report.splitlines() if line.startswith("| seed | block | scheduler"))
    for column in (*METRIC_COLUMNS, *(f"frac RMS {b}" for b in DES.filters)):
        assert f"| {column} |" in header, column
    for scheduler in SCHEDULERS:
        rows = [line for line in report.splitlines() if f"| {scheduler} |" in line]
        assert len(rows) == len(validation), scheduler


class _PinnedReset(gym.Wrapper):
    """Resets to the first BLOCK_NIGHTS DES nights of the validation block, from the block's first window start."""

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options=dict(start_night=str(VALIDATION_BLOCK.first), n_nights=BLOCK_NIGHTS))


def test_the_checkpoint_loads_through_the_agent_factory_and_runs_a_validation_block(run_dir, tmp_path):
    paths = RunPaths(run_dir)
    cfg = load_and_validate(paths.resolved_config)
    saved_stats = NormStats.from_dict(json.loads(paths.norm_stats_json.read_text()))
    lookups = TrainLookupTables.load_from_dir(lookups_dir(workspace().des_data))
    timeline = SiteConditionsTimeline.load(workspace().site_conditions, config=cfg.online.site_conditions)
    env = SimBlancoEnv(cfg=cfg, constraints_cfg=ActionConstraints(), norm_stats=saved_stats,
                       fields=lookups.fields[["ra", "dec"]], expert_schedule=load_expert_schedule(timeline),
                       timeline=timeline, telescope=DES.telescope)

    agent, agent_cfg, norm_stats = AgentFactory().build_agent(model_path_or_alias=str(run_dir), lookups=env.lookups,
                                                              field_choice_method="interp")
    assert agent_cfg == cfg
    assert norm_stats.to_dict() == saved_stats.to_dict()
    outdir = tmp_path / "validation"
    runner = OfflineRunner(agent=agent, policy=agent.policy, cfg=agent_cfg, lookups=env.lookups,
                           telescope=DES.telescope, outdir=outdir)
    runner.run(_PinnedReset(env))
    (night_csv,) = OfflineRunPaths(outdir).nights.glob("*.csv")
    schedule = pd.read_csv(night_csv)
    assert len(schedule) > 0
    assert (schedule["field_id"] >= 0).all()
