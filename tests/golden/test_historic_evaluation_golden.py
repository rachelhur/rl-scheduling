"""Golden: multi-step historic evaluation of the packaged cql_field on one validation night (needs workspace data)."""
import shutil
from datetime import datetime, timezone

import numpy as np
import pytest

from skyway.configs.experiment_schema import load_and_validate
from skyway.configs.paths import OfflineRunPaths, RunPaths, field_feature_cache_dir, lookups_dir, workspace
from skyway.data.feature_cache import FieldFeatureCache
from skyway.data.splits import NightSplit
from skyway.io.file_io import read_schedule_csv
from skyway.rl.evaluations.evaluator import build_evaluators

NIGHT = "2013-11-10"
T0 = datetime(2013, 11, 10, tzinfo=timezone.utc).timestamp()
CANDIDATE_STRIDE = 100

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (lookups_dir(workspace().des_data).exists()
                            and FieldFeatureCache.exists(field_feature_cache_dir(workspace().des_data))),
                       reason="workspace DES lookups or field feature cache not available"),
]


def test_historic_evaluation_matches_golden(tmp_path, cql_field_dir, golden):
    # Run directory: a copy of the packaged model with a one-night validation split.
    model, run = RunPaths(cql_field_dir), RunPaths(tmp_path)
    run.configs.mkdir()
    run.checkpoints.mkdir()
    shutil.copy(model.resolved_config, run.resolved_config)
    shutil.copy(model.model_pt, run.model_pt)
    NightSplit(train=[], val=[NIGHT], test=[], seed=0).save(run.split_json)

    _, evaluator = build_evaluators(load_and_validate(run.resolved_config), device="cpu", split="val")
    evaluator.run()

    nights = OfflineRunPaths(evaluator.outdir).nights
    schedule = read_schedule_csv(nights / f"{NIGHT}.csv")
    obs = np.load(nights / f"{NIGHT}_obs.npz")
    golden(
        "historic_evaluation",
        exact={"field_id": schedule["field_id"].to_numpy(), "filter_idx": schedule["filter_idx"].to_numpy(),
               "bin_id": schedule["bin_id"].to_numpy(),
               "ms_after_t0": np.round((schedule["timestamp"].to_numpy() - T0) * 1000).astype(np.int64),
               "action_mask": obs["action_masks"]},
        close={"reward": schedule["reward"].to_numpy(),
               "global_state": obs["glob_observations"],
               "candidate_state": obs["candidate_observations"][::CANDIDATE_STRIDE]},
    )
