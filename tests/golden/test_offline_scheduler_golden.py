"""Golden: run-offline-scheduler on 50 synthetic fields, packaged cql_field, 2 half nights, constant seeing."""
import logging
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from skyway.configs.paths import OfflineRunPaths
from skyway.io.file_io import read_schedule_csv
from skyway.scripts import run_offline_scheduler

NIGHTS = ["2026-06-24-half2", "2026-06-25-half1"]
T0 = datetime(2026, 6, 25, tzinfo=timezone.utc).timestamp()


def test_offline_scheduler_matches_golden(tmp_path, monkeypatch, fields_deg, cql_field_dir, golden):
    fields_csv = tmp_path / "fields.csv"
    fields_deg.to_csv(fields_csv, index=False)
    outdir = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["run-offline-scheduler", "-m", str(cql_field_dir), "--fields", str(fields_csv),
                                      "-d", *NIGHTS, "-o", str(outdir), "--initial_fwhm", "0.9",
                                      "--save_state_features"])
    try:
        run_offline_scheduler.main()
    finally:
        # Undo configure_logger: close its handlers and re-attach the skyway logger to the root logger.
        logger = logging.getLogger("skyway")
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
        logger.propagate = True

    nights = OfflineRunPaths(outdir).nights
    schedule = pd.concat([read_schedule_csv(nights / f"{n}.csv") for n in NIGHTS])
    obs = [np.load(nights / f"{n}_obs.npz") for n in NIGHTS]
    golden(
        "offline_scheduler",
        exact={"field_id": schedule["field_id"].to_numpy(), "filter_idx": schedule["filter_idx"].to_numpy(),
               "bin_id": schedule["bin_id"].to_numpy(),
               "ms_after_t0": np.round((schedule["timestamp"].to_numpy() - T0) * 1000).astype(np.int64),
               "action_mask": np.concatenate([o["action_masks"] for o in obs])},
        close={"reward": schedule["reward"].to_numpy(),
               "global_state": np.concatenate([o["glob_observations"] for o in obs]),
               "candidate_state": np.concatenate([o["candidate_observations"] for o in obs])},
    )
