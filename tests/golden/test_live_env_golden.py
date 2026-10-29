"""Golden: AIModelRunner's look-ahead chunk on the offline golden's fields, with mock telemetry at a fixed time."""
from datetime import datetime, timezone

import numpy as np

from skyway.data.lookup_tables import LookupTables
from skyway.live_scheduler.client import MockTelescopeClient
from skyway.live_scheduler.model_runner import AIModelRunner

NOW = datetime(2026, 6, 25, 3, 0, tzinfo=timezone.utc).timestamp()
LOOK_AHEAD_STEPS = 20


class FixedClock:
    def now(self, real=False):
        return NOW


def test_live_env_matches_golden(tmp_path, fields_deg, cql_field_dir, golden):
    lookup_dir = tmp_path / "lookups"
    LookupTables.build_lookups_from_fields(fields_df=fields_deg, outdir=lookup_dir, write_to_disk=True,
                                           radec_units="deg")
    runner = AIModelRunner(model_path_or_alias=str(cql_field_dir), field_lookup_dir=lookup_dir, clock=FixedClock())

    seen = {"global_state": [], "candidate_state": [], "action_mask": [], "reward": []}
    choose, step = runner.agent.choose_bin_filter_field, runner.env.step

    def recording_choose(obs, info, hpGrid, epsilon=None):
        seen["global_state"].append(obs["global_state"])
        seen["candidate_state"].append(obs["candidate_state"])
        seen["action_mask"].append(info["action_mask"])
        return choose(obs, info, hpGrid, epsilon)

    def recording_step(action):
        out = step(action)
        seen["reward"].append(out[1])
        return out

    runner.agent.choose_bin_filter_field = recording_choose
    runner.env.step = recording_step
    chunk = runner.generate_chunk(telemetry=MockTelescopeClient(clock=FixedClock()).get_telemetry(),
                                  chunk_size=LOOK_AHEAD_STEPS)

    golden(
        "live_env",
        exact={"field_id": chunk["field_id"].to_numpy(), "filter": chunk["filter"].to_numpy(dtype=str),
               "bin_idx": chunk["bin_idx"].to_numpy(), "seconds_after_now": chunk["timestamp"].to_numpy() - NOW,
               "action_mask": np.stack(seen["action_mask"])},
        close={"reward": np.array(seen["reward"]),
               "global_state": np.stack(seen["global_state"]),
               "candidate_state": np.stack(seen["candidate_state"])},
    )
