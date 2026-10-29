"""`BaseBlancoEnv.set_survey_definition`: an env switched to a survey definition matches one built on it."""
import numpy as np
import pandas as pd
import pytest

from skyway.configs.experiment_schema import ActionConstraints
from skyway.configs.paths import PACKAGED_MODELS_DIR
from skyway.data.lookup_tables import LookupTables
from skyway.environment.offline_env import OfflineBlancoEnv, resolve_observing_windows
from skyway.rl.agent_factory import AgentFactory

NIGHTS = ["2026-06-24-half2"]


def _lookups(seed: int, n_fields: int, filters: str, count: int) -> LookupTables:
    rng = np.random.default_rng(seed)
    ra, dec = rng.uniform(150, 360, n_fields), rng.uniform(-70, -10, n_fields)
    df = pd.DataFrame([dict(RA=ra[i], DEC=dec[i], filter=f, count=count, exptime=90, field_name=f"F{i}")
                       for i in range(n_fields) for f in filters])
    return LookupTables.from_fields_table(df, radec_units="deg")


@pytest.fixture(scope="module")
def model():
    factory = AgentFactory()
    model_dir = PACKAGED_MODELS_DIR / factory.packaged_aliases["cql_field"]
    _, cfg, norm_stats = factory.build_agent(model_path_or_alias=str(model_dir), lookups=_lookups(0, 5, "g", 1),
                                             field_choice_method="interp")
    return cfg, norm_stats


def _env(model, lookups: LookupTables) -> OfflineBlancoEnv:
    cfg, norm_stats = model
    constraints = ActionConstraints()
    return OfflineBlancoEnv(cfg=cfg, constraints_cfg=constraints, lookups=lookups, norm_stats=norm_stats,
                            observing_windows=resolve_observing_windows(constraints.sun_el_limit,
                                                                        observing_nights=NIGHTS),
                            initial_fwhm=0.9)


def _first_command(env, info) -> dict:
    action = int(np.flatnonzero(info["action_mask"])[0])
    field_id, filter_idx = divmod(action, env.nfilters)
    return {"pointing": np.array([env.lookups.fields["ra"][field_id], env.lookups.fields["dec"][field_id]]),
            "filter": filter_idx, "wait": 0}


def _assert_same(out, expected):
    (obs, info), (obs_exp, info_exp) = out, expected
    for key in ("global_state", "candidate_state"):
        np.testing.assert_allclose(obs[key], obs_exp[key], err_msg=key)
    np.testing.assert_array_equal(info["action_mask"], info_exp["action_mask"])
    for attr in ("raw_counts", "target_counts"):
        np.testing.assert_array_equal(getattr(info["survey_progress_tracker"], attr),
                                      getattr(info_exp["survey_progress_tracker"], attr), err_msg=attr)


def test_second_survey_definition_leaves_nothing_from_the_first(model):
    first, second = _lookups(0, 50, "gr", 1), _lookups(1, 30, "gri", 2)
    switched, fresh = _env(model, first), _env(model, second)
    switched.reset(seed=0)
    switched.step(_first_command(switched, switched.get_info()))

    switched.set_survey_definition(second)
    out, expected = switched.reset(seed=0), fresh.reset(seed=0)
    _assert_same(out, expected)
    assert switched.observation_space.contains(out[0])

    command = _first_command(fresh, expected[1])
    stepped, stepped_exp = switched.step(command), fresh.step(command)
    _assert_same((stepped[0], stepped[4]), (stepped_exp[0], stepped_exp[4]))
    assert stepped[1] == pytest.approx(stepped_exp[1])
