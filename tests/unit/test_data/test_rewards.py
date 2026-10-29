"""Per-term reward parameters: the slew decay time is settable per term, and saved configs keep today's rewards."""
import numpy as np
import pytest

from skyway.configs.enums import RewardTerm
from skyway.configs.experiment_schema import RewardConfig, load_and_validate
from skyway.configs.paths import PACKAGED_MODELS_DIR, workspace
from skyway.data.rewards import combine_rewards

EXCESS = np.array([0.0, 10.0, 30.0])
SLEW_INPUTS = {RewardTerm.SLEW: lambda: dict(excess_times=EXCESS)}


def test_slew_without_params_decays_over_10_s():
    cfg = RewardConfig(terms={RewardTerm.SLEW: 1.0})
    np.testing.assert_allclose(combine_rewards(cfg, SLEW_INPUTS), [1.0, 0.36787944, 0.04978707], rtol=1e-6)


def test_slew_decay_time_set_per_term():
    cfg = RewardConfig(terms={RewardTerm.SLEW: 2.0}, params={RewardTerm.SLEW: {"decay_time": 30.0}})
    np.testing.assert_allclose(combine_rewards(cfg, SLEW_INPUTS), [2.0, 1.43306262, 0.73575888], rtol=1e-6)


def test_params_for_an_unused_term_are_refused():
    with pytest.raises(ValueError):
        RewardConfig(terms={RewardTerm.TEFF: 1.0}, params={RewardTerm.SLEW: {"decay_time": 30.0}})


SAVED_CONFIGS = sorted([*PACKAGED_MODELS_DIR.glob("*/configs/resolved_config.yaml"),
                        *workspace().deployable_models.glob("**/configs/resolved_config.yaml")])


@pytest.mark.parametrize("path", SAVED_CONFIGS, ids=str)
def test_saved_config_loads_without_reward_params(path):
    reward = getattr(load_and_validate(path).model, "reward", None)
    assert reward is None or reward.params == {}
