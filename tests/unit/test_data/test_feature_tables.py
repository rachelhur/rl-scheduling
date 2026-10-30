"""Consistency of the hand-maintained feature tables: norm rules, default norms, per-band names, constant ranges."""
import pytest

from skyway.configs.constants import _ALLOWED_NORMS_PER_FEATURE, _DEFAULT_NORM_MAPPING, _FILTER_DEP_FEATURE_NAMES
from skyway.data.features.condition_features import compute_condition_features, build_condition_forecasters
from skyway.data.features.glob_features import GLOBAL_FEATURE_RANGES
from skyway.environment.base import _feature_requirements
from skyway.experiment.schema import ConditionForecastersConfig, NormalizationConfig
from skyway.survey.profiles import DES


@pytest.mark.parametrize("feature", sorted(_DEFAULT_NORM_MAPPING))
def test_every_default_norm_is_a_list_of_norms_allowed_for_its_feature(feature):
    norms = _DEFAULT_NORM_MAPPING[feature]
    assert isinstance(norms, list)
    assert feature in _ALLOWED_NORMS_PER_FEATURE
    assert set(norms) <= set(_ALLOWED_NORMS_PER_FEATURE[feature])


def test_the_default_normalization_config_holds_lists():
    assert all(isinstance(v, list) for v in NormalizationConfig().feature_norm_mappings.values())


@pytest.mark.parametrize("feature", sorted(GLOBAL_FEATURE_RANGES))
def test_every_constant_range_feature_is_z_scored_by_default(feature):
    assert _DEFAULT_NORM_MAPPING.get(feature) == ["z_score"]


def test_per_band_requirements_are_per_band_features():
    names = [n for n in _feature_requirements(DES.filters) if n.endswith(f"_{DES.filters[0]}")]
    assert {n[: -len(DES.filters[0]) - 1] for n in names} <= set(_FILTER_DEP_FEATURE_NAMES)


def test_every_condition_feature_has_a_constant_range_or_a_default_norm():
    forecasters = build_condition_forecasters(ConditionForecastersConfig(), dict(seeing=1.0, sky=0.0, cloud=0.0))
    for name in compute_condition_features(forecasters, 0.0):
        base = next((f for f in _FILTER_DEP_FEATURE_NAMES if name.startswith(f"{f}_")
                     and name[len(f) + 1:] in DES.filters), name)
        assert base in GLOBAL_FEATURE_RANGES or base in _DEFAULT_NORM_MAPPING
