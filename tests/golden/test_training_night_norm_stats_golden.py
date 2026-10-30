"""Golden: the training-night NormStats fit on one month, and its match with the global stats of a
`TransitionDataset` on the same nights (needs workspace data)."""
import numpy as np
import pytest

from skyway.configs.paths import (PACKAGED_MODELS_DIR, feature_cache_dir, field_feature_cache_dir, lookups_dir,
                                  workspace)
from skyway.data.dataset import TransitionDataset, fit_training_night_norm_stats
from skyway.data.feature_cache import BinFeatureCache, FieldFeatureCache
from skyway.data.features.field_features import expand_field_feature_names, field_norm_stats
from skyway.data.lookup_tables import TrainLookupTables
from skyway.experiment.held_out_blocks import training_nights
from skyway.experiment.schema import load_and_validate

START, END = "2014-10-01", "2014-10-31"
FIELD_MODEL, BIN_MODEL = "cql_field_v0.1", "bc_v1_nside32_max_feature_set"


def _cfg(model: str):
    """The packaged model's config, with a min_teff drop."""
    cfg = load_and_validate(PACKAGED_MODELS_DIR / model / "configs" / "resolved_config.yaml")
    return cfg.model_copy(update={"data": cfg.data.model_copy(update={"min_teff": 0.3})})


def _field_cache(cfg):
    return FieldFeatureCache.load(field_feature_cache_dir(workspace().des_data), mmap=True, start_date=START,
                                  end_date=END, acceptance=cfg.data.acceptance)


def _bin_cache(cfg):
    return BinFeatureCache.load(feature_cache_dir(workspace().des_data, nside=32, is_azel=True), mmap_bin=True,
                                start_date=START, end_date=END, acceptance=cfg.data.acceptance)


def _data_available() -> bool:
    d = workspace().des_data
    return (field_feature_cache_dir(d).exists() and feature_cache_dir(d, nside=32, is_azel=True).exists()
            and lookups_dir(d).exists())


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _data_available(), reason="workspace feature caches or lookups missing"),
]


@pytest.mark.parametrize("model, load_cache", [(FIELD_MODEL, _field_cache), (BIN_MODEL, _bin_cache)],
                         ids=["field", "bin"])
def test_global_stats_match_the_training_night_dataset(model, load_cache):
    cfg = _cfg(model)
    cache = load_cache(cfg)
    lookups = TrainLookupTables.load_from_dir(lookups_dir(workspace().des_data), acceptance=cfg.data.acceptance)
    train_cache = cache.filter_nights(training_nights(cache.global_df["night"].unique()))
    expected = TransitionDataset(cache=train_cache, cfg=cfg, lookups=lookups, split_role="train").norm_stats

    fitted = fit_training_night_norm_stats(cache, cfg)

    assert fitted.z_score["global_features"] == expected.z_score["global_features"]
    assert fitted.rel_norm["global_features"] == expected.rel_norm["global_features"]


def test_field_stats_are_constant_ranges_and_there_are_no_reward_stats():
    cfg = _cfg(FIELD_MODEL)
    fitted = fit_training_night_norm_stats(_field_cache(cfg), cfg)

    names = expand_field_feature_names(list(cfg.data.field_features))
    assert fitted.z_score["field_features"] == field_norm_stats(names)
    assert fitted.reward is None


def _stats_arrays(prefix: str, norm_stats) -> dict:
    """Mean and std of every fitted global feature, keyed `<prefix><z|rel>/<name>/<mean|std>`."""
    return {f"{prefix}{kind}/{name}/{stat}": np.array(value)
            for kind, stats in (("z", norm_stats.z_score["global_features"]),
                                ("rel", norm_stats.rel_norm["global_features"]))
            for name, entry in stats.items() for stat, value in entry.items()}


def test_global_stats_match_golden(golden):
    field_cfg, bin_cfg = _cfg(FIELD_MODEL), _cfg(BIN_MODEL)
    golden("training_night_norm_stats", exact={}, close={
        **_stats_arrays("field/", fit_training_night_norm_stats(_field_cache(field_cfg), field_cfg)),
        **_stats_arrays("bin/", fit_training_night_norm_stats(_bin_cache(bin_cfg), bin_cfg)),
    })
