"""Golden: the bin and field feature caches on the `precompute-train-features --test` slice (needs workspace data)."""
import hashlib

import numpy as np
import pytest

from skyway.configs.paths import lookups_dir, workspace
from skyway.data.feature_cache import BinFeatureCache, FieldFeatureCache
from skyway.data.lookup_tables import TrainLookupTables
from skyway.ephemerides.ephemerides import HealpixGrid
from skyway.scripts.precompute_features import compute_field_cache, load_exposures

CANDIDATE_STRIDE = 250

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (workspace().des_fits.exists() and lookups_dir(workspace().des_data).exists()),
                       reason="workspace DES FITS or lookups not available"),
]


def _cache_arrays(prefix, cache, candidate_features, candidate_feature_names):
    """Every global_df column (text and dates as str), each candidate feature's SHA-256 over all rows and its
    values at every CANDIDATE_STRIDE-th row, and the transitions."""
    numeric = cache.global_df.select_dtypes(include=[np.number, bool]).columns
    arrays = {f"{prefix}global/{c}": col.to_numpy() if c in numeric else col.to_numpy(dtype=str)
              for c, col in cache.global_df.items()}
    for i, name in enumerate(candidate_feature_names):
        feature = np.ascontiguousarray(candidate_features[:, :, i])
        arrays[f"{prefix}candidate_sha256/{name}"] = np.array(hashlib.sha256(feature).hexdigest())
        arrays[f"{prefix}candidate/{name}"] = feature[::CANDIDATE_STRIDE]
    arrays |= {f"{prefix}{k}": getattr(cache, k)
               for k in ("state_idxs", "current_state_idxs", "next_state_idxs", "slew_distances")}
    return arrays


def test_feature_caches_match_golden(tmp_path, golden):
    df, interruptions = load_exposures(workspace().des_fits, test=True)
    lookups = TrainLookupTables.load_from_dir(lookups_dir(workspace().des_data))
    bin_cache = BinFeatureCache.compute(df=df, lookups=lookups, hpGrid=HealpixGrid(nside=16, is_azel=False))
    compute_field_cache(tmp_path, df, lookups, interruptions)
    field_cache = FieldFeatureCache.load(tmp_path, mmap=False)

    golden("feature_cache", exact={
        **_cache_arrays("bin/", bin_cache, bin_cache.bin_features, bin_cache.bin_feature_names),
        **_cache_arrays("field/", field_cache, field_cache.field_features, field_cache.field_feature_names),
        **{f"field/tiling/{k}": v for k, v in field_cache.field_tiling.items()},
    })
