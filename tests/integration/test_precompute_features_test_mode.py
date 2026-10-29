"""End to end: precompute-train-features --test --field_features runs and writes no field cache into the data dir."""
import logging
import sys

import pytest

from skyway.configs.paths import field_feature_cache_dir, lookups_dir, workspace
from skyway.scripts import precompute_features

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (workspace().des_fits.exists() and lookups_dir(workspace().des_data).exists()),
                       reason="workspace DES FITS or lookups not available"),
]


def test_field_test_mode_leaves_data_dir_without_field_cache(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    lookups_dir(data_dir).symlink_to(lookups_dir(workspace().des_data))
    monkeypatch.setattr(sys, "argv", ["precompute-train-features", "--test", "--field_features",
                                      "--fits_path", str(workspace().des_fits), "--data_dir", str(data_dir)])
    try:
        precompute_features.main()
    finally:
        # Undo configure_logger: close its handlers and re-attach the skyway logger to the root logger.
        logger = logging.getLogger("skyway")
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
        logger.propagate = True

    assert not field_feature_cache_dir(data_dir).exists()
    assert sorted(p.name for p in data_dir.iterdir()) == ["lookups"]
