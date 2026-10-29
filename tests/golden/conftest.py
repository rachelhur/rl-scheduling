"""Golden-output tests: each pins what one existing pipeline produces in tests/golden/fixtures/<name>.npz.

Re-record every fixture with `pytest tests/golden --record-golden`, and document the difference in the
commit that changes them.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skyway.configs.paths import PACKAGED_MODELS_DIR
from skyway.rl.agent_factory import AgentFactory

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def golden(request):
    """Compare outputs with a golden fixture, or write the fixture under --record-golden.

    Returns `check(name, exact, close)`: arrays in `exact` must be equal and arrays in `close` must pass
    `np.allclose` (NaN equal to NaN). Only keys stored in the fixture are compared, so outputs added after
    recording do not fail the check.
    """
    def check(name, exact, close=None):
        close = close or {}
        path = FIXTURES / f"{name}.npz"
        if request.config.getoption("--record-golden"):
            FIXTURES.mkdir(exist_ok=True)
            np.savez_compressed(path, **exact, **close)
            return
        assert path.exists(), f"No golden fixture {path}; record it with `pytest tests/golden --record-golden`."
        mismatches = []
        with np.load(path) as recorded:
            for key in recorded.files:
                try:
                    if key in exact:
                        np.testing.assert_array_equal(exact[key], recorded[key], err_msg=key)
                    elif key in close:
                        np.testing.assert_allclose(close[key], recorded[key], rtol=1e-5, atol=1e-8,
                                                   equal_nan=True, err_msg=key)
                    else:
                        mismatches.append(f"{key}: in the fixture but no longer produced")
                except AssertionError as e:
                    mismatches.append(str(e))
        assert not mismatches, f"{name} differs from {path}:\n" + "\n".join(mismatches)
    return check


@pytest.fixture(scope="session")
def cql_field_dir() -> Path:
    """The packaged cql_field model, never a workspace model of the same alias."""
    return PACKAGED_MODELS_DIR / AgentFactory().packaged_aliases["cql_field"]


@pytest.fixture(scope="session")
def fields_deg() -> pd.DataFrame:
    """Fifty synthetic fields in degrees, g and r, one 90 s exposure each, spread over a June night's sky."""
    rng = np.random.default_rng(0)
    ra = rng.uniform(150, 360, 50)
    dec = rng.uniform(-70, -10, 50)
    return pd.DataFrame([
        dict(RA=ra[i], DEC=dec[i], filter=f, count=1, exptime=90, field_name=f"F{i}")
        for i in range(50) for f in "gr"
    ])
