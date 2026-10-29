import numpy as np

from skyway.data_quality.teff import teff_from_qc
from skyway.math import units


def test_teff_from_qc_matches_hand_computed_des_dm_teff():
    # (0.9" (lambda_b / 780 nm) ** (-1/5) / qc_fwhm) ** 2 * 10 ** (-0.4 qc_sky) * 10 ** (-0.8 max(qc_cloud - 0.2, 0)),
    # with lambda = 480 (g), 640 (r), 780 (i), 920 (z), 1000 (Y) nm
    band = np.array(["g", "r", "i", "z", "Y"])
    qc_fwhm = np.array([1.2, 1.0, 0.9, 0.8, 1.0]) * units.arcsec
    qc_sky = np.array([0.5, 0.2, 0.0, 1.0, -0.3])
    qc_cloud = np.array([0.3, 0.25, 0.1, 0.0, 0.45])

    teff = teff_from_qc(qc_fwhm, qc_sky, qc_cloud, band)

    np.testing.assert_allclose(teff, [0.35847912669898646, 0.6650447514726207, 1.0, 0.47165859724741216, 0.6099902030761972], rtol=1e-12)


def test_teff_from_qc_returns_scalar_for_scalar_input():
    teff = teff_from_qc(0.9 * units.arcsec, 0.0, 0.1, "i")

    assert np.ndim(teff) == 0
    assert np.isclose(teff, 1.0)
