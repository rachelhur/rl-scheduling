import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from skyway.configs.paths import workspace
from skyway.data.preprocessing import preprocess_fits
from skyway.data.site_conditions import (
    INTERPOLATORS,
    SiteConditionsConfig,
    SiteConditionsTimeline,
    build_site_conditions,
)
from skyway.math import units

_START = pd.Timestamp("2016-01-10 02:00:00", tz="UTC")
_NIGHT = "2016-01-09"


def _exposure(minutes, band="i", qc_fwhm=1.0, zd=30.0, ra=60.0, dec=-30.0, exptime=90.0,
              qc_sky=0.3, qc_cloud=0.1, start=_START):
    """One exposure row of a synthetic frame, angles in degrees and qc_fwhm in arcsec."""
    return dict(datetime=start + pd.Timedelta(minutes=minutes), filter=band, qc_fwhm=qc_fwhm, zd=zd,
                ra=ra, dec=dec, exptime=exptime, qc_sky=qc_sky, qc_cloud=qc_cloud)


def _frame(*exposures):
    """Synthetic exposure table in the preprocess_fits schema."""
    d = pd.DataFrame(exposures)
    d["expnum"] = np.arange(len(d)) + 500000
    d["timestamp"] = d["datetime"].map(pd.Timestamp.timestamp).astype(np.int64)
    d["night"] = (d["datetime"] - pd.Timedelta(hours=12)).dt.date
    d["propid"] = "2012B-0001"
    return d


class TestSiteConditionsTimeline(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "site_conditions.npz"

    def tearDown(self):
        self._tmp.cleanup()

    def _night(self, d, config=None, night=_NIGHT):
        build_site_conditions(d, self.path)
        return SiteConditionsTimeline.load(self.path, config).night(night)

    def _observed_at_own_exposures(self, d, config=None):
        night = self._night(d, config)
        return night.observed(
            d["timestamp"].to_numpy() + d["exptime"].to_numpy() / 2,
            d["ra"].to_numpy() * units.deg,
            d["dec"].to_numpy() * units.deg,
            (90.0 - d["zd"].to_numpy()) * units.deg,
            d["filter"].to_numpy(),
        )

    def test_observed_seeing_at_own_exposure_returns_its_qc_fwhm(self):
        d = _frame(
            _exposure(0, band="g", qc_fwhm=1.3, zd=20.0),
            _exposure(10, band="r", qc_fwhm=0.9, zd=45.0),
            _exposure(20, band="i", qc_fwhm=1.1, zd=10.0),
            _exposure(30, band="z", qc_fwhm=0.8, zd=55.0),
            _exposure(40, band="Y", qc_fwhm=1.6, zd=35.0),
        )

        observed = self._observed_at_own_exposures(d)

        np.testing.assert_allclose(observed.qc_fwhm, d["qc_fwhm"].to_numpy() * units.arcsec)

    def test_seeing_is_linear_in_time_between_measurements_and_held_outside(self):
        d = _frame(_exposure(0, qc_fwhm=1.0, zd=0.0), _exposure(20, qc_fwhm=1.4, zd=0.0))
        t0 = d["timestamp"].iloc[0] + 45.0
        t1 = d["timestamp"].iloc[1] + 45.0
        t = np.array([t0 - 600.0, (t0 + t1) / 2, t1 + 600.0])

        observed = self._night(d).observed(t, np.zeros(3), np.zeros(3), np.full(3, np.pi / 2), ["i"] * 3)

        np.testing.assert_allclose(observed.qc_fwhm, np.array([1.0, 1.19634, 1.4]) * units.arcsec, rtol=1e-5)

    def test_seeing_reprojects_to_band_and_elevation(self):
        d = _frame(_exposure(0, band="i", qc_fwhm=1.0, zd=0.0))
        t = d["timestamp"].to_numpy() + 45.0

        observed = self._night(d).observed(t, [0.0], [0.0], [40.0 * units.deg], ["g"])

        np.testing.assert_allclose(observed.qc_fwhm, [1.34180 * units.arcsec], rtol=1e-5)

    def test_build_keeps_only_valid_grizy_measurements_off_the_plane_from_2013_11_01(self):
        d = _frame(
            _exposure(0),
            _exposure(10, ra=115.4, dec=-23.3),
            _exposure(20, qc_fwhm=np.nan),
            _exposure(30, qc_sky=99.0),
            _exposure(40, band="u"),
            _exposure(50, band="VR"),
            _exposure(0, start=pd.Timestamp("2013-10-20 03:00:00", tz="UTC")),
            _exposure(0, start=pd.Timestamp("1970-01-01 03:00:00", tz="UTC")),
        )

        measurements = build_site_conditions(d, self.path)

        self.assertEqual(list(measurements["expnum"]), [d["expnum"].iloc[0]])

    def test_nominal_seeing_returns_its_configured_value(self):
        d = _frame(_exposure(0, qc_fwhm=1.6, zd=0.0))
        config = SiteConditionsConfig(seeing_source="nominal", nominal_seeing=0.7 * units.arcsec)
        t = d["timestamp"].to_numpy() + 45.0

        observed = self._night(d, config).observed(t, [0.0], [0.0], [np.pi / 2], ["i"])

        np.testing.assert_allclose(observed.qc_fwhm, [0.86023 * units.arcsec], rtol=1e-5)

    def test_interpolator_is_chosen_by_name(self):
        def latest(t_meas, v_meas, t_query):
            return np.full_like(t_query, v_meas[-1])

        d = _frame(_exposure(0, qc_fwhm=1.0, zd=0.0), _exposure(20, qc_fwhm=1.4, zd=0.0))
        t = d["timestamp"].to_numpy()[:1] + 645.0

        with mock.patch.dict(INTERPOLATORS, latest=latest):
            observed = self._night(d, SiteConditionsConfig(interpolator="latest")).observed(
                t, [0.0], [0.0], [np.pi / 2], ["i"])

        np.testing.assert_allclose(observed.qc_fwhm, [1.4 * units.arcsec])


@pytest.mark.slow
@unittest.skipUnless(workspace().des_fits.exists(), "workspace DES FITS not available")
class TestSiteConditionsTimelineOnRealSeason(unittest.TestCase):
    def test_observed_seeing_at_sampled_kept_exposures_returns_their_qc_fwhm(self):
        d = preprocess_fits(workspace().des_fits)
        night = pd.to_datetime(d["night"])
        d = d[(night >= "2016-08-01") & (night <= "2017-02-28")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "site_conditions.npz"
            measurements = build_site_conditions(d, path)
            timeline = SiteConditionsTimeline.load(path)

        sample = d.set_index("expnum").loc[measurements["expnum"].sample(500, random_state=0)]
        for night, rows in sample.groupby("night"):
            observed = timeline.night(night).observed(
                rows["timestamp"].to_numpy() + rows["exptime"].to_numpy() / 2,
                rows["ra"].to_numpy(dtype=float) * units.deg,
                rows["dec"].to_numpy(dtype=float) * units.deg,
                (90.0 - rows["zd"].to_numpy(dtype=float)) * units.deg,
                rows["filter"].astype(str).str.strip().to_numpy(),
            )
            np.testing.assert_allclose(observed.qc_fwhm, rows["qc_fwhm"].to_numpy(dtype=float) * units.arcsec)


if __name__ == "__main__":
    unittest.main()
