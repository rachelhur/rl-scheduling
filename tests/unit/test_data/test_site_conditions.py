import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import ephem
import numpy as np
import pandas as pd
import pytest

from skyway.configs.enums import Interpolator, QCGapRule, SkyInterpolator
from skyway.configs.paths import workspace
from skyway.data.features.glob_features import get_night_boundaries
from skyway.data.preprocessing import preprocess_fits
from skyway.data_quality.sky_brightness import modelled_sky_excess
from skyway.data_quality.teff import teff_from_qc
from skyway.data.site_conditions import (
    INTERPOLATORS,
    QC_GAP_RULES,
    SKY_INTERPOLATORS,
    SiteConditionsTimeline,
    build_site_conditions,
)
from skyway.ephemerides.ephemerides import blanco_observer
from skyway.experiment.schema import SiteConditionsConfig
from skyway.math import units

_START = pd.Timestamp("2016-01-10 02:00:00", tz="UTC")
_NIGHT = "2016-01-09"


def _teff_from_columns(d):
    return teff_from_qc(d["qc_fwhm"].to_numpy(dtype=float) * units.arcsec, d["qc_sky"].to_numpy(dtype=float),
                        d["qc_cloud"].to_numpy(dtype=float), d["filter"].to_numpy())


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
    d["program"] = "survey"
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

    def _observed_at_own_exposures(self, d, config=None, query="observed"):
        night = self._night(d, config)
        return getattr(night, query)(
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

    def test_observed_cloud_at_own_exposure_returns_its_qc_cloud(self):
        d = _frame(
            _exposure(0, band="g", qc_cloud=0.05, zd=20.0),
            _exposure(10, band="r", qc_cloud=0.4, zd=45.0),
            _exposure(20, band="i", qc_cloud=-0.1, zd=10.0),
            _exposure(30, band="z", qc_cloud=0.9, zd=55.0),
            _exposure(40, band="Y", qc_cloud=0.2, zd=35.0),
        )

        observed = self._observed_at_own_exposures(d)

        np.testing.assert_allclose(observed.qc_cloud, d["qc_cloud"].to_numpy())

    def test_observed_sky_at_own_exposure_returns_its_qc_sky(self):
        d = _frame(
            _exposure(0, band="g", qc_sky=0.6, zd=20.0, ra=50.0),
            _exposure(10, band="r", qc_sky=0.1, zd=45.0, ra=70.0),
            _exposure(20, band="i", qc_sky=-0.2, zd=10.0, dec=-40.0),
            _exposure(30, band="z", qc_sky=1.2, zd=55.0),
            _exposure(40, band="Y", qc_sky=0.4, zd=35.0, dec=-20.0),
            _exposure(50, band="g", qc_sky=0.8, zd=25.0),
        )

        observed = self._observed_at_own_exposures(d)

        np.testing.assert_allclose(observed.qc_sky, d["qc_sky"].to_numpy())
        np.testing.assert_allclose(observed.sky_distance_min, np.zeros(6))
        self.assertTrue(np.isnan(observed.sky_sd).all())

    def test_teff_at_own_exposure_equals_teff_from_qc(self):
        d = _frame(
            _exposure(0, band="g", qc_fwhm=1.3, qc_sky=0.6, qc_cloud=0.05, zd=20.0, ra=50.0),
            _exposure(10, band="r", qc_fwhm=0.9, qc_sky=0.1, qc_cloud=0.4, zd=45.0, ra=70.0),
            _exposure(20, band="i", qc_fwhm=1.1, qc_sky=-0.2, qc_cloud=-0.1, zd=10.0, dec=-40.0),
            _exposure(30, band="z", qc_fwhm=0.8, qc_sky=1.2, qc_cloud=0.9, zd=55.0),
            _exposure(40, band="Y", qc_fwhm=1.6, qc_sky=0.4, qc_cloud=0.25, zd=35.0, dec=-20.0),
        )

        teff = self._observed_at_own_exposures(d, query="teff")

        np.testing.assert_allclose(teff, _teff_from_columns(d))

    def test_seeing_is_linear_in_time_between_measurements_and_held_outside(self):
        d = _frame(_exposure(0, qc_fwhm=1.0, zd=0.0), _exposure(20, qc_fwhm=1.4, zd=0.0))
        t0 = d["timestamp"].iloc[0] + 45.0
        t1 = d["timestamp"].iloc[1] + 45.0
        t = np.array([t0 - 45.0, (t0 + t1) / 2, t1 + 600.0])

        observed = self._night(d).observed(t, np.zeros(3), np.zeros(3), np.full(3, np.pi / 2), ["i"] * 3)

        np.testing.assert_allclose(observed.qc_fwhm, np.array([1.0, 1.19716, 1.4]) * units.arcsec, rtol=1e-5)

    def test_seeing_reprojects_to_band_and_elevation(self):
        d = _frame(_exposure(0, band="i", qc_fwhm=1.0, zd=0.0))
        t = d["timestamp"].to_numpy() + 45.0

        observed = self._night(d).observed(t, [0.0], [0.0], [40.0 * units.deg], ["g"])

        np.testing.assert_allclose(observed.qc_fwhm, [1.44500 * units.arcsec], rtol=1e-5)

    def test_cloud_reprojects_to_higher_airmass_by_k_b_times_airmass_difference(self):
        d = _frame(_exposure(0, band="z", qc_cloud=0.3, zd=30.0))
        t = d["timestamp"].to_numpy() + 45.0

        observed = self._night(d).observed(t, [0.0], [0.0], [30.0 * units.deg], ["z"])

        np.testing.assert_allclose(observed.qc_cloud, [0.38394], rtol=1e-5)

    def test_cloud_is_pooled_across_bands(self):
        d = _frame(_exposure(0, band="g", qc_cloud=0.1, zd=0.0), _exposure(20, band="Y", qc_cloud=0.5, zd=0.0))
        t = d["timestamp"].to_numpy() + 45.0

        observed = self._night(d).observed(t, [0.0, 0.0], [0.0, 0.0], [np.pi / 2, np.pi / 2], ["z", "r"])

        np.testing.assert_allclose(observed.qc_cloud, [0.1, 0.5])

    def test_teff_is_unchanged_by_cloud_up_to_the_hinge_and_falls_above_it(self):
        d = _frame(_exposure(0, qc_cloud=0.05, zd=0.0), _exposure(20, qc_cloud=0.15, zd=0.0),
                   _exposure(40, qc_cloud=0.5, zd=0.0))

        teff = self._night(d, SiteConditionsConfig(sky_source="nominal")).teff(
            d["timestamp"].to_numpy() + 45.0, np.zeros(3), np.zeros(3), np.full(3, np.pi / 2), ["i"] * 3)

        np.testing.assert_allclose([teff[1] / teff[0], teff[2] / teff[1]], [1.0, 0.57544], rtol=1e-5)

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

        measurements = build_site_conditions(d, self.path).measurements

        self.assertEqual(list(measurements["expnum"]), [d["expnum"].iloc[0]])

    def test_nominal_seeing_returns_its_configured_value(self):
        d = _frame(_exposure(0, qc_fwhm=1.6, zd=0.0))
        config = SiteConditionsConfig(seeing_source="nominal", nominal_seeing=0.7 * units.arcsec)
        t = d["timestamp"].to_numpy() + 45.0

        observed = self._night(d, config).observed(t, [0.0], [0.0], [np.pi / 2], ["i"])

        np.testing.assert_allclose(observed.qc_fwhm, [0.83217 * units.arcsec], rtol=1e-5)

    def test_nominal_cloud_returns_its_configured_value_reprojected(self):
        d = _frame(_exposure(0, qc_cloud=0.9, zd=0.0))
        config = SiteConditionsConfig(cloud_source="nominal", nominal_cloud=0.25)
        t = d["timestamp"].to_numpy() + 45.0

        observed = self._night(d, config).observed(t, [0.0], [0.0], [30.0 * units.deg], ["i"])

        np.testing.assert_allclose(observed.qc_cloud, [0.329494], rtol=1e-5)

    def test_model_sky_returns_the_sky_model_and_nominal_sky_its_configured_value(self):
        d = _frame(_exposure(0, band="r", qc_sky=0.9, zd=0.0), _exposure(10, band="z", qc_sky=1.3, zd=0.0))
        t = d["timestamp"].to_numpy() + 45.0
        ra, dec = np.array([50.0, 70.0]) * units.deg, np.array([-30.0, -40.0]) * units.deg
        el = np.array([60.0, 50.0]) * units.deg

        model, nominal = [self._night(d, SiteConditionsConfig(sky_source=source, nominal_sky=0.35)).observed(
            t, ra, dec, el, ["g", "z"]) for source in ("model", "nominal")]

        np.testing.assert_allclose(model.qc_sky, modelled_sky_excess(t, ra, dec, np.array(["g", "z"])))
        np.testing.assert_allclose(nominal.qc_sky, [0.35, 0.35])

    def test_sky_interpolator_is_chosen_by_name(self):
        class Constant:
            def __init__(self, segments):
                pass

            def __call__(self, t_band, v_band, t_all, v_all, t_query, band):
                return np.full_like(t_query, 0.5), np.full_like(t_query, 0.1), np.full_like(t_query, 7.0)

        d = _frame(_exposure(0, band="r", qc_sky=0.9, zd=0.0))
        t = d["timestamp"].to_numpy() + 45.0
        args = (t, [60.0 * units.deg], [-30.0 * units.deg], [np.pi / 2], ["r"])

        model = self._night(d, SiteConditionsConfig(sky_source="model")).observed(*args)
        for name in SkyInterpolator:
            with self.subTest(name=name), mock.patch.dict(SKY_INTERPOLATORS, {name: Constant}):
                observed = self._night(d, SiteConditionsConfig(sky_interpolator=name.value)).observed(*args)
                np.testing.assert_allclose([observed.qc_sky[0] - model.qc_sky[0], observed.sky_sd[0],
                                            observed.sky_distance_min[0]], [0.5, 0.1, 7.0])

    def test_interpolator_is_chosen_by_name(self):
        def latest(t_meas, v_meas, t_query):
            return np.full_like(t_query, v_meas[-1])

        d = _frame(_exposure(0, qc_fwhm=1.0, zd=0.0), _exposure(20, qc_fwhm=1.4, zd=0.0))
        t = d["timestamp"].to_numpy()[:1] + 645.0

        for name in Interpolator:
            with self.subTest(name=name), mock.patch.dict(INTERPOLATORS, {name: latest}):
                observed = self._night(d, SiteConditionsConfig(interpolator=name.value)).observed(
                    t, [0.0], [0.0], [np.pi / 2], ["i"])
                np.testing.assert_allclose(observed.qc_fwhm, [1.4 * units.arcsec])


def _t(minutes, start=_START):
    """Unix s at minutes after start."""
    return (start + pd.Timedelta(minutes=minutes)).timestamp()


def _sun_el(t):
    """Elevation of the sun's upper limb at Blanco at Unix s t (in degrees)."""
    sun = ephem.Sun(blanco_observer(time=t))
    return np.degrees(sun.alt + sun.radius)


def _rows(gaps, position=None):
    """Gap rows as (start, end, kind, position) tuples, optionally of one position."""
    if position is not None:
        gaps = gaps[gaps["position"] == position]
    return list(zip(gaps["start"], gaps["end"], gaps["kind"], gaps["position"]))


def _exposure_gap_then_qc_gap_frame():
    """Kept exposures at 0-10, 60-70, and 120-130 min, nothing between 10 and 60, failed qc between 70 and 120."""
    return _frame(
        _exposure(0, qc_fwhm=1.0, zd=0.0), _exposure(10, qc_fwhm=1.0, zd=0.0),
        _exposure(60, qc_fwhm=1.4, zd=0.0), _exposure(70, qc_fwhm=1.4, zd=0.0),
        *[_exposure(m, qc_fwhm=np.nan, zd=0.0) for m in range(75, 120, 5)],
        _exposure(120, qc_fwhm=1.8, zd=0.0), _exposure(130, qc_fwhm=1.8, zd=0.0),
    )


class TestSiteConditionsSky(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "site_conditions.npz"

    def tearDown(self):
        self._tmp.cleanup()

    def _sky_res(self, d, config=None, night=_NIGHT):
        """Build d and return (sky residual per measurement, by expnum offset, and a sky query)."""
        measurements = build_site_conditions(d, self.path).measurements
        res = dict(zip(measurements["expnum"] - 500000, measurements["sky_res"]))
        timeline = SiteConditionsTimeline.load(self.path, config)

        def query(minutes, band, night=night, start=_START):
            t = np.array([_t(m, start) for m in minutes])
            n = len(t)
            args = (t, np.full(n, 60.0 * units.deg), np.full(n, -30.0 * units.deg), np.full(n, 60.0 * units.deg), [band] * n)
            observed = timeline.night(night).observed(*args)
            model = SiteConditionsTimeline.load(self.path, SiteConditionsConfig(sky_source="model")).night(night).observed(*args)
            return observed.qc_sky - model.qc_sky, observed.sky_distance_min

        return res, query

    def test_sky_within_60_min_interpolates_same_band_brackets_and_holds_a_lone_one(self):
        d = _frame(_exposure(0, band="r", qc_sky=0.2), _exposure(20, band="i", qc_sky=0.9),
                   _exposure(40, band="r", qc_sky=0.6), *[_exposure(m, band="i") for m in (60, 80, 100)])
        res, query = self._sky_res(d)

        value, distance = query([20.75, 90.75], "r")

        np.testing.assert_allclose(value, [(res[0] + res[2]) / 2, res[2]])
        np.testing.assert_allclose(distance, [20.0, 50.0])

    def test_sky_over_60_min_from_same_band_is_pooled_plus_band_offset(self):
        d = _frame(_exposure(0, band="r", qc_sky=0.2), _exposure(25, band="g", qc_sky=0.9),
                   _exposure(50, band="g", qc_sky=1.0), _exposure(70, band="i", qc_sky=0.4),
                   _exposure(90, band="i", qc_sky=0.7), _exposure(110, band="i", qc_sky=0.5))
        res, query = self._sky_res(d)

        value, distance = query([100.75], "r")

        offset_r = res[0] - res[1]
        np.testing.assert_allclose(value, [(res[4] + res[5]) / 2 + offset_r])
        np.testing.assert_allclose(distance, [100.0])

    def test_sky_band_offset_is_fitted_on_fitting_nights_only(self):
        def frame(fitting_r_sky, excluded_r_sky):
            fitting, excluded = _START + pd.Timedelta(days=1), _START + pd.Timedelta(days=2)
            return _frame(
                _exposure(0, band="r"), _exposure(25, band="g"), _exposure(50, band="g"),
                *[_exposure(m, band="i") for m in (70, 90, 110)],
                _exposure(0, band="r", qc_sky=fitting_r_sky, start=fitting), _exposure(20, band="g", start=fitting),
                _exposure(0, band="r", qc_sky=excluded_r_sky, start=excluded), _exposure(20, band="g", start=excluded),
            )
        config = SiteConditionsConfig(sky_fit_exclude=[(date(2016, 1, 9), date(2016, 1, 9)),
                                                       (date(2016, 1, 11), date(2016, 1, 11))])

        values = [self._sky_res(frame(*r_sky), config)[1]([100.75], "r")[0][0]
                  for r_sky in [(0.3, 0.3), (0.3, 1.5), (0.6, 0.3)]]

        np.testing.assert_allclose([values[1] - values[0], values[2] - values[0]], [0.0, 0.3])

    def test_sky_interpolation_does_not_cross_a_skipped_gap(self):
        d = _frame(_exposure(0, band="r", qc_sky=0.2), _exposure(10, band="r", qc_sky=0.4),
                   _exposure(60, band="i", qc_sky=0.9), _exposure(70, band="i", qc_sky=1.1))
        res, query = self._sky_res(d)

        value, distance = query([30.0, 65.0], "r")

        np.testing.assert_allclose(distance, [0.75, np.inf])
        np.testing.assert_allclose(value[0], res[1])

    def test_sky_distance_is_inf_without_a_same_band_measurement(self):
        d = _frame(_exposure(0, band="r"), _exposure(20, band="i"))
        _, query = self._sky_res(d)

        _, distance = query([10.75], "z")

        np.testing.assert_allclose(distance, [np.inf])


class TestSiteConditionsGaps(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "site_conditions.npz"

    def tearDown(self):
        self._tmp.cleanup()

    def _night(self, d, config=None, night=_NIGHT):
        build_site_conditions(d, self.path)
        return SiteConditionsTimeline.load(self.path, config).night(night)

    def _qc_fwhm(self, night, t):
        n = len(t)
        return night.observed(np.asarray(t), np.zeros(n), np.zeros(n), np.full(n, np.pi / 2), ["i"] * n).qc_fwhm

    def test_exposure_gap_and_qc_gap_are_skipped_and_split_the_night(self):
        d = _exposure_gap_then_qc_gap_frame()

        night = self._night(d)

        interior = night.gaps[night.gaps["position"] == "interior"]
        self.assertEqual(_rows(interior), [(_t(11.5), _t(60), "exposure", "interior"),
                                           (_t(71.5), _t(120), "qc", "interior")])
        self.assertEqual(list(interior["decision"]), ["skip", "skip"])
        self.assertEqual([night.skip_to(_t(30)), night.skip_to(_t(95)), night.skip_to(_t(65))],
                         [_t(60), _t(120), None])
        np.testing.assert_allclose(self._qc_fwhm(night, [_t(30), _t(60), _t(95), _t(120)]),
                                   np.array([1.0, 1.4, 1.4, 1.8]) * units.arcsec)

    def test_mixed_span_is_split_into_exposure_gap_and_qc_gap_rows(self):
        d = _frame(_exposure(0), *[_exposure(m, qc_fwhm=np.nan) for m in (40, 45, 50, 55)], _exposure(60))

        night = self._night(d)

        self.assertEqual(_rows(night.gaps, "interior"), [(_t(1.5), _t(40), "exposure", "interior"),
                                                         (_t(40), _t(60), "qc", "interior")])
        self.assertEqual(night.skip_to(_t(20)), _t(60))

    def test_head_tail_and_whole_night_gaps_run_to_the_night_bounds(self):
        next_evening = _START + pd.Timedelta(days=1)
        d = _frame(_exposure(0), _exposure(10), _exposure(60, qc_fwhm=np.nan, start=next_evening))
        build_site_conditions(d, self.path)
        timeline = SiteConditionsTimeline.load(self.path)

        gaps = timeline.night(_NIGHT).gaps
        (dusk, head_end, *head), (tail_start, dawn, *tail) = _rows(gaps, "head") + _rows(gaps, "tail")
        self.assertEqual((head_end, *head), (_t(0), "exposure", "head"))
        self.assertEqual((tail_start, *tail), (_t(11.5), "exposure", "tail"))
        np.testing.assert_allclose([_sun_el(dusk), _sun_el(dawn)], [-10.5, -10.5], atol=0.05)
        self.assertLess(dusk, dawn)

        whole = timeline.night("2016-01-10")
        rows = _rows(whole.gaps)
        x = _t(60, start=next_evening)
        self.assertEqual([r[1:] for r in rows[:2]] + [r[:1] + r[2:] for r in rows[2:]],
                         [(x, "exposure", "whole"), (x + 90.0, "qc", "whole"), (x + 90.0, "exposure", "whole")])
        np.testing.assert_allclose([_sun_el(rows[0][0]), _sun_el(rows[-1][1])], [-10.5, -10.5], atol=0.05)
        self.assertEqual(whole.skip_to(x - 600.0), rows[-1][1])

    def test_excluded_exposures_count_inside_a_gap(self):
        d = _frame(
            _exposure(0),
            _exposure(10, ra=115.4, dec=-23.3),
            _exposure(20, qc_sky=99.0),
            _exposure(30, band="u"),
            _exposure(40, qc_fwhm=0.43),
            _exposure(50, ra=115.4, dec=-23.3),
            _exposure(60),
        )

        night = self._night(d)

        self.assertEqual(_rows(night.gaps, "interior"), [(_t(1.5), _t(60), "qc", "interior")])

    def test_qc_gap_rule_is_chosen_by_name_and_a_bridged_gap_is_interpolated_across(self):
        d = _exposure_gap_then_qc_gap_frame()

        for name in QCGapRule:
            with self.subTest(name=name), mock.patch.dict(QC_GAP_RULES, {name: lambda gap: "bridge"}):
                night = self._night(d, SiteConditionsConfig(qc_gap_rule=name.value))
                interior = night.gaps[night.gaps["position"] == "interior"]
                self.assertEqual(list(interior["decision"]), ["skip", "bridge"])
                self.assertEqual([night.skip_to(_t(30)), night.skip_to(_t(95))], [_t(60), None])
                np.testing.assert_allclose(self._qc_fwhm(night, [_t(30), _t(95)]),
                                           np.array([1.0, 1.59290]) * units.arcsec, rtol=1e-5)


@pytest.mark.slow
@unittest.skipUnless(workspace().des_fits.exists(), "workspace DES FITS not available")
class TestSiteConditionsTimelineOnRealSeason(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = preprocess_fits(workspace().des_fits)
        night = pd.to_datetime(d["night"])
        cls.d = d[(night >= "2016-08-01") & (night <= "2017-02-28")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "site_conditions.npz"
            cls.measurements = build_site_conditions(cls.d, path).measurements
            cls.timeline = SiteConditionsTimeline.load(path)

    def _observed_at_sampled_kept_exposures(self, query="observed"):
        """(rows, observed) per night of a sample of kept exposures, observed at their own inputs."""
        sample = self.d.set_index("expnum").loc[self.measurements["expnum"].sample(500, random_state=0)]
        for night, rows in sample.groupby("night"):
            yield rows, getattr(self.timeline.night(night), query)(
                rows["timestamp"].to_numpy() + rows["exptime"].to_numpy() / 2,
                rows["ra"].to_numpy(dtype=float) * units.deg,
                rows["dec"].to_numpy(dtype=float) * units.deg,
                (90.0 - rows["zd"].to_numpy(dtype=float)) * units.deg,
                rows["filter"].astype(str).str.strip().to_numpy(),
            )

    def test_observed_seeing_at_sampled_kept_exposures_returns_their_qc_fwhm(self):
        for rows, observed in self._observed_at_sampled_kept_exposures():
            np.testing.assert_allclose(observed.qc_fwhm, rows["qc_fwhm"].to_numpy(dtype=float) * units.arcsec)

    def test_observed_cloud_at_sampled_kept_exposures_returns_their_qc_cloud(self):
        for rows, observed in self._observed_at_sampled_kept_exposures():
            np.testing.assert_allclose(observed.qc_cloud, rows["qc_cloud"].to_numpy(dtype=float))

    def test_observed_sky_at_sampled_kept_exposures_returns_their_qc_sky(self):
        for rows, observed in self._observed_at_sampled_kept_exposures():
            np.testing.assert_allclose(observed.qc_sky, rows["qc_sky"].to_numpy(dtype=float))

    def test_teff_at_sampled_kept_exposures_equals_teff_from_qc(self):
        for rows, teff in self._observed_at_sampled_kept_exposures("teff"):
            np.testing.assert_allclose(teff, _teff_from_columns(rows.assign(filter=rows["filter"].astype(str).str.strip())))

    def test_no_query_outside_skipped_gaps_returns_nan(self):
        for night in pd.to_datetime(self.measurements["night"]).unique():
            conditions = self.timeline.night(night)
            dusk, dawn = get_night_boundaries(night.date(), self.timeline.metadata["sun_el_limit"])
            t = np.array([t for t in np.arange(dusk, dawn, 60.0) if conditions.skip_to(t) is None])
            n = len(t)
            observed = conditions.observed(t, np.zeros(n), np.zeros(n), np.full(n, np.pi / 2), ["i"] * n)
            self.assertTrue(np.isfinite(observed.qc_fwhm).all(), night)

    def test_gap_kind_shares_of_dark_time_on_des_nights_fall_in_audit_ranges(self):
        """Audit (ticket 19), DES nights: exposure gaps 13%, QC gaps 3.5% of dark time; +-5 percentage points."""
        is_des = self.d["propid"].astype(str).str.strip() == "2012B-0001"
        des_nights = pd.to_datetime(self.d.loc[is_des & (self.d["exptime"] > 0), "night"]).unique()
        sun_el_limit = self.timeline.metadata["sun_el_limit"]
        dark = sum(dawn - dusk for dusk, dawn in (get_night_boundaries(n.date(), sun_el_limit) for n in des_nights))
        gaps = pd.concat([self.timeline.night(night).gaps for night in des_nights])
        share = (gaps["end"] - gaps["start"]).groupby(gaps["kind"]).sum() / dark

        self.assertTrue(0.08 <= share["exposure"] <= 0.18, share["exposure"])
        self.assertTrue(0.0 <= share["qc"] <= 0.085, share["qc"])


if __name__ == "__main__":
    unittest.main()
