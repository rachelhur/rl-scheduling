"""`SurveyProgressTracker` depth: teff times exposure time of accepted exposures, beside unchanged visit counts."""
import numpy as np
import pytest

from skyway.environment.survey_tracker import SurveyProgressTracker

MIN_TEFF = np.array([0.2, 0.3])  # [n_filters]


def _tracker() -> SurveyProgressTracker:
    return SurveyProgressTracker(target_counts=np.full((3, 2), 4), min_teff=MIN_TEFF)


def test_accepted_exposure_adds_teff_times_exptime():
    tracker = _tracker()
    tracker.accrue_depth(field_id=1, filter_idx=1, teff=0.8, exptime=90.0)
    tracker.accrue_depth(field_id=1, filter_idx=1, teff=0.5, exptime=45.0)

    expected = np.zeros((3, 2))
    expected[1, 1] = 72.0 + 22.5
    np.testing.assert_allclose(tracker.depth, expected)


def test_rejected_exposure_adds_no_depth():
    tracker = _tracker()
    tracker.accrue_depth(field_id=0, filter_idx=1, teff=0.25, exptime=90.0)  # below filter 1's 0.3
    tracker.accrue_depth(field_id=0, filter_idx=0, teff=0.2, exptime=90.0)   # at filter 0's 0.2: rejected

    np.testing.assert_array_equal(tracker.depth, np.zeros((3, 2)))


def test_counts_unchanged_by_depth():
    tracker = _tracker()
    tracker.increment(field_id=2, filter_idx=0)
    tracker.accrue_depth(field_id=2, filter_idx=0, teff=1.0, exptime=90.0)
    tracker.accrue_depth(field_id=1, filter_idx=1, teff=1.0, exptime=90.0)

    expected_counts = np.zeros((3, 2), dtype=int)
    expected_counts[2, 0] = 1
    np.testing.assert_array_equal(tracker.raw_counts, expected_counts)
    assert tracker.get_ff_progress(2, 0) == 0.25
    assert tracker.get_ff_progress(1, 1) == 0.0


def test_field_only_tracker_keeps_depth_per_field_filter():
    tracker = SurveyProgressTracker(target_counts=np.full(3, 4), min_teff=MIN_TEFF)
    tracker.accrue_depth(field_id=2, filter_idx=1, teff=1.0, exptime=90.0)

    expected = np.zeros((3, 2))
    expected[2, 1] = 90.0
    np.testing.assert_allclose(tracker.depth, expected)
    np.testing.assert_array_equal(tracker.raw_counts, np.zeros(3))


def test_zero_counts_and_copy_carry_depth():
    tracker = _tracker()
    tracker.accrue_depth(field_id=0, filter_idx=0, teff=1.0, exptime=90.0)

    copied = tracker.copy()
    tracker.zero_counts()

    assert copied.depth[0, 0] == 90.0
    np.testing.assert_array_equal(tracker.depth, np.zeros((3, 2)))


# Hand-worked survey: 3 fields x 2 filters, target depth (s); field 1 filter 1 is out of plan
TARGET_DEPTH = np.array([[100.0, 100.0], [100.0, 0.0], [200.0, 100.0]])
# Depth reaching completion x = [0.5, 1 (past target), 0] in filter 0 and [0.25, -, 0.75] in filter 1
DEPTH = np.array([[50.0, 25.0], [150.0, 999.0], [0.0, 75.0]])
# m_0 = 0.375, Var_0 = 68.75 / 400; m_1 = 0.5, Var_1 = 12.5 / 200
U_DEPTH = -(0.171875 + 0.0625)


def _depth_tracker() -> SurveyProgressTracker:
    return SurveyProgressTracker(target_counts=(TARGET_DEPTH > 0).astype(int), min_teff=MIN_TEFF,
                                 target_depth=TARGET_DEPTH)


def test_depth_uniformity_is_minus_the_target_weighted_variance_of_completion_per_filter():
    tracker = _depth_tracker()
    assert tracker.depth_uniformity() == 0.0
    for (field_id, filter_idx), d in np.ndenumerate(DEPTH):
        tracker.accrue_depth(field_id, filter_idx, teff=1.0, exptime=d / 2)
        tracker.accrue_depth(field_id, filter_idx, teff=1.0, exptime=d / 2)
    assert tracker.depth_uniformity() == pytest.approx(U_DEPTH, rel=1e-12)


def test_depth_uniformity_follows_set_depth_copy_and_zero_counts():
    tracker = _depth_tracker()
    tracker.set_depth(DEPTH)
    assert tracker.depth_uniformity() == pytest.approx(U_DEPTH, rel=1e-12)
    assert tracker.copy().depth_uniformity() == pytest.approx(U_DEPTH, rel=1e-12)
    tracker.accrue_depth(field_id=2, filter_idx=0, teff=1.0, exptime=100.0)   # x = [0.5, 1, 0.5]: m_0 = 0.625
    assert tracker.depth_uniformity() == pytest.approx(-(18.75 / 400 + 0.0625), rel=1e-12)
    tracker.zero_counts()
    assert tracker.depth_uniformity() == 0.0
