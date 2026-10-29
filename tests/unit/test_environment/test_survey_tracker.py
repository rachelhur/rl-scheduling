"""`SurveyProgressTracker` depth: teff times exposure time of accepted exposures, beside unchanged visit counts."""
import numpy as np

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
