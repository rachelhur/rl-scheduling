import unittest
from datetime import date, timedelta

import pytest

from skyway.configs.paths import field_feature_cache_dir, workspace
from skyway.data.feature_cache import FieldFeatureCache
from skyway.experiment.held_out_blocks import is_held_out, training_nights

# Held-out blocks, inclusive night ranges.
_ADR_BLOCKS = [
    (date(2015, 1, 5), date(2015, 1, 14)),
    (date(2016, 9, 21), date(2016, 9, 30)),
    (date(2018, 11, 25), date(2018, 12, 4)),
    (date(2014, 11, 11), date(2014, 11, 20)),
    (date(2017, 1, 24), date(2017, 2, 2)),
    (date(2018, 9, 14), date(2018, 9, 23)),
]


class TestHeldOutBlocks(unittest.TestCase):
    def test_first_and_last_nights_are_held_out_and_neighbours_are_not(self):
        for first, last in _ADR_BLOCKS:
            self.assertTrue(is_held_out(first), first)
            self.assertTrue(is_held_out(last), last)
            self.assertFalse(is_held_out(first - timedelta(days=1)), first)
            self.assertFalse(is_held_out(last + timedelta(days=1)), last)


_CACHE = field_feature_cache_dir(workspace().des_data)


@pytest.mark.slow
@unittest.skipUnless(FieldFeatureCache.exists(_CACHE), "workspace field feature cache not available")
class TestHeldOutBlocksOnWorkspaceData(unittest.TestCase):
    def test_blocks_hold_57_des_nights_and_leave_593_training_nights(self):
        des_nights = FieldFeatureCache.nights_in_range(_CACHE)

        self.assertEqual(sum(is_held_out(n) for n in des_nights), 57)
        self.assertEqual(len(training_nights(des_nights)), 593)


if __name__ == "__main__":
    unittest.main()
