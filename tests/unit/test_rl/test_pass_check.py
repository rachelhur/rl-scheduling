"""Pass-check scorer on synthetic evaluation results."""
from dataclasses import replace
from datetime import date

import numpy as np

from skyway.configs.paths import RunPaths
from skyway.rl.evaluations.pass_check import (BlockEvaluation, QTrace, SchedulerScore, score_pass_check,
                                             write_pass_check_report)

BLOCKS = (date(2014, 11, 11), date(2017, 1, 24))


def _score(stage_return: float) -> SchedulerScore:
    """A scheduler score whose stage return is stage_return and other metrics are placeholders."""
    return SchedulerScore(stage_return=stage_return, j=1.0, j_depth=0.6, j_uniformity=0.4, total_depth=9000.0,
                          depth_per_exposure=90.0, depth_frac_rms={"g": 0.1, "r": 0.2}, completion=0.5,
                          dead_time=3600.0, median_slew_time=35.0)


def _trace(max_q: float = 10.0, g: float = 8.0, w: float = 0.25, q_end: float = 8.0) -> QTrace:
    """Three visited states with the same max-Q, realized return, and tail weight."""
    return QTrace(max_q=np.full(3, max_q), discounted_return=np.full(3, g), tail_weight=np.full(3, w), q_end=q_end)


def _results(policy_returns: dict, greedy: float = 10.0, des: float = 5.0, trace: dict | None = None) -> list:
    """One record per seed, evaluation, and block; policy_returns maps seed -> per-evaluation stage returns."""
    trace = trace or {}
    return [BlockEvaluation(seed=seed, env_steps=250_000 * (k + 1), block=block,
                            scores=dict(policy=_score(r), des=_score(des), greedy=_score(greedy)),
                            q_trace=trace.get(seed, _trace()))
            for seed, returns in policy_returns.items() for k, r in enumerate(returns) for block in BLOCKS]


def _check(pass_check, name: str, seed: int | None = None, block: date | None = None):
    """The one check with this name, seed, and block."""
    (check,) = [c for c in pass_check.checks if c.name == name and c.seed == seed and c.block == block]
    return check


def test_stage_returns_inside_the_5_percent_band_pass_and_outside_fail():
    inside = score_pass_check(_results({0: [0.0, 100, 104.9, 95.1, 100, 100]}))
    outside = score_pass_check(_results({0: [100, 100, 106, 97, 97, 100]}))
    assert _check(inside, "stage return band", seed=0, block=BLOCKS[0]).passed
    check = _check(outside, "stage return band", seed=0, block=BLOCKS[0])
    assert not check.passed
    assert np.isclose(check.value, 0.06)
    assert check.threshold == 0.05


def test_max_q_at_most_1p5_times_the_bootstrapped_return_passes_and_above_fails():
    # bootstrapped return G_t + w_t * Q_T = 8 + 0.25 * 8 = 10
    passing = score_pass_check(_results({0: [100] * 5}, trace={0: _trace(max_q=14.9)}))
    failing = score_pass_check(_results({0: [100] * 5}, trace={0: _trace(max_q=15.1)}))
    assert _check(passing, "max-Q ratio", seed=0).passed
    check = _check(failing, "max-Q ratio", seed=0)
    assert not check.passed
    assert np.isclose(check.value, 1.51)
    assert check.threshold == 1.5
    assert np.isclose(failing.q_diagnostics[0]["raw_ratio"], 15.1 / 8)
    assert np.isclose(failing.q_diagnostics[0]["tail_weight"], 0.25)


def test_max_q_ratio_pools_only_the_last_5_evaluations():
    results = _results({0: [100] * 6})
    results = [replace(r, q_trace=_trace(max_q=1e6)) if r.env_steps == 250_000 else r for r in results]
    assert np.isclose(_check(score_pass_check(results), "max-Q ratio", seed=0).value, 1.0)


def test_behaviour_compares_the_median_over_seeds_of_the_final_evaluation_with_greedy():
    # greedy 10: threshold 9.5; the first evaluation (0) is not the final one
    passing = score_pass_check(_results({0: [0, 9.4], 1: [0, 9.6], 2: [0, 20.0]}))
    failing = score_pass_check(_results({0: [0, 9.4], 1: [0, 9.4], 2: [0, 20.0]}))
    for block in BLOCKS:
        assert _check(passing, "stage return vs greedy", block=block).passed
        check = _check(failing, "stage return vs greedy", block=block)
        assert not check.passed
        assert np.isclose(check.value, 9.4)
        assert np.isclose(check.threshold, 9.5)


def test_behaviour_requires_a_stage_return_strictly_above_des():
    above = score_pass_check(_results({0: [5.1], 1: [5.1], 2: [1.0]}, greedy=1.0, des=5.0))
    equal = score_pass_check(_results({0: [5.0], 1: [5.0], 2: [9.0]}, greedy=1.0, des=5.0))
    assert _check(above, "stage return vs DES", block=BLOCKS[0]).passed
    assert not _check(equal, "stage return vs DES", block=BLOCKS[0]).passed


def test_stability_passes_only_if_every_seed_passes_while_behaviour_takes_the_median():
    stable, unstable = [100] * 5, [100, 100, 100, 100, 130]
    one_unstable = score_pass_check(_results({0: stable, 1: stable, 2: unstable}, greedy=100.0))
    all_stable = score_pass_check(_results({0: stable, 1: stable, 2: stable}, greedy=100.0))
    assert not one_unstable.stability_passed
    assert one_unstable.behaviour_passed
    assert not one_unstable.passed
    assert all_stable.stability_passed and all_stable.passed


def test_the_report_in_the_run_directory_lists_each_check_and_every_metric_per_scheduler(tmp_path):
    path = RunPaths(tmp_path).pass_check_report
    write_pass_check_report(_results({0: [100, 100, 106, 97, 97, 100]}, greedy=10.0, des=5.0), path)
    text = path.read_text()
    assert path.is_relative_to(tmp_path)
    assert text.startswith("# Pass check: FAIL")
    assert "| stage return band | 0 | 2014-11-11 | 0.06 | <= 0.05 | FAIL |" in text
    assert "| max-Q ratio | 0 |  | 1 | <= 1.5 | PASS |" in text
    assert "| stage return vs greedy |  | 2014-11-11 | 100 | >= 9.5 | PASS |" in text
    assert "| stage return vs DES |  | 2017-01-24 | 100 | > 5 | PASS |" in text
    assert "| 0 | 1.25 | 0.25 |" in text
    for header in ("stage return", "J", "J depth", "J uniformity", "total depth", "depth per exposure",
                   "frac RMS g", "frac RMS r", "completion", "dead time", "median slew time"):
        assert f"| {header} |" in text
    for scheduler in ("policy", "des", "greedy"):
        assert f"| 0 | 2014-11-11 | {scheduler} |" in text


def test_stability_fails_with_fewer_than_5_evaluations():
    assert not _check(score_pass_check(_results({0: [100] * 4})), "stage return band", seed=0,
                  block=BLOCKS[0]).passed


def test_max_q_ratio_fails_when_the_bootstrapped_return_is_not_positive():
    # bootstrapped return 8 - 0.5 * 20 = -2 < 0, max-Q 10 > 0
    results = _results({0: [100] * 5}, trace={0: _trace(max_q=10.0, g=8.0, w=0.5, q_end=-20.0)})
    assert not _check(score_pass_check(results), "max-Q ratio", seed=0).passed


def test_a_negative_greedy_return_sets_the_bar_5_percent_below_greedy():
    # greedy -10: threshold -10.5
    passing = score_pass_check(_results({0: [-10.4]}, greedy=-10.0, des=-20.0))
    failing = score_pass_check(_results({0: [-10.6]}, greedy=-10.0, des=-20.0))
    assert np.isclose(_check(passing, "stage return vs greedy", block=BLOCKS[0]).threshold, -10.5)
    assert _check(passing, "stage return vs greedy", block=BLOCKS[0]).passed
    assert not _check(failing, "stage return vs greedy", block=BLOCKS[0]).passed


def test_the_band_holds_per_block_so_blocks_moving_in_opposite_directions_fail():
    results = _results({0: [100, 110, 90, 100, 100]})
    opposite = {250_000 * (k + 1): r for k, r in enumerate([100, 90, 110, 100, 100])}
    results = [replace(r, scores={**r.scores, "policy": _score(opposite[r.env_steps])}) if r.block == BLOCKS[1]
               else r for r in results]
    pass_check = score_pass_check(results)
    for block in BLOCKS:
        assert np.isclose(_check(pass_check, "stage return band", seed=0, block=block).value, 0.1)
    assert not pass_check.stability_passed
