"""Pass check of an online-RL stage: scores evaluation results on the stage's checks and writes the report.

An evaluation runs the policy, the Dark Energy Survey's (DES) replayed expert schedule, and the one-step greedy policy
on the same pinned episode per validation block. Each `BlockEvaluation` holds one seed's evaluation of one block.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

# Pass-check thresholds
STABILITY_EVALS = 5        # last validation evaluations in the stability check
STABILITY_BAND = 0.05      # max fractional deviation of a stage return from their mean
MAX_Q_RATIO = 1.5          # max mean max-Q over the mean bootstrapped realized return
GREEDY_FRACTION = 0.95     # min policy stage return as a fraction of greedy's, for a positive greedy return

SCHEDULERS = ("policy", "des", "greedy")

# Report column -> SchedulerScore attribute
METRIC_COLUMNS = {"stage return": "stage_return", "J": "j", "J depth": "j_depth", "J uniformity": "j_uniformity",
                  "total depth": "total_depth", "depth per exposure": "depth_per_exposure",
                  "completion": "completion", "dead time": "dead_time", "median dead time": "median_dead_time"}


@dataclass(frozen=True)
class SchedulerScore:
    """
    One scheduler's metrics on one evaluation episode, with uniformity scored as its change over the episode.

    Parameters
    ----------
    stage_return : float
        Undiscounted sum of the stage's own reward over the episode.
    j, j_depth, j_uniformity : float
        Survey objective J and its capped-depth and uniformity terms (uniformity of depth completion).
    total_depth : float
        Summed depth (effective exposure time fraction teff times exposure time, s) of the episode's accepted
        exposures.
    depth_per_exposure : float
        total_depth over the episode's exposures (s).
    depth_frac_rms : dict
        Band -> fractional root-mean-square (RMS) variation of depth per field.
    completion : float
        Survey depth completion at the episode's end.
    dead_time : float
        Summed time between exposures (s).
    median_dead_time : float
        Median time between exposures (s).
    """

    stage_return: float
    j: float
    j_depth: float
    j_uniformity: float
    total_depth: float
    depth_per_exposure: float
    depth_frac_rms: dict
    completion: float
    dead_time: float
    median_dead_time: float


@dataclass(frozen=True)
class QTrace:
    """
    The policy's Q against its realized discounted return over the visited states of one evaluation episode.

    Parameters
    ----------
    max_q : np.ndarray
        Max-Q over valid actions at each visited state, shape (n_states,).
    discounted_return : np.ndarray
        Realized discounted return G_t from each visited state to the episode's end, shape (n_states,).
    tail_weight : np.ndarray
        Discount weight w_t = exp(-(T - t) / tau) left at the episode's end, seen from each state, shape (n_states,).
    q_end : float
        Max-Q Q_T at the episode's last next state.
    """

    max_q: np.ndarray
    discounted_return: np.ndarray
    tail_weight: np.ndarray
    q_end: float


@dataclass(frozen=True)
class BlockEvaluation:
    """
    One seed's evaluation of one validation block.

    Parameters
    ----------
    seed : int
        Training seed.
    env_steps : int
        Policy steps collected when the evaluation ran.
    block : date
        First night of the validation block.
    scores : dict
        Scheduler name ('policy', 'des', 'greedy') -> SchedulerScore.
    q_trace : QTrace
        The policy's Q over the visited states.
    """

    seed: int
    env_steps: int
    block: date
    scores: dict
    q_trace: QTrace


@dataclass(frozen=True)
class Check:
    """
    One pass-check comparison: passed is `value <= threshold` or `value >= threshold` or `value > threshold`.

    Parameters
    ----------
    name : str
        Check name.
    value, threshold : float
        Measured value and its threshold.
    comparison : str
        '<=', '>=', or '>'.
    seed : int or None
        Seed of a per-seed check.
    block : date or None
        Validation block of a per-block check.
    """

    name: str
    value: float
    threshold: float
    comparison: str
    seed: int | None = None
    block: date | None = None

    @property
    def passed(self) -> bool:
        """Whether value meets threshold under comparison."""
        return bool({"<=": self.value <= self.threshold, ">=": self.value >= self.threshold,
                     ">": self.value > self.threshold}[self.comparison])


@dataclass(frozen=True)
class PassCheck:
    """
    A stage's pass check.

    Parameters
    ----------
    checks : list of Check
        Stability checks per seed, then behaviour checks per block.
    q_diagnostics : dict
        Seed -> raw_ratio (mean max-Q over mean G_t) and tail_weight (mean w_t), over the stability evaluations.
    """

    checks: list
    q_diagnostics: dict

    @property
    def stability_passed(self) -> bool:
        """Whether every seed passes every stability check."""
        return all(c.passed for c in self.checks if c.seed is not None)

    @property
    def behaviour_passed(self) -> bool:
        """Whether every block passes every behaviour check."""
        return all(c.passed for c in self.checks if c.seed is None)

    @property
    def passed(self) -> bool:
        """Whether the stage passes."""
        return self.stability_passed and self.behaviour_passed


def _evaluations(results: list, seed: int) -> list:
    """Evaluation step counts of a seed, ascending."""
    return sorted({r.env_steps for r in results if r.seed == seed})


def _final(results: list) -> list:
    """Records of each seed's final evaluation."""
    final = {s: _evaluations(results, s)[-1] for s in {r.seed for r in results}}
    return [r for r in results if r.env_steps == final[r.seed]]


def _stability(results: list, seed: int) -> tuple[list, dict]:
    """
    Stability checks of one seed over its last STABILITY_EVALS evaluations, and its Q diagnostics.

    Band, per validation block: max_i |R_i / mean(R) - 1|, R_i the policy's stage return on the block in
    evaluation i; NaN (a fail) when the seed has fewer than STABILITY_EVALS evaluations.
    Max-Q ratio: mean(max-Q) / mean(G_t + w_t * Q_T), pooled over the visited states of every block; NaN (a fail)
    when mean(G_t + w_t * Q_T) <= 0.

    Parameters
    ----------
    results : list of BlockEvaluation
        Every seed's evaluations.
    seed : int
        Seed to score.

    Returns
    -------
    checks : list of Check
        Stage return band per block, then the max-Q ratio.
    q_diagnostics : dict
        raw_ratio (mean max-Q over mean G_t) and tail_weight (mean w_t).
    """
    last = _evaluations(results, seed)[-STABILITY_EVALS:]
    window = [r for r in results if r.seed == seed and r.env_steps in last]
    checks = []
    for block in sorted({r.block for r in window}):
        returns = np.array([r.scores["policy"].stage_return
                            for r in sorted((r for r in window if r.block == block), key=lambda r: r.env_steps)])
        deviation = float(np.max(np.abs(returns / returns.mean() - 1))) if len(last) == STABILITY_EVALS else np.nan
        checks.append(Check("stage return band", deviation, STABILITY_BAND, "<=", seed=seed, block=block))
    max_q = np.concatenate([r.q_trace.max_q for r in window])
    g = np.concatenate([r.q_trace.discounted_return for r in window])
    w = np.concatenate([r.q_trace.tail_weight for r in window])
    bootstrapped = np.concatenate([r.q_trace.discounted_return + r.q_trace.tail_weight * r.q_trace.q_end
                                   for r in window])
    q_ratio = float(max_q.mean() / bootstrapped.mean()) if bootstrapped.mean() > 0 else np.nan
    checks.append(Check("max-Q ratio", q_ratio, MAX_Q_RATIO, "<=", seed=seed))
    return checks, dict(raw_ratio=float(max_q.mean() / g.mean()), tail_weight=float(w.mean()))


def _behaviour(results: list, block: date) -> list:
    """
    Behaviour checks of one validation block on each seed's final evaluation.

    With R_s the median over seeds of scheduler s's stage return:
    R_policy >= R_greedy - (1 - GREEDY_FRACTION) * |R_greedy| and R_policy > R_des.

    Parameters
    ----------
    results : list of BlockEvaluation
        Every seed's evaluations.
    block : date
        First night of the block to score.

    Returns
    -------
    list of Check
        Stage return against greedy's and against DES's.
    """
    final = [r for r in _final(results) if r.block == block]
    median = {s: float(np.median([r.scores[s].stage_return for r in final])) for s in SCHEDULERS}
    greedy_bar = median["greedy"] - (1 - GREEDY_FRACTION) * abs(median["greedy"])
    return [Check("stage return vs greedy", median["policy"], greedy_bar, ">=", block=block),
            Check("stage return vs DES", median["policy"], median["des"], ">", block=block)]


def score_pass_check(results: list) -> PassCheck:
    """
    Score evaluation results on the stage's stability and behaviour checks.

    Parameters
    ----------
    results : list of BlockEvaluation
        Every seed's evaluations of every validation block.

    Returns
    -------
    PassCheck
        The checks.
    """
    seeds = sorted({r.seed for r in results})
    stability = {s: _stability(results, s) for s in seeds}
    blocks = sorted({r.block for r in results})
    return PassCheck(checks=[c for s in seeds for c in stability[s][0]] + [c for b in blocks
                                                                         for c in _behaviour(results, b)],
                     q_diagnostics={s: stability[s][1] for s in seeds})


def _row(cells: list) -> str:
    """Markdown table row; floats to 4 significant digits, None empty."""
    return "| " + " | ".join("" if c is None else f"{c:.4g}" if isinstance(c, float) else str(c)
                             for c in cells) + " |"


def _table(header: list, rows: list) -> list:
    """Markdown table lines."""
    return [_row(header), _row(["---"] * len(header))] + [_row(r) for r in rows]


def _verdict(passed: bool) -> str:
    """PASS or FAIL."""
    return "PASS" if passed else "FAIL"


def write_pass_check_report(results: list, path: Path) -> PassCheck:
    """
    Score evaluation results and write the pass-check report as markdown.

    The report lists each check's value, threshold, and verdict, the Q diagnostics per seed, and, for each seed's
    final evaluation, every metric of the policy, DES, and greedy per block.

    Parameters
    ----------
    results : list of BlockEvaluation
        Every seed's evaluations of every validation block.
    path : Path
        Report file, `RunPaths.pass_check_report`.

    Returns
    -------
    PassCheck
        The checks.
    """
    pass_check = score_pass_check(results)
    bands = list(results[0].scores["policy"].depth_frac_rms)
    final = sorted(_final(results), key=lambda r: (r.seed, r.block))
    lines = [f"# Pass check: {_verdict(pass_check.passed)}", "",
             f"- Stability, every seed (band per block) over the last {STABILITY_EVALS} evaluations: "
             f"{_verdict(pass_check.stability_passed)}",
             f"- Behaviour, median over seeds of the final evaluation: {_verdict(pass_check.behaviour_passed)}",
             "", "## Checks", ""]
    lines += _table(["check", "seed", "block", "value", "threshold", "verdict"],
                    [[c.name, c.seed, c.block, c.value, f"{c.comparison} {c.threshold:.4g}", _verdict(c.passed)]
                     for c in pass_check.checks])
    lines += ["", "## Q diagnostics", ""]
    lines += _table(["seed", "max-Q / G_t", "mean w_t"],
                    [[s, d["raw_ratio"], d["tail_weight"]] for s, d in pass_check.q_diagnostics.items()])
    lines += ["", "## Final-evaluation metrics", ""]
    lines += _table(["seed", "block", "scheduler", *METRIC_COLUMNS, *(f"frac RMS {b}" for b in bands)],
                    [[r.seed, r.block, s, *(getattr(r.scores[s], a) for a in METRIC_COLUMNS.values()),
                      *(r.scores[s].depth_frac_rms[b] for b in bands)] for r in final for s in SCHEDULERS])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return pass_check
