"""Online training loop: collect epsilon-greedy policy steps into a replay buffer and train the Q-network on it."""
from __future__ import annotations

import logging
import pickle
import time
from collections import defaultdict

import numpy as np

from skyway.configs.paths import RunPaths
from skyway.experiment.schema import OnlineTrainConfig
from skyway.rl.algorithms.base import AlgorithmBase
from skyway.rl.checkpointer import Checkpointer
from skyway.rl.evaluations.online_evaluation import OnlineEvaluator
from skyway.rl.evaluations.pass_check import write_pass_check_report
from skyway.rl.rollouts import RolloutCollector

logger = logging.getLogger(__name__)


def linear_epsilon(env_steps: int, start: float, end: float, decay_steps: int) -> float:
    """
    Exploration probability after env_steps policy steps.

    epsilon = start + (end - start) * min(env_steps / decay_steps, 1)

    Parameters
    ----------
    env_steps : int
        Policy steps collected so far.
    start, end : float
        Epsilon at step 0 and from decay_steps on.
    decay_steps : int
        Steps of the linear decay.

    Returns
    -------
    float
        Epsilon.
    """
    return start + (end - start) * min(env_steps / decay_steps, 1.0)


def discounted_return(rewards: np.ndarray, dt: np.ndarray, timescale_s: float) -> tuple[float, float]:
    """
    Realized discounted return from an episode's first state, and the discount weight left at its end.

    G_0 = sum_k r_k * exp(-sum_{j<k} dt_j / tau),    w_end = exp(-sum_k dt_k / tau)

    Parameters
    ----------
    rewards, dt : np.ndarray
        Reward and duration (s) of each policy step.
    timescale_s : float
        Discount timescale tau (s).

    Returns
    -------
    G_0 : float
        Discounted return.
    w_end : float
        Discount weight of the episode's last next state.
    """
    t_before = np.concatenate([[0.0], np.cumsum(dt)])   # [n_steps + 1]
    w = np.exp(-t_before / timescale_s)
    return float(np.sum(rewards * w[:-1])), float(w[-1])


def episode_q_metrics(episodes: list[dict], timescale_s: float) -> dict:
    """
    Q at episode starts against the realized discounted return, plain and bootstrapped at the episode's end.

    q_ratio_realized = mean(q_first) / mean(G_0); q_ratio_bootstrapped = mean(q_first) / mean(G_0 + w_end * q_last).

    Parameters
    ----------
    episodes : list of dict
        Finished episodes from `RolloutCollector.episodes`.
    timescale_s : float
        Discount timescale tau (s).

    Returns
    -------
    dict
        episodes, mean_episode_return (undiscounted), q_first, discounted_return, bootstrapped_return, tail_weight
        (mean w_end), q_ratio_realized, q_ratio_bootstrapped; NaN values when no episode finished.
    """
    if not episodes:
        keys = ("mean_episode_return", "q_first", "discounted_return", "bootstrapped_return", "tail_weight",
                "q_ratio_realized", "q_ratio_bootstrapped")
        return dict(episodes=0, **{k: float("nan") for k in keys})
    g, w = np.array([discounted_return(e["rewards"], e["dt"], timescale_s) for e in episodes]).T
    q_first = np.mean([e["q_first"] for e in episodes])
    boot = np.mean(g + w * np.array([e["q_last"] for e in episodes]))
    return dict(episodes=len(episodes), mean_episode_return=float(np.mean([e["rewards"].sum() for e in episodes])),
                q_first=float(q_first), discounted_return=float(g.mean()), bootstrapped_return=float(boot),
                tail_weight=float(w.mean()), q_ratio_realized=float(q_first / g.mean()),
                q_ratio_bootstrapped=float(q_first / boot))


class OnlineTrainer:
    """
    Trains a Q-learning algorithm from scratch on the policy's own experience.

    Each iteration collects `steps_per_update` policy steps at the current epsilon, then, once the buffer holds
    `learning_starts` transitions, takes one gradient update per `steps_per_update` steps collected. At every
    `eval_interval` policy steps, and at the end of the budget, it saves the weights with the NormStats to
    `RunPaths.step_checkpoint`, exports `model.pt`, and appends the training metrics to `RunPaths.train_metrics`.
    With an evaluator it then evaluates the policy, appends the results to `RunPaths.evaluation_metrics`, and at
    the end of training writes the pass-check report to `RunPaths.pass_check_report`.

    Parameters
    ----------
    algorithm : AlgorithmBase
        Algorithm whose `policy` the collector acts with, with a time-based discount (`discount_timescale_s`).
    collector : RolloutCollector
        Collector whose replay buffer the updates sample from.
    run_paths : RunPaths
        Run directory layout.
    train_cfg : OnlineTrainConfig
        Budget, evaluation interval, buffer, and exploration settings.
    batch_size : int
        Transitions per gradient update.
    norm_stats : dict
        NormStats of the observation, as `NormStats.to_dict()`, embedded in every checkpoint.
    evaluator : OnlineEvaluator, optional
        Evaluator run at every checkpoint; None skips evaluation and the report.
    """

    def __init__(self, algorithm: AlgorithmBase, collector: RolloutCollector, run_paths: RunPaths,
                 train_cfg: OnlineTrainConfig, batch_size: int, norm_stats: dict,
                 evaluator: OnlineEvaluator | None = None):
        self.algorithm = algorithm
        self.collector = collector
        self.buffer = collector.buffer
        self.run_paths = run_paths
        self.cfg = train_cfg
        self.batch_size = batch_size
        self.norm_stats = norm_stats
        self.checkpointer = Checkpointer(run_paths.checkpoints)
        self.metrics: dict[str, list] = defaultdict(list)
        self.evaluator = evaluator
        self.evaluations: list = []

    def fit(self) -> dict[str, list]:
        """
        Train for `total_env_steps` policy steps.

        Returns
        -------
        dict
            Metrics per log row (every `log_interval` policy steps and at every checkpoint): env_steps, updates, epsilon, buffer_size, buffer_bytes, steps_per_s, the
            `episode_q_metrics` of the episodes finished since the last row, and the last update's algorithm
            metrics.
        """
        cfg = self.cfg
        env_steps = updates = 0
        next_eval, next_log = cfg.eval_interval, cfg.log_interval
        n_episodes = 0
        update_metrics: dict = {}
        t0 = time.time()
        while env_steps < cfg.total_env_steps:
            epsilon = linear_epsilon(env_steps, cfg.epsilon_start, cfg.epsilon_end, cfg.epsilon_decay_steps)
            before = env_steps
            env_steps += self.collector.collect(cfg.steps_per_update, epsilon)
            at_eval = env_steps >= next_eval or env_steps >= cfg.total_env_steps
            at_log = at_eval or env_steps >= next_log
            if len(self.buffer) >= cfg.learning_starts:
                n_updates = env_steps // cfg.steps_per_update - before // cfg.steps_per_update
                for k in range(n_updates):
                    metrics = self.algorithm.train_step(self.buffer.sample(self.batch_size), epoch_num=updates,
                                                        compute_metrics=at_log and k == n_updates - 1)
                    updates += 1
                    if metrics:
                        update_metrics = metrics
            if not at_log:
                continue
            episodes = self.collector.episodes[n_episodes:]
            n_episodes = len(self.collector.episodes)
            row = dict(env_steps=env_steps, updates=updates, epsilon=epsilon, buffer_size=len(self.buffer),
                       buffer_bytes=self.buffer.nbytes,
                       steps_per_s=env_steps / (time.time() - t0),
                       **episode_q_metrics(episodes, self.algorithm.discount_timescale_s), **update_metrics)
            for k, v in row.items():
                self.metrics[k].append(v)
            logger.info(" | ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in row.items()))
            next_log = (env_steps // cfg.log_interval + 1) * cfg.log_interval
            if not at_eval:
                self._save_metrics()
                continue
            self._save(env_steps)
            if self.evaluator is not None:
                self._evaluate(env_steps)
            next_eval += cfg.eval_interval
        if self.evaluations:
            pass_check = write_pass_check_report(self.evaluations, self.run_paths.pass_check_report)
            logger.info(f"Pass check: {'PASS' if pass_check.passed else 'FAIL'}; "
                        f"report in {self.run_paths.pass_check_report}")
        return dict(self.metrics)

    def _evaluate(self, env_steps: int) -> None:
        """Evaluate the policy, and save and log every evaluation so far."""
        results = self.evaluator.evaluate(self.algorithm.policy, env_steps)
        self.evaluations.extend(results)
        self.run_paths.evaluation_metrics.parent.mkdir(parents=True, exist_ok=True)
        with open(self.run_paths.evaluation_metrics, "wb") as f:
            pickle.dump(self.evaluations, f)
        for r in results:
            logger.info(f"Evaluation at {env_steps} steps, block {r.block}: stage return "
                        + ", ".join(f"{s} = {score.stage_return:.4g}" for s, score in r.scores.items()))

    def _save(self, env_steps: int) -> None:
        """Weights at env_steps, the deployment model, and the metrics so far."""
        self.checkpointer.save_periodic(algorithm=self.algorithm, path=self.run_paths.step_checkpoint(env_steps),
                                        epoch=env_steps, val_metrics={}, norm_stats=self.norm_stats)
        self.checkpointer.export_deployment_model(self.algorithm.policy, norm_stats=self.norm_stats)
        self._save_metrics()

    def _save_metrics(self) -> None:
        """The training metrics so far."""
        with open(self.run_paths.train_metrics, "wb") as f:
            pickle.dump(dict(self.metrics), f)
