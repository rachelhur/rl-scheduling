"""Evaluation of an online-RL stage: the policy, DES's replayed expert schedule, and the one-step greedy policy on the
same pinned episode per validation block, scored into the pass check's schema."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import torch

from skyway.configs.constants import WAIT_SIGNAL
from skyway.configs.enums import RewardTerm
from skyway.data.lookup_tables import LookupTables
from skyway.data.rewards import combine_rewards, uniformity_inputs_per_action
from skyway.environment.survey_tracker import SurveyProgressTracker
from skyway.ephemerides import ephemerides
from skyway.configs.paths import RunPaths
from skyway.environment.sim_env import SimBlancoEnv
from skyway.experiment.held_out_blocks import HeldOutBlock, is_held_out
from skyway.experiment.schema import ExperimentConfig, RewardConfig
from skyway.rl.agent import Agent
from skyway.rl.evaluations.pass_check import BlockEvaluation, QTrace, SchedulerScore
from skyway.rl.offline_runner import OfflineRunner
from skyway.telescope.base import TelescopeProfile

logger = logging.getLogger(__name__)

# Weight of J's uniformity term
W_U = 4.0347


# Reward term -> inputs for every action at once, from the survey progress
_PER_ACTION_INPUTS = {RewardTerm.UNIFORMITY: lambda tracker: uniformity_inputs_per_action(tracker.raw_counts,
                                                                                         tracker.target_counts)}


class GreedyAgent(Agent):
    """
    One-step greedy policy: the valid field-filter with the largest immediate reward, sum_k w_k * R_k.

    Acts through `OfflineRunner` like `Agent`. Supports reward terms computable for every action from the survey
    progress alone (`uniformity`).

    Parameters
    ----------
    reward_cfg : RewardConfig
        The stage's reward.
    cfg : ExperimentConfig
        Field-level experiment config.
    lookups : LookupTables
        Lookup tables of the env's survey.
    """

    def __init__(self, reward_cfg: RewardConfig, cfg: ExperimentConfig, lookups: LookupTables):
        unsupported = [t.value for t in reward_cfg.terms if t not in _PER_ACTION_INPUTS]
        if unsupported:
            raise ValueError(f"The greedy policy cannot score reward terms {unsupported} for every action; "
                             f"supported: {[t.value for t in _PER_ACTION_INPUTS]}.")
        super().__init__(policy=torch.nn.Identity(), cfg=cfg, lookups=lookups, field_choice_method="greedy",
                         device="cpu")
        self.reward_cfg = reward_cfg

    def choose_bin_filter_field(self, obs: dict, info: dict, hpGrid: ephemerides.HealpixGrid,
                                epsilon: float | None = None) -> tuple[int, int, int]:
        """
        Masked argmax of the immediate reward over every action.

        Parameters
        ----------
        obs : dict
            Observation (unused).
        info : dict
            Env info with `action_mask`, `survey_progress_tracker`, and `timestamp`.
        hpGrid : HealpixGrid
            Grid of the field's bin, kept for the schedule's bookkeeping.
        epsilon : float, optional
            Unused.

        Returns
        -------
        tuple of int
            (grid bin of the field or WAIT_SIGNAL, filter_idx, field_id).
        """
        mask = np.asarray(info["action_mask"], dtype=bool)
        if not mask.any():
            return WAIT_SIGNAL, 0, -1
        tracker = info["survey_progress_tracker"]
        reward = combine_rewards(self.reward_cfg, {t: lambda t=t: _PER_ACTION_INPUTS[t](tracker)
                                                   for t in self.reward_cfg.terms})   # [n_actions]
        action = int(np.argmax(np.where(mask, reward, -np.inf)))
        field_id, filter_idx = divmod(action, tracker.shape[1])
        ra, dec = self.lookups.fields["ra"].to_numpy()[field_id], self.lookups.fields["dec"].to_numpy()[field_id]
        if hpGrid.is_azel:
            ra, dec = ephemerides.equatorial_to_topographic(ra=ra, dec=dec, time=info["timestamp"])
        grid_bin = hpGrid.ang2idx(lon=ra, lat=dec)
        return (grid_bin if grid_bin is not None else 0), filter_idx, field_id


@dataclass(frozen=True)
class EpisodeTrace:
    """
    One scheduler's evaluation episode, one exposure per step.

    Parameters
    ----------
    rewards : np.ndarray
        Stage reward of each step, shape (n_steps,).
    dead_time : np.ndarray
        Modelled dead time before each exposure (s), shape (n_steps,).
    exposure_end : np.ndarray
        Window clock at each exposure's end (s), shape (n_steps,).
    uniformity : np.ndarray
        Uniformity of depth completion U after each exposure, shape (n_steps,).
    episode_end : float
        Window clock at the episode's end (s), on exposure_end's origin.
    start, end : SurveyProgressTracker
        Survey progress at the episode's start and end.
    """

    rewards: np.ndarray
    dead_time: np.ndarray
    exposure_end: np.ndarray
    uniformity: np.ndarray
    episode_end: float
    start: SurveyProgressTracker
    end: SurveyProgressTracker


def _capped_depth(tracker: SurveyProgressTracker) -> float:
    """Summed depth capped at target depth, sum_fb min(D_fb, t_fb) (s)."""
    return float(np.minimum(tracker.depth, tracker.target_depth).sum())


def score_episode(trace: EpisodeTrace, planned_time: float, bands: list) -> SchedulerScore:
    """
    Score an evaluation episode, with uniformity scored as its change over the episode.

    J = J_depth + J_uniformity with J_depth = [C(end) - C(start)] / W, C the summed capped depth and W the total
    target depth, and J_uniformity = W_U * (1/T) * integral of (U(t) - U(start)) dt over the episode's window time,
    U held from each exposure's end to the next one's (the last one's to the episode's end). Depth per field is at
    the episode's end.

    Parameters
    ----------
    trace : EpisodeTrace
        The episode.
    planned_time : float
        Survey's planned observing time T (s).
    bands : list of str
        Band of each filter index.

    Returns
    -------
    SchedulerScore
        The episode's metrics.
    """
    start, end = trace.start, trace.end
    total_target = float(end.target_depth.sum())
    j_depth = (_capped_depth(end) - _capped_depth(start)) / total_target
    held = np.diff(np.append(trace.exposure_end, trace.episode_end))   # [n_steps]
    j_uniformity = W_U * float(np.sum((trace.uniformity - start.depth_uniformity()) * held)) / planned_time
    total_depth = float(end.depth.sum() - start.depth.sum())
    frac_rms = {}
    for k, band in enumerate(bands):
        depth = end.depth[end.target_depth[:, k] > 0, k]   # [n_in_plan_fields]
        frac_rms[band] = float(depth.std() / depth.mean()) if depth.size and depth.mean() > 0 else np.nan
    n = len(trace.dead_time)
    return SchedulerScore(stage_return=float(trace.rewards.sum()), j=j_depth + j_uniformity, j_depth=j_depth,
                          j_uniformity=j_uniformity, total_depth=total_depth,
                          depth_per_exposure=total_depth / n if n else np.nan, depth_frac_rms=frac_rms,
                          completion=_capped_depth(end) / total_target, dead_time=float(trace.dead_time.sum()),
                          median_dead_time=float(np.median(trace.dead_time)) if n else np.nan)


def q_trace(rewards: np.ndarray, dt: np.ndarray, max_q: np.ndarray, q_end: float, timescale_s: float) -> QTrace:
    """
    The policy's max-Q against the realized discounted return from each visited state.

    G_t = r_t + exp(-dt_t / tau) * G_{t+1} with G past the last step 0, and w_t = exp(-sum_{k>=t} dt_k / tau).

    Parameters
    ----------
    rewards, dt : np.ndarray
        Reward and duration (s) of each policy step, shape (n_steps,).
    max_q : np.ndarray
        Max-Q over valid actions at each step's state, shape (n_steps,).
    q_end : float
        Max-Q at the episode's last next state, 0 if terminated.
    timescale_s : float
        Discount timescale tau (s).

    Returns
    -------
    QTrace
        max-Q, G_t, and w_t per visited state, and Q_T.
    """
    discount = np.exp(-dt / timescale_s)   # [n_steps]
    g = np.zeros(len(rewards))
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + discount[t] * running
        g[t] = running
    tail = np.exp(-np.cumsum(dt[::-1])[::-1] / timescale_s)
    return QTrace(max_q=np.asarray(max_q, dtype=float), discounted_return=g, tail_weight=tail, q_end=float(q_end))


def masked_max_q(policy: torch.nn.Module, obs: dict, mask: np.ndarray) -> float:
    """
    Max of the policy's Q-values over the valid actions of one observation; 0 when no action is valid.

    Parameters
    ----------
    policy : torch.nn.Module
        Q-policy with `get_q_values(x_glob, x_cand)`.
    obs : dict
        Observation with `global_state` and `candidate_state`.
    mask : np.ndarray
        Valid actions, shape (n_actions,).

    Returns
    -------
    float
        Max valid Q, or 0.
    """
    if not np.any(mask):
        return 0.0
    device = next(policy.parameters()).device
    with torch.no_grad():
        q = policy.get_q_values(
            x_glob=torch.as_tensor(obs["global_state"], dtype=torch.float32, device=device).unsqueeze(0),
            x_cand=torch.as_tensor(np.asarray(obs["candidate_state"]), dtype=torch.float32,
                                   device=device).unsqueeze(0))[0]                       # [n_actions]
    return float(q.float()[torch.as_tensor(mask, dtype=torch.bool, device=device)].max())


class EpisodeRecorder(gym.Wrapper):
    """
    A `SimBlancoEnv` whose every reset runs one pinned episode, recording each step for `score_episode` and, given
    `max_q`, the max-Q at each acted-on state for `q_trace`.

    Parameters
    ----------
    env : SimBlancoEnv
        The env.
    options : dict
        Pinned episode, as `SimBlancoEnv.reset`'s options.
    max_q : callable, optional
        (observation, action mask) -> max valid Q.
    """

    def __init__(self, env: SimBlancoEnv, options: dict, max_q: Callable[[dict, np.ndarray], float] | None = None):
        super().__init__(env)
        self.options = options
        self.max_q = max_q

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset to the pinned episode, ignoring seed and options."""
        obs, info = self.env.reset(options=self.options)
        self._obs, self._mask = obs, info["action_mask"]
        self._start = self._end = info["survey_progress_tracker"]
        self._clock = 0.0
        self._steps = dict(rewards=[], dt=[], dead_time=[], exposure_end=[], uniformity=[], max_q=[])
        self._q_end = 0.0
        return obs, info

    def step(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        """Step the env and record the step."""
        if self.max_q is not None:
            self._steps["max_q"].append(self.max_q(self._obs, self._mask))
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps["rewards"].append(float(reward))
        self._steps["dt"].append(float(info["dt"]))
        rec = info["step_record"]
        if rec is not None:
            exptime = float(self.env.unwrapped.lookups.fidfilt_exptime[rec["field_id"], rec["filter_idx"]])
            self._steps["dead_time"].append(float(rec["dead_time"]))
            self._steps["exposure_end"].append(self._clock + min(rec["dead_time"] + exptime, info["dt"]))
            self._steps["uniformity"].append(info["survey_progress_tracker"].depth_uniformity())
        self._clock += float(info["dt"])
        self._obs, self._mask, self._end = obs, info["action_mask"], info["survey_progress_tracker"]
        if truncated and not terminated and self.max_q is not None:
            self._q_end = self.max_q(obs, info["action_mask"])
        return obs, reward, terminated, truncated, info

    def trace(self) -> EpisodeTrace:
        """The recorded episode."""
        a = {k: np.array(v, dtype=float) for k, v in self._steps.items()}
        return EpisodeTrace(rewards=a["rewards"], dead_time=a["dead_time"], exposure_end=a["exposure_end"],
                            uniformity=a["uniformity"], episode_end=self._clock, start=self._start, end=self._end)

    def q_trace(self, timescale_s: float) -> QTrace:
        """The recorded policy's `q_trace`."""
        a = {k: np.array(v, dtype=float) for k, v in self._steps.items()}
        return q_trace(a["rewards"], a["dt"], a["max_q"], self._q_end, timescale_s)


class OnlineEvaluator:
    """
    Runs the policy, DES's replayed expert schedule, and the one-step greedy policy on one pinned episode per
    validation block, and scores each.

    Each episode starts at the start of the block's first DES night, from DES's survey state, and runs over the
    block's DES nights, one env per block. The policy and greedy act through `OfflineRunner`; DES replays through
    `SimBlancoEnv.replay_expert_schedule`. DES and greedy do not change with training, so they are scored once. Test
    blocks, and validation blocks without a DES night, are never run.

    Parameters
    ----------
    make_env : callable
        Constructor of a `SimBlancoEnv` under the stage's config.
    cfg : ExperimentConfig
        The stage's config, with its online program section.
    des_nights : list of str
        DES nights of the env's expert schedule, 'YYYY-MM-DD'.
    run_paths : RunPaths
        Run directory layout; rollouts go to `RunPaths.evaluation_rollout`.
    telescope : TelescopeProfile
        Telescope of the offline runner.
    timescale_s : float
        Discount timescale tau (s) of the Q trace.
    """

    def __init__(self, make_env: Callable[[], SimBlancoEnv], cfg: ExperimentConfig, des_nights: list[str],
                 run_paths: RunPaths, telescope: TelescopeProfile, timescale_s: float):
        self.make_env = make_env
        self.cfg = cfg
        self.run_paths = run_paths
        self.telescope = telescope
        self.timescale_s = timescale_s
        self.episodes: dict[HeldOutBlock, dict] = {}
        for block in (b for b in cfg.online.held_out_blocks if b.split == "validation"):
            nights = [n for n in des_nights if is_held_out(n, [block])]
            if not nights:
                logger.warning(f"Validation block {block.first}..{block.last} has no DES night; not evaluated.")
                continue
            self.episodes[block] = dict(start_night=nights[0], n_nights=len(nights))
        self._envs: dict[HeldOutBlock, SimBlancoEnv] = {}
        self._baselines: dict[HeldOutBlock, dict] = {}

    def evaluate(self, policy: torch.nn.Module, env_steps: int) -> list[BlockEvaluation]:
        """
        Evaluate the policy on every validation block.

        Parameters
        ----------
        policy : torch.nn.Module
            Q-policy with `get_q_values(x_glob, x_cand)`.
        env_steps : int
            Policy steps collected so far.

        Returns
        -------
        list of BlockEvaluation
            One per evaluated block, with the policy's, DES's, and greedy's scores and the policy's Q trace.
        """
        results = []
        for block, options in self.episodes.items():
            if block not in self._envs:
                self._envs[block] = self.make_env()
            env = self._envs[block]
            if block not in self._baselines:
                greedy = self._rollout(env, options, GreedyAgent(self.cfg.online.reward, self.cfg, env.lookups),
                                       torch.nn.Identity(), self.run_paths.evaluation_rollout("greedy", block.first))
                self._baselines[block] = dict(des=self._des(env, options), greedy=self._score(greedy, env))
            agent = Agent(policy=policy, cfg=self.cfg, lookups=env.lookups, field_choice_method="interp")
            recorder = self._rollout(env, options, agent, policy,
                                     self.run_paths.evaluation_rollout("policy", block.first, env_steps),
                                     max_q=lambda obs, mask: masked_max_q(policy, obs, mask))
            results.append(BlockEvaluation(seed=self.cfg.train.seed, env_steps=env_steps, block=block.first,
                                           scores=dict(policy=self._score(recorder, env), **self._baselines[block]),
                                           q_trace=recorder.q_trace(self.timescale_s)))
        return results

    def _rollout(self, env: SimBlancoEnv, options: dict, agent: Agent, policy: torch.nn.Module, outdir: Path,
                 max_q: Callable | None = None) -> EpisodeRecorder:
        """Run an agent over the pinned episode through the offline runner."""
        recorder = EpisodeRecorder(env, options, max_q=max_q)
        OfflineRunner(agent=agent, policy=policy, cfg=self.cfg, lookups=env.lookups, telescope=self.telescope,
                      outdir=outdir).run(recorder)
        return recorder

    @staticmethod
    def _bands(env: SimBlancoEnv) -> list[str]:
        """Band of each filter index."""
        return [env.idx2filter[k] for k in range(env.nfilters)]

    def _score(self, recorder: EpisodeRecorder, env: SimBlancoEnv) -> SchedulerScore:
        """Score a recorded episode."""
        return score_episode(recorder.trace(), env.survey_definition.planned_observing_time, self._bands(env))

    def _des(self, env: SimBlancoEnv, options: dict) -> SchedulerScore:
        """Score DES's replayed expert schedule over the pinned episode."""
        _, info = env.reset(options=options)
        start = info["survey_progress_tracker"]
        steps = env.replay_expert_schedule(**options)
        bands = self._bands(env)
        rewards = sum(w * steps[term.value].to_numpy() for term, w in self.cfg.online.reward.terms.items())
        window_time = steps["window_time"].to_numpy()
        trace = EpisodeTrace(rewards=np.asarray(rewards, dtype=float), dead_time=steps["dead_time"].to_numpy(),
                             exposure_end=window_time,
                             uniformity=steps[[f"uniformity_{b}" for b in bands]].sum(axis=1).to_numpy(),
                             episode_end=float(window_time[-1]), start=start,
                             end=env.get_info()["survey_progress_tracker"])
        return score_episode(trace, env.survey_definition.planned_observing_time, bands)
