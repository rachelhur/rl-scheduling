"""Online-RL experience: parallel `SimBlancoEnv` workers collecting epsilon-greedy policy transitions into a replay
buffer."""
from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv


class ReplayBuffer:
    """
    Fixed-capacity in-memory buffer of transitions (s, a, r, s', dt, terminated, truncated), oldest overwritten
    first.

    Each transition stores its state and next state in full, with the action masks of both. Arrays are allocated
    on the first `add`, from that transition's shapes.

    Parameters
    ----------
    capacity : int
        Number of transitions kept.
    seed : int, optional
        Seed of the sampling generator.
    """

    _FIELDS = ("state", "candidate_state", "action", "reward", "next_state", "next_candidate_state", "terminated",
               "truncated", "dt", "action_mask", "next_action_mask")

    def __init__(self, capacity: int, seed: int | None = None):
        self.capacity = int(capacity)
        self._rng = np.random.default_rng(seed)
        self._arrays: dict[str, np.ndarray] = {}
        self._next = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, **transition) -> None:
        """
        Store one transition, overwriting the oldest when full.

        Parameters
        ----------
        **transition
            One value per name in `_FIELDS`: state, candidate_state, action, reward, next_state,
            next_candidate_state, terminated, truncated, dt (s), action_mask, next_action_mask.
        """
        if not self._arrays:
            for name in self._FIELDS:
                value = np.asarray(transition[name])
                dtype = np.float32 if value.dtype.kind == "f" else value.dtype
                self._arrays[name] = np.zeros((self.capacity, *value.shape), dtype=dtype)
        for name in self._FIELDS:
            self._arrays[name][self._next] = transition[name]
        self._next = (self._next + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """
        Uniform sample of stored transitions, with replacement, in the DDQN batch order.

        Parameters
        ----------
        batch_size : int
            Number of transitions.

        Returns
        -------
        tuple of torch.Tensor
            (state, action, reward, next_state, terminated, action_mask, next_action_mask, candidate_state,
            next_candidate_state, slew_distance, dt); slew_distance is zeros.
        """
        idx = self._rng.integers(0, self._size, size=batch_size)
        a = {name: torch.from_numpy(arr[idx]) for name, arr in self._arrays.items()}
        return (a["state"], a["action"], a["reward"], a["next_state"], a["terminated"], a["action_mask"],
                a["next_action_mask"], a["candidate_state"], a["next_candidate_state"], torch.zeros(batch_size),
                a["dt"])


class FlatActionEnv(gym.Wrapper):
    """
    A field-level env taking flat actions, `field_id * nfilters + filter_idx`, and returning only the action mask
    and `dt` in its info.

    Parameters
    ----------
    env : gym.Env
        Field-level env whose step info holds `action_mask` and `dt` (a `SimBlancoEnv`).
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(env.unwrapped.nfields * env.unwrapped.nfilters)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the env; info holds the action mask only."""
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, {"action_mask": info["action_mask"]}

    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]:
        """Step the env with the command of a flat action; info holds the action mask and dt."""
        env = self.env.unwrapped
        field_id, filter_idx = divmod(int(action), env.nfilters)
        fields = env.lookups.fields
        command = {"pointing": np.array([fields["ra"].to_numpy()[field_id], fields["dec"].to_numpy()[field_id]]),
                   "filter": filter_idx, "wait": 0}
        obs, reward, terminated, truncated, info = self.env.step(command)
        return obs, reward, terminated, truncated, {"action_mask": info["action_mask"], "dt": info["dt"]}


class RolloutCollector:
    """
    Runs one env per worker with epsilon-greedy masked-argmax actions and stores every policy step in a replay
    buffer.

    The envs reset themselves on the step after an episode ends (gymnasium's next-step autoreset); that step takes
    no action and is not stored. With one worker the env runs in the calling process, with more each runs in its
    own process. Every finished episode is appended to `episodes` as a dict: `rewards` and `dt` (s) per policy
    step, `q_first` (max valid Q at the episode's first state when it was acted on), `q_last` (max valid Q at the
    episode's last next state when the episode ended, 0 if terminated), and `terminated`.

    Parameters
    ----------
    env_fns : list of callable
        One constructor per worker of a field-level env whose step info holds `action_mask` and `dt`.
    policy : torch.nn.Module
        Q-policy with `get_q_values(x_glob, x_cand)`.
    buffer : ReplayBuffer
        Buffer the transitions go to.
    seed : int
        The envs are first reset with seeds seed, seed + 1, ...; also seeds the exploration generator.
    device : str or torch.device, optional
        Device of the policy.
    """

    def __init__(self, env_fns: list[Callable[[], gym.Env]], policy: torch.nn.Module, buffer: ReplayBuffer,
                 seed: int, device: str | torch.device = "cpu"):
        fns = [lambda fn=fn: FlatActionEnv(fn()) for fn in env_fns]
        kwargs = dict(autoreset_mode=AutoresetMode.NEXT_STEP)
        self.envs = SyncVectorEnv(fns, **kwargs) if len(fns) == 1 else AsyncVectorEnv(fns, shared_memory=False,
                                                                                       **kwargs)
        self.policy = policy
        self.buffer = buffer
        self.device = device
        self._rng = np.random.default_rng(seed)
        obs, info = self.envs.reset(seed=seed)
        self._obs = self._stack(obs)
        self._mask = info["action_mask"].astype(bool)
        self._resetting = np.zeros(self.envs.num_envs, dtype=bool)
        self._rewards: list[list[float]] = [[] for _ in range(self.envs.num_envs)]
        self._dts: list[list[float]] = [[] for _ in range(self.envs.num_envs)]
        self._q_first = np.zeros(self.envs.num_envs)
        self.episodes: list[dict] = []

    @staticmethod
    def _stack(obs: dict) -> dict:
        """Batched observation with the candidate states stacked into one array."""
        return {"global_state": np.asarray(obs["global_state"], dtype=np.float32),
                "candidate_state": np.stack(obs["candidate_state"]).astype(np.float32)}

    def _max_q(self, obs: dict, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Masked argmax and max of the policy's Q-values per env."""
        with torch.no_grad():
            q = self.policy.get_q_values(
                x_glob=torch.as_tensor(obs["global_state"], device=self.device),       # [n_envs, state_dim]
                x_cand=torch.as_tensor(obs["candidate_state"], device=self.device))    # [n_envs, n_actions]
            q = q.float().masked_fill(~torch.as_tensor(mask, device=self.device), torch.finfo(torch.float32).min)
            q_max, greedy = q.max(dim=1)                                               # [n_envs], [n_envs]
        return greedy.cpu().numpy(), q_max.cpu().numpy()

    def _actions(self, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
        """Masked argmax of the policy's Q-values, replaced with probability epsilon by a uniform valid action, and
        the max valid Q per env."""
        greedy, q_max = self._max_q(self._obs, self._mask)
        explore = self._rng.random(len(greedy)) < epsilon
        for i in np.flatnonzero(explore & self._mask.any(axis=1)):
            greedy[i] = self._rng.choice(np.flatnonzero(self._mask[i]))
        return greedy, q_max

    def collect(self, n_steps: int, epsilon: float) -> int:
        """
        Step every env until at least n_steps policy steps are stored.

        Parameters
        ----------
        n_steps : int
            Minimum number of policy steps to store.
        epsilon : float
            Probability of a uniform valid action instead of the greedy one.

        Returns
        -------
        int
            Number of policy steps stored; finished episodes are appended to `episodes`.
        """
        stored = 0
        while stored < n_steps:
            actions, q_max = self._actions(epsilon)
            obs, reward, terminated, truncated, info = self.envs.step(actions)
            next_obs, next_mask = self._stack(obs), info["action_mask"].astype(bool)
            for i in np.flatnonzero(~self._resetting):
                self.buffer.add(state=self._obs["global_state"][i], candidate_state=self._obs["candidate_state"][i],
                                action=actions[i], reward=reward[i], next_state=next_obs["global_state"][i],
                                next_candidate_state=next_obs["candidate_state"][i], terminated=terminated[i],
                                truncated=truncated[i], dt=info["dt"][i], action_mask=self._mask[i],
                                next_action_mask=next_mask[i])
                if not self._rewards[i]:
                    self._q_first[i] = q_max[i]
                self._rewards[i].append(float(reward[i]))
                self._dts[i].append(float(info["dt"][i]))
                stored += 1
            done = terminated | truncated
            if done.any():
                _, q_last = self._max_q(next_obs, next_mask)
                for i in np.flatnonzero(done):
                    self.episodes.append(dict(rewards=np.array(self._rewards[i]), dt=np.array(self._dts[i]),
                                              q_first=float(self._q_first[i]),
                                              q_last=0.0 if terminated[i] else float(q_last[i]),
                                              terminated=bool(terminated[i])))
                    self._rewards[i], self._dts[i] = [], []
            self._obs, self._mask, self._resetting = next_obs, next_mask, done
        return stored

    def close(self) -> None:
        """Close the envs."""
        self.envs.close()
