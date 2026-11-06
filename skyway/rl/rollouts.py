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

    Observations (state, candidate state, action mask) are stored once each in a ring of `capacity + capacity // 10
    + 1` slots: a transition whose s equals its worker's previous s' points at that stored s' instead of storing s
    again. A transition is dropped once either of its observations is overwritten, so the buffer keeps `capacity`
    transitions while at most one in ten starts an episode. Arrays are allocated on the first `add`, from that
    transition's shapes.

    Parameters
    ----------
    capacity : int
        Number of transitions kept.
    seed : int, optional
        Seed of the sampling generator.
    """

    _OBS_FIELDS = ("state", "candidate_state", "action_mask")
    _FIELDS = ("action", "reward", "terminated", "truncated", "dt")

    def __init__(self, capacity: int, seed: int | None = None):
        self.capacity = int(capacity)
        self.obs_capacity = self.capacity + self.capacity // 10 + 1
        self._rng = np.random.default_rng(seed)
        self._obs: dict[str, np.ndarray] = {}
        self._arrays: dict[str, np.ndarray] = {}
        self._obs_written = 0
        self._idx = np.zeros((self.capacity, 2), dtype=np.int64)              # obs slots of s and s'
        self._users = np.full((self.obs_capacity, 2), -1, dtype=np.int64)    # transitions using an obs as s, s'
        self._alive = np.zeros(self.capacity, dtype=bool)
        self._last_next: dict[int, tuple[int, int]] = {}                      # worker -> (slot, write count) of s'
        self._next = 0
        self._filled = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def nbytes(self) -> int:
        """Bytes held by the stored arrays."""
        arrays = [*self._obs.values(), *self._arrays.values(), self._idx, self._users, self._alive]
        return sum(a.nbytes for a in arrays)

    def _kill(self, t: int) -> None:
        """Drop transition slot t if it holds a transition."""
        if t >= 0 and self._alive[t]:
            self._alive[t] = False
            self._size -= 1

    def _write_obs(self, state: np.ndarray, candidate_state: np.ndarray, action_mask: np.ndarray) -> int:
        """Store one observation in the next slot of the ring, dropping the transitions that used the slot, and
        return the slot."""
        slot = self._obs_written % self.obs_capacity
        for col in (0, 1):
            t = self._users[slot, col]
            if t >= 0 and self._idx[t, col] == slot:
                self._kill(t)
        self._users[slot] = -1
        for name, value in zip(self._OBS_FIELDS, (state, candidate_state, action_mask)):
            self._obs[name][slot] = value
        self._obs_written += 1
        return slot

    def add(self, worker: int = 0, **transition) -> None:
        """
        Store one transition, overwriting the oldest when full.

        Parameters
        ----------
        worker : int
            Env the transition came from; its s is stored only if it differs from that env's previous s'.
        **transition
            state, candidate_state, action, reward, next_state, next_candidate_state, terminated, truncated, dt (s),
            action_mask, next_action_mask.
        """
        if not self._arrays:
            for name in self._OBS_FIELDS:
                value = np.asarray(transition[name])
                dtype = np.float32 if value.dtype.kind == "f" else value.dtype
                self._obs[name] = np.zeros((self.obs_capacity, *value.shape), dtype=dtype)
            for name in self._FIELDS:
                value = np.asarray(transition[name])
                dtype = np.float32 if value.dtype.kind == "f" else value.dtype
                self._arrays[name] = np.zeros((self.capacity, *value.shape), dtype=dtype)
        t = self._next
        self._kill(t)
        s = (transition["state"], transition["candidate_state"], transition["action_mask"])
        slot, written = self._last_next.get(worker, (-1, -self.obs_capacity))
        # reuse the worker's last s' only if it is stored and is not the slot the s' write below overwrites
        if written <= self._obs_written - self.obs_capacity or not all(
                np.array_equal(self._obs[name][slot], value) for name, value in zip(self._OBS_FIELDS, s)):
            slot = self._write_obs(*s)
        next_slot = self._write_obs(transition["next_state"], transition["next_candidate_state"],
                                    transition["next_action_mask"])
        self._last_next[worker] = next_slot, self._obs_written - 1
        self._idx[t] = slot, next_slot
        self._users[slot, 0] = self._users[next_slot, 1] = t
        for name in self._FIELDS:
            self._arrays[name][t] = transition[name]
        self._alive[t] = True
        self._size += 1
        self._next = (t + 1) % self.capacity
        self._filled = max(self._filled, self._next if self._next else self.capacity)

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
        idx = self._rng.integers(0, self._filled, size=batch_size)
        dead = ~self._alive[idx]
        while dead.any():
            idx[dead] = self._rng.integers(0, self._filled, size=int(dead.sum()))
            dead = ~self._alive[idx]
        s, s_next = self._idx[idx, 0], self._idx[idx, 1]
        a = {name: torch.from_numpy(arr[idx]) for name, arr in self._arrays.items()}
        o = {name: torch.from_numpy(arr[s]) for name, arr in self._obs.items()}
        o_next = {name: torch.from_numpy(arr[s_next]) for name, arr in self._obs.items()}
        return (o["state"], a["action"], a["reward"], o_next["state"], a["terminated"], o["action_mask"],
                o_next["action_mask"], o["candidate_state"], o_next["candidate_state"], torch.zeros(batch_size),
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
                self.buffer.add(worker=i, state=self._obs["global_state"][i],
                                candidate_state=self._obs["candidate_state"][i], action=actions[i], reward=reward[i], next_state=next_obs["global_state"][i],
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
