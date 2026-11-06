"""Replay buffer and rollout collector, on synthetic transitions and a synthetic `SimBlancoEnv`."""
from functools import partial

import numpy as np
import pytest
import torch

from skyway.rl.policies.q_policies import QFlatPolicy
from skyway.rl.registry import build_network
from skyway.rl.rollouts import ReplayBuffer, RolloutCollector
from tests.unit.test_environment.test_sim_env import _command, _env, model  # noqa: F401

N_ACTIONS = 6


def _transition(i: int) -> dict:
    """A transition whose every field encodes i; its next state is transition i + 1's state."""
    return dict(state=np.full(3, i, dtype=np.float32), candidate_state=np.full((2, 4), i, dtype=np.float32),
                action=i % N_ACTIONS, reward=float(i), next_state=np.full(3, i + 1, dtype=np.float32),
                next_candidate_state=np.full((2, 4), i + 1, dtype=np.float32), terminated=i % 2 == 0,
                truncated=i % 3 == 0, dt=10.0 * i, action_mask=np.arange(N_ACTIONS) <= i % N_ACTIONS,
                next_action_mask=np.arange(N_ACTIONS) <= (i + 1) % N_ACTIONS)


def test_the_buffer_keeps_the_latest_transitions_up_to_capacity():
    buffer = ReplayBuffer(capacity=5, seed=0)
    for i in range(8):
        buffer.add(**_transition(i))
    assert len(buffer) == 5
    rewards = buffer.sample(64)[2].numpy()
    assert set(rewards) == {3.0, 4.0, 5.0, 6.0, 7.0}


def test_sampled_batches_are_in_the_ddqn_tuple_order_with_aligned_fields():
    buffer = ReplayBuffer(capacity=10, seed=0)
    for i in range(10):
        buffer.add(**_transition(i))
    (state, action, reward, next_state, terminated, mask, next_mask, cand, next_cand, slew,
     dt) = (x.numpy() for x in buffer.sample(32))
    i = reward.astype(int)
    np.testing.assert_array_equal(state[:, 0], i)
    np.testing.assert_array_equal(action, i % N_ACTIONS)
    np.testing.assert_array_equal(next_state[:, 0], i + 1)
    np.testing.assert_array_equal(terminated, i % 2 == 0)
    np.testing.assert_array_equal(mask, np.arange(N_ACTIONS)[None, :] <= (i % N_ACTIONS)[:, None])
    np.testing.assert_array_equal(next_mask, np.arange(N_ACTIONS)[None, :] <= ((i + 1) % N_ACTIONS)[:, None])
    np.testing.assert_array_equal(cand[:, 0, 0], i)
    np.testing.assert_array_equal(next_cand[:, 0, 0], i + 1)
    assert (slew == 0).all()
    np.testing.assert_array_equal(dt, 10.0 * i)


def _interleaved_episodes(n_workers: int, n_transitions: int, seed: int) -> list[tuple[int, dict]]:
    """(worker, transition) pairs, round-robin over workers, each worker's s equal to its previous s' within an
    episode; every observation encodes a unique id."""
    rng = np.random.default_rng(seed)
    next_id = iter(range(1, 10 ** 6))

    def obs(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (np.full(3, k, dtype=np.float32), np.full((2, 4), -k, dtype=np.float32),
                np.arange(N_ACTIONS) <= k % N_ACTIONS)

    current = [next(next_id) for _ in range(n_workers)]
    stream = []
    for j in range(n_transitions):
        w = j % n_workers
        s, nxt = current[w], next(next_id)
        done = rng.random() < 0.05
        (state, cand, mask), (next_state, next_cand, next_mask) = obs(s), obs(nxt)
        stream.append((w, dict(state=state, candidate_state=cand, action=j % N_ACTIONS, reward=float(j),
                               next_state=next_state, next_candidate_state=next_cand, terminated=done,
                               truncated=False, dt=float(nxt), action_mask=mask, next_action_mask=next_mask)))
        current[w] = next(next_id) if done else nxt
    return stream


def test_interleaved_workers_keep_the_latest_transitions_exactly_and_store_each_state_once():
    capacity = 100
    stream = _interleaved_episodes(n_workers=3, n_transitions=403, seed=1)
    buffer = ReplayBuffer(capacity=capacity, seed=0)
    for w, t in stream:
        buffer.add(worker=w, **t)
    assert len(buffer) == capacity

    latest = {t["reward"]: t for _, t in stream[-capacity:]}
    (state, action, reward, next_state, terminated, mask, next_mask, cand, next_cand, _,
     dt) = (x.numpy() for x in buffer.sample(2000))
    assert set(reward) == set(latest)
    for k in range(len(reward)):
        t = latest[reward[k]]
        np.testing.assert_array_equal(state[k], t["state"])
        np.testing.assert_array_equal(cand[k], t["candidate_state"])
        np.testing.assert_array_equal(mask[k], t["action_mask"])
        np.testing.assert_array_equal(next_state[k], t["next_state"])
        np.testing.assert_array_equal(next_cand[k], t["next_candidate_state"])
        np.testing.assert_array_equal(next_mask[k], t["next_action_mask"])
        assert (action[k], terminated[k], dt[k]) == (t["action"], t["terminated"], t["dt"])

    obs_bytes = 3 * 4 + 2 * 4 * 4 + N_ACTIONS
    assert buffer.nbytes < 0.6 * 2 * capacity * obs_bytes + capacity * 64


# ---------------------------------------------------------------------------
# Rollout collector
# ---------------------------------------------------------------------------

SEED = 3
N_STEPS = 90


@pytest.fixture(scope="module")
def policy(model):
    """An untrained Q-network on the cql_field observation."""
    cfg, _ = model
    torch.manual_seed(0)
    return QFlatPolicy(build_network(cfg), cfg.data.num_filters).eval()


def _greedy(policy, obs, mask) -> int:
    with torch.no_grad():
        return int(policy.select_action(torch.as_tensor(obs["global_state"])[None],
                                        torch.as_tensor(obs["candidate_state"])[None],
                                        torch.as_tensor(mask)[None]))


def _reference(env, policy, n_steps: int) -> list[dict]:
    """The env's own transitions under the greedy policy, resetting without a seed after each episode end."""
    obs, info = env.reset(seed=SEED)
    out = []
    for _ in range(n_steps):
        action = _greedy(policy, obs, info["action_mask"])
        next_obs, reward, terminated, truncated, next_info = env.step(_command(env, info, divmod(action, env.nfilters)))
        out.append(dict(state=obs["global_state"], action=action, reward=reward, next_state=next_obs["global_state"],
                        terminated=terminated, truncated=truncated, dt=next_info["dt"],
                        next_action_mask=next_info["action_mask"]))
        obs, info = env.reset() if terminated or truncated else (next_obs, next_info)
    return out


def test_the_collector_stores_exactly_the_policy_steps_of_its_env_across_episode_ends(model, policy):
    reference = _reference(_env(model, k_nights=1), policy, N_STEPS)
    assert sum(t["truncated"] for t in reference) >= 2

    buffer = ReplayBuffer(capacity=1000, seed=0)
    collector = RolloutCollector(env_fns=[partial(_env, model, k_nights=1)], policy=policy, buffer=buffer, seed=SEED)
    assert collector.collect(N_STEPS, epsilon=0.0) == N_STEPS
    assert len(buffer) == N_STEPS

    by_state = {(t["state"].tobytes(), t["action"]): t for t in reference}
    (state, action, reward, next_state, terminated, _, next_mask, _, _, _, dt) = (
        x.numpy() for x in buffer.sample(4000))
    seen = set()
    for k in range(len(reward)):
        key = (state[k].tobytes(), int(action[k]))
        t = by_state[key]
        seen.add(key)
        assert reward[k] == pytest.approx(t["reward"])
        assert dt[k] == pytest.approx(t["dt"])
        assert terminated[k] == t["terminated"]
        np.testing.assert_array_equal(next_state[k], t["next_state"])
        np.testing.assert_array_equal(next_mask[k], t["next_action_mask"])
    assert seen == set(by_state)


def test_exploration_takes_only_valid_actions(model, policy):
    buffer = ReplayBuffer(capacity=100, seed=0)
    collector = RolloutCollector(env_fns=[partial(_env, model, k_nights=1)], policy=policy, buffer=buffer, seed=SEED)
    collector.collect(40, epsilon=1.0)
    _, action, _, _, _, mask, *_ = buffer.sample(400)
    assert mask[torch.arange(len(action)), action].all()
