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
    """A transition whose every field encodes i."""
    return dict(state=np.full(3, i, dtype=np.float32), candidate_state=np.full((2, 4), i, dtype=np.float32),
                action=i % N_ACTIONS, reward=float(i), next_state=np.full(3, i + 0.5, dtype=np.float32),
                next_candidate_state=np.full((2, 4), i + 0.5, dtype=np.float32), terminated=i % 2 == 0,
                truncated=i % 3 == 0, dt=10.0 * i, action_mask=np.arange(N_ACTIONS) <= i % N_ACTIONS,
                next_action_mask=np.ones(N_ACTIONS, dtype=bool))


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
    np.testing.assert_array_equal(next_state[:, 0], i + 0.5)
    np.testing.assert_array_equal(terminated, i % 2 == 0)
    np.testing.assert_array_equal(mask, np.arange(N_ACTIONS)[None, :] <= (i % N_ACTIONS)[:, None])
    assert next_mask.all()
    np.testing.assert_array_equal(cand[:, 0, 0], i)
    np.testing.assert_array_equal(next_cand[:, 0, 0], i + 0.5)
    assert (slew == 0).all()
    np.testing.assert_array_equal(dt, 10.0 * i)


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
