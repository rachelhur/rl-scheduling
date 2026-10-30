"""DDQN Bellman target: time-based discount exp(-dt / tau) and terminated vs truncated episode ends; the update
that scores only the needed candidates equals the full update."""
import pytest
import torch
from torch import nn

from skyway.rl.algorithms.ddqn import DDQN
from skyway.rl.neural_nets.neural_nets import ContextualScoreMLP
from skyway.rl.policies.q_policies import QFlatPolicy

N_ACTIONS = 2
REWARD = 1.0
NEXT_Q = 3.0
TAU_S = 2000.0 * 60.0


class FixedQ(nn.Module):
    """Q-network stub whose Q-values are the same for every state."""

    def __init__(self, q: float):
        super().__init__()
        self.q = nn.Parameter(torch.full((N_ACTIONS,), q))

    def get_q_values(self, state: torch.Tensor, candidate_states: torch.Tensor) -> torch.Tensor:
        return self.q.expand(state.shape[0], -1)  # [batch, n_actions]


def _algorithm(**kwargs) -> DDQN:
    policy = FixedQ(0.0)
    return DDQN(policy=policy, target=FixedQ(NEXT_Q), optimizer=torch.optim.SGD(policy.parameters(), lr=0.0),
                loss_function=nn.MSELoss(), **kwargs)


def _batch(terminated: bool, dt: float | None = None) -> tuple:
    """One transition: (state, action, reward, s', terminated, masks, next masks, candidates, next candidates,
    slew distance), plus dt in seconds when given."""
    batch = (torch.zeros(1, 1), torch.zeros(1), torch.tensor([REWARD]), torch.zeros(1, 1),
             torch.tensor([terminated]), torch.ones(1, N_ACTIONS, dtype=torch.bool),
             torch.ones(1, N_ACTIONS, dtype=torch.bool), torch.zeros(1, N_ACTIONS, 1),
             torch.zeros(1, N_ACTIONS, 1), torch.zeros(1))
    return batch if dt is None else (*batch, torch.tensor([dt]))


def _target(algorithm: DDQN, batch: tuple) -> float:
    return algorithm.train_step(batch, epoch_num=0, compute_metrics=True)["q_target_mean"]


@pytest.mark.parametrize("dt_s, expected", [(600.0, 3.985037437578046),     # 1 + exp(-10 / 2000) * 3
                                            (7200.0, 3.825293600752747)])  # 1 + exp(-120 / 2000) * 3
def test_truncated_or_running_target_bootstraps_discounted_by_elapsed_time(dt_s, expected):
    """A truncated transition is stored with terminated false, the same as a mid-episode one."""
    algorithm = _algorithm(discount_timescale_s=TAU_S)
    assert _target(algorithm, _batch(terminated=False, dt=dt_s)) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dt_s", [600.0, 7200.0])
def test_terminated_target_does_not_bootstrap(dt_s):
    algorithm = _algorithm(discount_timescale_s=TAU_S)
    assert _target(algorithm, _batch(terminated=True, dt=dt_s)) == pytest.approx(REWARD, rel=1e-6)


@pytest.mark.parametrize("terminated, expected", [(False, 3.97),   # 1 + 0.99 * 3
                                                  (True, 1.0)])
def test_offline_batch_without_dt_uses_per_step_gamma(terminated, expected):
    algorithm = _algorithm(gamma=0.99, discount_timescale_s=TAU_S)
    assert _target(algorithm, _batch(terminated=terminated)) == pytest.approx(expected, rel=1e-6)


def _score_net_algorithm(seed: int, use_double: bool, score_needed_candidates: bool) -> DDQN:
    """DDQN on a small ContextualScoreMLP in fp32; the same seed gives the same weights."""
    torch.manual_seed(seed)
    net = ContextualScoreMLP(global_dim=6, cand_feat_dim=4, hidden_dim=16, nlayers=2, score_dim=3, global_enc_dim=8,
                             use_contextual_gating=True)
    target_net = ContextualScoreMLP(global_dim=6, cand_feat_dim=4, hidden_dim=16, nlayers=2, score_dim=3,
                                    global_enc_dim=8, use_contextual_gating=True)
    policy = QFlatPolicy(net, num_filters=3)
    algorithm = DDQN(policy=policy, target=QFlatPolicy(target_net, num_filters=3),
                     optimizer=torch.optim.SGD(policy.parameters(), lr=0.0), loss_function=nn.HuberLoss(),
                     use_double=use_double, discount_timescale_s=TAU_S,
                     score_needed_candidates=score_needed_candidates)
    algorithm.use_amp = False
    return algorithm


def _random_batch(batch_size: int = 16, n_cands: int = 30, n_filters: int = 3) -> tuple:
    """Random transitions in the DDQN batch order, about 60% of actions valid; the last s' has no valid action and
    is terminal."""
    g = torch.Generator().manual_seed(0)
    n_actions = n_cands * n_filters
    masks = torch.rand(batch_size, n_actions, generator=g) < 0.6
    next_masks = torch.rand(batch_size, n_actions, generator=g) < 0.6
    next_masks[-1] = False
    actions = torch.multinomial(masks.float(), 1, generator=g).squeeze(1)
    terminated = torch.rand(batch_size, generator=g) < 0.2
    terminated[-1] = True
    return (torch.randn(batch_size, 6, generator=g), actions, torch.randn(batch_size, generator=g),
            torch.randn(batch_size, 6, generator=g), terminated, masks, next_masks,
            torch.randn(batch_size, n_cands, 4, generator=g), torch.randn(batch_size, n_cands, 4, generator=g),
            torch.zeros(batch_size), 600.0 * torch.rand(batch_size, generator=g))


@pytest.mark.parametrize("use_double", [True, False])
def test_needed_candidates_update_matches_full_update(use_double):
    """Scoring only the candidates the target needs gives the full update's loss, gradients, and metrics."""
    full = _score_net_algorithm(seed=1, use_double=use_double, score_needed_candidates=False)
    needed = _score_net_algorithm(seed=1, use_double=use_double, score_needed_candidates=True)
    batch = _random_batch()

    full_metrics = full.train_step(batch, epoch_num=0, compute_metrics=True)
    needed_metrics = needed.train_step(batch, epoch_num=0, compute_metrics=True)

    assert needed_metrics.keys() == full_metrics.keys()
    for key, value in full_metrics.items():
        assert needed_metrics[key] == pytest.approx(value, rel=1e-5, abs=1e-6), key
    for (name, p_full), p_needed in zip(full.policy.named_parameters(), needed.policy.parameters()):
        torch.testing.assert_close(p_needed.grad, p_full.grad, rtol=1e-5, atol=1e-6, msg=name)


@pytest.mark.parametrize("use_double", [True, False])
@pytest.mark.parametrize("score_needed_candidates", [False, True])
def test_target_does_not_bootstrap_from_a_next_state_with_no_valid_action(use_double, score_needed_candidates):
    """A truncated transition whose s' has no valid action has nothing left to collect: its target is r."""
    algorithm = _score_net_algorithm(seed=1, use_double=use_double, score_needed_candidates=score_needed_candidates)
    state, actions, rewards, next_state, _, masks, next_masks, *rest = _random_batch()
    batch = (state, actions, rewards, next_state, torch.zeros_like(rewards, dtype=torch.bool), masks,
             torch.zeros_like(next_masks), *rest)
    metrics = algorithm.train_step(batch, epoch_num=0, compute_metrics=True)
    assert metrics["q_target_mean"] == pytest.approx(rewards.mean().item(), rel=1e-6, abs=1e-6)
