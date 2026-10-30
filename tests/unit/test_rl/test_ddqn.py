"""DDQN Bellman target: time-based discount exp(-dt / tau) and terminated vs truncated episode ends."""
import pytest
import torch
from torch import nn

from skyway.rl.algorithms.ddqn import DDQN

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
