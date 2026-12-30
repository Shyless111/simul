"""Code-level checks for the policy and streaming state transitions."""
import pytest
import torch

from ..training.brig import adaptation_loss, brier, lag_ms, policy_loss, stable_lengths, stream


def test_brier_signed_gain():
    p = torch.tensor([[.4, .5, .1], [.4, .3, .3]])
    b = brier(p.log(), torch.tensor([0, 0]))
    assert (b[0] - b[1]).item() == pytest.approx(.08)
    scores = torch.tensor([.5, .5], requires_grad=True)
    policy_loss(scores, b - b.flip(0)).backward()
    assert scores.grad[0] < 0 < scores.grad[1]
    assert policy_loss(scores, torch.zeros(2)).item() == pytest.approx(.005)
    q = torch.tensor([0., 1.])
    gains = torch.tensor([-1e-5, 1e-5])
    assert policy_loss(q, gains).item() == pytest.approx(-.24)


def test_prefixes():
    matches = torch.tensor([[1, 0, 1], [0, 1, 1], [1, 1, 1]])
    assert stable_lengths(matches).tolist() == [1, 1, 3]
    assert adaptation_loss(1., 2., 4.) == 2.25


def test_stream():
    class Stub:
        eos = 0

        def encode(self, video):
            return len(video)

        def predict(self, t, tokens):
            # First wait, then write twice at equality, then encounter early EOS.
            return {(15, 0): (9, .8), (30, 0): (3, .5), (30, 1): (4, .5),
                    (30, 2): (0, .1), (32, 2): (5, .9), (32, 3): (0, .9)}[t, len(tokens)]

    tokens, positions = stream(Stub(), torch.tensor, range(32), .5)
    assert tokens == [3, 4, 5] and positions == [30, 30, 32]
    assert lag_ms([15, 30, 30], 30, 25) == 700
