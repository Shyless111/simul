"""BriG-SiSLT objectives and streaming decisions. Token histories exclude EOS."""
import torch
from torch import nn

from .distributed import total


def read_policy(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(),
                         nn.Linear(128, 1), nn.Sigmoid())


def brier(logits, labels):
    """Eq. 4 without materializing a one-hot vocabulary tensor."""
    p = logits.float().softmax(-1)
    correct = p.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return 1 + p.square().sum(-1) - 2 * correct


def policy_loss(scores, gain):
    """Eq. 7 over the concatenated, unpadded target positions of a batch."""
    gain = gain.detach()
    count, summed = total(torch.stack((gain.new_tensor(gain.numel()), gain.sum())))
    centered = gain - summed / count
    variance = total(centered.square().sum()) / count
    normalized = centered / (variance.sqrt() + 1e-5)
    return (0.02 * scores.square() - scores * normalized).sum() / count


def stable_lengths(matches):
    """Eq. 8. Each row compares teacher predictions to its full greedy output.

    Forcing the full hypothesis is equivalent to greedy decoding up to the
    first disagreement. Everything beyond that disagreement is discarded.
    """
    lcp = matches.long().cumprod(-1).sum(-1)
    return lcp.cummax(0).values


def adaptation_loss(full, direct, stable):
    return full + 0.5 * (0.75 * direct + 0.25 * stable)


@torch.no_grad()
def stream(model, policy, video, alpha, chunk=15, limit=256):
    """Algorithm 1. Re-encode only when new frames arrive."""
    if not 0 <= alpha <= 1 or chunk < 1 or not len(video):
        raise ValueError("Expected a nonempty video, positive chunk and alpha in [0,1]")
    n = len(video)
    t = min(chunk, n)
    tokens, positions = [], []
    memory = model.encode(video[:t])
    while len(tokens) < limit:
        token, state = model.predict(memory, tokens)
        if t < n and (token == model.eos or policy(state).item() > alpha):
            t = min(n, t + chunk)
            memory = model.encode(video[:t])
        elif token == model.eos:
            return tokens, positions
        else:
            tokens.append(token)
            positions.append(t)
    raise RuntimeError("Token limit reached before EOS")


def lag_ms(positions, n, fps):
    """Eq. 18. Stop at the first emission with full input, or use all tokens."""
    if not positions:
        raise ValueError("Average Lagging is undefined for an empty translation")
    end = positions.index(n) + 1 if n in positions else len(positions)
    lag = sum(t - i * n / len(positions) for i, t in enumerate(positions[:end]))
    return 1000 * lag / (fps * end)
