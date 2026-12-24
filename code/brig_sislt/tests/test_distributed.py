"""Compare one synchronous update to the single-process objective."""
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ..training.brig import policy_loss
from ..training.distributed import step


def update(rank=None):
    p = torch.nn.Parameter(torch.tensor(0.3))
    opt = torch.optim.SGD([p], lr=0.1)
    gains = torch.tensor([.3, -.1, .7, .15, -.4])
    features = torch.arange(5.)
    if rank is not None:
        gains, features = gains[rank::2], features[rank::2]
    policy_loss((features * p).sigmoid(), gains).backward()
    step(opt)
    return p.detach()


def worker(rank, url, expected):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2)
    try:
        torch.testing.assert_close(update(rank), expected)
    finally:
        dist.destroy_process_group()


def test_global_normalization(tmp_path):
    mp.spawn(worker, args=((tmp_path / "sync").as_uri(), update()), nprocs=2)
