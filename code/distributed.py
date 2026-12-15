"""Single-process or synchronous torchrun training with global token normalization."""
import os

import torch
import torch.distributed as dist


def initialize(device):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        cuda = device.startswith("cuda")
        if cuda:
            local = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local)
            device = f"cuda:{local}"
        dist.init_process_group("nccl" if cuda else "gloo")
    return device


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def synchronize():
    if dist.is_initialized():
        dist.barrier()


def total(value):
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def step(optimizer):
    # Each local loss was divided by the global example or token count.
    if dist.is_initialized():
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    total(p.grad)
    optimizer.step()
