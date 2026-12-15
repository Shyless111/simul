"""Uni-Sign one-hop distance partitions for the four pose streams."""
import torch


def adjacency(part):
    if part in ("left", "right"):
        size = 21
        edges = [(i - 1 if i % 4 != 1 else 0, i) for i in range(1, size)]
    elif part == "body":
        size = 9
        edges = [(0, i) for i in range(1, 5)] + [(i - 2, i) for i in range(5, 9)]
    elif part == "face_all":
        size = 18
        edges = [(i, i + 1) for i in range(16) if i != 8]
        edges += [(16, 9)] + [(17, i) for i in range(17)]
    else:
        raise ValueError(part)
    neighbors = torch.zeros(size, size)
    for i, j in edges:
        neighbors[i, j] = neighbors[j, i] = 1
    return torch.stack((torch.eye(size), neighbors)) / (1 + neighbors.sum(0))
