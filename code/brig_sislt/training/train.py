"""Offline training, hybrid adaptation and Brier-supervised policy fitting."""
import json
import random

import torch

from .brig import adaptation_loss, brier, policy_loss
from .checkpoint import fingerprint, resume, save
from ..data.data import read_video
from .distributed import rank, step, synchronize, total, world


@torch.no_grad()
def policy_example(model, video, prefix, tokens):
    forced = tokens + [model.eos]
    labels = model.ids(forced)
    full = brier(model.decode(model.encode(video), tokens).logits, labels)
    partial = model.decode(model.encode(prefix), tokens)
    gain = brier(partial.logits, labels) - full
    return partial.decoder_hidden_states[-1][0], gain[0]


def translation_loss(model, video, tokens, stable_file):
    full = model.loss(model.encode(video), tokens + [model.eos])
    if stable_file is None:
        return full
    t = random.randint(1, len(video))
    prefix = model.encode(video[:t])
    teacher, lengths = json.loads(stable_file.read_text())
    direct = model.loss(prefix, tokens[:t * len(tokens) // len(video)])
    stable = model.loss(prefix, teacher[:lengths[t - 1]])
    return adaptation_loss(full, direct, stable)


def train_batch(args, model, policy, rows, stable):
    states, gains = [], []
    loss_sum = torch.zeros((), device=args.device)
    for row in rows[rank()::world()]:
        video = read_video(args.data.parent / row["pose"], args.device)
        tokens = model.tokenizer.encode(row["text"], add_special_tokens=False)
        if args.stage == "policy":
            prefix = video[:random.randint(1, len(video))]
            state, gain = policy_example(model, video, prefix, tokens)
            states.append(state)
            gains.append(gain)
        else:
            loss = translation_loss(model, video, tokens, stable.get(row["id"])) / len(rows)
            loss.backward()
            loss_sum += loss.detach()
    if args.stage == "policy":
        scores = policy(torch.cat(states)).squeeze(-1)
        loss = policy_loss(scores, torch.cat(gains))
        loss.backward()
        loss_sum = loss.detach()
    return total(loss_sum).item()


def train(args, model, policy, rows, stable):
    if args.stage == "policy":
        model.eval().requires_grad_(False)
        target = policy
    else:
        model.train()
        model.pose.eval()
        target = model
    optimizer = torch.optim.AdamW((p for p in target.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay, foreach=False)
    start = resume(args, target, optimizer)
    epochs = args.epochs or (20 if args.stage == "offline" else 10)
    if min(args.batch, len(rows)) < world():
        raise ValueError("Need at least one example per process")
    for epoch in range(start, epochs):
        seed = args.seed + epoch * world()
        random.seed(seed + rank())
        torch.manual_seed(seed + rank())
        order = random.Random(seed).sample(rows, len(rows))
        # Merge a tiny last batch so no process is left without examples.
        starts = list(range(0, len(rows), args.batch))
        if len(rows) - starts[-1] < world():
            starts.pop()
        losses = []
        for begin, end in zip(starts, starts[1:] + [len(rows)]):
            optimizer.zero_grad(set_to_none=True)
            losses.append(train_batch(args, model, policy, order[begin:end], stable))
            step(optimizer)
        if rank() == 0:
            weights = target.state_dict()
            save(weights, args.out / f"{args.stage}.pt")
            save(dict(epoch=epoch + 1, weights=weights, optimizer=optimizer.state_dict(),
                      manifest=fingerprint(args.data)), args.out / f"{args.stage}.resume.pt")
            print(f"{args.stage} {epoch + 1}/{epochs} loss={sum(losses)/len(losses):.5f}", flush=True)
        synchronize()
