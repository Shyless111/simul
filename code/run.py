"""Train stages I–III and replay Algorithm 1 on held-out pose sequences."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from brig import adaptation_loss, brier, lag_ms, policy_loss, read_policy, stable_lengths, stream
from model import DATASETS, Translator


def read_video(path, device):
    pose = np.load(path, allow_pickle=False)
    if pose.ndim != 3 or pose.shape[1:] != (133, 3) or not len(pose):
        raise ValueError(f"{path}: expected [frames, 133, 3]")
    return torch.as_tensor(pose, device=device, dtype=torch.float32)


@torch.no_grad()
def teacher_targets(model, video):
    full, _ = stream(model, None, video, 0, chunk=len(video))
    if not full:
        return [], [0] * len(video)
    target = model.ids(full)
    matches = []
    for end in range(1, len(video) + 1):
        out = model.decode(model.encode(video[:end]), full[:-1])
        matches.append(out.logits.argmax(-1).eq(target)[0])
    return full, stable_lengths(torch.stack(matches)).tolist()


@torch.no_grad()
def policy_example(model, video, prefix, tokens):
    forced = tokens + [model.eos]
    labels = model.ids(forced)
    full = brier(model.decode(model.encode(video), tokens).logits, labels)
    partial = model.decode(model.encode(prefix), tokens)
    gain = brier(partial.logits, labels) - full
    return partial.decoder_hidden_states[-1][0], gain[0]


def train_batch(model, policy, examples, stage, stable):
    states, gains = [], []
    for key, video, tokens in examples:
        if stage == "policy":
            prefix = video[:random.randint(1, len(video))]
            state, gain = policy_example(model, video, prefix, tokens)
            states.append(state)
            gains.append(gain)
            continue
        full = model.loss(model.encode(video), tokens + [model.eos])
        if stage == "adapt":
            t = random.randint(1, len(video))
            prefix = model.encode(video[:t])
            teacher, lengths = stable[key]
            direct = model.loss(prefix, tokens[:t * len(tokens) // len(video)])
            fixed = model.loss(prefix, teacher[:lengths[t - 1]])
            full = adaptation_loss(full, direct, fixed)
        (full / len(examples)).backward()
    if stage == "policy":
        scores = policy(torch.cat(states)).squeeze(-1)
        policy_loss(scores, torch.cat(gains)).backward()


def train(args, model, policy, rows):
    stable = {}
    if args.stage == "adapt":
        model.eval()
        for row in rows:
            key = row["pose"]
            stable[key] = teacher_targets(model, read_video(args.data.parent / key, args.device))
    if args.stage == "policy":
        model.eval().requires_grad_(False)
        target = policy
    else:
        model.train()
        model.pose.eval()
        target = model
    optimizer = torch.optim.AdamW((p for p in target.parameters() if p.requires_grad),
                                  lr=1e-4, weight_decay=1e-4)
    epochs = args.epochs or (20 if args.stage == "offline" else 10)
    for epoch in range(epochs):
        random.shuffle(rows)
        for i in range(0, len(rows), args.batch):
            optimizer.zero_grad(set_to_none=True)
            examples = []
            for row in rows[i:i + args.batch]:
                key = row["pose"]
                video = read_video(args.data.parent / key, args.device)
                tokens = model.tokenizer.encode(row["text"], add_special_tokens=False)
                examples.append((key, video, tokens))
            train_batch(model, policy, examples, args.stage, stable)
            optimizer.step()
        torch.save(target.state_dict(), args.out / f"{args.stage}.pt")
        print(f"{args.stage} {epoch + 1}/{epochs}", flush=True)


def rouge_l(hyp, ref):
    # LCS F1 over tokenized sentences.
    previous = [0] * (len(ref) + 1)
    for word in hyp:
        row = [0]
        for j, other in enumerate(ref):
            row.append(previous[j] + 1 if word == other else max(previous[j + 1], row[-1]))
        previous = row
    return 200 * previous[-1] / max(1, len(hyp) + len(ref))


def evaluate(args, model, policy, rows):
    from sacrebleu.metrics import BLEU
    model.eval()
    policy.eval()
    metric = BLEU(tokenize="zh" if args.dataset == "CSL-Daily" else "13a")
    fps = DATASETS[args.dataset][2]
    for alpha in args.alpha:
        refs, hyps, lag, rouge = [], [], [], []
        for row in rows:
            video = read_video(args.data.parent / row["pose"], args.device)
            ids, positions = stream(model, policy, video, alpha, args.chunk)
            text = model.tokenizer.decode(ids, skip_special_tokens=True)
            hyps.append(text)
            refs.append(row["text"])
            lag.append(lag_ms(positions, len(video), fps))
            rouge.append(rouge_l(metric.tokenizer(text).split(), metric.tokenizer(refs[-1]).split()))
        print(json.dumps(dict(alpha=alpha, samples=len(rows), bleu4=metric.corpus_score(hyps, [refs]).score,
                              rouge_l=np.mean(rouge), al_ms=np.mean(lag))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["offline", "adapt", "policy", "eval"])
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("data", type=Path)
    parser.add_argument("--backbone", required=True, type=Path)
    parser.add_argument("--lm", help="Local copy of the language model and tokenizer")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--alpha", type=float, nargs="+")
    parser.add_argument("--chunk", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stage == "eval" and not args.alpha:
        parser.error("provide one or more --alpha thresholds")
    if args.batch < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("batch and epochs must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if not rows:
        parser.error("empty manifest")
    args.out = args.out / args.dataset
    args.out.mkdir(parents=True, exist_ok=True)
    model = Translator(args.dataset, args.backbone, args.lm)
    if args.stage != "offline":
        name = "offline" if args.stage == "adapt" else "adapt"
        model.load_state_dict(torch.load(args.out / f"{name}.pt", map_location="cpu", weights_only=True))
    policy = read_policy(model.width)
    model.to(args.device)
    policy.to(args.device)
    if args.stage == "eval":
        policy.load_state_dict(torch.load(args.out / "policy.pt", map_location="cpu", weights_only=True))
        evaluate(args, model, policy, rows)
    else:
        train(args, model, policy, rows)


if __name__ == "__main__":
    main()
