"""Offline and streaming evaluation, including replayable emission traces."""
import argparse
import json
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU

from ..training.brig import lag_ms, stream
from ..data.data import read_video
from ..modeling.model import DATASETS


def rouge_l(hyp, ref):
    # LCS F1 over tokenized sentences.
    previous = [0] * (len(ref) + 1)
    for word in hyp:
        row = [0]
        for j, other in enumerate(ref):
            row.append(previous[j] + 1 if word == other else max(previous[j + 1], row[-1]))
        previous = row
    return 200 * previous[-1] / max(1, len(hyp) + len(ref))


def score(records):
    first = records[0]
    fps = DATASETS[first["dataset"]][2]
    metric = BLEU(tokenize="zh" if first["dataset"] == "CSL-Daily" else "13a")
    refs, hyps, lag, rouge = [], [], [], []
    for row in records:
        if any(row[k] != first[k] for k in ("dataset", "alpha", "chunk")):
            raise ValueError("Mixed evaluation settings in one trace")
        refs.append(row["reference"])
        hyps.append(row["translation"])
        if first["alpha"] is not None:
            if row.get("fps", fps) != fps:
                raise ValueError("Trace frame rate differs from the evaluation protocol")
            if "times_s" in row:
                times = [t / fps for t in row["positions"]]
                if len(times) != len(row["times_s"]) or not np.allclose(times, row["times_s"], atol=0.0005):
                    raise ValueError("Emission timestamps disagree with the recorded frame positions")
            lag.append(lag_ms(row["positions"], row["frames"], fps))
        rouge.append(rouge_l(metric.tokenizer(hyps[-1]).split(), metric.tokenizer(refs[-1]).split()))
    return dict(dataset=first["dataset"], fps=fps, alpha=first["alpha"], chunk=first["chunk"],
                samples=len(records), bleu4=metric.corpus_score(hyps, [refs]).score,
                rouge_l=float(np.mean(rouge)), al_ms=float(np.mean(lag)) if lag else None)


def translate(model, policy, video, dataset, alpha, chunk, fps=None):
    fps = DATASETS[dataset][2] if fps is None else fps
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive frame rate")
    ids, positions = stream(model, policy, video, alpha if alpha is not None else 0,
                            chunk if alpha is not None else len(video))
    text = model.tokenizer.decode(ids, skip_special_tokens=True)
    return dict(dataset=dataset, fps=fps, alpha=alpha, chunk=chunk if alpha is not None else None,
                frames=len(video), translation=text, tokens=ids, positions=positions,
                times_s=[t / fps for t in positions])


def evaluate(args, model, policy, rows):
    model.eval()
    policy.eval()
    folder = args.out / "evaluation" / args.data.stem
    folder.mkdir(parents=True, exist_ok=True)
    for alpha in args.alpha if args.stage == "eval" else [None]:
        name = f"chunk{args.chunk}-alpha{alpha}" if alpha is not None else "offline"
        path = folder / f"{name}.jsonl"
        records = []
        with path.with_suffix(".tmp").open("w", encoding="utf8") as f:
            for row in rows:
                video = read_video(args.data.parent / row["pose"], args.device)
                trace = translate(model, policy, video, args.dataset, alpha, args.chunk)
                trace.update(id=row["id"], reference=row["text"])
                print(json.dumps(trace, ensure_ascii=False), file=f)
                records.append(trace)
        path.with_suffix(".tmp").replace(path)
        summary = json.dumps(score(records))
        path.with_suffix(".json").write_text(summary + "\n")
        print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Recompute metrics from a saved JSONL trace.")
    p.add_argument("trace", type=Path)
    rows = [json.loads(line) for line in p.parse_args().trace.read_text().splitlines()]
    print(json.dumps(score(rows)))
