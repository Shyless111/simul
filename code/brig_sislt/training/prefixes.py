"""Generate stable labels once, using only a frozen stage-I teacher."""
import json

import torch

from .brig import stable_lengths, stream
from .checkpoint import fingerprint
from ..data.data import read_video
from .distributed import rank, synchronize, world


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


def cache_targets(args, model, rows):
    model.eval()
    cache = args.out / "prefixes" / fingerprint(args.out / "offline.pt")
    cache.mkdir(parents=True, exist_ok=True)
    keys = {}
    for index, row in enumerate(rows):
        source = args.data.parent / row["pose"]
        dest = cache / (fingerprint(source) + ".json")
        keys[row["id"]] = dest
        if index % world() != rank() or dest.exists():
            continue
        labels = teacher_targets(model, read_video(source, args.device))
        tmp = dest.with_suffix(f".{rank()}.tmp")
        tmp.write_text(json.dumps(labels))
        tmp.replace(dest)
    synchronize()
    return keys
