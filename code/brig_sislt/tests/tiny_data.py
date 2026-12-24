"""Build a tiny random pose encoder and T5 locally for the CLI integration test."""
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from ..modeling.model import PoseEncoder


def create(root):
    torch.manual_seed(42)
    torch.save(PoseEncoder().state_dict(), root / "pose.pt")
    text = "red blue green yellow"
    corpus = [text, "Translate sign language video to English: "] * 30
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus), model_prefix=str(root / "small"),
        vocab_size=80, model_type="bpe", pad_id=0, eos_id=1, unk_id=2,
        bos_id=-1, minloglevel=2, shuffle_input_sentence=False,
    )
    tok = T5Tokenizer(str(root / "small.model"), extra_ids=0, legacy=False)
    tok.save_pretrained(root / "lm")
    config = T5Config(vocab_size=len(tok), d_model=32, d_ff=64, d_kv=16,
                      num_heads=2, num_layers=1, decoder_start_token_id=0,
                      eos_token_id=1, dropout_rate=0)
    T5ForConditionalGeneration(config).save_pretrained(root / "lm")
    with (root / "tiny.jsonl").open("w") as f:
        for i in range(2):
            np.save(root / f"{i}.npy", np.random.default_rng(i).random((4, 133, 3)))
            print('{"pose":"%s.npy","text":"%s"}' % (i, text), file=f)


if __name__ == "__main__":
    create(Path(sys.argv[1]))
