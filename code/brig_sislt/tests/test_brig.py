"""CPU checks with synthetic poses, no network or research checkpoints."""
import json
import sys

import numpy as np
import pytest
import torch
from transformers import T5Config, T5ForConditionalGeneration

from ..training.brig import adaptation_loss, brier, lag_ms, policy_loss, stable_lengths, stream
from ..modeling.model import PoseEncoder, Translator
from ..evaluation.evaluate import rouge_l, score
from ..cli import main


def test_brier_signed_gain():
    p = torch.tensor([[.4, .5, .1], [.4, .3, .3]])
    b = brier(p.log(), torch.tensor([0, 0]))
    assert (b[0] - b[1]).item() == pytest.approx(.08)
    scores = torch.tensor([.5, .5], requires_grad=True)
    policy_loss(scores, b - b.flip(0)).backward()
    assert scores.grad[0] < 0 < scores.grad[1]
    assert policy_loss(scores, torch.zeros(2)).item() == pytest.approx(.0125)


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
    assert rouge_l("a b c".split(), "a c".split()) == 80


def test_pipeline(tmp_path, monkeypatch, capsys):
    class Tokenizer:
        def __call__(self, *args, **kwargs):
            return type("Prompt", (), {"input_ids": torch.tensor([[2]])})

        def encode(self, *args, **kwargs):
            return [3, 4, 5, 6]

        def decode(self, ids, **kwargs):
            return " ".join(map(str, ids))

    def tiny_lm(*args, **kwargs):
        return T5ForConditionalGeneration(T5Config(
            vocab_size=8, d_model=16, d_ff=32, d_kv=8, num_heads=2,
            num_layers=1, decoder_start_token_id=0, eos_token_id=1))

    monkeypatch.setattr("brig_sislt.modeling.model.AutoTokenizer.from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr("brig_sislt.modeling.model.AutoModelForSeq2SeqLM.from_pretrained", tiny_lm)
    # Force a finite greedy sequence for the randomly initialized toy model.
    monkeypatch.setattr(Translator, "predict", lambda self, memory, ids:
                        ([3, 4, 5, 6, 1][len(ids)], self.decode(memory, ids).decoder_hidden_states[-1][0, -1]))
    torch.set_num_threads(1)
    monkeypatch.chdir(tmp_path)
    torch.save(PoseEncoder().state_dict(), "pose.pt")
    np.save("pose.npy", np.random.default_rng(0).random((4, 133, 3)))
    (tmp_path / "tiny.jsonl").write_text(json.dumps(dict(pose="pose.npy", text="3 4 5 6")))
    for stage in ("offline", "prefixes", "adapt", "policy", "eval"):
        if stage == "adapt":
            # The populated prefix cache must avoid another greedy teacher pass.
            def fail(*args):
                raise AssertionError("cache miss")
            monkeypatch.setattr("brig_sislt.training.prefixes.teacher_targets", fail)
        monkeypatch.setattr(sys, "argv", ["run.py", stage, "How2Sign", "tiny.jsonl",
                                         "--backbone", "pose.pt", "--device", "cpu",
                                         "--epochs", "1", "--alpha", "0", "1", "--chunk", "2"])
        main()
    root = tmp_path / "runs" / "How2Sign"
    trace = root / "evaluation" / "tiny" / "chunk2-alpha1.0.jsonl"
    assert score([json.loads(trace.read_text())])["bleu4"] == pytest.approx(100)
    monkeypatch.setattr(sys, "argv", ["run.py", "policy", "How2Sign", "tiny.jsonl",
                                     "--backbone", "pose.pt", "--device", "cpu",
                                     "--epochs", "2", "--resume"])
    main()
    assert torch.load(root / "policy.resume.pt", weights_only=True)["epoch"] == 2
    results = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    assert len(results) == 2
    assert results[0]["al_ms"] > results[1]["al_ms"]
    assert results[0]["bleu4"] == pytest.approx(100)
    assert results[0]["rouge_l"] == 100
    adapted = torch.load("runs/How2Sign/adapt.pt", weights_only=True)
    for key, value in torch.load("pose.pt", weights_only=True).items():
        assert torch.equal(value, adapted["pose." + key])
