"""LAF adaptation: length bins and positional memory after the pose Encoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput


class LengthAwareMemory(nn.Module):
    def __init__(self, width, bin_frames=10, max_frames=2000):
        super().__init__()
        if bin_frames < 1 or max_frames < 1:
            raise ValueError('LAF length bin and maximum must be positive')
        self.bin_frames = bin_frames
        self.classes = math.ceil(max_frames / bin_frames)
        self.predictor = nn.Sequential(nn.Linear(width, width), nn.Tanh(),
                                       nn.Linear(width, self.classes))

    def forward(self, hidden, mask, prompt_length, prefix_flags, total_frames=None):
        valid = mask.bool()
        lengths = valid.sum(1).long()
        expected = torch.arange(mask.shape[1], device=mask.device)[None] < lengths[:, None]
        if not torch.equal(valid, expected) or (lengths <= prompt_length).any():
            raise ValueError('LAF requires contiguous prompt and at least one real frame')
        if prefix_flags.shape != lengths.shape:
            raise ValueError('LAF requires one explicit prefix/full flag per sample')
        real = valid.clone()
        real[:, :prompt_length] = False
        pooled = (hidden.float() * real[..., None]).sum(1) / real.sum(1)[:, None]
        logits = self.predictor(pooled)
        observed = lengths - prompt_length
        predicted = (logits.argmax(-1) + 1) * self.bin_frames
        loss = logits.sum() * 0
        if self.training:
            if total_frames is None or total_frames.shape != lengths.shape:
                raise ValueError('LAF training requires full raw-video lengths')
            total_frames = total_frames.to(lengths.device)
            target = (total_frames + self.bin_frames - 1) // self.bin_frames - 1
            if (target >= self.classes).any() or (total_frames < observed).any():
                raise ValueError('LAF full length exceeds configured classes or precedes prefix')
            loss = F.cross_entropy(logits.float(), target)
            desired = (target + 1) * self.bin_frames
        else:
            # No total_frames is consulted at inference, even if a caller supplies it.
            desired = predicted
        extra = (desired - observed).clamp_min(0) * prefix_flags.to(lengths.device).long()
        sequences = []
        for row, length, count in zip(hidden, lengths.tolist(), extra.tolist()):
            positions = torch.arange(length - prompt_length, length - prompt_length + count,
                                     device=hidden.device, dtype=torch.float32)
            frequency = torch.exp(torch.arange(0, hidden.shape[-1], 2, device=hidden.device)
                                  * (-math.log(10000.) / hidden.shape[-1]))
            angles = positions[:, None] * frequency[None]
            pe = torch.zeros(count, hidden.shape[-1], device=hidden.device)
            pe[:, 0::2] = angles.sin()
            pe[:, 1::2] = angles[:, :hidden.shape[-1] // 2].cos()
            sequences.append(torch.cat([row[:length], pe.to(hidden.dtype)]))
        width = max(len(row) for row in sequences)
        memory = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in sequences])
        memory_mask = (torch.arange(width, device=mask.device)[None]
                       < (lengths + extra)[:, None]).to(mask.dtype)
        return dict(encoder_outputs=BaseModelOutput(last_hidden_state=memory),
                    attention_mask=memory_mask), dict(
                        laf_length_loss=loss, laf_predicted_frames=predicted.detach(),
                        laf_future_positions=extra.detach())
