"""Shared routing: FAI removes mask outputs; LAF retains positional Decoder memory."""

import torch
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput


def append_future_context(embeds, attention_mask, prompt_length, prefix_examples,
                          embedding, count):
    if count < 0:
        raise ValueError('future_mask_count must be non-negative')
    if count == 0:
        return dict(inputs_embeds=embeds, attention_mask=attention_mask)
    if prefix_examples.shape != embeds.shape[:1]:
        raise ValueError('One prefix flag is required per example')
    valid = attention_mask.bool()
    lengths = valid.sum(1).long()
    expected = torch.arange(embeds.shape[1], device=embeds.device)[None] < lengths[:, None]
    if not torch.equal(valid, expected) or (lengths < prompt_length).any():
        raise ValueError('Expected contiguous prompt/real frames before padding')
    counts = prefix_examples.to(device=embeds.device, dtype=torch.long) * count
    if not counts.any():
        return dict(inputs_embeds=embeds, attention_mask=attention_mask)
    width = int((lengths + counts).max())
    packed = []
    for row, length, slots in zip(embeds, lengths.tolist(), counts.tolist()):
        sequence = torch.cat([row[:length], embedding.to(embeds.dtype).expand(slots, -1)])
        packed.append(F.pad(sequence, (0, 0, 0, width - len(sequence))))
    packed_mask = (torch.arange(width, device=embeds.device)[None]
                   < (lengths + counts)[:, None]).to(attention_mask.dtype)
    # Valid prompt/real positions keep their index. Padding safely gathers position 0.
    positions = torch.arange(embeds.shape[1], device=embeds.device).expand(embeds.shape[0], -1)
    positions = positions.masked_fill(~valid, 0)
    future_positions = lengths[:, None] + torch.arange(count, device=embeds.device)[None]
    future_valid = torch.arange(count, device=embeds.device)[None] < counts[:, None]
    future_positions = future_positions.masked_fill(~future_valid, 0)
    return dict(inputs_embeds=torch.stack(packed), attention_mask=packed_mask,
                real_positions=positions, decoder_attention_mask=attention_mask,
                future_positions=future_positions, future_attention_mask=future_valid)


def decoder_inputs(mt5_model, encoded, *, capture_future=False):
    if 'laf_module' in encoded:
        hidden = mt5_model.encoder(inputs_embeds=encoded['inputs_embeds'],
                                  attention_mask=encoded['attention_mask'],
                                  return_dict=True).last_hidden_state
        context, stats = encoded['laf_module'](
            hidden, encoded['attention_mask'], encoded['laf_prompt_length'],
            encoded['laf_prefix_flags'], encoded.get('laf_total_frames'))
        encoded.update(stats)
        return context
    if 'real_positions' not in encoded:
        return dict(inputs_embeds=encoded['inputs_embeds'], attention_mask=encoded['attention_mask'])
    hidden = mt5_model.encoder(inputs_embeds=encoded['inputs_embeds'],
                               attention_mask=encoded['attention_mask'],
                               return_dict=True).last_hidden_state
    if capture_future:
        future_positions = encoded['future_positions']
        encoded['future_features'] = hidden.gather(
            1, future_positions[..., None].expand(-1, -1, hidden.shape[-1]))
        encoded['future_features'] = encoded['future_features'].masked_fill(
            ~encoded['future_attention_mask'][..., None], 0)
    positions = encoded['real_positions']
    hidden = hidden.gather(1, positions[..., None].expand(-1, -1, hidden.shape[-1]))
    mask = encoded['decoder_attention_mask']
    hidden = hidden.masked_fill(~mask.bool()[..., None], 0)
    return dict(encoder_outputs=BaseModelOutput(last_hidden_state=hidden), attention_mask=mask)


def load_unisign_checkpoint(model, state, *, initialize_future_mask=False, initialize_laf=False):
    """Strict loading; explicitly initialize new parameters only for old checkpoints."""
    if initialize_future_mask and hasattr(model, 'future_mask_embedding') and 'future_mask_embedding' not in state:
        state = dict(state, future_mask_embedding=model.future_mask_embedding.detach().clone())
    if initialize_laf and hasattr(model, 'laf'):
        keys = {key for key in model.state_dict() if key.startswith('laf.')}
        present = keys.intersection(state)
        if present and present != keys:
            raise ValueError('Incomplete LAF checkpoint')
        if not present:
            state = dict(state, **{key: value for key, value in model.state_dict().items()
                                  if key in keys})
    return model.load_state_dict(state, strict=True)
