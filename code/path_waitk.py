"""Exact per-target prefix contexts for a bidirectional pose encoder."""
import torch
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput

from streaming_eval import pose_prefix


def pack_decoder_context(contexts):
    """Each causal Decoder query attends only to its own independently encoded prefix."""
    if not contexts:
        raise ValueError('Empty decoder path')
    blocks, offsets, starts = [], {}, []
    width = 0
    for context in contexts:
        key = id(context)
        if key not in offsets:
            hidden = context['encoder_outputs'].last_hidden_state
            if hidden.shape[0] != 1:
                raise ValueError('Path packing requires one video per microbatch')
            offsets[key] = (width, width + hidden.shape[1])
            blocks.append(hidden)
            width += hidden.shape[1]
        starts.append(offsets[key])
    mask = contexts[0]['attention_mask'].new_zeros((1, len(contexts), width))
    for j, (context, (start, end)) in enumerate(zip(contexts, starts)):
        mask[:, j, start:end] = context['attention_mask']
    return dict(encoder_outputs=BaseModelOutput(last_hidden_state=torch.cat(blocks, dim=1)),
                attention_mask=mask)


def encode_path_context(model, raw, endpoints, device):
    if not endpoints or endpoints != sorted(endpoints):
        raise ValueError('Expected a nonempty monotonic source path')
    cache = {}
    for end in dict.fromkeys(endpoints):
        prefix = pose_prefix(raw, end, device, torch.bfloat16)
        encoded = model.encode(prefix)
        hidden = model.mt5_model.encoder(inputs_embeds=encoded['inputs_embeds'],
            attention_mask=encoded['attention_mask'], return_dict=True).last_hidden_state
        cache[end] = dict(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                          attention_mask=encoded['attention_mask'])
    return pack_decoder_context([cache[end] for end in endpoints])


def full_path_loss(model, raw, labels, endpoints):
    context = encode_path_context(model, raw, endpoints, labels.device)
    ids = model.mt5_model._shift_right(labels)
    result = model.mt5_model(**context, decoder_input_ids=ids, use_cache=False, return_dict=True)
    return F.cross_entropy(result.logits.float().flatten(0, 1), labels.flatten(),
                           label_smoothing=model.args.label_smoothing)
