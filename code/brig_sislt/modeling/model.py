"""Pose-only Uni-Sign front end and T5 translator."""
import torch
from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .stgcn_layers import adjacency, get_stgcn_chain


# Language model, prompt language, evaluation FPS (Appendix B.3).
DATASETS = {
    "CSL-Daily": ("google/mt5-base", "Chinese", 30),
    "PHOENIX2014T": ("google/mt5-base", "German", 25),
    "How2Sign": ("google/mt5-base", "English", 30),
}


def normalize(pose):
    """Normalize only the observed COCO-WholeBody frames."""
    body = pose[:, [0, *range(3, 11)]]
    valid = body[body[..., 2] > 0.3][:, :2]
    if len(valid) < 4:
        center, scale = 0, 0
    else:
        lo, hi = valid.amin(0), valid.amax(0)
        center, scale = (hi + lo) / 2, (hi - lo).max()
    parts = dict(body=body, left=pose[:, 91:112], right=pose[:, 112:133],
                 face_all=pose[:, [*range(23, 40, 2), *range(83, 91), 53]])
    for name, part in parts.items():
        xy = part[..., :2]
        if name == "body":
            xy = 2 * (xy - center)
        else:
            anchor = -1 if name == "face_all" else 0
            xy = xy - xy[:, anchor].unsqueeze(1)
        if scale > 0:
            x = torch.cat((xy / scale, part[..., 2:]), -1).clamp(-1, 1)
            parts[name] = x.masked_fill(part[..., 2:] <= 0.3, 0)
        else:
            parts[name] = torch.zeros_like(part)
    return parts


class PoseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_linear = nn.ModuleDict()
        self.gcn_modules = nn.ModuleDict()
        self.fusion_gcn_modules = nn.ModuleDict()
        for part in ("body", "left", "right", "face_all"):
            a = adjacency(part)
            self.proj_linear[part] = nn.Linear(3, 64)
            self.gcn_modules[part], dim = get_stgcn_chain(64, "spatial", (1, len(a)), a, True)
            self.fusion_gcn_modules[part], _ = get_stgcn_chain(dim, "temporal", (5, len(a)), a, True)
        for modules in (self.proj_linear, self.gcn_modules, self.fusion_gcn_modules):
            modules["left"] = modules["right"]
        self.part_para = nn.Parameter(torch.zeros(1024))
        self.pose_proj = nn.Linear(1024, 768)

    def forward(self, pose):
        parts = []
        anchors = {"left": -2, "right": -1, "face_all": 0}
        for name, x in normalize(pose).items():
            x = self.proj_linear[name](x).permute(2, 0, 1).unsqueeze(0)
            x = self.gcn_modules[name](x)
            if name == "body":
                body = x
            else:
                x = x + body[..., anchors[name]].unsqueeze(-1)
            x = self.fusion_gcn_modules[name](x)
            parts.append(x.mean(-1).transpose(1, 2))
        return self.pose_proj(torch.cat(parts, -1) + self.part_para)


class Translator(nn.Module):
    def __init__(self, dataset, backbone, lm=None):
        super().__init__()
        name, language, _ = DATASETS[dataset]
        self.pose = PoseEncoder()
        state = torch.load(backbone, map_location="cpu", weights_only=True)
        state = state.get("model", state)
        self.pose.load_state_dict({k: state[k] for k in self.pose.state_dict()})
        self.pose.requires_grad_(False).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(lm or name, use_fast=False, legacy=False)
        self.lm = AutoModelForSeq2SeqLM.from_pretrained(lm or name)
        self.width = self.lm.config.d_model
        self.bridge = nn.Identity() if self.width == 768 else nn.Linear(768, self.width)
        self.eos = self.lm.config.eos_token_id
        prompt = self.tokenizer(f"Translate sign language video to {language}: ", return_tensors="pt")
        self.register_buffer("prompt", prompt.input_ids, persistent=False)

    def ids(self, tokens):
        return torch.tensor([tokens], dtype=torch.long, device=self.prompt.device)

    def encode(self, video):
        prompt = self.lm.get_input_embeddings()(self.prompt)
        visual = self.bridge(self.pose(video))
        return self.lm.get_encoder()(inputs_embeds=torch.cat((prompt, visual), 1))

    def decode(self, memory, history):
        ids = self.ids([self.lm.config.decoder_start_token_id, *history])
        return self.lm(encoder_outputs=memory, decoder_input_ids=ids,
                       output_hidden_states=True, use_cache=False)

    def predict(self, memory, history):
        out = self.decode(memory, history)
        return out.logits[0, -1].argmax().item(), out.decoder_hidden_states[-1][0, -1]

    def loss(self, memory, tokens):
        if not tokens:
            return memory.last_hidden_state.new_zeros(())
        return self.lm(encoder_outputs=memory, labels=self.ids(tokens), use_cache=False).loss
