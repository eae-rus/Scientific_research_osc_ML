"""Causal adapter for the phase H123-D24. History belongs to one stream only."""

import torch
from torch import nn


class H123Memory(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        if len(backbone.encoder_blocks) != 24 or backbone.d_model != 128:
            raise ValueError("Expected H123-D24")
        self.base = backbone.requires_grad_(True)
        self.head = head.requires_grad_(True)
        # Last token: signed amplitudes, sin and cos of latent angles.
        # Each lag contributes a difference, P(FWD), P(valid), presence.
        self.adapter = nn.Sequential(
            nn.Linear(192 + 2 * 195, 32), nn.SiLU(), nn.Linear(32, 64)
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    frozen_core = False

    def freeze_core(self):
        """Keep the pretrained characteristic fixed, including dropout and buffers."""
        self.frozen_core = True
        self.base.requires_grad_(False).eval()
        self.head.requires_grad_(False).eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_core:
            self.base.eval()
            self.head.eval()
        return self

    def encode(self, features, provenance):
        m = self.base
        x, missing = m.sanitizer(features.transpose(1, 2))
        h = m.stem(x, missing)
        # Larger CUDA embedding backwards use a synchronizing sort, which
        # cannot be captured. Split only the lookup, keeping its exact mean.
        ids = provenance.long()
        width = max(1, 3072 // (ids.size(1) * ids.size(2)))
        context = (
            torch.cat(
                [m.provenance_embedding(part).mean(dim=2) for part in ids.split(width)]
            )
            if ids.is_cuda and torch.is_grad_enabled()
            else m.provenance_embedding(ids).mean(dim=2)
        )
        h = m.pos_encoder(h + context)
        mask = missing.all(dim=1)
        for block in m.encoder_blocks[:12]:
            h = block(h, key_padding_mask=mask)
        return h, mask

    @staticmethod
    def state(h):
        a, angle = h[:, -1].chunk(2, -1)
        return torch.cat((a, angle.sin(), angle.cos()), -1)

    def step(self, h, mask, history):
        """history [B,4,195], oldest first, on a 5 ms grid. No batch-global state."""
        now = self.state(h)
        parts = [now]
        for lag in (-1, -4):
            prev = history[:, lag]
            parts.extend(((prev[:, :192] - now) * prev[:, -1:], prev[:, 192:]))
        gain = 0.2 * self.adapter(torch.cat(parts, -1)).tanh() * history[:, -1, -1:]
        last = torch.cat((h[:, -1, :64] * (1 + gain), h[:, -1, 64:]), -1)
        x = torch.cat((h[:, :-1], last[:, None]), 1)
        for block in self.base.encoder_blocks[12:]:
            x = block(x, key_padding_mask=mask)
        out = self.head(self.base.final_norm(x))
        prob = torch.stack(
            (out["logits"].softmax(-1)[:, 1], out["applicability_logit"].sigmoid()), 1
        )
        entry = torch.cat((now, prob, torch.ones_like(prob[:, :1])), -1)
        return out, torch.cat((history[:, 1:], entry[:, None]), 1)
