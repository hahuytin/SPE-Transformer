import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalFilterBank(nn.Module):
    """N1: Multi-scale dilated causal 1D convolutions."""

    def __init__(self, d_model, n_scales=4, kernel_size=3):
        super().__init__()
        assert d_model % n_scales == 0
        self.n_scales = n_scales
        self.d_per_scale = d_model // n_scales
        self.kernel_size = kernel_size
        self.dilations = [1, 2, 4, 8][:n_scales]

        self.convs = nn.ModuleList([
            nn.Conv1d(1, self.d_per_scale, kernel_size, dilation=d, bias=True)
            for d in self.dilations
        ])
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()

    def forward(self, x):
        # x: (B, L, 1)
        x_t = x.transpose(1, 2)  # (B, 1, L)
        outs = []
        for i, conv in enumerate(self.convs):
            pad = self.dilations[i] * (self.kernel_size - 1)
            x_padded = F.pad(x_t, (pad, 0))
            outs.append(conv(x_padded))
        h = torch.cat(outs, dim=1)  # (B, d_model, L)
        h = h.transpose(1, 2)  # (B, L, d_model)
        return self.act(self.norm(h))

    def get_filter_norms(self):
        return [conv.weight.data.norm(2).item() for conv in self.convs]


class LinearEmbedding(nn.Module):
    """Ablation replacement for N1."""

    def __init__(self, d_model):
        super().__init__()
        self.proj = nn.Linear(1, d_model)

    def forward(self, x):
        return self.proj(x)

    def get_filter_norms(self):
        return []
