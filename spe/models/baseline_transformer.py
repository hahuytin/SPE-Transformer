import torch
import torch.nn as nn

from .components.revin import RevIN
from .components.spectral_attn import VanillaCrossVariateAttention


class BaselineTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h):
        h_norm = self.norm1(h)
        attn_out, _ = self.attn(h_norm, h_norm, h_norm)
        h = h + self.drop1(attn_out)
        h = h + self.ffn(self.norm2(h))
        return h


class BaselineTransformer(nn.Module):
    def __init__(self, seq_len=96, pred_len=96, enc_in=1,
                 d_model=64, d_ff=128, n_layers=2, n_heads=4,
                 dropout=0.2, use_cross_variate_control=False, arch_mode="spe"):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.d_model = d_model
        self.arch_mode = arch_mode

        self.revin = RevIN(enc_in)
        self.input_proj = nn.Linear(1, d_model)

        self.layers = nn.ModuleList([
            BaselineTransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.cross_variate_layers = nn.ModuleList([
            VanillaCrossVariateAttention(d_model, n_heads, dropout)
            if use_cross_variate_control and enc_in > 1 else None
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(seq_len, pred_len)
        self.channel_proj = nn.Linear(d_model, 1)

    def forward(self, x):
        B, L, C = x.shape

        x = self.revin.normalize(x)
        h = x.permute(0, 2, 1).contiguous().view(B * C, L, 1)
        h = self.input_proj(h)

        for layer, cross_variate in zip(self.layers, self.cross_variate_layers):
            h = layer(h)
            if cross_variate is not None and C > 1:
                H = h.view(B, C, L, self.d_model)
                H = cross_variate(H)
                h = H.view(B * C, L, self.d_model)

        h = self.final_norm(h)
        h = h.permute(0, 2, 1)
        h = self.temporal_proj(h)
        h = h.permute(0, 2, 1)
        h = self.channel_proj(h)

        out = h.squeeze(-1).view(B, C, self.pred_len).permute(0, 2, 1)
        out = self.revin.denormalize(out)
        return out

    def get_architecture_summary(self):
        has_cross_variate = any(layer is not None for layer in self.cross_variate_layers)
        return {
            "arch_mode": self.arch_mode,
            "n1_type": "linear_embedding",
            "n2_type": "temporal_self_attention",
            "n3_type": "vanilla_cross_variate" if has_cross_variate and self.enc_in > 1 else "none",
        }

    def get_diagnostics(self):
        return {}
