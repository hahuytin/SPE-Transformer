import torch.nn as nn

from .components.revin import RevIN
from .components.filter_bank import CausalFilterBank, LinearEmbedding
from .components.multiband import MultiBandBlock, SimpleFFNBlock, TemporalSelfAttentionBlock
from .components.spectral_attn import PhaseAwareCrossVariateAttention, VanillaCrossVariateAttention


class SPETransformer(nn.Module):
    def __init__(self, seq_len=96, pred_len=96, enc_in=1,
                 d_model=64, d_ff=128, n_layers=2, n_heads=4,
                 n_filter_scales=4, n_freq_bands=3, dropout=0.2,
                 ablation="full", arch_mode="spe"):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.d_model = d_model
        self.ablation = ablation
        self.arch_mode = arch_mode

        self.revin = RevIN(enc_in)

        use_linear_stem = ablation == "no_n1"
        if use_linear_stem:
            self.input_embed = LinearEmbedding(d_model)
        else:
            self.input_embed = CausalFilterBank(d_model, n_scales=n_filter_scales)

        self.n2_layers = nn.ModuleList()
        self.n3_layers = nn.ModuleList()
        for _ in range(n_layers):
            if ablation == "no_n2":
                if arch_mode == "fair":
                    self.n2_layers.append(TemporalSelfAttentionBlock(d_model, n_heads, d_ff, dropout))
                else:
                    self.n2_layers.append(SimpleFFNBlock(d_model, d_ff, dropout))
            else:
                self.n2_layers.append(MultiBandBlock(d_model, d_ff, seq_len, n_freq_bands, dropout))

            if enc_in <= 1:
                self.n3_layers.append(None)
            elif ablation == "no_n3":
                if arch_mode == "fair":
                    self.n3_layers.append(VanillaCrossVariateAttention(d_model, n_heads, dropout))
                else:
                    self.n3_layers.append(None)
            else:
                self.n3_layers.append(PhaseAwareCrossVariateAttention(
                    d_model, n_heads, dropout
                ))

        self.final_norm = nn.LayerNorm(d_model)
        self.temporal_proj = nn.Linear(seq_len, pred_len)
        self.channel_proj = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (B, L, C)
        B, L, C = x.shape

        x = self.revin.normalize(x)

        # Channel-independent: (B, L, C) -> (B*C, L, 1)
        h = x.permute(0, 2, 1).contiguous().view(B * C, L, 1)

        h = self.input_embed(h)

        for n2, n3 in zip(self.n2_layers, self.n3_layers):
            h = n2(h)

            if n3 is not None and C > 1:
                H = h.view(B, C, L, self.d_model)
                H = n3(H)
                h = H.view(B * C, L, self.d_model)

        h = self.final_norm(h)
        h = h.permute(0, 2, 1)          # (B*C, d_model, L)
        h = self.temporal_proj(h)        # (B*C, d_model, pred_len)
        h = h.permute(0, 2, 1)          # (B*C, pred_len, d_model)
        h = self.channel_proj(h)         # (B*C, pred_len, 1)

        out = h.squeeze(-1).view(B, C, self.pred_len).permute(0, 2, 1)

        out = self.revin.denormalize(out)
        return out

    def get_architecture_summary(self):
        return {
            "arch_mode": self.arch_mode,
            "n1_type": "linear_embedding" if self.ablation == "no_n1" else "causal_filter_bank",
            "n2_type": (
                "temporal_self_attention"
                if self.ablation == "no_n2" and self.arch_mode == "fair"
                else "simple_ffn"
                if self.ablation == "no_n2"
                else "multiband_spectral"
            ),
            "n3_type": (
                "none"
                if self.enc_in <= 1
                else "vanilla_cross_variate"
                if self.ablation == "no_n3" and self.arch_mode == "fair"
                else "none"
                if self.ablation == "no_n3"
                else "phase_aware_cross_variate"
            ),
        }

    def get_diagnostics(self):
        diag = {}
        if hasattr(self.input_embed, "get_filter_norms"):
            norms = self.input_embed.get_filter_norms()
            if norms:
                diag["n1_filter_norms"] = norms
        for i, n2 in enumerate(self.n2_layers):
            bi = n2.get_band_importance()
            if bi:
                diag[f"n2_l{i}_band_importance"] = bi
            an = n2.get_amplitude_norms()
            if an:
                diag[f"n2_l{i}_amplitude_norms"] = an
        for i, n3 in enumerate(self.n3_layers):
            if n3 is not None:
                d = n3.get_diagnostics()
                for k, v in d.items():
                    diag[f"n3_l{i}_{k}"] = v
        return diag
