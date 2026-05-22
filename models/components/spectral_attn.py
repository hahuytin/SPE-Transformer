import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class VanillaCrossVariateAttention(nn.Module):
    """Fair control for N3: vanilla cross-variate attention without spectral bias."""

    def __init__(self, d_model, n_heads=4, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, H):
        B, C, L, D = H.shape

        if C == 1:
            return H

        h_var = H.mean(dim=2)

        Q = self.q_proj(h_var).view(B, C, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        K = self.k_proj(h_var).view(B, C, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        V = self.v_proj(h_var).view(B, C, self.n_heads, self.d_head).permute(0, 2, 1, 3)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, V)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, C, D)
        out = self.o_proj(out)

        return H + out.unsqueeze(2)

    def get_diagnostics(self):
        return {}


class PhaseAwareCrossVariateAttention(nn.Module):
    """N3: Cross-variate attention + spectral coherence bias via sub-band analysis.

    Uses top-k frequencies, sub-band cross-spectral density, and a single Linear
    projection per sub-band. No warmup, no epoch-dependent behavior.
    Skipped entirely when C=1 (S mode).
    """

    def __init__(self, d_model, n_heads=4, dropout=0.2,
                 top_k_freqs=32, n_sub_bands=4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.top_k_freqs = top_k_freqs
        self.n_sub_bands = n_sub_bands

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

        self.band_projections = nn.ModuleList([
            nn.Linear(3, n_heads) for _ in range(n_sub_bands)
        ])
        self.band_weights = nn.Parameter(torch.zeros(n_sub_bands))

        # alpha_raw init 0.0 -> sigmoid(0)*2 = 1.0
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))
        # gate_raw init 0.0 -> sigmoid(0) = 0.5, clamped [0.05, 0.85]
        self.gate_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, H):
        # H: (B, C, L, D)
        B, C, L, D = H.shape

        if C == 1:
            return H

        # --- Step 1: Temporal pooling + multi-head attention ---
        h_var = H.mean(dim=2)  # (B, C, D)

        Q = self.q_proj(h_var).view(B, C, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        K = self.k_proj(h_var).view(B, C, self.n_heads, self.d_head).permute(0, 2, 1, 3)
        V = self.v_proj(h_var).view(B, C, self.n_heads, self.d_head).permute(0, 2, 1, 3)

        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)

        # --- Step 2: Sub-band spectral coherence bias ---
        with torch.amp.autocast("cuda", enabled=False):
            x_signal = H.mean(dim=-1).float()  # (B, C, L)
            X = torch.fft.rfft(x_signal, dim=-1)  # (B, C, F)
            F_bins = X.shape[-1]

            # Top-k frequencies by average energy
            energy = X.abs().pow(2).mean(dim=(0, 1))  # (F,)
            k = min(self.top_k_freqs, F_bins)
            _, top_idx = energy.topk(k, dim=0)  # (k,)
            top_idx, _ = top_idx.sort()
            X_top = X[:, :, top_idx]  # (B, C, k)

            # Split into sub-bands
            band_size = max(1, k // self.n_sub_bands)
            band_w = F.softmax(self.band_weights.float(), dim=0)

            bias_accum = torch.zeros(B, self.n_heads, C, C,
                                     device=H.device, dtype=torch.float32)

            for sb in range(self.n_sub_bands):
                start = sb * band_size
                end = min(start + band_size, k)
                if start >= k:
                    break

                X_band = X_top[:, :, start:end]  # (B, C, band_len)
                # Cross-spectral density
                # (B, C, 1, band_len) * (B, 1, C, band_len).conj()
                csd = X_band.unsqueeze(2) * X_band.unsqueeze(1).conj()  # (B, C, C, band_len)

                coherence = csd.abs().mean(dim=-1)  # (B, C, C)
                phase_diff = csd.mean(dim=-1).angle()  # (B, C, C)

                features = torch.stack([
                    coherence,
                    torch.cos(phase_diff),
                    torch.sin(phase_diff),
                ], dim=-1)  # (B, C, C, 3)

                # Project: (B, C, C, 3) -> (B, C, C, n_heads)
                proj = self.band_projections[sb](features)  # (B, C, C, n_heads)
                proj = proj.permute(0, 3, 1, 2)  # (B, n_heads, C, C)

                bias_accum = bias_accum + band_w[sb] * proj

        spectral_bias = bias_accum.to(attn_logits.dtype)

        # --- Step 3: Combine ---
        alpha = torch.sigmoid(self.alpha_raw) * 2.0
        final_attn = F.softmax(attn_logits + alpha * spectral_bias, dim=-1)
        final_attn = self.attn_dropout(final_attn)

        out = torch.matmul(final_attn, V)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, C, D)
        out = self.o_proj(out)

        # --- Step 4: Gated residual ---
        gate = torch.sigmoid(self.gate_raw).clamp(0.05, 0.85)
        H_out = H + gate * out.unsqueeze(2)

        self._last_alpha = alpha.item()
        self._last_gate = gate.item()
        self._last_bias_norm = spectral_bias.detach().norm().item()

        return H_out

    def get_diagnostics(self):
        alpha = (torch.sigmoid(self.alpha_raw) * 2.0).item()
        gate = torch.sigmoid(self.gate_raw).clamp(0.05, 0.85).item()
        return {
            "alpha": alpha,
            "gate": gate,
            "spectral_bias_norm": getattr(self, "_last_bias_norm", 0.0),
        }
