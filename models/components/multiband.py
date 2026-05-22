import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiBandBlock(nn.Module):
    """N2: FFT -> K-band modulation -> iFFT -> residual + FFN."""

    def __init__(self, d_model, d_ff, seq_len, n_bands=3, dropout=0.2):
        super().__init__()
        self.seq_len = seq_len
        self.n_bands = n_bands
        n_freqs = seq_len // 2 + 1

        self.norm1 = nn.LayerNorm(d_model)

        self.band_importance_logits = nn.Parameter(torch.zeros(n_bands))

        band_size = n_freqs // n_bands
        self.band_bounds = []
        self.amplitudes = nn.ParameterList()
        self.phases = nn.ParameterList()
        for i in range(n_bands):
            start = i * band_size
            end = (i + 1) * band_size if i < n_bands - 1 else n_freqs
            self.band_bounds.append((start, end))
            self.amplitudes.append(nn.Parameter(torch.ones(end - start, 1)))
            self.phases.append(nn.Parameter(torch.zeros(end - start, 1)))

        self.dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h):
        # h: (B, L, D)
        residual = h
        h_norm = self.norm1(h)

        with torch.amp.autocast("cuda", enabled=False):
            X = torch.fft.rfft(h_norm.float(), dim=1)

            band_imp = F.softmax(self.band_importance_logits.float(), dim=0)

            X_filtered = torch.zeros_like(X)
            for i, (start, end) in enumerate(self.band_bounds):
                amp = self.amplitudes[i].float().abs().clamp(min=1e-6)
                phase = self.phases[i].float()
                W = amp * torch.exp(1j * phase)
                X_filtered[:, start:end, :] = band_imp[i] * X[:, start:end, :] * W.unsqueeze(0)

            h_filtered = torch.fft.irfft(X_filtered, n=self.seq_len, dim=1)

        h_filtered = h_filtered.to(residual.dtype)
        h_out = residual + self.dropout(h_filtered)
        h_out = h_out + self.ffn(self.norm2(h_out))
        return h_out

    def get_band_importance(self):
        return F.softmax(self.band_importance_logits, dim=0).detach().cpu().tolist()

    def get_amplitude_norms(self):
        return [amp.data.norm(2).item() for amp in self.amplitudes]


class SimpleFFNBlock(nn.Module):
    """Legacy ablation replacement for N2."""

    def __init__(self, d_model, d_ff, dropout=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h):
        return h + self.ffn(self.norm(h))

    def get_band_importance(self):
        return []

    def get_amplitude_norms(self):
        return []


class TemporalSelfAttentionBlock(nn.Module):
    """Fair control for N2: temporal self-attention + FFN."""

    def __init__(self, d_model, n_heads=4, d_ff=128, dropout=0.2):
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

    def get_band_importance(self):
        return []

    def get_amplitude_norms(self):
        return []
