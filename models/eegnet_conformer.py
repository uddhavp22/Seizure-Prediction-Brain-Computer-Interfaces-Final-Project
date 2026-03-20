"""
EEGNet-Conformer: EEGNet CNN frontend + Transformer encoder + linear head.

Architecture:
    Block 1  — Temporal conv → Depthwise spatial conv → BN → ELU → AvgPool(4) → Dropout
    Block 2  — Depthwise-separable conv → BN → ELU → AvgPool(8) → Dropout
    Project  — Linear(F2, embed_dim) + learned positional embedding
    Transformer — depth × pre-norm TransformerEncoderLayer (attends over T' time tokens)
    Head     — global average pool → LayerNorm → Linear

Input:  (B, n_chans, n_times)
Output: (B, n_outputs)  raw logits

Reference:
    Song et al. (2022). EEG Conformer: Convolutional Transformer for EEG
    Signal Classification. IEEE Trans. Neural Syst. Rehabil. Eng.
"""

import torch
import torch.nn as nn


class _MaxNormConstraint:
    def __init__(self, max_norm: float):
        self.max_norm = max_norm

    def __call__(self, module, _input):
        with torch.no_grad():
            w     = module.weight
            norms = w.norm(2, dim=1, keepdim=True).clamp(min=1e-8)
            scale = norms.clamp(max=self.max_norm) / norms
            module.weight.data.mul_(scale)


def _apply_max_norm(module: nn.Module, max_norm: float) -> nn.Module:
    module.register_forward_pre_hook(_MaxNormConstraint(max_norm))
    return module


class EEGNetConformer(nn.Module):
    """
    EEGNet-Conformer for seizure prediction on MLSPred-Bench.

    Parameters
    ----------
    n_chans : int          EEG channels. Default 20.
    n_times : int          Time samples per window. Default 1280 (5s @ 256Hz).
    n_outputs : int        Output classes. Default 2.
    F1 : int               Temporal filters (Block 1). Default 8.
    D : int                Depthwise spatial multiplier. Default 2.
    F2 : int               Separable filters (Block 2). Defaults to F1*D.
    kernel_length : int    Temporal conv kernel size. Default 64 (250ms @ 256Hz).
    depthwise_kernel_length : int  Separable conv kernel. Default 16.
    pool1_kernel_size : int  Pool size after Block 1. Default 4.
    pool2_kernel_size : int  Pool size after Block 2. Default 8.
    drop_prob : float      Dropout. Default 0.25.
    conv_spatial_max_norm : float  Max-norm on spatial weights. Default 1.0.
    embed_dim : int        Transformer token dimension. Default 32.
    depth : int            Transformer layers. Default 2.
    num_heads : int        Attention heads. Default 4.
    mlp_ratio : float      FFN hidden = embed_dim * mlp_ratio. Default 4.0.
    attn_drop : float      Dropout inside transformer. Default 0.1.
    """

    def __init__(
        self,
        n_chans: int = 20,
        n_times: int = 1280,
        n_outputs: int = 2,
        F1: int = 8,
        D: int = 2,
        F2: int = None,
        kernel_length: int = 64,
        depthwise_kernel_length: int = 16,
        pool1_kernel_size: int = 4,
        pool2_kernel_size: int = 8,
        drop_prob: float = 0.25,
        conv_spatial_max_norm: float = 1.0,
        embed_dim: int = 32,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        attn_drop: float = 0.1,
    ):
        super().__init__()

        if F2 is None:
            F2 = F1 * D

        # Block 1 — temporal + depthwise spatial
        self.temporal_conv = nn.Conv2d(
            1, F1, kernel_size=(1, kernel_length),
            padding=(0, kernel_length // 2), bias=False,
        )
        self.bn1 = nn.BatchNorm2d(F1)

        spatial_conv = nn.Conv2d(
            F1, F1 * D, kernel_size=(n_chans, 1), groups=F1, bias=False,
        )
        _apply_max_norm(spatial_conv, conv_spatial_max_norm)
        self.spatial_conv = spatial_conv

        self.bn2   = nn.BatchNorm2d(F1 * D)
        self.act1  = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, pool1_kernel_size))
        self.drop1 = nn.Dropout(drop_prob)

        # Block 2 — depthwise-separable
        self.depthwise_conv = nn.Conv2d(
            F1 * D, F1 * D, kernel_size=(1, depthwise_kernel_length),
            padding=(0, depthwise_kernel_length // 2), groups=F1 * D, bias=False,
        )
        self.pointwise_conv = nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False)
        self.bn3   = nn.BatchNorm2d(F2)
        self.act2  = nn.ELU()
        self.pool2 = nn.AvgPool2d((1, pool2_kernel_size))
        self.drop2 = nn.Dropout(drop_prob)

        # T' — temporal length after both pooling stages
        t = n_times + kernel_length // 2 * 2 - kernel_length + 1
        t = t // pool1_kernel_size
        t = t + depthwise_kernel_length // 2 * 2 - depthwise_kernel_length + 1
        t = t // pool2_kernel_size
        self.T_prime = max(t, 1)

        # Token projection + positional embedding
        self.proj    = nn.Linear(F2, embed_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.T_prime, embed_dim))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=attn_drop, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm        = nn.LayerNorm(embed_dim)
        self.head        = nn.Linear(embed_dim, n_outputs)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)              # (B, 1, n_chans, n_times)

        # CNN frontend
        x = self.temporal_conv(x)           # (B, F1, n_chans, T)
        x = self.bn1(x)
        x = self.spatial_conv(x)            # (B, F1*D, 1, T)
        x = self.bn2(x)
        x = self.act1(x)
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.depthwise_conv(x)
        x = self.pointwise_conv(x)          # (B, F2, 1, T')
        x = self.bn3(x)
        x = self.act2(x)
        x = self.pool2(x)
        x = self.drop2(x)

        # CNN → token sequence
        x = x.squeeze(2).permute(0, 2, 1)  # (B, T', F2)
        x = self.proj(x) + self.pos_emb    # (B, T', embed_dim)

        # Transformer
        x = self.transformer(x)
        x = self.norm(x)
        x = x.mean(dim=1)                  # global average pool

        return self.head(x)                # (B, n_outputs)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = EEGNetConformer(n_chans=20, n_times=1280)
    x = torch.randn(4, 20, 1280)
    print(f"Output: {model(x).shape}  |  Params: {model.num_params():,}  |  T': {model.T_prime}")
