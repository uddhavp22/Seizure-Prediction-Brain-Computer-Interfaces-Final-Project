"""
EEGNet: A Compact Convolutional Neural Network for EEG-Based Brain-Computer Interfaces.

Reference:
    Lawhern et al. (2018). EEGNet: a compact convolutional neural network for
    EEG-based brain-computer interfaces. Journal of Neural Engineering, 15(5), 056013.
    https://doi.org/10.1088/1741-2552/aace8c

Architecture (matching braindecode.models.EEGNet):
    Block 1 — Temporal + Depthwise Spatial:
        Conv2D(1, kernel_length)         → F1 temporal filters
        BatchNorm
        DepthwiseConv2D(n_chans, 1)      → F1*D spatial filters  [groups=F1]
        BatchNorm → Activation → AvgPool → Dropout

    Block 2 — Depthwise-Separable:
        DepthwiseConv2D(1, dw_kernel)    → per-filter temporal  [groups=F1*D]
        PointwiseConv2D(1, 1)            → F2 feature maps
        BatchNorm → Activation → AvgPool → Dropout

    Classifier:
        Conv2D(1, final_conv_length) or Linear → n_outputs
"""

import torch
import torch.nn as nn


class _MaxNormConstraint:
    """Forward pre-hook that clips weight norms to <= max_norm."""

    def __init__(self, max_norm: float, dim: int = 0):
        self.max_norm = max_norm
        self.dim = dim

    def __call__(self, module, _input):
        with torch.no_grad():
            w = module.weight
            norms = w.norm(2, dim=self.dim, keepdim=True).clamp(min=1e-8)
            scale = (norms.clamp(max=self.max_norm) / norms)
            module.weight.data.mul_(scale)


def _apply_max_norm(module: nn.Module, max_norm: float, dim: int = 0):
    module.register_forward_pre_hook(_MaxNormConstraint(max_norm, dim))
    return module


class EEGNet(nn.Module):
    """
    EEGNet for seizure prediction on MLSPred-Bench.

    Parameters
    ----------
    n_chans : int
        Number of EEG channels.  Default 20 (TCP-AR montage).
    n_outputs : int
        Number of output classes.  Default 2 (interictal / preictal).
    n_times : int
        Number of time samples per window.  Default 1280 (5 s × 256 Hz).
    F1 : int
        Number of temporal filters.  Default 8.
    D : int
        Depthwise spatial multiplier.  Default 2.
    F2 : int or None
        Pointwise filter count.  Defaults to F1 * D.
    kernel_length : int
        Temporal kernel size (Block 1).  Default 64.
    depthwise_kernel_length : int
        Temporal kernel size (Block 2 depthwise).  Default 16.
    pool1_kernel_size : int
        Pooling size after Block 1.  Default 4.
    pool2_kernel_size : int
        Pooling size after Block 2.  Default 8.
    drop_prob : float
        Dropout probability.  Default 0.25.
    pool_mode : {"mean", "max"}
        Pooling type.  Default "mean".
    conv_spatial_max_norm : float
        Max-norm on spatial (depthwise) weights.  Default 1.0.
    activation : nn.Module class
        Activation function.  Default nn.ELU.
    batch_norm_momentum : float
        BatchNorm momentum.  Default 0.01.
    batch_norm_eps : float
        BatchNorm epsilon.  Default 1e-3.
    final_conv_length : int or "auto"
        Final classifier conv length.  "auto" infers from n_times.
    final_layer_with_constraint : bool
        Use a max-norm-constrained Linear head instead of Conv.  Default False.
    norm_rate : float
        Max-norm for the constrained linear head.  Default 0.25.
    """

    def __init__(
        self,
        n_chans: int = 20,
        n_outputs: int = 2,
        n_times: int = 1280,
        F1: int = 8,
        D: int = 2,
        F2=None,
        kernel_length: int = 64,
        depthwise_kernel_length: int = 16,
        pool1_kernel_size: int = 4,
        pool2_kernel_size: int = 8,
        drop_prob: float = 0.25,
        pool_mode: str = "mean",
        conv_spatial_max_norm: float = 1.0,
        activation=nn.ELU,
        batch_norm_momentum: float = 0.01,
        batch_norm_eps: float = 1e-3,
        batch_norm_affine: bool = True,
        final_conv_length="auto",
        final_layer_with_constraint: bool = False,
        norm_rate: float = 0.25,
    ):
        super().__init__()

        if F2 is None:
            F2 = F1 * D

        pool_cls = nn.AvgPool2d if pool_mode == "mean" else nn.MaxPool2d
        bn_kw = dict(momentum=batch_norm_momentum, eps=batch_norm_eps, affine=batch_norm_affine)

        # ------------------------------------------------------------------
        # Block 1: Temporal conv → Depthwise spatial conv
        # ------------------------------------------------------------------
        # Input: (B, 1, n_chans, n_times)
        self.temporal_conv = nn.Conv2d(
            1, F1,
            kernel_size=(1, kernel_length),
            padding=(0, kernel_length // 2),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(F1, **bn_kw)

        spatial_conv = nn.Conv2d(
            F1, F1 * D,
            kernel_size=(n_chans, 1),
            groups=F1,
            bias=False,
        )
        _apply_max_norm(spatial_conv, conv_spatial_max_norm, dim=1)
        self.spatial_conv = spatial_conv

        self.bn2 = nn.BatchNorm2d(F1 * D, **bn_kw)
        self.act1 = activation()
        self.pool1 = pool_cls((1, pool1_kernel_size))
        self.drop1 = nn.Dropout(drop_prob)

        # ------------------------------------------------------------------
        # Block 2: Depthwise-separable temporal conv
        # ------------------------------------------------------------------
        self.depthwise_conv = nn.Conv2d(
            F1 * D, F1 * D,
            kernel_size=(1, depthwise_kernel_length),
            padding=(0, depthwise_kernel_length // 2),
            groups=F1 * D,
            bias=False,
        )
        self.pointwise_conv = nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2, **bn_kw)
        self.act2 = activation()
        self.pool2 = pool_cls((1, pool2_kernel_size))
        self.drop2 = nn.Dropout(drop_prob)

        # ------------------------------------------------------------------
        # Classifier
        # ------------------------------------------------------------------
        if final_conv_length == "auto":
            # Compute temporal dimension after both pooling stages
            t = n_times + kernel_length // 2 * 2 - kernel_length + 1
            t = t // pool1_kernel_size
            t = t + depthwise_kernel_length // 2 * 2 - depthwise_kernel_length + 1
            t = t // pool2_kernel_size
            final_conv_length = max(t, 1)

        self.final_conv_length = final_conv_length
        self.final_layer_with_constraint = final_layer_with_constraint

        if final_layer_with_constraint:
            clf = nn.Linear(F2 * final_conv_length, n_outputs, bias=True)
            _apply_max_norm(clf, norm_rate, dim=1)
            self.classifier = clf
        else:
            self.classifier = nn.Conv2d(F2, n_outputs, kernel_size=(1, final_conv_length), bias=True)

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  (B, n_chans, n_times)  or  (B, 1, n_chans, n_times)

        Returns
        -------
        Tensor  (B, n_outputs)  — raw logits
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)                  # → (B, 1, n_chans, n_times)

        # Block 1
        x = self.temporal_conv(x)               # (B, F1, n_chans, T)
        x = self.bn1(x)
        x = self.spatial_conv(x)                # (B, F1*D, 1, T)
        x = self.bn2(x)
        x = self.act1(x)
        x = self.pool1(x)                       # (B, F1*D, 1, T/pool1)
        x = self.drop1(x)

        # Block 2
        x = self.depthwise_conv(x)
        x = self.pointwise_conv(x)              # (B, F2, 1, T')
        x = self.bn3(x)
        x = self.act2(x)
        x = self.pool2(x)                       # (B, F2, 1, T'/pool2)
        x = self.drop2(x)

        # Classifier
        if self.final_layer_with_constraint:
            x = self.classifier(x.flatten(1))   # (B, n_outputs)
        else:
            x = self.classifier(x)              # (B, n_outputs, 1, 1)
            x = x.flatten(1)                    # (B, n_outputs)

        return x

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = EEGNet(n_chans=20, n_outputs=2, n_times=1280)
    x = torch.randn(4, 20, 1280)
    print(f"Input : {x.shape}")
    print(f"Output: {model(x).shape}")
    print(f"Params: {model.num_params():,}")
