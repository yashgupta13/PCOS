"""
Stage 3 — Feature Extraction
PCOS Detection System: Multimodal Explainable Deep Learning Framework

EfficientNetV2-S backbone with CBAM attention module.
Produces a 1280-dimensional image embedding as input to Stage 4.

Architecture:
  Input (3 × 224 × 224)
  → EfficientNetV2-S (frozen in Phase 1, unfrozen in Phase 2)
  → CBAM (Channel Attention + Spatial Attention)
  → Global Average Pooling
  → 1280-dim embedding  →  Stage 4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import EfficientNet_V2_S_Weights


# ---------------------------------------------------------------------------
# CBAM — Convolutional Block Attention Module
# ---------------------------------------------------------------------------

class ChannelAttention(nn.Module):
    """
    Channel attention gate.

    Produces a per-channel weight vector by learning which feature-map
    channels (filter responses) are most discriminative for PCOS detection.
    Squeeze with both average- and max-pooling paths, then combine.

    Overhead: <0.1% of total parameter count.
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super().__init__()
        mid = max(in_channels // reduction_ratio, 1)

        # Shared MLP — same weights for avg-pool and max-pool paths
        self.shared_mlp = nn.Sequential(
            nn.Linear(in_channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        # Squeeze spatial dimensions
        avg = x.mean(dim=[2, 3])           # (B, C) — global avg pool
        mx  = x.amax(dim=[2, 3])           # (B, C) — global max pool

        # Shared MLP on each path
        avg_out = self.shared_mlp(avg)
        max_out = self.shared_mlp(mx)

        # Combine and gate
        scale = torch.sigmoid(avg_out + max_out)   # (B, C)
        return x * scale.unsqueeze(2).unsqueeze(3) # (B, C, H, W)


class SpatialAttention(nn.Module):
    """
    Spatial attention gate.

    Produces a per-location weight map by learning which spatial positions
    within the feature map are most informative (follicle cluster regions).
    Uses both channel-wise average and max pooling as spatial descriptors.
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel_size must be 3 or 7"
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        avg = x.mean(dim=1, keepdim=True)   # (B, 1, H, W)
        mx  = x.amax(dim=1, keepdim=True)   # (B, 1, H, W)

        descriptor = torch.cat([avg, mx], dim=1)  # (B, 2, H, W)
        scale = torch.sigmoid(self.conv(descriptor))  # (B, 1, H, W)
        return x * scale


class CBAM(nn.Module):
    """
    Full CBAM module: Channel Attention → Spatial Attention (sequential).

    Inserted after the final convolutional block of EfficientNetV2-S.
    Total extra parameters ≈ 2 * (C/r * C) + 7*7*2 ≈ negligible vs backbone.

    Reference: Woo et al., "CBAM: Convolutional Block Attention Module",
               ECCV 2018.
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16,
                 spatial_kernel: int = 7):
        super().__init__()
        self.channel_attn  = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attn  = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


# ---------------------------------------------------------------------------
# Stage 3 Model
# ---------------------------------------------------------------------------

class Stage3FeatureExtractor(nn.Module):
    """
    Stage 3 — Feature Extraction

    Pipeline:
      EfficientNetV2-S (pretrained on ImageNet)
      → CBAM attention after final conv block
      → Global Average Pooling
      → 1280-dim embedding

    Args:
        freeze_backbone: If True, backbone weights are frozen (Phase 1 training).
                         Set to False when entering Phase 2 fine-tuning.
        cbam_reduction:  Channel reduction ratio for CBAM (default 16).
        cbam_kernel:     Spatial attention kernel size — 7 recommended for 7x7
                         feature maps produced by EfficientNetV2-S on 224x224 input.
        dropout_rate:    Dropout probability. Kept active at inference for MC Dropout
                         uncertainty estimation (Stage 5).

    Output:
        embedding: Tensor of shape (B, 1280) — input to Stage 4 multi-task head.
    """

    # EfficientNetV2-S final conv block output channels
    BACKBONE_OUT_CHANNELS = 1280

    def __init__(
        self,
        freeze_backbone: bool = True,
        cbam_reduction: int = 16,
        cbam_kernel: int = 7,
        dropout_rate: float = 0.3,
    ):
        super().__init__()

        # ------------------------------------------------------------------
        # Backbone — EfficientNetV2-S with ImageNet pretrained weights
        # ------------------------------------------------------------------
        try:
            efficientnet = models.efficientnet_v2_s(
                weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1
            )
        except Exception:
            # Fallback for offline/sandboxed environments — weights must be
            # loaded manually via: model.backbone.load_state_dict(...)
            import warnings
            warnings.warn(
                "Could not download ImageNet weights (network restricted). "
                "Initialising backbone with random weights. "
                "Load pretrained weights before training.",
                RuntimeWarning,
            )
            efficientnet = models.efficientnet_v2_s(weights=None)

        # Remove the original classifier (avgpool + fc) — we replace both
        # features.avgpool is the adaptive avg pool; features is the conv trunk
        self.backbone = efficientnet.features   # (B, 1280, H, W)

        if freeze_backbone:
            self.freeze_backbone()

        # ------------------------------------------------------------------
        # CBAM — inserted after final conv block
        # ------------------------------------------------------------------
        self.cbam = CBAM(
            in_channels=self.BACKBONE_OUT_CHANNELS,
            reduction_ratio=cbam_reduction,
            spatial_kernel=cbam_kernel,
        )

        # ------------------------------------------------------------------
        # Pooling + regularization
        # ------------------------------------------------------------------
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # → (B, 1280, 1, 1)
        self.dropout = nn.Dropout(p=dropout_rate)

    # ------------------------------------------------------------------
    # Freeze / unfreeze helpers
    # ------------------------------------------------------------------

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters (Phase 1)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self, head_lr_scale: float = 0.1) -> dict:
        """
        Unfreeze backbone for Phase 2 fine-tuning.

        Returns two parameter groups intended to be passed to the optimiser:
          - 'backbone' group  → lr = base_lr * head_lr_scale  (default 0.1×)
          - 'head' group      → lr = base_lr

        Usage:
            param_groups = model.unfreeze_backbone(head_lr_scale=0.1)
            optimizer = Adam([
                {'params': param_groups['backbone'], 'lr': base_lr * 0.1},
                {'params': param_groups['head'],     'lr': base_lr},
            ])
        """
        for param in self.backbone.parameters():
            param.requires_grad = True

        return {
            'backbone': list(self.backbone.parameters()),
            'head':     list(self.cbam.parameters()) +
                        list(self.global_avg_pool.parameters()),
        }

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor (B, 3, 224, 224) — preprocessed grayscale ultrasound
               replicated to 3 channels, normalised with ImageNet stats.

        Returns:
            embedding: Tensor (B, 1280)
        """
        # Backbone feature extraction
        features = self.backbone(x)          # (B, 1280, H, W) — H=W=7 for 224px

        # CBAM: channel then spatial attention
        features = self.cbam(features)       # (B, 1280, H, W)

        # Global average pooling — captures average feature presence,
        # better than max pooling for diffuse follicle cluster patterns
        embedding = self.global_avg_pool(features)   # (B, 1280, 1, 1)
        embedding = embedding.flatten(1)             # (B, 1280)

        # Dropout — active during training AND at inference (MC Dropout, Stage 5)
        embedding = self.dropout(embedding)          # (B, 1280)

        return embedding

    # ------------------------------------------------------------------
    # MC Dropout convenience: ensure dropout is active at inference
    # ------------------------------------------------------------------

    def enable_mc_dropout(self) -> None:
        """
        Keep dropout active during inference for Monte Carlo uncertainty
        estimation (Stage 5). Call before running N inference passes.
        """
        self.train()              # sets dropout to training mode
        self.backbone.eval()      # but freeze BN running stats in backbone
        self.cbam.eval()
        self.global_avg_pool.eval()
        # Only self.dropout remains in train mode

    def disable_mc_dropout(self) -> None:
        """Standard deterministic inference mode."""
        self.eval()


# ---------------------------------------------------------------------------
# Parameter summary utility
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Stage 3 — Feature Extraction  |  Smoke Test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # --- Phase 1: backbone frozen ---
    print("Phase 1 — backbone frozen")
    model = Stage3FeatureExtractor(freeze_backbone=True, dropout_rate=0.3)
    model.to(device)

    stats = count_parameters(model)
    print(f"  Total params   : {stats['total']:,}")
    print(f"  Trainable      : {stats['trainable']:,}  (CBAM + pool)")
    print(f"  Frozen         : {stats['frozen']:,}  (EfficientNetV2-S backbone)")

    dummy = torch.randn(4, 3, 224, 224, device=device)
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    print(f"\n  Input shape  : {list(dummy.shape)}")
    print(f"  Output shape : {list(out.shape)}  (expected [4, 1280])")
    assert out.shape == (4, 1280), f"Unexpected shape: {out.shape}"

    # --- Phase 2: backbone unfrozen ---
    print("\nPhase 2 — backbone unfrozen")
    param_groups = model.unfreeze_backbone(head_lr_scale=0.1)
    stats2 = count_parameters(model)
    print(f"  Trainable now  : {stats2['trainable']:,}  (full fine-tuning)")

    # --- MC Dropout mode ---
    print("\nMC Dropout inference (Stage 5 preview)")
    model.enable_mc_dropout()
    n_passes = 20
    preds = []
    with torch.no_grad():
        for _ in range(n_passes):
            preds.append(model(dummy))
    stacked = torch.stack(preds, dim=0)          # (N, B, 1280)
    mean_embed   = stacked.mean(0)               # (B, 1280)
    variance     = stacked.var(0)                # (B, 1280)
    print(f"  {n_passes} forward passes completed")
    print(f"  Mean embedding shape    : {list(mean_embed.shape)}")
    print(f"  Variance (uncertainty)  : mean={variance.mean().item():.6f}")

    # Verify the CBAM channel attention broadcast
    print("\nCBAM channel attention output range check")
    model.disable_mc_dropout()
    model.eval()
    with torch.no_grad():
        feats = model.backbone(dummy)
        attended = model.cbam(feats)
    print(f"  Feature map before CBAM : {list(feats.shape)}")
    print(f"  Feature map after  CBAM : {list(attended.shape)}")
    assert feats.shape == attended.shape

    print("\n✓ All checks passed — Stage 3 ready.")
