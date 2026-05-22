"""
Stage 4 — Multi-Task Output Head
PCOS Detection System: Multimodal Explainable Deep Learning Framework

Takes the 1280-dim embedding from Stage 3 and produces:
  1. Binary PCOS prediction  (focal loss)
  2. Auxiliary severity score (MSE loss on Grad-CAM pseudo-labels)

Architecture:
  Stage 3 embedding (1280)
  → Shared Bottleneck  (Linear 1280→256 + BN + ReLU + Dropout)
  → ┌─ Binary PCOS Head   → scalar logit → Sigmoid → p ∈ [0, 1]
    └─ Severity Aux Head  → scalar       → Sigmoid → s ∈ [0, 1]

Combined loss: L = L_focal + 0.3 * L_severity
"""

import sys
import warnings
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Binary Focal Loss for class-imbalanced PCOS detection.

    FL(p) = -(1 - p_t)^gamma * log(p_t)

    where p_t = p  if y=1, else (1-p).

    gamma=2.0 is the standard starting point. It down-weights easy,
    high-confidence examples so training focuses on hard ambiguous PCOS cases
    where generalisation matters most.

    alpha (optional): per-class weight scalar applied to the positive class.
    Useful when focal loss alone is not sufficient for the imbalance level
    (~40% PCOS / 60% healthy in this dataset).

    Args:
        gamma:      Focusing parameter (default 2.0).
        alpha:      Weight for the positive (PCOS) class. None = no weighting.
        reduction:  'mean' | 'sum' | 'none'
    """

    def __init__(self, gamma: float = 2.0,
                 alpha: Optional[float] = None,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  Raw (pre-sigmoid) scalar predictions, shape (B,)
            targets: Binary float labels, shape (B,)  — 1.0=PCOS, 0.0=healthy
        Returns:
            Scalar loss value.
        """
        # Numerically stable sigmoid cross-entropy
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )                                                # (B,)

        # p_t = probability assigned to the correct class
        p   = torch.sigmoid(logits)
        p_t = targets * p + (1.0 - targets) * (1.0 - p) # (B,)

        # Focal weight
        focal_weight = (1.0 - p_t) ** self.gamma        # (B,)

        # Optional alpha weighting for positive class
        if self.alpha is not None:
            alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * bce                        # (B,)

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


# ---------------------------------------------------------------------------
# Shared Bottleneck
# ---------------------------------------------------------------------------

class SharedBottleneck(nn.Module):
    """
    Linear projection from backbone embedding to shared 256-dim representation.

    1280 → Linear(256) → BatchNorm1d → ReLU → Dropout

    Three purposes (per design doc):
      1. Dimensionality reduction — compresses 1280-dim embedding.
      2. BatchNorm — stabilises joint fine-tuning when gradients flow from
         two loss functions simultaneously.
      3. Dropout — regularisation during training; doubles as MC Dropout
         uncertainty mechanism (Stage 5) when active at inference.

    The dropout layer here is separate from Stage 3's embedding dropout so
    both can be independently controlled.
    """

    def __init__(self, in_features: int = 1280,
                 bottleneck_dim: int = 256,
                 dropout_rate: float = 0.4):
        super().__init__()
        self.fc   = nn.Linear(in_features, bottleneck_dim, bias=False)
        self.bn   = nn.BatchNorm1d(bottleneck_dim)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.relu(self.bn(self.fc(x))))


# ---------------------------------------------------------------------------
# Binary PCOS Head
# ---------------------------------------------------------------------------

class PCOSHead(nn.Module):
    """
    Binary classification head.

    256 → Linear(1) → (Sigmoid applied outside, on logit)

    Returns raw logit for loss computation (numerically more stable).
    Sigmoid is applied explicitly when a probability is needed for inference.
    """

    def __init__(self, bottleneck_dim: int = 256):
        super().__init__()
        self.fc = nn.Linear(bottleneck_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(1)   # (B,) — raw logit


# ---------------------------------------------------------------------------
# Severity Auxiliary Head
# ---------------------------------------------------------------------------

class SeverityHead(nn.Module):
    """
    Auxiliary severity regression head.

    256 → Linear(1) → Sigmoid → score ∈ [0, 1]

    Pseudo-labels in v1 are derived from the fractional area of Grad-CAM
    activation above threshold — a proxy for diffuse follicle clustering.
    The pseudo-label generation is handled externally (Stage 6 pipeline);
    this head simply regresses toward the provided [0,1] targets.

    Severity is an auxiliary task: its loss weight (0.3) ensures it
    regularises the shared bottleneck without overriding PCOS classification.

    Note: severity output is flagged as v1 pseudo-label in the clinical
    report — not clinically validated until v2 with radiologist annotations.
    """

    def __init__(self, bottleneck_dim: int = 256):
        super().__init__()
        self.fc = nn.Linear(bottleneck_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(x)).squeeze(1)   # (B,) ∈ [0, 1]


# ---------------------------------------------------------------------------
# Stage 4 — Full Multi-Task Head
# ---------------------------------------------------------------------------

class Stage4MultiTaskHead(nn.Module):
    """
    Stage 4 — Multi-Task Output Head

    Takes the 1280-dim embedding from Stage 3 and produces:
      - pcos_logit:    raw scalar (B,)  — pass through Sigmoid for probability
      - severity_score: scalar   (B,)  ∈ [0, 1]

    Combined training loss:
        L = L_focal + severity_loss_weight * L_severity

    Default severity_loss_weight = 0.3.
    Reduce to 0.1 if severity loss dominates and binary val loss plateaus.

    Args:
        embedding_dim:          Output dim from Stage 3 (default 1280).
        bottleneck_dim:         Shared projection dim (default 256).
        dropout_rate:           Bottleneck dropout probability (default 0.4).
        focal_gamma:            Focal loss gamma (default 2.0).
        focal_alpha:            Focal loss alpha for positive class weighting.
                                Suggested: 0.6 for 40/60 PCOS/healthy imbalance.
        severity_loss_weight:   λ in L = L_focal + λ * L_severity (default 0.3).
    """

    def __init__(
        self,
        embedding_dim: int         = 1280,
        bottleneck_dim: int        = 256,
        dropout_rate: float        = 0.4,
        focal_gamma: float         = 2.0,
        focal_alpha: Optional[float] = 0.6,
        severity_loss_weight: float = 0.3,
    ):
        super().__init__()

        self.severity_loss_weight = severity_loss_weight

        self.bottleneck    = SharedBottleneck(embedding_dim, bottleneck_dim, dropout_rate)
        self.pcos_head     = PCOSHead(bottleneck_dim)
        self.severity_head = SeverityHead(bottleneck_dim)

        self.focal_loss    = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        self.severity_loss = nn.MSELoss()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, embedding: torch.Tensor) -> dict:
        """
        Args:
            embedding: Tensor (B, 1280) from Stage 3.

        Returns dict:
            'pcos_logit':     Tensor (B,) — raw logit, use sigmoid for probability
            'pcos_prob':      Tensor (B,) — sigmoid(logit), inference probability
            'severity_score': Tensor (B,) — continuous [0,1] severity estimate
            'bottleneck':     Tensor (B, 256) — shared representation
                              (exposed for future multimodal fusion, Stage 11.2)
        """
        shared        = self.bottleneck(embedding)          # (B, 256)
        pcos_logit    = self.pcos_head(shared)              # (B,)
        severity_score = self.severity_head(shared)         # (B,)

        return {
            "pcos_logit":     pcos_logit,
            "pcos_prob":      torch.sigmoid(pcos_logit),
            "severity_score": severity_score,
            "bottleneck":     shared,
        }

    # ------------------------------------------------------------------
    # Combined loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        outputs: dict,
        pcos_labels: torch.Tensor,
        severity_labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute L = L_focal + severity_loss_weight * L_severity.

        Args:
            outputs:          Dict returned by forward().
            pcos_labels:      Float tensor (B,), 1.0=PCOS, 0.0=healthy.
            severity_labels:  Float tensor (B,) ∈ [0,1].
                              If None, severity loss is skipped (Phase 1 & 2).

        Returns dict:
            'total':    Combined loss scalar (the value to call .backward() on).
            'focal':    Focal loss scalar (logged separately).
            'severity': Severity MSE scalar (0.0 if labels not provided).
        """
        l_focal = self.focal_loss(outputs["pcos_logit"],
                                  pcos_labels.float())

        if severity_labels is not None:
            l_sev = self.severity_loss(outputs["severity_score"],
                                       severity_labels.float())
            total = l_focal + self.severity_loss_weight * l_sev
        else:
            l_sev = torch.tensor(0.0, device=l_focal.device)
            total = l_focal

        return {"total": total, "focal": l_focal, "severity": l_sev}

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def predict(self, embedding: torch.Tensor,
                threshold: float = 0.5) -> dict:
        """
        Hard prediction at a given decision threshold.

        The threshold should be tuned on the validation set to achieve
        ≥0.90 sensitivity before touching the test set (per evaluation protocol).

        Args:
            embedding: Tensor (B, 1280).
            threshold: Classification threshold (default 0.5).

        Returns dict with 'pcos_prob', 'severity_score', 'prediction' (bool tensor).
        """
        self.eval()
        with torch.no_grad():
            out = self.forward(embedding)
        out["prediction"] = out["pcos_prob"] >= threshold
        return out


# ---------------------------------------------------------------------------
# Staged Training Protocol
# ---------------------------------------------------------------------------

class StagedTrainer:
    """
    Implements the three-phase training protocol from the design document.

    Phase 1  — Backbone frozen. Train binary PCOS head only.
               Adam lr=1e-3. 10–15 epochs. Severity head not used.

    Phase 2  — Unfreeze backbone. Continue binary head training.
               Backbone lr=1e-4 (10× lower than head lr=1e-3).
               5 epochs. Prevents catastrophic forgetting.

    Phase 3  — Add severity head. Joint fine-tuning with combined loss.
               Head lr=5e-4, backbone lr=1e-4. 10 epochs.

    Usage:
        trainer = StagedTrainer(stage3_model, stage4_head, train_loader, val_loader)
        trainer.run_phase1(epochs=12)
        trainer.run_phase2(epochs=5)
        trainer.run_phase3(epochs=10)

    Note: Stage 3 model must be passed so its freeze/unfreeze helpers can
    be called and backbone learning rate set correctly in Phase 2.
    """

    def __init__(self, stage3, stage4: Stage4MultiTaskHead,
                 train_loader, val_loader,
                 device: Optional[torch.device] = None):
        self.stage3 = stage3
        self.stage4 = stage4
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.stage3.to(self.device)
        self.stage4.to(self.device)

    # ------------------------------------------------------------------
    # Phase 1: binary head only, backbone frozen
    # ------------------------------------------------------------------

    def run_phase1(self, epochs: int = 12, lr: float = 1e-3) -> list:
        """
        Phase 1 — Backbone frozen, train binary PCOS head only.

        Only Stage 4 parameters are optimised (bottleneck + pcos_head).
        Severity head parameters exist but receive no gradient signal.
        """
        print(f"\n{'='*60}")
        print(f"Phase 1 — Backbone frozen | {epochs} epochs | lr={lr}")
        print(f"{'='*60}")

        self.stage3.freeze_backbone()

        # Optimise only stage4 parameters
        optimizer = Adam(self.stage4.parameters(), lr=lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

        history = []
        for epoch in range(1, epochs + 1):
            metrics = self._train_epoch(optimizer, use_severity=False)
            val_m   = self._val_epoch()
            scheduler.step()

            log = {**metrics, **{f"val_{k}": v for k, v in val_m.items()},
                   "phase": 1, "epoch": epoch}
            history.append(log)
            self._print_epoch(epoch, epochs, log)

        return history

    # ------------------------------------------------------------------
    # Phase 2: unfreeze backbone, continue binary head
    # ------------------------------------------------------------------

    def run_phase2(self, epochs: int = 5,
                   head_lr: float = 1e-3,
                   backbone_lr: float = 1e-4) -> list:
        """
        Phase 2 — Unfreeze backbone. Binary head training continues.

        Backbone lr is set 10× lower than head lr to prevent catastrophic
        forgetting of ImageNet representations.
        """
        print(f"\n{'='*60}")
        print(f"Phase 2 — Backbone unfrozen | {epochs} epochs "
              f"| backbone lr={backbone_lr} | head lr={head_lr}")
        print(f"{'='*60}")

        param_groups = self.stage3.unfreeze_backbone(
            head_lr_scale=backbone_lr / head_lr
        )

        optimizer = Adam([
            {"params": param_groups["backbone"], "lr": backbone_lr},
            {"params": param_groups["head"],     "lr": backbone_lr},
            {"params": self.stage4.parameters(), "lr": head_lr},
        ])
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=head_lr * 0.1)

        history = []
        for epoch in range(1, epochs + 1):
            metrics = self._train_epoch(optimizer, use_severity=False)
            val_m   = self._val_epoch()
            scheduler.step()

            log = {**metrics, **{f"val_{k}": v for k, v in val_m.items()},
                   "phase": 2, "epoch": epoch}
            history.append(log)
            self._print_epoch(epoch, epochs, log)

        return history

    # ------------------------------------------------------------------
    # Phase 3: joint fine-tuning with severity
    # ------------------------------------------------------------------

    def run_phase3(self, epochs: int = 10,
                   head_lr: float = 5e-4,
                   backbone_lr: float = 1e-4) -> list:
        """
        Phase 3 — Add severity head. Joint fine-tuning with combined loss.

        Severity pseudo-labels must be available in the DataLoader at this
        point (generated from Grad-CAM activation maps after Phase 2).

        If binary val loss plateaus while severity loss drops, reduce
        stage4.severity_loss_weight from 0.3 → 0.1.
        """
        print(f"\n{'='*60}")
        print(f"Phase 3 — Joint fine-tuning | {epochs} epochs "
              f"| severity_weight={self.stage4.severity_loss_weight}")
        print(f"{'='*60}")

        # Backbone should already be unfrozen from Phase 2
        param_groups = self.stage3.unfreeze_backbone()

        optimizer = Adam([
            {"params": param_groups["backbone"], "lr": backbone_lr},
            {"params": param_groups["head"],     "lr": backbone_lr},
            {"params": self.stage4.parameters(), "lr": head_lr},
        ])
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=head_lr * 0.1)

        history = []
        for epoch in range(1, epochs + 1):
            metrics = self._train_epoch(optimizer, use_severity=True)
            val_m   = self._val_epoch()
            scheduler.step()

            # Guard: if severity is drowning out focal loss, warn
            if (metrics.get("severity_loss", 0) > metrics.get("focal_loss", 1) * 2
                    and self.stage4.severity_loss_weight >= 0.3):
                warnings.warn(
                    "Severity loss is dominating. "
                    "Consider reducing severity_loss_weight to 0.1.",
                    RuntimeWarning,
                )

            log = {**metrics, **{f"val_{k}": v for k, v in val_m.items()},
                   "phase": 3, "epoch": epoch}
            history.append(log)
            self._print_epoch(epoch, epochs, log)

        return history

    # ------------------------------------------------------------------
    # Internal epoch loops
    # ------------------------------------------------------------------

    def _train_epoch(self, optimizer, use_severity: bool = False) -> dict:
        self.stage3.train()
        self.stage4.train()

        total_loss = focal_sum = sev_sum = 0.0
        correct = total = 0

        for batch in self.train_loader:
            imgs   = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)
            sev_labels = batch.get("severity")
            if sev_labels is not None:
                sev_labels = sev_labels.to(self.device)

            optimizer.zero_grad()

            embedding = self.stage3(imgs)
            outputs   = self.stage4(embedding)

            loss_dict = self.stage4.compute_loss(
                outputs, labels,
                sev_labels if use_severity else None
            )

            loss_dict["total"].backward()
            optimizer.step()

            bs = imgs.size(0)
            total_loss += loss_dict["total"].item() * bs
            focal_sum  += loss_dict["focal"].item() * bs
            sev_sum    += loss_dict["severity"].item() * bs

            preds    = (outputs["pcos_prob"] >= 0.5).long()
            correct += (preds == labels.long()).sum().item()
            total   += bs

        n = total
        return {
            "loss":          total_loss / n,
            "focal_loss":    focal_sum  / n,
            "severity_loss": sev_sum    / n,
            "acc":           correct    / n,
        }

    def _val_epoch(self) -> dict:
        self.stage3.eval()
        self.stage4.eval()

        total_loss = focal_sum = 0.0
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for batch in self.val_loader:
                imgs   = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                embedding = self.stage3(imgs)
                outputs   = self.stage4(embedding)

                loss_dict = self.stage4.compute_loss(outputs, labels)
                bs = imgs.size(0)
                total_loss += loss_dict["total"].item() * bs
                focal_sum  += loss_dict["focal"].item()  * bs

                all_probs.append(outputs["pcos_prob"].cpu())
                all_labels.append(labels.cpu())

        probs  = torch.cat(all_probs)
        labels = torch.cat(all_labels)
        preds  = (probs >= 0.5).long()

        tp = ((preds == 1) & (labels == 1)).sum().float()
        fn = ((preds == 0) & (labels == 1)).sum().float()
        tn = ((preds == 0) & (labels == 0)).sum().float()
        fp = ((preds == 1) & (labels == 0)).sum().float()

        sensitivity = (tp / (tp + fn + 1e-8)).item()
        specificity = (tn / (tn + fp + 1e-8)).item()
        acc         = ((preds == labels.long()).float().mean()).item()
        n           = len(labels)

        return {
            "loss":        total_loss / n,
            "focal_loss":  focal_sum  / n,
            "acc":         acc,
            "sensitivity": sensitivity,
            "specificity": specificity,
        }

    @staticmethod
    def _print_epoch(epoch: int, total: int, log: dict) -> None:
        print(
            f"  Ep {epoch:>3}/{total} | "
            f"loss={log['loss']:.4f}  focal={log['focal_loss']:.4f}  "
            f"sev={log.get('severity_loss', 0.0):.4f} | "
            f"acc={log['acc']:.3f} | "
            f"val_loss={log['val_loss']:.4f}  "
            f"sens={log['val_sensitivity']:.3f}  "
            f"spec={log['val_specificity']:.3f}"
        )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Import Stage 3 from same directory
    sys.path.insert(0, str(Path(__file__).parent))
    from stage3_feature_extraction import Stage3FeatureExtractor

    print("=" * 60)
    print("Stage 4 — Multi-Task Head  |  Smoke Test")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    BATCH = 8

    # ------------------------------------------------------------------
    # 1. Forward pass
    # ------------------------------------------------------------------
    print("1. Forward pass")
    stage3 = Stage3FeatureExtractor(freeze_backbone=True).to(device)
    stage3.eval()

    stage4 = Stage4MultiTaskHead(
        embedding_dim=1280,
        bottleneck_dim=256,
        dropout_rate=0.4,
        focal_gamma=2.0,
        focal_alpha=0.6,
        severity_loss_weight=0.3,
    ).to(device)

    dummy_imgs = torch.randn(BATCH, 3, 224, 224, device=device)
    with torch.no_grad():
        embedding = stage3(dummy_imgs)
        outputs   = stage4(embedding)

    print(f"   embedding shape    : {list(embedding.shape)}")
    print(f"   pcos_logit         : {list(outputs['pcos_logit'].shape)}")
    print(f"   pcos_prob          : {list(outputs['pcos_prob'].shape)}  "
          f"range [{outputs['pcos_prob'].min():.3f}, "
          f"{outputs['pcos_prob'].max():.3f}]")
    print(f"   severity_score     : {list(outputs['severity_score'].shape)}  "
          f"range [{outputs['severity_score'].min():.3f}, "
          f"{outputs['severity_score'].max():.3f}]")
    print(f"   bottleneck         : {list(outputs['bottleneck'].shape)}")

    assert outputs["pcos_logit"].shape    == (BATCH,)
    assert outputs["pcos_prob"].shape     == (BATCH,)
    assert outputs["severity_score"].shape == (BATCH,)
    assert outputs["bottleneck"].shape    == (BATCH, 256)
    assert outputs["pcos_prob"].min() >= 0.0
    assert outputs["pcos_prob"].max() <= 1.0
    assert outputs["severity_score"].min() >= 0.0
    assert outputs["severity_score"].max() <= 1.0

    # ------------------------------------------------------------------
    # 2. Loss computation — without severity labels (Phase 1 / 2)
    # ------------------------------------------------------------------
    print("\n2. Loss — binary only (Phase 1 / 2)")
    labels_bin = torch.randint(0, 2, (BATCH,), device=device).float()
    stage4.train()
    emb = stage3(dummy_imgs)
    out = stage4(emb)
    loss_dict = stage4.compute_loss(out, labels_bin, severity_labels=None)

    print(f"   focal loss   : {loss_dict['focal'].item():.4f}")
    print(f"   severity loss: {loss_dict['severity'].item():.4f}  (expected 0.0)")
    print(f"   total loss   : {loss_dict['total'].item():.4f}")
    assert loss_dict["severity"].item() == 0.0
    assert abs(loss_dict["total"].item() - loss_dict["focal"].item()) < 1e-6

    # ------------------------------------------------------------------
    # 3. Loss computation — with severity labels (Phase 3)
    # ------------------------------------------------------------------
    print("\n3. Loss — joint with severity (Phase 3)")
    sev_labels = torch.rand(BATCH, device=device)  # pseudo-labels ∈ [0,1]
    out = stage4(emb)
    loss_dict2 = stage4.compute_loss(out, labels_bin, severity_labels=sev_labels)

    print(f"   focal loss   : {loss_dict2['focal'].item():.4f}")
    print(f"   severity loss: {loss_dict2['severity'].item():.4f}")
    print(f"   total loss   : {loss_dict2['total'].item():.4f}")
    expected = (loss_dict2['focal'] + 0.3 * loss_dict2['severity']).item()
    assert abs(loss_dict2["total"].item() - expected) < 1e-5, \
        f"Combined loss mismatch: {loss_dict2['total'].item()} != {expected}"

    # ------------------------------------------------------------------
    # 4. Backward pass — gradient flow check
    # ------------------------------------------------------------------
    print("\n4. Gradient flow")
    stage4.train()
    emb = stage3(dummy_imgs)   # stage3 frozen → no grad through backbone
    out = stage4(emb)
    ld  = stage4.compute_loss(out, labels_bin, sev_labels)
    ld["total"].backward()

    for name, param in stage4.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
    print("   All Stage 4 parameters received gradients ✓")

    # ------------------------------------------------------------------
    # 5. Focal loss — down-weighting of easy examples
    # ------------------------------------------------------------------
    print("\n5. Focal loss — easy vs hard example weighting")
    fl = FocalLoss(gamma=2.0, alpha=None, reduction="none")
    # Easy: high-confidence correct prediction
    easy_logit = torch.tensor([5.0])    # p ≈ 0.99
    easy_label = torch.tensor([1.0])
    # Hard: low-confidence correct prediction
    hard_logit = torch.tensor([0.1])    # p ≈ 0.52
    hard_label = torch.tensor([1.0])

    easy_loss = fl(easy_logit, easy_label)
    hard_loss = fl(hard_logit, hard_label)
    print(f"   Easy example (p≈0.99) focal loss : {easy_loss.item():.6f}")
    print(f"   Hard example (p≈0.52) focal loss : {hard_loss.item():.6f}")
    assert hard_loss.item() > easy_loss.item(), \
        "Focal loss should penalise hard examples more"
    print("   Hard examples penalised more heavily than easy ✓")

    # ------------------------------------------------------------------
    # 6. Severity loss weight dominance guard
    # ------------------------------------------------------------------
    print("\n6. Severity loss weight — 0.3 default scaling")
    sev_w = stage4.severity_loss_weight
    assert sev_w == 0.3, f"Expected 0.3, got {sev_w}"
    scaled_sev = sev_w * loss_dict2['severity'].item()
    print(f"   severity_loss_weight : {sev_w}")
    print(f"   scaled severity term : {scaled_sev:.4f}")
    print(f"   focal term           : {loss_dict2['focal'].item():.4f}")

    # ------------------------------------------------------------------
    # 7. Predict helper
    # ------------------------------------------------------------------
    print("\n7. Predict (threshold=0.5)")
    stage4.eval()
    with torch.no_grad():
        emb2 = stage3(dummy_imgs)
    pred_out = stage4.predict(emb2, threshold=0.5)
    print(f"   predictions   : {pred_out['prediction'].tolist()}")
    print(f"   pcos probs    : {[f'{p:.3f}' for p in pred_out['pcos_prob'].tolist()]}")

    # ------------------------------------------------------------------
    # 8. Bottleneck exposed for multimodal fusion
    # ------------------------------------------------------------------
    print("\n8. Bottleneck shape for multimodal fusion (Stage 11.2)")
    assert pred_out["bottleneck"].shape == (BATCH, 256)
    print(f"   bottleneck : {list(pred_out['bottleneck'].shape)} ✓")

    # ------------------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------------------
    total_s4     = sum(p.numel() for p in stage4.parameters())
    trainable_s4 = sum(p.numel() for p in stage4.parameters() if p.requires_grad)
    print(f"\nStage 4 parameter count:")
    print(f"  Total    : {total_s4:,}")
    print(f"  Trainable: {trainable_s4:,}")

    print("\n✓ All checks passed — Stage 4 ready.")
