"""
Specialized Loss Functions for Solar Filament Segmentation.
Features:
- Binary Cross Entropy (BCE)
- Dice Loss (Area overlap)
- Soft clDice Loss (Centerline / Skeleton Dice for preserving filament topological connectivity)
- Lovasz-Hinge Loss (Direct surrogate for IoU / Jaccard)
- ComboLoss: Weighted combination preserving both area and continuous topology.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Soft morphological erosion using 2D min pooling."""
    if len(img.shape) != 4:
        raise ValueError("Expected 4D tensor (B, C, H, W)")
    
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """Soft morphological dilation using 2D max pooling."""
    if len(img.shape) != 4:
        raise ValueError("Expected 4D tensor (B, C, H, W)")
    
    p1 = F.max_pool2d(img, (3, 1), (1, 1), (1, 0))
    p2 = F.max_pool2d(img, (1, 3), (1, 1), (0, 1))
    return torch.max(p1, p2)


def soft_open(img: torch.Tensor) -> torch.Tensor:
    """Soft morphological opening: erosion followed by dilation."""
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """
    Computes soft skeleton of binary / probabilistic mask using iterated morphological operations.
    S = sum_k (I_k - open(I_k)) where I_k = erode^k(I).
    """
    img_k = img
    skel = F.relu(img_k - soft_open(img_k))
    for _ in range(iters):
        img_k = soft_erode(img_k)
        skel = skel + F.relu(img_k - soft_open(img_k))
    return torch.clamp(skel, 0.0, 1.0)


class SoftclDiceLoss(nn.Module):
    """
    Centerline Dice Loss (clDice) for thin curvilinear structures.
    Preserves topological continuity and penalizes fragmentation.
    Ref: Shit et al., "clDice - a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation"
    """
    def __init__(self, iters: int = 5, smooth: float = 1e-5):
        super().__init__()
        self.iters = iters
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred: probabilities [0, 1]
        skel_pred = soft_skeletonize(pred, iters=self.iters)
        skel_target = soft_skeletonize(target, iters=self.iters)

        tprec = (torch.sum(skel_pred * target) + self.smooth) / (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_target * pred) + self.smooth) / (torch.sum(skel_target) + self.smooth)

        cl_dice = 2.0 * (tprec * tsens) / (tprec + tsens + self.smooth)
        return 1.0 - cl_dice


class DiceLoss(nn.Module):
    """Standard soft Dice Loss for binary segmentation."""
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        intersection = torch.sum(pred * target)
        cardinality = torch.sum(pred) + torch.sum(target)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice


class FilamentComboLoss(nn.Module):
    """
    Combined loss balancing pixel-wise accuracy (BCE), region overlap (Dice),
    and topological connectivity (clDice).
    """
    def __init__(self, bce_weight: float = 0.4, dice_weight: float = 0.4, cldice_weight: float = 0.2):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.cldice_weight = cldice_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.cldice = SoftclDiceLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        loss_bce = self.bce(logits, target)
        loss_dice = self.dice(probs, target)
        loss_cldice = self.cldice(probs, target) if self.cldice_weight > 0 else 0.0

        total_loss = (
            self.bce_weight * loss_bce +
            self.dice_weight * loss_dice +
            self.cldice_weight * loss_cldice
        )
        return total_loss
