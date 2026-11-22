"""
Unit test for model building and FilamentComboLoss (BCE + Dice + clDice).
Runs a synthetic forward and backward pass on dummy batch.
"""

import torch
from src.models.segmenter import build_segmentation_model
from src.models.losses import FilamentComboLoss


def test_model_and_loss():
    print("[INFO] Testing model initialization...")
    model = build_segmentation_model(
        architecture="Unet",
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=1,
        classes=1
    )

    criterion = FilamentComboLoss(bce_weight=0.4, dice_weight=0.4, cldice_weight=0.2)

    # Dummy batch of 2 patches (512x512)
    dummy_imgs = torch.randn(2, 1, 256, 256)
    dummy_masks = (torch.rand(2, 1, 256, 256) > 0.8).float()

    logits = model(dummy_imgs)
    assert logits.shape == (2, 1, 256, 256), f"Unexpected shape {logits.shape}"

    loss = criterion(logits, dummy_masks)
    assert torch.isfinite(loss), "Loss must be finite"

    loss.backward()
    print(f"[PASS] Forward & backward pass successful! Loss: {loss.item():.4f}")


def test_unknown_architecture_is_rejected():
    try:
        build_segmentation_model(architecture="DeepLabV3Plus", encoder_weights=None)
    except ValueError:
        return
    raise AssertionError("The factory must not silently ignore unsupported architectures")


if __name__ == "__main__":
    test_model_and_loss()
