"""
Shared full-disk inference used by both validation and submission.

Keeping one implementation guarantees that the probability maps scored on
out-of-fold images are produced exactly like the ones written to Kaggle.
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from src.data.preprocessor import correct_limb_darkening, enhance_contrast
from src.models.segmenter import build_segmentation_model
from src.utils.sliding_window import sliding_positions


Transform = Tuple[str, Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]

# (name, forward, inverse) on (N, C, H, W) tensors.
_TRANSFORMS: Dict[str, Transform] = {
    "identity": ("identity", lambda x: x, lambda x: x),
    "hflip": ("hflip", lambda x: torch.flip(x, dims=[-1]), lambda x: torch.flip(x, dims=[-1])),
    "vflip": ("vflip", lambda x: torch.flip(x, dims=[-2]), lambda x: torch.flip(x, dims=[-2])),
    "rot90": ("rot90", lambda x: torch.rot90(x, 1, dims=[-2, -1]), lambda x: torch.rot90(x, -1, dims=[-2, -1])),
    "rot180": ("rot180", lambda x: torch.rot90(x, 2, dims=[-2, -1]), lambda x: torch.rot90(x, -2, dims=[-2, -1])),
    "rot270": ("rot270", lambda x: torch.rot90(x, 3, dims=[-2, -1]), lambda x: torch.rot90(x, -3, dims=[-2, -1])),
    "transpose": ("transpose", lambda x: x.transpose(-2, -1), lambda x: x.transpose(-2, -1)),
    "antitranspose": (
        "antitranspose",
        lambda x: torch.rot90(x.transpose(-2, -1), 2, dims=[-2, -1]),
        lambda x: torch.rot90(x, -2, dims=[-2, -1]).transpose(-2, -1),
    ),
}

# "flip4" is the historical deployed TTA; "d4" is the full dihedral group.
TTA_SETS: Dict[str, List[str]] = {
    "none": ["identity"],
    "flip4": ["identity", "hflip", "vflip", "rot90"],
    "d4": ["identity", "hflip", "vflip", "rot90", "rot180", "rot270", "transpose", "antitranspose"],
}


def preprocess_image(raw_img: np.ndarray) -> np.ndarray:
    """Training-time preprocessing: limb-darkening correction followed by CLAHE."""
    return enhance_contrast(correct_limb_darkening(raw_img))


def create_spline_window(window_size: int) -> np.ndarray:
    hann_1d = np.hanning(window_size)
    hann_2d = np.outer(hann_1d, hann_1d)
    return np.maximum(hann_2d, 1e-4)


def load_checkpoint_model(path: Path, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    """Build the architecture recorded in a checkpoint and load its weights strictly."""
    state = torch.load(path, map_location=device, weights_only=False)
    model_cfg = state.get("config", {}).get("model", {})
    model = build_segmentation_model(
        architecture=model_cfg.get("architecture", "Unet"),
        encoder_name=model_cfg.get("encoder_name", "resnet34"),
        in_channels=model_cfg.get("in_channels", 1),
        classes=model_cfg.get("classes", 1),
    ).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    info = {key: state.get(key) for key in ("epoch", "pq", "sq", "rq", "val_loss")}
    info["encoder_name"] = model_cfg.get("encoder_name", "resnet34")
    info["path"] = str(path)
    return model, info


@torch.no_grad()
def predict_full_disk_variants(
    models: Sequence[torch.nn.Module],
    image: np.ndarray,
    device: torch.device,
    variants: Sequence[str] = ("flip4",),
    weights: Optional[Sequence[float]] = None,
    patch_size: int = 512,
    stride: int = 384,
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    """Sliding-window Hann reconstruction for several TTA sets from shared forward passes.

    Each requested variant averages its transforms' sigmoid outputs, then averages
    models with the given weights, exactly as a single-variant call would.
    """
    unknown = [v for v in variants if v not in TTA_SETS]
    if unknown:
        raise ValueError(f"Unknown TTA variants: {unknown}")
    if weights is None or len(weights) != len(models):
        norm_weights = [1.0 / len(models)] * len(models)
    else:
        total = float(sum(weights))
        norm_weights = [w / total for w in weights]

    needed = sorted({t for v in variants for t in TTA_SETS[v]}, key=list(_TRANSFORMS).index)
    h, w = image.shape[:2]
    norm_img = (image.astype(np.float32) / 255.0 - 0.5) / 0.5

    coords = [(y, x) for y in sliding_positions(h, patch_size, stride) for x in sliding_positions(w, patch_size, stride)]
    crops = np.stack([norm_img[y : y + patch_size, x : x + patch_size] for y, x in coords])
    crops_tensor = torch.from_numpy(crops).unsqueeze(1)

    pred_probs = {v: np.zeros((len(coords), patch_size, patch_size), dtype=np.float32) for v in variants}
    for i in range(0, len(coords), batch_size):
        batch = crops_tensor[i : i + batch_size].to(device)
        per_transform = {}
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            for name in needed:
                _, fwd, inv = _TRANSFORMS[name]
                acc = torch.zeros((batch.shape[0], patch_size, patch_size), device=device, dtype=torch.float32)
                for model, w_m in zip(models, norm_weights):
                    acc += inv(torch.sigmoid(model(fwd(batch)))).squeeze(1).float() * w_m
                per_transform[name] = acc
        for v in variants:
            names = TTA_SETS[v]
            mean = sum(per_transform[n] for n in names) / float(len(names))
            pred_probs[v][i : i + batch.shape[0]] = mean.cpu().numpy()

    window = create_spline_window(patch_size)
    weight_map = np.zeros((h, w), dtype=np.float32)
    for y, x in coords:
        weight_map[y : y + patch_size, x : x + patch_size] += window
    weight_map = np.maximum(weight_map, 1e-5)

    outputs = {}
    for v in variants:
        prob_map = np.zeros((h, w), dtype=np.float32)
        for idx, (y, x) in enumerate(coords):
            prob_map[y : y + patch_size, x : x + patch_size] += pred_probs[v][idx] * window
        outputs[v] = prob_map / weight_map
    return outputs


def predict_full_disk(
    models: Sequence[torch.nn.Module],
    image: np.ndarray,
    device: torch.device,
    tta: str = "flip4",
    weights: Optional[Sequence[float]] = None,
    patch_size: int = 512,
    stride: int = 384,
    batch_size: int = 16,
) -> np.ndarray:
    return predict_full_disk_variants(
        models, image, device, variants=(tta,), weights=weights,
        patch_size=patch_size, stride=stride, batch_size=batch_size,
    )[tta]


def read_grayscale(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image {path}")
    return img
