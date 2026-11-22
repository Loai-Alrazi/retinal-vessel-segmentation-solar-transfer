"""
Astronomical Data Preprocessing & Smart Patch Generation.
Handles:
1. Solar disk detection and Limb-Darkening Correction.
2. CLAHE contrast normalization.
3. Multi-annotator consensus merging.
4. Intelligent patch extraction with filament-aware sampling.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional, Dict

from src.utils.sliding_window import sliding_positions


def detect_solar_disk(img: np.ndarray) -> Tuple[Tuple[int, int], int, np.ndarray]:
    """
    Detects the solar disk center (cx, cy) and radius R using Otsu thresholding + contour fitting.
    Returns (center, radius, disk_mask).
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Normalize to 0-255 if float
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    blurred = cv2.GaussianBlur(gray, (21, 21), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = gray.shape
        return (w // 2, h // 2), min(h, w) // 2, np.ones_like(gray, dtype=np.uint8)

    largest_contour = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(largest_contour)
    cx, cy, radius = int(cx), int(cy), int(radius)

    disk_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.circle(disk_mask, (cx, cy), radius, 255, -1)

    return (cx, cy), radius, disk_mask


def correct_limb_darkening(img: np.ndarray, u: float = 0.6) -> np.ndarray:
    """
    Applies empirical solar limb-darkening correction:
    I_corrected(r) = I(r) / (1 - u * (1 - sqrt(1 - (r/R)^2)))
    Leaves regions outside the solar disk unchanged.
    """
    (cx, cy), radius, disk_mask = detect_solar_disk(img)
    h, w = img.shape[:2]

    # Create coordinate grid relative to center
    y_coords, x_coords = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)

    # Normalize radial distance
    r_norm = np.clip(dist_from_center / max(radius, 1), 0.0, 0.999)
    cos_theta = np.sqrt(1.0 - r_norm ** 2)
    limb_factor = 1.0 - u * (1.0 - cos_theta)

    corrected = img.astype(np.float32)
    mask_bool = disk_mask > 0
    corrected[mask_bool] = corrected[mask_bool] / np.maximum(limb_factor[mask_bool], 0.2)

    # Re-normalize to original range
    corrected = np.clip(corrected, 0, 255 if img.dtype == np.uint8 else 1.0)
    return corrected.astype(img.dtype)


def enhance_contrast(img: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Applies CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    if img.dtype != np.uint8:
        norm_img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        enhanced = clahe.apply(norm_img)
        return enhanced.astype(np.float32) / 255.0
    return clahe.apply(img)


def merge_multi_annotator_masks(
    masks: List[np.ndarray],
    strategy: str = "majority"
) -> np.ndarray:
    """
    Merges multiple human annotator masks into a single consensus mask or probability map.
    Strategies:
      - 'majority': pixel belongs to filament if >= 50% of annotators marked it.
      - 'soft': returns continuous float probability [0.0, 1.0].
      - 'union': marked by at least one annotator.
      - 'intersection': marked by all annotators.
    """
    if not masks:
        raise ValueError("Empty mask list provided")

    stacked = np.stack(masks, axis=0).astype(np.float32)
    mean_map = np.mean(stacked, axis=0)

    if strategy == "soft":
        return mean_map
    elif strategy == "majority":
        return (mean_map >= 0.5).astype(np.uint8)
    elif strategy == "union":
        return (mean_map > 0.0).astype(np.uint8)
    elif strategy == "intersection":
        return (mean_map == 1.0).astype(np.uint8)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def slice_into_patches(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    patch_size: int = 512,
    stride: int = 384,
    min_filament_pixels: int = 50,
    empty_keep_prob: float = 0.1,
    rng: Optional[np.random.RandomState] = None
) -> List[Dict]:
    """
    Slices large full-disk image (and optional mask) into overlapping patches.
    Performs intelligent subsampling of empty patches to maintain balanced foreground/background.
    """
    if rng is None:
        rng = np.random.RandomState(42)

    h, w = image.shape[:2]
    patches = []

    for y in sliding_positions(h, patch_size, stride):
        for x in sliding_positions(w, patch_size, stride):
            patch_img = image[y : y + patch_size, x : x + patch_size]
            patch_data = {
                "x": x,
                "y": y,
                "h": patch_size,
                "w": patch_size,
                "image": patch_img,
                "has_filament": False,
                "filament_pixels": 0
            }

            if mask is not None:
                patch_mask = mask[y : y + patch_size, x : x + patch_size]
                filament_px = int(np.sum(patch_mask > 0))
                patch_data["mask"] = patch_mask
                patch_data["filament_pixels"] = filament_px
                patch_data["has_filament"] = filament_px >= min_filament_pixels

                # Subsample empty patches
                if not patch_data["has_filament"]:
                    if rng.uniform(0, 1) > empty_keep_prob:
                        continue

            patches.append(patch_data)

    return patches
