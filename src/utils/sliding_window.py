"""Shared helpers for complete sliding-window image coverage."""

from typing import List


def sliding_positions(length: int, window_size: int, stride: int) -> List[int]:
    """Return window starts that cover every pixel and always include the far edge."""
    if length <= 0 or window_size <= 0 or stride <= 0:
        raise ValueError("length, window_size, and stride must be positive")
    if window_size > length:
        raise ValueError("window_size cannot exceed the image dimension")
    if stride > window_size:
        raise ValueError("stride cannot exceed window_size without leaving gaps")

    positions = list(range(0, length - window_size + 1, stride))
    last = length - window_size
    if positions[-1] != last:
        positions.append(last)
    return positions
