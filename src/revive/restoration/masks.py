"""Utilities for reviewed, pixel-level restoration masks."""
from pathlib import Path

import cv2
import numpy as np


def load_mask(path, shape, min_component=4):
    """Load a black/white damage mask and normalize it to ``shape``.

    White pixels are damage to be reconstructed; black pixels are protected.
    Small isolated marks are removed to prevent accidental face/texture edits.
    """
    path = Path(path)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != tuple(shape):
        raise ValueError(f"Mask {path} has shape {mask.shape}, expected {tuple(shape)}")
    mask = (mask >= 128).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(count, dtype=np.uint8)
    keep[0] = 0
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= int(min_component):
            keep[index] = 1
    return (keep[labels] * 255).astype(np.uint8)


def save_proposal(path, mask):
    """Save a proposal mask for human review/editing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), (mask > 0).astype(np.uint8) * 255):
        raise IOError(f"Could not write mask: {path}")
