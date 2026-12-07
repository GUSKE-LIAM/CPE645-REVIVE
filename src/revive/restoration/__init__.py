"""Damage-aware restoration with soft-mask blending."""

from .engine import RestorationConfig, restore, soft_blend, strength_map
from .masks import load_mask

__all__ = ["RestorationConfig", "restore", "soft_blend", "strength_map", "load_mask"]
