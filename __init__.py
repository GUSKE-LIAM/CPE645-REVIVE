"""Stage 4: damage-aware restoration with soft-mask blending."""
from .engine import RestorationConfig, restore, strength_map, soft_blend

__all__ = ["RestorationConfig", "restore", "strength_map", "soft_blend"]
