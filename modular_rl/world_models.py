"""Concise world models; dynamics are separate from policy/value Models."""

from modular_rl.component.world_model import TabularWorldModel as Tabular
from modular_rl.component.world_model import MLPWorldModel as MLP

__all__ = ["Tabular", "MLP"]
