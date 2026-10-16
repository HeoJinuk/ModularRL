"""Environment dynamics learned from actual transitions."""

from modular_rl.component.world_model.tabular import TabularWorldModel
from modular_rl.component.world_model.mlp import MLPWorldModel

__all__ = ["TabularWorldModel", "MLPWorldModel"]
