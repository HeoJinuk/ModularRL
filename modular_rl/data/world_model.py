"""Differentiable one-step dynamics predictions and detached training metrics."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, slots=True)
class WorldModelPrediction:
    """Delta/next observation (B,D); reward, logit and probability (B,).

    All fields retain the prediction graph and follow the world model's
    floating dtype and device. Truncation is external, not a prediction.
    """

    delta: Tensor
    reward: Tensor
    termination_logit: Tensor
    next_observation: Tensor
    terminated_probability: Tensor


@dataclass(frozen=True, slots=True)
class WorldModelLossOutput:
    """Detached scalar losses, measured before the successful optimizer step."""

    delta_loss: Tensor
    reward_loss: Tensor
    termination_loss: Tensor
    total_loss: Tensor
