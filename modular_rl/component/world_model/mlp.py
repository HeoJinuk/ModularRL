"""Learn continuous-observation, discrete-action one-step environment dynamics."""

from collections import deque
from math import isfinite
from numbers import Integral, Real

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from modular_rl.data import Transition, TransitionBatch
from modular_rl.data.world_model import WorldModelLossOutput, WorldModelPrediction


class MLPWorldModel(nn.Module):
    """Shared MLP with delta, reward and natural-termination heads.

    predict accepts floating observations (B,D) and integer actions (B,),
    including NumPy inputs, and prepares the module's device/floating dtype.
    Input tensor gradients are preserved. learn treats batch data as fixed
    supervision and requires an external optimizer for this world's parameters.

    observe stores only owned, detached CPU (observation, action) snapshots in
    a capacity-limited FIFO ring. sample uses ONLY the caller's NumPy Generator
    for pair selection and Bernoulli termination, and returns an owned CPU
    Transition. One successful learn is required; readiness is not an accuracy
    guarantee. Fixed Linear/ReLU predictions consume no Torch RNG.

    state_dict includes weights and extra state: constructor configuration,
    ordered pool and successful training count. Restore into the same
    configuration; save optimizer and planning/collection RNG separately.
    reset clears the pool and readiness, preserving weights and optimizer state.
    To randomly reinitialize, create a new world and optimizer explicitly.
    """

    def __init__(self, observation_dim, n_actions, hidden_dims=(128, 128),
                 capacity=10000, *, delta_weight=1., reward_weight=1.,
                 termination_weight=1.):
        super().__init__()
        dimensions = (observation_dim, n_actions, capacity)
        if not isinstance(hidden_dims, tuple) or not hidden_dims:
            raise ValueError("hidden_dims must be a nonempty tuple")
        if any(not isinstance(n, Integral) or isinstance(n, bool) or n <= 0
               for n in (*dimensions, *hidden_dims)):
            raise ValueError("dimensions and capacity must be positive integers")
        weights = (delta_weight, reward_weight, termination_weight)
        if any(not isinstance(w, Real) or isinstance(w, (bool, np.bool_))
               or not isfinite(w) or w < 0 for w in weights) or not any(weights):
            raise ValueError("loss weights must be finite, nonnegative and not all zero")
        self.observation_dim, self.n_actions, self.capacity = map(int, dimensions)
        self.hidden_dims = tuple(map(int, hidden_dims))
        self.loss_weights = tuple(map(float, weights))
        layers, width = [], self.observation_dim + self.n_actions
        for hidden in self.hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        self.network = nn.Sequential(*layers)
        self.delta_head = nn.Linear(width, self.observation_dim)
        self.reward_head = nn.Linear(width, 1)
        self.termination_head = nn.Linear(width, 1)
        self._pool = deque(maxlen=self.capacity)
        self._training_steps = 0

    @property
    def is_trained(self):
        """Whether at least one finite supervised optimizer step completed."""
        return self._training_steps > 0

    def forward(self, observation, action) -> WorldModelPrediction:
        return self.predict(observation, action)

    def predict(self, observation, action) -> WorldModelPrediction:
        """Differentiable one-step prediction; inputs have shape (B,D)/(B,)."""
        observation, action = torch.as_tensor(observation), torch.as_tensor(action)
        self._validate_inputs(observation, action)
        reference = self.delta_head.weight
        return self._predict(observation.to(reference), action.to(reference.device).long())

    def _predict(self, observation, action):
        one_hot = F.one_hot(action, num_classes=self.n_actions).to(observation)
        features = self.network(torch.cat((observation, one_hot), dim=-1))
        delta = self.delta_head(features)
        reward = self.reward_head(features).squeeze(-1)
        logit = self.termination_head(features).squeeze(-1)
        return WorldModelPrediction(delta, reward, logit, observation + delta, logit.sigmoid())

    def learn(self, batch: TransitionBatch, optimizer) -> WorldModelLossOutput:
        """Fit delta/reward MSE and termination BCE; never learn truncation.

        No implicit normalization or class balancing is applied. Failures do
        not increment readiness. An arbitrary optimizer may mutate its state
        before raising; restoring such a failed step is the caller's checkpoint
        responsibility, not a transactional optimizer guarantee.
        """
        self._validate_batch(batch)
        self._validate_optimizer(optimizer)
        reference = self.delta_head.weight
        batch = batch.to(reference.device, dtype=reference.dtype)
        optimizer.zero_grad()
        prediction = self._predict(batch.observation.detach(), batch.action.long())
        self._validate_prediction(prediction)
        delta_loss = F.mse_loss(prediction.delta, (batch.next_observation - batch.observation).detach())
        reward_loss = F.mse_loss(prediction.reward, batch.reward.detach())
        termination_loss = F.binary_cross_entropy_with_logits(
            prediction.termination_logit, batch.terminated.to(reference.dtype))
        losses = (delta_loss, reward_loss, termination_loss)
        total_loss = sum(weight * loss for weight, loss in zip(self.loss_weights, losses))
        if not torch.isfinite(total_loss):
            raise FloatingPointError("World Model loss is not finite")
        total_loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.parameters()):
            raise FloatingPointError("World Model gradient is not finite")
        try:
            optimizer.step()
        except Exception:
            # A custom optimizer can mutate parameters before raising.
            self._training_steps = 0
            raise
        if any(not torch.isfinite(p).all() for p in self.parameters()):
            self._training_steps = 0
            raise FloatingPointError("World Model optimizer produced nonfinite parameters")
        self._training_steps += 1
        return WorldModelLossOutput(*(loss.detach() for loss in (*losses, total_loss)))

    def observe(self, transition: Transition):
        """Validate real experience and snapshot its start pair; do not train."""
        if not isinstance(transition, Transition):
            raise TypeError("observe requires a Transition")
        batch = transition.to_batch()
        self._validate_batch(batch)
        if batch.observation.shape[0] != 1:
            raise ValueError("observe requires one unbatched transition")
        self._pool.append((batch.observation[0].detach().cpu().clone(),
                           batch.action[0].detach().cpu().clone()))

    @torch.no_grad()
    def sample(self, rng: np.random.Generator) -> Transition:
        """Uniform observed start, predicted outcome, caller-RNG termination."""
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a NumPy Generator")
        if not self.is_trained:
            raise RuntimeError("Train the MLP World Model successfully before sampling")
        if not self._pool:
            raise ValueError("Cannot sample an empty World Model observation pool")
        observation, action = self._pool[int(rng.integers(len(self._pool)))]
        prediction = self.predict(observation.unsqueeze(0), action.reshape(1))
        self._validate_prediction(prediction)
        next_observation = prediction.next_observation[0].to(device="cpu", dtype=observation.dtype).clone()
        if not torch.isfinite(next_observation).all():
            raise FloatingPointError("Predicted next observation overflows the stored observation dtype")
        terminated = bool(rng.random() < prediction.terminated_probability.item())
        return Transition(observation.clone(), action.clone(), prediction.reward[0].cpu().clone(),
                          next_observation,
                          terminated, False, None)

    def reset(self):
        """Forget starts/readiness without random reinitialization or RNG use."""
        self._pool.clear()
        self._training_steps = 0

    def __len__(self):
        return len(self._pool)

    def _configuration(self):
        return (self.observation_dim, self.n_actions, self.hidden_dims, self.capacity, self.loss_weights)

    def get_extra_state(self):
        """Owned CPU pool snapshots; pure tensors/basic Python checkpoint data."""
        return {"version": 1, "configuration": self._configuration(),
                "training_steps": self._training_steps,
                "pool": [(observation.clone(), action.clone()) for observation, action in self._pool]}

    def set_extra_state(self, state):
        """Validate the same configuration and replace extra state atomically."""
        if not isinstance(state, dict) or state.get("version") != 1 or state.get("configuration") != self._configuration():
            raise ValueError("World Model checkpoint configuration does not match")
        steps, pool = state.get("training_steps"), state.get("pool")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
            raise ValueError("Invalid World Model training count")
        if not isinstance(pool, list) or len(pool) > self.capacity:
            raise ValueError("Invalid World Model observation pool")
        restored = []
        for observation, action in pool:
            if not isinstance(observation, Tensor) or not isinstance(action, Tensor) or action.ndim != 0:
                raise ValueError("Checkpoint starts must contain a vector Tensor and scalar action Tensor")
            self._validate_inputs(observation.unsqueeze(0), action.reshape(1))
            restored.append((observation.detach().cpu().clone(), action.detach().cpu().clone()))
        self._pool = deque(restored, maxlen=self.capacity)
        self._training_steps = steps

    def _validate_inputs(self, observation, action):
        if not observation.is_floating_point():
            raise TypeError("World Model observations must be floating point")
        if observation.ndim != 2 or observation.shape[0] == 0 or observation.shape[1] != self.observation_dim:
            raise ValueError(f"observations must have nonempty shape (B, {self.observation_dim})")
        if action.shape != (observation.shape[0],):
            raise ValueError("discrete actions must have shape (B,)")
        if action.is_floating_point() or action.is_complex() or action.dtype == torch.bool:
            raise TypeError("discrete actions must have integer dtype")
        if ((action < 0) | (action >= self.n_actions)).any():
            raise ValueError("action index is outside the discrete action space")
        if not torch.isfinite(observation).all():
            raise ValueError("observations must be finite")

    def _validate_batch(self, batch):
        if not isinstance(batch, TransitionBatch):
            raise TypeError("learn requires a TransitionBatch")
        names = ("observation", "action", "reward", "next_observation", "terminated", "truncated")
        if any(not isinstance(getattr(batch, name), Tensor) for name in names):
            raise TypeError("TransitionBatch fields must be Tensors")
        self._validate_inputs(batch.observation, batch.action)
        if batch.next_observation.shape != batch.observation.shape or not batch.next_observation.is_floating_point():
            raise ValueError("next_observation must match the floating observation shape")
        size = batch.observation.shape[0]
        if batch.reward.shape != (size,) or not batch.reward.is_floating_point():
            raise ValueError("reward must be floating with shape (B,)")
        for name in ("terminated", "truncated"):
            value = getattr(batch, name)
            if value.shape != (size,) or value.dtype != torch.bool:
                raise ValueError(f"{name} must be bool with shape (B,)")
        if not torch.isfinite(batch.reward).all() or not torch.isfinite(batch.next_observation).all():
            raise ValueError("supervised rewards and next observations must be finite")

    def _validate_optimizer(self, optimizer):
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a PyTorch Optimizer")
        owned = {id(p) for p in self.parameters()}
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        supplied = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if not trainable or not trainable <= supplied or not supplied <= owned:
            raise ValueError("optimizer must include all trainable World Model parameters and no foreign parameters")

    @staticmethod
    def _validate_prediction(prediction):
        if any(not torch.isfinite(value).all() for value in
               (prediction.delta, prediction.reward, prediction.termination_logit,
                prediction.next_observation, prediction.terminated_probability)):
            raise FloatingPointError("World Model prediction is not finite")
