"""Learned one-step dynamics, owned planning starts and independent optimizers."""

from copy import deepcopy
from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from torch import nn

from modular_rl import Model, world_models as W, planners as P, learners as L
from modular_rl import representations as R, estimators as E, targets as T, updates as U
from modular_rl.component.world_model import MLPWorldModel
from modular_rl.data import Transition, TransitionBatch


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def batch(size=8):
    observation = torch.linspace(-1, 1, size * 2).reshape(size, 2)
    action = torch.arange(size) % 2
    delta = torch.stack((.2 * observation[:, 0] + action, -.1 * observation[:, 1]), -1)
    return TransitionBatch(observation, action, observation[:, 0] + action,
                           observation + delta, action.bool(), ~action.bool())


def assert_state_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_state_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_state_equal(x, y)
    else:
        assert a == b


def trained_world(**kwargs):
    world = W.MLP(2, 2, hidden_dims=(8,), **kwargs)
    world.learn(batch(), torch.optim.SGD(world.parameters(), lr=0.))
    return world


def test_alias_and_exact_one_hot_delta_reward_termination():
    assert W.MLP is MLPWorldModel
    world = W.MLP(2, 2, hidden_dims=(4,))
    with torch.no_grad():
        world.network[0].weight.copy_(torch.eye(4))
        world.network[0].bias.zero_()
        world.delta_head.weight.copy_(torch.tensor([[1, 0, .5, 0], [0, 1, 0, .25]]))
        world.delta_head.bias.zero_()
        world.reward_head.weight.copy_(torch.tensor([[0., 0, 2, 3]]))
        world.reward_head.bias.fill_(.1)
        world.termination_head.weight.copy_(torch.tensor([[0., 0, 0, 2]]))
        world.termination_head.bias.fill_(-1)
    prediction = world.predict(np.array([[1., 2.], [3., 4.]]), np.array([0, 1]))
    torch.testing.assert_close(prediction.delta, torch.tensor([[1.5, 2], [3, 4.25]]))
    torch.testing.assert_close(prediction.next_observation, torch.tensor([[2.5, 4], [6, 8.25]]))
    torch.testing.assert_close(prediction.reward, torch.tensor([2.1, 3.1]))
    torch.testing.assert_close(prediction.termination_logit, torch.tensor([-1., 1]))
    torch.testing.assert_close(prediction.terminated_probability, torch.tensor([-1., 1]).sigmoid())


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('size', [1, 8])
def test_shapes_device_dtype_and_input_gradients(device, dtype, size):
    world = W.MLP(2, 2, hidden_dims=(8,)).to(device=device, dtype=dtype)
    observation = batch(size).observation.requires_grad_()
    prediction = world(observation, batch(size).action)
    for name, shape in [('delta', (size, 2)), ('next_observation', (size, 2)),
                        ('reward', (size,)), ('termination_logit', (size,)),
                        ('terminated_probability', (size,))]:
        value = getattr(prediction, name)
        assert value.shape == shape and value.dtype == dtype and value.device.type == device
    (prediction.next_observation.sum() + prediction.reward.sum() + prediction.termination_logit.sum()).backward()
    assert observation.grad is not None and torch.isfinite(observation.grad).all()
    assert all(p.grad is not None for p in world.parameters())
    result = world.learn(batch(size), torch.optim.Adam(world.parameters()))
    for field in fields(result):
        value = getattr(result, field.name)
        assert value.shape == () and value.device.type == device and value.dtype == dtype
        assert value.grad_fn is None and torch.isfinite(value)


def test_loss_weights_and_truncation_is_not_a_termination_label():
    world = W.MLP(2, 2, hidden_dims=(4,), delta_weight=2, reward_weight=3, termination_weight=4)
    with torch.no_grad():
        for parameter in world.parameters():
            parameter.zero_()
        world.termination_head.bias.fill_(2.)
    data = batch(2)
    result = world.learn(data, torch.optim.SGD(world.parameters(), lr=0.))
    delta_loss = (data.next_observation - data.observation).square().mean()
    termination_loss = nn.functional.binary_cross_entropy_with_logits(torch.full((2,), 2.), data.terminated.float())
    torch.testing.assert_close(result.delta_loss, delta_loss)
    torch.testing.assert_close(result.reward_loss, data.reward.square().mean())
    torch.testing.assert_close(result.termination_loss, termination_loss)
    torch.testing.assert_close(result.total_loss, 2 * delta_loss + 3 * result.reward_loss + 4 * termination_loss)
    changed = replace(data, truncated=~data.truncated)
    again = world.learn(changed, torch.optim.SGD(world.parameters(), lr=0.))
    torch.testing.assert_close(result.termination_loss, again.termination_loss)


def test_supervised_learning_reduces_all_losses():
    torch.manual_seed(4)
    world = W.MLP(2, 2, hidden_dims=(32, 32))
    optimizer = torch.optim.Adam(world.parameters(), lr=.01)
    first = world.learn(batch(64), optimizer)
    for _ in range(200):
        last = world.learn(batch(64), optimizer)
    assert last.delta_loss < first.delta_loss * .02
    assert last.reward_loss < first.reward_loss * .02
    assert last.termination_loss < first.termination_loss * .02
    assert last.total_loss < first.total_loss * .02


@pytest.mark.parametrize('numpy_input', [False, True])
def test_observe_snapshots_ring_and_owned_graph_free_samples(numpy_input):
    world = trained_world(capacity=3)
    for i in range(5):
        observation = np.full(2, float(i)) if numpy_input else torch.full((2,), float(i), requires_grad=True)
        world.observe(Transition(observation, i % 2, 1., observation + 1, False, True))
        if numpy_input:
            observation.fill(-100)
        else:
            with torch.no_grad():
                observation.fill_(-100)
    assert len(world) == 3
    assert [pair[0][0].item() for pair in world.get_extra_state()['pool']] == [2, 3, 4]
    rng = np.random.default_rng(1)
    snapshot = deepcopy(world.state_dict())
    seen = set()
    for _ in range(50):
        transition = world.sample(rng)
        seen.add(transition.observation[0].item())
        assert transition.log_prob is None and transition.truncated is False
        assert isinstance(transition.terminated, bool)
        for value in (transition.observation, transition.action, transition.reward, transition.next_observation):
            assert value.device.type == 'cpu' and value.grad_fn is None and torch.isfinite(value).all()
        assert transition.observation.shape == transition.next_observation.shape == (2,)
        assert transition.action.shape == transition.reward.shape == ()
        transition.observation.fill_(99)
        transition.next_observation.fill_(99)
    assert seen == {2, 3, 4}
    assert_state_equal(snapshot, world.state_dict())


def test_sampling_uses_only_caller_rng_including_bernoulli_termination():
    world = trained_world()
    world.observe(Transition(np.array([1., 2.]), 0, 0., np.array([2., 3.]), True, False))
    with torch.no_grad():
        world.termination_head.weight.zero_()
        world.termination_head.bias.zero_()  # p = .5, independent of observed termination
    first, second = np.random.default_rng(13), np.random.default_rng(13)
    numpy_before, torch_before = np.random.get_state(), torch.get_rng_state().clone()
    flags = []
    for _ in range(100):
        a, b = world.sample(first), world.sample(second)
        torch.testing.assert_close(a.next_observation, b.next_observation)
        assert a.terminated == b.terminated
        flags.append(a.terminated)
    assert .35 < np.mean(flags) < .65
    assert first.bit_generator.state == second.bit_generator.state
    assert torch.equal(torch_before, torch.get_rng_state())
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0] and np.array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]


def test_untrained_empty_failed_learning_and_reset_do_not_claim_readiness(monkeypatch):
    world = W.MLP(2, 2, hidden_dims=(8,))
    world.observe(Transition(torch.zeros(2), 0, 1., torch.ones(2), False, False))
    rng = np.random.default_rng(7)
    state = deepcopy(rng.bit_generator.state)
    with pytest.raises(RuntimeError, match='Train'):
        world.sample(rng)
    assert state == rng.bit_generator.state
    optimizer = torch.optim.SGD(world.parameters(), lr=.1)
    with monkeypatch.context() as patch:
        patch.setattr(optimizer, 'step', lambda: (_ for _ in ()).throw(RuntimeError('failed step')))
        with pytest.raises(RuntimeError, match='failed step'):
            world.learn(batch(), optimizer)
    assert not world.is_trained
    world.learn(batch(), optimizer)
    weights = {key: value.clone() for key, value in world.state_dict().items() if isinstance(value, torch.Tensor)}
    torch_before = torch.get_rng_state().clone()
    world.reset()
    assert len(world) == 0 and not world.is_trained
    assert_state_equal(weights, {key: value for key, value in world.state_dict().items() if isinstance(value, torch.Tensor)})
    assert torch.equal(torch_before, torch.get_rng_state())
    world.learn(batch(), optimizer)
    with pytest.raises(ValueError, match='empty'):
        world.sample(rng)


@pytest.mark.parametrize('device', DEVICES)
def test_checkpoint_restores_network_optimizer_pool_readiness_and_rng(tmp_path, device):
    world = W.MLP(2, 2, hidden_dims=(8,), capacity=3).to(device).double()
    optimizer = torch.optim.Adam(world.parameters(), lr=.001)
    world.learn(batch(), optimizer)
    world.observe(Transition(np.array([1., 2.]), 1, 3., np.array([2., 3.]), False, True))
    rng = np.random.default_rng(19)
    path = tmp_path / 'world.pt'
    torch.save({'world': world.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng.bit_generator.state}, path)
    restored = W.MLP(2, 2, hidden_dims=(8,), capacity=3).to(device).double()
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=.001)
    saved = torch.load(path, weights_only=True, map_location=device)
    restored.load_state_dict(saved['world'])
    restored_optimizer.load_state_dict(saved['optimizer'])
    restored_rng = np.random.default_rng()
    restored_rng.bit_generator.state = saved['rng']
    assert restored.is_trained and len(restored) == 1
    assert restored.get_extra_state()['pool'][0][0].device.type == 'cpu'
    for _ in range(5):
        a, b = world.sample(rng), restored.sample(restored_rng)
        assert a.terminated == b.terminated
        torch.testing.assert_close(a.next_observation, b.next_observation)
    a, b = world.learn(batch(), optimizer), restored.learn(batch(), restored_optimizer)
    assert_state_equal(a.total_loss, b.total_loss)
    assert_state_equal(world.state_dict(), restored.state_dict())
    assert_state_equal(optimizer.state_dict(), restored_optimizer.state_dict())
    with pytest.raises(ValueError, match='configuration'):
        W.MLP(2, 2, hidden_dims=(8,), capacity=4).load_state_dict(saved['world'])


@pytest.mark.parametrize('kwargs', [{'observation_dim': 0}, {'n_actions': True}, {'hidden_dims': ()},
                                   {'hidden_dims': (0,)}, {'capacity': -1}, {'delta_weight': float('nan')},
                                   {'reward_weight': -1}, {'termination_weight': True},
                                   {'delta_weight': 0, 'reward_weight': 0, 'termination_weight': 0}])
def test_invalid_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        W.MLP(**({'observation_dim': 2, 'n_actions': 2} | kwargs))


@pytest.mark.parametrize('observation,action,error', [
    (torch.ones(1, 2, dtype=torch.long), torch.tensor([0]), TypeError),
    (torch.ones(2), torch.tensor([0]), ValueError),
    (torch.ones(1, 3), torch.tensor([0]), ValueError),
    (torch.ones(1, 2), torch.tensor([[0]]), ValueError),
    (torch.ones(1, 2), torch.tensor([.5]), TypeError),
    (torch.ones(1, 2), torch.tensor([True]), TypeError),
    (torch.ones(1, 2), torch.tensor([2]), ValueError),
    (torch.ones(1, 2), torch.tensor([-1]), ValueError),
    (torch.full((1, 2), float('nan')), torch.tensor([0]), ValueError),
])
def test_invalid_prediction_inputs(observation, action, error):
    with pytest.raises(error):
        W.MLP(2, 2).predict(observation, action)


def test_invalid_batch_optimizer_and_nonfinite_predictions_fail_clearly():
    world = W.MLP(2, 2, hidden_dims=(8,))
    optimizer = torch.optim.SGD(world.parameters(), lr=.1)
    for data in (replace(batch(), reward=torch.ones(8, 1)),
                 replace(batch(), terminated=torch.ones(8)),
                 replace(batch(), next_observation=torch.ones(8, 3)),
                 replace(batch(), reward=torch.full((8,), float('inf')))):
        with pytest.raises((TypeError, ValueError)):
            world.learn(data, optimizer)
        assert not world.is_trained
    with pytest.raises(ValueError, match='optimizer'):
        world.learn(batch(), torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=.1))
    with pytest.raises(ValueError, match='optimizer'):
        world.learn(batch(), torch.optim.SGD(world.delta_head.parameters(), lr=.1))
    world.learn(batch(), optimizer)
    world.observe(Transition(torch.zeros(2), 0, 1., torch.ones(2), False, False))
    with torch.no_grad():
        world.reward_head.bias.fill_(float('inf'))
    with pytest.raises(FloatingPointError, match='prediction'):
        world.sample(np.random.default_rng(1))


def test_optimizer_corruption_invalidates_sampling_readiness(monkeypatch):
    world = trained_world()
    optimizer = torch.optim.SGD(world.parameters(), lr=.1)
    def corrupt():
        with torch.no_grad():
            world.reward_head.bias.fill_(float('inf'))
    monkeypatch.setattr(optimizer, 'step', corrupt)
    with pytest.raises(FloatingPointError, match='optimizer'):
        world.learn(batch(), optimizer)
    assert not world.is_trained
    with pytest.raises(RuntimeError, match='Train'):
        world.sample(np.random.default_rng(1))


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_dyna_dqn_uses_same_learner_without_world_gradient_or_parameter_updates(device, dtype):
    torch.manual_seed(9)
    world = W.MLP(2, 2, hidden_dims=(8,)).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(world.parameters(), lr=.001)
    world.learn(batch(), optimizer)
    world.observe(Transition(np.array([1., 2.], dtype=np.float32), 1, 1., np.array([2., 3.], dtype=np.float32), False, True))
    online = Model(R.MLP(2, (8,)), E.DiscreteQ(8, 2)).to(device=device, dtype=dtype)
    learner = L.DQN(online, deepcopy(online), torch.optim.Adam(online.parameters()), T.TD0(.9), U.TDLoss())
    learner.sync_target()
    learner.learn(batch())
    before = deepcopy(world.state_dict()), deepcopy(optimizer.state_dict()), [p.grad.clone() for p in world.parameters()]
    online_before, target_before = deepcopy(online.state_dict()), deepcopy(learner.target_model.state_dict())
    result = P.Dyna(world, learner, batch_size=4, seed=3).plan(2, record_batches=True)
    assert result['updates'] == 2
    for output, data in zip(result['results'], result['batches']):
        assert output.td_error.shape == (4,) and not output.loss.requires_grad
        assert data.observation.shape == (4, 2) and data.action.shape == (4,)
        assert not data.truncated.any() and data.log_prob is None
        assert all(getattr(data, f.name) is None or getattr(data, f.name).grad_fn is None for f in fields(data))
    assert_state_equal(world.state_dict(), before[0])
    assert_state_equal(optimizer.state_dict(), before[1])
    assert_state_equal([p.grad for p in world.parameters()], before[2])
    assert_state_equal(learner.target_model.state_dict(), target_before)
    assert any(not torch.equal(v, online_before[k]) for k, v in online.state_dict().items())
