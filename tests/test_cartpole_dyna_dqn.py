"""Short environment and dataset checks; stochastic control success is not a gate."""

import numpy as np
import pytest
import torch

from examples.cartpole_dyna_dqn import collect_random_episodes, split_episodes, audit_world, train_control


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_episode_split_owns_actual_final_observations_and_has_no_episode_leakage():
    episodes = collect_random_episodes(10, 7, max_steps=6)
    splits = split_episodes(episodes)
    assert [len(rows) for rows in splits.values()] == [6, 2, 2]
    ids = [{id(episode) for episode in rows} for rows in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    repeated = collect_random_episodes(10, 7, max_steps=6)
    for first, second in zip(episodes, repeated):
        assert len(first) == 6 and first[-1].truncated
        for index, (a, b) in enumerate(zip(first, second)):
            np.testing.assert_array_equal(a.observation, b.observation)
            np.testing.assert_array_equal(a.next_observation, b.next_observation)
            assert a.action == b.action
            if index:
                assert not np.shares_memory(a.observation, first[index - 1].next_observation)


def test_prediction_audit_selects_validation_checkpoint_and_reports_heldout_errors():
    world, optimizer, result = audit_world(seed=7, episodes=10, epochs=3, batch_size=8, max_steps=8)
    assert result['episodes'] == {'train': 6, 'validation': 2, 'test': 2}
    assert result['transitions'] == {'train': 48, 'validation': 16, 'test': 16}
    assert world.is_trained and len(world) == 48 and optimizer.state
    assert result['optimizer_updates'] == 18 and 1 <= result['selected_epoch'] <= 3
    assert result['validation']['selection_loss'] < result['validation_before']['selection_loss']
    for name in ('delta', 'reward', 'termination'):
        assert np.isfinite(result['test'][name]['mae']) and np.isfinite(result['test'][name]['rmse'])


@pytest.mark.parametrize('planning', [0, 1])
def test_real_and_synthetic_dqn_environment_smoke_and_reproducibility(planning):
    kwargs = dict(seed=3, steps=24, batch_size=4, warmup_steps=8, planning_start=12,
                  planning_steps=planning, target_sync_steps=8, evaluation_episodes=1,
                  max_steps=8, log_every=0)
    first, second = train_control(**kwargs), train_control(**kwargs)
    assert first == second
    assert first['environment_steps'] == 24 and len(first['episodes']) == 3
    assert first['real_updates'] == 17 and first['planning_updates'] == 13 * planning
    assert first['world_updates'] == 17 * bool(planning) and first['target_syncs'] == 3
    assert first['last_real_loss'] is not None
    assert all(row['truncated'] and row['length'] == 8 for row in first['episodes'])
