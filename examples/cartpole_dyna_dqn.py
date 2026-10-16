"""One-step MLP dynamics audit and explicit real/synthetic CartPole DQN loops.

Run python -m examples.cartpole_dyna_dqn --seeds 7 11 19 --plot /tmp/cartpole.png
The prediction audit has a separate data budget; neither control arm receives it.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from modular_rl import Model, representations as R, estimators as E, selectors as S
from modular_rl import buffers as B, targets as T, updates as U, learners as L
from modular_rl import world_models as W, planners as P
from modular_rl.data import Transition
from examples.cartpole_dqn import evaluate_policy


def collect_random_episodes(episodes, seed, max_steps=500):
    """Owned actual final observations; no simulator internals or model labels."""
    rng = np.random.default_rng(seed)
    env = gym.make('CartPole-v1', max_episode_steps=max_steps)
    collected = []
    try:
        for index in range(episodes):
            observation, _ = env.reset(seed=seed + index)
            episode = []
            while True:
                action = int(rng.integers(env.action_space.n))
                next_observation, reward, terminated, truncated, _ = env.step(action)
                episode.append(Transition(observation.copy(), action, float(reward),
                                          next_observation.copy(), terminated, truncated))
                observation = next_observation
                if terminated or truncated:
                    break
            collected.append(episode)
    finally:
        env.close()
    return collected


def split_episodes(episodes):
    """Chronological 60/20/20 split of WHOLE episodes, never individual rows.

    Adjacent transitions from one episode cannot leak across these splits.
    All splits still share the simulator and behavior distribution: these
    errors do not establish out-of-distribution or multi-step accuracy.
    """
    if len(episodes) < 5:
        raise ValueError('at least five complete episodes are needed for three splits')
    first, second = int(.6 * len(episodes)), int(.8 * len(episodes))
    return {'train': episodes[:first], 'validation': episodes[first:second], 'test': episodes[second:]}


def replay_from_episodes(episodes, seed):
    replay = B.Replay(sum(map(len, episodes)), seed=seed)
    for episode in episodes:
        for transition in episode:
            replay.add(transition)
    return replay


@torch.no_grad()
def prediction_errors(world, batch):
    prediction = world.predict(batch.observation, batch.action)
    batch = batch.to(prediction.delta.device, dtype=prediction.delta.dtype)
    residuals = {'delta': prediction.delta - (batch.next_observation - batch.observation),
                 'reward': prediction.reward - batch.reward,
                 'termination': prediction.terminated_probability - batch.terminated.float()}
    result = {name: {'mae': residual.abs().mean().item(), 'rmse': residual.square().mean().sqrt().item()}
              for name, residual in residuals.items()}
    result['termination']['bce'] = nn.functional.binary_cross_entropy_with_logits(
        prediction.termination_logit, batch.terminated.to(prediction.delta.dtype)).item()
    result['termination']['prevalence'] = batch.terminated.float().mean().item()
    result['selection_loss'] = (residuals['delta'].square().mean() + residuals['reward'].square().mean()).item() + result['termination']['bce']
    return result


def audit_world(*, seed=7, episodes=200, epochs=40, batch_size=128, max_steps=500):
    """Choose the checkpoint on validation loss; inspect test labels only once."""
    if epochs < 1 or batch_size < 1:
        raise ValueError('epochs and batch_size must be positive')
    splits = split_episodes(collect_random_episodes(episodes, seed + 20_000, max_steps))
    buffers = {name: replay_from_episodes(data, seed + offset) for offset, (name, data) in enumerate(splits.items())}
    # Separate initialization stream from policy sampling in the control experiment.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 30_000)
        world = W.MLP(4, 2, hidden_dims=(128, 128), capacity=len(buffers['train']))
    optimizer = torch.optim.Adam(world.parameters(), lr=.001)
    validation = buffers['validation'].sample(len(buffers['validation']))
    best_loss, best, best_epoch, updates = float('inf'), None, 0, 0
    before = prediction_errors(world, validation)
    for epoch in range(epochs):
        for _ in range(max(1, len(buffers['train']) // batch_size)):
            world.learn(buffers['train'].sample(min(batch_size, len(buffers['train']))), optimizer)
            updates += 1
        metrics = prediction_errors(world, validation)
        if metrics['selection_loss'] < best_loss:
            best_loss, best_epoch = metrics['selection_loss'], epoch + 1
            best = deepcopy((world.state_dict(), optimizer.state_dict()))
    world.load_state_dict(best[0])
    optimizer.load_state_dict(best[1])
    for episode in splits['train']:
        for transition in episode:
            world.observe(transition)
    test = buffers['test'].sample(len(buffers['test']))
    result = {'seed': seed, 'episodes': {name: len(data) for name, data in splits.items()},
              'transitions': {name: len(data) for name, data in buffers.items()},
              'optimizer_updates': updates, 'selected_epoch': best_epoch,
              'validation_before': before, 'validation': prediction_errors(world, validation),
              'test': prediction_errors(world, test)}
    return world, optimizer, result


def train_control(*, seed=7, steps=10_000, planning_steps=1, batch_size=64,
                  warmup_steps=1000, planning_start=2000, target_sync_steps=250,
                  epsilon_decay_steps=10_000, evaluation_episodes=10, max_steps=500, log_every=25):
    """Same L.DQN instance for real replay and synthetic P.Dyna updates.

    Every real update also trains the separate world on that SAME real batch.
    Synthetic data never trains the world. Scheduling/sync/collection stay here.
    Planning adds optimizer work and changes future trajectories even at the
    same seed. This CPU example is reproducible; performance is not a test gate.
    """
    if min(steps, batch_size, warmup_steps, planning_start, target_sync_steps,
           epsilon_decay_steps, evaluation_episodes, max_steps) < 1 or planning_steps < 0:
        raise ValueError('counts must be positive, with nonnegative planning_steps')
    if batch_size > 10_000:
        raise ValueError('batch_size must not exceed replay capacity')
    torch.manual_seed(seed)
    online = Model(R.MLP(4, (128, 128)), E.DiscreteQ(128, 2), S.EpsilonGreedy(1.))
    learner = L.DQN(online, deepcopy(online), torch.optim.Adam(online.parameters(), lr=.0005),
                    T.TD0(.99), U.TDLoss(nn.SmoothL1Loss(reduction='none')))
    learner.sync_target()
    replay = B.Replay(10_000, seed=seed)
    world = world_optimizer = planner = None
    if planning_steps:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 30_000)
            world = W.MLP(4, 2)
        world_optimizer = torch.optim.Adam(world.parameters(), lr=.001)
        planner = P.Dyna(world, learner, batch_size=batch_size, seed=seed + 1)
    env = gym.make('CartPole-v1', max_episode_steps=max_steps)
    evaluation = gym.make('CartPole-v1', max_episode_steps=max_steps)
    try:
        before = evaluate_policy(online, evaluation, evaluation_episodes, seed + 10_000)
        observation, _ = env.reset(seed=seed)
        episode_reward, episode_length = 0., 0
        history = []
        real_updates = synthetic_updates = world_updates = syncs = 0
        latest = None
        for step in range(1, steps + 1):
            online.action_selector.epsilon = 1. - .95 * min(1., (step - 1) / epsilon_decay_steps)
            selected = online.act(observation)
            next_observation, reward, terminated, truncated, _ = env.step(selected.action.item())
            transition = Transition(observation, selected.action, float(reward), next_observation,
                                    terminated, truncated)  # no autoreset wrapper
            replay.add(transition)
            if world is not None:
                world.observe(transition)
            if step >= warmup_steps and len(replay) >= batch_size:
                real_batch = replay.sample(batch_size)
                latest = learner.learn(real_batch)
                real_updates += 1
                if world is not None:
                    world.learn(real_batch, world_optimizer)
                    world_updates += 1
                    if step >= planning_start:
                        synthetic_updates += planner.plan(planning_steps)['updates']
            if step % target_sync_steps == 0:
                learner.sync_target()
                syncs += 1
            observation = next_observation
            episode_reward += reward
            episode_length += 1
            if terminated or truncated:
                history.append({'episode': len(history) + 1, 'step': step, 'reward': episode_reward,
                                'length': episode_length, 'terminated': bool(terminated), 'truncated': bool(truncated)})
                if log_every and len(history) % log_every == 0:
                    loss = None if latest is None else latest.loss.item()
                    td = None if latest is None else latest.td_error.abs().mean().item()
                    print(f"seed={seed} planning={planning_steps} episode={len(history)} step={step} "
                          f"reward={episode_reward:.0f} length={episode_length} epsilon={online.action_selector.epsilon:.3f} "
                          f"loss={loss} td_abs_mean={td}", flush=True)
                observation, _ = env.reset(seed=seed + len(history))
                episode_reward, episode_length = 0., 0
        after = evaluate_policy(online, evaluation, evaluation_episodes, seed + 10_000)
        return {'seed': seed, 'planning_steps': planning_steps, 'environment_steps': steps,
                'real_updates': real_updates, 'planning_updates': synthetic_updates, 'world_updates': world_updates,
                'target_syncs': syncs, 'before': before, 'after': after, 'episodes': history,
                'unfinished_episode_length': episode_length,
                'last_real_loss': None if latest is None else latest.loss.item(),
                'last_td_abs_mean': None if latest is None else latest.td_error.abs().mean().item()}
    finally:
        env.close()
        evaluation.close()


def plot_comparison(results, path):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for result in results:
        for label, key in [('DQN', 'dqn'), ('Dyna-DQN', 'dyna')]:
            data = result[key]
            rows = data['episodes']
            rewards = np.array([row['reward'] for row in rows])
            smoothed = [rewards[max(0, i - 9):i + 1].mean() for i in range(len(rewards))]
            axes[0].plot([row['step'] for row in rows], smoothed, label=f"{label}, seed {result['seed']}")
            axes[1].scatter(data['real_updates'] + data['planning_updates'], data['after']['mean_reward'],
                            label=f"{label}, seed {result['seed']}")
    axes[0].set(xlabel='Real environment steps', ylabel='Episode return (last 10 mean)')
    axes[1].set(xlabel='Total Q optimizer updates', ylabel='Final greedy evaluation mean return')
    axes[0].legend(loc='upper left', fontsize=7)
    axes[1].legend(loc='lower center', fontsize=7)
    for axis in axes:
        axis.grid(alpha=.2)
    figure.suptitle('CartPole: synthetic planning adds Q updates and world-model training')
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[7])
    parser.add_argument('--model-episodes', type=int, default=200)
    parser.add_argument('--model-epochs', type=int, default=40)
    parser.add_argument('--steps', type=int, default=10_000)
    parser.add_argument('--planning-steps', type=int, default=1)
    parser.add_argument('--warmup-steps', type=int, default=1000)
    parser.add_argument('--planning-start', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--max-steps', type=int, default=500)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    previous_threads = torch.get_num_threads()
    results = []
    try:
        torch.set_num_threads(1)
        for seed in args.seeds:
            _, _, audit = audit_world(seed=seed, episodes=args.model_episodes, epochs=args.model_epochs, max_steps=args.max_steps)
            print(f"World audit seed={seed}: {json.dumps(audit, sort_keys=True)}", flush=True)
            common = dict(seed=seed, steps=args.steps, warmup_steps=args.warmup_steps, planning_start=args.planning_start,
                          batch_size=args.batch_size, evaluation_episodes=args.eval_episodes, max_steps=args.max_steps)
            dqn = train_control(**common, planning_steps=0)
            dyna = train_control(**common, planning_steps=args.planning_steps)
            results.append({'seed': seed, 'audit': audit, 'dqn': dqn, 'dyna': dyna})
            for label, result in [('DQN', dqn), ('Dyna-DQN', dyna)]:
                print(f"{label} seed={seed}: greedy {result['before']['mean_reward']:.1f} -> {result['after']['mean_reward']:.1f}, "
                      f"env_steps={result['environment_steps']} real_updates={result['real_updates']} "
                      f"planning_updates={result['planning_updates']} world_updates={result['world_updates']}", flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({'results': results, 'config': vars(args)}, default=str, indent=2) + '\n')
        if args.plot:
            plot_comparison(results, args.plot)
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    main()
