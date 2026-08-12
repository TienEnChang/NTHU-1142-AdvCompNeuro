"""Evaluate saved checkpoints and plot test duration vs. training step."""
import argparse
import csv
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
tf.logging.set_verbosity(tf.logging.ERROR)

from train_eval import build_config, make_env, seed_everything
from v1.agent import Agent
from v1.history import History


def checkpoint_step(path):
    match = re.search(r'model-(\d+)\.index$', path.name)
    return int(match.group(1)) if match else None


def list_checkpoints(checkpoint_dir):
    checkpoints = []
    for index_path in Path(checkpoint_dir).glob('model-*.index'):
        step = checkpoint_step(index_path)
        if step is not None:
            checkpoints.append((step, str(index_path.with_suffix(''))))
    return sorted(checkpoints)


def evaluate(agent, env, config, episodes, max_steps):
    rewards = []
    lengths = []
    hist = History(config)
    for _ in range(episodes):
        screen, _, _, _ = env.new_random_game()
        hist.fill(screen)
        total = 0.0
        length = 0
        for step in range(max_steps):
            action = agent.predict(hist.get(), test_ep=0.0)
            screen, reward, terminal = env.act(action, is_training=False)
            hist.add(screen)
            total += reward
            length = step + 1
            if terminal:
                break
        rewards.append(total)
        lengths.append(length)
    return np.asarray(rewards, dtype=np.float32), np.asarray(lengths, dtype=np.float32)


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = [
        'checkpoint_step', 'episodes',
        'mean_reward', 'std_reward', 'min_reward', 'max_reward',
        'mean_length', 'std_length', 'min_length', 'max_length',
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_rows(path, rows, title):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    steps = [row['checkpoint_step'] for row in rows]
    mean_rewards = [row['mean_reward'] for row in rows]
    mean_lengths = [row['mean_length'] for row in rows]

    fig, ax_len = plt.subplots(figsize=(9, 5))
    ax_reward = ax_len.twinx()

    len_line = ax_len.plot(
        steps, mean_lengths, marker='o', color='#1f77b4',
        label='mean episode length')
    reward_line = ax_reward.plot(
        steps, mean_rewards, marker='s', color='#d62728',
        label='mean reward')

    ax_len.set_xlabel('training step')
    ax_len.set_ylabel('mean episode length', color='#1f77b4')
    ax_reward.set_ylabel('mean reward', color='#d62728')
    ax_len.tick_params(axis='y', labelcolor='#1f77b4')
    ax_reward.tick_params(axis='y', labelcolor='#d62728')
    ax_len.grid(True, alpha=0.25)
    ax_len.set_title(title)

    lines = len_line + reward_line
    labels = [line.get_label() for line in lines]
    ax_len.legend(lines, labels, loc='best')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['maze', 'minatar', 'cartpole'], default='minatar')
    parser.add_argument('--game', default='breakout',
                        choices=['breakout', 'space_invaders', 'freeway', 'seaquest', 'asterix'])
    parser.add_argument('--env_name', default=None)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--max_steps', type=int, default=None)
    parser.add_argument('--memory_size', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--context_size', type=int, default=None)
    parser.add_argument('--instant_relu', action='store_true')
    parser.add_argument('--dt_over_tau', type=float, default=None)
    parser.add_argument('--learn_start', type=int, default=None)
    parser.add_argument('--hidden_size', type=int, default=None)
    parser.add_argument('--n_layers', type=int, default=None)
    parser.add_argument('--net_arch', type=int, nargs='+', default=None)
    parser.add_argument('--max_step', type=int, default=None)
    parser.add_argument('--ep_end_t', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--hidden_norm', choices=['rms', 'layer', 'none'], default=None)
    parser.add_argument('--optimizer', choices=['rmsprop', 'adam'], default=None)
    parser.add_argument('--loss_type', choices=['huber', 'mse'], default=None)
    parser.add_argument('--train_frequency', type=int, default=None)
    parser.add_argument('--no_recurrent', action='store_true')
    parser.add_argument('--no_forward', action='store_true')
    parser.add_argument('--no_rate_norm', action='store_true')
    parser.add_argument('--no_attn_norm', action='store_true')
    parser.add_argument('--checkpoint_dir', default=None)
    parser.add_argument('--output_dir', default='analysis')
    parser.add_argument('--limit', type=int, default=None,
                        help='evaluate only the last N checkpoints')
    args = parser.parse_args()
    args.play = True

    config = build_config(args)
    seed_everything(config.random_seed)
    if args.max_steps is None:
        args.max_steps = 40 if args.task == 'maze' else 10000 if args.task == 'minatar' else 500

    with tf.Session() as sess:
        env = make_env(config)
        config.state_shape = (env.obs_dim,)
        agent = Agent(config, env, sess)
        checkpoint_dir = args.checkpoint_dir or agent.checkpoint_dir
        checkpoints = list_checkpoints(checkpoint_dir)
        if args.limit is not None:
            checkpoints = checkpoints[-args.limit:]
        if not checkpoints:
            raise RuntimeError('No checkpoints found in %s' % checkpoint_dir)

        rows = []
        for step, prefix in checkpoints:
            agent.saver.restore(sess, prefix)
            rewards, lengths = evaluate(agent, env, config, args.episodes, args.max_steps)
            row = {
                'checkpoint_step': step,
                'episodes': args.episodes,
                'mean_reward': float(np.mean(rewards)),
                'std_reward': float(np.std(rewards)),
                'min_reward': float(np.min(rewards)),
                'max_reward': float(np.max(rewards)),
                'mean_length': float(np.mean(lengths)),
                'std_length': float(np.std(lengths)),
                'min_length': float(np.min(lengths)),
                'max_length': float(np.max(lengths)),
            }
            rows.append(row)
            print('step=%d mean_reward=%.2f mean_length=%.1f' %
                  (step, row['mean_reward'], row['mean_length']))
        env.close()

    out_dir = Path(args.output_dir)
    stem = '%s_%s_checkpoint_eval' % (
        args.task, config.minatar_game if args.task == 'minatar' else config.env_name)
    csv_path = out_dir / (stem + '.csv')
    png_path = out_dir / (stem + '.png')
    write_csv(csv_path, rows)
    plot_rows(png_path, rows, 'Checkpoint eval: %s %s' % (args.task, args.game))
    print('[done] wrote:', os.path.abspath(csv_path))
    print('[done] wrote:', os.path.abspath(png_path))


if __name__ == '__main__':
    main()
