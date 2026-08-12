"""Record V1 firing-rate AD rollouts for maze, MinAtar, or CartPole."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import matplotlib
matplotlib.use('Agg')
import matplotlib.animation as animation
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
tf.logging.set_verbosity(tf.logging.ERROR)

from matplotlib.patches import Circle, Patch, Rectangle
from v1.agent import Agent
from v1.history import History
from train_eval import build_config, make_env, seed_everything

VIDEOS_DIR = Path(__file__).resolve().parent / 'videos'

try:
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    pass


def variant_label(config, lower=False):
    if getattr(config, 'model_type', 'l1b') == 'lif_ad':
        return 'lif_ad' if lower else 'LIF-AD'
    if getattr(config, 'model_type', 'l1b') == 'ad_baseline':
        return 'ad_baseline' if lower else 'AD baseline'
    if getattr(config, 'instant_relu', False):
        return 'ctrl'
    return 'l1b' if lower else 'L1b'


def save_anim(fig, anim, out_base, fps=8):
    Path(out_base).parent.mkdir(parents=True, exist_ok=True)
    if animation.writers.is_available('ffmpeg'):
        out = out_base + '.mp4'
        anim.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=1800))
    else:
        out = out_base + '.gif'
        anim.save(out, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    print('[done] saved:', os.path.abspath(out))


def record_maze(config, agent, env, episodes, max_steps, out_base):
    actions = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT'}
    frames = []
    hist = History(config)
    for ep in range(episodes):
        screen, _, _, _ = env.new_random_game()
        hist.fill(screen)
        start = list(env.agent_pos)
        goal = list(env.goal_pos)
        total = 0.0
        frames.append(dict(ep=ep + 1, step=0, pos=list(env.agent_pos), goal=goal,
                           start=start, action='-', reward=0.0, total=0.0, done=False))
        for t in range(max_steps):
            a = agent.predict(hist.get(), test_ep=0.0)
            screen, reward, terminal = env.act(a, is_training=False)
            hist.add(screen)
            total += reward
            frames.append(dict(ep=ep + 1, step=t + 1, pos=list(env.agent_pos), goal=goal,
                               start=start, action=actions[a], reward=reward,
                               total=total, done=bool(terminal)))
            if terminal:
                for _ in range(3):
                    frames.append(frames[-1])
                break

    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    grid = env.grid_size

    def draw(i):
        f = frames[i]
        ax.clear()
        gx, gy = f['goal']; sx, sy = f['start']; px, py = f['pos']
        ax.add_patch(Rectangle((gx - 0.5, gy - 0.5), 1, 1, color='#9be29b'))
        ax.add_patch(Rectangle((sx - 0.5, sy - 0.5), 1, 1, color='#fff3b0'))
        ax.text(gx, gy, 'GOAL', ha='center', va='center', fontsize=10, fontweight='bold')
        ax.add_patch(Circle((px, py), 0.32, color='#ffb300' if f['done'] else '#1565c0'))
        for k in range(grid + 1):
            ax.plot([-0.5, grid - 0.5], [k - 0.5, k - 0.5], color='lightgray', lw=1)
            ax.plot([k - 0.5, k - 0.5], [-0.5, grid - 0.5], color='lightgray', lw=1)
        ax.set_xlim(-0.5, grid - 0.5); ax.set_ylim(grid - 0.5, -0.5)
        ax.set_xticks(range(grid)); ax.set_yticks(range(grid)); ax.set_aspect('equal')
        label = variant_label(config)
        ax.set_title('V1 AD %s SimpleGrid ep %d/%d' %
                     (label, f['ep'], episodes))
        ax.set_xlabel('step %d action=%s reward=%.2f total=%.2f' %
                      (f['step'], f['action'], f['reward'], f['total']))
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=450, blit=False)
    save_anim(fig, anim, out_base, fps=2.2)


def minatar_cmap(n_channels):
    base = plt.get_cmap('tab10' if n_channels <= 10 else 'tab20')
    colors = [(0, 0, 0)] + [base(i % base.N)[:3] for i in range(n_channels)]
    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(list(range(n_channels + 2)), cmap.N)
    return cmap, norm


def to_numerical(raw_state, n_channels):
    weights = np.reshape(np.arange(n_channels) + 1, (1, 1, -1))
    return np.amax(raw_state * weights, axis=2)


def record_minatar(config, agent, env, episodes, max_steps, out_base):
    n_channels = env._state_hwc[2]
    frames = []
    for ep in range(episodes):
        screen, _, _, _ = env.new_random_game()
        hist = History(config); hist.fill(screen)
        total = 0.0
        frames.append(dict(state=env._backend.state().copy(), ep=ep + 1, step=0,
                           action='-', reward=0.0, total=0.0, done=False))
        for t in range(max_steps):
            a = agent.predict(hist.get(), test_ep=0.0)
            screen, reward, terminal = env.act(a, is_training=False)
            hist.add(screen); total += reward
            frames.append(dict(state=env._backend.state().copy(), ep=ep + 1,
                               step=t + 1, action=str(a), reward=reward,
                               total=total, done=bool(terminal)))
            if terminal:
                for _ in range(3):
                    frames.append(frames[-1])
                break

    channels = getattr(getattr(env._backend, 'env', None), 'channels', None)
    if channels:
        names = [name for name, _ in sorted(channels.items(), key=lambda kv: kv[1])]
    else:
        names = ['channel %d' % i for i in range(n_channels)]
    cmap, norm = minatar_cmap(n_channels)
    fig, ax = plt.subplots(figsize=(5.6, 5.8))
    im = ax.imshow(to_numerical(frames[0]['state'], n_channels), cmap=cmap, norm=norm)
    handles = [Patch(facecolor=cmap(i + 1), edgecolor='gray', label=names[i])
               for i in range(n_channels)]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9)
    fig.subplots_adjust(right=0.74)

    def draw(i):
        f = frames[i]
        im.set_data(to_numerical(f['state'], n_channels))
        ax.set_xticks([]); ax.set_yticks([])
        label = variant_label(config)
        ax.set_title('V1 AD %s MinAtar-%s ep %d/%d' %
                     (label, config.minatar_game, f['ep'], episodes))
        ax.set_xlabel('step %d action=%s reward=%.1f total=%.1f' %
                      (f['step'], f['action'], f['reward'], f['total']))
        return [im]

    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=120, blit=False)
    save_anim(fig, anim, out_base, fps=8)


def record_cartpole(config, episodes, max_steps, out_base):
    # Rebuild with rgb_array render mode so frames are available.
    with tf.Session() as sess:
        env = make_env(config, render_mode='rgb_array')
        config.state_shape = (env.obs_dim,)
        agent = Agent(config, env, sess)
        frames = []
        for ep in range(episodes):
            screen, _, _, _ = env.new_random_game()
            hist = History(config); hist.fill(screen)
            total = 0.0
            frames.append(dict(frame=env.render(), ep=ep + 1, step=0,
                               action='-', reward=0.0, total=0.0, done=False))
            for t in range(max_steps):
                a = agent.predict(hist.get(), test_ep=0.0)
                screen, reward, terminal = env.act(a, is_training=False)
                hist.add(screen); total += reward
                frames.append(dict(frame=env.render(), ep=ep + 1, step=t + 1,
                                   action=str(a), reward=reward, total=total,
                                   done=bool(terminal)))
                if terminal:
                    for _ in range(3):
                        frames.append(frames[-1])
                    break
        env.close()

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    im = ax.imshow(frames[0]['frame'])
    ax.axis('off')

    def draw(i):
        f = frames[i]
        im.set_data(f['frame'])
        label = variant_label(config)
        ax.set_title('V1 AD %s CartPole ep %d/%d step %d total %.1f' %
                     (label, f['ep'], episodes, f['step'], f['total']))
        return [im]

    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=50, blit=False)
    save_anim(fig, anim, out_base, fps=20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['maze', 'minatar', 'cartpole'], required=True)
    parser.add_argument('--model_type', choices=['l1b', 'lif_ad', 'ad_baseline'],
                        default='l1b')
    parser.add_argument('--game', default='breakout',
                        choices=['breakout', 'space_invaders', 'freeway', 'seaquest', 'asterix'])
    parser.add_argument('--env_name', default=None)
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--max_steps', type=int, default=None)
    parser.add_argument('--context_size', type=int, default=None)
    parser.add_argument('--instant_relu', action='store_true')
    parser.add_argument('--dt_over_tau', type=float, default=None)
    parser.add_argument('--lif_k', type=int, default=None)
    parser.add_argument('--lif_r', type=float, default=None)
    parser.add_argument('--lif_dk_over_tau', type=float, default=None)
    parser.add_argument('--lif_v_th', type=float, default=None)
    parser.add_argument('--lif_v_reset', type=float, default=None)
    parser.add_argument('--lif_surrogate_scale', type=float, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--learn_start', type=int, default=None)
    parser.add_argument('--memory_size', type=int, default=None)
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
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    args.play = True
    config = build_config(args)
    seed_everything(config.random_seed)
    if args.max_steps is None:
        args.max_steps = 40 if args.task == 'maze' else 300 if args.task == 'minatar' else 500
    if args.output is not None:
        requested = Path(os.path.splitext(args.output)[0])
        out_base = requested if requested.is_absolute() else VIDEOS_DIR / requested
    else:
        suffix = variant_label(config, lower=True)
        filename = 'v1_%s_%s_demo' % (
            args.task, config.minatar_game if args.task == 'minatar' else suffix)
        out_base = VIDEOS_DIR / filename
    out_base = str(out_base)

    if args.task == 'cartpole':
        record_cartpole(config, args.episodes, args.max_steps, out_base)
        return

    with tf.Session() as sess:
        env = make_env(config)
        config.state_shape = (env.obs_dim,)
        agent = Agent(config, env, sess)
        if args.task == 'maze':
            record_maze(config, agent, env, args.episodes, args.max_steps, out_base)
        else:
            record_minatar(config, agent, env, args.episodes, args.max_steps, out_base)
        env.close()


if __name__ == '__main__':
    main()
