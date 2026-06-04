"""用 matplotlib 把 AD agent 玩 MinAtar 的過程畫成動畫並錄成影片。

會載入 checkpoints/MinAtar-<game>/... 的權重，用貪婪策略 roll-out，
把每一幀 MinAtar 的 10x10xC 畫面（依 channel 上色）錄成 mp4。

用法：
    PYTHONPATH=. ./.venv/bin/python play_minatar_demo.py --game breakout --episodes 3
輸出：ad_minatar_<game>.mp4（無 ffmpeg 則退回 .gif）
"""
import os
import argparse
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.animation as animation

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
tf.logging.set_verbosity(tf.logging.ERROR)

from v0.agent import Agent
from v0.minatar_env import MinAtarEnvironment
from v0.History import History
from minatar_main import Config


def build_cmap(n_channels):
    """背景黑色 + n_channels 個「明亮且彼此區分」的顏色。

    注意：不能用 cubehelix 的最低端取色，因為那端接近純黑，會讓 channel 0
    （breakout 的 paddle 擋板）跟黑背景融在一起看不見。改用 tab10 / tab20
    這種離散明亮配色，每個 channel 都清楚可見。
    """
    if n_channels <= 10:
        base = plt.get_cmap('tab10')
        palette = [base(i)[:3] for i in range(n_channels)]
    else:
        base = plt.get_cmap('tab20')
        palette = [base(i % 20)[:3] for i in range(n_channels)]
    colors = [(0, 0, 0)] + palette
    cmap = mcolors.ListedColormap(colors)
    bounds = list(range(n_channels + 2))
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    return cmap, norm


def to_numerical(raw_state, n_channels):
    """(10,10,C) bool -> (10,10) 每格取「最高 index 的 active channel + 1」，無則 0。"""
    weights = np.reshape(np.arange(n_channels) + 1, (1, 1, -1))
    return np.amax(raw_state * weights, axis=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--game', default='breakout',
                        choices=['breakout', 'space_invaders', 'freeway', 'seaquest', 'asterix'])
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--max_steps', type=int, default=300,
                        help='每個 episode 最多錄幾步，避免影片太長')
    args = parser.parse_args()

    config = Config()
    config.minatar_game = args.game
    config.env_name = 'MinAtar-%s' % args.game
    config.is_train = False

    frames = []   # dict(state, ep, step, action, reward, total, done)
    actions_map = None

    with tf.Session() as sess:
        env = MinAtarEnvironment(config, game=args.game)
        config.state_shape = (env.obs_dim,)
        n_channels = env._state_hwc[2]
        agent = Agent(config, env, sess)        # 自動載入 checkpoint

        for ep in range(args.episodes):
            screen, reward, action, terminal = env.new_random_game()
            hist = History(config)
            for _ in range(config.history_length):
                hist.add(screen)

            raw0 = env._backend.state().copy()
            frames.append(dict(state=raw0, ep=ep + 1, step=0, action='-',
                               reward=0.0, total=0.0, done=False))
            total = 0.0
            for t in range(args.max_steps):
                a = agent.predict(hist.get(), test_ep=0.0)
                screen, reward, terminal = env.act(a, is_training=False)
                hist.add(screen)
                total += reward
                frames.append(dict(state=env._backend.state().copy(), ep=ep + 1,
                                   step=t + 1, action=str(a), reward=reward,
                                   total=total, done=bool(terminal)))
                if terminal:
                    for _ in range(3):
                        frames.append(frames[-1])
                    break

    total_pts = sum(f['reward'] for f in frames if isinstance(f['reward'], (int, float)))
    print('[info] 收集到 %d 幀，共 %d episode' % (len(frames), args.episodes))

    # 取得每個 channel 的名稱（例如 breakout: paddle/ball/trail/brick）做圖例
    channels = getattr(getattr(env, '_backend', None), 'env', None)
    channels = getattr(channels, 'channels', None)
    if channels:
        ch_names = [name for name, _ in sorted(channels.items(), key=lambda kv: kv[1])]
    else:
        ch_names = ['channel %d' % i for i in range(n_channels)]

    cmap, norm = build_cmap(n_channels)
    fig, ax = plt.subplots(figsize=(5.6, 5.8))
    im = ax.imshow(to_numerical(frames[0]['state'], n_channels), cmap=cmap, norm=norm)

    # 顏色圖例：color index i+1 對應第 i 個 channel
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=cmap(i + 1), edgecolor='gray', label=ch_names[i])
                      for i in range(n_channels)]
    ax.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1.01, 1.0),
              fontsize=9, framealpha=0.9, title='channels')
    fig.subplots_adjust(right=0.74)   # 右側留空間給圖例，避免被裁掉

    def draw(i):
        f = frames[i]
        im.set_data(to_numerical(f['state'], n_channels))
        ax.set_xticks([]); ax.set_yticks([])
        tag = '  GAME OVER' if f['done'] else ''
        ax.set_title('AD on MinAtar-%s  -  Episode %d/%d%s'
                     % (args.game, f['ep'], args.episodes, tag),
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('step %3d   action=%-2s   r=%+.1f   episode total=%+.1f'
                      % (f['step'], f['action'], f['reward'], f['total']), fontsize=10)
        return [im]

    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=120, blit=False)

    out_base = 'ad_minatar_%s' % args.game
    if animation.writers.is_available('ffmpeg'):
        out = out_base + '.mp4'
        anim.save(out, writer=animation.FFMpegWriter(fps=8, bitrate=1800))
    else:
        out = out_base + '.gif'
        anim.save(out, writer=animation.PillowWriter(fps=8))

    plt.close(fig)
    print('[done] 影片已存到: %s' % os.path.abspath(out))


if __name__ == '__main__':
    main()
