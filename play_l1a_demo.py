"""把 L1a（firing-rate 沉降版）AD agent 玩 5x5 迷宮的過程畫成動畫並錄成影片。

載入 SimpleGrid-L1a checkpoint（n_settle=5, dt/τ=0.5），輸出 ad_l1a_demo.mp4。
"""
import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import matplotlib.animation as animation

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
tf.logging.set_verbosity(tf.logging.ERROR)

from v0.agent import Agent
from v0.environment import Environment
from v0.History import History


class Config:
    env_name = 'SimpleGrid-L1a'
    batch_size = 32
    learning_rate = 0.00025
    learning_rate_minimum = 0.00025
    learning_rate_decay = 0.96
    learning_rate_decay_step = 50000
    memory_size = 10000
    history_length = 4
    learn_start = 500
    max_step = 30000
    test_step = 2500
    ep_start = 1.0
    ep_end = 0.1
    ep_end_t = 10000
    target_q_update_step = 200
    train_frequency = 4
    discount = 0.99
    min_reward = -1.0
    max_reward = 1.0
    double_q = False
    dueling = False
    display = False
    is_train = False
    action_repeat = 1
    random_seed = 123
    # --- L1a firing-rate 沉降（必須與訓練時一致，否則權重對不上）---
    n_layers = 2
    hidden_size = 64
    n_settle = 5
    dt_over_tau = 0.5
    r_max = None


config = Config()
ACTIONS = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT'}
N_EPISODES = 5
GRID = 5
OUT_BASE = 'ad_l1a_demo'

frames = []
solved = 0
with tf.Session() as sess:
    env = Environment(config)
    agent = Agent(config, env, sess)

    for ep in range(N_EPISODES):
        screen, reward, action, terminal = env.new_random_game()
        hist = History(config)
        for _ in range(config.history_length):
            hist.add(screen)

        start = list(env.agent_pos)
        goal = list(env.goal_pos)
        frames.append(dict(ep=ep + 1, step=0, pos=list(env.agent_pos), goal=goal,
                           action='-', reward=0.0, total=0.0, done=False, start=start))
        total = 0.0
        for t in range(40):
            a = agent.predict(hist.get(), test_ep=0.0)
            screen, reward, terminal = env.act(a, is_training=False)
            hist.add(screen)
            total += reward
            frames.append(dict(ep=ep + 1, step=t + 1, pos=list(env.agent_pos), goal=goal,
                               action=ACTIONS[a], reward=reward, total=total,
                               done=bool(terminal), start=start))
            if terminal:
                solved += 1
                for _ in range(3):
                    frames.append(frames[-1])
                break

print('[info] 收集到 %d 個畫面，%d/%d episode 抵達終點' % (len(frames), solved, N_EPISODES))

fig, ax = plt.subplots(figsize=(5.2, 5.6))


def draw(i):
    f = frames[i]
    ax.clear()

    gx, gy = f['goal']
    sx, sy = f['start']
    ax_x, ax_y = f['pos']

    ax.add_patch(Rectangle((gx - 0.5, gy - 0.5), 1, 1, color='#9be29b', zorder=1))
    ax.add_patch(Rectangle((sx - 0.5, sy - 0.5), 1, 1, color='#fff3b0', zorder=1))
    ax.text(gx, gy, 'GOAL', ha='center', va='center', fontsize=10,
            fontweight='bold', color='#1b5e20', zorder=3)

    color = '#ffb300' if f['done'] else '#1565c0'
    ax.add_patch(Circle((ax_x, ax_y), 0.32, color=color, zorder=4))

    for k in range(GRID + 1):
        ax.plot([-0.5, GRID - 0.5], [k - 0.5, k - 0.5], color='lightgray', lw=1, zorder=2)
        ax.plot([k - 0.5, k - 0.5], [-0.5, GRID - 0.5], color='lightgray', lw=1, zorder=2)

    ax.set_xlim(-0.5, GRID - 0.5)
    ax.set_ylim(GRID - 0.5, -0.5)
    ax.set_xticks(range(GRID))
    ax.set_yticks(range(GRID))
    ax.set_aspect('equal')

    tag = '  REACHED!' if f['done'] else ''
    ax.set_title('AD (L1a firing-rate, n_settle=5) - Episode %d / %d%s'
                 % (f['ep'], N_EPISODES, tag), fontsize=11, fontweight='bold')
    ax.set_xlabel('step %2d   action=%-5s   r=%+.2f   total=%+.2f'
                  % (f['step'], f['action'], f['reward'], f['total']), fontsize=10)
    return []


anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=450, blit=False)

if animation.writers.is_available('ffmpeg'):
    out = OUT_BASE + '.mp4'
    anim.save(out, writer=animation.FFMpegWriter(fps=2.2, bitrate=1800))
else:
    out = OUT_BASE + '.gif'
    anim.save(out, writer=animation.PillowWriter(fps=2))

plt.close(fig)
print('[done] 影片已存到: %s' % os.path.abspath(out))
