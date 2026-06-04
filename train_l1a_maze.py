"""L1a 驗證：在 5x5 迷宮上，把 AD cell 換成 firing-rate 沉降動態後，是否還學得起來。

與原始迷宮訓練唯一差別：開啟沉降（n_settle / dt_over_tau / r_max），
其餘超參數沿用 play_demo 的設定。checkpoint 存到 SimpleGrid-L1a，
不會覆蓋既有可用的 SimpleGrid-vPaper 權重。

用法：
    PYTHONPATH=. ./.venv/bin/python train_l1a_maze.py
    PYTHONPATH=. ./.venv/bin/python train_l1a_maze.py --n_settle 1   # 對照組（等價舊版）
"""
import argparse

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
tf.logging.set_verbosity(tf.logging.ERROR)

from v0.agent import Agent
from v0.environment import Environment


class Config:
    env_name = 'SimpleGrid-L1a'
    env_type = 'custom'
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
    is_train = True
    action_repeat = 1
    random_seed = 123

    # --- L1a firing-rate 沉降（軸2）---
    n_layers = 2
    hidden_size = 64
    n_settle = 5          # 沉降微步數 K
    dt_over_tau = 0.5     # dt/τ
    r_max = None          # firing rate 上限（None=不設限）


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_settle', type=int, default=None)
    parser.add_argument('--dt_over_tau', type=float, default=None)
    parser.add_argument('--max_step', type=int, default=None)
    parser.add_argument('--env_name', default=None)
    args = parser.parse_args()

    config = Config()
    if args.n_settle is not None:
        config.n_settle = args.n_settle
    if args.dt_over_tau is not None:
        config.dt_over_tau = args.dt_over_tau
    if args.max_step is not None:
        config.max_step = args.max_step
    if args.env_name is not None:
        config.env_name = args.env_name

    print('[L1a] n_settle=%d dt_over_tau=%.3f env_name=%s'
          % (config.n_settle, config.dt_over_tau, config.env_name))

    with tf.Session() as sess:
        env = Environment(config)
        agent = Agent(config, env, sess)
        agent.train()
        print('[L1a] === 訓練結束，評估 ===')
        agent.play(n_step=100, n_episode=5, test_ep=0.0)


if __name__ == '__main__':
    main()
