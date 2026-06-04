"""讓同一套 Artificial Dopamine (AD) 神經網路去玩 MinAtar（論文採用的迷你 Atari）。

用法範例：
    # 訓練 breakout（預設）
    PYTHONPATH=. ./.venv/bin/python minatar_main.py --game breakout --max_step 200000

    # 只用已訓練好的權重玩 / 評估（不再訓練）
    PYTHONPATH=. ./.venv/bin/python minatar_main.py --game breakout --play

可選遊戲：breakout / space_invaders / freeway / seaquest / asterix
"""
import argparse

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
tf.logging.set_verbosity(tf.logging.ERROR)

from v0.agent import Agent
from v0.minatar_env import MinAtarEnvironment


class Config:
    # --- 環境 / checkpoint 命名 ---
    env_name = 'MinAtar-breakout'      # 會在 build 前依 --game 覆寫
    minatar_game = 'breakout'
    env_type = 'minatar'

    # --- AD 網路結構（MinAtar 輸入較大，用比迷宮更深 / 更寬的網路）---
    n_layers = 3                       # AD cell 層數 L
    hidden_size = 128                  # 每層隱藏維度
    history_length = 4                 # 堆疊最近 4 幀
    # state_shape 會在建立環境後依 obs_dim 動態填入

    # --- 訓練超參數 ---
    batch_size = 32
    learning_rate = 0.00025
    learning_rate_minimum = 0.00025
    learning_rate_decay = 0.96
    learning_rate_decay_step = 50000
    memory_size = 100000
    learn_start = 5000
    max_step = 200000
    test_step = 10000
    ep_start = 1.0
    ep_end = 0.1
    ep_end_t = 100000
    target_q_update_step = 1000
    train_frequency = 4
    discount = 0.99
    min_reward = -1.0
    max_reward = 1.0
    double_q = True
    dueling = False
    display = False
    is_train = True
    action_repeat = 1
    random_seed = 123


def main():
    parser = argparse.ArgumentParser(description='Run the AD network on MinAtar.')
    parser.add_argument('--game', default='breakout',
                        choices=['breakout', 'space_invaders', 'freeway', 'seaquest', 'asterix'])
    parser.add_argument('--max_step', type=int, default=None,
                        help='訓練總步數（覆寫 Config.max_step）')
    parser.add_argument('--play', action='store_true',
                        help='只載入既有權重玩 / 評估，不進行訓練')
    parser.add_argument('--episodes', type=int, default=20,
                        help='--play 模式下評估的 episode 數')
    args = parser.parse_args()

    config = Config()
    config.minatar_game = args.game
    config.env_name = 'MinAtar-%s' % args.game
    if args.max_step is not None:
        config.max_step = args.max_step
    config.is_train = not args.play

    with tf.Session() as sess:
        # 1. 先建環境，拿到攤平後的觀測維度 obs_dim
        env = MinAtarEnvironment(config, game=args.game, random_seed=config.random_seed)

        # 2. 把 state_shape 寫回 config，讓 History / ReplayMemory 配置正確的緩衝區大小
        config.state_shape = (env.obs_dim,)
        print('[info] game=%s  obs_dim=%d  action_size=%d  n_layers=%d  hidden=%d'
              % (args.game, env.obs_dim, env.action_size, config.n_layers, config.hidden_size))

        # 3. 建立 AD Agent（會自動嘗試載入對應 checkpoint）
        agent = Agent(config, env, sess)

        if args.play:
            print('[info] === 評估模式：用貪婪策略玩 %d 個 episode ===' % args.episodes)
            agent.play(n_step=10000, n_episode=args.episodes, test_ep=0.0)
        else:
            print('[info] === 開始訓練 %d 步 ===' % config.max_step)
            agent.train()
            print('[info] === 訓練結束，跑幾個 episode 看表現 ===')
            agent.play(n_step=10000, n_episode=5, test_ep=0.0)


if __name__ == '__main__':
    main()
