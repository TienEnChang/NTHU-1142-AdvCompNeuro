import numpy as np
from minatar import Environment as MinAtarBackend


class MinAtarEnvironment(object):
    """把 MinAtar 包成跟 v0/environment.py 一樣的介面，讓同一套 AD Agent 可以直接玩。

    MinAtar 原生狀態是 (10, 10, C) 的 bool 影像（C = 該遊戲的 channel 數）。
    這裡把它攤平成長度 obs_dim = 10*10*C 的 float32 向量，
    這樣 Agent 的全連接 AD cell 就能直接吃（History / ReplayMemory 也用 state_shape=(obs_dim,)）。

    對外提供的介面與迷宮 Environment 完全一致：
        new_game() / new_random_game() -> (state, reward, action, terminal)
        act(action, is_training)       -> (state, reward, terminal)
        state (property)               -> (state, reward, terminal)
        action_size (property)
        obs_dim (attribute)            -> build_dqn 用來決定 placeholder 維度
    """

    def __init__(self, config=None, game=None, sticky_action_prob=0.1, random_seed=None):
        # 遊戲名稱優先順序：明確參數 > config.minatar_game > 預設 breakout
        if game is None:
            game = getattr(config, 'minatar_game', 'breakout')
        self.game_name = game

        # MinAtar 的 Environment 不吃 random_seed 參數，這裡保留介面但忽略它
        self._backend = MinAtarBackend(
            game,
            sticky_action_prob=sticky_action_prob,
        )

        h, w, c = self._backend.state_shape()       # 通常 (10, 10, C)
        self._state_hwc = (h, w, c)
        self.obs_dim = int(h * w * c)               # 攤平後的觀測維度
        self.action_space_n = self._backend.num_actions()

        self.reward = 0.0
        self.terminal = True

    # ---------- 與 v0 Environment 對齊的方法 ----------
    def _get_state(self):
        """回傳攤平後、float32 的觀測向量，長度 obs_dim。"""
        s = self._backend.state()                   # (10, 10, C) bool
        return s.astype(np.float32).reshape(-1)

    def reset(self):
        self._backend.reset()
        self.reward = 0.0
        self.terminal = False
        return self._get_state()

    def new_game(self, from_random_game=False):
        self.reset()
        return self._get_state(), 0.0, 0, self.terminal

    def new_random_game(self):
        # MinAtar 的 reset 已含隨機性（球 / 敵人初始狀態），直接沿用即可
        return self.new_game()

    def act(self, action, is_training=True):
        reward, done = self._backend.act(action)
        self.reward = float(reward)
        self.terminal = bool(done)
        return self.state

    @property
    def action_size(self):
        return self.action_space_n

    @property
    def state(self):
        return self._get_state(), self.reward, self.terminal

    def render(self):
        # 文字模式簡易顯示：印出各 channel 的非零數量，純 debug 用
        s = self._backend.state()
        print('[MinAtar %s] channels nonzero: %s, reward=%.2f, terminal=%s'
              % (self.game_name, s.reshape(-1, s.shape[-1]).sum(axis=0).tolist(),
                 self.reward, self.terminal))
