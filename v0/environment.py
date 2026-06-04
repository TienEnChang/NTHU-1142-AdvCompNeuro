import numpy as np
import random

class Environment(object):
    def __init__(self, config=None):
        """
        初始化 5x5 取代視覺畫面的簡單迷宮環境
        """
        self.grid_size = 5
        self.action_space_n = 4  # 0: 上, 1: 下, 2: 左, 3: 右
        
        # 設定起點與終點
        self.start_pos = [0, 0]
        self.goal_pos = [self.grid_size - 1, self.grid_size - 1]
        
        self.agent_pos = list(self.start_pos)
        self.reward = 0
        self.terminal = True
        
    def reset(self):
        """重置環境到初始狀態"""
        self.agent_pos = list(self.start_pos)
        self.reward = 0
        self.terminal = False
        return self._get_state()
        
    def new_game(self, from_random_game=False):
        """兼容原版參考代碼的方法"""
        self.reset()
        # 原版預期回傳: state, reward, 0 (對應原先不知道的變數), terminal
        return self._get_state(), 0, 0, self.terminal

    def new_random_game(self):
        """隨機起始位置的新遊戲"""
        self.reset()
        self.agent_pos = [random.randint(0, self.grid_size - 1), 
                          random.randint(0, self.grid_size - 1)]
        return self._get_state(), 0, 0, self.terminal

    def _get_state(self):
        # [極度關鍵修正] 正規化 Normalization
        # 原始的 0~4 坐標數值都會是「正數」！這會導致神經網路在訓練早期發生「Dead ReLU」效應 (神經元全面假死)。
        # 神經元一但因權重過低而完全不活化，輸出就會卡死變成常數。
        # 透過將 0~4 的範圍轉換到 -1.0 ~ 1.0 之間，可以徹底確保大腦神經網路的敏感與活性！
        raw_state = np.array(self.agent_pos, dtype=np.float32)
        return (raw_state / 2.0) - 1.0

    def _step(self, action):
        """執行一步動作 (核心邏輯)"""
        if self.terminal:
            return
            
        x, y = self.agent_pos
        
        # 迷宮座標以左上角為 (0,0)
        # 動作定義: 0: 上, 1: 下, 2: 左, 3: 右
        if action == 0 and y > 0:
            y -= 1
        elif action == 1 and y < self.grid_size - 1:
            y += 1
        elif action == 2 and x > 0:
            x -= 1
        elif action == 3 and x < self.grid_size - 1:
            x += 1
            
        self.agent_pos = [x, y]
        
        # 判斷是否抵達目標 (終點)
        if self.agent_pos == self.goal_pos:
            self.reward = 1.0        # 抵達終點給予正向獎勵
            self.terminal = True
        else:
            self.reward = -0.01      # 每走一步給予小負數懲罰，鼓勵盡快到達
            self.terminal = False
            
    def _random_step(self):
        """隨機執行一個動作"""
        action = random.randint(0, self.action_space_n - 1)
        self._step(action)

    def act(self, action, is_training=True):
        """外部呼叫的主方法"""
        self._step(action)
        return self.state

    @property
    def action_size(self):
        return self.action_space_n

    @property
    def state(self):
        """兼容屬性調用，回傳 (state, reward, terminal)"""
        return self._get_state(), self.reward, self.terminal

    def render(self):
        """在終端機簡單印出迷宮狀況進行 Debug 用"""
        grid = np.full((self.grid_size, self.grid_size), '.')
        grid[self.goal_pos[1], self.goal_pos[0]] = 'G'
        grid[self.agent_pos[1], self.agent_pos[0]] = 'A'
        
        print("\n--- 迷宮狀態 ---")
        for row in grid:
            print(" ".join(row))
        print("----------------\n")
