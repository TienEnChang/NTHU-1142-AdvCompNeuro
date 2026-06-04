import numpy as np

class History:
    def __init__(self, config=None):
        """
        記錄過去 N 個狀態的 History 類別。
        配合現在只有 [x, y] 座標的簡單環境做出了調整。
        """
        # 嘗試從 config 讀取 history_length，如果沒有傳入則預設為 4 (DQN 預設值)
        self.history_length = getattr(config, 'history_length', 4)
        
        # 狀態形狀：預設為迷宮的 [x, y]（長度 2）；
        # 若 config 指定了 state_shape（例如 MinAtar 攤平後的 (400,)），則改用它。
        self.state_shape = getattr(config, 'state_shape', (2,))
        
        # 宣告 history 暫存空間。以目前設定來說，他的形狀會是 (4, 2)
        shape = (self.history_length,) + self.state_shape
        self.history = np.zeros(shape, dtype=np.float32)

    def add(self, state):
        """
        新增最新的一筆狀態，並將最舊的狀態往外擠
        """
        self.history[:-1] = self.history[1:]
        self.history[-1] = state

    def reset(self):
        """
        重置 History，將所有紀錄歸零
        """
        self.history *= 0

    def get(self):
        """
        回傳當前堆疊的歷史狀態。
        
        因為現在是簡單的線性狀態 (不是圖片)，我們不需要像是 CNN 那樣
        轉換通道排佈 (NHWC之類的)。直接回傳即可。
        
        如果你的 DQN 是用一般的全連接層 (Dense/Linear)，
        你可以直接在神經網路裡面把它攤平 (Flatten 變成長度 8 的向量)。
        """
        return np.copy(self.history)
