import os
import random
import logging
import numpy as np

class ReplayMemory:
    def __init__(self, config=None, model_dir='.'):
        self.model_dir = model_dir

        self.memory_size = getattr(config, 'memory_size', 10000)
        self.history_length = getattr(config, 'history_length', 4)
        self.batch_size = getattr(config, 'batch_size', 32)
        
        # 單一狀態的形狀：預設迷宮的 (2,)；config 可覆寫（MinAtar 為攤平後的 (400,) 等）
        self.state_shape = getattr(config, 'state_shape', (2,))

        self.actions = np.empty(self.memory_size, dtype=np.uint8)
        
        # [修改點] 注意: 我們環境的 reward 有小數點 (-0.01)，因此從 np.integer 改成 np.float32
        self.rewards = np.empty(self.memory_size, dtype=np.float32)
        
        # [修改點] 將原版的 screens 重新命名為 states，去除了 config.screen_height 的依賴
        self.states = np.empty((self.memory_size,) + self.state_shape, dtype=np.float32)
        
        # [修改點] 採用原生的 bool 而不是棄用的 np.bool
        self.terminals = np.empty(self.memory_size, dtype=bool)

        self.count = 0
        self.current = 0

        # pre-allocate prestates and poststates for minibatch
        self.prestates = np.empty((self.batch_size, self.history_length) + self.state_shape, dtype=np.float32)
        self.poststates = np.empty((self.batch_size, self.history_length) + self.state_shape, dtype=np.float32)

    def add(self, state, reward, action, terminal):
        """原為 add(self, screen, ...)，這裡把 screen 參數改名為更直觀的 state"""
        assert state.shape == self.state_shape
        # NB! state is post-state, after action and reward
        self.actions[self.current] = action
        self.rewards[self.current] = reward
        self.states[self.current, ...] = state
        self.terminals[self.current] = terminal
        self.count = max(self.count, self.current + 1)
        self.current = (self.current + 1) % self.memory_size

    def getState(self, index):
        assert self.count > 0, "replay memory is empty, use at least --random_steps 1"
        # normalize index to expected range, allows negative indexes
        index = index % self.count
        # if is not in the beginning of matrix
        if index >= self.history_length - 1:
            # use faster slicing
            return self.states[(index - (self.history_length - 1)):(index + 1), ...]
        else:
            # otherwise normalize indexes and use slower list based access
            indexes = [(index - i) % self.count for i in reversed(range(self.history_length))]
            return self.states[indexes, ...]

    def sample(self):
        # memory must include poststate, prestate and history
        assert self.count > self.history_length
        # sample random indexes
        indexes = []
        while len(indexes) < self.batch_size:
            # find random index 
            while True:
                # sample one index (ignore states wraping over)
                index = random.randint(self.history_length, self.count - 1)
                # if wraps over current pointer, then get new one
                if index >= self.current and index - self.history_length < self.current:
                    continue
                # if wraps over episode end, then get new one
                # NB! poststate (last screen) can be terminal state!
                if self.terminals[(index - self.history_length):index].any():
                    continue
                # otherwise use this index
                break
            
            # NB! having index first is fastest in C-order matrices
            self.prestates[len(indexes), ...] = self.getState(index - 1)
            self.poststates[len(indexes), ...] = self.getState(index)
            indexes.append(index)

        actions = self.actions[indexes]
        rewards = self.rewards[indexes]
        terminals = self.terminals[indexes]

        # [修改點] 移除了針對 CNN NHWC / NCHW 的 transpose 邏輯，直接回傳即可
        return self.prestates, actions, rewards, self.poststates, terminals

    def save(self):
        # [修改點] 不依賴外部 utils，直接用原生 numpy 儲存
        names = ['actions', 'rewards', 'states', 'terminals', 'prestates', 'poststates']
        arrays = [self.actions, self.rewards, self.states, self.terminals, self.prestates, self.poststates]
        
        for name, array in zip(names, arrays):
            np.save(os.path.join(self.model_dir, name + '.npy'), array)

    def load(self):
        # [修改點] 修正了原版 python 代碼中，可能只是將 numpy array 賦值給迴圈區域變數 `array`，
        # 而沒有成功複寫回 `self.XXX` 屬性的 bug。這裡使用 setattr 來確保正確覆寫。
        names = ['actions', 'rewards', 'states', 'terminals', 'prestates', 'poststates']
        
        for name in names:
            file_path = os.path.join(self.model_dir, name + '.npy')
            if os.path.exists(file_path):
                arr = np.load(file_path)
                setattr(self, name, arr)
