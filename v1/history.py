import numpy as np


class History(object):
    def __init__(self, config=None):
        self.history_length = getattr(config, 'history_length', 11)
        self.state_shape = getattr(config, 'state_shape', (2,))
        self.history = np.zeros(
            (self.history_length,) + self.state_shape,
            dtype=np.float32)

    def add(self, state):
        self.history[:-1] = self.history[1:]
        self.history[-1] = state

    def fill(self, state):
        for _ in range(self.history_length):
            self.add(state)

    def reset(self):
        self.history *= 0

    def get(self):
        return np.copy(self.history)
