import random

import numpy as np


class SequenceReplayMemory(object):
    """Replay buffer that samples contiguous context windows.

    For a transition at index i, prestate is states[i-history_length:i]
    ending at s_t, and poststate is states[i-history_length+1:i+1]
    ending at s_{t+1}. Windows that cross terminal states are skipped.
    """

    def __init__(self, config=None):
        self.memory_size = getattr(config, 'memory_size', 100000)
        self.history_length = getattr(config, 'history_length', 11)
        self.batch_size = getattr(config, 'batch_size', 64)
        self.state_shape = getattr(config, 'state_shape', (2,))

        self.actions = np.empty(self.memory_size, dtype=np.uint8)
        self.rewards = np.empty(self.memory_size, dtype=np.float32)
        self.states = np.empty(
            (self.memory_size,) + self.state_shape, dtype=np.float32)
        self.terminals = np.empty(self.memory_size, dtype=bool)

        self.count = 0
        self.current = 0
        self.prestates = np.empty(
            (self.batch_size, self.history_length) + self.state_shape,
            dtype=np.float32)
        self.poststates = np.empty_like(self.prestates)

    def add(self, state, reward, action, terminal):
        assert state.shape == self.state_shape
        self.actions[self.current] = action
        self.rewards[self.current] = reward
        self.states[self.current, ...] = state
        self.terminals[self.current] = terminal
        self.count = max(self.count, self.current + 1)
        self.current = (self.current + 1) % self.memory_size

    def get_state(self, index):
        index = index % self.count
        if index >= self.history_length - 1:
            return self.states[(index - (self.history_length - 1)):(index + 1), ...]
        indexes = [(index - i) % self.count
                   for i in reversed(range(self.history_length))]
        return self.states[indexes, ...]

    def sample(self):
        assert self.count > self.history_length
        indexes = []
        while len(indexes) < self.batch_size:
            while True:
                index = random.randint(self.history_length, self.count - 1)
                if index >= self.current and index - self.history_length < self.current:
                    continue
                if self.terminals[(index - self.history_length):index].any():
                    continue
                break
            row = len(indexes)
            self.prestates[row, ...] = self.get_state(index - 1)
            self.poststates[row, ...] = self.get_state(index)
            indexes.append(index)

        return (self.prestates, self.actions[indexes], self.rewards[indexes],
                self.poststates, self.terminals[indexes])
