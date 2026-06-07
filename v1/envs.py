import random

import numpy as np


class SimpleGridEnvironment(object):
    def __init__(self, config=None):
        self.grid_size = 5
        self.action_space_n = 4
        self.max_episode_steps = getattr(config, 'max_episode_steps', 40)
        self.random_seed = getattr(config, 'random_seed', None)
        self._random = random.Random(self.random_seed)
        self.start_pos = [0, 0]
        self.goal_pos = [self.grid_size - 1, self.grid_size - 1]
        self.agent_pos = list(self.start_pos)
        self.episode_steps = 0
        self.reward = 0.0
        self.terminal = True
        self.obs_dim = 2
        self.state_shape = (2,)

    def reset(self):
        self.agent_pos = list(self.start_pos)
        self.episode_steps = 0
        self.reward = 0.0
        self.terminal = False
        return self._get_state()

    def new_game(self, from_random_game=False):
        self.reset()
        return self._get_state(), 0.0, 0, self.terminal

    def new_random_game(self):
        self.reset()
        while True:
            self.agent_pos = [
                self._random.randint(0, self.grid_size - 1),
                self._random.randint(0, self.grid_size - 1),
            ]
            if self.agent_pos != self.goal_pos:
                break
        return self._get_state(), 0.0, 0, self.terminal

    def _get_state(self):
        raw_state = np.array(self.agent_pos, dtype=np.float32)
        return (raw_state / 2.0) - 1.0

    def act(self, action, is_training=True):
        if not self.terminal:
            self.episode_steps += 1
            x, y = self.agent_pos
            if action == 0 and y > 0:
                y -= 1
            elif action == 1 and y < self.grid_size - 1:
                y += 1
            elif action == 2 and x > 0:
                x -= 1
            elif action == 3 and x < self.grid_size - 1:
                x += 1
            self.agent_pos = [x, y]
            if self.agent_pos == self.goal_pos:
                self.reward = 1.0
                self.terminal = True
            else:
                self.reward = -0.01
                self.terminal = self.episode_steps >= self.max_episode_steps
        return self.state

    @property
    def action_size(self):
        return self.action_space_n

    @property
    def state(self):
        return self._get_state(), self.reward, self.terminal

    def render(self):
        grid = np.full((self.grid_size, self.grid_size), '.')
        grid[self.goal_pos[1], self.goal_pos[0]] = 'G'
        grid[self.agent_pos[1], self.agent_pos[0]] = 'A'
        print('\n'.join(' '.join(row) for row in grid))

    def close(self):
        pass


class MinAtarEnvironment(object):
    def __init__(self, config=None, game=None, sticky_action_prob=0.1,
                 random_seed=None):
        from minatar import Environment as MinAtarBackend
        if game is None:
            game = getattr(config, 'minatar_game', 'breakout')
        self.game_name = game
        self.max_episode_steps = getattr(config, 'max_episode_steps', 10000)
        self._backend = MinAtarBackend(game, sticky_action_prob=sticky_action_prob)
        if random_seed is not None:
            self._backend.seed(int(random_seed))
        h, w, c = self._backend.state_shape()
        self._state_hwc = (h, w, c)
        self.obs_dim = int(h * w * c)
        self.state_shape = (self.obs_dim,)
        self.action_space_n = self._backend.num_actions()
        self.episode_steps = 0
        self.reward = 0.0
        self.terminal = True

    def _get_state(self):
        return self._backend.state().astype(np.float32).reshape(-1)

    def reset(self):
        self._backend.reset()
        self.episode_steps = 0
        self.reward = 0.0
        self.terminal = False
        return self._get_state()

    def new_game(self, from_random_game=False):
        self.reset()
        return self._get_state(), 0.0, 0, self.terminal

    def new_random_game(self):
        return self.new_game()

    def act(self, action, is_training=True):
        self.episode_steps += 1
        reward, done = self._backend.act(int(action))
        self.reward = float(reward)
        self.terminal = bool(
            done or self.episode_steps >= self.max_episode_steps)
        return self.state

    @property
    def action_size(self):
        return self.action_space_n

    @property
    def state(self):
        return self._get_state(), self.reward, self.terminal

    def render(self):
        s = self._backend.state()
        print('[MinAtar %s] nonzero=%s reward=%.2f terminal=%s' % (
            self.game_name, s.reshape(-1, s.shape[-1]).sum(axis=0).tolist(),
            self.reward, self.terminal))

    def close(self):
        pass


class CartPoleEnvironment(object):
    def __init__(self, config=None, env_id='CartPole-v1', random_seed=None,
                 render_mode=None):
        try:
            import gymnasium as gym
            self._gym_api = 'gymnasium'
        except ImportError as exc:
            raise ImportError(
                'CartPoleEnvironment requires gymnasium[classic-control]') from exc

        self.env_id = env_id
        self.random_seed = random_seed
        self._reset_count = 0
        make_kwargs = {}
        if render_mode is not None:
            make_kwargs['render_mode'] = render_mode
        self._backend = gym.make(env_id, **make_kwargs)
        self.obs_dim = int(np.prod(self._backend.observation_space.shape))
        self.state_shape = (self.obs_dim,)
        self.action_space_n = int(self._backend.action_space.n)
        self.normalize_obs = getattr(config, 'normalize_obs', True)
        self.obs_clip = float(getattr(config, 'obs_clip', 1.0))
        self.obs_scale = np.array([4.8, 5.0, 0.418, 5.0], dtype=np.float32)
        self.reward = 0.0
        self.terminal = True
        self._last_obs = np.zeros(self.state_shape, dtype=np.float32)

    def _normalize(self, obs):
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self.normalize_obs:
            obs = np.clip(obs / self.obs_scale, -self.obs_clip, self.obs_clip)
        return obs.astype(np.float32)

    def reset(self):
        seed = None
        if self.random_seed is not None:
            seed = int(self.random_seed) + self._reset_count
            self._reset_count += 1
        obs, _info = self._backend.reset(seed=seed)
        self.reward = 0.0
        self.terminal = False
        self._last_obs = self._normalize(obs)
        return self._last_obs

    def new_game(self, from_random_game=False):
        state = self.reset()
        return state, 0.0, 0, self.terminal

    def new_random_game(self):
        return self.new_game()

    def act(self, action, is_training=True):
        obs, reward, terminated, truncated, _info = self._backend.step(int(action))
        self.reward = float(reward)
        self.terminal = bool(terminated or truncated)
        self._last_obs = self._normalize(obs)
        return self.state

    @property
    def action_size(self):
        return self.action_space_n

    @property
    def state(self):
        return self._last_obs, self.reward, self.terminal

    def render(self):
        return self._backend.render()

    def close(self):
        self._backend.close()
