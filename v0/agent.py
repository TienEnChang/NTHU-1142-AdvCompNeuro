from __future__ import print_function
import os
import time
import random
import numpy as np
from tqdm import tqdm
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

from v0.base import BaseModel
from v0.History import History
from v0.replay_memory import ReplayMemory
# 移除了 conv2d，因為已經簡化為純全連接層網路 (MLP)
from v0.ops import linear, clipped_error
from v0.utils import get_time, save_pkl, load_pkl

def attention_ad_cell(x, hidden_features, out_features, name='ad_cell',
                      n_settle=1, dt_over_tau=1.0, r_max=None):
    """論文 (Guan et al., NeurIPS 2024) AD cell + L1a firing-rate 沉降動態。

        drive    = W_in · x            （突觸輸入電流，pre-activation）
        firing rate r 依 leaky-integrator 沉降：  τ dr/dt = -r + f(drive)
        以 Euler 離散化、跑 n_settle 個微步逼近 fixed point；f = ReLU（rate≥0）。
        h        = r（沉降後）
        Q̂(s,a)  = tanh( W_att · x )ᵀ · h

    其中 x = concat([h[l-1]_t, h[l+1]_{t-1}])。

    [軸1 vs 軸2] 這裡的沉降迴圈 k=1..n_settle 是「軸2」（同一層、同一時刻內，
    firing rate 從 0 暖機爬升的過程），與「軸1」的層數無關。
    [梯度] 只讓最後一個沉降微步可導，前面 n_settle-1 步用 stop_gradient 凍住，
    避免對 ODE 解算器做 BPTT；每一層仍各自保有自己的梯度與 TD error（軸1不受影響）。

    向後相容：n_settle=1 且 dt_over_tau=1.0 時，r = f(drive) = relu(W_in·x)，
    與原本的瞬間 ReLU cell 完全等價。
    """
    with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
        # 1. 突觸輸入電流（不先過 ReLU，留到沉降迴圈內逐步施加）
        drive, _, _ = linear(x, hidden_features, activation_fn=None, name='fc_h')
        f_drive = tf.nn.relu(drive)                 # f(drive)：目標 firing rate（≥0）
        if r_max is not None:
            f_drive = tf.minimum(f_drive, float(r_max))   # 可選 firing rate 上限，防爆

        # 2. 沉降：r ← r + (dt/τ)(-r + f(drive))，從 r=0 爬升 n_settle 步
        r = tf.zeros_like(f_drive)
        for k in range(n_settle):
            r = r + dt_over_tau * (-r + f_drive)
            if k < n_settle - 1:
                # 凍住中間步：梯度只會穿過「最後一步」對權重的依賴（軸2截斷）
                r = tf.stop_gradient(r)
        h = r

        # 3. tanh attention weight layer（讀出突觸權重，非 firing rate，維持不變）
        att, _, _ = linear(x, out_features * hidden_features, name='fc_att')
        att = tf.nn.tanh(att)
        batch_size = tf.shape(x)[0]
        att = tf.reshape(att, [batch_size, out_features, hidden_features])  # [B, A, H]

        # 4. Q̂(s,a) = tanh(W_att·x)ᵀ · h
        h_ext = tf.expand_dims(h, -1)        # [B, H, 1]
        y = tf.matmul(att, h_ext)            # [B, A, 1]
        y = tf.squeeze(y, [-1])              # [B, A]

        return h, y


class Agent(BaseModel):
  def __init__(self, config, environment, sess):
    super(Agent, self).__init__(config)
    self.sess = sess
    self.weight_dir = 'weights'

    self.env = environment
    self.history = History(self.config)
    self.memory = ReplayMemory(self.config, self.model_dir)

    with tf.variable_scope('step'):
      self.step_op = tf.Variable(0, trainable=False, name='step')
      self.step_input = tf.placeholder('int32', None, name='step_input')
      self.step_assign_op = self.step_op.assign(self.step_input)

    self.build_dqn()

  def train(self):
    start_step = self.step_op.eval()
    start_time = time.time()

    num_game, self.update_count, ep_reward = 0, 0, 0.
    total_reward, self.total_loss, self.total_q = 0., 0., 0.
    max_avg_ep_reward = 0
    ep_rewards, actions = [], []

    # 這裡的 screen 其實對應現在單純的座標 state
    screen, reward, action, terminal = self.env.new_random_game()

    for _ in range(self.history_length):
      self.history.add(screen)

    for self.step in tqdm(range(start_step, self.max_step), ncols=70, initial=start_step):
      if self.step == self.learn_start:
        num_game, self.update_count, ep_reward = 0, 0, 0.
        total_reward, self.total_loss, self.total_q = 0., 0., 0.
        ep_rewards, actions = [], []

      # 1. predict
      action = self.predict(self.history.get())
      # 2. act
      screen, reward, terminal = self.env.act(action, is_training=True)
      # 3. observe
      self.observe(screen, reward, action, terminal)

      # [修復] 計算整場總得分時，terminal 當下的 reward (此時為走到終點的 +1.0) 必須加進去！
      ep_reward += reward

      if terminal:
        screen, reward, action, terminal = self.env.new_random_game()
        
        # [洗白歷史區] 每當到達終點重新開始遊戲時，千萬要用新的起點把歷史暫存 4 次填滿
        # 否則神經網路的輸入畫面會變成「上局終點的殘影 + 這局新起點」這種鬼畜瞬間移動軌跡，大腦會錯亂！
        for _ in range(self.history_length):
          self.history.add(screen)

        num_game += 1
        ep_rewards.append(ep_reward)
        ep_reward = 0.

      actions.append(action)
      total_reward += reward

      if self.step >= self.learn_start:
        if self.step % self.test_step == self.test_step - 1:
          avg_reward = total_reward / self.test_step
          avg_loss = self.total_loss / self.update_count
          avg_q = self.total_q / self.update_count

          try:
            max_ep_reward = np.max(ep_rewards)
            min_ep_reward = np.min(ep_rewards)
            avg_ep_reward = np.mean(ep_rewards)
          except:
            max_ep_reward, min_ep_reward, avg_ep_reward = 0, 0, 0

          print('\navg_r: %.4f, avg_l: %.6f, avg_q: %3.6f, avg_ep_r: %.4f, max_ep_r: %.4f, min_ep_r: %.4f, # game: %d' \
              % (avg_reward, avg_loss, avg_q, avg_ep_reward, max_ep_reward, min_ep_reward, num_game))

          if max_avg_ep_reward * 0.9 <= avg_ep_reward:
            self.step_assign_op.eval({self.step_input: self.step + 1})
            self.save_model(self.step + 1)

            max_avg_ep_reward = max(max_avg_ep_reward, avg_ep_reward)

          if self.step > 180:
            self.inject_summary({
                'average.reward': avg_reward,
                'average.loss': avg_loss,
                'average.q': avg_q,
                'episode.max reward': max_ep_reward,
                'episode.min reward': min_ep_reward,
                'episode.avg reward': avg_ep_reward,
                'episode.num of game': num_game,
                'episode.rewards': ep_rewards,
                'episode.actions': actions,
                'training.learning_rate': self.learning_rate_op.eval({self.learning_rate_step: self.step}),
              }, self.step)

          num_game = 0
          total_reward = 0.
          self.total_loss = 0.
          self.total_q = 0.
          self.update_count = 0
          ep_reward = 0.
          ep_rewards = []
          actions = []

  def predict(self, s_t, test_ep=None):
    # 修正原本 test_ep 面臨 0.0 會被 or 語法誤判成 False 而忽視的 Python 邏輯地雷
    if test_ep is not None:
      ep = test_ep
    else:
      ep = self.ep_end + max(0., (self.ep_start - self.ep_end)
          * (self.ep_end_t - max(0., self.step - self.learn_start)) / self.ep_end_t)

    if random.random() < ep:
      action = random.randrange(self.env.action_size)
    else:
      action = self.q_action.eval({self.s_t: [s_t]})[0]

    return action

  def observe(self, screen, reward, action, terminal):
    # 這裡的 reward 可以透過 config 的 min_reward 和 max_reward 進行裁切
    # 由於我們只有 1.0 或是 -0.01，建議可以將 config 裡面的 clipping 設寬鬆一點(-1.0, 1.0)
    reward = max(self.min_reward, min(self.max_reward, reward))

    self.history.add(screen)
    self.memory.add(screen, reward, action, terminal)

    if self.step > self.learn_start:
      if self.step % self.train_frequency == 0:
        self.q_learning_mini_batch()

      if self.step % self.target_q_update_step == self.target_q_update_step - 1:
        self.update_target_q_network()

  def q_learning_mini_batch(self):
    if self.memory.count < self.history_length:
      return
    else:
      s_t, action, reward, s_t_plus_1, terminal = self.memory.sample()

    terminal = np.array(terminal) + 0.
    reward = np.array(reward)

    # 取得「每一層」在 s_{t+1} 的 target-network Q（list 長度 L，每個 [batch, action_size]）
    q_t_plus_1_layers = self.sess.run(self.target_q_layers, {self.target_s_t: s_t_plus_1})

    feed_dict = {
      self.action: action,
      self.s_t: s_t,
      self.learning_rate_step: self.step,
    }

    if self.double_q:
      # Per-layer Double Q：每層各自用 online 網路選動作，再用 target 網路評估該動作
      q_t_plus_1_online = self.sess.run(self.q_layers, {self.s_t: s_t_plus_1})
      for l in range(len(self.target_q_t_layers)):
        best_a = np.argmax(q_t_plus_1_online[l], axis=1)
        double_q = q_t_plus_1_layers[l][np.arange(len(best_a)), best_a]
        feed_dict[self.target_q_t_layers[l]] = (1. - terminal) * self.discount * double_q + reward
    else:
      # 每層各自取自己 target Q 的 max（分散式 TD target Y[l]）
      for l in range(len(self.target_q_t_layers)):
        max_q = np.max(q_t_plus_1_layers[l], axis=1)
        feed_dict[self.target_q_t_layers[l]] = (1. - terminal) * self.discount * max_q + reward

    _, q_t, loss, summary_str = self.sess.run(
        [self.optim, self.q, self.loss, self.q_summary], feed_dict)

    self.writer.add_summary(summary_str, self.step)
    self.total_loss += loss
    self.total_q += q_t.mean()
    self.update_count += 1

  def build_dqn(self):
    self.w = {}
    self.t_w = {}

    # 層數 / 隱藏維度 / 觀測維度都可由 config / env 覆寫（預設維持迷宮的設定）
    L = getattr(self.config, 'n_layers', 2)
    hidden_features = getattr(self.config, 'hidden_size', 64)
    obs_dim = getattr(self.env, 'obs_dim', 2)   # 迷宮=2；MinAtar breakout=400
    action_size = self.env.action_size

    # [L1a] firing-rate 沉降動態參數（軸2）。預設 n_settle=1 / dt_over_tau=1.0，
    # 此時 cell 等價於原本的瞬間 ReLU，行為與舊版完全相同（向後相容）。
    n_settle = getattr(self.config, 'n_settle', 1)
    dt_over_tau = getattr(self.config, 'dt_over_tau', 1.0)
    r_max = getattr(self.config, 'r_max', None)
    cell_kw = dict(n_settle=n_settle, dt_over_tau=dt_over_tau, r_max=r_max)

    # ---------------- 改變點：Training Network ----------------
    with tf.variable_scope('prediction'):
      # [批次, 歷史深度(如4), 觀測維度(迷宮=2, MinAtar=400...)]
      self.s_t = tf.placeholder('float32', [None, self.history_length, obs_dim], name='s_t')
      batch_size = tf.shape(self.s_t)[0]
      
      h_prev = [tf.zeros([batch_size, hidden_features]) for _ in range(L + 2)]
      final_Q_values = []
      
      for t in range(self.history_length):
        s_t_current = self.s_t[:, t, :]
        h_current = [None] * (L + 2)
        h_current[0] = s_t_current
        h_current[L+1] = tf.zeros([batch_size, hidden_features])
        
        Q_t = []
        for l in range(1, L + 1):
          # x = concat(h_t[l-1], h_{t-1}[l+1])
          # [論文核心] 對輸入做 stop_gradient：切斷「跨層」(下層 h[l-1]_t) 與
          # 「跨時間」(上層前一刻 h[l+1]_{t-1}) 的梯度流。如此一來，即使後面把各層
          # loss 相加再 minimize，第 l 層 loss 的梯度也只會更新第 l 層自己的權重，
          # 完全不傳到其他 cell —— 即論文的 no BP across layers / no BPTT。
          x = tf.concat([tf.stop_gradient(h_current[l-1]),
                         tf.stop_gradient(h_prev[l+1])], axis=-1)
          h, y = attention_ad_cell(x, hidden_features, action_size, name=f'cell_{l}', **cell_kw)
          h_current[l] = h
          Q_t.append(y)
          
        h_prev = h_current
        final_Q_values = Q_t # 迴圈結束保留 t=3 的結果
      
      # [論文] 保留「每一層各自」的 Q 預測，供 per-layer 局部 TD error 使用
      self.q_layers = final_Q_values        # list，長度 L，每個為 [batch, action_size]
      # 推論 / 選動作時才取各層平均（對應論文 argmax (1/L) Σ_l Q[l]）
      self.q = tf.reduce_mean(tf.stack(final_Q_values, axis=0), axis=0)
      self.q_action = tf.argmax(self.q, axis=1)

      q_summary = []
      avg_q = tf.reduce_mean(self.q, 0)
      for idx in range(self.env.action_size):
        q_summary.append(tf.summary.histogram('q/%s' % idx, avg_q[idx]))
      self.q_summary = tf.summary.merge(q_summary, 'q_summary')

      self.pred_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='prediction')

    # ---------------- 改變點：Target Network ----------------
    with tf.variable_scope('target'):
      self.target_s_t = tf.placeholder('float32', [None, self.history_length, obs_dim], name='target_s_t')
      batch_size_t = tf.shape(self.target_s_t)[0]
      
      t_h_prev = [tf.zeros([batch_size_t, hidden_features]) for _ in range(L + 2)]
      t_final_Q_values = []
      
      for t in range(self.history_length):
        s_t_current = self.target_s_t[:, t, :]
        t_h_current = [None] * (L + 2)
        t_h_current[0] = s_t_current
        t_h_current[L+1] = tf.zeros([batch_size_t, hidden_features])
        
        t_Q_t = []
        for l in range(1, L + 1):
          x = tf.concat([tf.stop_gradient(t_h_current[l-1]),
                         tf.stop_gradient(t_h_prev[l+1])], axis=-1)
          h, y = attention_ad_cell(x, hidden_features, action_size, name=f'cell_{l}', **cell_kw)
          t_h_current[l] = h
          t_Q_t.append(y)
          
        t_h_prev = t_h_current
        t_final_Q_values = t_Q_t
      
      # [論文] 每一層各自的 target Q，用來算該層的 TD target Y[l]
      self.target_q_layers = t_final_Q_values
      self.target_q = tf.reduce_mean(tf.stack(t_final_Q_values, axis=0), axis=0)

      self.target_q_idx = tf.placeholder('int32', [None, None], 'outputs_idx')
      self.target_q_with_idx = tf.gather_nd(self.target_q, self.target_q_idx)
      
      self.target_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope='target')

    # pred_to_target weight copy (已遺棄的區塊清理，不再需要預宣告字典賦值)

    # optimizer
    with tf.variable_scope('optimizer'):
      self.action = tf.placeholder('int64', [None], name='action')
      action_one_hot = tf.one_hot(self.action, self.env.action_size, 1.0, 0.0, name='action_one_hot')

      # ===== 論文核心：分散式 per-layer TD error =====
      # 每一層都有自己的 TD target Y[l]，計算自己的 TD error δ[l]，只更新自己的權重。
      # 配合前面對 cell 輸入做的 stop_gradient（切斷跨層與跨時間的梯度），
      # 把各層 loss 相加後再 minimize，對 θ[l] 的梯度恰好等同於「只用第 l 層自己的
      # 局部誤差更新第 l 層」——即論文 Algorithm 1 的逐層獨立更新。
      self.target_q_t_layers = [
          tf.placeholder('float32', [None], name='target_q_t_%d' % l)
          for l in range(L)
      ]

      self.delta_layers = []
      layer_losses = []
      for l in range(L):
        # 第 l 層對所選動作的 Q 預測
        q_acted_l = tf.reduce_sum(self.q_layers[l] * action_one_hot, axis=1)
        delta_l = self.target_q_t_layers[l] - q_acted_l            # 第 l 層的局部 TD error
        self.delta_layers.append(delta_l)
        layer_losses.append(tf.reduce_mean(clipped_error(delta_l)))

      self.layer_losses = layer_losses
      self.loss = tf.add_n(layer_losses, name='loss')   # Σ_l 各層局部 loss（梯度互不干擾）

      self.global_step = tf.Variable(0, trainable=False)
      self.learning_rate_step = tf.placeholder('int64', None, name='learning_rate_step')
      self.learning_rate_op = tf.maximum(self.learning_rate_minimum,
          tf.train.exponential_decay(
              self.learning_rate,
              self.learning_rate_step,
              self.learning_rate_decay_step,
              self.learning_rate_decay,
              staircase=True))
      # 只更新 prediction 網路權重（target 網路靠 assign 同步，不參與梯度）
      self.optim = tf.train.RMSPropOptimizer(
          self.learning_rate_op, momentum=0.95, epsilon=0.01).minimize(
              self.loss, var_list=self.pred_vars)

    with tf.variable_scope('summary'):
      scalar_summary_tags = ['average.reward', 'average.loss', 'average.q', \
          'episode.max reward', 'episode.min reward', 'episode.avg reward', 'episode.num of game', 'training.learning_rate']

      self.summary_placeholders = {}
      self.summary_ops = {}

      for tag in scalar_summary_tags:
        self.summary_placeholders[tag] = tf.placeholder('float32', None, name=tag.replace(' ', '_'))
        env_name = getattr(self, 'env_name', 'simple_Grid')
        env_type = getattr(self, 'env_type', 'custom')
        self.summary_ops[tag]  = tf.summary.scalar("%s-%s/%s" % (env_name, env_type, tag), self.summary_placeholders[tag])

      histogram_summary_tags = ['episode.rewards', 'episode.actions']
      for tag in histogram_summary_tags:
        self.summary_placeholders[tag] = tf.placeholder('float32', None, name=tag.replace(' ', '_'))
        self.summary_ops[tag]  = tf.summary.histogram(tag, self.summary_placeholders[tag])

      self.writer = tf.summary.FileWriter('./logs/%s' % self.model_dir, self.sess.graph)

    tf.global_variables_initializer().run()
    
    # 支援新 TF.Layers 架構的 Model Saver
    self._saver = tf.train.Saver(tf.global_variables(), max_to_keep=30)

    self.load_model()
    self.update_target_q_network()

  def update_target_q_network(self):
    ops = [tf.assign(t_var, p_var) for t_var, p_var in zip(self.target_vars, self.pred_vars)]
    self.sess.run(ops)

  def save_weight_to_pkl(self):
    if not os.path.exists(self.weight_dir):
      os.makedirs(self.weight_dir)
    for var in self.pred_vars:
      name = var.name.replace('/', '_').replace(':', '_')
      save_pkl(self.sess.run(var), os.path.join(self.weight_dir, "%s.pkl" % name))

  def load_weight_from_pkl(self, cpu_mode=False):
    for var in self.pred_vars:
      name = var.name.replace('/', '_').replace(':', '_')
      val = load_pkl(os.path.join(self.weight_dir, "%s.pkl" % name))
      self.sess.run(tf.assign(var, val))
    self.update_target_q_network()

  def inject_summary(self, tag_dict, step):
    summary_str_lists = self.sess.run([self.summary_ops[tag] for tag in tag_dict.keys()], {
      self.summary_placeholders[tag]: value for tag, value in tag_dict.items()
    })
    for summary_str in summary_str_lists:
      self.writer.add_summary(summary_str, self.step)

  def play(self, n_step=10000, n_episode=100, test_ep=None, render=False):
    if test_ep == None:
      # 原版測試時隨機率被設為了 self.ep_end (通常是 0.1)
      # 也就是每 10 步就會故意隨機發瘋一次，這在 5x5 的小地圖裡看起來表現極度糟糕
      # 所以我們測試時強制讓它百分之百乖乖使用神經網路 (隨機率 0.0)
      test_ep = 0.0

    test_history = History(self.config)

    # 移除了針對 Gym 的 monitor 操作，因為我們的自定義環境不支持該功能

    best_reward, best_idx = 0, 0
    for idx in range(n_episode): # 修復 xrange
      screen, reward, action, terminal = self.env.new_random_game()
      current_reward = 0

      for _ in range(self.history_length):
        test_history.add(screen)

      for t in tqdm(range(n_step), ncols=70):
        # 1. predict
        action = self.predict(test_history.get(), test_ep)
        # 2. act
        screen, reward, terminal = self.env.act(action, is_training=False)
        
        # 加入視覺化渲染：如果是測試模式且有開 display，就把迷宮印出來
        if getattr(self, 'display', False) or render:
          import os
          os.system('clear' if os.name == 'posix' else 'cls') # 印出第二幀前先清空終端機，營造出動畫的感覺
          self.env.render()
          time.sleep(0.3) # 稍微暫停一下讓你肉眼跟得上

        # 3. observe
        test_history.add(screen)

        current_reward += reward
        if terminal:
          break

      if current_reward > best_reward:
        best_reward = current_reward
        best_idx = idx

      print("="*30)
      print(" [%d] Best reward : %d" % (best_idx, best_reward))
      print("="*30)

    # if not self.display:
    #   self.env.env.monitor.close()
