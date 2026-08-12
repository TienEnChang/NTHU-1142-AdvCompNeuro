from __future__ import print_function

import os
import random
import time

import numpy as np
from tqdm import tqdm
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()

from v1.base import BaseModel
from v1.history import History
from v1.ops import clipped_error, linear
from v1.replay_memory import SequenceReplayMemory


def layer_norm(x, name='layer_norm', epsilon=1e-6):
    shape = x.get_shape().as_list()
    if shape[-1] is None:
        raise ValueError('Last input dimension must be statically known')
    with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
        gamma = tf.get_variable(
            'gamma', [shape[-1]], initializer=tf.ones_initializer())
        beta = tf.get_variable(
            'beta', [shape[-1]], initializer=tf.zeros_initializer())
        mean = tf.reduce_mean(x, axis=-1, keepdims=True)
        var = tf.reduce_mean(tf.square(x - mean), axis=-1, keepdims=True)
        return (x - mean) / tf.sqrt(var + epsilon) * gamma + beta


def _firing_rate(f_drive, dt_over_tau, r_prev, instant_relu=False):
    """L1b firing-rate dynamics: one leaky-integrator step from the carried
    membrane state. The caller threads ``r_prev`` and stop_gradients it between
    timesteps (persistent memory, no BPTT). Returns the membrane potential r,
    used both as the readout rate and as the state carried to the next step.
    """
    if instant_relu:
        return f_drive
    r0 = tf.zeros_like(f_drive) if r_prev is None else r_prev
    return r0 + float(dt_over_tau) * (-r0 + f_drive)


def firing_rate_attention_ad_cell(x, hidden_features, out_features, name='ad_cell',
                                  dt_over_tau=0.5, r_max=None,
                                  rate_norm=True, hidden_norm='rms', attn_norm=True,
                                  num_heads=8, r_prev=None, instant_relu=False):
    """Paper-like Attention AD cell with L1b firing-rate dynamics.

    Uses the ad-paper style z1/z2 multi-head attention readout and normalizes
    attention weights before tanh. The hidden unit is a leaky-integrator rate
    neuron whose membrane potential persists across timesteps (L1b): the caller
    threads ``r_prev`` and stop_gradients it between steps (memory, no BPTT).
    Returns the membrane potential ``r_state`` so the caller can carry it
    forward; ``h`` is the (optionally normalized) rate used for readout.
    """
    with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
        drive, _, _ = linear(x, hidden_features, activation_fn=None, name='fc_h')
        f_drive = tf.nn.relu(drive)
        if r_max is not None:
            f_drive = tf.minimum(f_drive, float(r_max))

        h = _firing_rate(f_drive, dt_over_tau, r_prev, instant_relu)
        r_state = h
        if hidden_norm == 'layer':
            h = layer_norm(h, name='layer_norm')
        elif hidden_norm == 'rms' or (hidden_norm is None and rate_norm):
            rms = tf.sqrt(tf.reduce_mean(tf.square(h), axis=-1, keepdims=True) + 1e-6)
            h = h / rms

        z1, _, _ = linear(x, num_heads * hidden_features, activation_fn=None,
                          name='fc_z1', use_bias=False)
        z2, _, _ = linear(x, num_heads * out_features, activation_fn=None,
                          name='fc_z2', use_bias=False)
        batch_size = tf.shape(x)[0]
        z1 = tf.reshape(z1, [batch_size, num_heads, hidden_features])
        z2 = tf.reshape(z2, [batch_size, num_heads, out_features])

        w = tf.matmul(tf.transpose(z2, [0, 2, 1]), z1)  # [B, A, H]
        if attn_norm:
            mean = tf.reduce_mean(w, axis=-1, keepdims=True)
            var = tf.reduce_mean(tf.square(w - mean), axis=-1, keepdims=True)
            w = (w - mean) / tf.sqrt(var + 1e-6)
        w = tf.nn.tanh(w)

        y = tf.matmul(w, tf.expand_dims(h, -1))
        y = tf.squeeze(y, [-1])
        return h, y, r_state


def legacy_firing_rate_ad_cell(x, hidden_features, out_features, name='ad_cell',
                               dt_over_tau=0.5, r_max=None,
                               rate_norm=False, hidden_norm='none',
                               attn_norm=False, num_heads=8, r_prev=None,
                               instant_relu=False):
    """Legacy single-matrix AD readout with L1b persistent firing-rate units;
    see ``_firing_rate``. Used by the SimpleGrid / MinAtar models.
    """
    del num_heads
    with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
        drive, _, _ = linear(x, hidden_features, activation_fn=None, name='fc_h')
        f_drive = tf.nn.relu(drive)
        if r_max is not None:
            f_drive = tf.minimum(f_drive, float(r_max))

        h = _firing_rate(f_drive, dt_over_tau, r_prev, instant_relu)
        r_state = h

        if hidden_norm == 'layer':
            h = layer_norm(h, name='layer_norm')
        elif hidden_norm == 'rms' or (hidden_norm is None and rate_norm):
            rms = tf.sqrt(tf.reduce_mean(tf.square(h), axis=-1, keepdims=True) + 1e-6)
            h = h / rms

        att, _, _ = linear(
            x, out_features * hidden_features, activation_fn=None, name='fc_att')
        att = tf.reshape(att, [-1, out_features, hidden_features])
        if attn_norm:
            mean = tf.reduce_mean(att, axis=-1, keepdims=True)
            var = tf.reduce_mean(tf.square(att - mean), axis=-1, keepdims=True)
            att = (att - mean) / tf.sqrt(var + 1e-6)
        y = tf.matmul(tf.nn.tanh(att), tf.expand_dims(h, -1))
        return h, tf.squeeze(y, [-1]), r_state


def _lif_spike(v, v_th, surrogate_scale=10.0):
    spike = tf.cast(v >= float(v_th), tf.float32)
    surrogate = tf.sigmoid(float(surrogate_scale) * (v - float(v_th)))
    return spike + surrogate - tf.stop_gradient(surrogate)


def lif_ad_cell(x, hidden_features, out_features, name='lif_ad_cell',
                lif_k=30, lif_r=3.0, lif_dk_over_tau=0.5,
                lif_v_th=1.0, lif_v_reset=0.0, lif_surrogate_scale=10.0,
                lif_closed_form=True,
                **unused_kwargs):
    """LIF-AD cell.

    Hidden activity is the average hard spike indicator over K LIF integration
    steps. The hard forward pass follows the supplied equations; the spike op
    uses a sigmoid straight-through surrogate so W_in can learn from TD loss.
    """
    del unused_kwargs
    with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
        current, _, _ = linear(
            x, hidden_features, activation_fn=None, name='fc_in')

        if (lif_closed_form and float(lif_v_reset) == 0.0 and
                0.0 < float(lif_dk_over_tau) < 1.0):
            # With constant current and V_reset=0, every inter-spike interval is
            # identical. The first threshold-crossing step gives the exact hard
            # spike count over K steps without unrolling the voltage recurrence.
            c = float(lif_r) * current
            beta = 1.0 - float(lif_dk_over_tau)
            eps = 1e-6
            safe_c = tf.maximum(c, float(lif_v_th) + eps)
            first_spike = tf.ceil(
                tf.log(1.0 - float(lif_v_th) / safe_c) / np.log(beta))
            first_spike = tf.maximum(first_spike, 1.0)
            period = first_spike + 1.0
            k_float = float(lif_k)
            hard_count = tf.where(
                tf.logical_and(c > float(lif_v_th), first_spike <= k_float),
                1.0 + tf.floor((k_float - first_spike) / period),
                tf.zeros_like(c))
            hard_h = hard_count / k_float
            surrogate_h = 0.5 * tf.sigmoid(
                float(lif_surrogate_scale) * (c - float(lif_v_th)))
            h = hard_h + surrogate_h - tf.stop_gradient(surrogate_h)
        else:
            def lif_step(k, v, spike_sum):
                v_next = v + float(lif_dk_over_tau) * (
                    -v + float(lif_r) * current)
                v = tf.where(
                    v < float(lif_v_th),
                    v_next,
                    tf.ones_like(v) * float(lif_v_reset))
                spike_sum += _lif_spike(
                    v, lif_v_th, surrogate_scale=lif_surrogate_scale)
                return k + 1, v, spike_sum

            _, _, spike_sum = tf.while_loop(
                lambda k, _v, _spike_sum: k < int(lif_k),
                lif_step,
                [
                    tf.constant(0),
                    tf.zeros_like(current),
                    tf.zeros_like(current),
                ],
                parallel_iterations=1)
            h = spike_sum / float(lif_k)
        att, _, _ = linear(
            x, out_features * hidden_features, activation_fn=None,
            name='fc_att')
        att = tf.reshape(att, [-1, out_features, hidden_features])
        y = tf.matmul(tf.nn.tanh(att), tf.expand_dims(h, -1))
        return h, tf.squeeze(y, [-1]), None


def ad_baseline_cell(x, hidden_features, out_features, name='ad_baseline_cell',
                     **unused_kwargs):
    """AD baseline cell: ReLU hidden units plus the AD per-action readout."""
    del unused_kwargs
    with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
        drive, _, _ = linear(
            x, hidden_features, activation_fn=None, name='fc_in')
        h = tf.nn.relu(drive)
        att, _, _ = linear(
            x, out_features * hidden_features, activation_fn=None,
            name='fc_att')
        att = tf.reshape(att, [-1, out_features, hidden_features])
        y = tf.matmul(tf.nn.tanh(att), tf.expand_dims(h, -1))
        return h, tf.squeeze(y, [-1]), None


class Agent(BaseModel):
    def __init__(self, config, environment, sess):
        super(Agent, self).__init__(config)
        self.sess = sess
        self.env = environment
        self.history = History(self.config)
        self.memory = SequenceReplayMemory(self.config)

        with tf.variable_scope('step'):
            self.step_op = tf.Variable(0, trainable=False, name='step')
            self.step_input = tf.placeholder('int32', None, name='step_input')
            self.step_assign_op = self.step_op.assign(self.step_input)

        self.build_dqn()

    def train(self):
        start_step = self.sess.run(self.step_op)
        num_game, self.update_count, ep_reward = 0, 0, 0.0
        total_reward, self.total_loss, self.total_q = 0.0, 0.0, 0.0
        max_avg_ep_reward = -float('inf')
        ep_rewards, actions = [], []

        screen, reward, action, terminal = self.env.new_random_game()
        self.history.fill(screen)

        for self.step in tqdm(range(start_step, self.max_step), ncols=70, initial=start_step):
            if self.step == self.learn_start:
                num_game, self.update_count, ep_reward = 0, 0, 0.0
                total_reward, self.total_loss, self.total_q = 0.0, 0.0, 0.0
                ep_rewards, actions = [], []

            action = self.predict(self.history.get())
            screen, reward, terminal = self.env.act(action, is_training=True)
            self.observe(screen, reward, action, terminal)
            ep_reward += reward
            total_reward += reward
            actions.append(action)

            if terminal:
                screen, reward, action, terminal = self.env.new_random_game()
                self.history.fill(screen)
                num_game += 1
                ep_rewards.append(ep_reward)
                ep_reward = 0.0

            if self.step >= self.learn_start and self.step % self.test_step == self.test_step - 1:
                avg_reward = total_reward / float(self.test_step)
                avg_loss = self.total_loss / max(1, self.update_count)
                avg_q = self.total_q / max(1, self.update_count)
                if ep_rewards:
                    max_ep_reward = float(np.max(ep_rewards))
                    min_ep_reward = float(np.min(ep_rewards))
                    avg_ep_reward = float(np.mean(ep_rewards))
                else:
                    max_ep_reward = min_ep_reward = avg_ep_reward = float('nan')

                print('\navg_r: %.4f, avg_l: %.6f, avg_q: %.6f, '
                      'avg_ep_r: %.4f, max_ep_r: %.4f, min_ep_r: %.4f, # game: %d' %
                      (avg_reward, avg_loss, avg_q, avg_ep_reward,
                       max_ep_reward, min_ep_reward, num_game))

                if ep_rewards and avg_ep_reward >= max_avg_ep_reward:
                    self.sess.run(
                        self.step_assign_op,
                        feed_dict={self.step_input: self.step + 1})
                    self.save_model(self.step + 1)
                    max_avg_ep_reward = avg_ep_reward

                self.inject_summary({
                    'average.reward': avg_reward,
                    'average.loss': avg_loss,
                    'average.q': avg_q,
                    'episode.max_reward': max_ep_reward,
                    'episode.min_reward': min_ep_reward,
                    'episode.avg_reward': avg_ep_reward,
                    'episode.num_of_game': num_game,
                    'training.learning_rate': self.sess.run(
                        self.learning_rate_op,
                        feed_dict={self.learning_rate_step: self.step}),
                }, self.step)

                num_game = 0
                total_reward = 0.0
                self.total_loss = 0.0
                self.total_q = 0.0
                self.update_count = 0
                ep_rewards = []
                actions = []

    def predict(self, s_t, test_ep=None):
        if test_ep is not None:
            ep = test_ep
        else:
            ep = self.ep_end + max(
                0.0,
                (self.ep_start - self.ep_end) *
                (self.ep_end_t - max(0.0, self.step - self.learn_start)) /
                float(self.ep_end_t))
        if random.random() < ep:
            return random.randrange(self.env.action_size)
        return int(self.sess.run(
            self.q_action, feed_dict={self.s_t: [s_t]})[0])

    def observe(self, screen, reward, action, terminal):
        reward = max(self.min_reward, min(self.max_reward, reward))
        self.history.add(screen)
        self.memory.add(screen, reward, action, terminal)
        if self.step > self.learn_start:
            if self.step % self.train_frequency == 0:
                self.q_learning_mini_batch()
            if self.step % self.target_q_update_step == self.target_q_update_step - 1:
                self.update_target_q_network()

    def q_learning_mini_batch(self):
        if self.memory.count <= self.history_length:
            return
        s_t, action, reward, s_t_plus_1, terminal = self.memory.sample()
        terminal = np.asarray(terminal, dtype=np.float32)
        reward = np.asarray(reward, dtype=np.float32)

        feed_dict = {
            self.action: action,
            self.s_t: s_t,
            self.learning_rate_step: self.step,
        }

        if self.double_q:
            q_t_plus_1_layers, q_t_plus_1_online = self.sess.run(
                [self.target_q_layers, self.q_layers],
                {self.target_s_t: s_t_plus_1, self.s_t: s_t_plus_1})
            for l in range(len(self.target_q_t_layers)):
                best_a = np.argmax(q_t_plus_1_online[l], axis=1)
                double_q = q_t_plus_1_layers[l][np.arange(len(best_a)), best_a]
                feed_dict[self.target_q_t_layers[l]] = (
                    (1.0 - terminal) * self.discount * double_q + reward)
        else:
            q_t_plus_1_layers = self.sess.run(
                self.target_q_layers, {self.target_s_t: s_t_plus_1})
            for l in range(len(self.target_q_t_layers)):
                max_q = np.max(q_t_plus_1_layers[l], axis=1)
                feed_dict[self.target_q_t_layers[l]] = (
                    (1.0 - terminal) * self.discount * max_q + reward)

        _, q_t, loss, summary_str = self.sess.run(
            [self.optim, self.q, self.loss, self.q_summary], feed_dict)
        self.writer.add_summary(summary_str, self.step)
        self.total_loss += float(loss)
        self.total_q += float(q_t.mean())
        self.update_count += 1

    def build_dqn(self):
        layer_sizes = getattr(self.config, 'net_arch', None)
        if layer_sizes is None:
            L = getattr(self.config, 'n_layers', 3)
            layer_sizes = [getattr(self.config, 'hidden_size', 128)] * L
        else:
            layer_sizes = list(layer_sizes)
            L = len(layer_sizes)
        obs_dim = getattr(self.env, 'obs_dim', getattr(self.config, 'state_shape', (2,))[0])
        action_size = self.env.action_size
        seq_len = self.history_length
        input_skip = getattr(self.config, 'input_skip_connections', True)
        recurrent_connections = getattr(self.config, 'recurrent_connections', False)
        forward_connections = getattr(self.config, 'forward_connections', True)
        recurrent_weight = getattr(self.config, 'recurrent_weight', 1.0)
        forward_conn_weight = getattr(self.config, 'forward_conn_weight', 1.0)

        model_type = getattr(self.config, 'model_type', 'l1b')
        cell_type = getattr(self.config, 'cell_type', 'attention')
        if model_type == 'lif_ad':
            cell_fn = lif_ad_cell
        elif model_type == 'ad_baseline':
            cell_fn = ad_baseline_cell
        else:
            cell_fn = (legacy_firing_rate_ad_cell
                       if cell_type == 'legacy' else firing_rate_attention_ad_cell)

        cell_kw = dict(
            dt_over_tau=getattr(self.config, 'dt_over_tau', 0.5),
            r_max=getattr(self.config, 'r_max', None),
            rate_norm=getattr(self.config, 'rate_norm', True),
            hidden_norm=getattr(self.config, 'hidden_norm', 'rms'),
            attn_norm=getattr(self.config, 'attn_norm', True),
            num_heads=getattr(self.config, 'num_heads', 8),
            instant_relu=getattr(self.config, 'instant_relu', False),
        )
        if model_type == 'lif_ad':
            cell_kw.update(dict(
                lif_k=getattr(self.config, 'lif_k', 30),
                lif_r=getattr(self.config, 'lif_r', 3.0),
                lif_dk_over_tau=getattr(self.config, 'lif_dk_over_tau', 0.5),
                lif_v_th=getattr(self.config, 'lif_v_th', 1.0),
                lif_v_reset=getattr(self.config, 'lif_v_reset', 0.0),
                lif_surrogate_scale=getattr(self.config, 'lif_surrogate_scale', 10.0),
            ))

        def forward_sequence(seq, scope):
            with tf.variable_scope(scope):
                batch_size = tf.shape(seq)[0]
                h_prev = [
                    tf.zeros([batch_size, layer_sizes[i]]) for i in range(L)
                ]
                # L1b: per-layer membrane potential carried across timesteps.
                r_state = [
                    tf.zeros([batch_size, layer_sizes[i]]) for i in range(L)
                ]
                final_q = None
                for t in range(seq_len):
                    obs_t = seq[:, t, :]
                    h_current = []
                    new_r_state = []
                    h_lower = obs_t
                    q_t = []
                    for i in range(L):
                        if model_type in ('lif_ad', 'ad_baseline'):
                            parts = [tf.stop_gradient(h_lower)]
                            if i < L - 1:
                                parts.append(tf.stop_gradient(h_prev[i + 1]))
                        else:
                            parts = [tf.stop_gradient(h_lower)]
                            if input_skip and i > 0:
                                parts.append(tf.stop_gradient(obs_t))
                            if recurrent_connections:
                                parts.append(
                                    tf.stop_gradient(float(recurrent_weight) * h_prev[i]))
                            if forward_connections and i < L - 1:
                                parts.append(
                                    tf.stop_gradient(float(forward_conn_weight) * h_prev[i + 1]))
                        x = tf.concat(parts, axis=-1)
                        h, y, r_new = cell_fn(
                            x, layer_sizes[i], action_size,
                            name='cell_%d' % (i + 1), r_prev=r_state[i], **cell_kw)
                        h_current.append(h)
                        new_r_state.append(r_new if r_new is not None else r_state[i])
                        h_lower = h
                        q_t.append(y)
                    h_prev = h_current
                    # L1b: carry membrane state forward, cut gradient across time
                    # (distributed-error / no-BPTT discipline).
                    r_state = [tf.stop_gradient(r) for r in new_r_state]
                    final_q = q_t
                return final_q

        with tf.variable_scope('prediction'):
            self.s_t = tf.placeholder(
                'float32', [None, seq_len, obs_dim], name='s_t')
            self.q_layers = forward_sequence(self.s_t, 'ad_stack')
            self.q = tf.reduce_mean(tf.stack(self.q_layers, axis=0), axis=0)
            self.q_action = tf.argmax(self.q, axis=1)
            q_summary = []
            avg_q = tf.reduce_mean(self.q, 0)
            for idx in range(action_size):
                q_summary.append(tf.summary.histogram('q/%s' % idx, avg_q[idx]))
            self.q_summary = tf.summary.merge(q_summary, 'q_summary')
            self.pred_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES,
                                               scope='prediction')

        with tf.variable_scope('target'):
            self.target_s_t = tf.placeholder(
                'float32', [None, seq_len, obs_dim], name='target_s_t')
            self.target_q_layers = forward_sequence(self.target_s_t, 'ad_stack')
            self.target_q = tf.reduce_mean(tf.stack(self.target_q_layers, axis=0), axis=0)
            self.target_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES,
                                                 scope='target')

        with tf.variable_scope('optimizer'):
            self.action = tf.placeholder('int64', [None], name='action')
            action_one_hot = tf.one_hot(self.action, action_size, 1.0, 0.0)
            self.target_q_t_layers = [
                tf.placeholder('float32', [None], name='target_q_t_%d' % l)
                for l in range(L)
            ]
            layer_losses = []
            self.delta_layers = []
            for l in range(L):
                q_acted_l = tf.reduce_sum(self.q_layers[l] * action_one_hot, axis=1)
                delta_l = self.target_q_t_layers[l] - q_acted_l
                self.delta_layers.append(delta_l)
                if getattr(self.config, 'loss_type', 'huber') == 'mse':
                    layer_losses.append(tf.reduce_mean(tf.square(delta_l)))
                else:
                    layer_losses.append(tf.reduce_mean(clipped_error(delta_l)))
            self.layer_losses = layer_losses
            self.loss = tf.add_n(layer_losses, name='loss')

            self.global_step = tf.Variable(0, trainable=False)
            self.learning_rate_step = tf.placeholder('int64', None, name='learning_rate_step')
            self.learning_rate_op = tf.maximum(
                self.learning_rate_minimum,
                tf.train.exponential_decay(
                    self.learning_rate, self.learning_rate_step,
                    self.learning_rate_decay_step, self.learning_rate_decay,
                    staircase=True))
            if getattr(self.config, 'optimizer', 'rmsprop') == 'adam':
                opt = tf.train.AdamOptimizer(
                    self.learning_rate_op, beta1=0.9, beta2=0.99, epsilon=1e-8)
            else:
                opt = tf.train.RMSPropOptimizer(
                    self.learning_rate_op, momentum=0.95, epsilon=0.01)
            grads_and_vars = opt.compute_gradients(self.loss, var_list=self.pred_vars)
            grads, vars_ = zip(*[(g, v) for g, v in grads_and_vars if g is not None])
            max_grad_norm = getattr(self.config, 'max_grad_norm', 1.0)
            clipped_grads, _ = tf.clip_by_global_norm(grads, max_grad_norm)
            self.optim = opt.apply_gradients(zip(clipped_grads, vars_))

        with tf.variable_scope('summary'):
            scalar_tags = [
                'average.reward', 'average.loss', 'average.q',
                'episode.max_reward', 'episode.min_reward',
                'episode.avg_reward', 'episode.num_of_game',
                'training.learning_rate']
            self.summary_placeholders = {}
            self.summary_ops = {}
            for tag in scalar_tags:
                self.summary_placeholders[tag] = tf.placeholder('float32', None, name=tag)
                self.summary_ops[tag] = tf.summary.scalar(
                    '%s-%s/%s' % (self.env_name, self.env_type, tag),
                    self.summary_placeholders[tag])
            self.writer = tf.summary.FileWriter(self.log_dir, self.sess.graph)

        tf.global_variables_initializer().run()
        self._saver = tf.train.Saver(tf.global_variables(), max_to_keep=10)
        self.load_model()
        self.update_target_q_network()

    def update_target_q_network(self):
        ops = [tf.assign(t_var, p_var)
               for t_var, p_var in zip(self.target_vars, self.pred_vars)]
        self.sess.run(ops)

    def inject_summary(self, tag_dict, step):
        summary_strs = self.sess.run(
            [self.summary_ops[tag] for tag in tag_dict.keys()],
            {self.summary_placeholders[tag]: value
             for tag, value in tag_dict.items()})
        for summary_str in summary_strs:
            self.writer.add_summary(summary_str, step)

    def play(self, n_step=10000, n_episode=20, test_ep=0.0, render=False):
        rewards = []
        best_reward = -float('inf')
        best_idx = 0
        test_history = History(self.config)
        for idx in range(n_episode):
            screen, reward, action, terminal = self.env.new_random_game()
            test_history.fill(screen)
            current_reward = 0.0
            for _ in tqdm(range(n_step), ncols=70):
                action = self.predict(test_history.get(), test_ep=test_ep)
                screen, reward, terminal = self.env.act(action, is_training=False)
                test_history.add(screen)
                current_reward += reward
                if render:
                    self.env.render()
                    time.sleep(0.03)
                if terminal:
                    break
            rewards.append(current_reward)
            if current_reward > best_reward:
                best_reward = current_reward
                best_idx = idx
            print('=' * 30)
            print(' [%d] Reward : %.2f | Best[%d] : %.2f | Mean : %.2f' %
                  (idx, current_reward, best_idx, best_reward, np.mean(rewards)))
            print('=' * 30)
        if rewards:
            print('[eval] episodes=%d mean=%.2f std=%.2f min=%.2f max=%.2f' %
                  (len(rewards), np.mean(rewards), np.std(rewards),
                   np.min(rewards), np.max(rewards)))
        return rewards
