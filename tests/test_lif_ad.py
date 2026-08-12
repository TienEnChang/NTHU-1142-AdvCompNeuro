import unittest

import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()

from train_eval import build_config
from v1.agent import Agent


class Args(object):
    task = 'cartpole'
    game = 'breakout'
    model_type = 'lif_ad'
    env_name = None
    max_step = None
    context_size = None
    instant_relu = False
    dt_over_tau = None
    lif_k = None
    lif_r = None
    lif_dk_over_tau = None
    lif_v_th = None
    lif_v_reset = None
    lif_surrogate_scale = None
    batch_size = None
    learn_start = None
    memory_size = None
    hidden_size = None
    n_layers = None
    net_arch = None
    ep_end_t = None
    seed = None
    no_rate_norm = False
    hidden_norm = None
    optimizer = None
    loss_type = None
    train_frequency = None
    no_recurrent = False
    no_forward = False
    no_attn_norm = False
    play = False


class TinyEnv(object):
    action_size = 2
    obs_dim = 4


class LifADModelTest(unittest.TestCase):
    def make_config(self, model_type):
        args = Args()
        args.model_type = model_type
        config = build_config(args)
        config.net_arch = [8, 6, 6]
        config.n_layers = 3
        config.history_length = 2
        config.context_size = 1
        config.batch_size = 2
        config.memory_size = 16
        config.lif_k = 3
        config.env_name = 'test-%s' % model_type
        return config

    def test_build_config_sets_lif_ad_defaults(self):
        config = build_config(Args())
        self.assertEqual(config.model_type, 'lif_ad')
        self.assertEqual(config.net_arch, [128, 96, 96])
        self.assertEqual(config.lif_k, 30)
        self.assertEqual(config.lif_r, 3.0)
        self.assertEqual(config.lif_dk_over_tau, 0.5)
        self.assertEqual(config.lif_v_th, 1.0)
        self.assertEqual(config.lif_v_reset, 0.0)
        self.assertIn('LIF-AD', config.env_name)

    def test_build_config_sets_ad_baseline_defaults(self):
        args = Args()
        args.model_type = 'ad_baseline'
        config = build_config(args)
        self.assertEqual(config.model_type, 'ad_baseline')
        self.assertEqual(config.cell_type, 'ad_baseline')
        self.assertEqual(config.net_arch, [128, 96, 96])
        self.assertFalse(config.input_skip_connections)
        self.assertFalse(config.recurrent_connections)
        self.assertTrue(config.forward_connections)
        self.assertIn('AD-baseline', config.env_name)

    def assert_model_graph_produces_per_action_q_values(self, model_type):
        tf.reset_default_graph()
        config = self.make_config(model_type)
        with tf.Session() as sess:
            agent = Agent(config, TinyEnv(), sess)
            sample = np.zeros(
                [2, config.history_length, TinyEnv.obs_dim],
                dtype=np.float32)
            q_values = sess.run(agent.q, feed_dict={agent.s_t: sample})
        self.assertEqual(q_values.shape, (2, TinyEnv.action_size))

    def test_lif_ad_graph_produces_per_action_q_values(self):
        self.assert_model_graph_produces_per_action_q_values('lif_ad')

    def test_ad_baseline_graph_produces_per_action_q_values(self):
        self.assert_model_graph_produces_per_action_q_values('ad_baseline')


if __name__ == '__main__':
    unittest.main()
