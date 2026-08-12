"""Train/evaluate V1 paper-like firing-rate AD on maze, MinAtar, CartPole.

Examples:
    PYTHONPATH=. python -m train_eval --task maze --max_step 30000
    PYTHONPATH=. python -m train_eval --task minatar --game breakout --max_step 500000
    PYTHONPATH=. python -m train_eval --task cartpole
    PYTHONPATH=. python -m train_eval --task cartpole --play --episodes 20
"""
import argparse
import csv
import json
import os
import random
from datetime import datetime

import numpy as np

# Use the GPU if one is available (recommended for the paper-size MinAtar run).
# Set AD_FORCE_CPU=1 to force CPU (e.g. on a Mac, or to dodge CUDA/driver issues).
if os.environ.get('AD_FORCE_CPU') == '1':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
tf.logging.set_verbosity(tf.logging.ERROR)

from v1.agent import Agent
from v1.envs import (
    CartPoleEnvironment, MinAtarEnvironment, SimpleGridEnvironment)


class Config:
    env_name = 'V1-Task-L1b'
    env_type = 'v1'
    task = 'maze'
    minatar_game = 'breakout'
    cartpole_env_id = 'CartPole-v1'

    # Paper-like AD architecture.
    n_layers = 3
    hidden_size = 128
    net_arch = None
    model_type = 'l1b'
    cell_type = 'attention'
    num_heads = 8
    input_skip_connections = True
    recurrent_connections = False
    forward_connections = True
    recurrent_weight = 1.0
    forward_conn_weight = 1.0
    context_size = 10
    history_length = 11
    state_shape = (2,)

    # L1b firing-rate model: leaky-integrator rate neurons whose membrane state
    # persists across timesteps (memory). dt_over_tau is the integration rate
    # (= dt/tau); smaller -> longer memory.
    instant_relu = False
    dt_over_tau = 0.5
    r_max = None
    rate_norm = True
    hidden_norm = 'rms'
    attn_norm = True

    # LIF-AD model defaults.
    lif_k = 30
    lif_r = 3.0
    lif_dk_over_tau = 0.5
    lif_v_th = 1.0
    lif_v_reset = 0.0
    lif_surrogate_scale = 10.0

    # DQN defaults, overridden per task below.
    batch_size = 128
    learning_rate = 0.00025
    learning_rate_minimum = 0.00025
    learning_rate_decay = 0.96
    learning_rate_decay_step = 50000
    memory_size = 200000
    learn_start = 50000
    max_step = 400000
    test_step = 10000
    ep_start = 1.0
    ep_end = 0.01
    ep_end_t = 100000
    target_q_update_step = 1000
    train_frequency = 2
    discount = 0.99
    min_reward = -1.0
    max_reward = 1.0
    double_q = True
    optimizer = 'rmsprop'
    loss_type = 'huber'
    dueling = False
    display = False
    is_train = True
    action_repeat = 1
    random_seed = 123
    max_episode_steps = 10000
    max_grad_norm = 1.0

    normalize_obs = True
    obs_clip = 1.0


def configure_for_task(config, task, game='breakout'):
    config.task = task
    config.env_type = task
    config.history_length = config.context_size + 1

    if task == 'maze':
        config.env_name = 'V1-SimpleGrid-fixed-L1b'
        config.state_shape = (2,)
        config.context_size = 3
        config.history_length = 4
        config.max_episode_steps = 40
        config.cell_type = 'legacy'
        config.net_arch = [64, 64]
        config.n_layers = len(config.net_arch)
        config.hidden_size = config.net_arch[0]
        config.batch_size = 32
        config.memory_size = 10000
        config.learn_start = 500
        config.max_step = 30000
        config.test_step = 2500
        config.ep_end = 0.1
        config.ep_end_t = 10000
        config.target_q_update_step = 200
        config.train_frequency = 4
        config.double_q = False
        config.optimizer = 'rmsprop'
        config.loss_type = 'huber'
        config.hidden_norm = 'none'
        config.rate_norm = False
        config.attn_norm = False
        config.recurrent_connections = False
        config.forward_connections = True
        config.input_skip_connections = False
    elif task == 'minatar':
        # Settings aligned with the paper's MinAtar experiments (Appendix G).
        # NOTE: replay buffer of 5e6 float32 obs ~= 8GB RAM. On a low-RAM
        # machine pass e.g. --memory_size 1000000 (~1.6GB).
        config.minatar_game = game
        config.env_name = 'V1-MinAtar-paper-%s-L1b' % game
        config.max_episode_steps = 10000
        config.context_size = 3
        config.history_length = 4
        config.cell_type = 'legacy'
        config.net_arch = [400, 200, 200]          # paper cell output sizes
        config.n_layers = len(config.net_arch)
        config.hidden_size = config.net_arch[0]
        config.batch_size = 512                     # paper
        config.memory_size = 5000000                # paper (~8GB RAM; see note above)
        config.learn_start = 5000
        config.max_step = 5000000                   # paper ~5e6
        config.test_step = 10000
        config.ep_end = 0.01                        # paper final epsilon
        config.ep_end_t = int(0.1 * config.max_step)  # paper exploration fraction 0.1
        config.target_q_update_step = 1000          # paper
        config.train_frequency = 4                  # paper
        config.double_q = True
        config.optimizer = 'adam'
        config.loss_type = 'mse'                    # paper
        config.learning_rate = 1e-4                 # paper
        config.learning_rate_minimum = 3e-5         # paper cosine floor (approx; we use exp decay)
        config.hidden_norm = 'none'
        config.rate_norm = False
        config.attn_norm = False
        config.recurrent_connections = False
        config.forward_connections = True
        config.input_skip_connections = False
    elif task == 'cartpole':
        config.cartpole_env_id = 'CartPole-v1'
        config.env_name = 'V1-CartPole-Paper-L1b'
        config.cell_type = 'attention'
        config.state_shape = (4,)
        config.net_arch = [128, 96, 96]
        config.n_layers = len(config.net_arch)
        config.hidden_size = config.net_arch[0]
        config.batch_size = 512
        config.memory_size = 4000000
        config.learn_start = 50000
        config.max_step = 4000000
        config.test_step = 10000
        config.ep_end = 0.01
        config.ep_end_t = int(0.1 * config.max_step)
        config.target_q_update_step = 1000
        config.train_frequency = 2
        config.double_q = True
        config.optimizer = 'adam'
        config.loss_type = 'mse'
        config.hidden_norm = 'layer'
        config.recurrent_connections = True
        config.forward_connections = True
        config.input_skip_connections = True
    else:
        raise ValueError('Unknown task: %s' % task)
    return config


def make_env(config, render_mode=None):
    if config.task == 'maze':
        return SimpleGridEnvironment(config)
    if config.task == 'minatar':
        return MinAtarEnvironment(
            config, game=config.minatar_game, random_seed=config.random_seed)
    if config.task == 'cartpole':
        return CartPoleEnvironment(
            config, env_id=config.cartpole_env_id,
            random_seed=config.random_seed, render_mode=render_mode)
    raise ValueError('Unknown task: %s' % config.task)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.set_random_seed(seed)


def save_eval_results(config, rewards, eval_output=None):
    if not rewards:
        return None, None

    variant = getattr(config, 'model_type', 'l1b')
    if variant == 'l1b':
        variant = 'ctrl' if getattr(config, 'instant_relu', False) else 'L1b'
    out_dir = eval_output or os.path.join('v1_result', 'eval_results')
    os.makedirs(out_dir, exist_ok=True)

    rewards = [float(r) for r in rewards]
    stats = {
        'task': config.task,
        'game': getattr(config, 'minatar_game', None),
        'env_name': config.env_name,
        'variant': variant,
        'episodes': len(rewards),
        'mean': float(np.mean(rewards)),
        'std': float(np.std(rewards)),
        'min': float(np.min(rewards)),
        'max': float(np.max(rewards)),
        'seed': int(config.random_seed),
        'checkpoint_dir': os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'checkpoints',
            '%s/batch_%d_lr_%s_ctx_%d' % (
                config.env_name, config.batch_size,
                config.learning_rate, config.context_size)),
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    stem = '%s_%s_ep%d_mean%.2f_%s' % (
        config.task, variant, len(rewards), stats['mean'],
        datetime.now().strftime('%Y%m%d_%H%M%S'))
    csv_path = os.path.join(out_dir, stem + '.csv')
    json_path = os.path.join(out_dir, stem + '.json')

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'reward'])
        for idx, reward in enumerate(rewards):
            writer.writerow([idx, reward])

    with open(json_path, 'w') as f:
        json.dump({'summary': stats, 'rewards': rewards}, f, indent=2)

    print('[eval] saved csv: %s' % csv_path)
    print('[eval] saved json: %s' % json_path)
    return csv_path, json_path


def build_config(args):
    config = configure_for_task(Config(), args.task, args.game)
    config.model_type = args.model_type
    if args.model_type in ('lif_ad', 'ad_baseline'):
        config.net_arch = [128, 96, 96]
        config.n_layers = len(config.net_arch)
        config.hidden_size = config.net_arch[0]
        config.cell_type = args.model_type
        config.input_skip_connections = False
        config.recurrent_connections = False
        config.forward_connections = True
        config.rate_norm = False
        config.hidden_norm = 'none'
        config.attn_norm = False
        if args.env_name is None:
            replacement = 'LIF-AD' if args.model_type == 'lif_ad' else 'AD-baseline'
            config.env_name = config.env_name.replace('L1b', replacement)
    if args.instant_relu and args.model_type == 'l1b':
        config.instant_relu = True
        if args.env_name is None:
            config.env_name = config.env_name.replace('L1b', 'ctrl')
    if args.env_name is not None:
        config.env_name = args.env_name
    if args.max_step is not None:
        config.max_step = args.max_step
        if config.task == 'cartpole' and args.ep_end_t is None:
            config.ep_end_t = int(0.1 * config.max_step)
    if args.context_size is not None:
        config.context_size = args.context_size
        config.history_length = args.context_size + 1
    if args.dt_over_tau is not None:
        config.dt_over_tau = args.dt_over_tau
    if args.lif_k is not None:
        config.lif_k = args.lif_k
    if args.lif_r is not None:
        config.lif_r = args.lif_r
    if args.lif_dk_over_tau is not None:
        config.lif_dk_over_tau = args.lif_dk_over_tau
    if args.lif_v_th is not None:
        config.lif_v_th = args.lif_v_th
    if args.lif_v_reset is not None:
        config.lif_v_reset = args.lif_v_reset
    if args.lif_surrogate_scale is not None:
        config.lif_surrogate_scale = args.lif_surrogate_scale
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.learn_start is not None:
        config.learn_start = args.learn_start
    if args.memory_size is not None:
        config.memory_size = args.memory_size
    if args.hidden_size is not None:
        config.hidden_size = args.hidden_size
        config.net_arch = None
    if args.n_layers is not None:
        config.n_layers = args.n_layers
        config.net_arch = None
    if args.net_arch is not None:
        config.net_arch = args.net_arch
        config.n_layers = len(args.net_arch)
        config.hidden_size = args.net_arch[0]
    if args.ep_end_t is not None:
        config.ep_end_t = args.ep_end_t
    if args.seed is not None:
        config.random_seed = args.seed
    if args.no_rate_norm:
        config.rate_norm = False
        if config.hidden_norm == 'rms':
            config.hidden_norm = 'none'
    if args.hidden_norm is not None:
        config.hidden_norm = args.hidden_norm
    if args.optimizer is not None:
        config.optimizer = args.optimizer
    if args.loss_type is not None:
        config.loss_type = args.loss_type
    if args.train_frequency is not None:
        config.train_frequency = args.train_frequency
    if args.no_recurrent:
        config.recurrent_connections = False
    if args.no_forward:
        config.forward_connections = False
    if args.no_attn_norm:
        config.attn_norm = False
    config.is_train = not args.play
    return config


def main():
    parser = argparse.ArgumentParser(description='Run V1 firing-rate AD.')
    parser.add_argument('--task', choices=['maze', 'minatar', 'cartpole'], required=True)
    parser.add_argument('--model_type', choices=['l1b', 'lif_ad', 'ad_baseline'],
                        default='l1b',
                        help='model family: existing L1b, LIF-AD, or ReLU AD baseline')
    parser.add_argument('--game', default='breakout',
                        choices=['breakout', 'space_invaders', 'freeway', 'seaquest', 'asterix'])
    parser.add_argument('--env_name', default=None)
    parser.add_argument('--max_step', type=int, default=None)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--play', action='store_true')
    parser.add_argument('--eval_output', default=None,
                        help='directory for eval CSV/JSON; default: v1_result/eval_results')
    parser.add_argument('--context_size', type=int, default=None)
    parser.add_argument('--instant_relu', action='store_true',
                        help='pure-AD control: instantaneous ReLU instead of L1b membrane dynamics')
    parser.add_argument('--dt_over_tau', type=float, default=None,
                        help='L1b leaky-integrator rate (= dt/tau); smaller = longer memory')
    parser.add_argument('--lif_k', type=int, default=None,
                        help='LIF-AD internal spike-integration steps K')
    parser.add_argument('--lif_r', type=float, default=None,
                        help='LIF-AD membrane resistance R')
    parser.add_argument('--lif_dk_over_tau', type=float, default=None,
                        help='LIF-AD dk/tau integration rate')
    parser.add_argument('--lif_v_th', type=float, default=None,
                        help='LIF-AD spike threshold voltage')
    parser.add_argument('--lif_v_reset', type=float, default=None,
                        help='LIF-AD reset voltage')
    parser.add_argument('--lif_surrogate_scale', type=float, default=None,
                        help='LIF-AD straight-through sigmoid surrogate scale')
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--learn_start', type=int, default=None)
    parser.add_argument('--memory_size', type=int, default=None,
                        help='replay buffer size; 5e6 (paper) needs ~8GB RAM')
    parser.add_argument('--hidden_size', type=int, default=None)
    parser.add_argument('--n_layers', type=int, default=None)
    parser.add_argument('--net_arch', type=int, nargs='+', default=None)
    parser.add_argument('--ep_end_t', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--hidden_norm', choices=['rms', 'layer', 'none'], default=None)
    parser.add_argument('--optimizer', choices=['rmsprop', 'adam'], default=None)
    parser.add_argument('--loss_type', choices=['huber', 'mse'], default=None)
    parser.add_argument('--train_frequency', type=int, default=None,
                        help='train every N environment steps; lower uses more GPU but changes update ratio')
    parser.add_argument('--no_recurrent', action='store_true')
    parser.add_argument('--no_forward', action='store_true')
    parser.add_argument('--no_rate_norm', action='store_true')
    parser.add_argument('--no_attn_norm', action='store_true')
    args = parser.parse_args()

    config = build_config(args)
    seed_everything(config.random_seed)
    variant = config.model_type
    if variant == 'l1b':
        variant = 'ctrl' if config.instant_relu else 'L1b'
    print('[v1] %s task=%s env_name=%s cell=%s context=%d dt/tau=%s lif=(K:%s,R:%s,dk/tau:%s,Vth:%s,Vreset:%s) batch=%d learn_start=%d max_step=%d arch=%s opt=%s loss=%s norm=%s rec=%s fwd=%s' %
          (variant, config.task, config.env_name, getattr(config, 'cell_type', 'attention'),
           config.context_size, config.dt_over_tau,
           getattr(config, 'lif_k', None), getattr(config, 'lif_r', None),
           getattr(config, 'lif_dk_over_tau', None),
           getattr(config, 'lif_v_th', None), getattr(config, 'lif_v_reset', None),
           config.batch_size,
           config.learn_start, config.max_step,
           getattr(config, 'net_arch', None), getattr(config, 'optimizer', 'rmsprop'),
           getattr(config, 'loss_type', 'huber'), getattr(config, 'hidden_norm', 'rms'),
           getattr(config, 'recurrent_connections', False),
           getattr(config, 'forward_connections', True)))

    with tf.Session() as sess:
        env = make_env(config)
        config.state_shape = (env.obs_dim,)
        agent = Agent(config, env, sess)
        if args.play:
            rewards = agent.play(n_step=10000 if config.task == 'minatar' else 500,
                                 n_episode=args.episodes, test_ep=0.0)
            save_eval_results(config, rewards, args.eval_output)
        else:
            agent.train()
            print('[v1] Training done; reloading best checkpoint for eval')
            if agent.load_model():
                agent.update_target_q_network()
            rewards = agent.play(n_step=10000 if config.task == 'minatar' else 500,
                                 n_episode=min(args.episodes, 10), test_ep=0.0)
            save_eval_results(config, rewards, args.eval_output)
        env.close()


if __name__ == '__main__':
    main()
