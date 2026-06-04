from __future__ import print_function
import random
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

# [修改點] 因為我們檔案現在都放在同一層資料夾下，從原先的 `dqn.agent` 統一改成直接 local import
from v0.agent import Agent
from v0.environment import Environment

# 嘗試尋找原本地區存放的 config 檔（如果有），否則 fallback 到 FLAGS
try:
  from config import get_config
except ImportError:
  get_config = lambda x: None

flags = tf.app.flags

# Model
flags.DEFINE_string('model', 'm1', 'Type of model')
flags.DEFINE_boolean('dueling', False, 'Whether to use dueling deep q-network')
flags.DEFINE_boolean('double_q', False, 'Whether to use double q-learning')

# Environment
# [修改點] 將初始環境改名為 v1，以確保再次訓練時會建立一個極度乾淨且全新的資料夾，拋棄之前壞掉的大腦記憶！
flags.DEFINE_string('env_name', 'SimpleGrid-v1', 'The name of gym environment to use')
flags.DEFINE_integer('action_repeat', 1, 'The number of action to be repeated')

# Etc
flags.DEFINE_boolean('use_gpu', True, 'Whether to use gpu or not')
flags.DEFINE_string('gpu_fraction', '1/1', 'idx / # of gpu fraction e.g. 1/3, 2/3, 3/3')
flags.DEFINE_boolean('display', False, 'Whether to do display the game screen or not')
flags.DEFINE_boolean('is_train', True, 'Whether to do training or testing')
flags.DEFINE_integer('random_seed', 123, 'Value of random seed')

# [修改點] 為防止遺失 config.py 時 Agent 拋出「找不到超參數」的錯誤，這裡備份了一份 Agent 會用到的預設值參數
flags.DEFINE_integer('memory_size', 10000, 'Replay memory size')
flags.DEFINE_integer('history_length', 4, 'Number of previous states string to use')
flags.DEFINE_integer('batch_size', 32, 'Batch size for training')
flags.DEFINE_integer('learn_start', 1000, 'Wait this many steps before starting training')
flags.DEFINE_integer('max_step', 50000, 'Total training step')
flags.DEFINE_integer('test_step', 2500, 'Evaluate model every test_step')
flags.DEFINE_float('ep_start', 1.0, 'Initial Epsilon')
flags.DEFINE_float('ep_end', 0.1, 'Final Epsilon')
flags.DEFINE_integer('ep_end_t', 10000, 'Step when Epsilon reaches ep_end')
flags.DEFINE_integer('target_q_update_step', 500, 'Step frequency to update target network')
flags.DEFINE_integer('train_frequency', 4, 'Number of steps between optimizations')
flags.DEFINE_float('discount', 0.99, 'Discount factor for Q-Learning')
flags.DEFINE_float('learning_rate', 0.00025, 'Learning rate')
flags.DEFINE_float('learning_rate_minimum', 0.00025, 'Minimum learning rate')
flags.DEFINE_float('learning_rate_decay', 0.96, 'Learning rate decay factor')
flags.DEFINE_integer('learning_rate_decay_step', 50000, 'Learning rate decay step')
flags.DEFINE_float('min_reward', -1.0, 'Min reward for clipping (-1.0 to include our -0.01 step penalty)')
flags.DEFINE_float('max_reward', 1.0, 'Max reward for clipping')

FLAGS = flags.FLAGS

# Set random seed
tf.set_random_seed(FLAGS.random_seed)
random.seed(FLAGS.random_seed)

if FLAGS.gpu_fraction == '':
  raise ValueError("--gpu_fraction should be defined")

def calc_gpu_fraction(fraction_string):
  idx, num = fraction_string.split('/')
  idx, num = float(idx), float(num)

  fraction = 1 / (num - idx + 1)
  print(" [*] GPU : %.4f" % fraction)
  return fraction

def main(_):
  gpu_options = tf.GPUOptions(
      per_process_gpu_memory_fraction=calc_gpu_fraction(FLAGS.gpu_fraction))

  with tf.Session(config=tf.ConfigProto(gpu_options=gpu_options)) as sess:
    # 嘗試獲得 config()，若沒有則直接將 FLAGS 當作 config 送給底下類別用
    config = get_config(FLAGS) or FLAGS

    # [修改點] 這裡原本會分流到 `GymEnvironment` 與 `SimpleGymEnvironment`，
    # 我幫你切換為剛才做好的自訂無畫面「Environment」迷宮。
    env = Environment(config)

    # 防止沒有 GPU 的時候強制閃退抱錯，將其改為 Warning 友善提醒
    if not tf.test.is_gpu_available() and FLAGS.use_gpu:
      print("\n[Warning] use_gpu flag is true but no GPUs are available. Processing with CPU...\n")

    # [修改點] 註解掉了原本對 cnn_format 的處置，因為神經網路已轉為純線性層
    # if not FLAGS.use_gpu:
    #   config.cnn_format = 'NHWC'

    agent = Agent(config, env, sess)

    if FLAGS.is_train:
      agent.train()
    else:
      agent.play( n_step=1000, n_episode=2)

if __name__ == '__main__':
  tf.app.run()
