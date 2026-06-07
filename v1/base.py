import inspect
import os
import pprint
from pathlib import Path

import tensorflow.compat.v1 as tf
tf.disable_eager_execution()

pp = pprint.PrettyPrinter().pprint
RESULT_ROOT = Path(__file__).resolve().parents[1]


def class_vars(obj):
    return {k: v for k, v in inspect.getmembers(obj)
            if not k.startswith('__') and not callable(k)}


class BaseModel(object):
    def __init__(self, config):
        self._saver = None
        self.config = config

        try:
            self._attrs = config.__dict__['__flags']
        except KeyError:
            try:
                self._attrs = config.flag_values_dict()
            except AttributeError:
                self._attrs = class_vars(config)

        print('\n=== v1 config ===')
        pp(self._attrs)
        print('=================\n')

        for attr in self._attrs:
            name = attr if not attr.startswith('_') else attr[1:]
            if hasattr(self.config, attr):
                setattr(self, name, getattr(self.config, attr))

    @property
    def checkpoint_prefix(self):
        # Explicit file prefix INSIDE checkpoint_dir. Passing the bare directory
        # to saver.save() is interpreted differently across TF versions (TF 2.15
        # writes files inside it; TF 2.21 treats it as a prefix in the parent),
        # which makes save/load disagree. A real prefix is version-independent.
        return os.path.join(self.checkpoint_dir, 'model')

    def save_model(self, step=None):
        print(' [*] Saving v1 checkpoint...')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.saver.save(self.sess, self.checkpoint_prefix, global_step=step)

    def load_model(self):
        print(' [*] Loading v1 checkpoints...')
        ckpt = tf.train.get_checkpoint_state(self.checkpoint_dir)
        if ckpt and ckpt.model_checkpoint_path:
            ckpt_name = os.path.basename(ckpt.model_checkpoint_path)
            fname = os.path.join(self.checkpoint_dir, ckpt_name)
            self.saver.restore(self.sess, fname)
            print(' [*] Load SUCCESS: %s' % fname)
            return True
        print(' [!] Load FAILED: %s' % self.checkpoint_dir)
        return False

    @property
    def checkpoint_dir(self):
        return str(RESULT_ROOT / 'checkpoints' / self.model_dir)

    @property
    def log_dir(self):
        return str(RESULT_ROOT / 'logs' / self.model_dir)

    @property
    def model_dir(self):
        env_name = getattr(self.config, 'env_name', 'default_env')
        batch_size = getattr(self.config, 'batch_size', 32)
        lr = getattr(self.config, 'learning_rate', 0.00025)
        context = getattr(self.config, 'context_size', 10)
        return '%s/batch_%d_lr_%s_ctx_%d' % (
            env_name, batch_size, lr, context)

    @property
    def saver(self):
        if self._saver is None:
            self._saver = tf.train.Saver(max_to_keep=10)
        return self._saver
