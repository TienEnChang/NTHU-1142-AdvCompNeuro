import os
import pprint
import inspect

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

pp = pprint.PrettyPrinter().pprint

def class_vars(obj):
    return {k:v for k, v in inspect.getmembers(obj)
            if not k.startswith('__') and not callable(k)}

class BaseModel(object):
    """Abstract object representing an Reader model."""
    def __init__(self, config):
        self._saver = None
        self.config = config

        # 嘗試抓取 config (或 tf.app.flags.FLAGS) 內部所有的參數
        try:
            self._attrs = config.__dict__['__flags']
        except KeyError:
            try:
                # 若為較新版本的 TensorFlow FLAGS，使用這個方法抓取
                self._attrs = config.flag_values_dict()
            except AttributeError:
                self._attrs = class_vars(config)

        # 在終端機漂亮地印出所有訓練設定的參數，以利觀察
        print("\n=== 初始化訓練參數清單 ===")
        pp(self._attrs)
        print("============================\n")

        # 自動將 config 裡面的每個參數變成模型的區域屬性
        for attr in self._attrs:
            name = attr if not attr.startswith('_') else attr[1:]
            # 確保不會把特殊底層屬性也覆蓋掉
            if hasattr(self.config, attr):
                setattr(self, name, getattr(self.config, attr))

    def save_model(self, step=None):
        print(" [*] Saving checkpoints...")

        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)
        self.saver.save(self.sess, self.checkpoint_dir, global_step=step)

    def load_model(self):
        print(" [*] Loading checkpoints...")

        ckpt = tf.train.get_checkpoint_state(self.checkpoint_dir)
        if ckpt and ckpt.model_checkpoint_path:
            ckpt_name = os.path.basename(ckpt.model_checkpoint_path)
            fname = os.path.join(self.checkpoint_dir, ckpt_name)
            self.saver.restore(self.sess, fname)
            print(" [*] Load SUCCESS: %s" % fname)
            return True
        else:
            print(" [!] Load FAILED: %s" % self.checkpoint_dir)
            return False

    @property
    def checkpoint_dir(self):
        return os.path.join('checkpoints', self.model_dir)

    @property
    def model_dir(self):
        # 修正 File name too long 崩潰：
        # 原版代碼會把所有的 FLAGS 全部串接成深層資料夾。但在新版 Tensorflow 中，系統預設藏了非常多的 absl 記錄檔變數 (logtostderr 等)。
        # 這會導致路徑字串瞬間超出作業系統支援的長度上限 (> 255 字元)。
        # 這裡我們將其簡化，只紀錄最重要的幾個我們自己定義的超參數就好！
        env_name = getattr(self.config, 'env_name', 'default_env')
        batch_size = getattr(self.config, 'batch_size', 32)
        lr = getattr(self.config, 'learning_rate', 0.00025)
        
        model_dir = f"{env_name}/batch_{batch_size}_lr_{lr}"
        return model_dir + '/'

    @property
    def saver(self):
        # 僅保留最新的 10 個訓練存檔點，防止硬碟空間爆滿
        if self._saver == None:
            self._saver = tf.train.Saver(max_to_keep=10)
        return self._saver
