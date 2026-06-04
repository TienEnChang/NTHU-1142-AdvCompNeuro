import time
import numpy as np

# Python 3 中 pickle 已經自動底層調用優化過的 C 語言版本，不須再區分 cPickle 與 _pickle
import pickle 

def timeit(f):
    def timed(*args, **kwargs):
        start_time = time.time()
        result = f(*args, **kwargs)
        end_time = time.time()

        print("   [-] %s : %2.5f sec" % (f.__name__, end_time - start_time))
        return result
    return timed

def get_time():
    return time.strftime("%Y-%m-%d_%H:%M:%S", time.gmtime())

@timeit
def save_pkl(obj, path):
    # 修正：在 Python 3 中，處理 pickle 物件必須使用 'wb' (寫入二進位) 模式，否則會報字串錯誤
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
        print("  [*] save %s" % path)

@timeit
def load_pkl(path):
    # 修正：在 Python 3 中，處理 pickle 物件必須使用 'rb' (讀取二進位) 模式
    with open(path, 'rb') as f:
        obj = pickle.load(f)
        print("  [*] load %s" % path)
        return obj

@timeit
def save_npy(obj, path):
    np.save(path, obj)
    print("  [*] save %s" % path)

@timeit
def load_npy(path):
    obj = np.load(path)
    print("  [*] load %s" % path)
    return obj
