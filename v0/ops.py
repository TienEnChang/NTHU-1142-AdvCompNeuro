import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

def clipped_error(x):
    """Huber loss (平滑版的 L1 Loss) 取代純 MSE 避免梯度爆炸"""
    # 這裡幫你調換了執行順序：優先使用主流的 tf.where，若遇到極舊版才 fallback 給 tf.select，可優化執行效能
    try:
        return tf.where(tf.abs(x) < 1.0, 0.5 * tf.square(x), tf.abs(x) - 0.5)
    except:
        return tf.select(tf.abs(x) < 1.0, 0.5 * tf.square(x), tf.abs(x) - 0.5)

def linear(input_, output_size, stddev=0.02, bias_start=0.0, activation_fn=None, name='linear'):
    """自定義的基礎全連接層 (Linear / Dense layer)"""
    shape = input_.get_shape().as_list()

    with tf.variable_scope(name):
        w = tf.get_variable('Matrix', [shape[1], output_size], tf.float32,
            tf.random_normal_initializer(stddev=stddev))
        b = tf.get_variable('bias', [output_size],
            initializer=tf.constant_initializer(bias_start))

        out = tf.nn.bias_add(tf.matmul(input_, w), b)

        if activation_fn != None:
            return activation_fn(out), w, b
        else:
            return out, w, b
