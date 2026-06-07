import tensorflow.compat.v1 as tf
tf.disable_eager_execution()


def clipped_error(x):
    return tf.where(tf.abs(x) < 1.0, 0.5 * tf.square(x), tf.abs(x) - 0.5)


def linear(input_, output_size, stddev=0.02, bias_start=0.0,
           activation_fn=None, name='linear', use_bias=True):
    shape = input_.get_shape().as_list()
    if shape[-1] is None:
        raise ValueError('Last input dimension must be statically known')

    with tf.variable_scope(name, reuse=tf.AUTO_REUSE):
        w = tf.get_variable(
            'Matrix', [shape[-1], output_size], tf.float32,
            tf.random_normal_initializer(stddev=stddev))
        out = tf.matmul(input_, w)
        b = None
        if use_bias:
            b = tf.get_variable(
                'bias', [output_size],
                initializer=tf.constant_initializer(bias_start))
            out = tf.nn.bias_add(out, b)

        if activation_fn is not None:
            out = activation_fn(out)
        return out, w, b
