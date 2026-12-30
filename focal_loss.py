"""
Date: 2021-03-22 19:00:32
LastEditors: Chenhuiyu
LastEditTime: 2021-03-26 17:54:32
FilePath: \\03-25-SleepZzNet\\focal_loss.py
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K


def binary_focal_loss(gamma=2.0, alpha=0.25):
    """Binary focal loss."""

    def binary_focal_loss_fixed(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)

        p_t = tf.where(K.equal(y_true, 1), y_pred, 1 - y_pred)
        alpha_factor = K.ones_like(y_true) * alpha
        alpha_t = tf.where(K.equal(y_true, 1), alpha_factor, 1 - alpha_factor)
        cross_entropy = -K.log(p_t)
        weight = alpha_t * K.pow((1 - p_t), gamma)
        loss = weight * cross_entropy
        return K.mean(K.sum(loss, axis=1))

    return binary_focal_loss_fixed


def categorical_focal_loss(alpha, gamma=2.0):
    """Softmax focal loss for sparse integer labels.

    Args:
        alpha: class weights, shape (num_classes,) or list-like.
        gamma: focusing parameter.
    """
    alpha = np.array(alpha, dtype=np.float32).reshape(-1)

    def categorical_focal_loss_fixed(y_true, y_pred):
        # One row per epoch, including when the model emits (batch, time, classes).
        probs = tf.reshape(y_pred, [-1, tf.shape(y_pred)[-1]])
        labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        tf.debugging.assert_equal(tf.shape(probs)[-1], len(alpha))
        tf.debugging.assert_equal(tf.shape(probs)[0], tf.size(labels))
        p = tf.gather(probs, labels, axis=1, batch_dims=1)
        p = tf.clip_by_value(p, K.epsilon(), 1.0 - K.epsilon())
        weights = tf.gather(tf.constant(alpha, dtype=p.dtype), labels)
        return -tf.reduce_mean(weights * tf.pow(1 - p, gamma) * tf.math.log(p))

    return categorical_focal_loss_fixed
