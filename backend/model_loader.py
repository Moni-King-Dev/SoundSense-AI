import json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
GENRES = json.load(open(MODEL_DIR / "config.json"))["genres"]


@tf.keras.utils.register_keras_serializable()
class SpecMask(layers.Layer):
    """Same class as in training. Does nothing at prediction time."""
    def __init__(self, F=20, T=25, **kw):
        super().__init__(**kw)
        self.F, self.T = F, T

    def call(self, x, training=None):
        if not training:
            return x
        b = tf.shape(x)[0]
        fi = tf.range(128)[None, :, None, None]
        ti = tf.range(130)[None, None, :, None]
        f0 = tf.random.uniform([b, 1, 1, 1], 0, 128 - self.F, tf.int32)
        fw = tf.random.uniform([b, 1, 1, 1], 0, self.F, tf.int32)
        t0 = tf.random.uniform([b, 1, 1, 1], 0, 130 - self.T, tf.int32)
        tw = tf.random.uniform([b, 1, 1, 1], 0, self.T, tf.int32)
        mask = ((fi >= f0) & (fi < f0 + fw)) | ((ti >= t0) & (ti < t0 + tw))
        return tf.where(mask, 0.0, x)

    def get_config(self):
        return {**super().get_config(), "F": self.F, "T": self.T}


def get_model():
    return tf.keras.models.load_model(
        MODEL_DIR / "soundsense_v2.keras",
        custom_objects={"SpecMask": SpecMask},
    )