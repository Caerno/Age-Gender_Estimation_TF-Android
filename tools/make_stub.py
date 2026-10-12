"""Заглушка .tflite с тем же контрактом, что экспорт модели (FORK.md):
вход image [1,224,224,3] float32 0..255 → age [1,1], gender [1,1], race [1,5], face [1,1].
Веса случайные — только для проверки оболочки и check_model.py, не для ответов.
Запуск: python tools/make_stub.py  → tools/stub/stub_random.tflite"""
import pathlib
import numpy as np
import tensorflow as tf

IMG = 224
AGES = np.arange(117, dtype=np.float32)
L = tf.keras.layers
inp = tf.keras.Input((IMG, IMG, 3))
x = L.Flatten()(L.AveragePooling2D(28)(L.Rescaling(1 / 255.0)(inp)))
x = L.Dense(16, activation="relu")(x)
model = tf.keras.Model(inp, [L.Dense(1)(x), L.Dense(1)(x), L.Dense(5)(x), L.Dense(117)(x)])


@tf.function(input_signature=[tf.TensorSpec([1, IMG, IMG, 3], tf.float32, name="image")])
def serve(image):
    f, g, r, a = model(image, training=False)
    return {"face": tf.sigmoid(f), "gender": tf.sigmoid(g), "race": tf.nn.softmax(r),
            "age": tf.reduce_sum(tf.nn.softmax(a) * AGES[None], -1, keepdims=True)}


out = pathlib.Path(__file__).parent / "stub"
mod = tf.Module()
mod.model, mod.serve = model, serve
tf.saved_model.save(mod, str(out / "sm"), signatures={"serving_default": serve})
conv = tf.lite.TFLiteConverter.from_saved_model(str(out / "sm"))
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
(out / "stub_random.tflite").write_bytes(conv.convert())
print("ok", out / "stub_random.tflite")
