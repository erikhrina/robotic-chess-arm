import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from pathlib import Path

# ---------------------------
# Architecture: SMALL model
# (matches small_model.py)
# ---------------------------
def residual_block_small(x, filters):
    skip = x
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([x, skip])
    x = layers.ReLU()(x)
    return x

def build_chess_model_small(filters=128, num_blocks=10):
    inputs = keras.Input(shape=(8, 8, 18), name="board")
    x = layers.Conv2D(filters, 3, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    for _ in range(num_blocks):
        x = residual_block_small(x, filters)

    # Policy head
    policy = layers.Conv2D(2, 1, padding="same")(x)
    policy = layers.BatchNormalization()(policy)
    policy = layers.ReLU()(policy)
    policy = layers.Flatten()(policy)
    policy = layers.Dense(4672, activation="softmax", name="policy")(policy)

    # Value head
    value = layers.Conv2D(1, 1, padding="same")(x)
    value = layers.BatchNormalization()(value)
    value = layers.ReLU()(value)
    value = layers.Flatten()(value)
    value = layers.Dense(256, activation="relu")(value)
    value = layers.Dense(1, activation="tanh", name="value")(value)

    return Model(inputs=inputs, outputs=[policy, value], name="chess_small")


# ---------------------------
# Architecture: LARGE model
# (matches large_model.py: SE blocks)
# ---------------------------
def se_block(x, filters, ratio=16):
    se = layers.GlobalAveragePooling2D()(x)
    se = layers.Dense(filters // ratio, activation="relu")(se)
    se = layers.Dense(filters, activation="sigmoid")(se)
    se = layers.Reshape((1, 1, filters))(se)
    return layers.Multiply()([x, se])

def residual_block_large(x, filters):
    skip = x
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = se_block(x, filters)
    x = layers.Add()([x, skip])
    x = layers.ReLU()(x)
    return x

def build_chess_model_large(filters=256, num_blocks=20):
    inputs = keras.Input(shape=(8, 8, 18), name="board")
    x = layers.Conv2D(filters, 3, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    for _ in range(num_blocks):
        x = residual_block_large(x, filters)

    # Policy head
    policy = layers.Conv2D(2, 1, padding="same")(x)
    policy = layers.BatchNormalization()(policy)
    policy = layers.ReLU()(policy)
    policy = layers.Flatten()(policy)
    policy = layers.Dense(4672, activation="softmax", name="policy")(policy)

    # Value head
    value = layers.Conv2D(1, 1, padding="same")(x)
    value = layers.BatchNormalization()(value)
    value = layers.ReLU()(value)
    value = layers.Flatten()(value)
    value = layers.Dense(256, activation="relu")(value)
    value = layers.Dense(1, activation="tanh", name="value")(value)

    return Model(inputs=inputs, outputs=[policy, value], name="chess_large")


def resave(weights_path: str, out_keras_path: str, kind: str):
    weights_path = Path(weights_path)
    out_keras_path = Path(out_keras_path)
    out_keras_path.parent.mkdir(parents=True, exist_ok=True)

    if kind == "small":
        model = build_chess_model_small(filters=128, num_blocks=10)
    elif kind == "large":
        model = build_chess_model_large(filters=256, num_blocks=20)
    else:
        raise ValueError("kind must be 'small' or 'large'")

    # Load weights (by name/order, must match exact architecture)
    model.load_weights(str(weights_path))

    # Save a Windows-native .keras
    model.save(str(out_keras_path), include_optimizer=False)
    print(f"[OK] Saved: {out_keras_path.resolve()}")


if __name__ == "__main__":
    # TODO: update these to your actual weights filenames/paths
    resave(
        weights_path=r"Model\Model_Training\Models\chess_128f_10b_3500k\chess_128f_10b_3500k.weights.h5",
        out_keras_path=r"Model\Model_Training\Models\chess_128f_10b_3500k\chess_128f_10b_3500k_best_model_WIN.keras",
        kind="small",
    )

    resave(
        weights_path=r"Model\Model_Training\Models\chess_256f_20b_3500k\chess_256f_20b_3500k.weights.h5",
        out_keras_path=r"Model\Model_Training\Models\chess_256f_20b_3500k\chess_256f_20b_3500k_best_model_WIN.keras",
        kind="large",
    )
