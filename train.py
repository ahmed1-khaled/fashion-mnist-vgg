import argparse, csv
from pathlib import Path
import numpy as np
import tensorflow as tf

def prepare_images(images):
    x = tf.convert_to_tensor(images[..., np.newaxis], dtype=tf.float32)
    x = tf.image.resize(x, (32, 32))
    return (x / 255.0).numpy().astype("float32")

def load_data(smoke=False):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train, x_test = prepare_images(x_train), prepare_images(x_test)
    x_val, y_val = x_train[-10000:], y_train[-10000:]
    x_train, y_train = x_train[:-10000], y_train[:-10000]
    if smoke:
        x_train, y_train = x_train[:1024], y_train[:1024]
        x_val, y_val = x_val[:512], y_val[:512]
        x_test, y_test = x_test[:512], y_test[:512]
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)

def build_vgg_model(variant="VGG16", width_multiplier=0.5):
    depths = {"VGG16": [2, 2, 3, 3, 3], "VGG19": [2, 2, 4, 4, 4]}
    if variant not in depths:
        raise ValueError("variant must be VGG16 or VGG19")
    base_filters = [32, 64, 128, 192, 192]
    inputs = tf.keras.Input(shape=(32, 32, 1), name="image")
    x = inputs
    for block, (base, count) in enumerate(zip(base_filters, depths[variant]), 1):
        filters = max(16, int(base * width_multiplier))
        for layer in range(1, count + 1):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False,
                                       kernel_initializer="he_normal")(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(512, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(10, activation="softmax")(x)
    model = tf.keras.Model(inputs, out, name=f"{variant.lower()}_fashion_mnist")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
                  metrics=["accuracy"])
    return model

def train_one(name, data, epochs, batch_size, width, save_models):
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = data
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model = build_vgg_model(name, width)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                         patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=2, min_lr=1e-5)
    ]
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                        epochs=epochs, batch_size=batch_size, callbacks=callbacks,
                        shuffle=True, verbose=2)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    best = int(np.argmax(history.history["val_accuracy"]))
    result = {
        "model": name, "best_epoch": best + 1,
        "train_accuracy": float(history.history["accuracy"][best]),
        "validation_accuracy": float(history.history["val_accuracy"][best]),
        "test_accuracy": float(test_acc), "test_loss": float(test_loss),
        "parameters": int(model.count_params())
    }
    if save_models:
        Path("artifacts").mkdir(exist_ok=True)
        model.save(Path("artifacts") / f"{name.lower()}_fashion_mnist.keras")
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width-multiplier", type=float, default=0.5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    print("TensorFlow:", tf.__version__)
    print("GPU devices:", tf.config.list_physical_devices("GPU"))
    print("Loading Fashion-MNIST")
    data = load_data(args.smoke)
    rows = []
    for name in ("VGG16", "VGG19"):
        print("Training", name)
        rows.append(train_one(name, data, 1 if args.smoke else args.epochs,
                              args.batch_size, args.width_multiplier,
                              save_models=not args.smoke))
    Path("reports").mkdir(exist_ok=True)
    out = Path("reports") / ("smoke-test-results.csv" if args.smoke else "model-comparison.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print("Smoke test only; not a performance benchmark." if args.smoke else "Full comparison complete.")

if __name__ == "__main__":
    main()
