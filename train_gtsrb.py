"""Train TrafficSignNet (PyImageSearch architecture) on GTSRB.

Usage:
    python3 train_gtsrb.py --data ~/datasets/gtsrb --epochs 30

--data is the folder you unzipped the Kaggle archive into, i.e. the one that
contains Train.csv, Test.csv, Train/ and Test/.

Outputs (in ./output):
    trafficsignnet.keras   best model (by validation accuracy)
    report.txt             per-class precision/recall on the official Test set
    training_plot.png      loss/accuracy curves (handy for the report)
"""
import argparse
import csv
import os

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from sign_preprocess import CLASS_NAMES, NUM_CLASSES, IMG_SIZE, preprocess


def load_split(base_dir, csv_name):
    csv_path = os.path.join(base_dir, csv_name)
    if not os.path.isfile(csv_path):
        raise SystemExit(f"Can't find {csv_path}. --data must point at the folder "
                         "containing Train.csv / Test.csv.")
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    images, labels = [], []
    for i, row in enumerate(rows, 1):
        img = cv2.imread(os.path.join(base_dir, row["Path"]))
        if img is None:
            print(f"  warning: could not read {row['Path']}, skipping")
            continue
        images.append(preprocess(img))
        labels.append(int(row["ClassId"]))
        if i % 5000 == 0:
            print(f"  {csv_name}: {i}/{len(rows)}")
    return np.array(images, dtype="float32"), np.array(labels, dtype="int64")


def build_trafficsignnet(num_classes):
    """TrafficSignNet as published by PyImageSearch (Rosebrock, 2019)."""
    m = models.Sequential(name="TrafficSignNet")
    m.add(layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)))
    # CONV => RELU => BN => POOL
    m.add(layers.Conv2D(8, (5, 5), padding="same", activation="relu"))
    m.add(layers.BatchNormalization())
    m.add(layers.MaxPooling2D((2, 2)))
    # (CONV => RELU => BN) * 2 => POOL
    for filters in (16, 32):
        m.add(layers.Conv2D(filters, (3, 3), padding="same", activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.Conv2D(filters, (3, 3), padding="same", activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D((2, 2)))
    # FC => RELU => BN => DROPOUT, twice
    m.add(layers.Flatten())
    for _ in range(2):
        m.add(layers.Dense(128, activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.Dropout(0.5))
    m.add(layers.Dense(num_classes, activation="softmax"))
    return m


def save_plot(history, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot")
        return
    h = history.history
    plt.figure(figsize=(8, 5))
    for key in ("loss", "val_loss", "accuracy", "val_accuracy"):
        plt.plot(h[key], label=key)
    plt.xlabel("Epoch")
    plt.title("TrafficSignNet on GTSRB")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing Train.csv/Test.csv")
    ap.add_argument("--out", default="output")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("Loading training images ...")
    X, y = load_split(args.data, "Train.csv")
    print("Loading test images ...")
    testX, testY = load_split(args.data, "Test.csv")
    print(f"train {X.shape}, test {testX.shape}")

    # Note: GTSRB train images come in tracks of ~30 near-identical frames,
    # so this random split leaks and val accuracy will read a bit high.
    # The honest number is the Test-set accuracy printed at the end.
    trainX, valX, trainY, valY = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=42)

    # Some classes have 10x more images than others -> weight the rare ones up
    counts = np.bincount(trainY, minlength=NUM_CLASSES)
    class_weight = {i: len(trainY) / (NUM_CLASSES * c) for i, c in enumerate(counts)}

    to_cat = tf.keras.utils.to_categorical
    trainY_c, valY_c = to_cat(trainY, NUM_CLASSES), to_cat(valY, NUM_CLASSES)

    # No flips: a flipped "turn left" is a "turn right"!
    aug = ImageDataGenerator(rotation_range=10, zoom_range=0.15,
                             width_shift_range=0.1, height_shift_range=0.1,
                             shear_range=0.15, fill_mode="nearest")

    model = build_trafficsignnet(NUM_CLASSES)
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    model_path = os.path.join(args.out, "trafficsignnet.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_accuracy",
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=3, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                         restore_best_weights=True),
    ]

    history = model.fit(
        aug.flow(trainX, trainY_c, batch_size=args.batch),
        steps_per_epoch=len(trainX) // args.batch,
        validation_data=(valX, valY_c),
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
    )
    save_plot(history, os.path.join(args.out, "training_plot.png"))

    print("Evaluating on the official GTSRB Test set ...")
    preds = model.predict(testX, batch_size=256).argmax(axis=1)
    acc = (preds == testY).mean()
    report = classification_report(testY, preds, labels=list(range(NUM_CLASSES)),
                                   target_names=CLASS_NAMES, digits=3)
    print(report)
    print(f"Test accuracy: {acc:.4f}")
    with open(os.path.join(args.out, "report.txt"), "w") as f:
        f.write(report + f"\nTest accuracy: {acc:.4f}\n")
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()