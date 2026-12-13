"""Train TrafficSignNet on GTSRB and export it for the sign_detector node.

Based on PyImageSearch, "Traffic Sign Classification with Keras and Deep
Learning" (Rosebrock, 2019), ported to TensorFlow 2.15 / Keras 2.

How it fits the system:
    GTSRB (Kaggle layout) -> crop to Roi -> sign_robot.preprocess.preprocess()
    -> TrafficSignNet (43 classes) -> trafficsignnet.keras
    The model and signnames.csv are then copied into
    ros2_ws/src/sign_robot/models/, where sign_detector loads them. Training
    uses the *same* preprocess() as the detector, so the two cannot drift.

Usage:
    python3 training/train_trafficsignnet.py --dataset training/data \
        --output training/output --epochs 30
    # quick smoke test on a small subset:
    python3 training/train_trafficsignnet.py --epochs 1 --limit 2000 --no-export

Outputs (in --output):
    trafficsignnet.keras        model with the best validation accuracy
    training_plot.png           loss and accuracy curves
    confusion_matrix.png        row-normalised confusion matrix on Test.csv
    classification_report.txt   per-class precision/recall/F1 on Test.csv
"""
import argparse
import csv
import os
import shutil
import sys
import time
from multiprocessing import Pool
from typing import Dict, List, Tuple

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = os.path.join(REPO_ROOT, 'ros2_ws', 'src', 'sign_robot')
sys.path.insert(0, PKG_DIR)
from sign_robot.preprocess import IMG_SIZE, preprocess  # noqa: E402

NUM_CLASSES = 43
SIGNNAMES_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'signnames.csv')
MODEL_NAME = 'trafficsignnet.keras'
VAL_FRACTION = 0.1          # held out from Train.csv; Test.csv is only used once, at the end
SLOW_EPOCH_S = 180          # AGENTS.md: warn and suggest Colab above ~3 min/epoch
SEED = 42


# ---------------------------------------------------------------- data loading
def _load_one(args: Tuple[str, Dict[str, str]]) -> Tuple[np.ndarray, int]:
    """Read one image, crop it to its Roi box and preprocess it.

    Cropping matches what the detector does: it feeds the model a tight
    square around the sign, not a whole scene.
    """
    base_dir, row = args
    img = cv2.imread(os.path.join(base_dir, row['Path']))
    if img is None:
        return None, -1
    h, w = img.shape[:2]
    x1 = max(0, int(row['Roi.X1']))
    y1 = max(0, int(row['Roi.Y1']))
    x2 = min(w, int(row['Roi.X2']) + 1)  # Roi.X2/Y2 are inclusive
    y2 = min(h, int(row['Roi.Y2']) + 1)
    if x2 > x1 and y2 > y1:
        img = img[y1:y2, x1:x2]
    return preprocess(img), int(row['ClassId'])


def load_split(base_dir: str, csv_name: str, limit: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Load one Kaggle GTSRB split (Train.csv or Test.csv) as arrays."""
    csv_path = os.path.join(base_dir, csv_name)
    if not os.path.isfile(csv_path):
        raise SystemExit(f"Can't find {csv_path}. --dataset must contain Train.csv / Test.csv.")
    with open(csv_path, newline='') as f:
        rows = list(csv.DictReader(f))
    if limit:
        # Random (not first-N) subset so every class can appear in a smoke test.
        rng = np.random.default_rng(SEED)
        rows = [rows[i] for i in rng.choice(len(rows), size=min(limit, len(rows)), replace=False)]

    t0 = time.time()
    with Pool() as pool:  # CLAHE is CPU-bound; use every core
        results = pool.map(_load_one, [(base_dir, r) for r in rows], chunksize=256)
    images = [img for img, label in results if label >= 0]
    labels = [label for _, label in results if label >= 0]
    skipped = len(rows) - len(labels)
    print(f'[INFO] {csv_name}: {len(labels)} images in {time.time() - t0:.1f}s'
          + (f' ({skipped} unreadable, skipped)' if skipped else ''))
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int64)


def read_sign_names(path: str) -> List[str]:
    with open(path, newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r['ClassId']))
    return [r['SignName'] for r in rows]


# ---------------------------------------------------------------- model
def build_trafficsignnet(num_classes: int):
    """TrafficSignNet as published by PyImageSearch (channels last)."""
    from tensorflow.keras import layers, models

    m = models.Sequential(name='TrafficSignNet')
    m.add(layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)))
    # CONV => RELU => BN => POOL
    m.add(layers.Conv2D(8, (5, 5), padding='same'))
    m.add(layers.Activation('relu'))
    m.add(layers.BatchNormalization())
    m.add(layers.MaxPooling2D((2, 2)))
    # [CONV => RELU => BN] * 2 => POOL, for 16 and then 32 filters
    for filters in (16, 32):
        for _ in range(2):
            m.add(layers.Conv2D(filters, (3, 3), padding='same'))
            m.add(layers.Activation('relu'))
            m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D((2, 2)))
    # [FC => RELU => BN => DROPOUT] * 2
    m.add(layers.Flatten())
    for _ in range(2):
        m.add(layers.Dense(128))
        m.add(layers.Activation('relu'))
        m.add(layers.BatchNormalization())
        m.add(layers.Dropout(0.5))
    m.add(layers.Dense(num_classes))
    m.add(layers.Activation('softmax'))
    return m


# ---------------------------------------------------------------- outputs
def save_training_plot(history: Dict[str, List[float]], path: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(history['loss']) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_loss.plot(epochs, history['loss'], label='train')
    ax_loss.plot(epochs, history['val_loss'], label='validation')
    ax_loss.set(title='Loss', xlabel='Epoch', ylabel='Categorical cross-entropy')
    ax_acc.plot(epochs, history['accuracy'], label='train')
    ax_acc.plot(epochs, history['val_accuracy'], label='validation')
    ax_acc.set(title='Accuracy', xlabel='Epoch', ylabel='Accuracy')
    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle('TrafficSignNet on GTSRB')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, path: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES), normalize='true')
    fig, ax = plt.subplots(figsize=(12, 11))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
    ax.set(title='Confusion matrix on GTSRB Test (row-normalised)',
           xlabel='Predicted ClassId', ylabel='True ClassId',
           xticks=range(NUM_CLASSES), yticks=range(NUM_CLASSES))
    ax.tick_params(labelsize=7)
    # Highlight the four classes the robot acts on.
    for cid in (14, 33, 34, 35):
        ax.get_xticklabels()[cid].set_color('red')
        ax.get_yticklabels()[cid].set_color('red')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', default=os.path.join(REPO_ROOT, 'training', 'data'),
                   help='folder containing Train.csv, Test.csv, Train/, Test/')
    p.add_argument('--output', default=os.path.join(REPO_ROOT, 'training', 'output'))
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--limit', type=int, default=0,
                   help='use only N random images per split (smoke test); 0 = all')
    p.add_argument('--no-export', action='store_true',
                   help='do not copy the model into ros2_ws/src/sign_robot/models/')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    sign_names = read_sign_names(SIGNNAMES_CSV)
    assert len(sign_names) == NUM_CLASSES, 'signnames.csv must list all 43 classes'

    # Load (multiprocess) BEFORE importing TensorFlow: forking a process that
    # has already started TF's thread pools can deadlock.
    print('[INFO] loading data...')
    train_x, train_y = load_split(args.dataset, 'Train.csv', args.limit)
    test_x, test_y = load_split(args.dataset, 'Test.csv', args.limit)

    import tensorflow as tf
    from sklearn.metrics import classification_report
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    tf.keras.utils.set_random_seed(SEED)

    # Stratified hold-out for validation / checkpoint selection. Test.csv stays
    # untouched until the final evaluation, so the reported accuracy is honest.
    stratify = train_y if np.bincount(train_y).min() >= 2 else None
    train_x, val_x, train_y, val_y = train_test_split(
        train_x, train_y, test_size=VAL_FRACTION, stratify=stratify, random_state=SEED)

    to_onehot = tf.keras.utils.to_categorical
    train_oh = to_onehot(train_y, NUM_CLASSES)
    val_oh = to_onehot(val_y, NUM_CLASSES)

    # GTSRB is imbalanced (e.g. ~2000 "50 km/h" vs ~200 "20 km/h"), so rare
    # classes are weighted up: weight = max class count / class count.
    counts = np.bincount(train_y, minlength=NUM_CLASSES).astype(np.float64)
    class_weight = {i: float(counts.max() / max(c, 1.0)) for i, c in enumerate(counts)}

    # No flips: a mirrored "turn left" is a "turn right", which would teach
    # the network exactly the wrong thing for this robot.
    augment = ImageDataGenerator(
        rotation_range=10, zoom_range=0.15, width_shift_range=0.1,
        height_shift_range=0.1, shear_range=0.15, horizontal_flip=False,
        vertical_flip=False, fill_mode='nearest')

    # TF 2.15 rejects Adam(decay=...); this schedule reproduces the tutorial's
    # per-iteration decay: lr = 1e-3 / (1 + decay_rate * step).
    lr = tf.keras.optimizers.schedules.InverseTimeDecay(
        initial_learning_rate=1e-3, decay_steps=1, decay_rate=1e-3 / (args.epochs * 0.5))
    model = build_trafficsignnet(NUM_CLASSES)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    model_path = os.path.join(args.output, MODEL_NAME)

    class EpochTimer(tf.keras.callbacks.Callback):
        """Report epoch time and warn once if training is too slow for the laptop."""

        def on_epoch_begin(self, epoch, logs=None):
            self.t0 = time.time()

        def on_epoch_end(self, epoch, logs=None):
            dt = time.time() - self.t0
            print(f'[INFO] epoch {epoch + 1} took {dt:.0f}s')
            if epoch == 0 and dt > SLOW_EPOCH_S and not args.limit:
                print(f'[WARN] one epoch took {dt:.0f}s (> {SLOW_EPOCH_S}s). '
                      f'{args.epochs} epochs will take ~{dt * args.epochs / 60:.0f} min; '
                      'consider training on Google Colab.')

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor='val_accuracy',
                                           save_best_only=True, verbose=1),
        EpochTimer(),
    ]

    print(f'[INFO] training on {len(train_y)} images, validating on {len(val_y)}...')
    history = model.fit(
        augment.flow(train_x, train_oh, batch_size=args.batch, seed=SEED),
        steps_per_epoch=max(1, len(train_x) // args.batch),
        validation_data=(val_x, val_oh),
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2)

    print('[INFO] evaluating best checkpoint on Test.csv...')
    best = tf.keras.models.load_model(model_path)
    probs = best.predict(test_x, batch_size=256, verbose=0)
    pred = probs.argmax(axis=1)
    test_acc = float((pred == test_y).mean())

    report = classification_report(test_y, pred, labels=range(NUM_CLASSES),
                                   target_names=sign_names, digits=4, zero_division=0)
    with open(os.path.join(args.output, 'classification_report.txt'), 'w') as f:
        f.write(f'TrafficSignNet - GTSRB Test set ({len(test_y)} images)\n')
        f.write(f'Test accuracy: {test_acc:.4f}\n\n{report}')
    print(report)

    save_training_plot(history.history, os.path.join(args.output, 'training_plot.png'))
    save_confusion_matrix(test_y, pred, os.path.join(args.output, 'confusion_matrix.png'))

    for cid in (14, 33, 34, 35):
        mask = test_y == cid
        if mask.any():
            print(f'[INFO] class {cid:2d} {sign_names[cid]:<20s} '
                  f'test accuracy {float((pred[mask] == cid).mean()):.4f} (n={int(mask.sum())})')
    print(f'[INFO] TEST ACCURACY: {test_acc:.4f}')

    if not args.no_export:
        models_dir = os.path.join(PKG_DIR, 'models')
        os.makedirs(models_dir, exist_ok=True)
        shutil.copy2(model_path, os.path.join(models_dir, MODEL_NAME))
        shutil.copy2(SIGNNAMES_CSV, os.path.join(models_dir, 'signnames.csv'))
        print(f'[INFO] copied {MODEL_NAME} and signnames.csv to {models_dir}')


if __name__ == '__main__':
    main()
