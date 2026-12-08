#!/usr/bin/env python3
"""Train a model that predicts the JetBot control command from
the current camera image + the K previous commands.

Usage:  python3 train.py [data_dir]        (default: ./data)
Expects data_dir/session_*/commands.csv and data_dir/session_*/images/*.jpg
Output: pathfollower.h5  and  pathfollower.json (settings needed for step 4)
"""
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------- settings
ALL = ['forward', 'left', 'right', 'stop', 'backward']  # vocabulary of the INPUT commands
CLASSES = ['forward', 'left', 'right']                  # what the model PREDICTS (prefix of ALL)
K = 4                      # how many previous commands are fed to the model
IMG_W, IMG_H = 128, 72     # images are resized to this
VAL_FRACTION = 0.2         # last 20 % of every session is used for validation
EPOCHS = 60
BATCH = 32
PREV_DROPOUT = 0.3         # during training, hide the previous commands in 30 % of samples
FLIP_PERM = [0, 2, 1, 3, 4]  # mirror image: left <-> right

assert ALL[:len(CLASSES)] == CLASSES


# ---------------------------------------------------------------- data
def load_session(folder):
    """Returns images (n,H,W,3 uint8), labels (n,) as indices into ALL."""
    images, labels = [], []
    with open(os.path.join(folder, 'commands.csv')) as f:
        for row in csv.DictReader(f):
            img = cv2.imread(os.path.join(folder, row['image']))
            if img is None or row['command'] not in ALL:
                continue
            images.append(cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA))
            labels.append(ALL.index(row['command']))
    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int64)


def make_samples(images, labels):
    """Sample i = image i + commands i-K .. i-1. Only frames whose label is in CLASSES."""
    X, P, y = [], [], []
    for i in range(K, len(labels)):
        if labels[i] >= len(CLASSES):
            continue
        prev = np.zeros((K, len(ALL)), dtype=np.float32)
        prev[np.arange(K), labels[i - K:i]] = 1.0
        X.append(images[i])
        P.append(prev.reshape(-1))
        y.append(labels[i])
    return np.array(X), np.array(P), np.array(y)


def load_dataset(data_dir):
    sessions = sorted(glob.glob(os.path.join(data_dir, 'session_*')))
    if not sessions:
        sys.exit('No session_* folders in ' + data_dir)
    parts = {'train': [], 'val': []}
    for s in sessions:
        images, labels = load_session(s)
        cut = int(len(labels) * (1.0 - VAL_FRACTION))
        # chronological split; the K frames after the cut are skipped for train,
        # so no training sample "sees" validation frames as previous commands
        parts['train'].append(make_samples(images[:cut], labels[:cut]))
        parts['val'].append(make_samples(images[cut - K:], labels[cut - K:]))
        print(s, len(labels), 'frames')
    out = {}
    for name, lst in parts.items():
        out[name] = tuple(np.concatenate([p[j] for p in lst]) for j in range(3))
    return out


def mirror(X, P, y):
    """Horizontally flipped copy; left/right labels (and previous commands) swapped."""
    Xf = X[:, :, ::-1, :].copy()
    Pf = P.reshape(len(P), K, len(ALL))[:, :, FLIP_PERM].reshape(len(P), -1)
    yf = np.array(FLIP_PERM)[y]
    return Xf, Pf, yf


class Batches(keras.utils.Sequence):
    def __init__(self, X, P, y, weights=None, train=False):
        super().__init__()  # <-- Added for Keras 3 compatibility
        self.X, self.P, self.y, self.train = X, P, y, train
        self.w = weights if weights is not None else np.ones(len(y), dtype=np.float32)
        self.order = np.arange(len(y))
        if train:
            np.random.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.y) / float(BATCH)))

    def __getitem__(self, i):
        idx = self.order[i * BATCH:(i + 1) * BATCH]
        x = self.X[idx].astype(np.float32) / 255.0
        p = self.P[idx].copy()
        if self.train:
            n = len(idx)
            x = x * np.random.uniform(0.7, 1.3, (n, 1, 1, 1))     # brightness
            x = x * np.random.uniform(0.9, 1.1, (n, 1, 1, 3))     # colour tint
            x = np.clip(x, 0.0, 1.0).astype(np.float32)
            p[np.random.rand(n) < PREV_DROPOUT] = 0.0              # force use of the image
        
        # Return inputs as a tuple (x, p) instead of a list [x, p] for Keras 3
        return (x, p), self.y[idx], self.w[idx]

    def on_epoch_end(self):
        if self.train:
            np.random.shuffle(self.order)


# ---------------------------------------------------------------- model
def build_model():
    img = keras.Input(shape=(IMG_H, IMG_W, 3), name='image')
    prev = keras.Input(shape=(K * len(ALL),), name='previous_commands')

    x = img
    for filters in (16, 32, 48, 64):
        x = layers.Conv2D(filters, 3, strides=2, padding='same', activation='relu')(x)
    x = layers.Flatten()(x)           # keep spatial layout: where the line is matters
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)

    p = layers.Dense(16, activation='relu')(prev)

    h = layers.Concatenate()([x, p])
    h = layers.Dense(32, activation='relu')(h)
    out = layers.Dense(len(CLASSES), activation='softmax', name='command')(h)

    model = keras.Model([img, prev], out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


# ---------------------------------------------------------------- main
def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'data'
    data = load_dataset(data_dir)
    Xt, Pt, yt = data['train']
    Xv, Pv, yv = data['val']

    Xf, Pf, yf = mirror(Xt, Pt, yt)           # doubles the training data
    Xt, Pt, yt = np.concatenate([Xt, Xf]), np.concatenate([Pt, Pf]), np.concatenate([yt, yf])

    counts = np.bincount(yt, minlength=len(CLASSES)).astype(np.float32)
    class_w = counts.sum() / (len(CLASSES) * np.maximum(counts, 1))
    print('train samples:', len(yt), 'per class:', dict(zip(CLASSES, counts.astype(int))))
    print('val samples  :', len(yv), 'per class:',
          dict(zip(CLASSES, np.bincount(yv, minlength=len(CLASSES)))))

    # baselines the model has to beat on the validation part
    last_prev = Pv.reshape(len(Pv), K, len(ALL))[:, -1].argmax(axis=1)
    print('baseline "always forward"        : %.3f' % np.mean(yv == 0))
    print('baseline "repeat previous command": %.3f' % np.mean(yv == last_prev))
    changed = last_prev != yv
    print('validation frames where the command changes: %d' % changed.sum())

    model = build_model()
    model.summary()

    train_seq = Batches(Xt, Pt, yt, weights=class_w[yt], train=True)
    val_seq = Batches(Xv, Pv, yv)
    callbacks = [
        keras.callbacks.ModelCheckpoint('pathfollower.h5', monitor='val_loss',
                                        save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=12,
                                      restore_best_weights=True),
    ]
    model.fit(train_seq, validation_data=val_seq, epochs=EPOCHS, callbacks=callbacks)

    # ---- evaluation of the best model
    pred = model.predict([Xv.astype(np.float32) / 255.0, Pv]).argmax(axis=1)
    print('\nvalidation accuracy: %.3f' % np.mean(pred == yv))
    if changed.any():
        print('accuracy on frames where the command changes: %.3f' % np.mean(pred[changed] == yv[changed]))
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(yv, pred):
        cm[t, p] += 1
    print('confusion matrix (rows = true, columns = predicted):')
    print('          ' + ' '.join('%8s' % c for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print('%8s  ' % c + ' '.join('%8d' % v for v in cm[i]))

    with open('pathfollower.json', 'w') as f:
        json.dump({'all': ALL, 'classes': CLASSES, 'k': K, 'img_w': IMG_W, 'img_h': IMG_H,
                   'preprocess': 'cv2 BGR, resize INTER_AREA, divide by 255'}, f, indent=2)
    print('saved pathfollower.h5 and pathfollower.json')


if __name__ == '__main__':
    main()
