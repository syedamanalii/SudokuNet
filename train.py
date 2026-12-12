import os
import glob
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.callbacks import Callback
from PIL import Image, ImageDraw, ImageFont

import model as model_module

print("Building model...")
net = model_module.get_model()
net.summary()

print("\nLoading MNIST...")  
(x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()

mask_tr = y_tr > 0;  mask_te = y_te > 0
x_tr = x_tr[mask_tr];  y_tr = y_tr[mask_tr] - 1
x_te = x_te[mask_te];  y_te = y_te[mask_te] - 1

def resize_batch(imgs):
    return np.array([
        tf.image.resize(im.reshape(28, 28, 1), [32, 32]).numpy()
        for im in imgs
    ], dtype=np.float32) / 255.0

x_tr = resize_batch(x_tr)
x_te = resize_batch(x_te)
print(f"  Train: {len(x_tr):,}   Test: {len(x_te):,}")

print("\nGenerating synthetic digits...")

FONT_PATHS = [
    "C:/Windows/Fonts/*.ttf",
    "C:/Windows/Fonts/*.otf",
    "/usr/share/fonts/**/*.ttf",
    "/usr/local/share/fonts/**/*.ttf",
    "/Library/Fonts/*.ttf",
    "/System/Library/Fonts/*.ttf",
    os.path.expanduser("~/Library/Fonts/*.ttf"),
]
SKIP = [
    'emoji', 'symbol', 'wingding', 'webding', 'icon', 'awesome',
    'cjk', 'chinese', 'japanese', 'korean', 'arabic', 'hebrew',
    'color', 'marlett', 'mtextra', 'braille', 'dingbat',
]

fonts = sorted(set(
    p for pattern in FONT_PATHS
    for p in glob.glob(pattern, recursive=True)
    if not any(s in os.path.basename(p).lower() for s in SKIP)
))
print(f"  Found {len(fonts)} fonts")


def render_digit(char, font_path, size, ox=0, oy=0):
    try:
        font = ImageFont.truetype(font_path, size=size)
    except Exception:
        return None

    img  = Image.new('L', (32, 32), 0)
    draw = ImageDraw.Draw(img)
    try:
        bb = draw.textbbox((0, 0), char, font=font)
    except Exception:
        return None

    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    if tw == 0 or th == 0:
        return None

    draw.text(((32 - tw) // 2 - bb[0] + ox, (32 - th) // 2 - bb[1] + oy),
              char, fill=255, font=font)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.reshape(32, 32, 1) if arr.max() > 0.1 else None


SIZES   = [18, 20, 22, 24, 26, 28]
OFFSETS = [(-2,-2),(-2,0),(-2,2),(0,-2),(0,0),(0,2),(2,-2),(2,0),(2,2)]

syn_imgs, syn_lbls, bad = [], [], 0

for fp in fonts:
    ok = False
    for digit in range(1, 10):
        for sz in SIZES:
            for ox, oy in OFFSETS:
                img = render_digit(str(digit), fp, sz, ox, oy)
                if img is not None:
                    syn_imgs.append(img)
                    syn_lbls.append(digit - 1)
                    ok = True
    if not ok:
        bad += 1

if syn_imgs:
    x_syn = np.array(syn_imgs, dtype=np.float32)
    y_syn = np.array(syn_lbls, dtype=np.int64)
    print(f"  {len(x_syn):,} synthetic images ({len(fonts)-bad} fonts, {bad} skipped)")
else:
    print("  WARNING: no synthetic images — training on MNIST only")
    x_syn = np.zeros((0, 32, 32, 1), dtype=np.float32)
    y_syn = np.zeros(0, dtype=np.int64)

print("\nCombining datasets...")
x_all = np.concatenate([x_tr, x_syn], axis=0)
y_all = np.concatenate([y_tr, y_syn],  axis=0)
idx   = np.random.permutation(len(x_all))
x_all, y_all = x_all[idx], y_all[idx]

n_syn_test = max(0, len(x_syn) // 10)
if n_syn_test > 0:
    x_te_all = np.concatenate([x_te, x_syn[-n_syn_test:]])
    y_te_all = np.concatenate([y_te, y_syn[-n_syn_test:]])
else:
    x_te_all, y_te_all = x_te, y_te

print(f"  Train: {len(x_all):,}   Test: {len(x_te_all):,}")


def augment(images):
    out = images.copy()
    for i in range(len(out)):
        g = out[i, :, :, 0]
        if np.random.rand() < 0.65:
            ks = np.random.choice([3, 5])
            g  = cv2.GaussianBlur(g, (ks, ks), np.random.uniform(0.3, 2.0))
        if np.random.rand() < 0.50:
            g = np.clip(g + np.random.normal(0, np.random.uniform(0.01, 0.07), g.shape).astype(np.float32), 0, 1)
        if np.random.rand() < 0.50:
            g = np.clip(g + np.random.uniform(-0.25, 0.25), 0, 1)
        if np.random.rand() < 0.50:
            g = np.clip((g - 0.5) * np.random.uniform(0.6, 1.4) + 0.5, 0, 1)
        if np.random.rand() < 0.50:
            M = cv2.getRotationMatrix2D((16, 16), np.random.uniform(-12, 12), 1.0)
            g = cv2.warpAffine(g, M, (32, 32), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if np.random.rand() < 0.50:
            M = np.float32([[1, 0, np.random.uniform(-3, 3)], [0, 1, np.random.uniform(-3, 3)]])
            g = cv2.warpAffine(g, M, (32, 32), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[i, :, :, 0] = g
    return out


class AugGen(tf.keras.utils.Sequence):
    def __init__(self, x, y, bs=64):
        self.x, self.y, self.bs = x, y, bs
        self.idx = np.arange(len(x))
        np.random.shuffle(self.idx)

    def __len__(self):
        return int(np.ceil(len(self.x) / self.bs))

    def __getitem__(self, i):
        bi = self.idx[i * self.bs:(i + 1) * self.bs]
        return augment(self.x[bi].copy()), self.y[bi]

    def on_epoch_end(self):
        np.random.shuffle(self.idx)


class Stop96(Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if logs.get('accuracy', 0) > 0.96 and logs.get('val_accuracy', 0) > 0.96:
            print(f"\n  Reached 96%+ at epoch {epoch+1}. Stopping.")
            self.model.stop_training = True


print("\nTraining...")
net.fit(
    AugGen(x_all, y_all, bs=64),
    epochs=20,
    validation_data=(x_te_all, y_te_all),
    callbacks=[
        Stop96(),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_accuracy', factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
    ],
)

_, acc = net.evaluate(x_te_all, y_te_all, verbose=0)
print(f"\nTest accuracy: {acc * 100:.2f}%")

if n_syn_test > 0:
    _, ha = net.evaluate(x_te,               y_te,               verbose=0)
    _, sa = net.evaluate(x_syn[-n_syn_test:], y_syn[-n_syn_test:], verbose=0)
    print(f"  Handwritten: {ha * 100:.2f}%")
    print(f"  Printed:     {sa * 100:.2f}%")

net.save("model.hdf5")
print("\nSaved: model.hdf5  —  run python app.py")
