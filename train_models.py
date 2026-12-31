"""Retrain 8-class CNN-BiLSTM (dataset_activity + dataset_cctv_riders) and Helmet Head Classifier."""

from __future__ import annotations

import gc
import json
import math
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_ROOTS = [Path("dataset_activity"), Path("dataset_cctv_riders")]
HEADS_DIR = Path("dataset_cctv_heads")
OUTPUT_DIR = Path("outputs_activity")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
PAPER_CLASSES = [
    "normal",
    "no_helmet",
    "phone_use",
    "triple_riding",
    "weaving",
    "dangerous_overtaking",
    "smoking",
    "overtaking",
    "distracted_riding",
]

SEQ_LEN = 16
IMG_SIZE = 112
BATCH_SIZE = 4
EPOCHS = 8


def train_helmet_classifier() -> None:
    print("\n================ 1) TRAINING HELMET HEAD CLASSIFIER ================")
    records = []
    for lbl_idx, cls_name in enumerate(["helmet", "no_helmet"]):
        folder = HEADS_DIR / cls_name
        for p in sorted(folder.glob("*.png")):
            img = cv2.imread(str(p))
            if img is None:
                continue
            img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            records.append((img, lbl_idx))

    Xh = np.asarray([r[0] for r in records], dtype=np.float32) / 255.0
    yh = np.asarray([r[1] for r in records], dtype=np.int32)
    print(f"Total head images: {len(Xh)} (helmet={(yh==0).sum()}, no_helmet={(yh==1).sum()})")

    idx_tr, idx_va = train_test_split(np.arange(len(yh)), test_size=0.2, random_state=SEED, stratify=yh)
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=yh[idx_tr])
    cw_dict = {0: float(cw[0]), 1: float(cw[1])}

    inputs = keras.Input(shape=(96, 96, 3), name="head_input")
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.Rescaling(scale=2.0, offset=-1.0)(x)
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(96, 96, 3))
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="no_helmet_prob")(x)
    h_model = keras.Model(inputs=inputs, outputs=outputs, name="Helmet_Head_Classifier")
    h_model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])

    h_model.fit(
        Xh[idx_tr], yh[idx_tr],
        validation_data=(Xh[idx_va], yh[idx_va]),
        epochs=12,
        batch_size=32,
        class_weight=cw_dict,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)],
        verbose=2,
    )

    preds = (h_model.predict(Xh[idx_va], verbose=0).flatten() >= 0.5).astype(int)
    h_acc = float(accuracy_score(yh[idx_va], preds))
    h_f1 = float(f1_score(yh[idx_va], preds, average="macro", zero_division=0))
    print(f"Helmet Classifier Val Accuracy: {h_acc*100:.2f}% | Val F1 Macro: {h_f1*100:.2f}%")

    h_model.save(OUTPUT_DIR / "helmet_head_classifier.keras")
    with open(OUTPUT_DIR / "helmet_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_images": int(len(Xh)),
                "helmet_count": int((yh == 0).sum()),
                "no_helmet_count": int((yh == 1).sum()),
                "val_accuracy": h_acc,
                "val_f1_macro": h_f1,
                "labels": ["helmet", "no_helmet"],
                "img_size": 96,
            },
            f,
            indent=4,
        )


def sample_frames(path: str, seq_len: int = SEQ_LEN, size: int = IMG_SIZE) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return None
        idxs = np.linspace(0, total - 1, seq_len).astype(int)
        frames = []
        last = None
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                if last is None:
                    return None
                frame = last.copy()
            else:
                frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                last = frame.copy()
            frames.append(frame)
        return np.asarray(frames, dtype=np.uint8)
    finally:
        cap.release()


class ClipSequence(keras.utils.Sequence):
    def __init__(self, X, y, indices, num_classes, batch_size=BATCH_SIZE, augment=False, sample_weights=None, shuffle=False, seed=SEED, **kwargs):
        super().__init__(**kwargs)
        self.X = X
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int32)
        self.num_classes = num_classes
        self.bs = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.sample_weights = sample_weights
        self.order = np.arange(len(self.indices))
        self.rng = np.random.default_rng(seed)
        if self.shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return math.ceil(len(self.indices) / self.bs)

    def __getitem__(self, i):
        start = i * self.bs
        end = min(start + self.bs, len(self.indices))
        batch_idx = self.indices[self.order[start:end]]
        xb = self.X[batch_idx].astype(np.float32) / 255.0
        if self.augment:
            for j in range(len(xb)):
                if self.rng.random() < 0.5:
                    xb[j] = xb[j, :, :, ::-1, :]
                if self.rng.random() < 0.5:
                    xb[j] = np.clip(xb[j] * self.rng.uniform(0.85, 1.15), 0.0, 1.0)
        yb = keras.utils.to_categorical(self.y[batch_idx], num_classes=self.num_classes).astype(np.float32)
        if self.sample_weights is not None:
            return xb, yb, self.sample_weights[batch_idx]
        return xb, yb

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def train_cnn_bilstm() -> None:
    print("\n================ 2) TRAINING 8-CLASS CNN-BiLSTM ================")
    records = []
    for root in DATA_ROOTS:
        if not root.exists():
            continue
        for label in PAPER_CLASSES:
            folder = root / label
            if not folder.exists():
                continue
            for p in sorted(folder.rglob("*")):
                if p.suffix.lower() in VIDEO_EXTS:
                    records.append({"path": str(p), "label": label, "source_split": None, "source": root.name})

    df = pd.DataFrame(records)
    CLASSES = [c for c in PAPER_CLASSES if c in set(df["label"])]
    label_to_idx = {c: i for i, c in enumerate(CLASSES)}
    print("Kelas aktif dilatih:", CLASSES)
    print(df.groupby("label").size())

    X_list, y_list, kept = [], [], []
    for _, row in df.iterrows():
        frames = sample_frames(row["path"])
        if frames is not None:
            X_list.append(frames)
            y_list.append(label_to_idx[row["label"]])
            kept.append(row.to_dict())

    X = np.asarray(X_list, dtype=np.uint8)
    y = np.asarray(y_list, dtype=np.int32)
    kept_df = pd.DataFrame(kept).reset_index(drop=True)
    del X_list
    gc.collect()

    idx_all = np.arange(len(y))

    def safe_split(idx, test_size):
        counts = Counter(y[idx])
        strat = y[idx] if len(counts) > 0 and min(counts.values()) >= 2 else None
        return train_test_split(idx, test_size=test_size, random_state=SEED, stratify=strat)

    train_idx, temp_idx = safe_split(idx_all, 0.30)
    val_idx, test_idx = safe_split(temp_idx, 0.50)

    print(f"Split -> Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

    present = np.unique(y[train_idx])
    cw = compute_class_weight("balanced", classes=present, y=y[train_idx])
    cw_map = {int(c): float(w) for c, w in zip(present, cw)}
    all_sw = np.ones(len(y), dtype=np.float32)
    for c, w in cw_map.items():
        all_sw[y == c] = w

    # Stage 1: Extract frozen MobileNetV2 embeddings cleanly without TimeDistributed OOM
    rescaler = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_normalization")
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    gap = layers.GlobalAveragePooling2D()

    cnn_in = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    cnn_feat_model = keras.Model(cnn_in, gap(base(rescaler(cnn_in), training=False)))

    def extract_clip_embeddings(X_uint8: np.ndarray, flip_h: bool = False, brightness: float = 1.0) -> np.ndarray:
        N = len(X_uint8)
        out = np.empty((N, SEQ_LEN, 1280), dtype=np.float32)
        for i in range(N):
            frames = X_uint8[i].astype(np.float32) / 255.0
            if flip_h:
                frames = frames[:, :, ::-1, :]
            if brightness != 1.0:
                frames = np.clip(frames * brightness, 0.0, 1.0)
            out[i] = cnn_feat_model.predict(frames, batch_size=16, verbose=0)
        return out

    print("Mengekstrak fitur MobileNetV2 seluruh klip (sekali jalan)...")
    E_orig = extract_clip_embeddings(X, flip_h=False, brightness=1.0)
    # Augmented training views (ONLY for train_idx -> zero leakage into val/test)
    E_train_orig = E_orig[train_idx]
    E_train_flip = extract_clip_embeddings(X[train_idx], flip_h=True, brightness=1.0)
    E_train_bright = extract_clip_embeddings(X[train_idx], flip_h=False, brightness=1.10)

    E_train = np.concatenate([E_train_orig, E_train_flip, E_train_bright], axis=0)
    y_train_aug = np.concatenate([y[train_idx], y[train_idx], y[train_idx]], axis=0)
    sw_train_aug = np.concatenate([all_sw[train_idx], all_sw[train_idx], all_sw[train_idx]], axis=0)

    E_val = E_orig[val_idx]
    y_val_oh = keras.utils.to_categorical(y[val_idx], num_classes=len(CLASSES)).astype(np.float32)
    E_test = E_orig[test_idx]
    y_train_oh = keras.utils.to_categorical(y_train_aug, num_classes=len(CLASSES)).astype(np.float32)

    # Stage 2: Train temporal BiLSTM + Dense head cleanly for 18 epochs
    seq_in = keras.Input(shape=(SEQ_LEN, 1280), name="seq_features")
    hx = layers.Bidirectional(layers.LSTM(128, dropout=0.3, recurrent_dropout=0.0, return_sequences=False), name="bidirectional_lstm")(seq_in)
    hx = layers.Dropout(0.4, name="dropout_1")(hx)
    hx = layers.Dense(128, activation="relu", name="dense_features")(hx)
    hx = layers.Dropout(0.3, name="dropout_2")(hx)
    h_out = layers.Dense(len(CLASSES), activation="softmax", name="classification_output")(hx)
    head_model = keras.Model(seq_in, h_out, name="BiLSTM_Head")
    head_model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

    csv_path = OUTPUT_DIR / "training_log.csv"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1),
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(str(csv_path), append=False),
    ]

    history = head_model.fit(
        E_train, y_train_oh,
        sample_weight=sw_train_aug,
        validation_data=(E_val, y_val_oh),
        epochs=18,
        batch_size=16,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )

    # Stage 3: Assemble identical end-to-end CNN-BiLSTM model & transfer trained weights
    inputs = keras.Input(shape=(SEQ_LEN, IMG_SIZE, IMG_SIZE, 3), name="video_input")
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_normalization")(inputs)
    td_base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    td_base.trainable = False
    x = layers.TimeDistributed(td_base, name="time_distributed_cnn")(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D(), name="frame_feature_pooling")(x)
    x = layers.Bidirectional(layers.LSTM(128, dropout=0.3, recurrent_dropout=0.0, return_sequences=False), name="bidirectional_lstm")(x)
    x = layers.Dropout(0.4, name="dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="classification_output")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="CNN_BiLSTM_Activity_Recognition")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

    for lname in ["bidirectional_lstm", "dense_features", "classification_output"]:
        model.get_layer(lname).set_weights(head_model.get_layer(lname).get_weights())

    ckpt_path = OUTPUT_DIR / "best_cnn_bilstm_activity.keras"
    model.save(ckpt_path)
    model.save(OUTPUT_DIR / "final_cnn_bilstm_activity.keras")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="Training Accuracy", marker="o")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy", marker="o")
    axes[0].set_title("Model Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(history.history["loss"], label="Training Loss", marker="o")
    axes[1].plot(history.history["val_loss"], label="Validation Loss", marker="o")
    axes[1].set_title("Model Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_history.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    proba = head_model.predict(E_test, verbose=0)
    y_pred = np.argmax(proba, axis=1)
    y_true = y[test_idx]

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    print("\n" + classification_report(y_true, y_pred, labels=np.arange(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0))
    print(f"Accuracy={acc*100:.2f}% | Precision={prec*100:.2f}% | Recall={rec*100:.2f}% | F1={f1*100:.2f}%")

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASSES)))
    fig_cm, ax = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    plt.title("Confusion Matrix - CNN-BiLSTM Activity Recognition")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig_cm)

    rep_dict = classification_report(y_true, y_pred, labels=np.arange(len(CLASSES)), target_names=CLASSES, digits=4, zero_division=0, output_dict=True)
    pd.DataFrame(rep_dict).T.to_csv(OUTPUT_DIR / "classification_report.csv")
    pd.DataFrame({
        "Metric": ["Accuracy", "Precision Macro", "Recall Macro", "F1-Score Macro"],
        "Score": [acc, prec, rec, f1],
    }).to_csv(OUTPUT_DIR / "evaluation_metrics.csv", index=False)

    test_res = kept_df.iloc[test_idx].copy()
    test_res["actual_label"] = [CLASSES[i] for i in y_true]
    test_res["predicted_label"] = [CLASSES[i] for i in y_pred]
    test_res["confidence"] = np.max(proba, axis=1)
    test_res["correct"] = test_res["actual_label"] == test_res["predicted_label"]
    test_res.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    model.save(OUTPUT_DIR / "cnn_bilstm_activity_final.keras")
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": CLASSES,
                "mode": "folder",
                "seq_len": SEQ_LEN,
                "img_size": IMG_SIZE,
                "num_classes": len(CLASSES),
                "model": "CNN-BiLSTM",
                "accuracy": acc,
                "precision_macro": prec,
                "recall_macro": rec,
                "f1_macro": f1,
                "data_roots": [str(r) for r in DATA_ROOTS],
            },
            f,
            indent=4,
        )
    kept_df.to_csv(OUTPUT_DIR / "clips_used.csv", index=False)


if __name__ == "__main__":
    if not (OUTPUT_DIR / "helmet_head_classifier.keras").exists():
        train_helmet_classifier()
        keras.backend.clear_session()
        gc.collect()
    train_cnn_bilstm()
