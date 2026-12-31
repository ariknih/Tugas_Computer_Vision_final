"""Reusable CNN-BiLSTM + YOLOv8n + Helmet Head Classifier inference module.

Supports:
1. Fast split-stage 8-class CNN-BiLSTM inference (sequence activity & smoking/phone/triple/helmet).
2. YOLOv8n ONNX rider-unit bounding box detection & tracking (no PyTorch runtime needed).
3. Batched MobileNetV2 Helmet Head Classifier per rider head crop.
4. Annotated video/stream overlays with per-rider boxes & Indonesian violation tags.
"""

from __future__ import annotations

import base64
import csv
import datetime as dt
import inspect
import json
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from rider_detector import RiderTracker, RiderUnit, TrackState, YoloOnnxDetector

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

VIOLATION_META: dict[str, dict[str, Any]] = {
    "normal": {
        "display_name": "Normal (Aman)",
        "box_tag": "NORMAL",
        "is_violation": False,
        "severity": "aman",
        "color": "#16a34a",
        "bgr": (74, 163, 22),
        "description": "Pengendara melaju tertib dengan helm terpasang.",
    },
    "smoking": {
        "display_name": "Sedang Merokok",
        "box_tag": "SEDANG MEROKOK",
        "is_violation": True,
        "severity": "tinggi",
        "color": "#dc2626",
        "bgr": (38, 38, 220),
        "description": "Terdeteksi pengendara sedang merokok sambil berkendara / berhenti di jalan.",
    },
    "triple_riding": {
        "display_name": "Dempet Tiga (Bonceng 3)",
        "box_tag": "DEMPET TIGA",
        "is_violation": True,
        "severity": "tinggi",
        "color": "#dc2626",
        "bgr": (38, 38, 220),
        "description": "Satu sepeda motor membawa 3 orang atau lebih melebihi kapasitas aman.",
    },
    "phone_use": {
        "display_name": "Main HP",
        "box_tag": "MAIN HP",
        "is_violation": True,
        "severity": "tinggi",
        "color": "#b91c1c",
        "bgr": (28, 28, 185),
        "description": "Pengendara memegang atau menatap layar HP saat berada di motor.",
    },
    "no_helmet": {
        "display_name": "Tidak Pakai Helm",
        "box_tag": "TIDAK PAKAI HELM",
        "is_violation": True,
        "severity": "tinggi",
        "color": "#ea580c",
        "bgr": (12, 88, 234),
        "description": "Pengendara atau penumpang motor terdeteksi tidak mengenakan helm.",
    },
    "weaving": {
        "display_name": "Weaving (Zig-Zag)",
        "box_tag": "WEAVING",
        "is_violation": True,
        "severity": "tinggi",
        "color": "#dc2626",
        "bgr": (38, 38, 220),
        "description": "Manuver berpindah lajur berulang secara agresif di tengah lalu lintas.",
    },
    "overtaking": {
        "display_name": "Menyalip (Overtaking)",
        "box_tag": "MENYALIP",
        "is_violation": True,
        "severity": "sedang",
        "color": "#ea580c",
        "bgr": (12, 88, 234),
        "description": "Aktivitas mendahului kendaraan lain di ruang gerak terbatas.",
    },
    "distracted_riding": {
        "display_name": "Berkendara Terdistraksi",
        "box_tag": "TERDISTRAKSI",
        "is_violation": True,
        "severity": "sedang",
        "color": "#d97706",
        "bgr": (6, 119, 217),
        "description": "Fokus pengendara teralihkan dari jalan saat mengemudikan motor.",
    },
    "dangerous_overtaking": {
        "display_name": "Menyalip Berbahaya",
        "box_tag": "MENYALIP BAHAYA",
        "is_violation": True,
        "severity": "tinggi",
        "color": "#64748b",
        "bgr": (139, 116, 100),
        "description": "Kelas cadangan paper (folder dataset saat ini kosong / belum dilatih).",
    },
}


def get_class_meta(label: str) -> dict[str, Any]:
    return VIOLATION_META.get(
        label,
        {
            "display_name": label.replace("_", " ").title(),
            "box_tag": label.upper(),
            "is_violation": label != "normal",
            "severity": "sedang" if label != "normal" else "aman",
            "color": "#2563eb",
            "bgr": (235, 99, 37),
            "description": "Kelas aktivitas pengendara.",
        },
    )


def _encode_png_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _pick_probe_layers(cnn_base: keras.Model) -> list[tuple[str, keras.layers.Layer]]:
    candidates = [
        ("early", ["Conv1_relu", "expanded_conv_depthwise_relu"]),
        ("mid", ["block_3_expand_relu", "block_4_expand_relu", "block_2_expand_relu"]),
        ("deep", ["out_relu", "Conv_1"]),
    ]
    by_name = {layer.name: layer for layer in cnn_base.layers}
    picked: list[tuple[str, keras.layers.Layer]] = []
    for stage, names in candidates:
        for name in names:
            if name in by_name:
                picked.append((stage, by_name[name]))
                break
    return picked


def _ensure_initializer_compat() -> None:
    """Allow loading Keras 3.16+ models on older Keras 3.x lacking input_axes/output_axes."""
    for name in (
        "VarianceScaling",
        "GlorotUniform",
        "GlorotNormal",
        "HeUniform",
        "HeNormal",
        "LecunUniform",
        "LecunNormal",
    ):
        cls = getattr(keras.initializers, name, None)
        if cls is None or getattr(cls.__init__, "_axis_compat_wrapped", False):
            continue
        params = inspect.signature(cls.__init__).parameters
        if "input_axes" in params and "output_axes" in params:
            continue
        orig_init = cls.__init__

        def _make_init(fn, allowed_params):
            def _wrapped(self, *args, **kwargs):
                if "input_axes" not in allowed_params:
                    kwargs.pop("input_axes", None)
                if "output_axes" not in allowed_params:
                    kwargs.pop("output_axes", None)
                return fn(self, *args, **kwargs)

            _wrapped._axis_compat_wrapped = True
            return _wrapped

        cls.__init__ = _make_init(orig_init, params)


def _load_keras_model(path: Path) -> keras.Model:
    _ensure_initializer_compat()
    return keras.models.load_model(path, compile=False)


class ActivityPredictor:
    """Thread-safe split-stage CNN-BiLSTM + YOLOv8n + Helmet Head detector."""

    def __init__(
        self,
        output_dir: str | Path = "outputs_activity",
        yolo_onnx_path: str | Path = "models/yolov8n.onnx",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.yolo_onnx_path = Path(yolo_onnx_path)
        self.lock = threading.Lock()
        self.yolo_lock = threading.Lock()
        self.ready = False
        self.loading_error: str | None = None
        self.warmup_ms: float | None = None

        self.config: dict[str, Any] = {}
        self.classes: list[str] = []
        self.seq_len: int = 16
        self.img_size: int = 112
        self.model_path: Path | None = None

        self.model: keras.Model | None = None
        self.helmet_model: keras.Model | None = None
        self.yolo: YoloOnnxDetector | None = None

        self._encode_fn = None
        self._classify_fn = None
        self._helmet_fn = None
        self._probe_model: keras.Model | None = None
        self._probe_stages: list[str] = []

    def load(self) -> None:
        labels_path = self.output_dir / "labels.json"
        if not labels_path.exists():
            raise FileNotFoundError(f"labels.json tidak ditemukan di {labels_path}")

        with open(labels_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.classes = list(self.config["classes"])
        self.seq_len = int(self.config.get("seq_len", 16))
        self.img_size = int(self.config.get("img_size", 112))

        for candidate in [
            self.output_dir / "best_cnn_bilstm_activity.keras",
            self.output_dir / "cnn_bilstm_activity_final.keras",
            self.output_dir / "final_cnn_bilstm_activity.keras",
        ]:
            if candidate.exists():
                self.model_path = candidate
                break

        if self.model_path is None:
            raise FileNotFoundError(f"File model .keras tidak ditemukan di {self.output_dir}")

        self.model = _load_keras_model(self.model_path)

        rescaler = self.model.get_layer("mobilenet_normalization")
        cnn_base = self.model.get_layer("time_distributed_cnn").layer
        gap = self.model.get_layer("frame_feature_pooling").layer
        bilstm = self.model.get_layer("bidirectional_lstm")
        dense_feat = self.model.get_layer("dense_features")
        cls_out = self.model.get_layer("classification_output")

        img_sz = self.img_size
        seq_len = self.seq_len
        feat_dim = int(self.model.get_layer("frame_feature_pooling").output.shape[-1])

        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=[None, img_sz, img_sz, 3], dtype=tf.float32)
            ]
        )
        def encode_frames(frames_rgb_01: tf.Tensor) -> tf.Tensor:
            x = rescaler(frames_rgb_01)
            feats = cnn_base(x, training=False)
            return gap(feats)

        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=[None, seq_len, feat_dim], dtype=tf.float32)
            ]
        )
        def classify_seq(seq_feats: tf.Tensor) -> tf.Tensor:
            x = bilstm(seq_feats, training=False)
            x = dense_feat(x)
            return cls_out(x)

        self._encode_fn = encode_frames
        self._classify_fn = classify_seq

        helmet_path = self.output_dir / "helmet_head_classifier.keras"
        if helmet_path.exists():
            self.helmet_model = _load_keras_model(helmet_path)
            hm = self.helmet_model

            @tf.function(
                input_signature=[
                    tf.TensorSpec(shape=[None, 96, 96, 3], dtype=tf.float32)
                ]
            )
            def classify_heads(heads_rgb_01: tf.Tensor) -> tf.Tensor:
                return hm(heads_rgb_01, training=False)

            self._helmet_fn = classify_heads

        if self.yolo_onnx_path.exists():
            self.yolo = YoloOnnxDetector(self.yolo_onnx_path)

        picked = _pick_probe_layers(cnn_base)
        if picked:
            self._probe_stages = [s for s, _ in picked]
            probe_in = keras.Input(shape=(img_sz, img_sz, 3), dtype="float32")
            scaled = rescaler(probe_in)
            inner_probe = keras.Model(
                inputs=cnn_base.input,
                outputs=[layer.output for _, layer in picked],
            )
            outs = inner_probe(scaled, training=False)
            self._probe_model = keras.Model(inputs=probe_in, outputs=outs)

    def warmup(self) -> float:
        if self.model is None:
            self.load()
        t0 = time.perf_counter()
        dummy = tf.zeros((self.seq_len, self.img_size, self.img_size, 3), dtype=tf.float32)
        with self.lock:
            embs = self._encode_fn(dummy)
            _ = self._classify_fn(tf.expand_dims(embs, axis=0)).numpy()
            if self._helmet_fn is not None:
                _ = self._helmet_fn(tf.zeros((1, 96, 96, 3), dtype=tf.float32)).numpy()
        if self.yolo is not None:
            with self.yolo_lock:
                _ = self.yolo.detect_rider_units(np.zeros((360, 640, 3), dtype=np.uint8))
        self.warmup_ms = (time.perf_counter() - t0) * 1000.0
        self.ready = True
        return self.warmup_ms

    def preprocess_frames_bgr(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        if not frames_bgr:
            raise ValueError("Daftar frame kosong.")
        processed = []
        target = (self.img_size, self.img_size)
        for frame in frames_bgr:
            resized = cv2.resize(frame, target, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            processed.append(rgb)
        return np.asarray(processed, dtype=np.float32) / 255.0

    def encode_frames_bgr(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        if not self.ready or self._encode_fn is None:
            raise RuntimeError("Model belum selesai warmup.")
        arr = self.preprocess_frames_bgr(frames_bgr)
        with self.lock:
            embs = self._encode_fn(tf.constant(arr, dtype=tf.float32)).numpy()
        return embs

    def classify_embeddings(self, seq_embeddings: np.ndarray) -> dict[str, Any]:
        if not self.ready or self._classify_fn is None:
            raise RuntimeError("Model belum selesai warmup.")
        if len(seq_embeddings) == 0:
            raise ValueError("Sequence embedding kosong.")
        if len(seq_embeddings) != self.seq_len:
            idxs = np.linspace(0, len(seq_embeddings) - 1, self.seq_len).astype(int)
            seq_embeddings = seq_embeddings[idxs]

        batch = np.expand_dims(seq_embeddings.astype(np.float32), axis=0)
        t0 = time.perf_counter()
        with self.lock:
            probs = self._classify_fn(tf.constant(batch, dtype=tf.float32)).numpy()[0]
        head_ms = (time.perf_counter() - t0) * 1000.0
        return self._format_prediction(probs, head_ms)

    def classify_embeddings_batch(self, seq_batches: list[np.ndarray]) -> list[dict[str, Any]]:
        if not self.ready or self._classify_fn is None or not seq_batches:
            return []
        normed = []
        for seq in seq_batches:
            if len(seq) != self.seq_len:
                idxs = np.linspace(0, len(seq) - 1, self.seq_len).astype(int)
                seq = seq[idxs]
            normed.append(seq.astype(np.float32))
        batch_arr = np.asarray(normed, dtype=np.float32)
        t0 = time.perf_counter()
        with self.lock:
            probs_all = self._classify_fn(tf.constant(batch_arr, dtype=tf.float32)).numpy()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(seq_batches))
        return [self._format_prediction(p, dt_ms) for p in probs_all]

    def predict_head_no_helmet_probs(self, head_crops_bgr: list[np.ndarray]) -> list[float]:
        if not head_crops_bgr or self._helmet_fn is None or not self.ready:
            return [0.0] * len(head_crops_bgr)
        batch = []
        for hc in head_crops_bgr:
            rz = cv2.resize(hc, (96, 96), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(rz, cv2.COLOR_BGR2RGB)
            batch.append(rgb)
        arr = np.asarray(batch, dtype=np.float32) / 255.0
        with self.lock:
            probs = self._helmet_fn(tf.constant(arr, dtype=tf.float32)).numpy().flatten()
        return [float(x) for x in probs]

    def predict_frames_bgr(self, frames_bgr: list[np.ndarray]) -> dict[str, Any]:
        if not self.ready or self._encode_fn is None or self._classify_fn is None:
            raise RuntimeError("Model belum selesai warmup.")
        if not frames_bgr:
            raise ValueError("Tidak ada frame untuk diprediksi.")

        idxs = np.linspace(0, len(frames_bgr) - 1, self.seq_len).astype(int)
        sampled = [frames_bgr[int(i)] for i in idxs]
        arr = self.preprocess_frames_bgr(sampled)

        t0 = time.perf_counter()
        with self.lock:
            embs = self._encode_fn(tf.constant(arr, dtype=tf.float32))
            probs = self._classify_fn(tf.expand_dims(embs, axis=0)).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._format_prediction(probs, latency_ms)

    def _format_prediction(self, probs: np.ndarray, latency_ms: float) -> dict[str, Any]:
        pred_idx = int(np.argmax(probs))
        pred_label = self.classes[pred_idx]
        confidence = float(probs[pred_idx])
        meta = get_class_meta(pred_label)
        probs_dict = {cls: float(probs[i]) for i, cls in enumerate(self.classes)}
        sorted_probs = sorted(probs_dict.items(), key=lambda kv: kv[1], reverse=True)
        model_fps = (self.seq_len / (latency_ms / 1000.0)) if latency_ms > 0 else 0.0
        return {
            "predicted_label": pred_label,
            "display_name": meta["display_name"],
            "is_violation": bool(meta["is_violation"]),
            "severity": meta["severity"],
            "color": meta["color"],
            "description": meta["description"],
            "confidence": confidence,
            "probabilities": probs_dict,
            "top_3": [
                {"label": k, "display_name": get_class_meta(k)["display_name"], "score": v}
                for k, v in sorted_probs[:3]
            ],
            "latency_ms": round(latency_ms, 2),
            "model_fps": round(model_fps, 1),
        }

    def analyze_frame_riders(
        self,
        frame_bgr: np.ndarray,
        tracker: RiderTracker,
        classify_tracks: bool = True,
    ) -> list[dict[str, Any]]:
        """Detect rider bounding boxes and evaluate smoking, triple_riding, phone_use, no_helmet, and activity."""
        if self.yolo is None or not self.ready:
            return []

        with self.yolo_lock:
            units = self.yolo.detect_rider_units(frame_bgr, conf_thresh=0.26)
        assigned = tracker.update(frame_bgr, units)
        if not assigned:
            return []

        # 1) Batch-evaluate all rider head crops >= 18x18 px with Helmet Head Classifier
        all_heads: list[np.ndarray] = []
        head_map: list[tuple[int, int]] = []  # (rider_idx, local_head_idx)
        rider_head_probs: list[list[float]] = [[0.0] * len(u.head_boxes) for u, _ in assigned]
        for r_idx, (u, _) in enumerate(assigned):
            for l_idx, (hx1, hy1, hx2, hy2) in enumerate(u.head_boxes):
                if (hx2 - hx1) < 18 or (hy2 - hy1) < 18:
                    continue
                hc = frame_bgr[hy1:hy2, hx1:hx2]
                if hc.size > 0:
                    all_heads.append(hc)
                    head_map.append((r_idx, l_idx))

        flat_probs = self.predict_head_no_helmet_probs(all_heads)
        for (r_idx, l_idx), prob_val in zip(head_map, flat_probs):
            rider_head_probs[r_idx][l_idx] = prob_val

        # 2) Batch-encode latest crop for each track and classify sequences with >= 5 crops
        if classify_tracks:
            latest_crops: list[np.ndarray] = []
            crop_tracks: list[TrackState] = []
            for _, tr in assigned:
                if tr.crop_frames:
                    latest_crops.append(tr.crop_frames[-1])
                    crop_tracks.append(tr)
            if latest_crops:
                embs = self.encode_frames_bgr(latest_crops)
                for tr, emb in zip(crop_tracks, embs):
                    if not hasattr(tr, "emb_buffer"):
                        tr.emb_buffer = []
                    tr.emb_buffer.append(emb)
                    if len(tr.emb_buffer) > self.seq_len:
                        tr.emb_buffer = tr.emb_buffer[-self.seq_len :]

            ready_seqs: list[np.ndarray] = []
            ready_tracks: list[TrackState] = []
            for _, tr in assigned:
                buf = getattr(tr, "emb_buffer", [])
                if len(buf) >= 5:
                    ready_seqs.append(np.asarray(buf, dtype=np.float32))
                    ready_tracks.append(tr)
            if ready_seqs:
                preds = self.classify_embeddings_batch(ready_seqs)
                for tr, pr in zip(ready_tracks, preds):
                    tr.last_info = pr

        rider_results: list[dict[str, Any]] = []
        for idx, (u, tr) in enumerate(assigned):
            h_probs = rider_head_probs[idx]
            has_nh_now = any(p >= 0.56 for p in h_probs)
            if not hasattr(tr, "nh_hits"):
                tr.nh_hits = 0
            if has_nh_now:
                tr.nh_hits += 1

            violations: list[str] = []
            scores: dict[str, float] = {}

            # A. Dempet Tiga (Triple Riding)
            if u.rider_count_smooth >= 3 or len(u.person_boxes) >= 3:
                violations.append("triple_riding")
                scores["triple_riding"] = max(0.92, float((tr.last_info.get("probabilities") or {}).get("triple_riding", 0.0)))

            # B. Tidak Pakai Helm (Per-rider Head Classifier + CNN-BiLSTM)
            max_nh = max(h_probs) if h_probs else 0.0
            cnn_probs = (tr.last_info or {}).get("probabilities", {})
            if has_nh_now or tr.nh_hits >= 2 or cnn_probs.get("no_helmet", 0.0) >= 0.45:
                violations.append("no_helmet")
                scores["no_helmet"] = max(max_nh, float(cnn_probs.get("no_helmet", 0.0)))

            # C. Sedang Merokok (CNN-BiLSTM on rider crop)
            smk_p = float(cnn_probs.get("smoking", 0.0))
            top_lbl = (tr.last_info or {}).get("predicted_label", "normal")
            if smk_p >= 0.34 or (top_lbl == "smoking" and smk_p >= 0.25):
                violations.append("smoking")
                scores["smoking"] = smk_p

            # D. Main HP (YOLO cell phone OR CNN-BiLSTM phone_use on rider crop)
            ph_p = float(cnn_probs.get("phone_use", 0.0))
            if u.phone_detected or tr.phone_hits >= 2 or ph_p >= 0.26 or (top_lbl == "phone_use" and ph_p >= 0.20):
                violations.append("phone_use")
                scores["phone_use"] = max(ph_p, 0.85 if u.phone_detected else 0.0)

            # E. Other dynamic riding behaviors (only allow CNN triple_riding if >= 2 persons detected)
            if (
                "triple_riding" not in violations
                and max(u.rider_count_smooth, len(u.person_boxes)) >= 2
                and top_lbl == "triple_riding"
                and float(cnn_probs.get("triple_riding", 0.0)) >= 0.55
            ):
                violations.append("triple_riding")
                scores["triple_riding"] = float(cnn_probs.get("triple_riding", 0.0))
            for dyn in ("weaving", "overtaking", "distracted_riding"):
                dp = float(cnn_probs.get(dyn, 0.0))
                if top_lbl == dyn and dp >= 0.40 and not violations:
                    violations.append(dyn)
                    scores[dyn] = dp

            if not violations:
                primary = "normal"
                conf = float(cnn_probs.get("normal", 0.75))
            else:
                # Prioritize explicit rider violations in clear order
                prio = ["smoking", "triple_riding", "phone_use", "no_helmet", "weaving", "overtaking", "distracted_riding"]
                violations = sorted(set(violations), key=lambda x: prio.index(x) if x in prio else 99)
                primary = violations[0]
                conf = max(scores.values()) if scores else float((tr.last_info or {}).get("confidence", 0.5))

            tr.last_labels = violations if violations else ["normal"]
            tags = [get_class_meta(v)["box_tag"] for v in violations] if violations else ["NORMAL"]
            rider_results.append(
                {
                    "track_id": u.track_id,
                    "box": u.box,
                    "head_boxes": u.head_boxes,
                    "head_no_helmet_probs": h_probs,
                    "rider_count": max(u.rider_count_smooth, len(u.person_boxes)),
                    "violations": violations,
                    "primary_label": primary,
                    "tags": tags,
                    "is_violation": len(violations) > 0,
                    "confidence": round(conf, 4),
                    "probabilities": cnn_probs,
                }
            )
        return rider_results

    def predict_video_file(self, video_path: str | Path) -> dict[str, Any]:
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video tidak ditemukan: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Video tidak dapat dibuka oleh OpenCV: {path.name}")

        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            frames: list[np.ndarray] = []
            if total > 0:
                idxs = np.linspace(0, total - 1, self.seq_len).astype(int)
                last = None
                for idx in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, frame = cap.read()
                    if ok:
                        last = frame
                        frames.append(frame)
                    elif last is not None:
                        frames.append(last.copy())
            else:
                while len(frames) < self.seq_len * 4:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frames.append(frame)
                total = len(frames)

            if not frames:
                raise ValueError(f"Tidak ada frame yang berhasil dibaca dari {path.name}")

            res = self.predict_frames_bgr(frames)
            mid_frame = frames[len(frames) // 2]
            thumb_resized = cv2.resize(mid_frame, (480, 270), interpolation=cv2.INTER_AREA)
            res.update(
                {
                    "filename": path.name,
                    "total_frames": total,
                    "video_fps": round(fps, 2),
                    "duration_s": round(total / fps, 2) if fps > 0 else 0.0,
                    "resolution": f"{w}x{h}",
                    "thumbnail_b64": _encode_png_b64(thumb_resized),
                }
            )
            return res
        finally:
            cap.release()

    def analyze_video_with_boxes(
        self,
        video_path: str | Path,
        out_mp4_path: str | Path | None = None,
        sample_fps: float = 3.0,
        max_frames: int = 28,
    ) -> dict[str, Any]:
        """Run per-rider YOLOv8n + Helmet + 8-class CNN-BiLSTM across a video and render boxed frames."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video tidak ditemukan: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Video tidak dapat dibuka: {path.name}")

        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            raw_frames: list[np.ndarray] = []
            if total > 0:
                duration_s = total / max(src_fps, 1.0)
                target_n = min(max_frames, max(16, int(round(duration_s * sample_fps))))
                idxs = np.linspace(0, total - 1, target_n).astype(int)
                for idx in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ok, fr = cap.read()
                    if ok:
                        raw_frames.append(fr)
            else:
                while len(raw_frames) < max_frames:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    raw_frames.append(fr)
                total = len(raw_frames)
        finally:
            cap.release()

        if not raw_frames:
            raise ValueError(f"Tidak ada frame valid pada {path.name}")

        t0 = time.perf_counter()
        scene_pred = self.predict_frames_bgr(raw_frames)

        tracker = RiderTracker(max_age=8, iou_thresh=0.22)
        track_agg: dict[int, dict[str, Any]] = {}
        annotated_jpegs: list[bytes] = []
        writer = None
        if out_mp4_path is not None:
            out_mp4_path = Path(out_mp4_path)
            out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out_mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), min(10.0, sample_fps), (640, 360))

        mid_annotated = None
        for fi, fr in enumerate(raw_frames):
            riders = self.analyze_frame_riders(fr, tracker, classify_tracks=True)
            for r in riders:
                tid = r["track_id"]
                if tid not in track_agg:
                    track_agg[tid] = {
                        "track_id": tid,
                        "violations": set(),
                        "max_rider_count": r["rider_count"],
                        "max_conf": r["confidence"],
                        "frames_seen": 0,
                    }
                agg = track_agg[tid]
                agg["frames_seen"] += 1
                agg["max_rider_count"] = max(agg["max_rider_count"], r["rider_count"])
                agg["max_conf"] = max(agg["max_conf"], r["confidence"])
                for v in r["violations"]:
                    agg["violations"].add(v)

            canvas = draw_rider_boxes_overlay(
                fr,
                riders=riders,
                scene_pred=scene_pred,
                cam_code="UJI-VIDEO",
                cam_name=path.name,
                target_size=(640, 360),
            )
            if writer is not None:
                writer.write(canvas)
            ok_jpg, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok_jpg:
                annotated_jpegs.append(buf.tobytes())
            if fi == len(raw_frames) // 2:
                mid_annotated = canvas

        if writer is not None:
            writer.release()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        proc_fps = len(raw_frames) / max(elapsed_ms / 1000.0, 1e-3)

        # Build clean per-rider summary (filter transient 1-frame noise if >=2 frames available)
        rider_summaries = []
        all_violations: set[str] = set()
        min_seen = 4 if len(raw_frames) >= 20 else (2 if len(raw_frames) >= 12 else 1)
        for agg in sorted(track_agg.values(), key=lambda x: x["frames_seen"], reverse=True):
            if agg["frames_seen"] < min_seen:
                continue
            v_list = sorted(agg["violations"])
            for v in v_list:
                all_violations.add(v)
            tags = [get_class_meta(v)["display_name"] for v in v_list] if v_list else ["Normal (Aman)"]
            rider_summaries.append(
                {
                    "track_id": agg["track_id"],
                    "rider_count": agg["max_rider_count"],
                    "violations": v_list,
                    "labels_display": tags,
                    "is_violation": len(v_list) > 0,
                    "confidence": round(float(agg["max_conf"]), 4),
                    "frames_seen": agg["frames_seen"],
                }
            )

        if not all_violations and scene_pred["is_violation"]:
            all_violations.add(scene_pred["predicted_label"])

        prio = ["smoking", "triple_riding", "phone_use", "no_helmet", "weaving", "overtaking", "distracted_riding"]
        ordered_viols = sorted(all_violations, key=lambda x: prio.index(x) if x in prio else 99)
        primary_label = ordered_viols[0] if ordered_viols else "normal"
        primary_meta = get_class_meta(primary_label)

        thumb = mid_annotated if mid_annotated is not None else cv2.resize(raw_frames[0], (640, 360))
        return {
            **scene_pred,
            "predicted_label": primary_label,
            "display_name": " + ".join(get_class_meta(v)["display_name"] for v in ordered_viols) if ordered_viols else primary_meta["display_name"],
            "is_violation": len(ordered_viols) > 0,
            "severity": primary_meta["severity"],
            "color": primary_meta["color"],
            "description": primary_meta["description"],
            "detected_violations": ordered_viols,
            "rider_tracks": rider_summaries,
            "tracked_riders_count": len(rider_summaries),
            "filename": path.name,
            "total_frames": total,
            "analyzed_frames": len(raw_frames),
            "video_fps": round(src_fps, 2),
            "duration_s": round(total / src_fps, 2) if src_fps > 0 else 0.0,
            "resolution": f"{w}x{h}",
            "pipeline_ms": round(elapsed_ms, 1),
            "pipeline_fps": round(proc_fps, 1),
            "thumbnail_b64": _encode_png_b64(thumb),
            "annotated_jpegs": annotated_jpegs,
        }

    def extract_cnn_explorer(
        self,
        frame_bgr: np.ndarray,
        kernel_3x3: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        if kernel_3x3 is None:
            kernel_3x3 = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]

        kernel = np.asarray(kernel_3x3, dtype=np.float32)
        if kernel.shape != (3, 3):
            raise ValueError("Kernel harus berukuran 3x3.")

        small_bgr = cv2.resize(frame_bgr, (112, 112), interpolation=cv2.INTER_AREA)
        gray_56 = cv2.resize(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY), (56, 56), interpolation=cv2.INTER_AREA)
        gray_f = gray_56.astype(np.float32)

        conv_raw = cv2.filter2D(gray_f, ddepth=cv2.CV_32F, kernel=kernel, borderType=cv2.BORDER_CONSTANT)
        relu_out = np.maximum(conv_raw, 0.0)
        h, w = relu_out.shape
        pool_out = relu_out[: h - h % 2, : w - w % 2].reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))

        def to_vis(arr: np.ndarray, size: int = 168, signed: bool = False) -> str:
            if signed:
                vmax = max(float(np.max(np.abs(arr))), 1.0)
                norm = np.clip((arr / vmax) * 127.5 + 127.5, 0, 255).astype(np.uint8)
                colored = cv2.applyColorMap(norm, cv2.COLORMAP_TWILIGHT_SHIFTED)
            else:
                vmax = max(float(np.max(arr)), 1.0)
                norm = np.clip((arr / vmax) * 255.0, 0, 255).astype(np.uint8)
                colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
            return _encode_png_b64(cv2.resize(colored, (size, size), interpolation=cv2.INTER_NEAREST))

        cy, cx = 24, 24
        patch_7x7 = gray_56[cy : cy + 7, cx : cx + 7].astype(int).tolist()

        result: dict[str, Any] = {
            "input_rgb_b64": _encode_png_b64(cv2.resize(small_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)),
            "gray_56_b64": _encode_png_b64(cv2.resize(cv2.cvtColor(gray_56, cv2.COLOR_GRAY2BGR), (168, 168), interpolation=cv2.INTER_NEAREST)),
            "conv_b64": to_vis(conv_raw, signed=True),
            "relu_b64": to_vis(relu_out, signed=False),
            "pool_b64": to_vis(pool_out, signed=False),
            "patch_7x7": patch_7x7,
            "kernel": kernel.tolist(),
            "stats": {
                "input_shape": "112 x 112 x 3 (RGB)",
                "conv_shape": "56 x 56 (3x3 Kernel)",
                "pool_shape": "28 x 28 (2x2 MaxPool)",
                "relu_active_pct": round(float(np.mean(relu_out > 0) * 100.0), 1),
            },
            "mobilenet_stages": [],
        }

        if self._probe_model is not None:
            rgb_01 = (cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)[None, ...]
            with self.lock:
                stage_outputs = self._probe_model(tf.constant(rgb_01), training=False)
            if not isinstance(stage_outputs, (list, tuple)):
                stage_outputs = [stage_outputs]

            for stage_name, tensor in zip(self._probe_stages, stage_outputs):
                fmap = tensor.numpy()[0]
                ch_means = np.mean(np.abs(fmap), axis=(0, 1))
                top_chs = np.argsort(ch_means)[::-1][:6]
                channels = []
                for ch_idx in top_chs:
                    ch_arr = fmap[:, :, int(ch_idx)]
                    cmax = max(float(np.max(ch_arr)), 1e-6)
                    cmin = float(np.min(ch_arr))
                    norm = np.clip(((ch_arr - cmin) / max(cmax - cmin, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
                    colored = cv2.applyColorMap(norm, cv2.COLORMAP_VIRIDIS)
                    up = cv2.resize(colored, (112, 112), interpolation=cv2.INTER_NEAREST)
                    channels.append(
                        {
                            "channel": int(ch_idx),
                            "mean_act": round(float(ch_means[int(ch_idx)]), 3),
                            "img_b64": _encode_png_b64(up),
                        }
                    )
                result["mobilenet_stages"].append(
                    {
                        "stage": stage_name,
                        "shape": f"{fmap.shape[0]}x{fmap.shape[1]}x{fmap.shape[2]}",
                        "channels": channels,
                    }
                )

        return result


def draw_rider_boxes_overlay(
    frame_bgr: np.ndarray,
    riders: list[dict[str, Any]],
    scene_pred: dict[str, Any] | None,
    cam_code: str,
    cam_name: str,
    warming_up: bool = False,
    target_size: tuple[int, int] = (640, 360),
) -> np.ndarray:
    """Draw scaled bounding boxes per rider + Indonesian violation info + ATCS HUD."""
    src_h, src_w = frame_bgr.shape[:2]
    tw, th = target_size
    sx, sy = tw / max(src_w, 1), th / max(src_h, 1)
    canvas = cv2.resize(frame_bgr, target_size, interpolation=cv2.INTER_LINEAR)

    # 1) Draw bounding boxes per tracked rider unit + head status
    for r in riders:
        x1, y1, x2, y2 = r["box"]
        bx1, by1, bx2, by2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
        is_viol = r["is_violation"]
        box_col = get_class_meta(r["primary_label"])["bgr"] if is_viol else (74, 163, 22)

        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), box_col, 2)

        # Draw head sub-boxes (red = no_helmet, green = helmet)
        for hi, (hx1, hy1, hx2, hy2) in enumerate(r.get("head_boxes", [])):
            nh_p = r["head_no_helmet_probs"][hi] if hi < len(r.get("head_no_helmet_probs", [])) else 0.0
            h_col = (38, 38, 220) if nh_p >= 0.55 else (74, 163, 22)
            cv2.rectangle(canvas, (int(hx1 * sx), int(hy1 * sy)), (int(hx2 * sx), int(hy2 * sy)), h_col, 1)

        label_txt = f"#{r['track_id']} " + " | ".join(r["tags"][:2])
        if "triple_riding" in r.get("violations", []) and r["rider_count"] >= 3:
            label_txt = label_txt.replace("DEMPET TIGA", f"DEMPET TIGA ({r['rider_count']} ORG)")
        (tw_txt, th_txt), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        pill_y1 = max(44, by1 - th_txt - 8)
        cv2.rectangle(canvas, (bx1, pill_y1), (min(tw - 4, bx1 + tw_txt + 8), pill_y1 + th_txt + 6), box_col, -1)
        cv2.putText(
            canvas,
            label_txt,
            (bx1 + 4, pill_y1 + th_txt + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 2) Top & bottom ATCS HUD bars
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (tw, 42), (12, 17, 29), -1)
    cv2.rectangle(overlay, (0, th - 30), (tw, th), (12, 17, 29), -1)
    canvas = cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0)

    now_str = dt.datetime.now().strftime("%d/%m/%Y %H:%M:%S WIB")
    cv2.circle(canvas, (16, 21), 5, (48, 59, 255), -1)
    cv2.putText(canvas, f"LIVE | {cam_code} - {cam_name[:26]}", (28, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (241, 245, 249), 1, cv2.LINE_AA)
    cv2.putText(canvas, now_str, (tw - 192, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (148, 163, 184), 1, cv2.LINE_AA)

    viol_riders = [r for r in riders if r["is_violation"]]
    if viol_riders:
        all_tags = []
        for r in viol_riders:
            for t in r["tags"]:
                if t not in all_tags:
                    all_tags.append(t)
        summary_txt = f"TERDETEKSI ({len(viol_riders)}/{len(riders)} MOTOR): " + ", ".join(all_tags[:3])
        badge_col = (38, 38, 220)
    elif riders:
        summary_txt = f"AMAN ({len(riders)} MOTOR TERPANTAU NORMAL)"
        badge_col = (74, 163, 22)
    elif scene_pred is not None:
        lbl = scene_pred["predicted_label"]
        badge_col = get_class_meta(lbl)["bgr"]
        tag = "AMAN" if not scene_pred["is_violation"] else "PELANGGARAN"
        summary_txt = f"{tag}: {get_class_meta(lbl)['box_tag']} ({scene_pred['confidence']*100:.1f}%)"
    else:
        badge_col = (51, 65, 85)
        summary_txt = "MODEL WARMING UP..." if warming_up else "STANDBY"

    cv2.rectangle(canvas, (8, th - 25), (tw - 150, th - 5), badge_col, -1)
    cv2.putText(canvas, summary_txt[:54], (14, th - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    lat = (scene_pred or {}).get("latency_ms", 0)
    cv2.putText(canvas, f"YOLO+CNN-BiLSTM", (tw - 140, th - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (203, 213, 225), 1, cv2.LINE_AA)
    return canvas


def draw_cctv_overlay(
    frame_bgr: np.ndarray,
    cam_code: str,
    cam_name: str,
    pred: dict[str, Any] | None,
    warming_up: bool = False,
    target_size: tuple[int, int] = (640, 360),
) -> np.ndarray:
    """Compatibility wrapper rendering ATCS HUD without rider boxes."""
    return draw_rider_boxes_overlay(frame_bgr, [], pred, cam_code, cam_name, warming_up, target_size)


def load_evaluation_summary(output_dir: str | Path = "outputs_activity") -> dict[str, Any]:
    out = Path(output_dir)
    data: dict[str, Any] = {
        "labels_config": {},
        "helmet_metrics": {},
        "metrics": [],
        "classification_report": [],
        "training_log": [],
        "test_predictions": [],
        "dataset_counts": {},
    }

    for key, fname in [("labels_config", "labels.json"), ("helmet_metrics", "helmet_metrics.json")]:
        fp = out / fname
        if fp.exists():
            with open(fp, "r", encoding="utf-8") as f:
                data[key] = json.load(f)

    metrics_file = out / "evaluation_metrics.csv"
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            data["metrics"] = [{"metric": r["Metric"], "score": float(r["Score"])} for r in csv.DictReader(f)]

    report_file = out / "classification_report.csv"
    if report_file.exists():
        with open(report_file, "r", encoding="utf-8") as f:
            data["classification_report"] = [
                {
                    "name": r.get("", ""),
                    "precision": float(r["precision"]),
                    "recall": float(r["recall"]),
                    "f1_score": float(r["f1-score"]),
                    "support": float(r["support"]),
                }
                for r in csv.DictReader(f)
            ]

    log_file = out / "training_log.csv"
    if log_file.exists():
        with open(log_file, "r", encoding="utf-8") as f:
            data["training_log"] = [
                {
                    "epoch": int(float(r["epoch"])) + 1,
                    "accuracy": float(r["accuracy"]),
                    "loss": float(r["loss"]),
                    "val_accuracy": float(r["val_accuracy"]),
                    "val_loss": float(r["val_loss"]),
                }
                for r in csv.DictReader(f)
            ]

    pred_file = out / "test_predictions.csv"
    if pred_file.exists():
        with open(pred_file, "r", encoding="utf-8") as f:
            data["test_predictions"] = [
                {
                    "path": r["path"],
                    "filename": Path(r["path"]).name,
                    "actual_label": r["actual_label"],
                    "predicted_label": r["predicted_label"],
                    "confidence": float(r["confidence"]),
                    "correct": str(r["correct"]).lower() == "true",
                }
                for r in csv.DictReader(f)
            ]

    clips_file = out / "clips_used.csv"
    if clips_file.exists():
        counts: dict[str, int] = {}
        with open(clips_file, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                lbl = r["label"]
                counts[lbl] = counts.get(lbl, 0) + 1
        data["dataset_counts"] = counts

    return data
