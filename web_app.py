"""ATCS Dishub Kota Bandung x RawTheFinest — Local Web Monitoring & CNN Learning Server.

Serves:
1. Traffic monitoring dashboard (Beranda, Peta Kamera, Live Streaming CCTV, Grafik Pelanggaran)
   powered by YOLOv8n Rider Detector + Helmet Head Classifier + 8-Class CNN-BiLSTM.
2. Interactive CNN & CNN-BiLSTM learning lab (Pembelajaran Interaktif CNN).
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from activity_inference import (
    VIDEO_EXTS,
    ActivityPredictor,
    draw_rider_boxes_overlay,
    get_class_meta,
    load_evaluation_summary,
)
from rider_detector import RiderTracker

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "dataset_activity"
EXTRA_DATA_ROOT = BASE_DIR / "dataset_cctv_riders"
OUTPUT_DIR = BASE_DIR / "outputs_activity"
WEB_DIR = BASE_DIR / "web"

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

UPLOADED_CCTV_VIDEOS = [
    ("gemini_generated_video_429bcf86.mp4", "Simpang Asia Afrika (CCTV-A: Merokok, Tanpa Helm, Dempet 3)"),
    ("gemini_generated_video_6377405f.mp4", "Pasar Kosambi / Jl. A. Yani (CCTV-B: Dempet 3, Merokok, Tanpa Helm)"),
    ("gemini_generated_video_69b048fb.mp4", "Simpang Soekarno-Hatta (CCTV-C: Tanpa Helm, Merokok)"),
    ("gemini_generated_video_d771f949.mp4", "Simpang Permukiman Antapani (CCTV-D: Merokok, Main HP, Dempet 3)"),
    ("gemini_generated_video_e1952467.mp4", "Simpang Cihampelas / Wastukencana (CCTV-E: Merokok, Dempet 3, Tanpa Helm)"),
]

CAMERA_DEFINITIONS = [
    {
        "id": "cam-dago",
        "code": "CAM-01",
        "name": "Simpang Asia Afrika (Merdeka)",
        "corridor": "Pusat Kota — Jl. Asia Afrika x Jl. Merdeka",
        "lat": -6.9211,
        "lng": 107.6071,
        "primary_video": "gemini_generated_video_429bcf86.mp4",
        "focus_classes": ["smoking", "triple_riding", "no_helmet"],
    },
    {
        "id": "cam-kosambi",
        "code": "CAM-02",
        "name": "Koridor Pasar Kosambi",
        "corridor": "Jl. Jenderal Ahmad Yani — Pasar Kosambi",
        "lat": -6.9204,
        "lng": 107.6208,
        "primary_video": "gemini_generated_video_6377405f.mp4",
        "focus_classes": ["triple_riding", "smoking", "no_helmet"],
    },
    {
        "id": "cam-soetta",
        "code": "CAM-03",
        "name": "Simpang Buah Batu - Soetta",
        "corridor": "Koridor Selatan — Jl. Buah Batu x Jl. Soekarno-Hatta",
        "lat": -6.9459,
        "lng": 107.6382,
        "primary_video": "gemini_generated_video_69b048fb.mp4",
        "focus_classes": ["no_helmet", "smoking", "normal"],
    },
    {
        "id": "cam-antapani",
        "code": "CAM-04",
        "name": "Simpang Permukiman Antapani",
        "corridor": "Koridor Timur — Jl. Terusan Jakarta Antapani",
        "lat": -6.9154,
        "lng": 107.6584,
        "primary_video": "gemini_generated_video_d771f949.mp4",
        "focus_classes": ["phone_use", "smoking", "triple_riding"],
    },
    {
        "id": "cam-cihampelas",
        "code": "CAM-05",
        "name": "Simpang Cihampelas",
        "corridor": "Kawasan Komersial — Jl. Cihampelas x Jl. Wastukencana",
        "lat": -6.9033,
        "lng": 107.6042,
        "primary_video": "gemini_generated_video_e1952467.mp4",
        "focus_classes": ["smoking", "triple_riding", "normal"],
    },
    {
        "id": "cam-pasteur",
        "code": "CAM-06",
        "name": "Simpang Pasteur (Dr. Djunjunan)",
        "corridor": "Gerbang Tol Pasteur — Jl. Dr. Djunjunan",
        "lat": -6.8935,
        "lng": 107.5877,
        "primary_video": None,
        "focus_classes": ["weaving", "overtaking", "distracted_riding", "normal"],
    },
]

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 120 * 1024 * 1024

predictor = ActivityPredictor(output_dir=OUTPUT_DIR, yolo_onnx_path=BASE_DIR / "models" / "yolov8n.onnx")
STATE_LOCK = threading.Lock()
CAMERA_STATES: dict[str, dict[str, Any]] = {}
CAMERA_SNAPSHOTS: dict[str, bytes] = {}
DETECTION_EVENTS: collections.deque[dict[str, Any]] = collections.deque(maxlen=80)
LIVE_VIOLATION_COUNTS: dict[str, int] = {}
CAMERA_PLAYLISTS: dict[str, list[Path]] = {}
EVAL_CACHE: dict[str, Any] = {}
JOB_CACHE: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()


def _scan_datasets_by_class() -> dict[str, list[Path]]:
    by_class: dict[str, list[Path]] = {c: [] for c in PAPER_CLASSES}
    for root in (DATA_ROOT, EXTRA_DATA_ROOT):
        if not root.exists():
            continue
        for cls in PAPER_CLASSES:
            folder = root / cls
            if not folder.exists():
                continue
            clips = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
            by_class[cls].extend(clips)
    return by_class


def _build_camera_playlists(by_class: dict[str, list[Path]]) -> None:
    for idx, cam in enumerate(CAMERA_DEFINITIONS):
        playlist: list[Path] = []
        pv = cam.get("primary_video")
        if pv and (BASE_DIR / pv).exists():
            playlist.append(BASE_DIR / pv)
        for cls in cam["focus_classes"]:
            pool = by_class.get(cls) or []
            if pool:
                pick = pool[idx % len(pool)]
                if pick not in playlist:
                    playlist.append(pick)
        for cls in PAPER_CLASSES:
            if len(playlist) >= 3:
                break
            pool = by_class.get(cls) or []
            if pool and pool[0] not in playlist:
                playlist.append(pool[0])

        CAMERA_PLAYLISTS[cam["id"]] = playlist
        CAMERA_STATES[cam["id"]] = {
            **cam,
            "online": len(playlist) > 0,
            "playlist_count": len(playlist),
            "current_clip": playlist[0].name if playlist else "-",
            "prediction": None,
            "active_riders": [],
            "violations_detected": 0,
            "last_updated": None,
        }


def _record_detection_event(cam_id: str, clip_name: str, pred: dict[str, Any], source: str = "cctv") -> None:
    cam = CAMERA_STATES.get(cam_id, {})
    now_str = dt.datetime.now().strftime("%H:%M:%S")
    event = {
        "id": f"{int(time.time() * 1000)}-{cam_id}",
        "time": now_str,
        "camera_id": cam_id,
        "camera_code": cam.get("code", cam_id),
        "camera_name": cam.get("name", cam_id),
        "clip_name": clip_name,
        "predicted_label": pred["predicted_label"],
        "display_name": pred["display_name"],
        "is_violation": pred["is_violation"],
        "severity": pred["severity"],
        "color": pred["color"],
        "confidence": round(float(pred["confidence"]), 4),
        "latency_ms": pred.get("latency_ms", 0.0),
        "source": source,
    }
    with STATE_LOCK:
        if DETECTION_EVENTS:
            prev = DETECTION_EVENTS[0]
            if (
                prev["camera_id"] == cam_id
                and prev["clip_name"] == clip_name
                and prev["predicted_label"] == pred["predicted_label"]
                and prev["source"] == source
            ):
                DETECTION_EVENTS[0] = event
                return
        DETECTION_EVENTS.appendleft(event)
        if pred["is_violation"]:
            for v_lbl in pred.get("detected_violations", [pred["predicted_label"]]):
                if v_lbl != "normal":
                    LIVE_VIOLATION_COUNTS[v_lbl] = LIVE_VIOLATION_COUNTS.get(v_lbl, 0) + 1
            if cam_id in CAMERA_STATES:
                CAMERA_STATES[cam_id]["violations_detected"] += 1


def _startup_worker() -> None:
    try:
        predictor.load()
        predictor.warmup()
    except Exception as exc:
        predictor.loading_error = str(exc)
        return

    for cam in CAMERA_DEFINITIONS:
        cam_id = cam["id"]
        playlist = CAMERA_PLAYLISTS.get(cam_id, [])
        if not playlist:
            continue
        clip_path = playlist[0]
        try:
            res = predictor.analyze_video_with_boxes(clip_path, sample_fps=2.5, max_frames=12)
            annotated_list = res.pop("annotated_jpegs", [])
            with STATE_LOCK:
                CAMERA_STATES[cam_id]["prediction"] = res
                CAMERA_STATES[cam_id]["active_riders"] = res.get("rider_tracks", [])
                CAMERA_STATES[cam_id]["current_clip"] = clip_path.name
                CAMERA_STATES[cam_id]["last_updated"] = dt.datetime.now().strftime("%H:%M:%S")
                if annotated_list:
                    CAMERA_SNAPSHOTS[cam_id] = annotated_list[len(annotated_list) // 2]
            _record_detection_event(cam_id, clip_path.name, res, source="cctv-init")
        except Exception as exc:
            print(f"[WARN] Initial camera inference failed for {cam_id}: {exc}")


def _initialize_app_state() -> None:
    global EVAL_CACHE
    EVAL_CACHE = load_evaluation_summary(OUTPUT_DIR)
    by_class = _scan_datasets_by_class()
    dataset_counts = {cls: len(paths) for cls, paths in by_class.items()}
    EVAL_CACHE["dataset_folder_counts"] = dataset_counts
    _build_camera_playlists(by_class)

    for cam in CAMERA_DEFINITIONS:
        cam_id = cam["id"]
        playlist = CAMERA_PLAYLISTS.get(cam_id, [])
        if playlist:
            cap = cv2.VideoCapture(str(playlist[0]))
            ok, fr = cap.read()
            cap.release()
            if ok and fr is not None:
                annotated = draw_rider_boxes_overlay(fr, [], None, cam["code"], cam["name"], warming_up=True)
                ok_jpg, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_jpg:
                    CAMERA_SNAPSHOTS[cam_id] = buf.tobytes()

    threading.Thread(target=_startup_worker, daemon=True, name="cnn-bilstm-warmup").start()


@app.route("/")
def index() -> Response:
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/api/health")
def api_health() -> Response:
    return jsonify(
        {
            "status": "ok" if predictor.loading_error is None else "error",
            "ready": predictor.ready,
            "warmup_ms": round(predictor.warmup_ms, 1) if predictor.warmup_ms else None,
            "model_path": predictor.model_path.name if predictor.model_path else None,
            "yolo_loaded": predictor.yolo is not None,
            "helmet_model_loaded": predictor.helmet_model is not None,
            "error": predictor.loading_error,
        }
    )


@app.route("/api/overview")
def api_overview() -> Response:
    with STATE_LOCK:
        cameras = list(CAMERA_STATES.values())
        events = list(DETECTION_EVENTS)[:20]
        live_counts = dict(LIVE_VIOLATION_COUNTS)

    folder_counts = EVAL_CACHE.get("dataset_folder_counts", {})
    trained_set = set(EVAL_CACHE.get("labels_config", {}).get("classes", []))
    class_catalog = []
    for cls in PAPER_CLASSES:
        meta = get_class_meta(cls)
        class_catalog.append(
            {
                "id": cls,
                "display_name": meta["display_name"],
                "clip_count": folder_counts.get(cls, 0),
                "trained": cls in trained_set,
                "is_violation": meta["is_violation"],
                "severity": meta["severity"],
                "color": meta["color"],
                "description": meta["description"],
            }
        )

    return jsonify(
        {
            "ready": predictor.ready,
            "warmup_ms": round(predictor.warmup_ms, 1) if predictor.warmup_ms else None,
            "labels_config": EVAL_CACHE.get("labels_config", {}),
            "helmet_metrics": EVAL_CACHE.get("helmet_metrics", {}),
            "metrics": EVAL_CACHE.get("metrics", []),
            "class_catalog": class_catalog,
            "cameras": cameras,
            "recent_events": events,
            "live_violation_counts": live_counts,
            "total_clips": sum(folder_counts.values()),
        }
    )


@app.route("/api/analytics")
def api_analytics() -> Response:
    test_preds = EVAL_CACHE.get("test_predictions", [])
    classes = EVAL_CACHE.get("labels_config", {}).get("classes", [])

    idx_map = {c: i for i, c in enumerate(classes)}
    cm = [[0 for _ in classes] for _ in classes]
    confusions: dict[tuple[str, str], int] = {}
    for row in test_preds:
        a, p = row["actual_label"], row["predicted_label"]
        if a in idx_map and p in idx_map:
            cm[idx_map[a]][idx_map[p]] += 1
        if a != p:
            confusions[(a, p)] = confusions.get((a, p), 0) + 1

    top_confusions = [
        {"actual": a, "predicted": p, "count": cnt}
        for (a, p), cnt in sorted(confusions.items(), key=lambda kv: kv[1], reverse=True)
    ]

    with STATE_LOCK:
        live_counts = dict(LIVE_VIOLATION_COUNTS)
        cam_violations = [
            {
                "camera_code": c["code"],
                "camera_name": c["name"],
                "violations": c["violations_detected"],
                "latest_label": (c["prediction"] or {}).get("predicted_label", "-"),
            }
            for c in CAMERA_STATES.values()
        ]
        events = list(DETECTION_EVENTS)[:30]

    return jsonify(
        {
            "labels_config": EVAL_CACHE.get("labels_config", {}),
            "helmet_metrics": EVAL_CACHE.get("helmet_metrics", {}),
            "metrics": EVAL_CACHE.get("metrics", []),
            "classification_report": EVAL_CACHE.get("classification_report", []),
            "training_log": EVAL_CACHE.get("training_log", []),
            "test_predictions": test_preds,
            "confusion_matrix": {"classes": classes, "matrix": cm},
            "top_confusions": top_confusions,
            "live_violation_counts": live_counts,
            "camera_violations": cam_violations,
            "recent_events": events,
            "class_meta": {c: get_class_meta(c) for c in PAPER_CLASSES},
        }
    )


@app.route("/api/cameras/<cam_id>/state")
def api_camera_state(cam_id: str) -> Response:
    with STATE_LOCK:
        cam = CAMERA_STATES.get(cam_id)
        if not cam:
            return jsonify({"error": "Kamera tidak ditemukan"}), 404
        events = [e for e in DETECTION_EVENTS if e["camera_id"] == cam_id][:12]
        return jsonify({"camera": cam, "events": events, "ready": predictor.ready})


@app.route("/api/cameras/<cam_id>/snapshot")
def api_camera_snapshot(cam_id: str) -> Response:
    with STATE_LOCK:
        jpg = CAMERA_SNAPSHOTS.get(cam_id)
    if jpg is None:
        return jsonify({"error": "Snapshot belum tersedia"}), 404
    return Response(
        jpg,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.route("/api/cameras/<cam_id>/stream")
def api_camera_stream(cam_id: str) -> Response:
    if cam_id not in CAMERA_PLAYLISTS:
        return jsonify({"error": "Kamera tidak ditemukan"}), 404

    def generate_mjpeg():
        playlist = CAMERA_PLAYLISTS[cam_id]
        if not playlist:
            return
        cam = CAMERA_STATES[cam_id]
        clip_idx = 0

        while True:
            clip_path = playlist[clip_idx % len(playlist)]
            clip_idx += 1
            cap = cv2.VideoCapture(str(clip_path))
            if not cap.isOpened():
                cap.release()
                time.sleep(0.2)
                continue

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            frame_interval = 1.0 / min(max(fps, 10.0), 16.0)
            tracker = RiderTracker(max_age=8, iou_thresh=0.22)
            last_riders: list[dict[str, Any]] = []
            frame_no = 0
            # Sample step: analyze every ~4th frame for smooth live bounding boxes on CPU
            step = 4 if fps >= 20 else 3

            with STATE_LOCK:
                CAMERA_STATES[cam_id]["current_clip"] = clip_path.name
                current_pred = CAMERA_STATES[cam_id].get("prediction")

            try:
                while True:
                    t_frame = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        break

                    if predictor.ready and frame_no % step == 0:
                        try:
                            t_inf = time.perf_counter()
                            riders = predictor.analyze_frame_riders(frame, tracker, classify_tracks=True)
                            inf_ms = round((time.perf_counter() - t_inf) * 1000.0, 1)
                            last_riders = riders
                            if riders:
                                viol_list = []
                                for r in riders:
                                    for v in r["violations"]:
                                        if v not in viol_list:
                                            viol_list.append(v)
                                prio = ["smoking", "triple_riding", "phone_use", "no_helmet", "weaving", "overtaking", "distracted_riding"]
                                viol_list.sort(key=lambda x: prio.index(x) if x in prio else 99)
                                prim = viol_list[0] if viol_list else "normal"
                                prim_meta = get_class_meta(prim)
                                best_r = max(riders, key=lambda x: x["confidence"] if x["is_violation"] else 0.0)
                                merged_probs = best_r.get("probabilities") or (current_pred or {}).get("probabilities", {})
                                pred_summary = {
                                    "predicted_label": prim,
                                    "display_name": " + ".join(get_class_meta(v)["display_name"] for v in viol_list) if viol_list else prim_meta["display_name"],
                                    "is_violation": len(viol_list) > 0,
                                    "severity": prim_meta["severity"],
                                    "color": prim_meta["color"],
                                    "description": prim_meta["description"],
                                    "detected_violations": viol_list,
                                    "confidence": best_r["confidence"],
                                    "probabilities": merged_probs,
                                    "latency_ms": inf_ms,
                                    "model_fps": round(1000.0 / max(inf_ms, 1.0), 1),
                                    "rider_tracks": [
                                        {
                                            "track_id": r["track_id"],
                                            "rider_count": r["rider_count"],
                                            "violations": r["violations"],
                                            "labels_display": [get_class_meta(v)["display_name"] for v in r["violations"]] or ["Normal (Aman)"],
                                            "is_violation": r["is_violation"],
                                            "confidence": r["confidence"],
                                        }
                                        for r in riders
                                    ],
                                }
                                current_pred = pred_summary
                                with STATE_LOCK:
                                    CAMERA_STATES[cam_id]["prediction"] = pred_summary
                                    CAMERA_STATES[cam_id]["active_riders"] = pred_summary["rider_tracks"]
                                    CAMERA_STATES[cam_id]["last_updated"] = dt.datetime.now().strftime("%H:%M:%S")
                                if viol_list and frame_no % (step * 4) == 0:
                                    _record_detection_event(cam_id, clip_path.name, pred_summary, source="live-cctv")
                        except Exception:
                            pass

                    annotated = draw_rider_boxes_overlay(
                        frame,
                        riders=last_riders,
                        scene_pred=current_pred,
                        cam_code=cam["code"],
                        cam_name=cam["name"],
                        warming_up=not predictor.ready,
                    )
                    ok_jpg, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                    if ok_jpg:
                        jpg_bytes = buf.tobytes()
                        with STATE_LOCK:
                            CAMERA_SNAPSHOTS[cam_id] = jpg_bytes
                        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"

                    frame_no += 1
                    elapsed = time.perf_counter() - t_frame
                    if elapsed < frame_interval:
                        time.sleep(frame_interval - elapsed)
            finally:
                cap.release()

    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.route("/api/cameras/<cam_id>/speaker", methods=["POST"])
def api_camera_speaker(cam_id: str) -> Response:
    if cam_id not in CAMERA_STATES:
        return jsonify({"error": "Kamera tidak ditemukan"}), 404
    body = request.get_json(silent=True) or {}
    msg = str(body.get("message", "")).strip() or "Harap tertib berlalu lintas, patuhi rambu dan gunakan helm SNI."
    if len(msg) > 200:
        msg = msg[:200]
    cam = CAMERA_STATES[cam_id]
    event = {
        "id": f"spk-{int(time.time() * 1000)}",
        "time": dt.datetime.now().strftime("%H:%M:%S"),
        "camera_id": cam_id,
        "camera_code": cam["code"],
        "camera_name": cam["name"],
        "clip_name": "ATCS Public Speaker",
        "predicted_label": "speaker_alert",
        "display_name": f"Imbauan Suara: {msg}",
        "is_violation": False,
        "severity": "info",
        "color": "#0284c7",
        "confidence": 1.0,
        "latency_ms": 0.0,
        "source": "speaker",
    }
    with STATE_LOCK:
        DETECTION_EVENTS.appendleft(event)
    return jsonify({"ok": True, "event": event})


@app.route("/api/sample-videos")
def api_sample_videos() -> Response:
    samples = []
    # Put the 5 uploaded CCTV test videos at the top so user can test them in 1 click
    for fname, desc in UPLOADED_CCTV_VIDEOS:
        p = BASE_DIR / fname
        if p.exists():
            samples.append(
                {
                    "path": fname,
                    "filename": fname,
                    "label": "cctv_upload",
                    "display_name": desc,
                    "is_test": True,
                }
            )

    by_class = _scan_datasets_by_class()
    for cls in PAPER_CLASSES:
        for p in by_class.get(cls, [])[:3]:
            rel = str(p.relative_to(BASE_DIR)).replace("\\", "/")
            samples.append(
                {
                    "path": rel,
                    "filename": p.name,
                    "label": cls,
                    "display_name": get_class_meta(cls)["display_name"],
                    "is_test": False,
                }
            )
    return jsonify({"samples": samples})


def _store_annotated_job(res: dict[str, Any], mp4_path: Path | None) -> str:
    job_id = uuid.uuid4().hex[:12]
    jpegs = res.pop("annotated_jpegs", [])
    with STATE_LOCK:
        while len(JOB_CACHE) >= 4:
            _, old = JOB_CACHE.popitem(last=False)
            old_mp4 = old.get("mp4_path")
            if old_mp4 and Path(old_mp4).exists():
                try:
                    Path(old_mp4).unlink()
                except OSError:
                    pass
        JOB_CACHE[job_id] = {"jpegs": jpegs, "mp4_path": str(mp4_path) if mp4_path else None}
    return job_id


@app.route("/api/jobs/<job_id>/stream")
def api_job_stream(job_id: str) -> Response:
    with STATE_LOCK:
        job = JOB_CACHE.get(job_id)
        jpegs = list(job["jpegs"]) if job else []
    if not jpegs:
        return jsonify({"error": "Stream hasil uji tidak ditemukan"}), 404

    def gen():
        idx = 0
        while True:
            frame_bytes = jpegs[idx % len(jpegs)]
            idx += 1
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            time.sleep(0.16)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame", headers={"Cache-Control": "no-store"})


@app.route("/api/jobs/<job_id>/download")
def api_job_download(job_id: str) -> Response:
    with STATE_LOCK:
        job = JOB_CACHE.get(job_id)
        mp4_path = Path(job["mp4_path"]) if job and job.get("mp4_path") else None
    if mp4_path is None or not mp4_path.exists():
        return jsonify({"error": "File video anotasi tidak ditemukan"}), 404
    return send_file(mp4_path, mimetype="video/mp4", as_attachment=True, download_name=f"annotated_{job_id}.mp4")


@app.route("/api/predict-video", methods=["POST"])
def api_predict_video() -> Response:
    if not predictor.ready:
        return jsonify({"error": "Model AI masih warmup, coba beberapa detik lagi."}), 503

    out_mp4 = Path(tempfile.gettempdir()) / f"rawthefinest_ann_{uuid.uuid4().hex[:8]}.mp4"

    if request.is_json:
        body = request.get_json(silent=True) or {}
        rel_path = str(body.get("sample_path", "")).strip()
        if not rel_path:
            return jsonify({"error": "sample_path wajib diisi."}), 400
        candidate = (BASE_DIR / rel_path).resolve()
        allowed_roots = [DATA_ROOT.resolve(), EXTRA_DATA_ROOT.resolve()]
        allowed_root_files = {(BASE_DIR / fn).resolve() for fn, _ in UPLOADED_CCTV_VIDEOS}
        is_allowed = (
            candidate.exists()
            and (
                any(candidate.is_relative_to(r) for r in allowed_roots)
                or candidate in allowed_root_files
            )
        )
        if not is_allowed:
            return jsonify({"error": "Path video sampel tidak valid."}), 400
        try:
            res = predictor.analyze_video_with_boxes(candidate, out_mp4_path=out_mp4)
            job_id = _store_annotated_job(res, out_mp4)
            res["job_id"] = job_id
            res["stream_url"] = f"/api/jobs/{job_id}/stream"
            res["download_url"] = f"/api/jobs/{job_id}/download"
            res["source_type"] = "dataset_sample"
            return jsonify(res)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    if "file" not in request.files:
        return jsonify({"error": "File video wajib diunggah (field 'file')."}), 400

    file_obj = request.files["file"]
    filename = secure_filename(file_obj.filename or "")
    ext = Path(filename).suffix.lower()
    if not filename or ext not in VIDEO_EXTS:
        return jsonify({"error": f"Format video harus salah satu dari: {sorted(VIDEO_EXTS)}"}), 400

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = Path(tmp.name)
            file_obj.save(tmp)
        res = predictor.analyze_video_with_boxes(tmp_path, out_mp4_path=out_mp4)
        res["filename"] = filename
        job_id = _store_annotated_job(res, out_mp4)
        res["job_id"] = job_id
        res["stream_url"] = f"/api/jobs/{job_id}/stream"
        res["download_url"] = f"/api/jobs/{job_id}/download"
        res["source_type"] = "uploaded_video"
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": f"Gagal memproses video: {exc}"}), 400
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@app.route("/api/cnn-learn/convolve", methods=["POST"])
def api_cnn_convolve() -> Response:
    body = request.get_json(silent=True) or {}
    sample_path = str(body.get("sample_path", "")).strip()
    kernel = body.get("kernel")

    if kernel is not None:
        if not isinstance(kernel, list) or len(kernel) != 3 or any(not isinstance(r, list) or len(r) != 3 for r in kernel):
            return jsonify({"error": "Kernel harus matriks 3x3."}), 400
        try:
            kernel = [[float(v) for v in row] for row in kernel]
        except (TypeError, ValueError):
            return jsonify({"error": "Nilai kernel harus berupa angka."}), 400

    target_video: Path | None = None
    if sample_path:
        cand = (BASE_DIR / sample_path).resolve()
        allowed_roots = [DATA_ROOT.resolve(), EXTRA_DATA_ROOT.resolve()]
        allowed_files = {(BASE_DIR / fn).resolve() for fn, _ in UPLOADED_CCTV_VIDEOS}
        if cand.exists() and (any(cand.is_relative_to(r) for r in allowed_roots) or cand in allowed_files):
            target_video = cand

    if target_video is None:
        for cam in CAMERA_DEFINITIONS:
            pl = CAMERA_PLAYLISTS.get(cam["id"], [])
            if pl:
                target_video = pl[0]
                break

    if target_video is None:
        return jsonify({"error": "Tidak ada video sampel untuk visualisasi CNN."}), 404

    cap = cv2.VideoCapture(str(target_video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return jsonify({"error": "Gagal membaca frame dari video sampel."}), 500

    try:
        explorer = predictor.extract_cnn_explorer(frame, kernel_3x3=kernel)
        explorer["sample_label"] = target_video.parent.name if target_video.parent != BASE_DIR else "cctv_upload"
        explorer["sample_file"] = target_video.name
        return jsonify(explorer)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/outputs/<path:filename>")
def api_outputs(filename: str) -> Response:
    allowed = {"confusion_matrix.png", "training_history.png", "labels.json", "helmet_metrics.json"}
    if filename not in allowed:
        return jsonify({"error": "File tidak diizinkan."}), 404
    target = (OUTPUT_DIR / filename).resolve()
    if not target.is_relative_to(OUTPUT_DIR.resolve()) or not target.exists():
        return jsonify({"error": "File tidak ditemukan."}), 404
    return send_from_directory(OUTPUT_DIR, filename)


_initialize_app_state()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RawTheFinest ATCS + CNN Learning Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5000")))
    args = parser.parse_args()
    print(f"Menjalankan server lokal di http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
