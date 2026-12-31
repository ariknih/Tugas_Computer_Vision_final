"""Extract labeled rider-unit clips and head crops from the 5 uploaded CCTV videos.

Keeps dataset_activity/ completely untouched. Writes:
- dataset_cctv_riders/<class>/*.mp4  (16-frame 112x112 rider-unit track clips)
- dataset_cctv_heads/{helmet,no_helmet}/*.png  (head crops for helmet classifier)
"""

from __future__ import annotations

import shutil
from pathlib import Path
import cv2
import numpy as np

from rider_detector import YoloOnnxDetector, _clip_box

RIDERS_DIR = Path("dataset_cctv_riders")
HEADS_DIR = Path("dataset_cctv_heads")


def _extract_region_track_clip(
    frames: list[np.ndarray],
    detector: YoloOnnxDetector,
    t_start_s: float,
    t_end_s: float,
    fps: float,
    cx_range: tuple[float, float],
    cy_range: tuple[float, float],
    out_mp4: Path,
    head_label: str | None = None,
    head_prefix: str = "",
) -> int:
    """Follow the dominant RiderUnit inside (cx_range, cy_range) across [t_start_s, t_end_s]."""
    i0 = max(0, int(round(t_start_s * fps)))
    i1 = min(len(frames) - 1, int(round(t_end_s * fps)))
    if i1 <= i0 + 4:
        return 0

    sample_idxs = np.linspace(i0, i1, 16).astype(int)
    crops: list[np.ndarray] = []
    last_box: tuple[int, int, int, int] | None = None
    heads_saved = 0
    h_img, w_img = frames[0].shape[:2]

    for step_i, fi in enumerate(sample_idxs):
        fr = frames[int(fi)]
        units = detector.detect_rider_units(fr, conf_thresh=0.25)

        best_u = None
        best_dist = 1e9
        for u in units:
            ux1, uy1, ux2, uy2 = u.box
            ucx = (ux1 + ux2) * 0.5 / w_img
            ucy = (uy1 + uy2) * 0.5 / h_img
            if last_box is None:
                if cx_range[0] <= ucx <= cx_range[1] and cy_range[0] <= ucy <= cy_range[1]:
                    # Prefer units closer to center of requested box
                    tcx = (cx_range[0] + cx_range[1]) * 0.5
                    tcy = (cy_range[0] + cy_range[1]) * 0.5
                    d = abs(ucx - tcx) + abs(ucy - tcy)
                    if d < best_dist:
                        best_dist = d
                        best_u = u
            else:
                lcx = (last_box[0] + last_box[2]) * 0.5 / w_img
                lcy = (last_box[1] + last_box[3]) * 0.5 / h_img
                d = abs(ucx - lcx) + abs(ucy - lcy)
                if d < 0.22 and d < best_dist:
                    best_dist = d
                    best_u = u

        if best_u is not None:
            last_box = best_u.box
            if head_label is not None and best_u.head_boxes:
                # Save head crop from first/primary rider (or all clear heads for pure no_helmet/triple)
                target_heads = best_u.head_boxes if head_label == "no_helmet" and len(best_u.head_boxes) <= 3 else [best_u.head_boxes[0]]
                for hi, (hx1, hy1, hx2, hy2) in enumerate(target_heads):
                    if (hx2 - hx1) >= 24 and (hy2 - hy1) >= 24:
                        hcrop = fr[hy1:hy2, hx1:hx2]
                        if hcrop.size > 0:
                            hp = HEADS_DIR / head_label / f"{head_prefix}_s{step_i}_h{hi}.png"
                            cv2.imwrite(str(hp), cv2.resize(hcrop, (96, 96), interpolation=cv2.INTER_AREA))
                            heads_saved += 1

        if last_box is not None:
            x1, y1, x2, y2 = _clip_box(last_box, w_img, h_img)
            crop = fr[y1:y2, x1:x2]
            if crop.size > 0:
                crops.append(cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA))

    if len(crops) < 8:
        return heads_saved

    # Pad uniformly to 16 frames if any leading frames missed detection
    while len(crops) < 16:
        crops.insert(0, crops[0])
    if len(crops) > 16:
        crops = [crops[int(i)] for i in np.linspace(0, len(crops) - 1, 16)]

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (112, 112))
    for c in crops:
        writer.write(c)
    writer.release()
    return heads_saved


def main() -> None:
    if RIDERS_DIR.exists():
        shutil.rmtree(RIDERS_DIR)
    if HEADS_DIR.exists():
        shutil.rmtree(HEADS_DIR)
    (HEADS_DIR / "helmet").mkdir(parents=True, exist_ok=True)
    (HEADS_DIR / "no_helmet").mkdir(parents=True, exist_ok=True)

    det = YoloOnnxDetector("models/yolov8n.onnx")

    # Video specs: (filename, list of (label, t0, t1, cx_range, cy_range, head_label, tag))
    specs = [
        (
            "gemini_generated_video_429bcf86.mp4",
            [
                # Left black-shirt helmeted rider: smoking throughout (0-9.6s)
                ("smoking", 0.0, 2.8, (0.04, 0.25), (0.50, 0.96), "helmet", "429_left_smk0"),
                ("smoking", 4.0, 6.8, (0.04, 0.25), (0.50, 0.96), "helmet", "429_left_smk1"),
                ("smoking", 5.5, 8.3, (0.04, 0.25), (0.50, 0.96), "helmet", "429_left_smk2"),
                ("smoking", 6.8, 9.6, (0.04, 0.25), (0.50, 0.96), "helmet", "429_left_smk3"),
                # Middle rider: helmeted 0-2.0s, no_helmet 5.2-9.6s
                ("normal", 0.0, 2.2, (0.32, 0.56), (0.42, 0.96), "helmet", "429_mid_norm"),
                ("no_helmet", 5.0, 7.3, (0.30, 0.55), (0.42, 0.96), "no_helmet", "429_mid_nh1"),
                ("no_helmet", 6.2, 8.5, (0.28, 0.55), (0.42, 0.96), "no_helmet", "429_mid_nh2"),
                ("no_helmet", 7.2, 9.6, (0.25, 0.55), (0.42, 0.96), "no_helmet", "429_mid_nh3"),
                # Right 3-rider bike without helmets
                ("triple_riding", 0.0, 3.2, (0.55, 0.85), (0.38, 0.92), "no_helmet", "429_right_tr1"),
                ("triple_riding", 3.0, 6.2, (0.52, 0.82), (0.38, 0.92), "no_helmet", "429_right_tr2"),
                ("triple_riding", 5.8, 9.2, (0.48, 0.80), (0.38, 0.92), "no_helmet", "429_right_tr3"),
            ],
        ),
        (
            "gemini_generated_video_6377405f.mp4",
            [
                # Left family triple riding
                ("triple_riding", 1.8, 4.5, (0.30, 0.62), (0.36, 0.95), None, "637_fam_tr1"),
                ("triple_riding", 4.0, 6.8, (0.22, 0.55), (0.45, 0.96), None, "637_fam_tr2"),
                ("triple_riding", 6.2, 8.8, (0.08, 0.42), (0.55, 0.98), None, "637_fam_tr3"),
                # Middle red-shirt helmetless rider
                ("no_helmet", 3.5, 6.5, (0.45, 0.62), (0.28, 0.58), "no_helmet", "637_red_nh1"),
                ("no_helmet", 5.5, 8.8, (0.48, 0.66), (0.35, 0.68), "no_helmet", "637_red_nh2"),
                # Right smoking helmetless rider
                ("smoking", 3.0, 6.2, (0.52, 0.75), (0.42, 0.82), "no_helmet", "637_smk1"),
                ("smoking", 5.0, 8.0, (0.48, 0.70), (0.48, 0.90), "no_helmet", "637_smk2"),
                ("smoking", 6.5, 9.5, (0.44, 0.68), (0.55, 0.96), "no_helmet", "637_smk3"),
            ],
        ),
        (
            "gemini_generated_video_69b048fb.mp4",
            [
                # Left rider without helmet
                ("no_helmet", 0.0, 3.2, (0.14, 0.34), (0.40, 0.88), "no_helmet", "69b_left_nh1"),
                ("no_helmet", 3.2, 6.5, (0.14, 0.34), (0.40, 0.88), "no_helmet", "69b_left_nh2"),
                ("no_helmet", 6.2, 9.5, (0.14, 0.34), (0.40, 0.88), "no_helmet", "69b_left_nh3"),
                # Bottom-right denim jacket rider smoking while wearing helmet
                ("smoking", 2.5, 5.2, (0.65, 0.92), (0.48, 0.95), "helmet", "69b_smk1"),
                ("smoking", 4.5, 7.2, (0.65, 0.92), (0.48, 0.95), "helmet", "69b_smk2"),
                ("smoking", 6.0, 8.8, (0.64, 0.90), (0.48, 0.95), "helmet", "69b_smk3"),
                ("smoking", 7.0, 9.8, (0.62, 0.88), (0.48, 0.95), "helmet", "69b_smk4"),
                # Middle driver wearing helmet (early frames)
                ("normal", 0.0, 3.0, (0.32, 0.48), (0.44, 0.85), "helmet", "69b_mid_norm"),
                ("normal", 3.0, 6.0, (0.32, 0.48), (0.44, 0.85), "helmet", "69b_mid_norm2"),
            ],
        ),
        (
            "gemini_generated_video_d771f949.mp4",
            [
                # Smoking helmetless rider at start (0-2.8s)
                ("smoking", 0.0, 2.6, (0.58, 0.84), (0.30, 0.85), "no_helmet", "d77_smk1"),
                ("smoking", 0.4, 2.8, (0.58, 0.84), (0.30, 0.85), "no_helmet", "d77_smk2"),
                # Red scooter rider: helmet on early (2.0-4.0s), phone_use without helmet (5.4-9.8s)
                ("normal", 2.0, 4.0, (0.08, 0.36), (0.50, 0.92), "helmet", "d77_norm"),
                ("phone_use", 5.2, 7.3, (0.12, 0.42), (0.52, 0.94), None, "d77_ph0"),
                ("phone_use", 5.4, 7.6, (0.12, 0.42), (0.52, 0.94), "no_helmet", "d77_ph1"),
                ("phone_use", 6.1, 8.3, (0.12, 0.42), (0.52, 0.94), "no_helmet", "d77_ph2"),
                ("phone_use", 6.4, 9.2, (0.12, 0.42), (0.52, 0.94), None, "d77_ph2b"),
                ("phone_use", 6.8, 9.0, (0.12, 0.42), (0.52, 0.94), "no_helmet", "d77_ph3"),
                ("phone_use", 7.4, 9.6, (0.12, 0.42), (0.52, 0.94), "no_helmet", "d77_ph4"),
                ("phone_use", 5.8, 9.8, (0.12, 0.42), (0.52, 0.94), None, "d77_ph5"),
                # Background triple riding without helmets (5.8-8.6s)
                ("triple_riding", 5.8, 8.4, (0.20, 0.72), (0.38, 0.72), "no_helmet", "d77_tr1"),
                ("triple_riding", 6.2, 8.7, (0.12, 0.68), (0.40, 0.72), "no_helmet", "d77_tr2"),
            ],
        ),
        (
            "gemini_generated_video_e1952467.mp4",
            [
                # Smoking helmetless rider crossing center (0-2.8s)
                ("smoking", 0.0, 2.6, (0.16, 0.60), (0.24, 0.65), "no_helmet", "e19_smk1"),
                ("smoking", 0.3, 2.8, (0.14, 0.56), (0.26, 0.68), "no_helmet", "e19_smk2"),
                # Red scooter triple riding (2.5-7.5s)
                ("triple_riding", 2.2, 4.8, (0.25, 0.66), (0.36, 0.70), "no_helmet", "e19_tr1"),
                ("triple_riding", 4.2, 7.2, (0.48, 0.72), (0.18, 0.52), "no_helmet", "e19_tr2"),
                # Delivery box helmeted rider (5.5-9.5s)
                ("normal", 5.5, 9.2, (0.16, 0.42), (0.44, 0.78), "helmet", "e19_deliv_norm"),
                ("normal", 6.5, 9.6, (0.16, 0.42), (0.44, 0.78), "helmet", "e19_deliv_norm2"),
                # Background helmetless scooter rider (0.5-3.5s)
                ("no_helmet", 0.5, 3.4, (0.48, 0.68), (0.24, 0.48), "no_helmet", "e19_nh1"),
            ],
        ),
    ]

    clip_counts = {}
    head_total = 0
    for vid_name, items in specs:
        cap = cv2.VideoCapture(vid_name)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        print(f"Loaded {vid_name}: {len(frames)} frames @ {fps:.1f}fps")

        for cls, t0, t1, cxr, cyr, h_lbl, tag in items:
            out_mp4 = RIDERS_DIR / cls / f"{tag}.mp4"
            hs = _extract_region_track_clip(
                frames, det, t0, t1, fps, cxr, cyr, out_mp4, head_label=h_lbl, head_prefix=tag
            )
            head_total += hs
            if out_mp4.exists():
                clip_counts[cls] = clip_counts.get(cls, 0) + 1

    print("\n=== EXTRACTED RIDER CLIPS (dataset_cctv_riders) ===")
    for k, v in sorted(clip_counts.items()):
        print(f"  {k}: {v} klip")
    for hcls in ["helmet", "no_helmet"]:
        n_h = len(list((HEADS_DIR / hcls).glob("*.png")))
        print(f"  Head crop [{hcls}]: {n_h} gambar")


if __name__ == "__main__":
    main()
