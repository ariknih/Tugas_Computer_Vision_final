"""YOLOv8n ONNX rider-unit detector & multi-object tracker using OpenCV DNN.

Detects persons, motorcycles, and cell phones, groups riders onto each motorcycle,
extracts head boxes for helmet classification, and tracks rider units across frames.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# COCO class IDs used from YOLOv8n
COCO_PERSON = 0
COCO_BICYCLE = 1
COCO_MOTORCYCLE = 3
COCO_CELL_PHONE = 67
TARGET_CLASSES = {COCO_PERSON, COCO_BICYCLE, COCO_MOTORCYCLE, COCO_CELL_PHONE}


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _clip_box(box: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(w - 2, int(x1)))
    y1 = max(0, min(h - 2, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))
    return (x1, y1, x2, y2)


def _estimate_head_box(person_box: tuple[int, int, int, int], img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = person_box
    pw = max(8, x2 - x1)
    ph = max(12, y2 - y1)
    head_h = max(14, int(ph * 0.34))
    head_w = max(14, min(pw, int(head_h * 1.1)))
    cx = (x1 + x2) // 2
    hx1 = cx - head_w // 2
    hy1 = max(0, y1 - int(head_h * 0.08))
    return _clip_box((hx1, hy1, hx1 + head_w, hy1 + head_h), img_w, img_h)


@dataclass
class RiderUnit:
    box: tuple[int, int, int, int]
    moto_box: tuple[int, int, int, int]
    person_boxes: list[tuple[int, int, int, int]]
    head_boxes: list[tuple[int, int, int, int]]
    phone_detected: bool = False
    track_id: int = -1
    rider_count_smooth: int = 1


class YoloOnnxDetector:
    """OpenCV DNN YOLOv8n detector without PyTorch runtime dependency."""

    def __init__(self, onnx_path: str | Path = "models/yolov8n.onnx", input_size: int = 640) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Model ONNX tidak ditemukan: {self.onnx_path}")
        self.input_size = input_size
        self.net = cv2.dnn.readNetFromONNX(str(self.onnx_path))

    def detect_raw(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: float = 0.28,
        iou_thresh: float = 0.45,
    ) -> dict[str, list[tuple[tuple[int, int, int, int], float]]]:
        h, w = frame_bgr.shape[:2]
        sz = self.input_size
        scale = min(sz / w, sz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        dw, dh = (sz - nw) // 2, (sz - nh) // 2
        canvas[dh : dh + nh, dw : dw + nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (sz, sz), swapRB=True, crop=False)
        self.net.setInput(blob)
        out = self.net.forward()  # (1, 84, 8400)
        preds = np.squeeze(out, axis=0).T  # (8400, 84)

        class_scores = preds[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(preds)), cls_ids]

        mask = (confs >= conf_thresh) & np.isin(cls_ids, list(TARGET_CLASSES))
        preds = preds[mask]
        cls_ids = cls_ids[mask]
        confs = confs[mask]

        grouped: dict[str, list[tuple[tuple[int, int, int, int], float]]] = {
            "person": [],
            "motorcycle": [],
            "bicycle": [],
            "cell_phone": [],
        }
        if len(preds) == 0:
            return grouped

        boxes_xywh = []
        for cx, cy, bw, bh in preds[:, :4]:
            x1 = (cx - bw / 2.0 - dw) / scale
            y1 = (cy - bh / 2.0 - dh) / scale
            x2 = (cx + bw / 2.0 - dw) / scale
            y2 = (cy + bh / 2.0 - dh) / scale
            cx1, cy1, cx2, cy2 = _clip_box((x1, y1, x2, y2), w, h)
            boxes_xywh.append([cx1, cy1, cx2 - cx1, cy2 - cy1])

        id_to_key = {
            COCO_PERSON: "person",
            COCO_BICYCLE: "bicycle",
            COCO_MOTORCYCLE: "motorcycle",
            COCO_CELL_PHONE: "cell_phone",
        }
        for cid, key in id_to_key.items():
            c_idx = np.where(cls_ids == cid)[0]
            if len(c_idx) == 0:
                continue
            c_boxes = [boxes_xywh[i] for i in c_idx]
            c_confs = [float(confs[i]) for i in c_idx]
            if cid == COCO_MOTORCYCLE:
                cth = 0.19
            elif cid == COCO_CELL_PHONE:
                cth = 0.22
            elif cid == COCO_BICYCLE:
                cth = 0.35
            else:
                cth = conf_thresh
            keep = cv2.dnn.NMSBoxes(c_boxes, c_confs, cth, iou_thresh)
            if len(keep) > 0:
                for k in np.asarray(keep).flatten():
                    bx, by, bw, bh = c_boxes[int(k)]
                    grouped[key].append(((bx, by, bx + bw, by + bh), c_confs[int(k)]))

        return grouped

    def detect_rider_units(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: float = 0.28,
    ) -> list[RiderUnit]:
        h, w = frame_bgr.shape[:2]
        raw = self.detect_raw(frame_bgr, conf_thresh=conf_thresh)
        motos = [b for b, _ in raw["motorcycle"]]
        # Add bicycle fallback only if not already overlapping a motorcycle
        for bb, _ in raw.get("bicycle", []):
            if all(_box_iou(bb, mb) < 0.35 for mb in motos):
                motos.append(bb)
        persons = [b for b, _ in raw["person"]]
        phones = [b for b, _ in raw["cell_phone"]]

        # Assign each person to the closest overlapping motorcycle
        moto_persons: list[list[tuple[int, int, int, int]]] = [[] for _ in motos]
        matched_person_idxs: set[int] = set()
        for pi, pb in enumerate(persons):
            px1, py1, px2, py2 = pb
            pw = max(1, px2 - px1)
            pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
            best_mi = -1
            best_score = 0.0
            for mi, mb in enumerate(motos):
                mx1, my1, mx2, my2 = mb
                mw, mh = max(1, mx2 - mx1), max(1, my2 - my1)
                x_ov = max(0, min(px2, mx2 + int(mw * 0.10)) - max(px1, mx1 - int(mw * 0.10)))
                if x_ov < min(pw, mw) * 0.30 and not (mx1 - mw * 0.12 <= pcx <= mx2 + mw * 0.12):
                    continue
                if py2 < my1 + mh * 0.05 or py2 > my2 + mh * 0.22:
                    continue
                if py1 > my2:
                    continue
                exp_box = (
                    int(mx1 - mw * 0.18),
                    int(my1 - mh * 1.15),
                    int(mx2 + mw * 0.18),
                    int(my2 + mh * 0.12),
                )
                iou = _box_iou(pb, exp_box)
                dist_penalty = abs(pcx - (mx1 + mx2) * 0.5) / max(mw, 1)
                score = iou + max(0.0, 0.5 - dist_penalty * 0.45)
                if score > best_score:
                    best_score = score
                    best_mi = mi
            if best_mi >= 0:
                moto_persons[best_mi].append(pb)
                matched_person_idxs.add(pi)

        units: list[RiderUnit] = []
        min_unit_h = max(64, int(h * 0.10))
        for mb, p_list in zip(motos, moto_persons):
            if not p_list:
                continue
            all_boxes = [mb] + p_list
            ux1 = min(b[0] for b in all_boxes)
            uy1 = min(b[1] for b in all_boxes)
            ux2 = max(b[2] for b in all_boxes)
            uy2 = max(b[3] for b in all_boxes)
            if (uy2 - uy1) < min_unit_h:
                continue
            pad_x = max(6, int((ux2 - ux1) * 0.08))
            pad_y = max(6, int((uy2 - uy1) * 0.08))
            unit_box = _clip_box((ux1 - pad_x, uy1 - pad_y, ux2 + pad_x, uy2 + pad_y), w, h)

            dedup_p: list[tuple[int, int, int, int]] = []
            for pb in sorted(p_list, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
                if all(_box_iou(pb, exist) < 0.65 for exist in dedup_p):
                    dedup_p.append(pb)

            heads = [_estimate_head_box(pb, w, h) for pb in dedup_p]
            has_phone = any(
                unit_box[0] <= (ph[0] + ph[2]) * 0.5 <= unit_box[2]
                and unit_box[1] <= (ph[1] + ph[3]) * 0.5 <= unit_box[3]
                for ph in phones
            )
            units.append(
                RiderUnit(
                    box=unit_box,
                    moto_box=mb,
                    person_boxes=dedup_p,
                    head_boxes=heads,
                    phone_detected=has_phone,
                    rider_count_smooth=len(dedup_p),
                )
            )

        # Fallback: foreground riders near bottom edge whose motorcycle is clipped off-screen
        for pi, pb in enumerate(persons):
            if pi in matched_person_idxs:
                continue
            px1, py1, px2, py2 = pb
            pw, ph = px2 - px1, py2 - py1
            if py2 >= int(h * 0.90) and ph >= int(h * 0.22) and pw >= int(w * 0.06):
                pad_x = max(12, int(pw * 0.16))
                unit_box = _clip_box((px1 - pad_x, py1 - 10, px2 + pad_x, h), w, h)
                if all(_box_iou(unit_box, u.box) < 0.35 for u in units):
                    heads = [_estimate_head_box(pb, w, h)]
                    has_phone = any(
                        unit_box[0] <= (ph_b[0] + ph_b[2]) * 0.5 <= unit_box[2]
                        and unit_box[1] <= (ph_b[1] + ph_b[3]) * 0.5 <= unit_box[3]
                        for ph_b in phones
                    )
                    units.append(
                        RiderUnit(
                            box=unit_box,
                            moto_box=unit_box,
                            person_boxes=[pb],
                            head_boxes=heads,
                            phone_detected=has_phone,
                            rider_count_smooth=1,
                        )
                    )

        # Suppress only duplicate detections of the same motorcycle box (keep adjacent bikes separate)
        final_units: list[RiderUnit] = []
        for u in sorted(units, key=lambda x: (len(x.person_boxes), (x.box[2] - x.box[0]) * (x.box[3] - x.box[1])), reverse=True):
            if all(_box_iou(u.moto_box, fu.moto_box) < 0.45 for fu in final_units):
                final_units.append(u)
        return final_units


@dataclass
class TrackState:
    track_id: int
    box: tuple[int, int, int, int]
    age: int = 0
    hits: int = 1
    rider_counts: collections.deque = field(default_factory=lambda: collections.deque(maxlen=12))
    crop_frames: collections.deque = field(default_factory=lambda: collections.deque(maxlen=16))
    phone_hits: int = 0
    last_labels: list[str] = field(default_factory=list)
    last_info: dict[str, Any] = field(default_factory=dict)


class RiderTracker:
    """Simple IoU + distance tracker keeping rolling per-rider crops and smoothed counts."""

    def __init__(self, max_age: int = 10, iou_thresh: float = 0.22) -> None:
        self.max_age = max_age
        self.iou_thresh = iou_thresh
        self.next_id = 1
        self.tracks: dict[int, TrackState] = {}

    def update(self, frame_bgr: np.ndarray, units: list[RiderUnit]) -> list[tuple[RiderUnit, TrackState]]:
        for tr in self.tracks.values():
            tr.age += 1

        matched_tracks: set[int] = set()
        assignments: list[tuple[RiderUnit, TrackState]] = []

        # Greedy best-IoU matching
        unmatched_units = list(range(len(units)))
        pairs: list[tuple[float, int, int]] = []
        for ui, u in enumerate(units):
            for tid, tr in self.tracks.items():
                iou = _box_iou(u.box, tr.box)
                if iou >= self.iou_thresh:
                    pairs.append((iou, ui, tid))
        pairs.sort(reverse=True)

        used_units: set[int] = set()
        for _, ui, tid in pairs:
            if ui in used_units or tid in matched_tracks:
                continue
            used_units.add(ui)
            matched_tracks.add(tid)
            u = units[ui]
            tr = self.tracks[tid]
            tr.box = u.box
            tr.age = 0
            tr.hits += 1
            tr.rider_counts.append(len(u.person_boxes))
            if u.phone_detected:
                tr.phone_hits += 1
            x1, y1, x2, y2 = u.box
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size > 0:
                tr.crop_frames.append(cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA))
            u.track_id = tid
            u.rider_count_smooth = int(round(float(np.percentile(list(tr.rider_counts), 75))))
            assignments.append((u, tr))

        for ui in unmatched_units:
            if ui in used_units:
                continue
            u = units[ui]
            tid = self.next_id
            self.next_id += 1
            tr = TrackState(track_id=tid, box=u.box)
            tr.rider_counts.append(len(u.person_boxes))
            if u.phone_detected:
                tr.phone_hits += 1
            x1, y1, x2, y2 = u.box
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size > 0:
                tr.crop_frames.append(cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA))
            self.tracks[tid] = tr
            u.track_id = tid
            u.rider_count_smooth = len(u.person_boxes)
            assignments.append((u, tr))

        stale = [tid for tid, tr in self.tracks.items() if tr.age > self.max_age]
        for tid in stale:
            del self.tracks[tid]

        return assignments
