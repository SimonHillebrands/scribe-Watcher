"""Local CV analyzer using YOLOv8n + MediaPipe (Pose & FaceMesh), RAM-only."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from scribewatcher.analyzers import ObservationResult
from scribewatcher.config import Settings

# Standard COCO class IDs for YOLOv8
COCO_PERSON = 0

# A pose that YOLO does not corroborate must carry credible core landmarks (nose and
# both shoulders): night-IR hallucinations on static objects score ~0.3 visibility
# there, while a real seated person measures >=0.98 even in grainy night frames.
POSE_CORE_LANDMARKS = (0, 11, 12)
POSE_CORE_MIN_VISIBILITY = 0.6
COCO_BOTTLE = 39
COCO_WINE_GLASS = 40
COCO_CUP = 41
COCO_LAPTOP = 63
COCO_REMOTE = 65
COCO_CELL_PHONE = 67
COCO_BOOK = 73

_TRACKED_CLASSES = {
    COCO_PERSON,
    COCO_BOTTLE,
    COCO_WINE_GLASS,
    COCO_CUP,
    COCO_LAPTOP,
    COCO_CELL_PHONE,
    COCO_BOOK,
}

# MediaPipe Pose landmark indices
POSE_NOSE = 0
POSE_LEFT_EYE = 2
POSE_RIGHT_EYE = 5
POSE_LEFT_EAR = 7
POSE_RIGHT_EAR = 8
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16

# MediaPipe FaceMesh lip landmark indices (inner lips + mouth corners)
FACE_UPPER_LIP = 13
FACE_LOWER_LIP = 14
FACE_MOUTH_LEFT = 78
FACE_MOUTH_RIGHT = 308


def _get_xy(lm: Any) -> tuple[float, float, float]:
    """Extract (x, y, visibility) from a MediaPipe landmark or tuple/dict."""
    if isinstance(lm, dict):
        return float(lm["x"]), float(lm["y"]), float(lm.get("visibility", 1.0))
    if isinstance(lm, (tuple, list)):
        vis = float(lm[2]) if len(lm) > 2 else 1.0
        return float(lm[0]), float(lm[1]), vis
    return float(lm.x), float(lm.y), float(getattr(lm, "visibility", 1.0))


def _get_xyz(lm: Any) -> tuple[float, float, float, float]:
    """Extract (x, y, z, visibility) from a MediaPipe 3D world landmark or dict/tuple."""
    if isinstance(lm, dict):
        return (
            float(lm["x"]),
            float(lm["y"]),
            float(lm.get("z", 0.0)),
            float(lm.get("visibility", 1.0)),
        )
    if isinstance(lm, (tuple, list)):
        z = float(lm[2]) if len(lm) > 2 else 0.0
        vis = float(lm[3]) if len(lm) > 3 else 1.0
        return float(lm[0]), float(lm[1]), z, vis
    return (
        float(lm.x),
        float(lm.y),
        float(getattr(lm, "z", 0.0)),
        float(getattr(lm, "visibility", 1.0)),
    )


def pose_core_visibility(pose_landmarks: Sequence[Any]) -> float:
    """Lowest visibility among the core pose landmarks (nose, both shoulders)."""
    try:
        vals: list[float] = []
        for i in POSE_CORE_LANDMARKS:
            lm = pose_landmarks[i]
            vis = lm.get("visibility", 0.0) if isinstance(lm, dict) else getattr(lm, "visibility", 0.0)
            vals.append(float(vis))
        return min(vals)
    except (IndexError, TypeError, ValueError):
        return 0.0


def compute_posture_metrics(
    pose_landmarks: Sequence[Any],
    min_visibility: float = 0.35,
    world_landmarks: Sequence[Any] | None = None,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute (posture_score, slouch_angle_deg, head_yaw_deg, head_pitch_deg).

    Prefers MediaPipe 3D pose_world_landmarks (meters, camera-angle-independent) for
    slouch angle & posture scoring, and avoids false shoulder-tilt penalties when the
    camera views the user from a side / 3/4 angle.
    """
    if len(pose_landmarks) <= POSE_RIGHT_SHOULDER:
        return None, None, None, None

    nose_x, nose_y, nose_v = _get_xy(pose_landmarks[POSE_NOSE])
    le_x, le_y, le_v = _get_xy(pose_landmarks[POSE_LEFT_EAR])
    re_x, re_y, re_v = _get_xy(pose_landmarks[POSE_RIGHT_EAR])
    ls_x, ls_y, ls_v = _get_xy(pose_landmarks[POSE_LEFT_SHOULDER])
    rs_x, rs_y, rs_v = _get_xy(pose_landmarks[POSE_RIGHT_SHOULDER])

    visible_shoulders = [(x, y) for x, y, v in ((ls_x, ls_y, ls_v), (rs_x, rs_y, rs_v)) if v >= min_visibility]
    if not visible_shoulders:
        return None, None, None, None

    sh_x = sum(p[0] for p in visible_shoulders) / len(visible_shoulders)
    sh_y = sum(p[1] for p in visible_shoulders) / len(visible_shoulders)

    visible_ears = [(x, y) for x, y, v in ((le_x, le_y, le_v), (re_x, re_y, re_v)) if v >= min_visibility]
    if visible_ears:
        head_x = sum(p[0] for p in visible_ears) / len(visible_ears)
        head_y = sum(p[1] for p in visible_ears) / len(visible_ears)
    elif nose_v >= min_visibility:
        head_x, head_y = nose_x, nose_y
    else:
        return None, None, None, None

    # Shoulder geometry in 2D: only measure shoulder tilt when facing mostly front-on
    # (when viewing from the side, sdx collapses toward 0 and atan2(sdy, sdx) explodes).
    shoulder_tilt_deg = 0.0
    shoulder_width = 0.0
    sdx = 0.0
    if len(visible_shoulders) == 2:
        sdx = abs(ls_x - rs_x)
        sdy = abs(ls_y - rs_y)
        shoulder_width = math.hypot(sdx, sdy)
        if sdx >= 0.08:
            shoulder_tilt_deg = math.degrees(math.atan2(sdy, sdx))

    # Prefer 3D metric world landmarks when available (true forward + lateral neck angle)
    used_3d = False
    slouch_angle = 0.0
    if world_landmarks is not None and len(world_landmarks) > POSE_RIGHT_SHOULDER:
        wls = _get_xyz(world_landmarks[POSE_LEFT_SHOULDER])
        wrs = _get_xyz(world_landmarks[POSE_RIGHT_SHOULDER])
        wle = _get_xyz(world_landmarks[POSE_LEFT_EAR])
        wre = _get_xyz(world_landmarks[POSE_RIGHT_EAR])
        wno = _get_xyz(world_landmarks[POSE_NOSE])

        w_sh = [p for p in (wls, wrs) if p[3] >= min_visibility]
        w_ears = [p for p in (wle, wre) if p[3] >= min_visibility]
        if w_sh and (w_ears or wno[3] >= min_visibility):
            wsh_x = sum(p[0] for p in w_sh) / len(w_sh)
            wsh_y = sum(p[1] for p in w_sh) / len(w_sh)
            wsh_z = sum(p[2] for p in w_sh) / len(w_sh)
            if w_ears:
                wh_x = sum(p[0] for p in w_ears) / len(w_ears)
                wh_y = sum(p[1] for p in w_ears) / len(w_ears)
                wh_z = sum(p[2] for p in w_ears) / len(w_ears)
            else:
                wh_x, wh_y, wh_z = wno[0], wno[1], wno[2]

            # MediaPipe world coords: +y is down, so vertical rise = wsh_y - wh_y
            dy_3d = wsh_y - wh_y
            horiz_3d = math.hypot(wh_x - wsh_x, wh_z - wsh_z)
            if dy_3d <= 1e-4:
                slouch_angle = 65.0
            else:
                slouch_angle = min(65.0, math.degrees(math.atan2(horiz_3d, dy_3d)))
            used_3d = True

    if not used_3d:
        # 2D fallback: vector from shoulder midpoint UP to ear/head midpoint
        dx = head_x - sh_x
        dy = sh_y - head_y
        if dy <= 1e-4:
            slouch_angle = 60.0
        else:
            slouch_angle = min(65.0, math.degrees(math.atan2(abs(dx), dy)))

    # Head yaw/pitch proxy relative to ears and nose
    head_yaw_deg: float | None = None
    head_pitch_deg: float | None = None
    if nose_v >= min_visibility and visible_ears:
        ear_mid_x = sum(p[0] for p in visible_ears) / len(visible_ears)
        ear_mid_y = sum(p[1] for p in visible_ears) / len(visible_ears)
        ref_scale = max(shoulder_width * 0.5, 0.08)
        yaw_ratio = max(-1.5, min(1.5, (nose_x - ear_mid_x) / ref_scale))
        pitch_ratio = max(-1.5, min(1.5, (nose_y - ear_mid_y) / ref_scale))
        head_yaw_deg = round(yaw_ratio * 45.0, 1)
        head_pitch_deg = round(pitch_ratio * 40.0, 1)

    # Neutral angle threshold: 18 deg in 3D (accounts for natural ear/shoulder Z offset), 12 deg in 2D
    neutral_deg = 18.0 if used_3d else 12.0
    excess_slouch = max(0.0, slouch_angle - neutral_deg)
    excess_tilt = max(0.0, shoulder_tilt_deg - 10.0)
    posture_score = max(0.0, min(100.0, 100.0 - excess_slouch * 2.4 - excess_tilt * 1.1))

    return (
        round(posture_score, 1),
        round(slouch_angle, 1),
        head_yaw_deg,
        head_pitch_deg,
    )


def _boxes_overlap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    pad_x: int = 0,
    pad_y: int = 0,
) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (
        (ax2 + pad_x) < bx1
        or (ax1 - pad_x) > bx2
        or (ay2 + pad_y) < by1
        or (ay1 - pad_y) > by2
    )


def is_active_drinking(
    drink_boxes: Sequence[tuple[int, int, int, int]],
    head_roi: tuple[int, int, int, int] | None,
    pose_landmarks: Sequence[Any] | None,
    frame_w: int,
    frame_h: int,
    min_visibility: float = 0.30,
) -> bool:
    """Return True when a drink container is raised near the head/mouth (active sipping)."""
    if not drink_boxes:
        return False

    # 1. Direct overlap of a cup/bottle/glass with the head/chin zone
    if head_roi is not None:
        hx1, hy1, hx2, hy2 = head_roi
        h_w = hx2 - hx1
        h_h = hy2 - hy1
        sip_zone = (
            max(0, hx1 - int(h_w * 0.25)),
            max(0, hy1),
            min(frame_w, hx2 + int(h_w * 0.25)),
            min(frame_h, hy2 + int(h_h * 0.35)),
        )
        for box in drink_boxes:
            if _boxes_overlap(box, sip_zone):
                return True

    # 2. Container near a raised wrist lifted to upper-chest / face height
    if pose_landmarks is not None and len(pose_landmarks) > POSE_RIGHT_WRIST:
        ls_x, ls_y, ls_v = _get_xy(pose_landmarks[POSE_LEFT_SHOULDER])
        rs_x, rs_y, rs_v = _get_xy(pose_landmarks[POSE_RIGHT_SHOULDER])
        sh_ys = [y for _, y, v in ((ls_x, ls_y, ls_v), (rs_x, rs_y, rs_v)) if v >= min_visibility]
        if sh_ys:
            sh_y_px = (sum(sh_ys) / len(sh_ys)) * frame_h
            for w_idx in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST):
                wx, wy, wv = _get_xy(pose_landmarks[w_idx])
                if wv < min_visibility:
                    continue
                wx_px, wy_px = int(wx * frame_w), int(wy * frame_h)
                # Wrist raised at or above shoulder line
                if wy_px <= sh_y_px + int(frame_h * 0.04):
                    wrist_box = (wx_px - 60, wy_px - 60, wx_px + 60, wy_px + 60)
                    for box in drink_boxes:
                        if _boxes_overlap(box, wrist_box):
                            return True
    return False


def compute_head_roi(
    pose_landmarks: Sequence[Any],
    frame_w: int,
    frame_h: int,
    min_visibility: float = 0.35,
) -> tuple[int, int, int, int] | None:
    """Compute a padded pixel bounding box (x1, y1, x2, y2) around the head for FaceMesh."""
    if len(pose_landmarks) <= POSE_RIGHT_SHOULDER or frame_w <= 0 or frame_h <= 0:
        return None

    head_pts: list[tuple[float, float]] = []
    for idx in (POSE_NOSE, POSE_LEFT_EYE, POSE_RIGHT_EYE, POSE_LEFT_EAR, POSE_RIGHT_EAR):
        x, y, v = _get_xy(pose_landmarks[idx])
        if v >= min_visibility and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            head_pts.append((x * frame_w, y * frame_h))

    if not head_pts:
        return None

    cx = sum(p[0] for p in head_pts) / len(head_pts)
    cy = sum(p[1] for p in head_pts) / len(head_pts)

    # Estimate head scale from shoulder width or head landmark spread
    ls_x, ls_y, ls_v = _get_xy(pose_landmarks[POSE_LEFT_SHOULDER])
    rs_x, rs_y, rs_v = _get_xy(pose_landmarks[POSE_RIGHT_SHOULDER])
    scale = 0.0
    if ls_v >= min_visibility and rs_v >= min_visibility:
        scale = math.hypot((ls_x - rs_x) * frame_w, (ls_y - rs_y) * frame_h) * 0.65

    spread_x = max(p[0] for p in head_pts) - min(p[0] for p in head_pts)
    spread_y = max(p[1] for p in head_pts) - min(p[1] for p in head_pts)
    half = max(scale, spread_x * 1.8, spread_y * 2.2, min(frame_w, frame_h) * 0.10, 80.0)

    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half * 1.05)))
    x2 = min(frame_w, int(round(cx + half)))
    y2 = min(frame_h, int(round(cy + half * 1.15)))
    if (x2 - x1) < 40 or (y2 - y1) < 40:
        return None
    return x1, y1, x2, y2


def compute_mouth_open_ratio(face_landmarks: Sequence[Any]) -> float | None:
    """Compute Mouth Aspect Ratio (MAR): vertical inner-lip opening / mouth width."""
    if len(face_landmarks) <= FACE_MOUTH_RIGHT:
        return None
    ux, uy, _ = _get_xy(face_landmarks[FACE_UPPER_LIP])
    lx, ly, _ = _get_xy(face_landmarks[FACE_LOWER_LIP])
    mx1, my1, _ = _get_xy(face_landmarks[FACE_MOUTH_LEFT])
    mx2, my2, _ = _get_xy(face_landmarks[FACE_MOUTH_RIGHT])

    width = math.hypot(mx2 - mx1, my2 - my1)
    if width <= 1e-5:
        return None
    height = math.hypot(lx - ux, ly - uy)
    return round(height / width, 4)


def classify_activity(
    *,
    presence: bool,
    phone_detected: bool,
    talking_sustained: bool,
    posture_score: float | None = None,
    head_yaw: float | None = None,
    head_pitch: float | None = None,
) -> str:
    """Classify desk productivity state from extracted CV signals."""
    if not presence:
        return "away"
    if phone_detected:
        return "phone"
    if talking_sustained:
        return "meeting"
    # If head is turned sharply away or pitched heavily downward/upward with low posture, mark idle
    if head_yaw is not None and abs(head_yaw) > 55.0:
        return "idle"
    if posture_score is not None and posture_score < 30.0 and head_pitch is not None and head_pitch > 35.0:
        return "idle"
    return "working"


def stamp_debug_hud(
    img: np.ndarray,
    *,
    activity: str,
    confidence: float | None,
    posture_score: float | None,
    slouch_angle: float | None,
    mouth_open_ratio: float | None,
    phone_detected: bool,
    cup_detected: bool,
    drinking_detected: bool = False,
    inference_ms: float,
) -> np.ndarray:
    """Draw a compact top HUD bar matching the final smoothed observation values."""
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = min(46, max(32, int(h * 0.06)))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    posture_txt = f"{posture_score:.1f}" if posture_score is not None else "--"
    slouch_txt = f"{slouch_angle:.1f}d" if slouch_angle is not None else "--"
    mar_txt = f"{mouth_open_ratio:.2f}" if mouth_open_ratio is not None else "--"
    conf_txt = f"{confidence:.2f}" if confidence is not None else "--"
    flags = []
    if phone_detected:
        flags.append("PHONE")
    if drinking_detected:
        flags.append("DRINKING")
    elif cup_detected:
        flags.append("DRINK_NEAR")
    flag_txt = f" | {','.join(flags)}" if flags else ""
    text = (
        f"{activity.upper()} (conf={conf_txt}) | posture={posture_txt} slouch={slouch_txt} "
        f"| MAR={mar_txt}{flag_txt} | {inference_ms:.0f}ms"
    )
    cv2.putText(
        out,
        text,
        (12, int(bar_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55 if w >= 900 else 0.45,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )
    return out


class CVAnalyzer:
    """Fast local CV analyzer combining YOLOv8n + MediaPipe Pose & FaceMesh."""

    name = "cv"

    def __init__(self, settings: Settings, *, show_other_classes: bool = True) -> None:
        self.settings = settings
        self.show_other_classes = show_other_classes
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed. Run `pip install -r requirements.txt` "
                "(or start with `--mock` to test without CV models)."
            ) from exc

        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "mediapipe is not installed. Run `pip install -r requirements.txt` "
                "(or start with `--mock` to test without CV models)."
            ) from exc

        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "Installed mediapipe version does not expose `mp.solutions`. "
                "Install `mediapipe>=0.10.11,<0.10.20` (see requirements.txt)."
            )

        self._yolo = YOLO(settings.yolo_model)
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.35,
        )
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.40,
        )

    def analyze(
        self,
        frame_bgr: np.ndarray | None,
        jpeg_bytes: bytes | None = None,
    ) -> ObservationResult:
        del jpeg_bytes  # Not needed by CVAnalyzer; never retained
        if frame_bgr is None:
            raise ValueError("CVAnalyzer requires a decoded BGR frame in RAM")

        t0 = time.perf_counter()
        h_img, w_img = frame_bgr.shape[:2]

        # 1. YOLOv8 object detection on CPU
        # Respect debug_min_confidence (default 0.25) to filter out noisy low-prob clutter.
        debug_mode = self.settings.save_debug_snapshots
        min_conf = (
            max(0.05, min(self.settings.debug_min_confidence, self.settings.phone_confidence, self.settings.yolo_confidence, self.settings.laptop_confidence))
            if debug_mode
            else min(self.settings.yolo_confidence, self.settings.phone_confidence, self.settings.laptop_confidence)
        )
        detect_classes = (
            None
            if (debug_mode and self.show_other_classes)
            else sorted(_TRACKED_CLASSES)
        )

        results = self._yolo.predict(
            source=frame_bgr,
            conf=min_conf,
            classes=detect_classes,
            verbose=False,
        )

        person_count = 0
        max_person_conf = 0.0
        primary_person_box: tuple[int, int, int, int] | None = None
        phone_detected = False
        laptop_conf_max = 0.0
        cup_detected = False
        objects_seen: list[str] = []
        drawn_boxes: list[tuple[int, int, int, int, str, float, bool]] = []
        debug_detections: list[dict[str, Any]] = []
        drink_candidates: list[tuple[int, int, int, int, str, float, bool]] = []

        names_map = getattr(self._yolo, "names", {}) or {}

        def _ingest_yolo_results(
            res_list: Any,
            *,
            offset_x: int = 0,
            offset_y: int = 0,
            from_crop: bool = False,
        ) -> None:
            nonlocal person_count, max_person_conf, primary_person_box, phone_detected, laptop_conf_max
            if not res_list:
                return
            boxes = res_list[0].boxes
            if boxes is None or len(boxes) == 0:
                return
            xyxy_list = boxes.xyxy.tolist()
            for cls_tensor, conf_tensor, xyxy in zip(boxes.cls, boxes.conf, xyxy_list):
                cls_id = int(cls_tensor.item())
                conf = float(conf_tensor.item())
                if debug_mode and conf < self.settings.debug_min_confidence:
                    continue
                x1 = int(xyxy[0]) + offset_x
                y1 = int(xyxy[1]) + offset_y
                x2 = int(xyxy[2]) + offset_x
                y2 = int(xyxy[3]) + offset_y
                raw_name = str(names_map.get(cls_id, f"cls_{cls_id}")).replace(" ", "_")

                if cls_id == COCO_PERSON and not from_crop:
                    if conf >= self.settings.yolo_confidence:
                        person_count += 1
                        if conf > max_person_conf:
                            max_person_conf = conf
                            primary_person_box = (x1, y1, x2, y2)
                        drawn_boxes.append((x1, y1, x2, y2, "person", conf, True))
                    elif debug_mode:
                        drawn_boxes.append((x1, y1, x2, y2, "person [low]", conf, False))
                    continue

                if cls_id == COCO_CELL_PHONE:
                    if conf >= self.settings.phone_confidence:
                        phone_detected = True
                        objects_seen.append("cell_phone")
                        tag = "cell_phone (zoom)" if from_crop else "cell_phone"
                        drawn_boxes.append((x1, y1, x2, y2, tag, conf, True))
                    elif debug_mode:
                        tag = "cell_phone [low,zoom]" if from_crop else "cell_phone [low]"
                        drawn_boxes.append((x1, y1, x2, y2, tag, conf, False))
                    debug_detections.append({"label": raw_name, "conf": round(conf, 3), "zoom": from_crop})
                    continue

                if cls_id in (COCO_CUP, COCO_BOTTLE, COCO_WINE_GLASS):
                    if conf >= self.settings.yolo_confidence:
                        drink_candidates.append((x1, y1, x2, y2, raw_name, conf, from_crop))
                    elif debug_mode:
                        drawn_boxes.append((x1, y1, x2, y2, f"{raw_name} [low]", conf, False))
                    debug_detections.append({"label": raw_name, "conf": round(conf, 3), "zoom": from_crop})
                    continue

                if cls_id in (COCO_LAPTOP, COCO_BOOK) and not from_crop:
                    # Full-frame pass only, so the measurement means the same thing
                    # whether or not tuning mode widened the zoom pass's class list.
                    if cls_id == COCO_LAPTOP:
                        laptop_conf_max = max(laptop_conf_max, conf)
                    if conf >= self.settings.yolo_confidence:
                        objects_seen.append(raw_name)
                        drawn_boxes.append((x1, y1, x2, y2, raw_name, conf, True))
                    elif debug_mode:
                        drawn_boxes.append((x1, y1, x2, y2, f"{raw_name} [low]", conf, False))
                    debug_detections.append({"label": raw_name, "conf": round(conf, 3), "zoom": False})
                    continue

                if debug_mode and self.show_other_classes and cls_id != COCO_PERSON:
                    tag = f"{raw_name} [other,zoom]" if from_crop else f"{raw_name} [other]"
                    drawn_boxes.append((x1, y1, x2, y2, tag, conf, False))
                    debug_detections.append({"label": raw_name, "conf": round(conf, 3), "zoom": from_crop})

        _ingest_yolo_results(results, offset_x=0, offset_y=0, from_crop=False)

        # 1b. Person-ROI zoomed pass for small hand-held objects (phone, cup, bottle, wine glass)
        person_zone: tuple[int, int, int, int] | None = None
        if primary_person_box is not None:
            px1, py1, px2, py2 = primary_person_box
            pad_x = int((px2 - px1) * 0.25)
            pad_y = int((py2 - py1) * 0.20)
            cx1 = max(0, px1 - pad_x)
            cy1 = max(0, py1 - pad_y)
            cx2 = min(w_img, px2 + pad_x)
            cy2 = min(h_img, py2 + pad_y)
            person_zone = (cx1, cy1, cx2, cy2)
            if (cx2 - cx1) >= 120 and (cy2 - cy1) >= 120:
                crop_bgr = np.ascontiguousarray(frame_bgr[cy1:cy2, cx1:cx2])
                try:
                    small_classes = (
                        None
                        if (debug_mode and self.show_other_classes)
                        else [COCO_CELL_PHONE, COCO_CUP, COCO_BOTTLE, COCO_WINE_GLASS]
                    )
                    crop_res = self._yolo.predict(
                        source=crop_bgr,
                        conf=min_conf,
                        classes=small_classes,
                        verbose=False,
                    )
                    _ingest_yolo_results(crop_res, offset_x=cx1, offset_y=cy1, from_crop=True)
                finally:
                    del crop_bgr

        # Filter drink containers: only count containers inside/near your person/desk zone
        # (ignoring stationary background bottles sitting across the room).
        near_drink_boxes: list[tuple[int, int, int, int]] = []
        bg_drink_count = 0
        for dx1, dy1, dx2, dy2, d_label, d_conf, from_crop in drink_candidates:
            in_zone = (
                from_crop
                or person_zone is None
                or _boxes_overlap((dx1, dy1, dx2, dy2), person_zone)
            )
            if in_zone:
                cup_detected = True
                objects_seen.append(d_label)
                near_drink_boxes.append((dx1, dy1, dx2, dy2))
                tag = f"{d_label} (zoom)" if from_crop else d_label
                drawn_boxes.append((dx1, dy1, dx2, dy2, tag, d_conf, True))
            else:
                bg_drink_count += 1
                if debug_mode:
                    drawn_boxes.append((dx1, dy1, dx2, dy2, f"{d_label} [bg]", d_conf, False))

        # 2. MediaPipe Pose & FaceMesh (convert BGR -> RGB in RAM and discard immediately)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pose_score = None
        slouch_angle = None
        head_yaw = None
        head_pitch = None
        mar = None
        talking_proxy = False
        pose_present = False
        presence = False
        pose_landmarks: list[dict[str, float]] | None = None
        world_landmarks = None
        head_roi: tuple[int, int, int, int] | None = None
        face_detected_via = None
        pose_source = None
        pose_discarded_vis: float | None = None

        try:
            pose_res = self._pose.process(rgb)
            if pose_res.pose_landmarks:
                pose_present = True
                pose_source = "full_frame"
                pose_landmarks = [
                    {"x": float(lm.x), "y": float(lm.y), "visibility": float(lm.visibility)}
                    for lm in pose_res.pose_landmarks.landmark
                ]
                if pose_res.pose_world_landmarks:
                    world_landmarks = pose_res.pose_world_landmarks.landmark
            elif person_zone is not None:
                # Person-ROI Pose fallback when full-frame Pose misses an angled/upper-body view
                cx1, cy1, cx2, cy2 = person_zone
                crop_w = max(1, cx2 - cx1)
                crop_h = max(1, cy2 - cy1)
                p_crop = np.ascontiguousarray(rgb[cy1:cy2, cx1:cx2])
                try:
                    crop_pose = self._pose.process(p_crop)
                    if crop_pose.pose_landmarks:
                        pose_present = True
                        pose_source = "person_roi"
                        pose_landmarks = [
                            {
                                "x": (cx1 + float(lm.x) * crop_w) / float(w_img),
                                "y": (cy1 + float(lm.y) * crop_h) / float(h_img),
                                "visibility": float(lm.visibility),
                            }
                            for lm in crop_pose.pose_landmarks.landmark
                        ]
                        if crop_pose.pose_world_landmarks:
                            world_landmarks = crop_pose.pose_world_landmarks.landmark
                finally:
                    del p_crop

            if pose_landmarks is not None and person_count == 0:
                core_vis = pose_core_visibility(pose_landmarks)
                if core_vis < POSE_CORE_MIN_VISIBILITY:
                    # Hallucination guard: without a YOLO person, an implausible pose
                    # (e.g. a skeleton on a plate in night-IR) must not assert presence
                    # or contribute posture angles.
                    pose_discarded_vis = round(core_vis, 3)
                    pose_present = False
                    pose_landmarks = None
                    world_landmarks = None
                    pose_source = None

            if pose_landmarks is not None:
                pose_score, slouch_angle, head_yaw, head_pitch = compute_posture_metrics(
                    pose_landmarks,
                    world_landmarks=world_landmarks,
                )
                head_roi = compute_head_roi(pose_landmarks, w_img, h_img)

            presence = person_count > 0 or pose_present
            if presence:
                face_res = None
                if head_roi is not None:
                    rx1, ry1, rx2, ry2 = head_roi
                    crop = np.ascontiguousarray(rgb[ry1:ry2, rx1:rx2])
                    try:
                        face_res = self._face_mesh.process(crop)
                        if face_res.multi_face_landmarks:
                            face_detected_via = "head_roi"
                    finally:
                        del crop

                if face_res is None or not face_res.multi_face_landmarks:
                    face_res = self._face_mesh.process(rgb)
                    if face_res.multi_face_landmarks:
                        face_detected_via = "full_frame"

                if face_res.multi_face_landmarks:
                    mar = compute_mouth_open_ratio(face_res.multi_face_landmarks[0].landmark)
                    if mar is not None and mar >= self.settings.mouth_open_threshold:
                        talking_proxy = True
        finally:
            del rgb

        drinking_detected = is_active_drinking(
            near_drink_boxes,
            head_roi,
            pose_landmarks,
            w_img,
            h_img,
        )

        debug_frame: np.ndarray | None = None
        if self.settings.save_debug_snapshots:
            debug_frame = self._render_annotations(
                frame_bgr,
                drawn_boxes=drawn_boxes,
                pose_landmarks=pose_landmarks,
                head_roi=head_roi,
                drinking_detected=drinking_detected,
            )

        if presence and person_count == 0:
            person_count = 1
            max_person_conf = 0.55

        activity = classify_activity(
            presence=presence,
            phone_detected=phone_detected,
            talking_sustained=False,  # Temporal talking smoothing happens in Poller
            posture_score=pose_score,
            head_yaw=head_yaw,
            head_pitch=head_pitch,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        meta: dict[str, Any] = {"objects": sorted(set(objects_seen))}
        if face_detected_via:
            meta["face_roi"] = face_detected_via
        if pose_source:
            meta["pose_source"] = pose_source
        if pose_discarded_vis is not None:
            meta["pose_discarded_vis"] = pose_discarded_vis
        if bg_drink_count:
            meta["bg_drinks_ignored"] = bg_drink_count
        if debug_mode and debug_detections:
            meta["debug_detections"] = sorted(
                debug_detections, key=lambda d: d["conf"], reverse=True
            )[:10]
        laptop_detected = laptop_conf_max >= self.settings.laptop_confidence

        return ObservationResult(
            presence=presence,
            activity=activity,
            confidence=round(max_person_conf, 3) if presence else 0.0,
            posture_score=pose_score,
            slouch_angle=slouch_angle,
            head_yaw=head_yaw,
            head_pitch=head_pitch,
            phone_detected=phone_detected,
            cup_detected=cup_detected,
            laptop_detected=laptop_detected,
            laptop_conf=round(laptop_conf_max, 3) if laptop_detected else None,
            drinking_detected=drinking_detected,
            talking_proxy=talking_proxy,
            mouth_open_ratio=mar,
            person_count=person_count,
            inference_ms=elapsed_ms,
            analyzer=self.name,
            meta=meta,
            debug_frame=debug_frame,
        )

    @staticmethod
    def _render_annotations(
        frame_bgr: np.ndarray,
        *,
        drawn_boxes: list[tuple[int, int, int, int, str, float, bool]],
        pose_landmarks: Sequence[Any] | None,
        head_roi: tuple[int, int, int, int] | None,
        drinking_detected: bool = False,
    ) -> np.ndarray:
        """Render YOLO boxes (active + low-conf/other), upper-body Pose skeleton, and head ROI."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        palette = {
            "person": (129, 185, 16),       # emerald (BGR)
            "cell_phone": (11, 158, 245),   # amber
            "cup": (248, 189, 56),          # sky
            "bottle": (248, 189, 56),
            "wine_glass": (248, 189, 56),
            "laptop": (180, 163, 148),      # slate
            "book": (180, 163, 148),
        }

        # Draw low-conf/other/background boxes first so active boxes stay visually on top
        ordered = sorted(drawn_boxes, key=lambda item: item[6])
        for x1, y1, x2, y2, label, conf, is_active in ordered:
            base_key = label.split(" ", 1)[0]
            if is_active:
                color = palette.get(base_key, (200, 200, 200))
                thickness = 3
            else:
                color = (180, 130, 210)  # muted lavender for low-conf / other / background
                thickness = 1

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            tag = f"{label} {conf:.2f}"
            font_scale = 0.65 if is_active else 0.52
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2 if is_active else 1)
            ty = max(th + 10, y1 - 6)
            cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 10, ty + 4), (15, 23, 42), -1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 5, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                2 if is_active else 1,
                cv2.LINE_AA,
            )

        if head_roi is not None:
            rx1, ry1, rx2, ry2 = head_roi
            roi_color = (153, 72, 236) if drinking_detected else (248, 189, 56)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), roi_color, 3 if drinking_detected else 2)
            cv2.putText(
                canvas,
                "DRINKING!" if drinking_detected else "head_roi",
                (rx1 + 4, max(22, ry1 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6 if drinking_detected else 0.55,
                roi_color,
                2 if drinking_detected else 1,
                cv2.LINE_AA,
            )

        if pose_landmarks is not None and len(pose_landmarks) > POSE_RIGHT_SHOULDER:
            pts: dict[int, tuple[int, int]] = {}
            for idx in (
                POSE_NOSE,
                POSE_LEFT_EAR,
                POSE_RIGHT_EAR,
                POSE_LEFT_SHOULDER,
                POSE_RIGHT_SHOULDER,
                POSE_LEFT_WRIST,
                POSE_RIGHT_WRIST,
            ):
                if idx < len(pose_landmarks):
                    lx, ly, lv = _get_xy(pose_landmarks[idx])
                    if lv >= 0.35:
                        px, py = int(lx * w), int(ly * h)
                        pts[idx] = (px, py)
                        dot_color = (56, 189, 248) if idx in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST) else (236, 72, 153)
                        cv2.circle(canvas, (px, py), 6, dot_color, -1)

            if POSE_LEFT_SHOULDER in pts and POSE_RIGHT_SHOULDER in pts:
                cv2.line(canvas, pts[POSE_LEFT_SHOULDER], pts[POSE_RIGHT_SHOULDER], (99, 102, 241), 3)
                sh_mid = (
                    (pts[POSE_LEFT_SHOULDER][0] + pts[POSE_RIGHT_SHOULDER][0]) // 2,
                    (pts[POSE_LEFT_SHOULDER][1] + pts[POSE_RIGHT_SHOULDER][1]) // 2,
                )
                ear_pts = [pts[i] for i in (POSE_LEFT_EAR, POSE_RIGHT_EAR) if i in pts]
                if ear_pts:
                    ear_mid = (
                        sum(p[0] for p in ear_pts) // len(ear_pts),
                        sum(p[1] for p in ear_pts) // len(ear_pts),
                    )
                    cv2.line(canvas, sh_mid, ear_mid, (16, 185, 129), 3)

        # Downscale wide 4MP snapshots to max 1280px wide to keep debug JPEGs lightweight
        max_w = 1280
        if w > max_w:
            scale = max_w / float(w)
            canvas = cv2.resize(canvas, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        return canvas

    def close(self) -> None:
        self._pose.close()
        self._face_mesh.close()
