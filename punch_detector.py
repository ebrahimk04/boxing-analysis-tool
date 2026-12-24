"""
Live Webcam Punch Detector
---------------------------
Tracks your pose with MediaPipe, counts punches with a guard/extended state
machine, and labels each one (Jab, Cross, Lead/Rear Hook, Lead/Rear Uppercut)
using the classifier trained on BoxingVI. The state machine decides WHEN a
punch happened, the model decides what KIND it was.

Setup:
    pip install mediapipe opencv-python scikit-learn

Needs punch_classifier.pkl (from train_classifier.py) in this folder. Without
it the script still counts punches, just with no type breakdown. The pose
model downloads automatically on first run.

Run:
    python punch_detector.py

Controls:
    q - quit
    d - toggle debug numbers
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import time
import math
import os
import urllib.request
import pickle
from collections import deque

# ask the driver for a wider frame, the default mode is often cropped in
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

POSE_MODEL_PATH = "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# trained classifier (optional)
CLASSIFIER_PATH = "punch_classifier.pkl"

# has to match FEATURES in train_classifier.py, same order
MODEL_FEATURES_ORDER = ["min_elbow_angle", "max_elbow_angle", "lateral_travel",
                         "vertical_travel", "path_curvature", "num_frames"]

# recent frames kept per arm, used to classify a punch
BUFFER_MAXLEN = 20

# BlazePose indices. Left/right are swapped because the feed is mirrored.
LEFT_SHOULDER, RIGHT_SHOULDER = 12, 11
LEFT_ELBOW, RIGHT_ELBOW = 14, 13
LEFT_WRIST, RIGHT_WRIST = 16, 15
NOSE = 0  # stand-in for head position

# ---- Tunable settings ----
# Distances are in shoulder-widths so camera distance matters less.
# Press 'd' while running to see live numbers for tuning.
PUNCH_SPEED_THRESHOLD = 4.0    # how fast the arm has to snap out (shoulder-widths/sec)
EXTEND_THRESHOLD = 1.3         # wrist-to-shoulder distance that counts as extended
RETRACT_THRESHOLD = 0.85       # arm must drop below this before the next punch
SMOOTHING = 0.5                # EMA factor, lower = smoother but laggier
VISIBILITY_THRESHOLD = 0.5     # min landmark confidence to trust it
MIN_TIME_BETWEEN_PUNCHES = 0.35  # seconds, stops a hook from double counting
WRIST_OVERLAP_THRESHOLD = 1.3  # wrists closer than this are probably one occluded hand
FOREARM_TOO_LONG_TOLERANCE = 0.5    # forearm this much longer than baseline = bad reading
FOREARM_TOO_SHORT_TOLERANCE = 0.55  # more lenient, punches toward the camera shorten it
FOREARM_BASELINE_SMOOTHING = 0.05   # slow EMA so bad frames can't drag the baseline
WRIST_ABSOLUTE_SPEED_THRESHOLD = 2.5  # the wrist itself must move this fast (blocks torso rotation)
HEAD_EXTEND_THRESHOLD = 1.1    # wrist must also travel away from the nose
CLASSIFICATION_DELAY = 0.15    # seconds, lets the frame window catch the end of the punch
MAX_PLAUSIBLE_DIST = 3.0       # ignore impossible readings from the tracker

# your lead arm: left for orthodox, right for southpaw
LEAD_ARM = "left"

# the model is only trusted for punch shape, lead/rear comes from which arm fired
SHAPE_GROUPS = {
    "Straight": ["Jab", "Cross"],
    "Hook": ["Lead Hook", "Rear Hook"],
    "Uppercut": ["Lead Uppercut", "Rear Uppercut"],
}
LABEL_TO_SHAPE = {label: shape for shape, labels in SHAPE_GROUPS.items() for label in labels}

# ---- HUD colors (BGR) ----
COLOR_LEFT = (0, 180, 255)
COLOR_RIGHT = (255, 180, 0)
COLOR_ACCENT = (0, 255, 255)
COLOR_TEXT = (235, 235, 235)
COLOR_MUTED = (150, 150, 150)
COLOR_WARN = (60, 60, 255)
COLOR_PANEL_BG = (18, 18, 18)
HUD_ALPHA = 0.55  # panel opacity


def ensure_model():
    # download the pose model on first run
    if not os.path.exists(POSE_MODEL_PATH):
        print("Downloading pose model (one-time, ~5-10MB)...")
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
        print("Model downloaded.")


def load_classifier():
    # no model file isn't fatal, punches just won't get a type
    if not os.path.exists(CLASSIFIER_PATH):
        print(f"No {CLASSIFIER_PATH} found - running with the simple elbow-angle "
              f"rule only. Copy your trained model into this folder to enable it.")
        return None
    with open(CLASSIFIER_PATH, "rb") as f:
        model = pickle.load(f)
    print(f"Loaded punch classifier from {CLASSIFIER_PATH}")
    return model


def path_deviation(path):
    # same as prepare_boxingvi_data.py, has to match what the model trained on
    if len(path) < 2:
        return 0.0
    ax, ay = path[0]
    bx, by = path[-1]
    abx, aby = bx - ax, by - ay
    ab_len = math.hypot(abx, aby)
    if ab_len == 0:
        return 0.0
    deviations = []
    for px, py in path:
        apx, apy = px - ax, py - ay
        cross = abx * apy - aby * apx
        deviations.append(abs(cross) / ab_len)
    return sum(deviations) / len(deviations)


def robust_min_max(values, trim=1):
    # same as prepare_boxingvi_data.py, drops one glitchy frame from each end
    if len(values) <= 2 * trim:
        return min(values), max(values)
    sorted_vals = sorted(values)
    return sorted_vals[trim], sorted_vals[-(trim + 1)]


def extract_model_features(buffer):
    """Live version of extract_features() in prepare_boxingvi_data.py: same 6
    numbers, same order. Shoulder width is averaged over the window to match
    training."""
    angles, wrist_path, shoulder_widths = [], [], []
    for shoulder, elbow, wrist, other_shoulder in buffer:
        angles.append(joint_angle(shoulder, elbow, wrist))
        wrist_path.append((wrist.x, wrist.y))
        shoulder_widths.append(distance(shoulder, other_shoulder))

    wrist_xs = [p[0] for p in wrist_path]
    wrist_ys = [p[1] for p in wrist_path]
    avg_shoulder_width = sum(shoulder_widths) / len(shoulder_widths) if shoulder_widths else 1.0
    if avg_shoulder_width < 0.01:
        avg_shoulder_width = 1.0
    min_elbow_angle, max_elbow_angle = robust_min_max(angles)

    return [
        min_elbow_angle,                                              # min_elbow_angle
        max_elbow_angle,                                              # max_elbow_angle
        (max(wrist_xs) - min(wrist_xs)) / avg_shoulder_width,        # lateral_travel
        (max(wrist_ys) - min(wrist_ys)) / avg_shoulder_width,        # vertical_travel
        path_deviation(wrist_path) / avg_shoulder_width,              # path_curvature
        len(buffer),                                                  # num_frames
    ]


def classify_with_known_arm(classifier, feats, arm_side):
    """Pick the punch shape from the model's probabilities, then set lead/rear
    from the arm that threw it. Returns (label, confidence)."""
    probs = classifier.predict_proba([feats])[0]
    class_to_prob = dict(zip(classifier.classes_, probs))

    shape_scores = {shape: sum(class_to_prob.get(label, 0.0) for label in labels)
                     for shape, labels in SHAPE_GROUPS.items()}
    best_shape = max(shape_scores, key=shape_scores.get)
    confidence = shape_scores[best_shape]

    is_lead = (arm_side == LEAD_ARM)
    if best_shape == "Straight":
        label = "Jab" if is_lead else "Cross"
    elif best_shape == "Hook":
        label = "Lead Hook" if is_lead else "Rear Hook"
    else:
        label = "Lead Uppercut" if is_lead else "Rear Uppercut"

    return label, confidence


def maybe_classify(arm, arm_side, classifier, now, nose_confident, wrist_gap):
    # classify once the delay is up, even if the arm briefly drops out of view
    if classifier is None or arm.pending_classify_at is None or now < arm.pending_classify_at:
        return
    feats = extract_model_features(list(arm.buffer))
    label, conf = classify_with_known_arm(classifier, feats, arm_side)
    arm.last_model_prediction = label
    arm.last_model_confidence = conf
    arm.shape_counts[LABEL_TO_SHAPE[label]] += 1
    log_punch(arm_side.upper(), label, conf, feats, arm.smoothed_head_dist, nose_confident, wrist_gap)
    arm.pending_classify_at = None


def log_punch(arm_side, model_label, model_conf, feats, head_dist, nose_confident, wrist_gap):
    # print everything about each punch so sessions can be reviewed later
    feat_str = ", ".join(f"{name}={val:.2f}" for name, val in zip(MODEL_FEATURES_ORDER, feats))
    nose_note = f"headdist={head_dist:.2f}" if nose_confident else "headdist=N/A(nose not confident, check bypassed)"
    print(f"[{arm_side}] model={model_label:<14} ({model_conf:.0%})  {nose_note}  "
          f"wristgap={wrist_gap:.2f}  |  {feat_str}")


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def landmark_confident(lm):
    # MediaPipe always returns a position, visibility/presence say if it's real
    return (lm.visibility or 0.0) > VISIBILITY_THRESHOLD and (lm.presence or 0.0) > VISIBILITY_THRESHOLD


def joint_angle(a, b, c):
    """Angle at b in degrees. For the elbow: 180 = straight arm, smaller = bent."""
    ab = (a.x - b.x, a.y - b.y)
    cb = (c.x - b.x, c.y - b.y)
    mag_ab = math.hypot(*ab)
    mag_cb = math.hypot(*cb)
    if mag_ab * mag_cb == 0:
        return 180.0  # degenerate case, treat as straight
    cos_angle = (ab[0] * cb[0] + ab[1] * cb[1]) / (mag_ab * mag_cb)
    cos_angle = max(-1.0, min(1.0, cos_angle))  # float rounding guard
    return math.degrees(math.acos(cos_angle))


class ArmTracker:
    """Tracks one arm with a guard/extended state machine.

    A punch counts on the guard -> extended transition, and the arm has to
    drop back below RETRACT_THRESHOLD before another can count. Distance is
    in shoulder-widths and smoothed with an EMA to cut jitter. The punch type
    comes from the model a moment after the punch is counted.
    """

    def __init__(self, name):
        self.name = name
        self.smoothed_dist = 0.0
        self.prev_time = None
        self.state = "guard"  # or "extended"
        self.count = 0
        self.shape_counts = {"Straight": 0, "Hook": 0, "Uppercut": 0}
        self.last_speed = 0.0  # for the debug overlay
        self.last_elbow_angle = 180.0  # debug overlay only
        self.last_punch_time = 0.0
        self.buffer = deque(maxlen=BUFFER_MAXLEN)  # (shoulder, elbow, wrist, other_shoulder)
        self.last_model_prediction = None
        self.last_model_confidence = 0.0
        self.prev_wrist_pos = None
        self.last_wrist_speed = 0.0  # debug overlay
        self.smoothed_head_dist = 0.0  # wrist-to-nose distance, debug overlay
        self.pending_classify_at = None  # when to run the classifier
        self.forearm_baseline = None  # see forearm_plausible()
        self.last_forearm_ratio = 0.0  # debug overlay

    def update(self, shoulder, elbow, wrist, nose, now, body_scale, other_shoulder, allow_punch=True):
        raw_dist = distance(shoulder, wrist)
        # divide by shoulder width so distance from the camera doesn't matter
        scale = body_scale if body_scale > 0.01 else 1.0
        norm_dist = raw_dist / scale
        raw_elbow_angle = joint_angle(shoulder, elbow, wrist)

        if self.prev_time is None:
            # first frame for this arm, no speed yet
            self.smoothed_dist = norm_dist
            speed = 0.0
            self.last_wrist_speed = 0.0
        else:
            prev_smoothed = self.smoothed_dist
            self.smoothed_dist = (SMOOTHING * norm_dist
                                   + (1 - SMOOTHING) * self.smoothed_dist)
            dt = now - self.prev_time
            speed = (self.smoothed_dist - prev_smoothed) / dt if dt > 0 else 0.0

            # the wrist's own speed, since torso rotation can raise the
            # wrist-to-shoulder distance without the wrist moving
            if self.prev_wrist_pos is not None and dt > 0:
                wrist_disp = math.hypot(wrist.x - self.prev_wrist_pos[0], wrist.y - self.prev_wrist_pos[1])
                self.last_wrist_speed = (wrist_disp / scale) / dt

        # a real punch moves away from the face, a guard hand carried by
        # rotation doesn't. Skipped if the nose isn't confident.
        if nose is not None:
            norm_head_dist = distance(wrist, nose) / scale
            self.smoothed_head_dist = (SMOOTHING * norm_head_dist
                                        + (1 - SMOOTHING) * self.smoothed_head_dist)
            head_check_passed = HEAD_EXTEND_THRESHOLD < self.smoothed_head_dist < MAX_PLAUSIBLE_DIST
        else:
            head_check_passed = True

        self.prev_wrist_pos = (wrist.x, wrist.y)
        self.prev_time = now
        self.last_speed = speed
        self.last_elbow_angle = raw_elbow_angle
        self.buffer.append((shoulder, elbow, wrist, other_shoulder))

        punched = False
        if self.state == "guard":
            if (self.smoothed_dist > EXTEND_THRESHOLD
                    and self.smoothed_dist < MAX_PLAUSIBLE_DIST
                    and speed > PUNCH_SPEED_THRESHOLD
                    and self.last_wrist_speed > WRIST_ABSOLUTE_SPEED_THRESHOLD
                    and head_check_passed
                    and allow_punch
                    and (now - self.last_punch_time) > MIN_TIME_BETWEEN_PUNCHES):
                self.state = "extended"
                self.count += 1
                self.last_punch_time = now
                self.pending_classify_at = now + CLASSIFICATION_DELAY
                punched = True
        else:  # extended, wait for a retract before counting again
            if self.smoothed_dist < RETRACT_THRESHOLD:
                self.state = "guard"

        return punched

    def forearm_plausible(self, elbow, wrist, body_scale):
        """Sanity check: a forearm is a fixed length, so a reading far off this
        arm's baseline is probably a guessed (occluded) wrist. Foreshortening
        can only shrink it, so the 'too long' side is strict and the 'too
        short' side is lenient. Baseline is a running max: a longer reading
        replaces it right away, a shorter one only eases it down slowly."""
        scale = body_scale if body_scale > 0.01 else 1.0
        ratio = distance(elbow, wrist) / scale
        self.last_forearm_ratio = ratio

        if self.forearm_baseline is None:
            # start from the first confident frame
            self.forearm_baseline = ratio
            return True

        too_long = ratio > self.forearm_baseline * (1 + FOREARM_TOO_LONG_TOLERANCE)
        too_short = ratio < self.forearm_baseline * (1 - FOREARM_TOO_SHORT_TOLERANCE)
        plausible = not (too_long or too_short)
        if plausible:
            if ratio > self.forearm_baseline:
                self.forearm_baseline = ratio
            else:
                self.forearm_baseline = (FOREARM_BASELINE_SMOOTHING * ratio
                                          + (1 - FOREARM_BASELINE_SMOOTHING) * self.forearm_baseline)
        return plausible

    def mark_lost(self):
        # reset timing so a reappearing arm doesn't fake a huge speed across the gap
        self.prev_time = None
        self.prev_wrist_pos = None


def draw_arm(frame, shoulder, elbow, wrist, w, h, color):
    # shoulder-elbow-wrist as a simple stick line
    pts = [shoulder, elbow, wrist]
    px = [(int(p.x * w), int(p.y * h)) for p in pts]
    cv2.line(frame, px[0], px[1], color, 3)
    cv2.line(frame, px[1], px[2], color, 3)
    for p in px:
        cv2.circle(frame, p, 6, color, -1)


def draw_panel(frame, pt1, pt2, color=COLOR_PANEL_BG, alpha=HUD_ALPHA):
    # translucent rectangle so the video still shows through
    x1, y1 = pt1
    x2, y2 = pt2
    roi = frame[y1:y2, x1:x2]
    tint = roi.copy()
    tint[:] = color
    cv2.addWeighted(tint, alpha, roi, 1 - alpha, 0, dst=roi)


def draw_text(frame, text, org, scale, color, thickness=2, center_x=None):
    # center_x overrides the x position and centers the text on that column
    x, y = org
    if center_x is not None:
        (text_w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x = center_x - text_w // 2
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def right_align_x(text, scale, thickness, right_edge):
    # x that makes the text end at right_edge
    (text_w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return right_edge - text_w


def draw_flash_banner(frame, center_x, top_y, lines):
    # one panel sized to its widest line, lines is [(text, scale, color, thickness)]
    sizes = [cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
             for text, scale, _, thickness in lines]
    pad, line_gap = 20, 12
    panel_w = max(size[0] for size in sizes) + pad * 2
    panel_h = sum(size[1] for size in sizes) + line_gap * (len(lines) + 1)
    x1, x2 = center_x - panel_w // 2, center_x + panel_w // 2
    y1, y2 = top_y, top_y + panel_h
    fh, fw = frame.shape[:2]
    draw_panel(frame, (max(x1, 0), max(y1, 0)), (min(x2, fw), min(y2, fh)))
    y = y1 + line_gap
    for (text, scale, color, thickness), (_, text_h) in zip(lines, sizes):
        y += text_h
        draw_text(frame, text, (0, y), scale, color, thickness, center_x=center_x)
        y += line_gap


def flash_lines(arm, color):
    # show the label only once classification has run for this punch,
    # otherwise the previous punch's label flashes. "PUNCH!" until then.
    if arm.pending_classify_at is None and arm.last_model_prediction is not None:
        return [(arm.last_model_prediction, 1.4, color, 3),
                (f"{arm.last_model_confidence:.0%} confidence", 0.65, COLOR_ACCENT, 2)]
    return [("PUNCH!", 1.4, color, 3)]


def shape_breakdown(shape_counts):
    # per-arm HUD line like "S:9  H:3  U:1"
    return f"S:{shape_counts['Straight']}  H:{shape_counts['Hook']}  U:{shape_counts['Uppercut']}"


def forearm_debug_str(arm):
    # "ratio/baseline" for the debug overlay
    baseline = f"{arm.forearm_baseline:.2f}" if arm.forearm_baseline is not None else "?"
    return f"{arm.last_forearm_ratio:.2f}/{baseline}"


def main():
    ensure_model()
    classifier = load_classifier()

    base_options = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check your camera index/permissions.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: requested {CAMERA_WIDTH}x{CAMERA_HEIGHT}, got {actual_w}x{actual_h}"
          f"{' (driver ignored the request - try a different resolution above, or check camera capabilities)' if (actual_w, actual_h) != (CAMERA_WIDTH, CAMERA_HEIGHT) else ''}")

    cv2.namedWindow("Punch Detector", cv2.WINDOW_NORMAL)  # resizable window

    left_arm = ArmTracker("Left")
    right_arm = ArmTracker("Right")
    flash_timer = {"left": 0, "right": 0}
    start_time = time.time()
    show_debug = False
    body_scale = 0.15  # placeholder until we get a real shoulder-width reading
    body_scale_ready = False

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)  # mirror view
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            now = time.time()
            h, w, _ = frame.shape

            person_detected = bool(result.pose_landmarks)

            if person_detected:
                lm = result.pose_landmarks[0]

                r_shoulder, r_elbow, r_wrist = lm[RIGHT_SHOULDER], lm[RIGHT_ELBOW], lm[RIGHT_WRIST]
                l_shoulder, l_elbow, l_wrist = lm[LEFT_SHOULDER], lm[LEFT_ELBOW], lm[LEFT_WRIST]
                nose_raw = lm[NOSE]
                nose_confident = landmark_confident(nose_raw)
                nose = nose_raw if nose_confident else None

                # nose dot: green = head check active, red = bypassed
                nose_px = (int(nose_raw.x * w), int(nose_raw.y * h))
                nose_color = (0, 255, 0) if nose_confident else (0, 0, 255)
                cv2.circle(frame, nose_px, 8, nose_color, -1)

                # shoulder width is the scale for everything else, so smooth it
                # (the first real reading snaps in directly)
                if landmark_confident(l_shoulder) and landmark_confident(r_shoulder):
                    raw_scale = distance(l_shoulder, r_shoulder)
                    if raw_scale > 0.01:
                        if body_scale_ready:
                            body_scale = SMOOTHING * raw_scale + (1 - SMOOTHING) * body_scale
                        else:
                            body_scale = raw_scale
                            body_scale_ready = True

                # confidence check goes first so low-confidence frames never
                # touch the forearm baseline
                right_visible = (all(landmark_confident(p) for p in (r_shoulder, r_elbow, r_wrist))
                                  and right_arm.forearm_plausible(r_elbow, r_wrist, body_scale))
                left_visible = (all(landmark_confident(p) for p in (l_shoulder, l_elbow, l_wrist))
                                 and left_arm.forearm_plausible(l_elbow, l_wrist, body_scale))

                # draw whatever is visible, overlap only affects counting
                if right_visible:
                    draw_arm(frame, r_shoulder, r_elbow, r_wrist, w, h, COLOR_RIGHT)
                if left_visible:
                    draw_arm(frame, l_shoulder, l_elbow, l_wrist, w, h, COLOR_LEFT)

                # when one arm covers the other, MediaPipe guesses the hidden
                # wrist near the visible one. If the wrists are too close, only
                # the more confident one can count a punch.
                right_can_count = right_visible
                left_can_count = left_visible
                wrist_gap = distance(l_wrist, r_wrist) / body_scale if body_scale > 0.01 else distance(l_wrist, r_wrist)
                if right_visible and left_visible and wrist_gap < WRIST_OVERLAP_THRESHOLD:
                    r_conf = (r_wrist.visibility or 0.0) + (r_wrist.presence or 0.0)
                    l_conf = (l_wrist.visibility or 0.0) + (l_wrist.presence or 0.0)
                    if r_conf >= l_conf:
                        left_can_count = False
                    else:
                        right_can_count = False

                # overlap only blocks counting (allow_punch), update() still
                # runs so smoothing and the buffer stay continuous.
                # mark_lost() is only for when MediaPipe itself loses the arm.
                if right_visible:
                    if right_arm.update(r_shoulder, r_elbow, r_wrist, nose, now, body_scale, l_shoulder,
                                         allow_punch=right_can_count):
                        flash_timer["right"] = now
                else:
                    right_arm.mark_lost()
                maybe_classify(right_arm, "right", classifier, now, nose_confident, wrist_gap)

                if left_visible:
                    if left_arm.update(l_shoulder, l_elbow, l_wrist, nose, now, body_scale, r_shoulder,
                                        allow_punch=left_can_count):
                        flash_timer["left"] = now
                else:
                    left_arm.mark_lost()
                maybe_classify(left_arm, "left", classifier, now, nose_confident, wrist_gap)
            else:
                right_arm.mark_lost()
                left_arm.mark_lost()

            # ---- HUD overlay ----
            bar_h = max(90, int(h * 0.13))
            if classifier is None:
                bar_h += 26  # room for the "model: not loaded" line
            draw_panel(frame, (0, 0), (w, bar_h))

            draw_text(frame, "LEFT", (24, 34), 0.6, COLOR_MUTED, 1)
            draw_text(frame, str(left_arm.count), (24, bar_h - 16), 1.3, COLOR_LEFT, 2)
            draw_text(frame, shape_breakdown(left_arm.shape_counts), (90, bar_h - 18), 0.6, COLOR_TEXT, 1)

            right_edge = w - 24
            draw_text(frame, "RIGHT", (right_align_x("RIGHT", 0.6, 1, right_edge), 34), 0.6, COLOR_MUTED, 1)
            right_count_str = str(right_arm.count)
            count_x = right_align_x(right_count_str, 1.3, 2, right_edge)
            draw_text(frame, right_count_str, (count_x, bar_h - 16), 1.3, COLOR_RIGHT, 2)
            right_breakdown = shape_breakdown(right_arm.shape_counts)
            draw_text(frame, right_breakdown, (right_align_x(right_breakdown, 0.6, 1, count_x - 14), bar_h - 18),
                      0.6, COLOR_TEXT, 1)

            total = left_arm.count + right_arm.count
            draw_text(frame, "TOTAL", (0, 30), 0.6, COLOR_MUTED, 1, center_x=w // 2)
            draw_text(frame, str(total), (0, bar_h - 14), 1.4, COLOR_ACCENT, 2, center_x=w // 2)
            if classifier is None:
                draw_text(frame, "model: not loaded", (0, bar_h + 20), 0.5, COLOR_WARN, 1, center_x=w // 2)

            if not person_detected:
                draw_text(frame, "No person detected", (0, int(h * 0.5)), 0.9, COLOR_WARN, 2, center_x=w // 2)

            if now - flash_timer["left"] < 0.6:
                draw_flash_banner(frame, int(w * 0.25), int(h * 0.42), flash_lines(left_arm, COLOR_LEFT))
            if now - flash_timer["right"] < 0.6:
                draw_flash_banner(frame, int(w * 0.75), int(h * 0.42), flash_lines(right_arm, COLOR_RIGHT))

            draw_panel(frame, (0, h - 34), (w, h))
            draw_text(frame, "q: quit    d: toggle debug numbers", (0, h - 12), 0.55, COLOR_MUTED, 1, center_x=w // 2)

            if show_debug:
                debug_h = 78 if person_detected else 52
                draw_panel(frame, (0, h - 34 - debug_h), (w, h - 34))
                y0 = h - 34 - debug_h + 20
                draw_text(frame,
                          f"L  state:{left_arm.state:<9} dist:{left_arm.smoothed_dist:.2f}  speed:{left_arm.last_speed:+.2f}  "
                          f"elbow:{left_arm.last_elbow_angle:.0f}deg  forearm:{forearm_debug_str(left_arm)}  "
                          f"wristspd:{left_arm.last_wrist_speed:.2f}  headdist:{left_arm.smoothed_head_dist:.2f}",
                          (20, y0), 0.5, COLOR_LEFT, 1)
                draw_text(frame,
                          f"R  state:{right_arm.state:<9} dist:{right_arm.smoothed_dist:.2f}  speed:{right_arm.last_speed:+.2f}  "
                          f"elbow:{right_arm.last_elbow_angle:.0f}deg  forearm:{forearm_debug_str(right_arm)}  "
                          f"wristspd:{right_arm.last_wrist_speed:.2f}  headdist:{right_arm.smoothed_head_dist:.2f}",
                          (20, y0 + 25), 0.5, COLOR_RIGHT, 1)
                if person_detected:
                    draw_text(frame, f"wrist gap: {wrist_gap:.2f} shoulder-widths (overlap below {WRIST_OVERLAP_THRESHOLD})",
                              (20, y0 + 50), 0.5, COLOR_TEXT, 1)

            cv2.imshow("Punch Detector", frame)
            key = cv2.waitKey(5) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                show_debug = not show_debug

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
