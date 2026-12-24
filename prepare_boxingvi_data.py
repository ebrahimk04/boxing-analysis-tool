"""
Builds boxingvi_features.csv from the BoxingVI annotations + skeleton data.
One row per punch clip: summary features (elbow angle, wrist travel, path
curvature) plus its label.

Data: download BoxingVI (link in https://github.com/Bikudebug/BoxingVI),
unzip it, and point DATASET_ROOT at the folder.

Setup:
    pip install pandas openpyxl numpy
"""

import pandas as pd
import numpy as np
import math
import glob
import os
import re

DATASET_ROOT = "Dataset"  # point this at the unzipped dataset
ANNOTATION_DIR = os.path.join(DATASET_ROOT, "Annotation_files")
SKELETON_DIR = os.path.join(DATASET_ROOT, "Skeleton_data")

# COCO keypoint indices (AlphaPose) - not the same numbering as MediaPipe
COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER = 5, 6
COCO_LEFT_ELBOW, COCO_RIGHT_ELBOW = 7, 8
COCO_LEFT_WRIST, COCO_RIGHT_WRIST = 9, 10

# column names differ between spreadsheets, so match on aliases
START_ALIASES = {"startframe", "start"}
END_ALIASES = {"endingframe", "endframe", "end"}
CLASS_ALIASES = {"class", "punchclass"}

# labels differ too ("Lead hook" vs "Lead Hook"), so map to 6 clean classes
CANONICAL_PUNCH_CLASSES = {
    "jab": "Jab",
    "cross": "Cross",
    "lead hook": "Lead Hook",
    "rear hook": "Rear Hook",
    "lead uppercut": "Lead Uppercut",
    "rear uppercut": "Rear Uppercut",
}


def _normalize_punch_class(raw):
    key = re.sub(r"\s+", " ", str(raw).strip().lower())
    return CANONICAL_PUNCH_CLASSES.get(key, str(raw).strip())


def _normalize(name):
    return re.sub(r"[\s_]+", "", str(name).strip().lower())


def _find_column(columns, aliases):
    for col in columns:
        if _normalize(col) in aliases:
            return col
    return None


def _load_one_annotation_file(path):
    """Pull (start_frame, end_frame, punch_class) out of one spreadsheet.
    Returns (dataframe or None, note about any fallback used)."""
    df = pd.read_excel(path)
    start_col = _find_column(df.columns, START_ALIASES)
    end_col = _find_column(df.columns, END_ALIASES)
    class_col = _find_column(df.columns, CLASS_ALIASES)

    if start_col is None or end_col is None or class_col is None:
        # some files have a title row above the real header
        retry = pd.read_excel(path, header=1)
        s2 = _find_column(retry.columns, START_ALIASES)
        e2 = _find_column(retry.columns, END_ALIASES)
        c2 = _find_column(retry.columns, CLASS_ALIASES)
        if s2 is not None and e2 is not None and c2 is not None:
            df, start_col, end_col, class_col = retry, s2, e2, c2

    if start_col is None or end_col is None or class_col is None:
        # no header at all (V2/V3/V5), so go by position: start, end, class
        headerless = pd.read_excel(path, header=None)
        if headerless.shape[1] >= 3:
            candidate = headerless.iloc[:, [0, 1, 2]].copy()
            candidate.columns = ["start_frame", "end_frame", "punch_class"]
            looks_numeric = pd.to_numeric(candidate["start_frame"], errors="coerce").notna().mean() > 0.8
            if looks_numeric:
                candidate = candidate.dropna(subset=["start_frame", "end_frame", "punch_class"])
                candidate["source_file"] = os.path.basename(path)
                candidate["clip_index"] = range(len(candidate))
                return candidate, " (headerless, recovered positionally - worth spot-checking)"
        print(f"  SKIPPED {os.path.basename(path)} - couldn't identify "
              f"start/end/class columns. Columns seen: {list(df.columns)}")
        return None, ""

    clean = df[[start_col, end_col, class_col]].copy()
    clean.columns = ["start_frame", "end_frame", "punch_class"]
    clean = clean.dropna(subset=["start_frame", "end_frame", "punch_class"])
    clean["source_file"] = os.path.basename(path)
    clean["clip_index"] = range(len(clean))  # row position = index into the .npy array
    return clean, ""


def load_annotations():
    """Read every annotation spreadsheet and combine them into one table."""
    paths = glob.glob(os.path.join(ANNOTATION_DIR, "*.xlsx"))
    if not paths:
        raise FileNotFoundError(
            f"No .xlsx files found in {ANNOTATION_DIR} - check DATASET_ROOT "
            f"points at your unzipped dataset folder"
        )
    tables = []
    for path in paths:
        cleaned, note = _load_one_annotation_file(path)
        if cleaned is not None:
            print(f"  {os.path.basename(path)}: {len(cleaned)} clips{note}")
            tables.append(cleaned)
    if not tables:
        raise ValueError("No annotation files could be parsed - see SKIPPED messages above")

    combined = pd.concat(tables, ignore_index=True)
    combined["punch_class"] = combined["punch_class"].apply(_normalize_punch_class)

    unmapped = set(combined["punch_class"]) - set(CANONICAL_PUNCH_CLASSES.values())
    if unmapped:
        print(f"\nNote: found punch_class values outside the 6 expected "
              f"categories: {unmapped} - kept as-is, worth checking for more typos")

    return combined


ARM_JOINTS = (COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER,
              COCO_LEFT_ELBOW, COCO_RIGHT_ELBOW,
              COCO_LEFT_WRIST, COCO_RIGHT_WRIST)


def _frame_is_usable(frame):
    # padded frames are all zeros, and a dropped joint also shows up as (0, 0)
    return not any(np.allclose(frame[j], 0.0) for j in ARM_JOINTS)


def load_skeleton(source_file, clip_index):
    """Real (non-padded) frames for one clip, each a (17, 2) array of keypoints.
    V1.xlsx -> V1.npy, and clip_index is the row position in that file."""
    npy_path = os.path.join(SKELETON_DIR, os.path.splitext(source_file)[0] + ".npy")
    all_clips = np.load(npy_path)
    frames = all_clips[clip_index]  # shape (25, 17, 2)

    # clips under 25 frames are zero-padded at the end, so drop those
    return [f for f in frames if _frame_is_usable(f)]


def joint_angle(a, b, c):
    """Angle at b in degrees (180 = straight). Same math as punch_detector.py."""
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    mag_ab = math.hypot(*ab)
    mag_cb = math.hypot(*cb)
    if mag_ab * mag_cb == 0:
        return 180.0
    cos_angle = (ab[0] * cb[0] + ab[1] * cb[1]) / (mag_ab * mag_cb)
    cos_angle = max(-1.0, min(1.0, cos_angle))
    return math.degrees(math.acos(cos_angle))


def robust_min_max(values, trim=1):
    """Min/max after dropping the single most extreme value on each end.
    One glitchy tracking frame shouldn't set the elbow angle (saw 4.7 deg
    during real hooks, which isn't humanly possible)."""
    if len(values) <= 2 * trim:
        return min(values), max(values)
    sorted_vals = sorted(values)
    return sorted_vals[trim], sorted_vals[-(trim + 1)]


def path_deviation(path):
    """Average distance of the wrist path from the straight line between its
    start and end. Small for jabs/crosses, bigger for hooks. Uses the average
    instead of the max since one noisy frame blows up the max."""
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


def extract_features(frames, arm="right"):
    """Summary numbers for one punch, same ones punch_detector.py computes
    live. Everything is scaled by shoulder width so video zoom doesn't matter."""
    if arm == "right":
        s_i, e_i, w_i = COCO_RIGHT_SHOULDER, COCO_RIGHT_ELBOW, COCO_RIGHT_WRIST
    else:
        s_i, e_i, w_i = COCO_LEFT_SHOULDER, COCO_LEFT_ELBOW, COCO_LEFT_WRIST

    angles, wrist_path, shoulder_widths = [], [], []
    for frame in frames:
        shoulder, elbow, wrist = frame[s_i], frame[e_i], frame[w_i]
        l_sh, r_sh = frame[COCO_LEFT_SHOULDER], frame[COCO_RIGHT_SHOULDER]
        angles.append(joint_angle(shoulder, elbow, wrist))
        wrist_path.append((wrist[0], wrist[1]))
        shoulder_widths.append(math.hypot(l_sh[0] - r_sh[0], l_sh[1] - r_sh[1]))

    avg_shoulder_width = (sum(shoulder_widths) / len(shoulder_widths)) if shoulder_widths else 1.0
    if avg_shoulder_width == 0:
        avg_shoulder_width = 1.0  # avoid divide-by-zero on a bad frame

    wrist_xs = [p[0] for p in wrist_path]
    wrist_ys = [p[1] for p in wrist_path]
    min_elbow_angle, max_elbow_angle = robust_min_max(angles)

    return {
        "min_elbow_angle": min_elbow_angle,
        "max_elbow_angle": max_elbow_angle,
        "lateral_travel": (max(wrist_xs) - min(wrist_xs)) / avg_shoulder_width,
        "vertical_travel": (max(wrist_ys) - min(wrist_ys)) / avg_shoulder_width,
        "path_curvature": path_deviation(wrist_path) / avg_shoulder_width,
        "num_frames": len(frames),
    }


def pick_arm_and_extract(frames):
    # stance isn't in the annotations, so use whichever arm moved more
    left = extract_features(frames, arm="left")
    right = extract_features(frames, arm="right")
    left_motion = left["lateral_travel"] + left["vertical_travel"]
    right_motion = right["lateral_travel"] + right["vertical_travel"]
    return left if left_motion > right_motion else right


def build_dataset():
    """Combine annotations + skeleton data into one table, one row per clip."""
    annotations = load_annotations()

    # skip any file whose row count doesn't match its .npy (V6 does this)
    print("\nChecking annotation counts against skeleton array sizes:")
    mismatched_files = set()
    for source_file, group in annotations.groupby("source_file"):
        npy_path = os.path.join(SKELETON_DIR, os.path.splitext(source_file)[0] + ".npy")
        if not os.path.exists(npy_path):
            print(f"  {source_file}: no matching .npy found at {npy_path}")
            mismatched_files.add(source_file)
            continue
        npy_count = np.load(npy_path).shape[0]
        if npy_count == len(group):
            print(f"  {source_file}: {len(group)} annotation rows vs {npy_count} skeleton clips - OK")
        else:
            print(f"  {source_file}: {len(group)} annotation rows vs {npy_count} skeleton clips - "
                  f"MISMATCH, excluding this file (structure doesn't match the others - "
                  f"possibly continuous per-frame data rather than pre-cut clips)")
            mismatched_files.add(source_file)

    rows = []
    skipped = 0
    skipped_mismatch = 0
    for _, row in annotations.iterrows():
        if row["source_file"] in mismatched_files:
            skipped_mismatch += 1
            continue
        try:
            frames = load_skeleton(row["source_file"], int(row["clip_index"]))
            if len(frames) < 2:
                skipped += 1
                continue
            features = pick_arm_and_extract(frames)
            features["punch_class"] = row["punch_class"]
            features["source_file"] = row["source_file"]
            rows.append(features)
        except Exception:
            skipped += 1

    print(f"\nBuilt {len(rows)} feature rows "
          f"({skipped_mismatch} skipped from excluded files, "
          f"{skipped} skipped - too few real frames or a load error)")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    dataset = build_dataset()

    print("\nPunch type counts:")
    print(dataset["punch_class"].value_counts())

    out_path = "boxingvi_features.csv"
    dataset.to_csv(out_path, index=False)
    print(f"\nSaved {len(dataset)} rows to {out_path}")
    print(dataset.head())
