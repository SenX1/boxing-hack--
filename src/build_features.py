from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gpu_common import COCO_KPTS, ensure_dir, kpt_columns, read_csv, save_csv


def midpoint(df: pd.DataFrame, prefix: str, left_idx: int, right_idx: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    lx = df.get(f"{prefix}kpt_{left_idx}_x", pd.Series(np.nan, index=df.index))
    ly = df.get(f"{prefix}kpt_{left_idx}_y", pd.Series(np.nan, index=df.index))
    lc = df.get(f"{prefix}kpt_{left_idx}_conf", pd.Series(0.0, index=df.index))
    rx = df.get(f"{prefix}kpt_{right_idx}_x", pd.Series(np.nan, index=df.index))
    ry = df.get(f"{prefix}kpt_{right_idx}_y", pd.Series(np.nan, index=df.index))
    rc = df.get(f"{prefix}kpt_{right_idx}_conf", pd.Series(0.0, index=df.index))
    both = lx.notna() & rx.notna()
    x = lx.where(~both, (lx + rx) / 2).where(lx.notna(), rx)
    y = ly.where(~both, (ly + ry) / 2).where(ly.notna(), ry)
    conf = pd.concat([lc, rc], axis=1).max(axis=1)
    return x, y, conf


def best_detection_per_frame(role_df: pd.DataFrame, fighter: str) -> pd.DataFrame:
    fighter_df = role_df[(role_df["role"] == "fighter") & (role_df["fighter"] == fighter)].copy()
    if fighter_df.empty:
        return pd.DataFrame()
    fighter_df["area"] = (fighter_df["x2"] - fighter_df["x1"]).clip(lower=0) * (fighter_df["y2"] - fighter_df["y1"]).clip(lower=0)
    fighter_df["select_score"] = fighter_df["bbox_conf"].fillna(0) * np.sqrt(fighter_df["area"].clip(lower=1))
    idx = fighter_df.groupby("frame")["select_score"].idxmax()
    return fighter_df.loc[idx].sort_values("frame")


def normalize_detection(det: pd.DataFrame, fighter: str, width: int, height: int) -> pd.DataFrame:
    if det.empty:
        return pd.DataFrame(columns=["frame"])
    out = pd.DataFrame({"frame": det["frame"].astype(int)})
    prefix = f"{fighter}_"
    out[f"{prefix}bbox_cx"] = ((det["x1"] + det["x2"]) / 2) / width
    out[f"{prefix}bbox_cy"] = ((det["y1"] + det["y2"]) / 2) / height
    out[f"{prefix}bbox_w"] = (det["x2"] - det["x1"]).clip(lower=0) / width
    out[f"{prefix}bbox_h"] = (det["y2"] - det["y1"]).clip(lower=0) / height
    out[f"{prefix}bbox_conf"] = det["bbox_conf"].fillna(0)
    out[f"{prefix}track_id"] = det["track_id"].astype(float)

    for idx in range(17):
        out[f"{prefix}kpt_{idx}_x"] = det[f"kpt_{idx}_x"] / width
        out[f"{prefix}kpt_{idx}_y"] = det[f"kpt_{idx}_y"] / height
        out[f"{prefix}kpt_{idx}_conf"] = det[f"kpt_{idx}_conf"].fillna(0)
    return out


def interpolate_numeric(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    out = df.copy()
    numeric_cols = [c for c in out.columns if c != "frame" and pd.api.types.is_numeric_dtype(out[c])]
    out[numeric_cols] = out[numeric_cols].interpolate(limit=limit, limit_direction="both")
    return out


def add_motion_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for fighter in ["red", "blue"]:
        for side, idx in [("left", COCO_KPTS["left_wrist"]), ("right", COCO_KPTS["right_wrist"])]:
            x = out[f"{fighter}_kpt_{idx}_x"]
            y = out[f"{fighter}_kpt_{idx}_y"]
            dx = x.diff().fillna(0)
            dy = y.diff().fillna(0)
            speed = np.sqrt(dx * dx + dy * dy)
            out[f"{fighter}_{side}_wrist_dx"] = dx
            out[f"{fighter}_{side}_wrist_dy"] = dy
            out[f"{fighter}_{side}_wrist_speed"] = speed
            out[f"{fighter}_{side}_wrist_accel"] = speed.diff().fillna(0)
    return out


def point_distance(ax: pd.Series, ay: pd.Series, bx: pd.Series, by: pd.Series) -> pd.Series:
    return np.sqrt((ax - bx) ** 2 + (ay - by) ** 2)


def joint_angle(
    ax: pd.Series,
    ay: pd.Series,
    bx: pd.Series,
    by: pd.Series,
    cx: pd.Series,
    cy: pd.Series,
) -> pd.Series:
    bax = ax - bx
    bay = ay - by
    bcx = cx - bx
    bcy = cy - by
    dot = bax * bcx + bay * bcy
    norm_a = np.sqrt(bax * bax + bay * bay)
    norm_c = np.sqrt(bcx * bcx + bcy * bcy)
    cos = dot / (norm_a * norm_c + 1e-6)
    return np.arccos(np.clip(cos, -1.0, 1.0)) / np.pi


def add_body_kinematic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for fighter, opponent in [("red", "blue"), ("blue", "red")]:
        shoulder_x, shoulder_y, _ = midpoint(out, f"{fighter}_", COCO_KPTS["left_shoulder"], COCO_KPTS["right_shoulder"])
        hip_x, hip_y, _ = midpoint(out, f"{fighter}_", COCO_KPTS["left_hip"], COCO_KPTS["right_hip"])
        opp_shoulder_x, opp_shoulder_y, _ = midpoint(out, f"{opponent}_", COCO_KPTS["left_shoulder"], COCO_KPTS["right_shoulder"])
        torso_scale = point_distance(shoulder_x, shoulder_y, hip_x, hip_y).clip(lower=1e-4)
        opp_torso_scale = point_distance(opp_shoulder_x, opp_shoulder_y, *midpoint(out, f"{opponent}_", COCO_KPTS["left_hip"], COCO_KPTS["right_hip"])[:2]).clip(
            lower=1e-4
        )
        out[f"{fighter}_torso_scale"] = torso_scale
        out[f"{fighter}_shoulder_hip_dx"] = shoulder_x - hip_x
        out[f"{fighter}_shoulder_hip_dy"] = shoulder_y - hip_y

        for side, wrist_idx, elbow_idx, shoulder_idx, hip_idx in [
            ("left", COCO_KPTS["left_wrist"], COCO_KPTS["left_elbow"], COCO_KPTS["left_shoulder"], COCO_KPTS["left_hip"]),
            ("right", COCO_KPTS["right_wrist"], COCO_KPTS["right_elbow"], COCO_KPTS["right_shoulder"], COCO_KPTS["right_hip"]),
        ]:
            wx = out[f"{fighter}_kpt_{wrist_idx}_x"]
            wy = out[f"{fighter}_kpt_{wrist_idx}_y"]
            ex = out[f"{fighter}_kpt_{elbow_idx}_x"]
            ey = out[f"{fighter}_kpt_{elbow_idx}_y"]
            sx = out[f"{fighter}_kpt_{shoulder_idx}_x"]
            sy = out[f"{fighter}_kpt_{shoulder_idx}_y"]
            hx = out[f"{fighter}_kpt_{hip_idx}_x"]
            hy = out[f"{fighter}_kpt_{hip_idx}_y"]
            out[f"{fighter}_{side}_elbow_angle"] = joint_angle(sx, sy, ex, ey, wx, wy)
            out[f"{fighter}_{side}_shoulder_angle"] = joint_angle(hx, hy, sx, sy, ex, ey)
            out[f"{fighter}_{side}_wrist_to_own_shoulder"] = point_distance(wx, wy, sx, sy) / torso_scale
            out[f"{fighter}_{side}_wrist_to_own_center"] = point_distance(wx, wy, shoulder_x, shoulder_y) / torso_scale
            out[f"{fighter}_{side}_wrist_y_rel_shoulder"] = (wy - shoulder_y) / torso_scale
            out[f"{fighter}_{side}_wrist_x_rel_center"] = (wx - shoulder_x) / torso_scale

            opp_left_wrist_x = out[f"{opponent}_kpt_{COCO_KPTS['left_wrist']}_x"]
            opp_left_wrist_y = out[f"{opponent}_kpt_{COCO_KPTS['left_wrist']}_y"]
            opp_right_wrist_x = out[f"{opponent}_kpt_{COCO_KPTS['right_wrist']}_x"]
            opp_right_wrist_y = out[f"{opponent}_kpt_{COCO_KPTS['right_wrist']}_y"]
            out[f"{fighter}_{side}_wrist_to_opp_left_guard"] = point_distance(wx, wy, opp_left_wrist_x, opp_left_wrist_y) / opp_torso_scale
            out[f"{fighter}_{side}_wrist_to_opp_right_guard"] = point_distance(wx, wy, opp_right_wrist_x, opp_right_wrist_y) / opp_torso_scale
            out[f"{fighter}_{side}_wrist_to_opp_guard_min"] = np.minimum(
                out[f"{fighter}_{side}_wrist_to_opp_left_guard"], out[f"{fighter}_{side}_wrist_to_opp_right_guard"]
            )
    return out


def add_geometry_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for fighter, opponent in [("red", "blue"), ("blue", "red")]:
        opp_head_x, opp_head_y, _ = midpoint(out, f"{opponent}_", COCO_KPTS["left_shoulder"], COCO_KPTS["right_shoulder"])
        opp_body_x, opp_body_y, _ = midpoint(out, f"{opponent}_", COCO_KPTS["left_hip"], COCO_KPTS["right_hip"])
        # Head proxy: nose if available, otherwise shoulder midpoint lifted up by shoulder-hip distance.
        nose_x = out.get(f"{opponent}_kpt_{COCO_KPTS['nose']}_x", pd.Series(np.nan, index=out.index))
        nose_y = out.get(f"{opponent}_kpt_{COCO_KPTS['nose']}_y", pd.Series(np.nan, index=out.index))
        shoulder_y = opp_head_y
        body_y = opp_body_y
        head_x = nose_x.where(nose_x.notna(), opp_head_x)
        head_y = nose_y.where(nose_y.notna(), shoulder_y - (body_y - shoulder_y).abs() * 0.35)

        for side, idx in [("left", COCO_KPTS["left_wrist"]), ("right", COCO_KPTS["right_wrist"])]:
            wx = out[f"{fighter}_kpt_{idx}_x"]
            wy = out[f"{fighter}_kpt_{idx}_y"]
            head_dist = np.sqrt((wx - head_x) ** 2 + (wy - head_y) ** 2)
            body_dist = np.sqrt((wx - opp_body_x) ** 2 + (wy - opp_body_y) ** 2)
            out[f"{fighter}_{side}_wrist_to_opp_head"] = head_dist
            out[f"{fighter}_{side}_wrist_to_opp_body"] = body_dist
            out[f"{fighter}_{side}_min_target_dist"] = np.minimum(head_dist, body_dist)

        out[f"{fighter}_min_wrist_to_opp_head"] = np.minimum(
            out[f"{fighter}_left_wrist_to_opp_head"], out[f"{fighter}_right_wrist_to_opp_head"]
        )
        out[f"{fighter}_min_wrist_to_opp_body"] = np.minimum(
            out[f"{fighter}_left_wrist_to_opp_body"], out[f"{fighter}_right_wrist_to_opp_body"]
        )
        out[f"{fighter}_min_wrist_to_target"] = np.minimum(
            out[f"{fighter}_min_wrist_to_opp_head"], out[f"{fighter}_min_wrist_to_opp_body"]
        )

    out["fighter_center_distance"] = np.sqrt(
        (out["red_bbox_cx"] - out["blue_bbox_cx"]) ** 2 + (out["red_bbox_cy"] - out["blue_bbox_cy"]) ** 2
    )
    return out


def process_one(role_csv: Path, videos: pd.DataFrame, out_dir: Path, interpolate_limit: int) -> None:
    roles = read_csv(role_csv)
    if roles.empty:
        return
    video_key = roles["video_key"].iloc[0]
    meta = videos[videos["video_key"] == video_key]
    if meta.empty:
        raise ValueError(f"video_key not found in manifest: {video_key}")
    meta_row = meta.iloc[0]
    frame_count = int(meta_row["frame_count"])
    width = int(meta_row["width"])
    height = int(meta_row["height"])

    base = pd.DataFrame({"frame": np.arange(frame_count, dtype=int)})
    for fighter in ["red", "blue"]:
        det = best_detection_per_frame(roles, fighter)
        norm = normalize_detection(det, fighter, width, height)
        base = base.merge(norm, on="frame", how="left")

    base = interpolate_numeric(base, interpolate_limit)
    base.insert(0, "video_key", meta_row["video_key"])
    base.insert(0, "agn_index", int(meta_row["agn_index"]))
    base.insert(0, "video_id", meta_row["video_id"])
    base["dataset_type"] = meta_row.get("dataset_type", "")

    # Fill missing numeric values after interpolation. Track ids stay numeric but are not used as model features.
    numeric_cols = [c for c in base.columns if pd.api.types.is_numeric_dtype(base[c]) and c != "frame"]
    base[numeric_cols] = base[numeric_cols].fillna(0.0)
    base = add_motion_features(base)
    base = add_geometry_features(base)
    base = add_body_kinematic_features(base)
    base = base.replace([np.inf, -np.inf], 0).fillna(0)
    save_csv(base, out_dir / f"{video_key}.csv")
    print(f"wrote features {video_key}: rows={len(base)} cols={len(base.columns)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build per-frame red/blue keypoint features from role-assigned tracks.")
    parser.add_argument("--videos-csv", default="../train/videos.csv")
    parser.add_argument("--roles-dir", default="data_outputs/roles")
    parser.add_argument("--out-dir", default="data_outputs/features")
    parser.add_argument("--video-keys", default=None)
    parser.add_argument("--interpolate-limit", type=int, default=10)
    args = parser.parse_args()

    videos = read_csv(args.videos_csv)
    roles_dir = Path(args.roles_dir)
    out_dir = ensure_dir(args.out_dir)
    paths = sorted(roles_dir.glob("*.csv"))
    if args.video_keys:
        selected = {v.strip() for v in args.video_keys.split(",") if v.strip()}
        paths = [p for p in paths if p.stem in selected]
    if not paths:
        raise FileNotFoundError(f"No role CSV files found in {roles_dir}")
    for path in paths:
        process_one(path, videos, out_dir, args.interpolate_limit)


if __name__ == "__main__":
    main()
