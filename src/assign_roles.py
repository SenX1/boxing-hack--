from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gpu_common import ensure_dir, read_csv, resolve_video_path, save_csv


def hsv_color_ratios(crop: np.ndarray) -> dict[str, float]:
    import cv2

    if crop.size == 0:
        return {"red_ratio": 0.0, "blue_ratio": 0.0, "white_ratio": 0.0}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([12, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 70, 50]), np.array([180, 255, 255]))
    blue = cv2.inRange(hsv, np.array([90, 60, 45]), np.array([135, 255, 255]))
    white = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 70, 255]))
    n = float(crop.shape[0] * crop.shape[1])
    return {
        "red_ratio": float(((red1 > 0) | (red2 > 0)).sum() / n),
        "blue_ratio": float((blue > 0).sum() / n),
        "white_ratio": float((white > 0).sum() / n),
    }


def detection_crop(frame: np.ndarray, row: pd.Series) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = max(0, int(row["x1"]))
    y1 = max(0, int(row["y1"]))
    x2 = min(w, int(row["x2"]))
    y2 = min(h, int(row["y2"]))
    if x2 <= x1 or y2 <= y1:
        return frame[0:0, 0:0]
    box_h = y2 - y1
    # Upper/mid body and gloves carry most red/blue signal; legs and background add noise.
    yy1 = y1 + int(0.05 * box_h)
    yy2 = y1 + int(0.78 * box_h)
    return frame[yy1:yy2, x1:x2]


def collect_color_samples(tracks: pd.DataFrame, video_path: Path, sample_step: int, max_samples_per_track: int) -> pd.DataFrame:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    sample_rows = tracks[tracks["frame"] % sample_step == 0].copy()
    sample_rows = (
        sample_rows.sort_values(["track_id", "frame"])
        .groupby("track_id", group_keys=False)
        .head(max_samples_per_track)
        .sort_values("frame")
    )

    rows = []
    last_frame_idx = None
    frame = None
    for _, det in sample_rows.iterrows():
        frame_idx = int(det["frame"])
        if last_frame_idx != frame_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                frame = None
            last_frame_idx = frame_idx
        ratios = {"red_ratio": 0.0, "blue_ratio": 0.0, "white_ratio": 0.0}
        if frame is not None:
            ratios = hsv_color_ratios(detection_crop(frame, det))
        rows.append({"track_id": int(det["track_id"]), "frame": frame_idx, **ratios})

    cap.release()
    return pd.DataFrame(rows)


def summarize_tracks(tracks: pd.DataFrame, colors: pd.DataFrame) -> pd.DataFrame:
    base = tracks.assign(area=(tracks["x2"] - tracks["x1"]).clip(lower=0) * (tracks["y2"] - tracks["y1"]).clip(lower=0))
    summary = base.groupby("track_id").agg(
        det_count=("frame", "count"),
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        mean_area=("area", "mean"),
        median_conf=("bbox_conf", "median"),
    )
    if len(colors):
        color_summary = colors.groupby("track_id").agg(
            red_ratio=("red_ratio", "mean"),
            blue_ratio=("blue_ratio", "mean"),
            white_ratio=("white_ratio", "mean"),
            color_samples=("frame", "count"),
        )
        summary = summary.join(color_summary)
    else:
        summary[["red_ratio", "blue_ratio", "white_ratio", "color_samples"]] = 0.0
    summary = summary.fillna(0)
    summary["presence_score"] = np.log1p(summary["det_count"]) * np.sqrt(summary["mean_area"].clip(lower=1))
    summary["red_score"] = summary["red_ratio"] * summary["presence_score"]
    summary["blue_score"] = summary["blue_ratio"] * summary["presence_score"]
    summary["color_strength"] = summary[["red_ratio", "blue_ratio"]].max(axis=1)
    return summary.reset_index()


def assign_track_roles(summary: pd.DataFrame, min_track_frames: int, color_margin: float) -> pd.DataFrame:
    eligible = summary[summary["det_count"] >= min_track_frames].copy()
    if eligible.empty:
        summary["role"] = "unknown"
        summary["fighter"] = ""
        return summary

    # Keep the main in-ring tracks. This suppresses spectators while still allowing ID switches.
    main = eligible.sort_values("presence_score", ascending=False).head(8).copy()
    red_track = main.sort_values("red_score", ascending=False).iloc[0]["track_id"] if len(main) else None
    blue_pool = main[main["track_id"] != red_track]
    blue_track = blue_pool.sort_values("blue_score", ascending=False).iloc[0]["track_id"] if len(blue_pool) else None

    roles = {}
    for _, row in summary.iterrows():
        tid = row["track_id"]
        roles[tid] = ("spectator", "")
        if row["det_count"] < min_track_frames:
            continue
        red_adv = row["red_ratio"] - row["blue_ratio"]
        blue_adv = row["blue_ratio"] - row["red_ratio"]
        if tid == red_track or red_adv >= color_margin:
            roles[tid] = ("fighter", "red")
        elif tid == blue_track or blue_adv >= color_margin:
            roles[tid] = ("fighter", "blue")
        elif row["white_ratio"] > row["color_strength"]:
            roles[tid] = ("referee", "")
        elif tid in set(main["track_id"]):
            roles[tid] = ("referee", "")

    out = summary.copy()
    out["role"] = out["track_id"].map(lambda tid: roles.get(tid, ("unknown", ""))[0])
    out["fighter"] = out["track_id"].map(lambda tid: roles.get(tid, ("unknown", ""))[1])
    return out


def process_one(track_csv: Path, videos: pd.DataFrame, video_root: Path, out_dir: Path, summary_dir: Path, args: argparse.Namespace) -> None:
    tracks = read_csv(track_csv)
    if tracks.empty:
        print(f"skip empty: {track_csv}")
        return
    video_key = tracks["video_key"].iloc[0]
    meta = videos[videos["video_key"] == video_key]
    if meta.empty:
        raise ValueError(f"Cannot find video_key in manifest: {video_key}")
    video_path = resolve_video_path(video_root, meta.iloc[0]["video_path"])

    colors = collect_color_samples(tracks, video_path, args.sample_step, args.max_samples_per_track)
    summary = summarize_tracks(tracks, colors)
    summary = assign_track_roles(summary, args.min_track_frames, args.color_margin)

    enriched = tracks.merge(
        summary[["track_id", "role", "fighter", "red_ratio", "blue_ratio", "white_ratio", "presence_score"]],
        on="track_id",
        how="left",
    )
    enriched["role"] = enriched["role"].fillna("unknown")
    enriched["fighter"] = enriched["fighter"].fillna("")

    save_csv(enriched, out_dir / f"{video_key}.csv")
    save_csv(summary.sort_values("presence_score", ascending=False), summary_dir / f"{video_key}_role_summary.csv")
    fighters = summary[summary["role"] == "fighter"][["track_id", "fighter", "det_count", "red_ratio", "blue_ratio"]]
    print(f"wrote roles for {video_key}; fighters={fighters.to_dict('records')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign red/blue/referee roles to YOLO track CSV files.")
    parser.add_argument("--videos-csv", default="../train/videos.csv")
    parser.add_argument("--video-root", default="..")
    parser.add_argument("--tracks-dir", default="data_outputs/tracks")
    parser.add_argument("--out-dir", default="data_outputs/roles")
    parser.add_argument("--summary-dir", default="data_outputs/debug/role_summaries")
    parser.add_argument("--video-keys", default=None, help="Comma-separated video_key filter.")
    parser.add_argument("--sample-step", type=int, default=15)
    parser.add_argument("--max-samples-per-track", type=int, default=120)
    parser.add_argument("--min-track-frames", type=int, default=20)
    parser.add_argument("--color-margin", type=float, default=0.015)
    args = parser.parse_args()

    videos = read_csv(args.videos_csv)
    tracks_dir = Path(args.tracks_dir)
    out_dir = ensure_dir(args.out_dir)
    summary_dir = ensure_dir(args.summary_dir)

    paths = sorted(tracks_dir.glob("*.csv"))
    if args.video_keys:
        selected = {v.strip() for v in args.video_keys.split(",") if v.strip()}
        paths = [p for p in paths if p.stem in selected]
    if not paths:
        raise FileNotFoundError(f"No track CSV files found in {tracks_dir}")

    for path in paths:
        process_one(path, videos, Path(args.video_root), out_dir, summary_dir, args)


if __name__ == "__main__":
    main()
