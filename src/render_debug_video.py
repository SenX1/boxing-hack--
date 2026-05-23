from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gpu_common import COCO_KPTS, ensure_dir, read_csv, resolve_video_path


SKELETON = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

COLORS = {
    "red": (0, 0, 255),
    "blue": (255, 60, 0),
    "referee": (220, 220, 220),
    "spectator": (80, 80, 80),
    "unknown": (0, 255, 255),
}


def draw_detection(frame, row: pd.Series) -> None:
    import cv2

    fighter = str(row.get("fighter", ""))
    role = str(row.get("role", "unknown"))
    color = COLORS.get(fighter, COLORS.get(role, COLORS["unknown"]))
    x1, y1, x2, y2 = map(int, [row["x1"], row["y1"], row["x2"], row["y2"]])
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = fighter.upper() if fighter else role
    label = f"{label} id:{int(row['track_id'])}"
    cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + 160, y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    for a, b in SKELETON:
        ax, ay, ac = row.get(f"kpt_{a}_x", 0), row.get(f"kpt_{a}_y", 0), row.get(f"kpt_{a}_conf", 0)
        bx, by, bc = row.get(f"kpt_{b}_x", 0), row.get(f"kpt_{b}_y", 0), row.get(f"kpt_{b}_conf", 0)
        if ac > 0.35 and bc > 0.35:
            cv2.line(frame, (int(ax), int(ay)), (int(bx), int(by)), color, 2)
    for idx in COCO_KPTS.values():
        x, y, conf = row.get(f"kpt_{idx}_x", 0), row.get(f"kpt_{idx}_y", 0), row.get(f"kpt_{idx}_conf", 0)
        if conf > 0.35:
            cv2.circle(frame, (int(x), int(y)), 3, color, -1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a short debug video with assigned roles.")
    parser.add_argument("--roles-csv", required=True)
    parser.add_argument("--videos-csv", default="../train/videos.csv")
    parser.add_argument("--video-root", default="..")
    parser.add_argument("--out-dir", default="data_outputs/debug/videos")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=900)
    parser.add_argument("--scale", type=float, default=0.5)
    args = parser.parse_args()

    import cv2

    roles = read_csv(args.roles_csv)
    videos = read_csv(args.videos_csv)
    video_key = roles["video_key"].iloc[0]
    meta = videos[videos["video_key"] == video_key].iloc[0]
    video_path = resolve_video_path(args.video_root, meta["video_path"])
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * args.scale)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * args.scale)
    out_dir = ensure_dir(args.out_dir)
    out_path = out_dir / f"{video_key}_debug.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    by_frame = {int(k): v for k, v in roles.groupby("frame")}
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    frame_idx = args.start_frame
    written = 0
    while written < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx in by_frame:
            for _, row in by_frame[frame_idx].iterrows():
                draw_detection(frame, row)
        if args.scale != 1.0:
            frame = cv2.resize(frame, (width, height))
        writer.write(frame)
        frame_idx += 1
        written += 1

    cap.release()
    writer.release()
    print(f"wrote: {out_path} frames={written}")


if __name__ == "__main__":
    main()
