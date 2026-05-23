from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gpu_common import ensure_dir, keypoints_to_dict, read_csv, resolve_video_path, save_csv, select_manifest_rows


def extract_one_video(model, row: pd.Series, video_root: Path, out_dir: Path, args: argparse.Namespace) -> Path:
    video_path = resolve_video_path(video_root, row["video_path"])
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_path = out_dir / f"{row['video_key']}.csv"
    if out_path.exists() and not args.overwrite:
        print(f"skip existing: {out_path}")
        return out_path

    records: list[dict] = []
    stream = model.track(
        source=str(video_path),
        stream=True,
        persist=True,
        tracker=args.tracker,
        classes=[0],
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        half=args.half,
        verbose=False,
    )

    for frame_idx, result in enumerate(stream):
        boxes = result.boxes
        keypoints = result.keypoints
        if boxes is None or keypoints is None or boxes.xyxy is None:
            continue
        xyxy = boxes.xyxy.detach().cpu().numpy()
        conf = boxes.conf.detach().cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy))
        if boxes.id is not None:
            track_ids = boxes.id.detach().cpu().numpy().astype(int)
        else:
            track_ids = np.arange(len(xyxy), dtype=int)
        kpts = keypoints.data.detach().cpu().numpy()

        for det_idx in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[det_idx].tolist()
            rec = {
                "video_id": row["video_id"],
                "agn_index": int(row["agn_index"]),
                "video_key": row["video_key"],
                "video_path": row["video_path"],
                "dataset_type": row.get("dataset_type", ""),
                "frame_count": int(row["frame_count"]),
                "width": int(row["width"]),
                "height": int(row["height"]),
                "frame": frame_idx,
                "track_id": int(track_ids[det_idx]),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "bbox_conf": float(conf[det_idx]),
            }
            rec.update(keypoints_to_dict(kpts[det_idx]))
            records.append(rec)

        if args.max_frames and frame_idx + 1 >= args.max_frames:
            break

    df = pd.DataFrame(records)
    save_csv(df, out_path)
    print(f"wrote {out_path} rows={len(df)}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract YOLO pose tracks for boxing videos.")
    parser.add_argument("--videos-csv", default="../train/videos.csv", help="Manifest CSV. Use ../test/videos.csv for test.")
    parser.add_argument("--video-root", default="..", help="Root directory containing data_root/video_path folders.")
    parser.add_argument("--out-dir", default="data_outputs/tracks")
    parser.add_argument("--model", default="yolo11m-pose.pt", help="YOLO pose checkpoint, e.g. yolo11m-pose.pt or yolo11x-pose.pt.")
    parser.add_argument("--tracker", default="botsort.yaml", help="botsort.yaml or bytetrack.yaml.")
    parser.add_argument("--device", default=0, help="CUDA device index or cpu.")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--half", action="store_true", help="Use FP16 on CUDA.")
    parser.add_argument("--split", default="all", choices=["all", "training", "tournament_1", "tournament_2"])
    parser.add_argument("--video-ids", default=None, help="Comma-separated video_id/video_key/agn_index filter.")
    parser.add_argument("--max-frames", type=int, default=0, help="Debug only.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    manifest = read_csv(args.videos_csv)
    manifest = select_manifest_rows(manifest, args.split, args.video_ids)
    out_dir = ensure_dir(args.out_dir)
    model = YOLO(args.model)

    print(f"videos={len(manifest)} out_dir={out_dir}")
    for _, row in manifest.iterrows():
        extract_one_video(model, row, Path(args.video_root), out_dir, args)


if __name__ == "__main__":
    main()
