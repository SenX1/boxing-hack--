from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent

COCO_KPTS = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}

META_COLUMNS = {
    "video_id",
    "agn_index",
    "video_key",
    "video_path",
    "source_video",
    "round_number",
    "dataset_type",
    "data_root",
    "fight_index",
    "fight_folder",
    "frame_count",
    "width",
    "height",
    "fps",
    "punch_count",
    "frame",
    "fighter",
    "role",
    "track_id",
}


def read_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "clear" in df.columns:
        parsed = df["clear"].astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
        if parsed.isna().any():
            raise ValueError(f"Cannot parse clear values in {path}")
        df["clear"] = parsed.astype(bool)
    return df


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_video_path(video_root: str | Path, video_path: str) -> Path:
    root = Path(video_root)
    path = root / str(video_path)
    if path.exists():
        return path
    return path


def kpt_columns(prefix: str = "") -> list[str]:
    cols: list[str] = []
    for idx in range(17):
        cols.extend([f"{prefix}kpt_{idx}_x", f"{prefix}kpt_{idx}_y", f"{prefix}kpt_{idx}_conf"])
    return cols


def row_to_keypoints(row: pd.Series, prefix: str = "") -> np.ndarray:
    values = []
    for idx in range(17):
        values.append(
            [
                float(row.get(f"{prefix}kpt_{idx}_x", np.nan)),
                float(row.get(f"{prefix}kpt_{idx}_y", np.nan)),
                float(row.get(f"{prefix}kpt_{idx}_conf", 0.0)),
            ]
        )
    return np.asarray(values, dtype=np.float32)


def keypoints_to_dict(kpts: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    if kpts.shape[0] < 17:
        padded = np.full((17, 3), np.nan, dtype=np.float32)
        padded[: kpts.shape[0], : kpts.shape[1]] = kpts
        kpts = padded
    for idx in range(17):
        out[f"kpt_{idx}_x"] = float(kpts[idx, 0])
        out[f"kpt_{idx}_y"] = float(kpts[idx, 1])
        out[f"kpt_{idx}_conf"] = float(kpts[idx, 2]) if kpts.shape[1] > 2 else 1.0
    return out


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False)


def load_many_csv(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames = [read_csv(path) for path in paths]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        if col in META_COLUMNS:
            continue
        if col.endswith("track_id"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def write_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_manifest_rows(manifest: pd.DataFrame, split: str, video_ids: str | None) -> pd.DataFrame:
    out = manifest.copy()
    if video_ids:
        selected = {v.strip() for v in video_ids.split(",") if v.strip()}
        out = out[out["video_id"].isin(selected) | out["video_key"].isin(selected) | out["agn_index"].astype(str).isin(selected)]
    if split != "all" and "dataset_type" in out.columns:
        if split in {"training", "tournament_1", "tournament_2"}:
            out = out[out["dataset_type"] == split]
    return out.reset_index(drop=True)
