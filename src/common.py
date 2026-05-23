from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FIGHTERS = {"red", "blue"}
PUNCH_TYPES = {"jab", "cross", "hook", "uppercut"}
HANDS = {"left", "right"}
TARGETS = {"head", "body"}
EFFECTIVENESS = {"landed", "blocked", "miss", "hit", "block"}


def as_bool_series(series: pd.Series) -> pd.Series:
    """Normalize mixed bool/string clear columns to boolean values."""
    if series.dtype == bool:
        return series
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.map({"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False})


def read_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "clear" in df.columns:
        parsed = as_bool_series(df["clear"])
        if parsed.isna().any():
            bad = df.loc[parsed.isna(), "clear"].drop_duplicates().tolist()
            raise ValueError(f"Cannot parse clear values in {path}: {bad[:10]}")
        df["clear"] = parsed.astype(bool)
    return df


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def normalize_effectiveness(value: object) -> str:
    text = str(value).strip().lower()
    if text == "hit":
        return "landed"
    if text == "block":
        return "blocked"
    return text


def validate_categories(df: pd.DataFrame, columns: Iterable[str] | None = None) -> dict[str, list[str]]:
    checks = {
        "fighter": FIGHTERS,
        "punch_type": PUNCH_TYPES,
        "hand": HANDS,
        "target": TARGETS,
        "effectiveness": EFFECTIVENESS,
    }
    selected = set(columns) if columns else set(checks)
    errors: dict[str, list[str]] = {}
    for col, allowed in checks.items():
        if col not in selected or col not in df.columns:
            continue
        values = set(df[col].dropna().astype(str).str.strip().str.lower())
        bad = sorted(values - allowed)
        if bad:
            errors[col] = bad
    return errors


def join_video_meta(events: pd.DataFrame, videos: pd.DataFrame) -> pd.DataFrame:
    """Fill video_id/agn_index/video_key/frame_count/video_path where possible."""
    out = events.copy()
    meta_cols = ["video_id", "agn_index", "video_key", "video_path", "frame_count", "dataset_type", "data_root"]
    available = [c for c in meta_cols if c in videos.columns]

    join_key = None
    for key in ("video_id", "video_key", "agn_index"):
        if key in out.columns and key in videos.columns:
            join_key = key
            break
    if join_key is None:
        raise ValueError("Predictions must include one of video_id, video_key, agn_index.")

    meta = videos[available].drop_duplicates(join_key)
    suffix = "__meta"
    out = out.merge(meta, on=join_key, how="left", suffixes=("", suffix))
    for col in available:
        meta_col = f"{col}{suffix}"
        if meta_col in out.columns:
            if col in out.columns:
                out[col] = out[col].where(out[col].notna(), out[meta_col])
                out = out.drop(columns=[meta_col])
            else:
                out = out.rename(columns={meta_col: col})
    return out
