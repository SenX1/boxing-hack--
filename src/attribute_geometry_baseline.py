from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gpu_common import ensure_dir, read_csv


def scores_to_long(df: pd.DataFrame) -> pd.DataFrame:
    if "fighter" in df.columns and "score_event" in df.columns:
        return df.copy()
    if "red_score" not in df.columns or "blue_score" not in df.columns:
        raise ValueError("Input must contain either fighter+score_event or red_score+blue_score.")
    shared = [c for c in df.columns if c not in {"red_score", "blue_score"}]
    red = df[shared].copy()
    red["fighter"] = "red"
    red["score_event"] = df["red_score"]
    blue = df[shared].copy()
    blue["fighter"] = "blue"
    blue["score_event"] = df["blue_score"]
    return pd.concat([red, blue], ignore_index=True)


def classify_row(row: pd.Series, feat: pd.Series) -> dict[str, str | float]:
    fighter = row["fighter"]
    left_speed = float(feat.get(f"{fighter}_left_wrist_speed", 0.0))
    right_speed = float(feat.get(f"{fighter}_right_wrist_speed", 0.0))
    left_dist = float(feat.get(f"{fighter}_left_min_target_dist", 1.0))
    right_dist = float(feat.get(f"{fighter}_right_min_target_dist", 1.0))

    left_score = left_speed * 2.0 + max(0.0, 0.20 - left_dist)
    right_score = right_speed * 2.0 + max(0.0, 0.20 - right_dist)
    hand = "left" if left_score >= right_score else "right"

    head_dist = float(feat.get(f"{fighter}_{hand}_wrist_to_opp_head", 1.0))
    body_dist = float(feat.get(f"{fighter}_{hand}_wrist_to_opp_body", 1.0))
    target = "head" if head_dist <= body_dist else "body"
    min_dist = min(head_dist, body_dist)

    dx = float(feat.get(f"{fighter}_{hand}_wrist_dx", 0.0))
    dy = float(feat.get(f"{fighter}_{hand}_wrist_dy", 0.0))
    speed = float(feat.get(f"{fighter}_{hand}_wrist_speed", 0.0))
    abs_dx = abs(dx)
    abs_dy = abs(dy)
    if dy < -0.006 and abs_dy > abs_dx * 0.75:
        punch_type = "uppercut"
    elif abs_dx > abs_dy * 1.35:
        punch_type = "hook"
    elif hand == "left":
        punch_type = "jab"
    else:
        punch_type = "cross"

    if min_dist < 0.055:
        effectiveness = "landed"
    elif min_dist < 0.095:
        effectiveness = "blocked"
    else:
        effectiveness = "miss"

    return {
        "hand": hand,
        "target": target,
        "punch_type": punch_type,
        "effectiveness": effectiveness,
        "geom_min_target_dist": min_dist,
        "geom_hand_speed": speed,
    }


def enrich_candidates(candidates: pd.DataFrame, features_dir: Path, threshold: float | None) -> pd.DataFrame:
    long = scores_to_long(candidates)
    if threshold is not None:
        long = long[long["score_event"] >= threshold].copy()
    if long.empty:
        return long

    rows = []
    for video_key, group in long.groupby("video_key", sort=False):
        feature_path = features_dir / f"{video_key}.csv"
        if not feature_path.exists():
            raise FileNotFoundError(f"Missing feature file for {video_key}: {feature_path}")
        features = read_csv(feature_path).set_index("frame")
        for _, row in group.iterrows():
            frame = int(row["frame"])
            if frame not in features.index:
                nearest = int(np.clip(frame, features.index.min(), features.index.max()))
                feat = features.loc[nearest]
            else:
                feat = features.loc[frame]
            if isinstance(feat, pd.DataFrame):
                feat = feat.iloc[0]
            attrs = classify_row(row, feat)
            rec = row.to_dict()
            rec.update(attrs)
            rows.append(rec)
    return pd.DataFrame(rows).sort_values(["video_id", "frame", "fighter"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Add hand/target/punch/effectiveness attributes using keypoint geometry.")
    parser.add_argument("--event-scores", default="data_outputs/predictions/test_event_scores.csv")
    parser.add_argument("--features-dir", default="data_outputs/features_test")
    parser.add_argument("--out", default="data_outputs/predictions/test_candidates_with_attrs.csv")
    parser.add_argument("--threshold", type=float, default=None, help="Optional prefilter before writing candidates.")
    args = parser.parse_args()

    candidates = read_csv(args.event_scores)
    enriched = enrich_candidates(candidates, Path(args.features_dir), args.threshold)
    out = Path(args.out)
    ensure_dir(out.parent)
    enriched.to_csv(out, index=False)
    print(f"wrote: {out} rows={len(enriched)}")
    if len(enriched):
        print(enriched[["video_id", "frame", "fighter", "score_event", "punch_type", "hand", "target", "effectiveness"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
