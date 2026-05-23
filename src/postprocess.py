from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from common import (
    FIGHTERS,
    HANDS,
    PUNCH_TYPES,
    TARGETS,
    EFFECTIVENESS,
    join_video_meta,
    normalize_effectiveness,
    read_csv,
    validate_categories,
)


DEFAULT_SCORE_COLUMNS = ["score_event", "event_score", "score", "prob", "confidence", "punch_score"]
WIDE_RED_COLUMNS = ["red_score", "score_red", "prob_red", "red_punch_prob"]
WIDE_BLUE_COLUMNS = ["blue_score", "score_blue", "prob_blue", "blue_punch_prob"]


def find_score_column(df: pd.DataFrame, explicit: str | None = None) -> str:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"Requested score column is absent: {explicit}")
        return explicit
    for col in DEFAULT_SCORE_COLUMNS:
        if col in df.columns:
            return col
    raise ValueError(f"No score column found. Expected one of: {DEFAULT_SCORE_COLUMNS}")


def candidates_to_long(df: pd.DataFrame) -> pd.DataFrame:
    if "fighter" in df.columns:
        return df.copy()

    red_col = next((c for c in WIDE_RED_COLUMNS if c in df.columns), None)
    blue_col = next((c for c in WIDE_BLUE_COLUMNS if c in df.columns), None)
    if red_col is None or blue_col is None:
        raise ValueError("Candidates must contain either fighter+score or red/blue score columns.")

    shared = [c for c in df.columns if c not in {red_col, blue_col}]
    red = df[shared].copy()
    red["fighter"] = "red"
    red["score_event"] = df[red_col]
    blue = df[shared].copy()
    blue["fighter"] = "blue"
    blue["score_event"] = df[blue_col]
    return pd.concat([red, blue], ignore_index=True)


def normalize_candidate_columns(candidates: pd.DataFrame, test_videos: pd.DataFrame, score_col: str | None) -> tuple[pd.DataFrame, str]:
    out = candidates_to_long(candidates)
    score = find_score_column(out, score_col)
    out = join_video_meta(out, test_videos)
    out["fighter"] = out["fighter"].astype(str).str.strip().str.lower()
    out["frame"] = out["frame"].round().astype(int)
    out[score] = pd.to_numeric(out[score], errors="coerce").fillna(0.0)
    if "frame_count" in out.columns:
        out["frame"] = out.apply(lambda r: min(max(int(r["frame"]), 0), int(r["frame_count"]) - 1), axis=1)
    if "effectiveness" in out.columns:
        out["effectiveness"] = out["effectiveness"].map(normalize_effectiveness)
    return out, score


def apply_threshold(candidates: pd.DataFrame, score_col: str, threshold: float) -> pd.DataFrame:
    return candidates[candidates[score_col] >= threshold].copy()


def apply_nms(candidates: pd.DataFrame, score_col: str, nms_frames: int) -> pd.DataFrame:
    if candidates.empty or nms_frames <= 0:
        return candidates.copy()
    selected_rows = []
    for (_, fighter), group in candidates.groupby(["video_id", "fighter"], sort=False):
        group = group.sort_values(score_col, ascending=False)
        kept_frames: list[int] = []
        for idx, row in group.iterrows():
            frame = int(row["frame"])
            if all(abs(frame - kept) > nms_frames for kept in kept_frames):
                selected_rows.append(idx)
                kept_frames.append(frame)
    return candidates.loc[selected_rows].sort_values(["video_id", "frame", "fighter"]).reset_index(drop=True)


def limit_per_video(candidates: pd.DataFrame, score_col: str, max_per_video: int | None) -> pd.DataFrame:
    if max_per_video is None:
        return candidates
    rows = []
    for _, group in candidates.groupby("video_id", sort=False):
        rows.append(group.sort_values(score_col, ascending=False).head(max_per_video))
    if not rows:
        return candidates.iloc[0:0].copy()
    return pd.concat(rows, ignore_index=True).sort_values(["video_id", "frame", "fighter"])


def fill_defaults(row: pd.Series, defaults: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for col, default in defaults.items():
        value = row[col] if col in row.index and pd.notna(row[col]) else default
        if col == "effectiveness":
            value = normalize_effectiveness(value)
        out[col] = value
    return out


def make_submission(
    selected: pd.DataFrame,
    sample: pd.DataFrame,
    test_videos: pd.DataFrame,
    score_col: str,
    defaults: dict[str, Any],
) -> pd.DataFrame:
    submission = sample.copy()
    submission["clear"] = False

    selected = selected.copy()
    selected = selected.sort_values(["video_id", "frame", score_col], ascending=[True, True, False]).reset_index(drop=True)
    if len(selected) > len(submission):
        selected = selected.head(len(submission)).copy()

    for i, (_, pred) in enumerate(selected.iterrows()):
        values = {
            "video_id": pred["video_id"],
            "agn_index": int(pred["agn_index"]),
            "video_key": pred["video_key"],
            "frame": int(pred["frame"]),
            "fighter": str(pred["fighter"]).lower(),
            "clear": True,
        }
        values.update(fill_defaults(pred, defaults))
        for col, value in values.items():
            if col in submission.columns:
                submission.at[i, col] = value

    meta_by_video = test_videos.set_index("video_id")
    for idx, row in submission.iterrows():
        if row["video_id"] in meta_by_video.index:
            max_frame = int(meta_by_video.loc[row["video_id"], "frame_count"]) - 1
            submission.at[idx, "frame"] = min(max(int(row["frame"]), 0), max_frame)

    submission["id"] = sample["id"].to_numpy()
    return submission[sample.columns]


def validate_submission(submission: pd.DataFrame, sample: pd.DataFrame, test_videos: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    if list(submission.columns) != list(sample.columns):
        warnings.append("Submission columns do not match sample columns exactly.")
    if len(submission) != len(sample):
        warnings.append("Submission row count does not match sample row count.")
    category_errors = validate_categories(submission[submission["clear"]])
    if category_errors:
        warnings.append(f"Invalid categories in clear=true rows: {category_errors}")
    allowed_videos = set(test_videos["video_id"])
    bad_videos = sorted(set(submission["video_id"]) - allowed_videos)
    if bad_videos:
        warnings.append(f"Rows with non-test video_id: {bad_videos[:10]}")
    return warnings


def write_summary(
    path: Path,
    raw_count: int,
    threshold_count: int,
    nms_count: int,
    selected: pd.DataFrame,
    score_col: str,
    warnings: list[str],
) -> None:
    by_video = selected.groupby(["video_id", "fighter"]).size().rename("selected").reset_index()
    lines = [
        "# Postprocessing Summary",
        "",
        f"- Raw candidates: {raw_count}",
        f"- After threshold: {threshold_count}",
        f"- After NMS/top-k: {nms_count}",
        f"- Score column: `{score_col}`",
        "",
        "## Selected Rows By Video/Fighter",
        "",
        by_video.to_string(index=False) if len(by_video) else "No selected clear=true predictions.",
        "",
        "## Warnings",
        "",
    ]
    lines.extend([f"- {w}" for w in warnings] if warnings else ["- none"])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Threshold, NMS, and fill sample_submission for Rascar Box.")
    parser.add_argument("--candidates", required=True, help="Candidate predictions CSV.")
    parser.add_argument("--sample", default="sample_submission.csv")
    parser.add_argument("--test-videos", default="test/videos.csv")
    parser.add_argument("--out", default="reports/predictions/submission.csv")
    parser.add_argument("--summary", default="reports/predictions/postprocess_summary.md")
    parser.add_argument("--score-col", default=None)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--nms-frames", type=int, default=8)
    parser.add_argument("--max-per-video", type=int, default=None)
    parser.add_argument("--default-punch-type", default="hook", choices=sorted(PUNCH_TYPES))
    parser.add_argument("--default-hand", default="left", choices=sorted(HANDS))
    parser.add_argument("--default-target", default="head", choices=sorted(TARGETS))
    parser.add_argument("--default-effectiveness", default="landed", choices=sorted(EFFECTIVENESS - {"hit", "block"}))
    args = parser.parse_args()

    candidates = read_csv(args.candidates)
    sample = read_csv(args.sample)
    test_videos = read_csv(args.test_videos)
    normalized, score_col = normalize_candidate_columns(candidates, test_videos, args.score_col)
    raw_count = len(normalized)
    thresholded = apply_threshold(normalized, score_col, args.threshold)
    selected = apply_nms(thresholded, score_col, args.nms_frames)
    selected = limit_per_video(selected, score_col, args.max_per_video)

    defaults = {
        "punch_type": args.default_punch_type,
        "hand": args.default_hand,
        "target": args.default_target,
        "effectiveness": args.default_effectiveness,
    }
    submission = make_submission(selected, sample, test_videos, score_col, defaults)
    warnings = validate_submission(submission, sample, test_videos)
    submission_to_write = submission.copy()
    submission_to_write["clear"] = submission_to_write["clear"].map({True: "true", False: "false"})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    submission_to_write.to_csv(out, index=False)
    selected.to_csv(out.with_name(out.stem + "_selected_candidates.csv"), index=False)

    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_summary(summary_path, raw_count, len(thresholded), len(selected), selected, score_col, warnings)

    print(f"raw={raw_count} thresholded={len(thresholded)} selected={len(selected)}")
    print(f"wrote: {out}")
    print(f"wrote: {summary_path}")
    if warnings:
        print("warnings:")
        for warning in warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
