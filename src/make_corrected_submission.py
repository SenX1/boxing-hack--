from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import read_csv
from postprocess import apply_nms, make_submission, normalize_candidate_columns, validate_submission, write_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build top-K/NMS submission and optionally correct attributes by confidence thresholds.")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--sample", default="sample_submission.csv")
    parser.add_argument("--test-videos", default="test/videos.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--score-col", default=None)
    parser.add_argument("--prefilter-threshold", type=float, default=0.10)
    parser.add_argument("--nms-frames", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=1594)
    parser.add_argument("--target-body-to-head-conf", type=float, default=None)
    parser.add_argument("--uppercut-to-hook-conf", type=float, default=None)
    parser.add_argument("--blocked-to-landed-conf", type=float, default=None)
    args = parser.parse_args()

    candidates = read_csv(args.candidates)
    sample = read_csv(args.sample)
    test_videos = read_csv(args.test_videos)
    normalized, score_col = normalize_candidate_columns(candidates, test_videos, args.score_col)
    filtered = normalized[normalized[score_col] >= args.prefilter_threshold].copy()
    nms = apply_nms(filtered, score_col, args.nms_frames)
    selected = (
        nms.sort_values(score_col, ascending=False)
        .head(min(args.top_k, len(sample)))
        .sort_values(["video_id", "frame", "fighter"])
        .reset_index(drop=True)
    )

    if args.target_body_to_head_conf is not None and "target_conf" in selected.columns:
        mask = selected["target"].eq("body") & (selected["target_conf"].fillna(1.0) < args.target_body_to_head_conf)
        selected.loc[mask, "target"] = "head"
    if args.uppercut_to_hook_conf is not None and "punch_type_conf" in selected.columns:
        mask = selected["punch_type"].eq("uppercut") & (selected["punch_type_conf"].fillna(1.0) < args.uppercut_to_hook_conf)
        selected.loc[mask, "punch_type"] = "hook"
    if args.blocked_to_landed_conf is not None and "effectiveness_conf" in selected.columns:
        mask = selected["effectiveness"].eq("blocked") & (selected["effectiveness_conf"].fillna(1.0) < args.blocked_to_landed_conf)
        selected.loc[mask, "effectiveness"] = "landed"

    defaults = {"punch_type": "hook", "hand": "left", "target": "head", "effectiveness": "landed"}
    submission = make_submission(selected, sample, test_videos, score_col, defaults)
    warnings = validate_submission(submission, sample, test_videos)
    submission_to_write = submission.copy()
    submission_to_write["clear"] = submission_to_write["clear"].map({True: "true", False: "false"})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    submission_to_write.to_csv(out, index=False)
    selected.to_csv(out.with_name(out.stem + "_selected_candidates.csv"), index=False)
    write_summary(out.with_name(out.stem + "_summary.md"), len(normalized), len(filtered), len(selected), selected, score_col, warnings)

    clear = submission["clear"].astype(bool)
    print(f"wrote={out} clear_true={int(clear.sum())}")
    print(selected[["target", "punch_type", "effectiveness"]].apply(lambda s: s.value_counts()).fillna(0).astype(int).to_string())
    if warnings:
        print("warnings:")
        for warning in warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
