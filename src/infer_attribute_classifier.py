from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from attribute_geometry_baseline import scores_to_long
from gpu_common import ensure_dir, read_csv
from train_attribute_classifier import build_model, vector_at_offsets


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict punch attributes for event candidates with trained MLP.")
    parser.add_argument("--candidates", default="data_outputs/predictions/test_event_scores.csv")
    parser.add_argument("--features-dir", default="data_outputs/features_test")
    parser.add_argument("--checkpoint", default="data_outputs/models/attr_mlp.pt")
    parser.add_argument("--out", default="data_outputs/predictions/test_candidates_attr_mlp.csv")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    labels = ckpt["labels"]
    feature_cols = ckpt["feature_cols"]
    offsets = ckpt["offsets"]
    mean = ckpt["mean"]
    std = ckpt["std"]
    model = build_model(ckpt["input_dim"], ckpt["hidden"], ckpt["dropout"])
    model.load_state_dict(ckpt["model_state"])
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    model.to(device)
    model.eval()

    candidates = scores_to_long(read_csv(args.candidates))
    if args.threshold is not None:
        candidates = candidates[candidates["score_event"] >= args.threshold].copy()
    if candidates.empty:
        out = Path(args.out)
        ensure_dir(out.parent)
        candidates.to_csv(out, index=False)
        print(f"wrote empty: {out}")
        return

    feature_cache: dict[str, pd.DataFrame] = {}
    vectors = []
    valid_rows = []
    for _, row in candidates.iterrows():
        video_key = row["video_key"]
        if video_key not in feature_cache:
            path = Path(args.features_dir) / f"{video_key}.csv"
            if not path.exists():
                raise FileNotFoundError(f"Missing feature file: {path}")
            feature_cache[video_key] = read_csv(path)
        df = feature_cache[video_key]
        vectors.append(vector_at_offsets(df, int(row["frame"]), feature_cols, offsets))
        valid_rows.append(row)

    x = np.stack(vectors).astype("float32")
    x = ((x - mean) / std).astype("float32")
    rows = [r.to_dict() for r in valid_rows]

    outputs: dict[str, list[str]] = {name: [] for name in labels}
    confs: dict[str, list[float]] = {name: [] for name in labels}
    with torch.no_grad():
        for start in range(0, len(x), args.batch_size):
            batch = torch.from_numpy(x[start : start + args.batch_size]).float().to(device)
            logits = model(batch)
            for name, values in labels.items():
                prob = torch.softmax(logits[name], dim=1).detach().cpu().numpy()
                pred = prob.argmax(axis=1)
                outputs[name].extend([values[i] for i in pred])
                confs[name].extend(prob.max(axis=1).tolist())

    out_df = pd.DataFrame(rows)
    for name in labels:
        out_df[name] = outputs[name]
        out_df[f"{name}_conf"] = confs[name]

    out = Path(args.out)
    ensure_dir(out.parent)
    out_df.to_csv(out, index=False)
    print(f"wrote: {out} rows={len(out_df)}")


if __name__ == "__main__":
    main()
