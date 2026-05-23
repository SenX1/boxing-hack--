from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gpu_common import ensure_dir, read_csv
from train_event_detector import build_model


def predict_video(model, x: np.ndarray, seq_len: int, stride: int, device: str, amp: bool = False) -> np.ndarray:
    import torch

    n = len(x)
    scores = np.zeros((n, 2), dtype=np.float32)
    counts = np.zeros((n, 1), dtype=np.float32)
    starts = list(range(0, max(n - seq_len + 1, 1), stride))
    if not starts or starts[-1] != max(0, n - seq_len):
        starts.append(max(0, n - seq_len))

    model.eval()
    with torch.no_grad():
        for start in starts:
            end = min(n, start + seq_len)
            chunk = x[start:end]
            valid = len(chunk)
            if valid < seq_len:
                chunk = np.pad(chunk, ((0, seq_len - valid), (0, 0)), mode="constant")
            tensor = torch.from_numpy(chunk[None]).float().to(device)
            with torch.cuda.amp.autocast(enabled=bool(amp and str(device).startswith("cuda"))):
                prob = torch.sigmoid(model(tensor))[0].detach().cpu().numpy()[:valid]
            scores[start:end] += prob
            counts[start:end] += 1
    return scores / np.maximum(counts, 1)


def load_checkpoint(path: str | Path, device: str):
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["input_dim"], ckpt["hidden"], ckpt["layers"], ckpt["dropout"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return ckpt, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run event detector inference and write test candidate scores.")
    parser.add_argument("--features-dir", default="data_outputs/features_test")
    parser.add_argument("--videos-csv", default="../test/videos.csv")
    parser.add_argument("--checkpoint", default="data_outputs/models/event_tcn.pt", help="One checkpoint or comma-separated ensemble checkpoints.")
    parser.add_argument("--out", default="data_outputs/predictions/test_event_scores.csv")
    parser.add_argument("--seq-len", type=int, default=0, help="0 means use checkpoint training seq_len.")
    parser.add_argument("--stride", type=int, default=0, help="0 means seq_len//4.")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--video-keys", default=None)
    args = parser.parse_args()

    import torch

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    checkpoint_paths = [p.strip() for p in args.checkpoint.split(",") if p.strip()]
    ensemble = [load_checkpoint(path, device) for path in checkpoint_paths]
    print(f"loaded checkpoints={checkpoint_paths}")

    videos = read_csv(args.videos_csv)
    selected = None
    if args.video_keys:
        selected = {v.strip() for v in args.video_keys.split(",") if v.strip()}

    rows = []
    for path in sorted(Path(args.features_dir).glob("*.csv")):
        if selected and path.stem not in selected:
            continue
        df = read_csv(path)
        score_parts = []
        for ckpt, model in ensemble:
            feature_cols = ckpt["feature_cols"]
            mean = ckpt["mean"]
            std = ckpt["std"]
            seq_len = args.seq_len or int(ckpt.get("args", {}).get("seq_len", 96))
            stride = args.stride or max(1, seq_len // 4)
            x = df[feature_cols].astype("float32").replace([np.inf, -np.inf], 0).fillna(0).to_numpy()
            x = ((x - mean) / std).astype("float32")
            score_parts.append(predict_video(model, x, seq_len, stride, device, amp=args.amp))
        scores = np.mean(score_parts, axis=0)
        meta = videos[videos["video_key"] == path.stem]
        if meta.empty:
            meta_row = df.iloc[0]
        else:
            meta_row = meta.iloc[0]
        out = pd.DataFrame(
            {
                "video_id": meta_row["video_id"],
                "agn_index": int(meta_row["agn_index"]),
                "video_key": meta_row["video_key"],
                "frame": df["frame"].astype(int).to_numpy(),
                "red_score": scores[:, 0],
                "blue_score": scores[:, 1],
            }
        )
        rows.append(out)
        print(f"predicted {path.stem}: frames={len(out)} max_red={out['red_score'].max():.4f} max_blue={out['blue_score'].max():.4f}")

    if not rows:
        raise FileNotFoundError(f"No feature files found in {args.features_dir}")
    pred = pd.concat(rows, ignore_index=True)
    out_path = Path(args.out)
    ensure_dir(out_path.parent)
    pred.to_csv(out_path, index=False)
    print(f"wrote: {out_path} rows={len(pred)}")


if __name__ == "__main__":
    main()
