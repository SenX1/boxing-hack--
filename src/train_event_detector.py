from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from gpu_common import ensure_dir, numeric_feature_columns, read_csv


def make_heatmap_labels(features: pd.DataFrame, punches: pd.DataFrame, sigma: float, radius: int) -> np.ndarray:
    y = np.zeros((len(features), 2), dtype=np.float32)
    video_id = features["video_id"].iloc[0]
    sub = punches[(punches["video_id"] == video_id) & (punches["clear"])].copy()
    for _, punch in sub.iterrows():
        center = int(punch["frame"])
        fighter_idx = 0 if punch["fighter"] == "red" else 1
        start = max(0, center - radius)
        end = min(len(features) - 1, center + radius)
        for frame in range(start, end + 1):
            value = math.exp(-0.5 * ((frame - center) / sigma) ** 2)
            y[frame, fighter_idx] = max(y[frame, fighter_idx], value)
    return y


class WindowDataset:
    def __init__(
        self,
        videos: list[dict],
        seq_len: int,
        stride: int,
        train: bool,
        positive_window_duplicates: int = 0,
        positive_threshold: float = 0.98,
    ) -> None:
        self.videos = videos
        self.seq_len = seq_len
        self.stride = stride
        self.items: list[tuple[int, int]] = []
        for vid_idx, item in enumerate(videos):
            n = len(item["x"])
            if n <= seq_len:
                self.items.append((vid_idx, 0))
            else:
                for start in range(0, n - seq_len + 1, stride):
                    self.items.append((vid_idx, start))
                if not train and self.items[-1] != (vid_idx, n - seq_len):
                    self.items.append((vid_idx, n - seq_len))
            if train and positive_window_duplicates > 0:
                positive_frames = np.where(item["y"].max(axis=1) >= positive_threshold)[0]
                for center in positive_frames:
                    start = int(np.clip(center - seq_len // 2, 0, max(0, n - seq_len)))
                    for _ in range(positive_window_duplicates):
                        self.items.append((vid_idx, start))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        vid_idx, start = self.items[idx]
        item = self.videos[vid_idx]
        end = start + self.seq_len
        x = item["x"][start:end]
        y = item["y"][start:end]
        if len(x) < self.seq_len:
            pad = self.seq_len - len(x)
            x = np.pad(x, ((0, pad), (0, 0)), mode="constant")
            y = np.pad(y, ((0, pad), (0, 0)), mode="constant")
        import torch

        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def build_model(input_dim: int, hidden: int, layers: int, dropout: float):
    import torch
    import torch.nn as nn

    class ResidualBlock(nn.Module):
        def __init__(self, channels: int, dilation: int) -> None:
            super().__init__()
            padding = dilation
            self.net = nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
                nn.BatchNorm1d(channels),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
                nn.BatchNorm1d(channels),
                nn.SiLU(),
            )

        def forward(self, x):
            return x + self.net(x)

    class EventTCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Conv1d(input_dim, hidden, kernel_size=1)
            self.blocks = nn.Sequential(*[ResidualBlock(hidden, 2**i) for i in range(layers)])
            self.head = nn.Conv1d(hidden, 2, kernel_size=1)

        def forward(self, x):
            # x: B,T,F
            x = x.transpose(1, 2)
            x = self.in_proj(x)
            x = self.blocks(x)
            x = self.head(x)
            return x.transpose(1, 2)

    return EventTCN()


def load_feature_videos(
    features_dir: Path,
    punches: pd.DataFrame,
    video_keys: set[str],
    feature_cols: list[str] | None,
    sigma: float,
    radius: int,
    dataset_types: set[str] | None = None,
) -> tuple[list[dict], list[str]]:
    items = []
    inferred_cols = feature_cols
    for path in sorted(features_dir.glob("*.csv")):
        if path.stem not in video_keys:
            continue
        df = read_csv(path)
        if dataset_types and str(df["dataset_type"].iloc[0]) not in dataset_types:
            continue
        if inferred_cols is None:
            inferred_cols = numeric_feature_columns(df)
        x = df[inferred_cols].astype("float32").replace([np.inf, -np.inf], 0).fillna(0).to_numpy()
        y = make_heatmap_labels(df, punches, sigma=sigma, radius=radius)
        items.append({"video_key": path.stem, "video_id": df["video_id"].iloc[0], "frames": df["frame"].to_numpy(), "x": x, "y": y})
    if inferred_cols is None:
        raise FileNotFoundError(f"No feature CSV files found for requested videos in {features_dir}")
    return items, inferred_cols


def compute_normalization(videos: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([v["x"] for v in videos], axis=0)
    mean = x.mean(axis=0).astype("float32")
    std = x.std(axis=0).astype("float32")
    std[std < 1e-6] = 1.0
    return mean, std


def apply_normalization(videos: list[dict], mean: np.ndarray, std: np.ndarray) -> None:
    for v in videos:
        v["x"] = ((v["x"] - mean) / std).astype("float32")


def choose_train_val_videos(features_dir: Path, folds_csv: str | None, val_fold: int | None) -> tuple[set[str], set[str]]:
    all_keys = {p.stem for p in features_dir.glob("*.csv")}
    if folds_csv and Path(folds_csv).exists() and val_fold is not None:
        folds = read_csv(folds_csv)
        train_keys = set(folds.loc[folds["fold"] != val_fold, "video_key"]) & all_keys
        val_keys = set(folds.loc[folds["fold"] == val_fold, "video_key"]) & all_keys
        return train_keys, val_keys
    keys = sorted(all_keys)
    n_val = max(1, int(round(len(keys) * 0.15)))
    return set(keys[:-n_val]), set(keys[-n_val:])


def run_epoch(model, loader, optimizer, criterion, device: str, train: bool, scaler=None, amp: bool = False) -> float:
    import torch

    model.train(train)
    total = 0.0
    count = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        with torch.set_grad_enabled(train):
            autocast_enabled = bool(amp and str(device).startswith("cuda"))
            with torch.cuda.amp.autocast(enabled=autocast_enabled):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                if scaler is not None and amp and str(device).startswith("cuda"):
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
        total += float(loss.item()) * len(x)
        count += len(x)
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a compact TCN event detector on keypoint features.")
    parser.add_argument("--features-dir", default="data_outputs/features")
    parser.add_argument("--punches-csv", default="../train/punches.csv")
    parser.add_argument("--folds-csv", default="../reports/cv_splits/video_folds.csv")
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--out", default="data_outputs/models/event_tcn.pt")
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--stride", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--sigma", type=float, default=2.5)
    parser.add_argument("--radius", type=int, default=8)
    parser.add_argument("--dataset-types", default="", help="Comma-separated dataset_type filter, e.g. tournament_1,tournament_2.")
    parser.add_argument("--train-all", action="store_true", help="Train on all available feature files and skip validation.")
    parser.add_argument("--positive-window-duplicates", type=int, default=0, help="Duplicate windows centered on true punches to improve recall.")
    parser.add_argument("--positive-threshold", type=float, default=0.98)
    parser.add_argument("--pos-weight-cap", type=float, default=50.0)
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader

    features_dir = Path(args.features_dir)
    all_keys = {p.stem for p in features_dir.glob("*.csv")}
    if args.train_all:
        train_keys, val_keys = all_keys, set()
    else:
        train_keys, val_keys = choose_train_val_videos(features_dir, args.folds_csv, args.val_fold)
    dataset_types = {x.strip() for x in args.dataset_types.split(",") if x.strip()} or None
    punches = read_csv(args.punches_csv)
    train_videos, feature_cols = load_feature_videos(features_dir, punches, train_keys, None, args.sigma, args.radius, dataset_types)
    val_videos, _ = ([], feature_cols)
    if val_keys:
        val_videos, _ = load_feature_videos(features_dir, punches, val_keys, feature_cols, args.sigma, args.radius, dataset_types)
    mean, std = compute_normalization(train_videos)
    apply_normalization(train_videos, mean, std)
    if val_videos:
        apply_normalization(val_videos, mean, std)

    train_ds = WindowDataset(
        train_videos,
        args.seq_len,
        args.stride,
        train=True,
        positive_window_duplicates=args.positive_window_duplicates,
        positive_threshold=args.positive_threshold,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = None
    if val_videos:
        val_ds = WindowDataset(val_videos, args.seq_len, args.seq_len, train=False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    model = build_model(len(feature_cols), args.hidden, args.layers, args.dropout).to(device)
    pos_frames = sum(float(v["y"].sum()) for v in train_videos)
    total_frames = sum(float(np.prod(v["y"].shape)) for v in train_videos)
    pos_weight = max(1.0, min(float(args.pos_weight_cap), (total_frames - pos_frames) / max(pos_frames, 1.0)))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and str(device).startswith("cuda")))

    print(
        f"train_videos={len(train_videos)} val_videos={len(val_videos)} features={len(feature_cols)} "
        f"train_windows={len(train_ds)} pos_weight={pos_weight:.3f} dataset_types={dataset_types or 'all'}"
    )
    best_val = float("inf")
    out = Path(args.out)
    ensure_dir(out.parent)
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, criterion, device, train=True, scaler=scaler, amp=args.amp)
        val_loss = run_epoch(model, val_loader, optimizer, criterion, device, train=False, amp=args.amp) if val_loader is not None else train_loss
        scheduler.step()
        print(f"epoch={epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f} lr={scheduler.get_last_lr()[0]:.6f}")
        if val_loss < best_val or args.train_all:
            best_val = min(best_val, val_loss)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "feature_cols": feature_cols,
                    "mean": mean,
                    "std": std,
                    "args": vars(args),
                    "input_dim": len(feature_cols),
                    "hidden": args.hidden,
                    "layers": args.layers,
                    "dropout": args.dropout,
                    "train_keys": sorted(train_keys),
                    "val_keys": sorted(val_keys),
                    "best_val_loss": best_val,
                    "dataset_types": sorted(dataset_types) if dataset_types else [],
                },
                out,
            )
            print(f"saved: {out}")


if __name__ == "__main__":
    main()
