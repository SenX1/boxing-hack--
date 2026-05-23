from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gpu_common import ensure_dir, numeric_feature_columns, read_csv
from train_event_detector import choose_train_val_videos


LABELS = {
    "punch_type": ["jab", "cross", "hook", "uppercut"],
    "hand": ["left", "right"],
    "target": ["head", "body"],
    "effectiveness": ["landed", "blocked", "miss"],
}


def parse_offsets(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def vector_at_offsets(df: pd.DataFrame, frame: int, feature_cols: list[str], offsets: list[int]) -> np.ndarray:
    n = len(df)
    parts = []
    for off in offsets:
        idx = int(np.clip(frame + off, 0, n - 1))
        parts.append(df.iloc[idx][feature_cols].astype("float32").to_numpy())
    return np.concatenate(parts).astype("float32")


def build_samples(
    features_dir: Path,
    punches: pd.DataFrame,
    video_keys: set[str],
    feature_cols: list[str] | None,
    offsets: list[int],
    label_frame_jitter: list[int] | None = None,
    dataset_types: set[str] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    samples = []
    labels = {name: [] for name in LABELS}
    inferred_cols = feature_cols
    for path in sorted(features_dir.glob("*.csv")):
        if path.stem not in video_keys:
            continue
        df = read_csv(path)
        if dataset_types and str(df["dataset_type"].iloc[0]) not in dataset_types:
            continue
        if inferred_cols is None:
            inferred_cols = numeric_feature_columns(df)
        sub = punches[(punches["video_key"] == path.stem) & (punches["clear"])].copy()
        jitters = label_frame_jitter or [0]
        for _, punch in sub.iterrows():
            for jitter in jitters:
                samples.append(vector_at_offsets(df, int(punch["frame"]) + jitter, inferred_cols, offsets))
                for name, values in LABELS.items():
                    labels[name].append(values.index(str(punch[name])))
    if not samples:
        raise ValueError("No attribute samples were built. Check features_dir and folds.")
    y = {name: np.asarray(vals, dtype=np.int64) for name, vals in labels.items()}
    return np.stack(samples), y, inferred_cols or []


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype("float32")
    weights = len(y) / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return weights.astype("float32")


def build_model(input_dim: int, hidden: int, dropout: float):
    import torch.nn as nn

    class AttrMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.BatchNorm1d(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.BatchNorm1d(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.heads = nn.ModuleDict({name: nn.Linear(hidden, len(values)) for name, values in LABELS.items()})

        def forward(self, x):
            z = self.backbone(x)
            return {name: head(z) for name, head in self.heads.items()}

    return AttrMLP()


def make_loader(x: np.ndarray, y: dict[str, np.ndarray], batch_size: int, shuffle: bool):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    tensors = [torch.from_numpy(x).float()]
    for name in LABELS:
        tensors.append(torch.from_numpy(y[name]).long())
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, num_workers=0)


def run_epoch(model, loader, criterions, optimizer, device: str, train: bool) -> tuple[float, dict[str, float]]:
    import torch

    model.train(train)
    total_loss = 0.0
    total = 0
    correct = {name: 0 for name in LABELS}
    for batch in loader:
        x = batch[0].to(device)
        ys = {name: batch[i + 1].to(device) for i, name in enumerate(LABELS)}
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = sum(criterions[name](logits[name], ys[name]) for name in LABELS)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += float(loss.item()) * len(x)
        total += len(x)
        for name in LABELS:
            correct[name] += int((logits[name].argmax(dim=1) == ys[name]).sum().item())
    acc = {name: correct[name] / max(total, 1) for name in LABELS}
    return total_loss / max(total, 1), acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight multi-head attribute classifier.")
    parser.add_argument("--features-dir", default="data_outputs/features")
    parser.add_argument("--punches-csv", default="../train/punches.csv")
    parser.add_argument("--folds-csv", default="../reports/cv_splits/video_folds.csv")
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--out", default="data_outputs/models/attr_mlp.pt")
    parser.add_argument("--offsets", default="-12,-6,-3,0,3,6,12")
    parser.add_argument("--label-frame-jitter", default="0", help="Extra training samples around GT frames, e.g. -3,0,3.")
    parser.add_argument("--dataset-types", default="", help="Comma-separated dataset_type filter, e.g. tournament_1,tournament_2.")
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--class-weights", default="balanced", choices=["balanced", "none"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch

    offsets = parse_offsets(args.offsets)
    label_frame_jitter = parse_offsets(args.label_frame_jitter)
    features_dir = Path(args.features_dir)
    all_keys = {p.stem for p in features_dir.glob("*.csv")}
    if args.train_all:
        train_keys, val_keys = all_keys, set()
    else:
        train_keys, val_keys = choose_train_val_videos(features_dir, args.folds_csv, args.val_fold)
    dataset_types = {x.strip() for x in args.dataset_types.split(",") if x.strip()} or None
    punches = read_csv(args.punches_csv)
    x_train, y_train, feature_cols = build_samples(features_dir, punches, train_keys, None, offsets, label_frame_jitter, dataset_types)
    x_val, y_val = None, None
    if val_keys:
        x_val, y_val, _ = build_samples(features_dir, punches, val_keys, feature_cols, offsets, [0], dataset_types)
    mean = x_train.mean(axis=0).astype("float32")
    std = x_train.std(axis=0).astype("float32")
    std[std < 1e-6] = 1.0
    x_train = ((x_train - mean) / std).astype("float32")
    if x_val is not None:
        x_val = ((x_val - mean) / std).astype("float32")

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    model = build_model(x_train.shape[1], args.hidden, args.dropout).to(device)
    criterions = {}
    for name, values in LABELS.items():
        weight = None
        if args.class_weights == "balanced":
            weight = torch.tensor(class_weights(y_train[name], len(values)), device=device)
        criterions[name] = torch.nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = make_loader(x_train, y_train, args.batch_size, shuffle=True)
    val_loader = make_loader(x_val, y_val, args.batch_size, shuffle=False) if x_val is not None else None

    best = -1.0
    out = Path(args.out)
    ensure_dir(out.parent)
    print(f"train_samples={len(x_train)} val_samples={0 if x_val is None else len(x_val)} features={len(feature_cols)} dataset_types={dataset_types or 'all'}")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterions, optimizer, device, train=True)
        if val_loader is not None:
            val_loss, val_acc = run_epoch(model, val_loader, criterions, optimizer, device, train=False)
            mean_acc = float(np.mean(list(val_acc.values())))
        else:
            val_loss, val_acc = train_loss, train_acc
            mean_acc = float(np.mean(list(train_acc.values())))
        print(f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc}")
        if mean_acc > best or args.train_all:
            best = max(best, mean_acc)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "feature_cols": feature_cols,
                    "offsets": offsets,
                    "mean": mean,
                    "std": std,
                    "labels": LABELS,
                    "input_dim": x_train.shape[1],
                    "hidden": args.hidden,
                    "dropout": args.dropout,
                    "args": vars(args),
                    "best_mean_val_acc": best,
                    "dataset_types": sorted(dataset_types) if dataset_types else [],
                },
                out,
            )
            print(f"saved: {out}")


if __name__ == "__main__":
    main()
