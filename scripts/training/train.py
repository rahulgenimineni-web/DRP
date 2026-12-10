"""
Combined APTOS + IDRiD Training Pipeline for HybridRetinaNet
Trains on both dataset/ (APTOS 2019) and dataset_idrid/ (IDRiD) using:
- Circular fundus cropping + 224x224 resize + Green-channel CLAHE
- Disk caching of preprocessed 224x224 images for fast epoch iteration
- Class-balanced CrossEntropyLoss with label smoothing
- Per-dataset and combined QWK, Accuracy, and Macro-F1 evaluation
"""

import os
import sys
import time
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

# Ensure project root and backend are on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
for p in (PROJECT_ROOT, BACKEND_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.models.retina_model import HybridRetinaNet
from backend.pipeline.dataset import preprocess_fundus_image, get_transforms


def resolve_image_path(img_dir: str, image_id: str) -> str:
    """Resolves an image filename in img_dir across common extensions."""
    image_id = str(image_id).strip()
    for ext in ("", ".png", ".jpg", ".jpeg", ".tif"):
        candidate = image_id if (ext and image_id.lower().endswith(ext)) else f"{image_id}{ext}"
        full_path = os.path.join(img_dir, candidate)
        if os.path.exists(full_path):
            return full_path
    raise FileNotFoundError(f"Could not find image '{image_id}' in '{img_dir}'")


def build_combined_records(project_root: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads APTOS and IDRiD manifests into unified DataFrames with columns:
    ['id', 'label', 'raw_path', 'cache_key', 'source']
    """
    # 1. APTOS 2019
    aptos_dir = os.path.join(project_root, "dataset")
    aptos_train_df = pd.read_csv(os.path.join(aptos_dir, "train_1.csv"))
    aptos_val_df = pd.read_csv(os.path.join(aptos_dir, "valid.csv"))

    aptos_train_records = [
        {
            "id": str(row["id_code"]),
            "label": int(row["diagnosis"]),
            "raw_path": resolve_image_path(os.path.join(aptos_dir, "train_images"), str(row["id_code"])),
            "cache_key": f"aptos_train_{row['id_code']}.png",
            "source": "aptos",
        }
        for _, row in aptos_train_df.iterrows()
    ]
    aptos_val_records = [
        {
            "id": str(row["id_code"]),
            "label": int(row["diagnosis"]),
            "raw_path": resolve_image_path(os.path.join(aptos_dir, "val_images"), str(row["id_code"])),
            "cache_key": f"aptos_val_{row['id_code']}.png",
            "source": "aptos",
        }
        for _, row in aptos_val_df.iterrows()
    ]

    # 2. IDRiD
    idrid_dir = os.path.join(project_root, "dataset_idrid")
    idrid_train_df = pd.read_csv(os.path.join(idrid_dir, "Train", "annotations.csv"))
    idrid_test_df = pd.read_csv(os.path.join(idrid_dir, "Test", "annotations.csv"))

    idrid_train_records = [
        {
            "id": str(row["Image name"]),
            "label": int(row["Retinopathy grade"]),
            "raw_path": resolve_image_path(os.path.join(idrid_dir, "Train", "images"), str(row["Image name"])),
            "cache_key": f"idrid_train_{os.path.splitext(str(row['Image name']))[0]}.png",
            "source": "idrid",
        }
        for _, row in idrid_train_df.iterrows()
    ]
    idrid_test_records = [
        {
            "id": str(row["Image name"]),
            "label": int(row["Retinopathy grade"]),
            "raw_path": resolve_image_path(os.path.join(idrid_dir, "Test", "images"), str(row["Image name"])),
            "cache_key": f"idrid_test_{os.path.splitext(str(row['Image name']))[0]}.png",
            "source": "idrid",
        }
        for _, row in idrid_test_df.iterrows()
    ]

    train_df = pd.DataFrame(aptos_train_records + idrid_train_records)
    val_aptos_df = pd.DataFrame(aptos_val_records)
    val_idrid_df = pd.DataFrame(idrid_test_records)
    return train_df, val_aptos_df, val_idrid_df


def _cache_one_image(raw_path: str, cache_path: str, target_size: Tuple[int, int]) -> bool:
    if os.path.exists(cache_path):
        return False
    proc = preprocess_fundus_image(raw_path, target_size=target_size)
    cv2.imwrite(cache_path, cv2.cvtColor(proc, cv2.COLOR_RGB2BGR))
    return True


def precache_dataset(df: pd.DataFrame, cache_dir: str, target_size=(224, 224), workers: int = 4) -> None:
    """Preprocesses and caches all images in df into cache_dir using a thread pool."""
    os.makedirs(cache_dir, exist_ok=True)
    tasks = []
    for _, row in df.iterrows():
        cache_path = os.path.join(cache_dir, row["cache_key"])
        if not os.path.exists(cache_path):
            tasks.append((row["raw_path"], cache_path))

    if not tasks:
        print(f"[Cache] All {len(df)} images already cached in {cache_dir}.")
        return

    print(f"[Cache] Preprocessing {len(tasks)}/{len(df)} images into {cache_dir} ({workers} workers)...")
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_cache_one_image, raw_p, cache_p, target_size) for raw_p, cache_p in tasks]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 500 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(f"[Cache] {done}/{len(tasks)} images cached ({elapsed:.1f}s)")


class UnifiedRetinaDataset(Dataset):
    """PyTorch Dataset reading cached 224x224 images (with raw fallback) for APTOS + IDRiD."""

    def __init__(self, df: pd.DataFrame, cache_dir: str, transform=None, target_size=(224, 224)):
        self.df = df.reset_index(drop=True)
        self.cache_dir = cache_dir
        self.transform = transform
        self.target_size = target_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        cache_path = os.path.join(self.cache_dir, row["cache_key"])
        img = None
        if os.path.exists(cache_path):
            bgr = cv2.imread(cache_path)
            if bgr is not None:
                img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if img is None:
            img = preprocess_fundus_image(row["raw_path"], target_size=self.target_size)

        if self.transform is not None:
            tensor_img = self.transform(image=img)["image"]
        else:
            tensor_img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0

        return tensor_img, torch.tensor(int(row["label"]), dtype=torch.long)


def compute_class_weights(labels: np.ndarray, num_classes: int = 5, power: float = 0.5) -> torch.Tensor:
    """Computes smoothed inverse-frequency class weights (power=0.5 for sqrt balancing)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = (counts.sum() / (num_classes * counts)) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def compute_sample_weights(df: pd.DataFrame, num_classes: int = 5) -> np.ndarray:
    """
    Computes per-sample weights that balance both dataset source (50% APTOS / 50% IDRiD)
    and class frequency (inverse-sqrt) within each dataset.
    """
    sample_weights = np.ones(len(df), dtype=np.float64)
    sources = df["source"].unique()
    for src in sources:
        src_mask = (df["source"] == src).values
        src_labels = df.loc[src_mask, "label"].values
        counts = np.bincount(src_labels, minlength=num_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        cls_w = (1.0 / counts) ** 0.5
        # Normalize within source so total weight of each source is equal (1.0)
        per_sample_src = cls_w[src_labels]
        per_sample_src = per_sample_src / per_sample_src.sum()
        sample_weights[src_mask] = per_sample_src
    return sample_weights


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict:
    """Evaluates model and returns loss, 5-class accuracy, binary accuracy, macro-F1, and QWK."""
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits, _ = model(images)
        loss = criterion(logits, targets)
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    n = max(1, len(all_targets))
    preds_np = np.array(all_preds)
    targs_np = np.array(all_targets)
    acc = accuracy_score(targs_np, preds_np)
    bin_acc = accuracy_score((targs_np > 0).astype(int), (preds_np > 0).astype(int))
    f1 = f1_score(targs_np, preds_np, average="macro", zero_division=0)
    qwk = cohen_kappa_score(targs_np, preds_np, weights="quadratic")
    return {
        "loss": total_loss / n,
        "accuracy": float(acc),
        "binary_accuracy": float(bin_acc),
        "f1_macro": float(f1),
        "qwk": float(qwk),
        "count": len(all_targets),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    log_interval: int = 20,
) -> float:
    """Runs a single training epoch and returns average training loss."""
    model.train()
    total_loss = 0.0
    seen = 0
    t0 = time.time()

    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits, _ = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        seen += bs

        if step % log_interval == 0 or step == len(loader):
            elapsed = time.time() - t0
            rate = seen / max(elapsed, 1e-6)
            eta = (len(loader.dataset) - seen) / max(rate, 1e-6)
            print(
                f"  [Train] Step {step}/{len(loader)} | "
                f"Loss: {total_loss / seen:.4f} | "
                f"{rate:.1f} img/s | ETA: {eta/60:.1f}m",
                flush=True,
            )

    return total_loss / max(1, seen)


def main():
    parser = argparse.ArgumentParser(description="Train HybridRetinaNet on APTOS + IDRiD")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--mode", type=str, default="cnn_bilstm_attention")
    parser.add_argument("--init-weights", type=str, default=os.path.join(PROJECT_ROOT, "weights", "trained_aptos_idrid_balanced.pth"))
    parser.add_argument("--output-weights", type=str, default=os.path.join(PROJECT_ROOT, "weights", "trained_aptos_idrid_balanced.pth"))
    parser.add_argument("--best-weights", type=str, default=os.path.join(PROJECT_ROOT, "weights", "best_model.pth"))
    parser.add_argument("--cache-dir", type=str, default=os.path.join(PROJECT_ROOT, "dataset_cache"))
    parser.add_argument("--freeze-blocks", type=int, default=5, help="Freeze first N EfficientNet feature blocks (0 to train all)")
    parser.add_argument("--balance-datasets", action="store_true", help="Use WeightedRandomSampler to balance APTOS/IDRiD and classes")
    parser.add_argument("--cache-only", action="store_true", help="Only build image cache and exit")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4, help="Threads for preprocessing cache")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== RetinaScan AI Combined Training (APTOS + IDRiD) ===")
    print(f"Device: {device} | Mode: {args.mode} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")

    train_df, val_aptos_df, val_idrid_df = build_combined_records(PROJECT_ROOT)
    if args.max_train_samples:
        train_df = train_df.sample(n=min(args.max_train_samples, len(train_df)), random_state=42).reset_index(drop=True)

    print(f"Train samples: {len(train_df)} (APTOS: {(train_df['source']=='aptos').sum()}, IDRiD: {(train_df['source']=='idrid').sum()})")
    print(f"Val APTOS: {len(val_aptos_df)} | Val IDRiD: {len(val_idrid_df)}")

    # Pre-cache all splits
    all_df = pd.concat([train_df, val_aptos_df, val_idrid_df], ignore_index=True)
    precache_dataset(all_df, args.cache_dir, workers=args.workers)
    if args.cache_only:
        return

    train_ds = UnifiedRetinaDataset(train_df, args.cache_dir, transform=get_transforms(is_train=True))
    val_aptos_ds = UnifiedRetinaDataset(val_aptos_df, args.cache_dir, transform=get_transforms(is_train=False))
    val_idrid_ds = UnifiedRetinaDataset(val_idrid_df, args.cache_dir, transform=get_transforms(is_train=False))

    if args.balance_datasets:
        sw = compute_sample_weights(train_df, num_classes=5)
        sampler = WeightedRandomSampler(weights=torch.from_numpy(sw), num_samples=len(train_df), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)
        print("Using WeightedRandomSampler (50% APTOS / 50% IDRiD + class balancing)")
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_aptos_loader = DataLoader(val_aptos_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_idrid_loader = DataLoader(val_idrid_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = HybridRetinaNet(num_classes=5, mode=args.mode, pretrained=True).to(device)
    start_epoch = 0
    best_mean_qwk = -1.0

    if args.init_weights and os.path.exists(args.init_weights):
        print(f"Loading initial weights from: {args.init_weights}")
        ckpt = torch.load(args.init_weights, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)
        if isinstance(ckpt, dict):
            start_epoch = int(ckpt.get("epoch", 0))
            if args.output_weights and os.path.abspath(args.init_weights) == os.path.abspath(args.output_weights):
                best_mean_qwk = float(ckpt.get("best_mean_qwk", ckpt.get("val_qwk", -1.0)))
        print(f"Resumed from epoch {start_epoch} (tracking best_mean_qwk={best_mean_qwk:.4f})")

    if args.freeze_blocks > 0:
        for param in model.features[: args.freeze_blocks].parameters():
            param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Froze features[:{args.freeze_blocks}] | Trainable params: {trainable:,} / {total:,}")

    class_weights = compute_class_weights(train_df["label"].values, num_classes=5).to(device)
    print(f"Class weights: {[round(w, 3) for w in class_weights.tolist()]}")
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    for ep in range(1, args.epochs + 1):
        global_epoch = start_epoch + ep
        print(f"\n--- Epoch {ep}/{args.epochs} (Global Epoch {global_epoch}) ---")
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        aptos_metrics = evaluate(model, val_aptos_loader, criterion, device)
        idrid_metrics = evaluate(model, val_idrid_loader, criterion, device)
        mean_qwk = 0.5 * (aptos_metrics["qwk"] + idrid_metrics["qwk"])
        mean_acc = 0.5 * (aptos_metrics["accuracy"] + idrid_metrics["accuracy"])

        print(
            f"[Eval Epoch {global_epoch}] Train Loss: {train_loss:.4f} | "
            f"APTOS 5-cls: {aptos_metrics['accuracy']*100:.2f}% (Bin: {aptos_metrics['binary_accuracy']*100:.2f}%, QWK: {aptos_metrics['qwk']:.4f}) | "
            f"IDRiD 5-cls: {idrid_metrics['accuracy']*100:.2f}% (Bin: {idrid_metrics['binary_accuracy']*100:.2f}%, QWK: {idrid_metrics['qwk']:.4f}) | "
            f"Mean QWK: {mean_qwk:.4f}"
        )

        if mean_qwk >= best_mean_qwk:
            best_mean_qwk = mean_qwk
            os.makedirs(os.path.dirname(args.output_weights), exist_ok=True)
            torch.save(
                {
                    "epoch": global_epoch,
                    "mode": args.mode,
                    "model_state_dict": model.state_dict(),
                    "best_mean_qwk": best_mean_qwk,
                    "aptos_metrics": aptos_metrics,
                    "idrid_metrics": idrid_metrics,
                },
                args.output_weights,
            )
            print(f"[Saved] Updated {args.output_weights} (best_mean_qwk={best_mean_qwk:.4f})")

        # Also update best_model.pth if this beats its recorded val_qwk
        should_update_best = True
        if os.path.exists(args.best_weights):
            try:
                existing_best = torch.load(args.best_weights, map_location="cpu", weights_only=False)
                existing_qwk = float(existing_best.get("val_qwk", -1.0)) if isinstance(existing_best, dict) else -1.0
                should_update_best = mean_qwk >= existing_qwk
            except Exception:
                should_update_best = True

        if should_update_best:
            torch.save(
                {
                    "epoch": global_epoch,
                    "mode": args.mode,
                    "model_state_dict": model.state_dict(),
                    "val_qwk": mean_qwk,
                    "val_accuracy": mean_acc,
                    "val_metrics": {
                        "aptos": aptos_metrics,
                        "idrid": idrid_metrics,
                        "mean_qwk": mean_qwk,
                        "mean_accuracy": mean_acc,
                    },
                },
                args.best_weights,
            )
            print(f"[Saved] Promoted to {args.best_weights} (val_qwk={mean_qwk:.4f})")


if __name__ == "__main__":
    main()
