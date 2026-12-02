import argparse
import csv
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import load_split_records
from src.geometry import keypoints_to_psi
from src.keypoint_net import (
    CROP_SIZE,
    GaugeKeypointNet,
    crop_gauge_square,
    crop_to_tensor,
    dsnt_loss,
    project_points_to_crop,
)


def apply_crop_augment(crop: np.ndarray, kpts_norm: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    out = crop.copy()
    pts = kpts_norm.copy()
    h, w = out.shape[:2]

    # Joint in-plane rotation preserves clockwise needle reading (never flip!)
    if rng.random() < 0.85:
        deg = rng.uniform(-22.0, 22.0)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), deg, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        px = np.column_stack([pts[:, 0] * w, pts[:, 1] * h, np.ones(len(pts), dtype=np.float32)])
        rot = px @ mat.T
        pts[:, 0] = np.clip(rot[:, 0] / w, 0.01, 0.99)
        pts[:, 1] = np.clip(rot[:, 1] / h, 0.01, 0.99)

    # Brightness / contrast / gamma
    if rng.random() < 0.85:
        alpha = rng.uniform(0.68, 1.35)
        beta = rng.uniform(-26.0, 26.0)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        gamma = rng.uniform(0.65, 1.45)
        lut = np.array([np.clip(((i / 255.0) ** (1.0 / gamma)) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, lut)

    # Synthetic diagonal glare streak
    if rng.random() < 0.38:
        overlay = out.copy()
        off = rng.randint(-30, 30)
        gw = rng.randint(10, 24)
        poly = np.array([[off - gw, 0], [off + gw, 0], [w + off + gw, h], [w + off - gw, h]], dtype=np.int32)
        cv2.fillPoly(overlay, [poly], (250, 250, 245))
        blend = rng.uniform(0.22, 0.55)
        out = cv2.addWeighted(overlay, blend, out, 1.0 - blend, 0.0)

    # Small smudge / occlusion patch (<= 15% area)
    if rng.random() < 0.28:
        rx = rng.randint(6, 16)
        ry = rng.randint(6, 14)
        cx = rng.randint(20, w - 20)
        cy = rng.randint(20, h - 20)
        col = rng.choice([(195, 200, 205), (65, 58, 52), (40, 44, 48)])
        overlay = out.copy()
        cv2.ellipse(overlay, (cx, cy), (rx, ry), rng.uniform(0, 180), 0, 360, col, -1)
        out = cv2.addWeighted(overlay, rng.uniform(0.45, 0.78), out, 0.35, 0.0)

    # Blur & sensor noise
    if rng.random() < 0.28:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.40:
        sigma = rng.uniform(4.0, 15.0)
        noise = np.random.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out, pts


class GaugeCropDataset(Dataset):
    def __init__(self, records: list[dict], train: bool = True, domain_aug: bool = False):
        self.samples: list[dict] = []
        self.train = train
        self.domain_aug = domain_aug
        self.rng = random.Random(1234 if train else 5678)
        for rec in records:
            img = cv2.imread(str(rec["img_path"]))
            for gt in rec["gts"]:
                self.samples.append({"img": img, "box": gt["box"], "kpts": gt["kpts"], "psi": gt["psi"]})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        if self.train:
            shift = (self.rng.uniform(-0.08, 0.08), self.rng.uniform(-0.08, 0.08))
            scale_m = self.rng.uniform(0.90, 1.10)
        else:
            shift = (0.0, 0.0)
            scale_m = 1.0

        crop, meta = crop_gauge_square(item["img"], item["box"], out_size=CROP_SIZE, shift_frac=shift, scale_mult=scale_m)
        kpts_norm = project_points_to_crop(item["kpts"], meta)
        kpts_norm = np.clip(kpts_norm, 0.01, 0.99)

        if self.train and self.domain_aug:
            crop, kpts_norm = apply_crop_augment(crop, kpts_norm, self.rng)

        return crop_to_tensor(crop), torch.from_numpy(kpts_norm.astype(np.float32)), torch.tensor(item["psi"], dtype=torch.float32)


@torch.no_grad()
def evaluate_val_crops(net: GaugeKeypointNet, loader: DataLoader) -> tuple[float, float, float]:
    net.eval()
    losses = []
    psi_errs = []
    over_tp = over_fn = 0
    for imgs, target_kpts, true_psis in loader:
        pred_coords, pred_probs = net(imgs)
        loss = dsnt_loss(pred_coords, pred_probs, target_kpts, net.grid_x, net.grid_y)
        losses.append(float(loss.item()))
        coords_np = pred_coords.cpu().numpy()
        for pts, true_psi in zip(coords_np, true_psis.numpy()):
            pred_psi, _, _ = keypoints_to_psi(pts[0], pts[1], pts[2], pts[3])
            psi_errs.append(abs(pred_psi - float(true_psi)))
            if true_psi >= 80.0:
                if pred_psi >= 80.0:
                    over_tp += 1
                else:
                    over_fn += 1
    over_rec = over_tp / max(over_tp + over_fn, 1)
    return float(np.mean(losses)), float(np.mean(psi_errs)), over_rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["base", "aug"], default="aug")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = Path(__file__).resolve().parents[1]
    train_recs = load_split_records(root, "train")
    val_recs = load_split_records(root, "val")

    train_ds = GaugeCropDataset(train_recs, train=True, domain_aug=(args.exp == "aug"))
    val_ds = GaugeCropDataset(val_recs, train=False, domain_aug=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)

    net = GaugeKeypointNet(num_kpts=4, pretrained=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    save_dir = root / "runs" / "keypoints" / f"exp_{args.exp}"
    (save_dir / "weights").mkdir(parents=True, exist_ok=True)
    best_mae = math.inf
    history = []

    t0 = time.perf_counter()
    print(f"Training Stage 2 GaugeKeypointNet exp={args.exp} ({len(train_ds)} train crops, {len(val_ds)} val crops, {args.epochs} epochs)...")
    for epoch in range(1, args.epochs + 1):
        net.train()
        tr_losses = []
        for imgs, target_kpts, _ in train_loader:
            pred_coords, pred_probs = net(imgs)
            loss = dsnt_loss(pred_coords, pred_probs, target_kpts, net.grid_x, net.grid_y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        tr_loss = float(np.mean(tr_losses))
        val_loss, val_mae, val_over_r = evaluate_val_crops(net, val_loader)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_psi_mae": round(val_mae, 3),
                "val_over_recall": round(val_over_r, 4),
                "lr": round(opt.param_groups[0]["lr"], 6),
            }
        )
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(net.state_dict(), save_dir / "weights" / "best.pt")

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"  epoch {epoch:2d}/{args.epochs} | tr_loss={tr_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_psi_mae={val_mae:.2f} PSI | val_over_R={val_over_r:.3f}"
            )

    elapsed = time.perf_counter() - t0
    with (save_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    size_mb = (save_dir / "weights" / "best.pt").stat().st_size / (1024 * 1024)
    print(f"Done exp={args.exp} in {elapsed:.1f}s | best val_psi_mae={best_mae:.2f} PSI | weights={size_mb:.2f} MB")


if __name__ == "__main__":
    main()
