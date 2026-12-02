import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import keypoints_to_psi

KPT_COLORS = [
    (255, 220, 40),   # center (yellow-cyan)
    (80, 220, 80),    # scale_min (green)
    (60, 80, 255),    # scale_max (red)
    (255, 80, 220),   # tip (magenta)
]
KPT_SHORT = ("C", "0", "100", "T")


def parse_pose_label(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    out = []
    for line in text.splitlines():
        parts = [float(x) for x in line.split()]
        if len(parts) != 17:
            raise ValueError(f"{path}: expected 17 values per line, got {len(parts)}")
        cls_id = int(parts[0])
        box = parts[1:5]
        kpts = [(parts[5 + 3 * i], parts[6 + 3 * i], int(parts[7 + 3 * i])) for i in range(4)]
        out.append({"cls": cls_id, "box": box, "kpts": kpts})
    return out


def draw_gt_sample(img: np.ndarray, items: list[dict], title: str) -> np.ndarray:
    vis = img.copy()
    h, w = vis.shape[:2]
    for it in items:
        cx, cy, bw, bh = it["box"]
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 140), 2)
        pts = [(kx * w, ky * h) for kx, ky, _ in it["kpts"]]
        psi, _, _ = keypoints_to_psi(pts[0], pts[1], pts[2], pts[3])
        cv2.line(vis, (int(pts[0][0]), int(pts[0][1])), (int(pts[3][0]), int(pts[3][1])), (255, 80, 220), 2)
        for (px, py), col, tag in zip(pts, KPT_COLORS, KPT_SHORT):
            cv2.circle(vis, (int(px), int(py)), 5, col, -1)
            cv2.putText(vis, tag, (int(px) + 6, int(py) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)
        cv2.putText(vis, f"{psi:.1f} PSI", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 160), 2)
    cv2.rectangle(vis, (0, 0), (w, 26), (20, 22, 26), -1)
    cv2.putText(vis, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
    return vis


def verify(root: Path) -> None:
    ds_root = root / "dataset"
    meta_path = ds_root / "metadata.csv"
    rows = list(csv.DictReader(meta_path.open(encoding="utf-8")))

    split_stations: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    psi_diffs: list[float] = []
    samples_by_split: dict[str, list[tuple[Path, list[dict], str]]] = {"train": [], "val": [], "test": []}
    seen_stations_grid: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    total_gauges = 0
    hard_negs = {"train": 0, "val": 0, "test": 0}

    for row in rows:
        sp = row["split"]
        st = row["station"]
        split_stations[sp].add(st)
        img_path = ds_root / row["image_path"]
        lbl_path = ds_root / row["image_path"].replace("images/", "labels/").replace(".jpg", ".txt")
        assert img_path.exists(), f"Missing image: {img_path}"
        assert lbl_path.exists(), f"Missing label: {lbl_path}"

        items = parse_pose_label(lbl_path)
        true_psis = json.loads(row["true_psis"])
        assert len(items) == int(row["num_gauges"]) == len(true_psis), f"Count mismatch in {img_path}"
        if int(row["is_hard_negative"]):
            hard_negs[sp] += 1
            assert len(items) == 0, f"Hard negative has labels: {lbl_path}"

        img = cv2.imread(str(img_path))
        assert img is not None, f"Unreadable image: {img_path}"
        h, w = img.shape[:2]

        for it, true_psi in zip(items, true_psis):
            total_gauges += 1
            for v in it["box"]:
                assert 0.0 <= v <= 1.0, f"Out of bounds box in {lbl_path}: {v}"
            for kx, ky, vis_flag in it["kpts"]:
                assert 0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0, f"Out of bounds kpt in {lbl_path}"
                assert vis_flag == 2, f"Unexpected visibility {vis_flag} in {lbl_path}"
            pts = [(kx * w, ky * h) for kx, ky, _ in it["kpts"]]
            est_psi, _, _ = keypoints_to_psi(pts[0], pts[1], pts[2], pts[3])
            psi_diffs.append(abs(est_psi - true_psi))

        need_hard_neg = len(samples_by_split[sp]) == 2 and sp == "val" and len(items) == 0
        if len(samples_by_split[sp]) < 3 and (
            need_hard_neg or (len(items) > 0 and (st not in seen_stations_grid[sp] or len(seen_stations_grid[sp]) >= 2))
        ):
            seen_stations_grid[sp].add(st)
            samples_by_split[sp].append((img_path, items, f"{sp.upper()} | {st} | n={len(items)}"))

    # Strict zero-overlap source split check
    assert split_stations["train"].isdisjoint(split_stations["val"]), "Train/Val station overlap!"
    assert split_stations["train"].isdisjoint(split_stations["test"]), "Train/Test station overlap!"
    assert split_stations["val"].isdisjoint(split_stations["test"]), "Val/Test station overlap!"

    print("Label verification PASSED")
    for sp in ("train", "val", "test"):
        st_list = ", ".join(sorted(split_stations[sp]))
        print(f"  {sp:<5} | stations=[{st_list}] | hard_neg={hard_negs[sp]}")
    print(f"  Total gauges verified: {total_gauges}")
    print(f"  Perspective 2D-angle vs canonical PSI diff: mean={np.mean(psi_diffs):.2f} PSI, max={np.max(psi_diffs):.2f} PSI")

    # Build 3x3 contact sheet
    tiles = []
    for sp in ("train", "val", "test"):
        row_imgs = []
        for img_path, items, title in samples_by_split[sp][:3]:
            im = cv2.imread(str(img_path))
            vis = draw_gt_sample(im, items, title)
            row_imgs.append(cv2.resize(vis, (384, 288)))
        tiles.append(np.hstack(row_imgs))
    grid = np.vstack(tiles)
    out_path = root / "docs" / "label-check.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"  Saved contact sheet: {out_path}")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1])
