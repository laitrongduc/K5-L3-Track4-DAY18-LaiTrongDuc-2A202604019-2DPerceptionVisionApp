import argparse
import csv
from pathlib import Path
import sys

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import evaluate_operating_point, load_split_records
from src.keypoint_net import load_keypoint_net

CONFS = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/detector.pt")
    parser.add_argument("--kpt-weights", default="models/keypoint_net.pt")
    parser.add_argument("--imgsz", type=int, default=256)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    model = YOLO(args.weights)
    kpt_net = load_keypoint_net(args.kpt_weights) if args.kpt_weights else None
    records = load_split_records(root, "val")

    rows = []
    for c in CONFS:
        op = evaluate_operating_point(model, records, conf=c, imgsz=args.imgsz, kpt_net=kpt_net)
        rows.append(
            {
                "conf": f"{c:.2f}",
                "det_precision": round(op["det_precision"], 4),
                "det_recall": round(op["det_recall"], 4),
                "hard_neg_fp": op["hard_neg_fp"],
                "psi_mae": round(op["psi_mae"], 3),
                "over_recall": round(op["over_recall"], 4),
                "over_precision": round(op["over_precision"], 4),
                "over_f1": round(op["over_f1"], 4),
            }
        )

    out_csv = root / "docs" / "val-threshold-sweep.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("conf | DetP   | DetR   | HN_FP | PSI_MAE | OverR  | OverP  | OverF1")
    for r in rows:
        print(
            f"{r['conf']} | {r['det_precision']:.4f} | {r['det_recall']:.4f} | "
            f"{r['hard_neg_fp']:5d} | {r['psi_mae']:7.3f} | {r['over_recall']:.4f} | "
            f"{r['over_precision']:.4f} | {r['over_f1']:.4f}"
        )

    # Prefer over_recall >= 0.90, lowest hard_neg_fp, highest over_f1, then middle conf
    eligible = [r for r in rows if r["over_recall"] >= 0.90]
    pool = eligible if eligible else rows
    best = max(pool, key=lambda r: (r["over_f1"], -r["hard_neg_fp"], r["over_recall"], -abs(float(r["conf"]) - 0.40)))

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "conf.txt").write_text(f"{best['conf']}\n", encoding="utf-8")
    (models_dir / "imgsz.txt").write_text(f"{args.imgsz}\n", encoding="utf-8")
    print(f"\nSelected conf={best['conf']} -> saved to models/conf.txt (OverR={best['over_recall']:.4f}, OverP={best['over_precision']:.4f}, HN_FP={best['hard_neg_fp']})")


if __name__ == "__main__":
    main()
