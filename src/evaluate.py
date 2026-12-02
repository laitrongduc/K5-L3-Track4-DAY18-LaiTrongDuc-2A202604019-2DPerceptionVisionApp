import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import CRIT_PSI, classify_pressure, keypoints_to_psi
from src.keypoint_net import GaugeKeypointNet, load_keypoint_net, predict_crop_keypoints
from src.verify_labels import KPT_COLORS, KPT_SHORT, parse_pose_label


def box_iou(b1: list[float], b2: list[float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


def safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else 0.0


def f1_score(p: float, r: float) -> float:
    return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def load_split_records(root: Path, split: str) -> list[dict]:
    ds_root = root / "dataset"
    rows = list(csv.DictReader((ds_root / "metadata.csv").open(encoding="utf-8")))
    records = []
    for row in rows:
        if row["split"] != split:
            continue
        img_path = ds_root / row["image_path"]
        lbl_path = ds_root / row["image_path"].replace("images/", "labels/").replace(".jpg", ".txt")
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        items = parse_pose_label(lbl_path)
        true_psis = json.loads(row["true_psis"])
        gts = []
        for it, true_psi in zip(items, true_psis):
            cx, cy, bw, bh = it["box"]
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
            kpts = [(kx * w, ky * h) for kx, ky, _ in it["kpts"]]
            gts.append({"box": box, "kpts": kpts, "psi": float(true_psi)})
        records.append(
            {
                "img_path": img_path,
                "rel_path": row["image_path"],
                "station": row["station"],
                "is_hard_negative": bool(int(row["is_hard_negative"])),
                "tags": row["tags"],
                "gts": gts,
            }
        )
    return records


def evaluate_operating_point(
    model: YOLO,
    records: list[dict],
    conf: float,
    imgsz: int,
    kpt_net: GaugeKeypointNet | None = None,
    iou_thresh: float = 0.5,
    crit_psi: float = CRIT_PSI,
) -> dict:
    det_tp = det_fp = det_fn = hard_neg_fp = 0
    over_tp = over_fp = over_fn = 0
    psi_errors: list[float] = []
    latencies_ms: list[float] = []
    station_stats: dict[str, dict] = {}
    error_events: list[dict] = []

    for rec in records:
        st = rec["station"]
        if st not in station_stats:
            station_stats[st] = {
                "images": 0, "gt_gauges": 0, "det_tp": 0, "det_fp": 0, "det_fn": 0,
                "over_tp": 0, "over_fp": 0, "over_fn": 0, "psi_errors": [],
            }
        ss = station_stats[st]
        ss["images"] += 1
        ss["gt_gauges"] += len(rec["gts"])

        img = cv2.imread(str(rec["img_path"]))
        t0 = time.perf_counter()
        res = model.predict(img, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]

        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            stage1_kpts = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else [None] * len(boxes_xyxy)
            for box, cf, kpts_raw in zip(boxes_xyxy, confs, stage1_kpts):
                box_l = [float(v) for v in box]
                if kpt_net is not None:
                    kpts = predict_crop_keypoints(kpt_net, img, box_l)
                else:
                    kpts = [(float(p[0]), float(p[1])) for p in kpts_raw]
                psi, _, _ = keypoints_to_psi(kpts[0], kpts[1], kpts[2], kpts[3])
                preds.append(
                    {
                        "box": box_l,
                        "conf": float(cf),
                        "kpts": kpts,
                        "psi": float(psi),
                    }
                )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.sort(key=lambda d: d["conf"], reverse=True)

        matched_gt: set[int] = set()
        for pred in preds:
            best_i, best_iou = -1, 0.0
            for gi, gt in enumerate(rec["gts"]):
                if gi in matched_gt:
                    continue
                iou = box_iou(pred["box"], gt["box"])
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_i = gi

            pred_over = pred["psi"] >= crit_psi
            if best_i >= 0:
                matched_gt.add(best_i)
                gt = rec["gts"][best_i]
                det_tp += 1
                ss["det_tp"] += 1
                err = abs(pred["psi"] - gt["psi"])
                psi_errors.append(err)
                ss["psi_errors"].append(err)

                gt_over = gt["psi"] >= crit_psi
                if gt_over and pred_over:
                    over_tp += 1
                    ss["over_tp"] += 1
                elif not gt_over and pred_over:
                    over_fp += 1
                    ss["over_fp"] += 1
                    error_events.append(
                        {
                            "kind": "false_overpressure",
                            "severity": err + 15.0,
                            "rec": rec,
                            "preds": preds,
                            "summary": f"False OVERPRESSURE: GT={gt['psi']:.1f} PSI, Pred={pred['psi']:.1f} PSI (err={err:.1f})",
                        }
                    )
                elif gt_over and not pred_over:
                    over_fn += 1
                    ss["over_fn"] += 1
                    error_events.append(
                        {
                            "kind": "missed_overpressure",
                            "severity": err + 25.0,
                            "rec": rec,
                            "preds": preds,
                            "summary": f"Missed OVERPRESSURE: GT={gt['psi']:.1f} PSI, Pred={pred['psi']:.1f} PSI (err={err:.1f})",
                        }
                    )

                if err >= 4.0:
                    error_events.append(
                        {
                            "kind": "high_psi_error",
                            "severity": err,
                            "rec": rec,
                            "preds": preds,
                            "summary": f"High PSI error: GT={gt['psi']:.1f} PSI, Pred={pred['psi']:.1f} PSI (err={err:.1f})",
                        }
                    )
            else:
                det_fp += 1
                ss["det_fp"] += 1
                if rec["is_hard_negative"]:
                    hard_neg_fp += 1
                if pred_over:
                    over_fp += 1
                    ss["over_fp"] += 1
                error_events.append(
                    {
                        "kind": "false_positive",
                        "severity": 40.0 + pred["conf"] * 10.0,
                        "rec": rec,
                        "preds": preds,
                        "summary": f"False Positive ({'hard_neg' if rec['is_hard_negative'] else 'bg'}): conf={pred['conf']:.2f}, Pred={pred['psi']:.1f} PSI",
                    }
                )

        for gi, gt in enumerate(rec["gts"]):
            if gi not in matched_gt:
                det_fn += 1
                ss["det_fn"] += 1
                if gt["psi"] >= crit_psi:
                    over_fn += 1
                    ss["over_fn"] += 1
                error_events.append(
                    {
                        "kind": "missed_gauge",
                        "severity": 50.0 + (20.0 if gt["psi"] >= crit_psi else 0.0),
                        "rec": rec,
                        "preds": preds,
                        "summary": f"Missed gauge (FN): GT={gt['psi']:.1f} PSI ({classify_pressure(gt['psi'])})",
                    }
                )

    det_p = safe_div(det_tp, det_tp + det_fp)
    det_r = safe_div(det_tp, det_tp + det_fn)
    over_p = safe_div(over_tp, over_tp + over_fp)
    over_r = safe_div(over_tp, over_tp + over_fn)
    err_arr = np.array(psi_errors, dtype=np.float64) if psi_errors else np.array([float("nan")])

    per_station = {}
    for st, ss in sorted(station_stats.items()):
        s_errs = np.array(ss["psi_errors"], dtype=np.float64) if ss["psi_errors"] else np.array([float("nan")])
        per_station[st] = {
            "images": ss["images"],
            "gt_gauges": ss["gt_gauges"],
            "det_precision": safe_div(ss["det_tp"], ss["det_tp"] + ss["det_fp"]),
            "det_recall": safe_div(ss["det_tp"], ss["det_tp"] + ss["det_fn"]),
            "psi_mae": float(np.nanmean(s_errs)),
            "over_recall": safe_div(ss["over_tp"], ss["over_tp"] + ss["over_fn"]),
            "over_precision": safe_div(ss["over_tp"], ss["over_tp"] + ss["over_fp"]),
        }

    return {
        "conf": conf,
        "images": len(records),
        "gt_gauges": det_tp + det_fn,
        "det_tp": det_tp,
        "det_fp": det_fp,
        "det_fn": det_fn,
        "hard_neg_fp": hard_neg_fp,
        "det_precision": det_p,
        "det_recall": det_r,
        "det_f1": f1_score(det_p, det_r),
        "psi_mae": float(np.nanmean(err_arr)),
        "psi_median_ae": float(np.nanmedian(err_arr)),
        "psi_rmse": float(np.sqrt(np.nanmean(err_arr ** 2))),
        "within_5_psi": float(np.mean(err_arr <= 5.0)) if psi_errors else 0.0,
        "over_tp": over_tp,
        "over_fp": over_fp,
        "over_fn": over_fn,
        "over_precision": over_p,
        "over_recall": over_r,
        "over_f1": f1_score(over_p, over_r),
        "ms_per_img": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "per_station": per_station,
        "error_events": error_events,
    }


def _draw_panel(img: np.ndarray, items: list[dict], box_color: tuple[int, int, int], header: str) -> np.ndarray:
    vis = img.copy()
    for it in items:
        x1, y1, x2, y2 = [int(v) for v in it["box"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        pts = it["kpts"]
        cv2.line(vis, (int(pts[0][0]), int(pts[0][1])), (int(pts[3][0]), int(pts[3][1])), (255, 80, 220), 2)
        for (px, py), col, tag in zip(pts, KPT_COLORS, KPT_SHORT):
            cv2.circle(vis, (int(px), int(py)), 5, col, -1)
            cv2.putText(vis, tag, (int(px) + 5, int(py) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        lbl = f"{it['psi']:.1f} PSI" + (f" ({it['conf']:.2f})" if "conf" in it else "")
        cv2.putText(vis, lbl, (x1, max(38, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (22, 24, 28), -1)
    cv2.putText(vis, header, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1)
    return vis


def save_error_visuals(error_events: list[dict], out_dir: Path, max_errors: int = 4) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("error_*.png"):
        old.unlink()

    # Pick diverse highest-severity error events, deduplicated by image
    by_kind: dict[str, list[dict]] = {}
    for ev in sorted(error_events, key=lambda e: e["severity"], reverse=True):
        by_kind.setdefault(ev["kind"], []).append(ev)

    priority_kinds = ["missed_gauge", "false_positive", "missed_overpressure", "false_overpressure", "high_psi_error"]
    chosen: list[dict] = []
    used_paths: set[str] = set()

    for kind in priority_kinds:
        for ev in by_kind.get(kind, []):
            rel = ev["rec"]["rel_path"]
            if rel not in used_paths:
                chosen.append(ev)
                used_paths.add(rel)
                break
        if len(chosen) >= max_errors:
            break

    if len(chosen) < max_errors:
        for ev in sorted(error_events, key=lambda e: e["severity"], reverse=True):
            rel = ev["rec"]["rel_path"]
            if rel not in used_paths:
                chosen.append(ev)
                used_paths.add(rel)
            if len(chosen) >= max_errors:
                break

    saved: list[dict] = []
    for idx, ev in enumerate(chosen, start=1):
        rec = ev["rec"]
        img = cv2.imread(str(rec["img_path"]))
        left = _draw_panel(img, rec["gts"], (50, 220, 90), f"GROUND TRUTH | {rec['station']}")
        right = _draw_panel(img, ev["preds"], (40, 110, 255), f"PREDICTION | {ev['kind']}")
        pair = np.hstack([cv2.resize(left, (520, 390)), cv2.resize(right, (520, 390))])
        banner = np.full((42, pair.shape[1], 3), (28, 30, 36), dtype=np.uint8)
        caption = f"{Path(rec['rel_path']).name} | {ev['summary']} | tags: {rec['tags']}"
        cv2.putText(banner, caption[:120], (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1)
        canvas = np.vstack([banner, pair])
        out_file = out_dir / f"error_{idx:02d}_{ev['kind']}.png"
        cv2.imwrite(str(out_file), canvas)
        saved.append(
            {
                "file": out_file.name,
                "image": rec["rel_path"],
                "station": rec["station"],
                "kind": ev["kind"],
                "summary": ev["summary"],
                "tags": rec["tags"],
            }
        )
    return saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--kpt-weights", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--save-report", default=None)
    parser.add_argument("--save-errors", default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    conf = args.conf
    if conf is None:
        conf_file = root / "models" / "conf.txt"
        conf = float(conf_file.read_text(encoding="utf-8-sig").strip()) if conf_file.exists() else 0.40

    model = YOLO(args.weights)
    kpt_net = load_keypoint_net(args.kpt_weights) if args.kpt_weights else None
    data_yaml = str((root / "dataset" / "data.yaml").resolve())
    ul_metrics = model.val(data=data_yaml, split=args.split, imgsz=args.imgsz, device="cpu", workers=0, plots=False, verbose=False)

    records = load_split_records(root, args.split)
    op = evaluate_operating_point(model, records, conf=conf, imgsz=args.imgsz, kpt_net=kpt_net)

    pipeline_label = "2-Stage (YOLO26n-Pose + ResNet18-FPN-DSNT)" if kpt_net is not None else "1-Stage (YOLO26n-Pose)"
    lines = [
        f"=== Evaluation Report ({args.split.upper()}) ===",
        f"Pipeline: {pipeline_label}",
        f"Stage 1 : {args.weights}",
        f"Stage 2 : {args.kpt_weights or 'None'}",
        f"ImgSz   : {args.imgsz}",
        f"Conf    : {conf:.2f}",
        f"Images  : {op['images']} (GT gauges: {op['gt_gauges']})",
        "",
        "[Stage 1 Ultralytics mAP]",
        f"Box mAP50      : {ul_metrics.box.map50:.4f}",
        f"Box mAP50-95   : {ul_metrics.box.map:.4f}",
        f"Pose mAP50     : {ul_metrics.pose.map50:.4f}",
        f"Pose mAP50-95  : {ul_metrics.pose.map:.4f}",
        "",
        f"[End-to-End Operating Point @ conf={conf:.2f}, IoU>=0.50]",
        f"Detection      : Precision={op['det_precision']:.4f}, Recall={op['det_recall']:.4f}, F1={op['det_f1']:.4f} "
        f"(TP={op['det_tp']}, FP={op['det_fp']}, FN={op['det_fn']}, HardNeg_FP={op['hard_neg_fp']})",
        f"PSI Reading    : MAE={op['psi_mae']:.2f} PSI, MedianAE={op['psi_median_ae']:.2f} PSI, "
        f"RMSE={op['psi_rmse']:.2f} PSI, Within5PSI={op['within_5_psi'] * 100:.1f}%",
        f"Overpressure   : Recall={op['over_recall']:.4f}, Precision={op['over_precision']:.4f}, F1={op['over_f1']:.4f} "
        f"(TP={op['over_tp']}, FP={op['over_fp']}, FN={op['over_fn']})",
        f"CPU Latency    : {op['ms_per_img']:.1f} ms/image",
        "",
        "[Per-Station Breakdown]",
    ]
    for st, ss in op["per_station"].items():
        lines.append(
            f"  {st}: imgs={ss['images']}, gauges={ss['gt_gauges']}, "
            f"DetP={ss['det_precision']:.3f}, DetR={ss['det_recall']:.3f}, "
            f"PSI_MAE={ss['psi_mae']:.2f}, OverR={ss['over_recall']:.3f}, OverP={ss['over_precision']:.3f}"
        )

    if args.save_errors:
        saved = save_error_visuals(op["error_events"], Path(args.save_errors), max_errors=4)
        lines.append("")
        lines.append(f"[Exported Error Cases ({len(saved)} of {len(op['error_events'])} total error events)]")
        for item in saved:
            lines.append(f"  {item['file']} | {item['image']} | {item['summary']} | tags={item['tags']}")

    lines.append("")
    lines.append(
        f"Kết quả {args.split}: Overpressure Recall = {op['over_recall']:.3f}, "
        f"Precision = {op['over_precision']:.3f}, PSI MAE = {op['psi_mae']:.2f} PSI, "
        f"Box mAP50 = {ul_metrics.box.map50:.3f}"
    )
    report_text = "\n".join(lines) + "\n"
    print(report_text)

    if args.save_report:
        out_p = Path(args.save_report)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report_text, encoding="utf-8")


if __name__ == "__main__":
    main()
