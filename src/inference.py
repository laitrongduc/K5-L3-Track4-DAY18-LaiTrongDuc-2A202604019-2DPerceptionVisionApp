from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import CRIT_PSI, PSI_TO_BAR, WARN_PSI, TemporalAlertFilter, classify_pressure, keypoints_to_psi
from src.keypoint_net import load_keypoint_net, predict_crop_keypoints

STATUS_COLORS = {
    "NORMAL": (60, 200, 90),
    "WARNING": (30, 185, 245),
    "OVERPRESSURE": (40, 55, 245),
}
KPT_COLORS = [
    (255, 220, 40),
    (80, 220, 80),
    (60, 80, 255),
    (255, 80, 220),
]
KPT_TAGS = ("C", "0", "100", "T")


def load_model_config(root: Path) -> tuple[Path, Path, float, int]:
    det_weights = root / "models" / "detector.pt"
    kpt_weights = root / "models" / "keypoint_net.pt"
    conf_path = root / "models" / "conf.txt"
    imgsz_path = root / "models" / "imgsz.txt"
    conf = float(conf_path.read_text(encoding="utf-8-sig").strip()) if conf_path.exists() else 0.40
    imgsz = int(imgsz_path.read_text(encoding="utf-8-sig").strip()) if imgsz_path.exists() else 256
    return det_weights, kpt_weights, conf, imgsz


def draw_annotated_frame(
    bgr_img: np.ndarray,
    readings: list[dict],
    banner_override: tuple[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    vis = bgr_img.copy()
    h, w = vis.shape[:2]

    for idx, rd in enumerate(readings, start=1):
        x1, y1, x2, y2 = [int(v) for v in rd["bbox"]]
        color = STATUS_COLORS[rd["status"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        pts = rd["keypoints"]
        c_pt = (int(pts[0][0]), int(pts[0][1]))
        t_pt = (int(pts[3][0]), int(pts[3][1]))
        cv2.line(vis, c_pt, t_pt, (255, 80, 220), 2)
        for (px, py), kc, kt in zip(pts, KPT_COLORS, KPT_TAGS):
            cv2.circle(vis, (int(px), int(py)), 4, kc, -1)
            cv2.putText(vis, kt, (int(px) + 5, int(py) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, kc, 1)

        label = f"G{idx}: {rd['psi']:.1f} PSI ({rd['bar']:.2f} BAR) [{rd['status']}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        ly = max(36 + th, y1 - 6)
        lx = max(4, min(x1, w - tw - 10))
        cv2.rectangle(vis, (lx - 2, ly - th - 5), (lx + tw + 4, ly + 3), (20, 22, 26), -1)
        cv2.putText(vis, label, (lx, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1)

    if banner_override is not None:
        b_text, b_color = banner_override
    elif not readings:
        b_text, b_color = "GaugeWatch | No pressure gauge detected", (180, 185, 190)
    else:
        max_rd = max(readings, key=lambda r: r["psi"])
        b_color = STATUS_COLORS[max_rd["status"]]
        if max_rd["status"] == "OVERPRESSURE":
            b_text = f"OVERPRESSURE ALERT | {len(readings)} gauge(s) | Max {max_rd['psi']:.1f} PSI ({max_rd['bar']:.2f} BAR)"
        elif max_rd["status"] == "WARNING":
            b_text = f"WARNING | {len(readings)} gauge(s) | Max {max_rd['psi']:.1f} PSI ({max_rd['bar']:.2f} BAR)"
        else:
            b_text = f"NORMAL | {len(readings)} gauge(s) | Max {max_rd['psi']:.1f} PSI ({max_rd['bar']:.2f} BAR)"

    cv2.rectangle(vis, (0, 0), (w, 32), (18, 20, 24), -1)
    cv2.rectangle(vis, (0, 0), (8, 32), b_color, -1)
    cv2.putText(vis, b_text, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, b_color, 2)
    return vis


def _find_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


class H264VideoWriter:
    def __init__(self, out_path: Path | str, fps: float, size: tuple[int, int]):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h = int(size[0]), int(size[1])
        self.fps = float(fps) if fps and fps > 0 else 8.0
        self._proc: subprocess.Popen | None = None
        self._cv_writer: cv2.VideoWriter | None = None

        ffmpeg_exe = _find_ffmpeg()
        if ffmpeg_exe and self.out_path.suffix.lower() == ".mp4":
            cmd = [
                ffmpeg_exe,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.w}x{self.h}",
                "-r",
                f"{self.fps:.3f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-profile:v",
                "baseline",
                "-level",
                "3.0",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-preset",
                "fast",
                "-crf",
                "22",
                str(self.out_path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            fourcc = "VP80" if self.out_path.suffix.lower() == ".webm" else "mp4v"
            self._cv_writer = cv2.VideoWriter(str(self.out_path), cv2.VideoWriter_fourcc(*fourcc), self.fps, (self.w, self.h))

    def isOpened(self) -> bool:
        if self._proc is not None:
            return self._proc.poll() is None
        return self._cv_writer is not None and self._cv_writer.isOpened()

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.w or frame.shape[0] != self.h:
            frame = cv2.resize(frame, (self.w, self.h))
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(frame)

    def release(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            rc = self._proc.wait()
            self._proc = None
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed (code {rc}): {stderr.strip()}")
        elif self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


class GaugeInspector:
    def __init__(
        self,
        weights: Path | str | None = None,
        kpt_weights: Path | str | None = None,
        conf: float | None = None,
        imgsz: int | None = None,
    ):
        root = Path(__file__).resolve().parents[1]
        def_w, def_kw, def_c, def_sz = load_model_config(root)
        self.weights = Path(weights) if weights is not None else def_w
        self.kpt_weights = Path(kpt_weights) if kpt_weights is not None else def_kw
        self.conf = float(conf) if conf is not None else def_c
        self.imgsz = int(imgsz) if imgsz is not None else def_sz
        self.model = YOLO(str(self.weights))
        self.kpt_net = load_keypoint_net(self.kpt_weights) if self.kpt_weights.exists() else None

    def inspect_image(
        self,
        bgr_img: np.ndarray,
        conf: float | None = None,
        warn_psi: float = WARN_PSI,
        crit_psi: float = CRIT_PSI,
    ) -> tuple[np.ndarray, list[dict]]:
        use_conf = self.conf if conf is None else float(conf)
        res = self.model.predict(bgr_img, imgsz=self.imgsz, conf=use_conf, device="cpu", verbose=False)[0]
        readings: list[dict] = []

        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            stage1_kpts = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else [None] * len(boxes_xyxy)
            for box, cf, kpts_raw in zip(boxes_xyxy, confs, stage1_kpts):
                box_l = [float(v) for v in box]
                if self.kpt_net is not None:
                    kpts = predict_crop_keypoints(self.kpt_net, bgr_img, box_l)
                else:
                    kpts = [(float(p[0]), float(p[1])) for p in kpts_raw]
                psi, sweep_deg, needle_deg = keypoints_to_psi(kpts[0], kpts[1], kpts[2], kpts[3])
                status = classify_pressure(psi, warn_psi=warn_psi, crit_psi=crit_psi)
                readings.append(
                    {
                        "bbox": box_l,
                        "conf": float(cf),
                        "keypoints": kpts,
                        "psi": float(psi),
                        "bar": float(psi * PSI_TO_BAR),
                        "sweep_deg": float(sweep_deg),
                        "needle_deg": float(needle_deg),
                        "status": status,
                        "alert": status == "OVERPRESSURE",
                    }
                )
        readings.sort(key=lambda r: r["bbox"][0])
        annotated = draw_annotated_frame(bgr_img, readings)
        return annotated, readings

    def inspect_video(
        self,
        video_path: Path | str,
        out_path: Path | str,
        conf: float | None = None,
        on_frames: int = 3,
        off_frames: int = 5,
        median_window: int = 5,
        warn_psi: float = WARN_PSI,
        crit_psi: float = CRIT_PSI,
    ) -> dict:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 8.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        actual_out_p = Path(out_path)
        writer = H264VideoWriter(actual_out_p, fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot initialize video writer for {actual_out_p}")

        flt = TemporalAlertFilter(on_frames=on_frames, off_frames=off_frames, median_window=median_window)
        prev_raw_alert = False
        prev_flt_alert = False
        raw_flips = 0
        filtered_flips = 0
        raw_alert_frames = 0
        filtered_alert_frames = 0
        max_psi_seen = 0.0
        frame_idx = 0
        timeline: list[dict] = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            _, readings = self.inspect_image(frame, conf=conf, warn_psi=warn_psi, crit_psi=crit_psi)
            raw_psi = max((r["psi"] for r in readings), default=None)
            raw_alert = raw_psi is not None and raw_psi >= crit_psi
            smooth_psi, flt_alert = flt.update(raw_psi, crit_psi=crit_psi)

            if raw_psi is not None:
                max_psi_seen = max(max_psi_seen, raw_psi)
            if raw_alert:
                raw_alert_frames += 1
            if flt_alert:
                filtered_alert_frames += 1
            if frame_idx > 0 and raw_alert != prev_raw_alert:
                raw_flips += 1
            if frame_idx > 0 and flt_alert != prev_flt_alert:
                filtered_flips += 1
            prev_raw_alert = raw_alert
            prev_flt_alert = flt_alert

            if flt_alert:
                b_txt = f"OVERPRESSURE ALERT (N={on_frames}/M={off_frames}) | Smooth {smooth_psi or 0.0:.1f} PSI"
                b_col = STATUS_COLORS["OVERPRESSURE"]
            elif smooth_psi is not None and smooth_psi >= warn_psi:
                b_txt = f"WARNING | Smooth {smooth_psi:.1f} PSI (Alert OFF)"
                b_col = STATUS_COLORS["WARNING"]
            elif smooth_psi is not None:
                b_txt = f"NORMAL | Smooth {smooth_psi:.1f} PSI"
                b_col = STATUS_COLORS["NORMAL"]
            else:
                b_txt = "NO GAUGE | Holding filter state"
                b_col = (180, 185, 190)

            vis = draw_annotated_frame(frame, readings, banner_override=(b_txt, b_col))
            cv2.rectangle(vis, (0, h - 28), (w, h), (18, 20, 24), -1)
            raw_str = f"{raw_psi:.1f}" if raw_psi is not None else "--"
            sm_str = f"{smooth_psi:.1f}" if smooth_psi is not None else "--"
            foot = (
                f"F{frame_idx:03d} | Raw:{raw_str} PSI ({'ON' if raw_alert else 'off'}) | "
                f"Med{median_window}:{sm_str} PSI | Filtered:{'ALERT' if flt_alert else 'safe'} | "
                f"Flips raw={raw_flips} vs flt={filtered_flips}"
            )
            cv2.putText(vis, foot, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 238, 242), 1)
            writer.write(vis)
            timeline.append(
                {
                    "frame": frame_idx,
                    "raw_psi": raw_psi,
                    "smooth_psi": smooth_psi,
                    "raw_alert": raw_alert,
                    "filtered_alert": flt_alert,
                }
            )
            frame_idx += 1

        cap.release()
        writer.release()
        return {
            "frames": frame_idx,
            "fps": fps,
            "raw_flips": raw_flips,
            "filtered_flips": filtered_flips,
            "raw_alert_frames": raw_alert_frames,
            "filtered_alert_frames": filtered_alert_frames,
            "max_psi": max_psi_seen,
            "out_path": str(actual_out_p),
            "timeline": timeline,
        }
