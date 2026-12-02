import argparse
from pathlib import Path
import sys
import uuid

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.geometry import CRIT_PSI, WARN_PSI
from src.inference import GaugeInspector


def format_readings_text(readings: list[dict], crit_psi: float) -> str:
    if not readings:
        return "Không phát hiện đồng hồ áp suất trong ảnh."
    lines = []
    any_alert = False
    for idx, rd in enumerate(readings, start=1):
        if rd["alert"]:
            any_alert = True
        lines.append(
            f"Đồng hồ #{idx}: {rd['psi']:.1f} PSI ({rd['bar']:.2f} BAR) | "
            f"Trạng thái: {rd['status']} | conf={rd['conf']:.2f}"
        )
    header = (
        f"CẢNH BÁO QUÁ ÁP (>= {crit_psi:.0f} PSI)!"
        if any_alert
        else f"Ổn định / Chưa vượt ngưỡng quá áp ({crit_psi:.0f} PSI)."
    )
    return header + "\n" + "\n".join(lines)


def build_ui(inspector: GaugeInspector):
    import gradio as gr

    root = Path(__file__).resolve().parents[1]
    test_dir = root / "dataset" / "images" / "test"
    sample_images = [str(p) for p in sorted(test_dir.glob("*.jpg"))[:4]] if test_dir.exists() else []
    sample_video = root / "docs" / "demo" / "inspection_input.mp4"

    def run_image(rgb_img: np.ndarray | None, conf: float, warn_psi: float, crit_psi: float):
        if rgb_img is None:
            return None, "Hãy chọn một ảnh đồng hồ áp suất."
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        out_bgr, readings = inspector.inspect_image(bgr, conf=conf, warn_psi=warn_psi, crit_psi=crit_psi)
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        return out_rgb, format_readings_text(readings, crit_psi)

    def run_video(video_path: str | dict | None, conf: float, on_n: int, off_m: int, med_w: int, crit_psi: float):
        if isinstance(video_path, dict):
            video_path = video_path.get("video") or video_path.get("path")
        if not video_path:
            return None, "Hãy tải lên một video (.mp4 hoặc .webm)."
        out_dir = root / "runs" / "gradio_outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"gaugewatch_{uuid.uuid4().hex[:8]}.mp4"
        stats = inspector.inspect_video(
            video_path,
            out_file,
            conf=conf,
            on_frames=int(on_n),
            off_frames=int(off_m),
            median_window=int(med_w),
            crit_psi=crit_psi,
        )
        msg = (
            f"Đã xử lý {stats['frames']} khung hình ({stats['fps']:.1f} fps)\n"
            f"Áp suất đỉnh ghi nhận: {stats['max_psi']:.1f} PSI\n"
            f"Số lần bật/tắt cảnh báo — Thô (từng frame): {stats['raw_flips']} | "
            f"Sau lọc (N={int(on_n)}, M={int(off_m)}): {stats['filtered_flips']}\n"
            f"Số khung hình báo quá áp — Thô: {stats['raw_alert_frames']} | Sau lọc: {stats['filtered_alert_frames']}"
        )
        return stats["out_path"], msg

    with gr.Blocks(title="GaugeWatch — Đọc đồng hồ áp suất & cảnh báo quá áp") as demo:
        gr.Markdown(
            "# GaugeWatch — Đọc đồng hồ áp suất kim & cảnh báo quá áp\n"
            "Model YOLO-Pose tìm 4 điểm chuẩn (`center`, `0 PSI`, `100 PSI`, `tip`), tính góc thuận chiều kim đồng hồ ra PSI/Bar và lọc cảnh báo quá áp."
        )
        with gr.Tab("Kiểm tra ảnh đơn"):
            with gr.Row():
                with gr.Column():
                    in_img = gr.Image(type="numpy", label="Ảnh đầu vào")
                    conf_sl = gr.Slider(0.10, 0.90, value=inspector.conf, step=0.05, label="Ngưỡng confidence")
                    warn_sl = gr.Slider(40.0, 90.0, value=WARN_PSI, step=1.0, label="Ngưỡng WARNING (PSI)")
                    crit_sl = gr.Slider(50.0, 98.0, value=CRIT_PSI, step=1.0, label="Ngưỡng OVERPRESSURE (PSI)")
                    btn_img = gr.Button("Phân tích ảnh", variant="primary")
                with gr.Column():
                    out_img = gr.Image(type="numpy", label="Kết quả đọc chỉ số")
                    out_txt = gr.Textbox(lines=6, label="Quyết định và chỉ số")
            btn_img.click(run_image, [in_img, conf_sl, warn_sl, crit_sl], [out_img, out_txt])
            if sample_images:
                gr.Examples(
                    examples=[[p, inspector.conf, WARN_PSI, CRIT_PSI] for p in sample_images],
                    inputs=[in_img, conf_sl, warn_sl, crit_sl],
                )

        with gr.Tab("Giám sát video chống nhấp nháy"):
            with gr.Row():
                with gr.Column():
                    in_vid = gr.Video(label="Video tuần tra đầu vào (.webm / .mp4)")
                    v_conf = gr.Slider(0.10, 0.90, value=inspector.conf, step=0.05, label="Ngưỡng confidence")
                    on_sl = gr.Slider(1, 8, value=3, step=1, label="Bật cảnh báo sau N frame liên tiếp")
                    off_sl = gr.Slider(1, 10, value=5, step=1, label="Tắt cảnh báo sau M frame liên tiếp")
                    med_sl = gr.Slider(1, 9, value=5, step=2, label="Cửa sổ trung vị PSI (frames)")
                    v_crit = gr.Slider(50.0, 98.0, value=CRIT_PSI, step=1.0, label="Ngưỡng quá áp (PSI)")
                    btn_vid = gr.Button("Chạy giám sát video", variant="primary")
                with gr.Column():
                    out_vid = gr.Video(label="Video đã gắn HUD cảnh báo")
                    out_vtxt = gr.Textbox(lines=6, label="Thống kê chống nhấp nháy")
            btn_vid.click(run_video, [in_vid, v_conf, on_sl, off_sl, med_sl, v_crit], [out_vid, out_vtxt])
            if sample_video.exists():
                gr.Examples(
                    examples=[[str(sample_video), inspector.conf, 3, 5, 5, CRIT_PSI]],
                    inputs=[in_vid, v_conf, on_sl, off_sl, med_sl, v_crit],
                )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="Run CLI inspection on a single image")
    parser.add_argument("--video", default=None, help="Run CLI video inspection with anti-flicker filter")
    parser.add_argument("--out", default=None, help="Output file path for CLI mode")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--warn-psi", type=float, default=WARN_PSI)
    parser.add_argument("--crit-psi", type=float, default=CRIT_PSI)
    parser.add_argument("--on-frames", type=int, default=3)
    parser.add_argument("--off-frames", type=int, default=5)
    parser.add_argument("--median-window", type=int, default=5)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    inspector = GaugeInspector(weights=args.weights, conf=args.conf)

    if args.image:
        bgr = cv2.imread(args.image)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {args.image}")
        annotated, readings = inspector.inspect_image(
            bgr, conf=args.conf, warn_psi=args.warn_psi, crit_psi=args.crit_psi
        )
        print(format_readings_text(readings, args.crit_psi))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.out, annotated)
            print(f"Saved annotated image to {args.out}")
        return

    if args.video:
        out_path = args.out or "runs/video_out.mp4"
        stats = inspector.inspect_video(
            args.video,
            out_path,
            conf=args.conf,
            on_frames=args.on_frames,
            off_frames=args.off_frames,
            median_window=args.median_window,
            warn_psi=args.warn_psi,
            crit_psi=args.crit_psi,
        )
        print(
            f"Processed {stats['frames']} frames | Max PSI={stats['max_psi']:.1f} | "
            f"Raw flips={stats['raw_flips']} -> Filtered flips={stats['filtered_flips']} | "
            f"Alert frames: raw={stats['raw_alert_frames']} vs filtered={stats['filtered_alert_frames']}"
        )
        print(f"Saved annotated video to {stats['out_path']}")
        return

    demo = build_ui(inspector)
    demo.launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
