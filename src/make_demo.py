import csv
import json
import math
from pathlib import Path
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generate_dataset import (
    IMG_H,
    IMG_W,
    StationSpec,
    apply_camera_effects,
    get_font,
    make_background,
    place_gauge_on_scene,
)
from src.inference import GaugeInspector, H264VideoWriter


DEMO_STATION = StationSpec(
    "demo_boiler", "test", 1, 0, "brushed_steel", (128, 136, 144),
    (244, 242, 234), (24, 26, 30), (105, 112, 120), "counterweight", (28, 30, 34),
    270.0, (230, 230), 0.04, 3.0, 0.0, 0.0, 0.0, 3, 4.0, (0.95, 1.0), 0.0, 0.0, True,
)


def make_title_slide(title: str, subtitle: str, bullets: list[str], size: tuple[int, int] = (640, 480)) -> np.ndarray:
    img = Image.new("RGB", size, (22, 26, 34))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size[0], 10], fill=(42, 165, 125))
    draw.text((40, 62), title, fill=(245, 248, 250), font=get_font(30))
    draw.text((40, 114), subtitle, fill=(130, 215, 185), font=get_font(19))
    draw.line([(40, 158), (size[0] - 40, 158)], fill=(65, 74, 88), width=2)
    y = 186
    for b in bullets:
        draw.text((48, y), f"- {b}", fill=(220, 226, 234), font=get_font(17))
        y += 42
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def add_section_tag(bgr: np.ndarray, text: str, accent: tuple[int, int, int] = (45, 180, 130)) -> np.ndarray:
    out = bgr.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, h - 30), (w, h), (18, 20, 24), -1)
    cv2.rectangle(out, (0, h - 30), (8, h), accent, -1)
    cv2.putText(out, text, (16, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (242, 244, 246), 1)
    return out


def generate_inspection_video(out_video: Path, n_frames: int = 72, fps: float = 8.0) -> None:
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    base_bg = make_background(DEMO_STATION, rng, np_rng)
    writer = H264VideoWriter(out_video, fps, (IMG_W, IMG_H))

    for i in range(n_frames):
        # Smooth pressure ramp: normal -> warning -> overpressure -> normal
        if i < 18:
            psi = 42.0 + i * 1.2
        elif i < 30:
            psi = 63.6 + (i - 18) * 1.5
        elif i < 54:
            psi = 83.0 + 6.5 * math.sin((i - 30) * 0.25)
        else:
            psi = max(46.0, 84.0 - (i - 54) * 2.3)

        # Single-frame spike at frame 10 (should be suppressed by N=3 hysteresis)
        if i == 10:
            psi = 86.0

        scene = base_bg.copy()
        cx = 320.0 + 10.0 * math.sin(i * 0.18)
        cy = 240.0 + 6.0 * math.cos(i * 0.14)

        # Brief heavy glare / occlusion at frames 39 and 46 (M=5 filter keeps alert stable)
        frame_spec = DEMO_STATION
        if i in (39, 46):
            frame_spec = StationSpec(
                **{**DEMO_STATION.__dict__, "glare_prob": 1.0, "glare_strength": 0.92, "blur_prob": 1.0, "blur_max": 9}
            )
            psi_draw = 52.0 if i == 46 else psi
        else:
            psi_draw = psi

        frame_rng = random.Random(10000 + i)
        place_gauge_on_scene(scene, frame_spec, psi_draw, (cx, cy), 232.0, frame_rng)
        if i == 39:
            # Simulates momentary hand/pipe occlusion across gauge
            cv2.rectangle(scene, (210, 120), (430, 360), (42, 46, 52), -1)
        scene, _ = apply_camera_effects(scene, frame_spec, frame_rng, np_rng)
        writer.write(scene)

    writer.release()


def pick_test_showcase(root: Path) -> dict[str, Path]:
    ds_root = root / "dataset"
    rows = [r for r in csv.DictReader((ds_root / "metadata.csv").open(encoding="utf-8")) if r["split"] == "test"]
    picks: dict[str, Path] = {}
    for r in rows:
        psis = json.loads(r["true_psis"])
        p = ds_root / r["image_path"]
        if "normal" not in picks and len(psis) == 1 and psis[0] < 60:
            picks["normal"] = p
        elif "overpressure" not in picks and len(psis) >= 1 and max(psis) >= 84 and r["station"] == "station_09":
            picks["overpressure"] = p
        elif "multi" not in picks and len(psis) >= 2 and r["station"] == "station_10":
            picks["multi"] = p
        elif "hard_neg" not in picks and int(r["is_hard_negative"]) == 1:
            picks["hard_neg"] = p
    return picks


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    demo_dir = root / "docs" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    inspector = GaugeInspector()

    # 1. Generate and process synthetic inspection video (H.264 Baseline yuv420p MP4)
    in_vid = demo_dir / "inspection_input.mp4"
    out_vid = Path("/tmp/gaugewatch_demo_out.mp4")
    generate_inspection_video(in_vid)
    stats = inspector.inspect_video(in_vid, out_vid, on_frames=3, off_frames=5, median_window=5)
    print(
        f"Demo video stats: frames={stats['frames']}, max_psi={stats['max_psi']:.1f}, "
        f"raw_flips={stats['raw_flips']} -> filtered_flips={stats['filtered_flips']}"
    )

    # 2. Build 2x2 app preview PNG on test samples
    picks = pick_test_showcase(root)
    preview_tiles = []
    for label, key in [
        ("Normal reading (unseen test)", "normal"),
        ("Overpressure + glare (station_09)", "overpressure"),
        ("Multi-gauge low-light (station_10)", "multi"),
        ("Hard negative distractor (0 gauges)", "hard_neg"),
    ]:
        if key in picks:
            im = cv2.imread(str(picks[key]))
            ann, _ = inspector.inspect_image(im)
            ann = add_section_tag(ann, label)
            preview_tiles.append(cv2.resize(ann, (480, 360)))
    if len(preview_tiles) == 4:
        grid = np.vstack([np.hstack(preview_tiles[:2]), np.hstack(preview_tiles[2:4])])
        cv2.imwrite(str(demo_dir / "app-preview.png"), grid)
        print(f"Saved {demo_dir / 'app-preview.png'}")

    # 3. Assemble 4-act animated GIF (< 8 MB)
    gif_frames_rgb: list[Image.Image] = []
    gif_durations: list[int] = []
    gif_size = (600, 450)

    def push_bgr(bgr: np.ndarray, duration_ms: int) -> None:
        resized = cv2.resize(bgr, gif_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        gif_frames_rgb.append(Image.fromarray(rgb).quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        gif_durations.append(duration_ms)

    intro = make_title_slide(
        "GaugeWatch",
        "Analog Pressure Gauge Reader & Overpressure Alert",
        [
            "Task: YOLO26n-Pose (bbox + 4 keypoints) -> PSI / BAR",
            "Alert rule: >= 80 PSI with Med5 + Hysteresis (N=3, M=5)",
            "Video: raw flips reduced from "
            f"{stats['raw_flips']} to {stats['filtered_flips']} under glare/occlusion",
            "Includes hard unseen test stations & real failure case",
        ],
    )
    push_bgr(intro, 2400)

    cap = cv2.VideoCapture(str(out_vid))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % 2 == 0:
            push_bgr(frame, 180)
        idx += 1
    cap.release()

    for key, tag in [
        ("overpressure", "Hard test case: backlit glare + dark dial (station_09)"),
        ("multi", "Hard test case: 2 gauges + low light + noise (station_10)"),
        ("hard_neg", "Hard negative: circular distractor ignored cleanly"),
    ]:
        if key in picks:
            im = cv2.imread(str(picks[key]))
            ann, _ = inspector.inspect_image(im)
            push_bgr(add_section_tag(ann, tag, (35, 160, 235)), 1600)

    err_files = sorted((root / "docs" / "errors").glob("error_*.png"))
    if err_files:
        err_im = cv2.imread(str(err_files[0]))
        h_e, w_e = err_im.shape[:2]
        canvas = np.full((480, 640, 3), (22, 24, 30), dtype=np.uint8)
        scale = min(620 / w_e, 390 / h_e)
        nw, nh = int(w_e * scale), int(h_e * scale)
        res = cv2.resize(err_im, (nw, nh), interpolation=cv2.INTER_AREA)
        y0 = 46 + (390 - nh) // 2
        x0 = (640 - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = res
        cv2.putText(canvas, "REAL TEST FAILURE CASE (see REPORT.md Section 4)", (24, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (90, 120, 255), 2)
        canvas = add_section_tag(canvas, f"Honest error analysis: {err_files[0].name}", (55, 75, 245))
        push_bgr(canvas, 2800)

    gif_path = root / "docs" / "demo.gif"
    gif_frames_rgb[0].save(
        str(gif_path),
        save_all=True,
        append_images=gif_frames_rgb[1:],
        duration=gif_durations,
        loop=0,
        optimize=True,
    )
    size_mb = gif_path.stat().st_size / (1024 * 1024)
    print(f"Saved {gif_path} ({len(gif_frames_rgb)} frames, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
