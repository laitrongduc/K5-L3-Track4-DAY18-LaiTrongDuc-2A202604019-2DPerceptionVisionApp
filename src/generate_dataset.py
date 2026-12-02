import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMG_W = 640
IMG_H = 480
CANVAS_SIZE = 400
SEED = 42


@dataclass(frozen=True)
class StationSpec:
    name: str
    split: str
    num_images: int
    hard_neg_count: int
    bg_type: str
    bg_color: tuple[int, int, int]
    dial_bg: tuple[int, int, int]
    dial_fg: tuple[int, int, int]
    bezel_color: tuple[int, int, int]
    needle_style: str
    needle_color: tuple[int, int, int]
    sweep_deg: float
    size_range: tuple[int, int]
    tilt_range: float
    roll_range: float
    glare_prob: float
    glare_strength: float
    blur_prob: float
    blur_max: int
    noise_sigma: float
    gamma_range: tuple[float, float]
    smudge_prob: float
    multi_gauge_prob: float
    show_bar_ring: bool


STATIONS: list[StationSpec] = [
    StationSpec(
        "station_01", "train", 60, 6, "brushed_steel", (155, 162, 170),
        (246, 246, 242), (25, 25, 28), (115, 122, 130), "tapered", (25, 25, 30),
        270.0, (185, 285), 0.08, 8.0, 0.25, 0.30, 0.15, 3, 4.0, (0.90, 1.15), 0.05, 0.12, False,
    ),
    StationSpec(
        "station_02", "train", 60, 6, "painted_wall", (76, 114, 92),
        (244, 236, 214), (35, 30, 25), (156, 128, 72), "counterweight", (30, 28, 28),
        260.0, (175, 275), 0.10, 10.0, 0.25, 0.35, 0.15, 3, 5.0, (0.85, 1.15), 0.08, 0.15, True,
    ),
    StationSpec(
        "station_03", "train", 60, 6, "concrete", (175, 173, 168),
        (250, 250, 250), (20, 24, 30), (88, 92, 98), "thin_red", (195, 32, 32),
        270.0, (170, 280), 0.11, 10.0, 0.30, 0.35, 0.20, 3, 6.0, (0.85, 1.20), 0.10, 0.15, True,
    ),
    StationSpec(
        "station_04", "train", 60, 6, "safety_panel", (198, 164, 52),
        (225, 228, 232), (20, 20, 22), (55, 58, 64), "sword", (22, 24, 28),
        280.0, (180, 275), 0.09, 9.0, 0.25, 0.30, 0.15, 3, 5.0, (0.88, 1.15), 0.10, 0.15, False,
    ),
    StationSpec(
        "station_05", "train", 60, 6, "blue_frame", (52, 82, 118),
        (224, 238, 248), (18, 26, 38), (140, 148, 156), "counterweight", (180, 28, 28),
        270.0, (165, 265), 0.10, 10.0, 0.35, 0.40, 0.20, 3, 6.0, (0.82, 1.18), 0.10, 0.25, False,
    ),
    StationSpec(
        "station_06", "train", 60, 6, "lab_tile", (205, 212, 215),
        (38, 42, 48), (235, 238, 242), (125, 130, 136), "tapered", (235, 72, 48),
        250.0, (170, 275), 0.10, 11.0, 0.30, 0.38, 0.20, 5, 7.0, (0.80, 1.15), 0.12, 0.15, False,
    ),
    StationSpec(
        "station_07", "val", 40, 4, "rust_rack", (118, 84, 64),
        (242, 238, 224), (28, 25, 22), (170, 136, 74), "counterweight", (32, 32, 36),
        265.0, (160, 265), 0.12, 12.0, 0.45, 0.45, 0.20, 5, 7.0, (0.78, 1.18), 0.18, 0.15, True,
    ),
    StationSpec(
        "station_08", "val", 40, 4, "basement", (78, 82, 86),
        (46, 52, 60), (236, 240, 245), (102, 108, 115), "sword", (245, 198, 52),
        275.0, (150, 255), 0.12, 12.0, 0.35, 0.42, 0.25, 5, 10.0, (0.65, 1.05), 0.18, 0.25, False,
    ),
    StationSpec(
        "station_09", "test", 40, 4, "outdoor_steel", (134, 146, 158),
        (32, 36, 42), (225, 230, 235), (72, 78, 85), "slim_white", (235, 235, 230),
        255.0, (140, 250), 0.19, 16.0, 0.72, 0.65, 0.30, 5, 10.0, (0.72, 1.35), 0.45, 0.15, False,
    ),
    StationSpec(
        "station_10", "test", 40, 4, "turbine_dark", (54, 58, 65),
        (42, 44, 50), (228, 225, 220), (88, 76, 68), "thin_red", (210, 48, 42),
        240.0, (112, 220), 0.16, 15.0, 0.45, 0.50, 0.50, 7, 15.0, (0.52, 0.90), 0.32, 0.35, True,
    ),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if size not in FONT_CACHE:
        FONT_CACHE[size] = _load_font(size)
    return FONT_CACHE[size]


def make_background(spec: StationSpec, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    bgr_color = (spec.bg_color[2], spec.bg_color[1], spec.bg_color[0])
    base = np.full((IMG_H, IMG_W, 3), bgr_color, dtype=np.float32)
    jitter = np_rng.uniform(-12, 12, size=(1, 1, 3)).astype(np.float32)
    base = np.clip(base + jitter, 15, 240)

    if spec.bg_type == "brushed_steel":
        streak = np_rng.normal(0, 8.0, size=(IMG_H, 1, 1)).astype(np.float32)
        fine = np_rng.normal(0, 3.5, size=(IMG_H, IMG_W, 1)).astype(np.float32)
        base += streak + fine
    elif spec.bg_type in ("concrete", "basement", "turbine_dark"):
        coarse = cv2.resize(
            np_rng.normal(0, 16.0, size=(IMG_H // 8, IMG_W // 8, 1)).astype(np.float32),
            (IMG_W, IMG_H),
            interpolation=cv2.INTER_LINEAR,
        )[..., None]
        fine = np_rng.normal(0, 6.0, size=(IMG_H, IMG_W, 1)).astype(np.float32)
        base += coarse + fine
    elif spec.bg_type == "rust_rack":
        patches = cv2.resize(
            np_rng.normal(0, 16.0, size=(IMG_H // 12, IMG_W // 12, 1)).astype(np.float32),
            (IMG_W, IMG_H),
            interpolation=cv2.INTER_LINEAR,
        )[..., None]
        base += patches * np.array([0.45, 0.75, 1.25], dtype=np.float32)
    else:
        fine = np_rng.normal(0, 4.5, size=(IMG_H, IMG_W, 1)).astype(np.float32)
        base += fine

    # Directional lighting gradient across panel
    gx = np.linspace(-1.0, 1.0, IMG_W, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, IMG_H, dtype=np.float32)[:, None]
    ang = rng.uniform(0, 2 * math.pi)
    grad = (gx * math.cos(ang) + gy * math.sin(ang)) * rng.uniform(12.0, 28.0)
    base += grad[..., None]

    img = np.clip(base, 0, 255).astype(np.uint8)

    if spec.bg_type == "lab_tile":
        step = 64
        for x in range(rng.randint(0, step), IMG_W, step):
            cv2.line(img, (x, 0), (x, IMG_H), (165, 172, 176), 2)
        for y in range(rng.randint(0, step), IMG_H, step):
            cv2.line(img, (0, y), (IMG_W, y), (165, 172, 176), 2)
    elif spec.bg_type == "safety_panel":
        stripe_y = rng.choice([25, IMG_H - 35])
        for sx in range(-60, IMG_W + 60, 48):
            pts = np.array(
                [[sx, stripe_y], [sx + 24, stripe_y], [sx + 10, stripe_y + 22], [sx - 14, stripe_y + 22]],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [pts], (35, 35, 38))
    elif spec.bg_type in ("brushed_steel", "outdoor_steel", "blue_frame"):
        seam_x = rng.randint(80, IMG_W - 80)
        cv2.line(img, (seam_x, 0), (seam_x, IMG_H), (45, 48, 52), 2)
        for ry in range(40, IMG_H, 90):
            cv2.circle(img, (seam_x - 14, ry), 4, (70, 74, 78), -1)
            cv2.circle(img, (seam_x + 14, ry), 4, (70, 74, 78), -1)

    # Background industrial pipe
    if rng.random() < 0.75:
        vertical = rng.random() < 0.55
        pipe_w = rng.randint(18, 36)
        pipe_col = tuple(int(np.clip(c * 0.72 + rng.randint(-15, 25), 25, 220)) for c in bgr_color)
        if vertical:
            px = rng.randint(40, IMG_W - 40)
            cv2.rectangle(img, (px - pipe_w // 2, 0), (px + pipe_w // 2, IMG_H), pipe_col, -1)
            cv2.line(img, (px - pipe_w // 4, 0), (px - pipe_w // 4, IMG_H), tuple(min(255, c + 35) for c in pipe_col), 3)
        else:
            py = rng.randint(40, IMG_H - 40)
            cv2.rectangle(img, (0, py - pipe_w // 2), (IMG_W, py + pipe_w // 2), pipe_col, -1)
            cv2.line(img, (0, py - pipe_w // 4), (IMG_W, py - pipe_w // 4), tuple(min(255, c + 35) for c in pipe_col), 3)

    return img


def draw_distractor(img: np.ndarray, rng: random.Random, cx: int, cy: int, radius: int) -> None:
    kind = rng.choice(["flange", "valve", "decal"])
    if kind == "flange":
        cv2.circle(img, (cx + 4, cy + 5), radius, (30, 32, 35), -1)
        cv2.circle(img, (cx, cy), radius, (118, 124, 130), -1)
        cv2.circle(img, (cx, cy), int(radius * 0.72), (82, 86, 92), 3)
        cv2.circle(img, (cx, cy), int(radius * 0.45), (52, 56, 62), -1)
        bolts = rng.choice([6, 8])
        for i in range(bolts):
            a = 2 * math.pi * i / bolts + rng.uniform(-0.1, 0.1)
            bx = int(cx + radius * 0.84 * math.cos(a))
            by = int(cy + radius * 0.84 * math.sin(a))
            cv2.circle(img, (bx, by), max(4, radius // 11), (165, 170, 175), -1)
            cv2.circle(img, (bx, by), max(4, radius // 11), (45, 48, 52), 1)
    elif kind == "valve":
        col = rng.choice([(175, 42, 38), (38, 92, 168), (195, 148, 35)])
        cv2.circle(img, (cx + 4, cy + 5), radius, (28, 30, 32), max(6, radius // 7))
        cv2.circle(img, (cx, cy), radius, col, max(6, radius // 7))
        spokes = rng.choice([4, 5])
        base_a = rng.uniform(0, math.pi)
        for i in range(spokes):
            a = base_a + 2 * math.pi * i / spokes
            x2 = int(cx + radius * math.cos(a))
            y2 = int(cy + radius * math.sin(a))
            cv2.line(img, (cx, cy), (x2, y2), col, max(4, radius // 11))
        cv2.circle(img, (cx, cy), max(8, radius // 5), (90, 94, 100), -1)
    else:
        bg_c = rng.choice([(220, 185, 40), (205, 58, 52), (48, 118, 178)])
        cv2.circle(img, (cx, cy), radius, bg_c, -1)
        cv2.circle(img, (cx, cy), int(radius * 0.86), (242, 242, 240), 4)
        cv2.circle(img, (cx, cy), int(radius * 0.52), (35, 38, 42), 3)
        cv2.line(
            img,
            (int(cx - radius * 0.55), int(cy - radius * 0.55)),
            (int(cx + radius * 0.55), int(cy + radius * 0.55)),
            (242, 242, 240),
            max(3, radius // 14),
        )


def render_gauge_canvas(
    spec: StationSpec,
    psi: float,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = CANVAS_SIZE
    cx, cy = s / 2.0, s / 2.0
    r_bezel = 176.0
    r_face = 154.0
    r_tick_outer = 140.0
    r_tick_major = 118.0
    r_tick_minor = 128.0
    r_label = 96.0
    r_tip = 130.0

    sweep = spec.sweep_deg + rng.uniform(-4.0, 4.0)
    start_deg = 90.0 + (360.0 - sweep) / 2.0
    end_deg = start_deg + sweep
    tip_deg = start_deg + (psi / 100.0) * sweep

    pil_img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil_img)

    # Bottom threaded stem (drawn first, behind bezel)
    stem_col = tuple(int(np.clip(c * 0.85, 25, 220)) for c in spec.bezel_color)
    draw.rectangle([cx - 18, cy + r_bezel - 10, cx + 18, s - 4], fill=(*stem_col, 255), outline=(40, 42, 46, 255), width=2)

    # Outer bezel with metallic rim shading
    bezel_hi = tuple(min(255, int(c * 1.25 + 15)) for c in spec.bezel_color)
    bezel_lo = tuple(max(0, int(c * 0.65)) for c in spec.bezel_color)
    draw.ellipse([cx - r_bezel, cy - r_bezel, cx + r_bezel, cy + r_bezel], fill=(*spec.bezel_color, 255), outline=(*bezel_lo, 255), width=4)
    draw.arc([cx - r_bezel + 4, cy - r_bezel + 4, cx + r_bezel - 4, cy + r_bezel - 4], start=190, end=350, fill=(*bezel_hi, 255), width=5)

    # Recessed dial face
    draw.ellipse([cx - r_face - 3, cy - r_face - 3, cx + r_face + 3, cy + r_face + 3], fill=(*bezel_lo, 255))
    draw.ellipse([cx - r_face, cy - r_face, cx + r_face, cy + r_face], fill=(*spec.dial_bg, 255))

    # Colored zone arcs (WARNING 65-80, OVERPRESSURE 80-100)
    arc_r = r_tick_outer + 3
    arc_box = [cx - arc_r, cy - arc_r, cx + arc_r, cy + arc_r]
    a_warn0 = start_deg + 0.65 * sweep
    a_crit0 = start_deg + 0.80 * sweep
    draw.arc(arc_box, start=start_deg, end=a_warn0, fill=(52, 152, 86, 220), width=7)
    draw.arc(arc_box, start=a_warn0, end=a_crit0, fill=(224, 168, 32, 235), width=8)
    draw.arc(arc_box, start=a_crit0, end=end_deg, fill=(212, 42, 38, 245), width=10)

    if spec.show_bar_ring:
        bar_r = 66.0
        bar_box = [cx - bar_r, cy - bar_r, cx + bar_r, cy + bar_r]
        draw.arc(bar_box, start=start_deg, end=end_deg, fill=(68, 128, 185, 190), width=2)

    # Tick marks (0..100 step 2)
    for val in range(0, 101, 2):
        ang = math.radians(start_deg + (val / 100.0) * sweep)
        ca, sa = math.cos(ang), math.sin(ang)
        is_major = (val % 10 == 0)
        r_in = r_tick_major if is_major else r_tick_minor
        w_tick = 4 if val in (0, 100) else (3 if is_major else 1)
        tick_col = (212, 42, 38, 255) if val >= 80 else (*spec.dial_fg, 255)
        draw.line(
            [cx + r_in * ca, cy + r_in * sa, cx + r_tick_outer * ca, cy + r_tick_outer * sa],
            fill=tick_col,
            width=w_tick,
        )

    # Scale numbers
    font_num = get_font(17)
    step_label = 20 if sweep < 255 else 10
    for val in range(0, 101, step_label):
        ang = math.radians(start_deg + (val / 100.0) * sweep)
        tx = cx + r_label * math.cos(ang)
        ty = cy + r_label * math.sin(ang)
        txt = str(val)
        bbox = draw.textbbox((0, 0), txt, font=font_num)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        col = (212, 42, 38, 255) if val >= 80 else (*spec.dial_fg, 255)
        draw.text((tx - tw / 2, ty - th / 2 - 1), txt, fill=col, font=font_num)

    # Unit text
    font_unit = get_font(16)
    u_txt = "PSI"
    ub = draw.textbbox((0, 0), u_txt, font=font_unit)
    draw.text((cx - (ub[2] - ub[0]) / 2, cy + 44), u_txt, fill=(*spec.dial_fg, 230), font=font_unit)

    # Stop pin near 0 PSI
    pin_ang = math.radians(start_deg - 6.0)
    px, py = cx + 114 * math.cos(pin_ang), cy + 114 * math.sin(pin_ang)
    draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(*spec.dial_fg, 255))

    # Needle rendering
    trad = math.radians(tip_deg)
    ux, uy = math.cos(trad), math.sin(trad)
    nx, ny = -uy, ux
    tip_pt = (cx + r_tip * ux, cy + r_tip * uy)

    # Needle subtle shadow
    sh_dx, sh_dy = 3.0, 4.0
    draw.line(
        [cx - 24 * ux + sh_dx, cy - 24 * uy + sh_dy, tip_pt[0] + sh_dx, tip_pt[1] + sh_dy],
        fill=(0, 0, 0, 75),
        width=6,
    )

    nc = (*spec.needle_color, 255)
    if spec.needle_style == "tapered":
        poly = [
            tip_pt,
            (cx - 24 * ux + 6.5 * nx, cy - 24 * uy + 6.5 * ny),
            (cx - 28 * ux, cy - 28 * uy),
            (cx - 24 * ux - 6.5 * nx, cy - 24 * uy - 6.5 * ny),
        ]
        draw.polygon(poly, fill=nc)
    elif spec.needle_style == "counterweight":
        poly = [
            tip_pt,
            (cx + 8 * ux + 4.5 * nx, cy + 8 * uy + 4.5 * ny),
            (cx - 42 * ux + 8.5 * nx, cy - 42 * uy + 8.5 * ny),
            (cx - 42 * ux - 8.5 * nx, cy - 42 * uy - 8.5 * ny),
            (cx + 8 * ux - 4.5 * nx, cy + 8 * uy - 4.5 * ny),
        ]
        draw.polygon(poly, fill=nc)
        cwx, cwy = cx - 34 * ux, cy - 34 * uy
        draw.ellipse([cwx - 11, cwy - 11, cwx + 11, cwy + 11], fill=nc)
    elif spec.needle_style == "sword":
        poly = [
            tip_pt,
            (cx + 95 * ux + 5.5 * nx, cy + 95 * uy + 5.5 * ny),
            (cx - 20 * ux + 7.5 * nx, cy - 20 * uy + 7.5 * ny),
            (cx - 20 * ux - 7.5 * nx, cy - 20 * uy - 7.5 * ny),
            (cx + 95 * ux - 5.5 * nx, cy + 95 * uy - 5.5 * ny),
        ]
        draw.polygon(poly, fill=nc)
    elif spec.needle_style == "thin_red":
        draw.line([cx - 26 * ux, cy - 26 * uy, tip_pt[0], tip_pt[1]], fill=nc, width=4)
    else:  # slim_white
        draw.line([cx - 22 * ux, cy - 22 * uy, tip_pt[0], tip_pt[1]], fill=nc, width=3)

    # Center hub cap
    hub_r = 14.0 if spec.needle_style != "slim_white" else 10.0
    draw.ellipse([cx - hub_r, cy - hub_r, cx + hub_r, cy + hub_r], fill=(48, 52, 58, 255), outline=(180, 185, 190, 255), width=2)
    draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(165, 170, 176, 255))

    # Optional glass smudge / water blotch on dial cover
    if rng.random() < spec.smudge_prob:
        sx = cx + rng.uniform(-90, 90)
        sy = cy + rng.uniform(-90, 90)
        sr = rng.uniform(18, 44)
        sm_col = (210, 215, 218, rng.randint(95, 165)) if rng.random() < 0.6 else (75, 62, 48, rng.randint(100, 170))
        draw.ellipse([sx - sr, sy - sr * 0.75, sx + sr, sy + sr * 0.75], fill=sm_col)

    # Diagonal glass glare streak inside bezel
    if rng.random() < spec.glare_prob:
        glare_overlay = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glare_overlay)
        offset = rng.uniform(-75, 75)
        width_g = rng.uniform(28, 72)
        alpha_g = int(255 * spec.glare_strength * rng.uniform(0.55, 1.0))
        poly_g = [
            (offset - width_g, 0),
            (offset + width_g, 0),
            (s + offset + width_g, s),
            (s + offset - width_g, s),
        ]
        gd.polygon(poly_g, fill=(255, 255, 252, min(220, alpha_g)))
        mask = Image.new("L", (s, s), 0)
        ImageDraw.Draw(mask).ellipse([cx - r_face, cy - r_face, cx + r_face, cy + r_face], fill=255)
        glare_overlay.putalpha(Image.composite(glare_overlay.getchannel("A"), Image.new("L", (s, s), 0), mask))
        pil_img = Image.alpha_composite(pil_img, glare_overlay)

    rgba = np.array(pil_img, dtype=np.uint8)
    # Convert RGB->BGR while keeping A
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)

    # Exact canonical keypoints: [center, scale_min, scale_max, tip]
    r_scale_kp = (r_tick_outer + r_tick_major) / 2.0
    kpts = np.array(
        [
            [cx, cy],
            [cx + r_scale_kp * math.cos(math.radians(start_deg)), cy + r_scale_kp * math.sin(math.radians(start_deg))],
            [cx + r_scale_kp * math.cos(math.radians(end_deg)), cy + r_scale_kp * math.sin(math.radians(end_deg))],
            [tip_pt[0], tip_pt[1]],
        ],
        dtype=np.float32,
    )
    rim_angles = np.linspace(0, 2 * math.pi, 36, endpoint=False)
    rim_pts = np.stack([cx + r_bezel * np.cos(rim_angles), cy + r_bezel * np.sin(rim_angles)], axis=1).astype(np.float32)
    return bgra, kpts, rim_pts


def sample_psi(rng: random.Random) -> float:
    bucket = rng.random()
    if bucket < 0.45:
        return round(rng.uniform(3.0, 63.5), 2)
    if bucket < 0.65:
        return round(rng.uniform(65.0, 79.0), 2)
    return round(rng.uniform(80.5, 98.5), 2)


def place_gauge_on_scene(
    scene: np.ndarray,
    spec: StationSpec,
    psi: float,
    center_xy: tuple[float, float],
    target_size: float,
    rng: random.Random,
) -> tuple[list[float], list[str]] | None:
    bgra, kpts, rim_pts = render_gauge_canvas(spec, psi, rng)
    s = float(CANVAS_SIZE)
    src_quad = np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float32)

    half = target_size / 2.0
    roll = math.radians(rng.uniform(-spec.roll_range, spec.roll_range))
    cr, sr = math.cos(roll), math.sin(roll)
    base_corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]], dtype=np.float32)
    rot_corners = np.empty_like(base_corners)
    rot_corners[:, 0] = base_corners[:, 0] * cr - base_corners[:, 1] * sr
    rot_corners[:, 1] = base_corners[:, 0] * sr + base_corners[:, 1] * cr

    # Perspective jitter on quad corners
    tilt = spec.tilt_range * target_size
    jitter = np.array(
        [[rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt)] for _ in range(4)],
        dtype=np.float32,
    )
    dst_quad = rot_corners + jitter + np.array(center_xy, dtype=np.float32)

    H = cv2.getPerspectiveTransform(src_quad, dst_quad)
    kpts_t = cv2.perspectiveTransform(kpts.reshape(-1, 1, 2), H).reshape(-1, 2)
    rim_t = cv2.perspectiveTransform(rim_pts.reshape(-1, 1, 2), H).reshape(-1, 2)

    x1, y1 = float(rim_t[:, 0].min()), float(rim_t[:, 1].min())
    x2, y2 = float(rim_t[:, 0].max()), float(rim_t[:, 1].max())
    if x1 < 8 or y1 < 8 or x2 > IMG_W - 8 or y2 > IMG_H - 8:
        return None
    if np.any(kpts_t[:, 0] < 6) or np.any(kpts_t[:, 0] > IMG_W - 6):
        return None
    if np.any(kpts_t[:, 1] < 6) or np.any(kpts_t[:, 1] > IMG_H - 6):
        return None

    warped = cv2.warpPerspective(
        bgra, H, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
    )
    alpha = warped[:, :, 3:4].astype(np.float32) / 255.0

    # Drop shadow
    sh = np.roll(alpha, shift=(6, 5), axis=(0, 1))
    sh = cv2.GaussianBlur(sh, (11, 11), 0)[..., None] * 0.38
    scene_f = scene.astype(np.float32)
    scene_f = scene_f * (1.0 - sh)
    scene_f = scene_f * (1.0 - alpha) + warped[:, :, :3].astype(np.float32) * alpha
    scene[:] = np.clip(scene_f, 0, 255).astype(np.uint8)

    cx_n = ((x1 + x2) / 2.0) / IMG_W
    cy_n = ((y1 + y2) / 2.0) / IMG_H
    bw_n = (x2 - x1) / IMG_W
    bh_n = (y2 - y1) / IMG_H
    label = [0, cx_n, cy_n, bw_n, bh_n]
    for kx, ky in kpts_t:
        label.extend([float(kx / IMG_W), float(ky / IMG_H), 2])

    tags = []
    if target_size < 145:
        tags.append("small")
    if spec.tilt_range >= 0.15:
        tags.append("steep_tilt")
    return label, tags


def apply_camera_effects(
    img: np.ndarray,
    spec: StationSpec,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    tags: list[str] = []
    out = img.copy()

    # Motion / defocus blur
    if rng.random() < spec.blur_prob:
        k = rng.choice(list(range(3, spec.blur_max + 1, 2)))
        if rng.random() < 0.5:
            out = cv2.GaussianBlur(out, (k, k), 0)
        else:
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            out = cv2.filter2D(out, -1, kernel)
        tags.append("blur")

    # Gamma lighting / low light
    gamma = rng.uniform(*spec.gamma_range)
    if gamma < 0.72:
        tags.append("low_light")
    lut = np.array([np.clip(((i / 255.0) ** (1.0 / gamma)) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(out, lut)

    # Sensor noise
    if spec.noise_sigma > 0:
        sigma = spec.noise_sigma * rng.uniform(0.6, 1.35)
        noise = np_rng.normal(0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if sigma >= 11.0:
            tags.append("high_noise")

    return out, tags


def format_yolo_pose_line(vals: list[float]) -> str:
    cls_id = int(vals[0])
    box = [f"{v:.6f}" for v in vals[1:5]]
    kpts = []
    for i in range(5, len(vals), 3):
        kpts.append(f"{vals[i]:.6f} {vals[i+1]:.6f} {int(vals[i+2])}")
    return f"{cls_id} " + " ".join(box) + " " + " ".join(kpts)


def generate_all(root: Path, seed: int = SEED) -> None:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    ds_root = root / "dataset"

    for split in ("train", "val", "test"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    meta_rows = []
    counts = {"train": 0, "val": 0, "test": 0}
    gauge_counts = {"train": 0, "val": 0, "test": 0}
    over_counts = {"train": 0, "val": 0, "test": 0}

    for spec in STATIONS:
        neg_indices = set(rng.sample(range(spec.num_images), spec.hard_neg_count))
        for idx in range(spec.num_images):
            scene = make_background(spec, rng, np_rng)
            is_neg = idx in neg_indices
            labels: list[list[float]] = []
            true_psis: list[float] = []
            tags: set[str] = set()

            if is_neg:
                tags.add("hard_negative")
                n_dist = rng.randint(1, 2)
                for d_i in range(n_dist):
                    dr = rng.randint(45, 95)
                    dx = rng.randint(dr + 25, IMG_W - dr - 25)
                    dy = rng.randint(dr + 25, IMG_H - dr - 25)
                    draw_distractor(scene, rng, dx, dy, dr)
            else:
                want_two = rng.random() < spec.multi_gauge_prob
                if want_two:
                    tags.add("multi_gauge")
                    sz1 = rng.uniform(spec.size_range[0], min(spec.size_range[1], 215))
                    sz2 = rng.uniform(spec.size_range[0], min(spec.size_range[1], 215))
                    centers = [
                        (rng.uniform(135, 225), rng.uniform(155, IMG_H - 155)),
                        (rng.uniform(IMG_W - 225, IMG_W - 135), rng.uniform(155, IMG_H - 155)),
                    ]
                    sizes = [sz1, sz2]
                else:
                    sz = rng.uniform(*spec.size_range)
                    margin = int(sz * 0.62) + 20
                    cx = rng.uniform(margin, IMG_W - margin)
                    cy = rng.uniform(margin, IMG_H - margin)
                    centers = [(cx, cy)]
                    sizes = [sz]
                    if rng.random() < 0.35:
                        dr = rng.randint(36, 62)
                        dx = 85 if cx > IMG_W / 2 else IMG_W - 85
                        dy = rng.randint(85, IMG_H - 85)
                        draw_distractor(scene, rng, dx, dy, dr)
                        tags.add("with_distractor")

                for c_xy, sz in zip(centers, sizes):
                    psi = sample_psi(rng)
                    placed = None
                    for attempt in range(8):
                        scale_try = sz * (0.94 ** attempt)
                        placed = place_gauge_on_scene(scene, spec, psi, c_xy, scale_try, rng)
                        if placed is not None:
                            break
                    if placed is not None:
                        lbl, gtags = placed
                        labels.append(lbl)
                        true_psis.append(psi)
                        tags.update(gtags)
                        if psi >= 80.0:
                            over_counts[spec.split] += 1

            if spec.glare_prob >= 0.45:
                tags.add("glare_station")
            if spec.smudge_prob >= 0.30:
                tags.add("occluded_station")

            scene, cam_tags = apply_camera_effects(scene, spec, rng, np_rng)
            tags.update(cam_tags)

            stem = f"{spec.name}_{idx:04d}"
            img_rel = f"images/{spec.split}/{stem}.jpg"
            lbl_rel = f"labels/{spec.split}/{stem}.txt"
            cv2.imwrite(str(ds_root / img_rel), scene, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            lbl_lines = [format_yolo_pose_line(v) for v in labels]
            (ds_root / lbl_rel).write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

            counts[spec.split] += 1
            gauge_counts[spec.split] += len(labels)
            meta_rows.append(
                {
                    "image_path": img_rel,
                    "split": spec.split,
                    "station": spec.name,
                    "num_gauges": len(labels),
                    "is_hard_negative": int(is_neg),
                    "true_psis": json.dumps(true_psis),
                    "tags": ";".join(sorted(tags)),
                }
            )

    yaml_text = (
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "kpt_shape: [4, 3]\n"
        "names:\n"
        "  0: pressure_gauge\n"
    )
    (ds_root / "data.yaml").write_text(yaml_text, encoding="utf-8")

    with (ds_root / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "split", "station", "num_gauges", "is_hard_negative", "true_psis", "tags"],
        )
        writer.writeheader()
        writer.writerows(meta_rows)

    print("Dataset generated:")
    for sp in ("train", "val", "test"):
        print(f"  {sp:<5} | images={counts[sp]:3d} | gauges={gauge_counts[sp]:3d} | overpressure={over_counts[sp]:3d}")


if __name__ == "__main__":
    generate_all(Path(__file__).resolve().parents[1])
