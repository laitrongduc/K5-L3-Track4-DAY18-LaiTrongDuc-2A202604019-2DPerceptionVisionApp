from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

CROP_SIZE = 128
HEATMAP_SIZE = 32
PAD_RATIO = 0.12
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_gauge_square(
    bgr_img: np.ndarray,
    box_xyxy: list[float] | tuple[float, ...],
    pad_ratio: float = PAD_RATIO,
    out_size: int = CROP_SIZE,
    shift_frac: tuple[float, float] = (0.0, 0.0),
    scale_mult: float = 1.0,
) -> tuple[np.ndarray, dict]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)
    cx = (x1 + x2) * 0.5 + shift_frac[0] * bw
    cy = (y1 + y2) * 0.5 + shift_frac[1] * bh
    side = max(bw, bh) * (1.0 + 2.0 * pad_ratio) * scale_mult
    x0 = cx - side * 0.5
    y0 = cy - side * 0.5

    s = out_size / side
    mat = np.array([[s, 0.0, -x0 * s], [0.0, s, -y0 * s]], dtype=np.float32)
    crop = cv2.warpAffine(
        bgr_img,
        mat,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return crop, {"x0": x0, "y0": y0, "side": side, "out_size": out_size}


def project_points_to_crop(pts_xy: list[tuple[float, float]] | np.ndarray, meta: dict) -> np.ndarray:
    arr = np.asarray(pts_xy, dtype=np.float32)
    out = np.empty_like(arr)
    out[:, 0] = (arr[:, 0] - meta["x0"]) / meta["side"]
    out[:, 1] = (arr[:, 1] - meta["y0"]) / meta["side"]
    return out


def unproject_points_from_crop(pts_norm: np.ndarray, meta: dict) -> list[tuple[float, float]]:
    out = []
    for nx, ny in pts_norm:
        out.append((float(meta["x0"] + nx * meta["side"]), float(meta["y0"] + ny * meta["side"])))
    return out


def crop_to_tensor(crop_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(rgb.transpose(2, 0, 1))


class GaugeKeypointNet(nn.Module):
    def __init__(self, num_kpts: int = 4, pretrained: bool = False):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.dec3 = nn.Sequential(
            nn.Conv2d(256 + 128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(64, num_kpts, kernel_size=1)

        lin = (torch.arange(HEATMAP_SIZE, dtype=torch.float32) + 0.5) / HEATMAP_SIZE
        self.register_buffer("grid_x", lin.view(1, 1, 1, HEATMAP_SIZE))
        self.register_buffer("grid_y", lin.view(1, 1, HEATMAP_SIZE, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.stem(x)
        f1 = self.layer1(s)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)

        u3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, f2], dim=1))
        u2 = F.interpolate(d3, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, f1], dim=1))
        logits = self.head(d2)

        b, k, h, w = logits.shape
        probs = F.softmax(logits.view(b, k, -1), dim=-1).view(b, k, h, w)
        px = (probs * self.grid_x).sum(dim=(2, 3))
        py = (probs * self.grid_y).sum(dim=(2, 3))
        coords = torch.stack([px, py], dim=-1)
        return coords, probs


def dsnt_loss(
    pred_coords: torch.Tensor,
    pred_probs: torch.Tensor,
    target_coords: torch.Tensor,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
) -> torch.Tensor:
    kpt_w = torch.tensor([1.0, 1.0, 1.0, 2.5], device=pred_coords.device)
    coord_loss = (
        F.smooth_l1_loss(pred_coords, target_coords, beta=0.02, reduction="none") * kpt_w.view(1, 4, 1)
    ).mean()

    tx = target_coords[..., 0].unsqueeze(-1).unsqueeze(-1)
    ty = target_coords[..., 1].unsqueeze(-1).unsqueeze(-1)
    sigma = 1.5 / HEATMAP_SIZE
    gauss = torch.exp(-((grid_x - tx) ** 2 + (grid_y - ty) ** 2) / (2.0 * sigma * sigma))
    target_probs = gauss / gauss.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)

    kl = (
        target_probs * (torch.log(target_probs.clamp_min(1e-8)) - torch.log(pred_probs.clamp_min(1e-8)))
    ).sum(dim=(2, 3))
    kl_loss = (kl * kpt_w.view(1, 4)).mean()
    return 5.0 * coord_loss + 0.25 * kl_loss


def load_keypoint_net(weights_path: Path | str) -> GaugeKeypointNet:
    net = GaugeKeypointNet(num_kpts=4, pretrained=False)
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    return net


@torch.no_grad()
def predict_crop_keypoints(
    net: GaugeKeypointNet,
    bgr_img: np.ndarray,
    box_xyxy: list[float] | tuple[float, ...],
) -> list[tuple[float, float]]:
    crop, meta = crop_gauge_square(bgr_img, box_xyxy)
    tensor = crop_to_tensor(crop).unsqueeze(0)
    coords, _ = net(tensor)
    pts_norm = coords[0].cpu().numpy()
    return unproject_points_from_crop(pts_norm, meta)
