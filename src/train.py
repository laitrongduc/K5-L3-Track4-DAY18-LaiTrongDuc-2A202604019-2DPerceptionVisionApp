import argparse
from pathlib import Path
import time

from ultralytics import YOLO

EXPERIMENTS = {
    "base": {
        "imgsz": 256,
        "hsv_h": 0.01,
        "hsv_s": 0.1,
        "hsv_v": 0.1,
        "degrees": 0.0,
        "translate": 0.05,
        "scale": 0.1,
        "mosaic": 0.0,
        "erasing": 0.0,
        "desc": "yolo26n-pose, imgsz=256, minimal aug, fliplr=0",
    },
    "aug": {
        "imgsz": 256,
        "hsv_h": 0.015,
        "hsv_s": 0.3,
        "hsv_v": 0.45,
        "degrees": 15.0,
        "translate": 0.1,
        "scale": 0.35,
        "mosaic": 0.5,
        "erasing": 0.15,
        "desc": "yolo26n-pose, imgsz=256, domain aug (hsv+rot+scale+mosaic+erase), fliplr=0",
    },
    "aug320": {
        "imgsz": 320,
        "hsv_h": 0.015,
        "hsv_s": 0.3,
        "hsv_v": 0.45,
        "degrees": 15.0,
        "translate": 0.1,
        "scale": 0.35,
        "mosaic": 0.5,
        "erasing": 0.15,
        "desc": "yolo26n-pose, imgsz=320, domain aug, fliplr=0",
    },
    "base320": {
        "imgsz": 320,
        "hsv_h": 0.01,
        "hsv_s": 0.1,
        "hsv_v": 0.1,
        "degrees": 0.0,
        "translate": 0.05,
        "scale": 0.1,
        "mosaic": 0.0,
        "erasing": 0.0,
        "desc": "yolo26n-pose, imgsz=320, minimal aug, fliplr=0",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=list(EXPERIMENTS.keys()), default="aug")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--base-weights", default="yolo26n-pose.pt")
    args = parser.parse_args()

    cfg = EXPERIMENTS[args.exp]
    root = Path(__file__).resolve().parents[1]
    data_yaml = str((root / "dataset" / "data.yaml").resolve())

    model = YOLO(args.base_weights)
    t0 = time.perf_counter()
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=cfg["imgsz"],
        batch=args.batch,
        device="cpu",
        workers=0,
        seed=0,
        deterministic=True,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=cfg["hsv_h"],
        hsv_s=cfg["hsv_s"],
        hsv_v=cfg["hsv_v"],
        degrees=cfg["degrees"],
        translate=cfg["translate"],
        scale=cfg["scale"],
        mosaic=cfg["mosaic"],
        erasing=cfg["erasing"],
        project=str((root / "runs" / "pose").resolve()),
        name=f"exp_{args.exp}",
        exist_ok=True,
        plots=False,
    )
    elapsed = time.perf_counter() - t0
    print(f"Finished exp={args.exp} in {elapsed:.1f}s | save_dir={model.trainer.save_dir}")


if __name__ == "__main__":
    main()
