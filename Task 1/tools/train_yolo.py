"""Fine-tune a nano YOLO detector and export it for edge deployment.

Why fine-tune instead of using the COCO-pretrained model directly? COCO has no
"bottle cap" or "matchbox" class and was never shown a top-down conveyor. Starting
from pretrained weights (transfer learning) means a few hundred labelled frames
are enough: the network already knows edges/shapes, it only learns OUR objects.

Augmentations that matter for this task (Ultralytics defaults + a few tweaks):
  hsv_v / hsv_s   brightness & saturation jitter -> robust to light changes
  mosaic          4 images stitched -> many touching/partially visible objects
  fliplr          belt can run either way
  degrees=0       the camera is fixed; no need for rotation

Usage:
  python tools/train_yolo.py --data data/yolo_sim/data.yaml --epochs 30
Outputs weights/best.pt and weights/best.onnx (ONNX runs on CPU/edge runtimes without PyTorch).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained nano model to start from")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu", help="cpu, or 0 for the first CUDA GPU")
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.model)
    res = model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                      hsv_v=0.6, hsv_s=0.6, fliplr=0.5, degrees=0, patience=10,
                      project="runs", name="conveyor", exist_ok=True, plots=True, verbose=False)
    best = Path(res.save_dir) / "weights" / "best.pt"
    Path("weights").mkdir(exist_ok=True)
    shutil.copy(best, "weights/best.pt")
    metrics = YOLO("weights/best.pt").val(data=a.data, imgsz=a.imgsz, device=a.device, verbose=False)
    print(f"[val] mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f} "
          f"P={metrics.box.mp:.3f} R={metrics.box.mr:.3f}")
    YOLO("weights/best.pt").export(format="onnx", imgsz=a.imgsz)
    print("[export] weights/best.pt + weights/best.onnx")


if __name__ == "__main__":
    main()
