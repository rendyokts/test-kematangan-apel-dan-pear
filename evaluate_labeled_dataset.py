from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi dataset berlabel YOLO untuk generate confusion matrix/PR/F1.")
    parser.add_argument("--data", type=Path, required=True, help="Path data.yaml dataset berlabel.")
    parser.add_argument("--model", type=Path, required=True, help="Path best.pt model.")
    parser.add_argument("--imgsz", type=int, default=960, help="Image size evaluasi.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size evaluasi.")
    parser.add_argument("--project", default="runs/eval", help="Folder project output evaluasi.")
    parser.add_argument("--name", default="pseudo_label_eval", help="Nama run evaluasi.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise SystemExit(f"data.yaml tidak ditemukan: {args.data}")
    if not args.model.exists():
        raise SystemExit(f"model tidak ditemukan: {args.model}")

    model = YOLO(str(args.model))
    metrics = model.val(
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        split="val",
        project=args.project,
        name=args.name,
    )

    save_dir = Path(metrics.save_dir)
    names = model.names
    cls_maps50 = metrics.box.maps
    per_class = []
    for idx, map5095 in enumerate(cls_maps50):
        per_class.append(
            {
                "class_id": idx,
                "name": str(names.get(idx, idx)),
                "map50": None,
                "map5095": float(map5095),
            }
        )

    summary = {
        "images": int(metrics.nt_per_image.shape[0]) if hasattr(metrics, "nt_per_image") else None,
        "instances": int(sum(metrics.nt_per_class)) if hasattr(metrics, "nt_per_class") else None,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map5095": float(metrics.box.map),
        "speed": metrics.speed,
        "per_class": per_class,
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nEvaluasi selesai.")
    print(f"Output: {save_dir}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print("Artifacts penting:")
    print(f"- {save_dir / 'confusion_matrix.png'}")
    print(f"- {save_dir / 'BoxPR_curve.png'}")
    print(f"- {save_dir / 'BoxF1_curve.png'}")


if __name__ == "__main__":
    main()
