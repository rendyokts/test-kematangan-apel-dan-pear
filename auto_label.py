from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-label YOLO format dari folder gambar tanpa label.")
    parser.add_argument("--source", type=Path, required=True, help="Folder gambar tanpa label.")
    parser.add_argument("--model", type=Path, required=True, help="Path best.pt model.")
    parser.add_argument("--out", type=Path, default=Path("dataset_pseudo_labeled"), help="Output dataset folder.")
    parser.add_argument("--conf", type=float, default=0.10, help="Confidence threshold pseudo-label.")
    parser.add_argument("--imgsz", type=int, default=960, help="Image size inferensi.")
    return parser.parse_args()


def iter_images(folder: Path):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
            yield p


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    out = args.out.resolve()

    if not source.exists() or not source.is_dir():
        raise SystemExit(f"Source folder tidak valid: {source}")
    if not args.model.exists():
        raise SystemExit(f"Model tidak ditemukan: {args.model}")

    images_dir = out / "images"
    labels_dir = out / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.model))

    image_paths = list(iter_images(source))
    if not image_paths:
        raise SystemExit("Tidak ada gambar ditemukan di source.")

    for idx, img_path in enumerate(image_paths, start=1):
        target_img = images_dir / img_path.name
        if not target_img.exists():
            shutil.copy2(img_path, target_img)

        result = model.predict(str(img_path), conf=args.conf, imgsz=args.imgsz, verbose=False)[0]

        label_path = labels_dir / f"{img_path.stem}.txt"
        lines: list[str] = []
        for box in result.boxes:
            cls_id = int(box.cls.item())
            x, y, w, h = box.xywhn[0].tolist()
            lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if idx % 25 == 0 or idx == len(image_paths):
            print(f"[{idx}/{len(image_paths)}] {img_path.name} -> {len(lines)} box")

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {out}",
                "train: images",
                "val: images",
                "names:",
                "  0: overripe_apple",
                "  1: overripe_pear",
                "  2: ripe_apple",
                "  3: ripe_pear",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("\nSelesai auto-label.")
    print(f"Dataset pseudo-label: {out}")
    print(f"Data yaml: {data_yaml}")


if __name__ == "__main__":
    main()
