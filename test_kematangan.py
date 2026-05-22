from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class DetectionResult:
    label: str
    detection_confidence: float
    ripeness_score: float
    red_ratio: float
    bbox: tuple[int, int, int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deteksi kematangan apel berbasis YOLOv8 + analisis warna merah."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    train_parser = subparsers.add_parser("train", help="Latih model YOLOv8.")
    train_parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path ke data.yaml dataset format YOLOv8.",
    )
    train_parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Bobot awal YOLOv8, misalnya yolov8n.pt atau bobot custom.",
    )
    train_parser.add_argument("--epochs", type=int, default=50)
    train_parser.add_argument("--imgsz", type=int, default=640)
    train_parser.add_argument("--batch", type=int, default=16)
    train_parser.add_argument("--project", default="runs/apple_ripeness")
    train_parser.add_argument("--name", default="train")

    predict_parser = subparsers.add_parser(
        "predict",
        help="Deteksi apel lalu tentukan kematangan dari dominasi warna merah.",
    )
    predict_parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path bobot YOLOv8 hasil training, misalnya best.pt.",
    )
    predict_parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path gambar atau folder gambar input.",
    )
    predict_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Folder hasil anotasi.",
    )
    predict_parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.90,
        help="Minimal confidence YOLO. Default 0.90.",
    )
    predict_parser.add_argument(
        "--ripe-red-thres",
        type=float,
        default=0.35,
        help="Rasio piksel merah agar dianggap matang.",
    )
    predict_parser.add_argument(
        "--half-ripe-red-thres",
        type=float,
        default=0.18,
        help="Rasio piksel merah agar dianggap setengah matang.",
    )
    predict_parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Simpan hasil numerik ke file .txt.",
    )

    return parser.parse_args()


def train_model(args: argparse.Namespace) -> None:
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )


def iter_sources(source: Path) -> Iterable[Path]:
    if source.is_file():
        yield source
        return

    supported_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() in supported_ext:
            yield path


def clamp_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (
        max(0, min(x1, width - 1)),
        max(0, min(y1, height - 1)),
        max(0, min(x2, width - 1)),
        max(0, min(y2, height - 1)),
    )


def compute_red_ratio(roi: np.ndarray) -> float:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    lower_red_1 = np.array([0, 70, 50], dtype=np.uint8)
    upper_red_1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red_2 = np.array([170, 70, 50], dtype=np.uint8)
    upper_red_2 = np.array([180, 255, 255], dtype=np.uint8)

    mask_1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
    mask_2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
    red_mask = cv2.bitwise_or(mask_1, mask_2)

    non_background = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, fruit_mask = cv2.threshold(non_background, 20, 255, cv2.THRESH_BINARY)

    fruit_pixels = int(np.count_nonzero(fruit_mask))
    if fruit_pixels == 0:
        return 0.0

    red_pixels = int(np.count_nonzero(cv2.bitwise_and(red_mask, fruit_mask)))
    return red_pixels / fruit_pixels


def classify_ripeness(
    red_ratio: float,
    ripe_red_thres: float,
    half_ripe_red_thres: float,
) -> tuple[str, float]:
    if red_ratio >= ripe_red_thres:
        score = min(1.0, red_ratio / max(ripe_red_thres, 1e-6))
        return "matang", score
    if red_ratio >= half_ripe_red_thres:
        span = max(ripe_red_thres - half_ripe_red_thres, 1e-6)
        score = 0.6 + 0.3 * ((red_ratio - half_ripe_red_thres) / span)
        return "setengah_matang", min(score, 0.89)
    score = min(0.59, 0.59 * (1.0 - red_ratio / max(half_ripe_red_thres, 1e-6)))
    return "belum_matang", max(score, 0.10)


def analyze_image(
    model: YOLO,
    image: np.ndarray,
    conf_thres: float,
    ripe_red_thres: float,
    half_ripe_red_thres: float,
) -> list[DetectionResult]:
    prediction = model.predict(image, conf=conf_thres, verbose=False)[0]
    results: list[DetectionResult] = []
    height, width = image.shape[:2]

    for box in prediction.boxes:
        detection_conf = float(box.conf.item())
        if detection_conf < conf_thres:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1, x2, y2 = clamp_bbox((x1, y1, x2, y2), width, height)
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        red_ratio = compute_red_ratio(roi)
        label, ripeness_score = classify_ripeness(
            red_ratio=red_ratio,
            ripe_red_thres=ripe_red_thres,
            half_ripe_red_thres=half_ripe_red_thres,
        )
        results.append(
            DetectionResult(
                label=label,
                detection_confidence=detection_conf,
                ripeness_score=ripeness_score,
                red_ratio=red_ratio,
                bbox=(x1, y1, x2, y2),
            )
        )

    return results


def annotate_image(image: np.ndarray, detections: list[DetectionResult]) -> np.ndarray:
    annotated = image.copy()
    color_map = {
        "matang": (0, 0, 255),
        "setengah_matang": (0, 165, 255),
        "belum_matang": (0, 255, 0),
    }

    for item in detections:
        x1, y1, x2, y2 = item.bbox
        color = color_map.get(item.label, (255, 255, 255))
        text = (
            f"{item.label} | yolo={item.detection_confidence:.2f} "
            f"| red={item.red_ratio:.2f} | score={item.ripeness_score:.2f}"
        )
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            text,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated


def save_report(
    report_path: Path,
    image_path: Path,
    detections: list[DetectionResult],
) -> None:
    lines = [f"file={image_path}"]
    if not detections:
        lines.append("result=tidak_ada_deteksi_di_atas_threshold")
    else:
        for idx, item in enumerate(detections, start=1):
            lines.append(
                " | ".join(
                    [
                        f"deteksi={idx}",
                        f"label={item.label}",
                        f"yolo_conf={item.detection_confidence:.4f}",
                        f"red_ratio={item.red_ratio:.4f}",
                        f"ripeness_score={item.ripeness_score:.4f}",
                        f"bbox={item.bbox}",
                    ]
                )
            )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def predict_images(args: argparse.Namespace) -> None:
    model = YOLO(str(args.model))
    args.output.mkdir(parents=True, exist_ok=True)

    for image_path in iter_sources(args.source):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[skip] gagal membaca {image_path}")
            continue

        detections = analyze_image(
            model=model,
            image=image,
            conf_thres=args.conf_thres,
            ripe_red_thres=args.ripe_red_thres,
            half_ripe_red_thres=args.half_ripe_red_thres,
        )

        annotated = annotate_image(image, detections)
        output_path = args.output / image_path.name
        cv2.imwrite(str(output_path), annotated)

        if args.save_txt:
            save_report(
                report_path=args.output / f"{image_path.stem}.txt",
                image_path=image_path,
                detections=detections,
            )

        print(f"[ok] {image_path} -> {output_path} | deteksi={len(detections)}")


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train_model(args)
        return

    predict_images(args)


if __name__ == "__main__":
    main()
