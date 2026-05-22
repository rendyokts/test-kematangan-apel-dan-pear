from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import cv2
from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
RUN_ARTIFACT_DIR = BASE_DIR / "runs" / "detect" / "runs" / "apple_ripeness" / "train-6"
EVAL_BASE_DIR = BASE_DIR / "runs" / "eval"
MODEL_PATH = RUN_ARTIFACT_DIR / "weights" / "best.pt"
PREDICTION_DIR = BASE_DIR / "static" / "predictions"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMGSZ_OPTIONS = [640, 960, 1280]

_model: YOLO | None = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        _model = YOLO(str(MODEL_PATH))
    return _model


def allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXT


def parse_conf(value: str | None) -> float:
    try:
        conf = float(value) if value is not None else 0.25
    except ValueError:
        conf = 0.25
    return max(0.01, min(conf, 0.95))


def parse_imgsz(value: str | None) -> int:
    try:
        imgsz = int(value) if value is not None else 640
    except ValueError:
        imgsz = 640
    if imgsz not in IMGSZ_OPTIONS:
        imgsz = 640
    return imgsz


def latest_eval_dir() -> Path | None:
    if not EVAL_BASE_DIR.exists():
        return None
    runs = [p for p in EVAL_BASE_DIR.iterdir() if p.is_dir()]
    if not runs:
        return None
    return max(runs, key=lambda p: p.stat().st_mtime)


def load_eval_summary(eval_dir: Path | None) -> dict[str, Any] | None:
    if not eval_dir:
        return None
    summary_path = eval_dir / "summary.json"
    if not summary_path.exists():
        return None
    try:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def run_prediction_on_file(file_path: Path, output_path: Path, conf: float, imgsz: int) -> dict[str, Any]:
    model = get_model()
    img = cv2.imread(str(file_path))
    if img is None:
        return {
            "filename": file_path.name,
            "detections": [],
            "error": "Gagal membaca file gambar.",
            "result_url": None,
        }

    prediction = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
    annotated = prediction.plot()
    cv2.imwrite(str(output_path), annotated)

    detections: list[dict[str, Any]] = []
    names = model.names
    for box in prediction.boxes:
        cls_id = int(box.cls.item())
        score = float(box.conf.item())
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        detections.append(
            {
                "class_name": names.get(cls_id, str(cls_id)),
                "confidence": score,
                "bbox": (x1, y1, x2, y2),
            }
        )

    return {
        "filename": file_path.name,
        "detections": detections,
        "error": None,
        "result_url": f"/static/predictions/{output_path.name}",
        "speed": prediction.speed,
    }


def summarize_batch_results(batch_results: list[dict[str, Any]]) -> dict[str, Any]:
    success_items = [item for item in batch_results if not item.get("error")]
    class_counts: dict[str, int] = {}
    conf_sum = 0.0
    det_count = 0
    pre_sum = 0.0
    inf_sum = 0.0
    post_sum = 0.0
    speed_count = 0

    for item in success_items:
        for det in item.get("detections", []):
            class_name = det["class_name"]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            conf_sum += float(det["confidence"])
            det_count += 1

        speed = item.get("speed") or {}
        if speed:
            pre_sum += float(speed.get("preprocess", 0.0))
            inf_sum += float(speed.get("inference", 0.0))
            post_sum += float(speed.get("postprocess", 0.0))
            speed_count += 1

    class_rows = [{"name": k, "count": v} for k, v in sorted(class_counts.items(), key=lambda x: (-x[1], x[0]))]

    return {
        "images_total": len(batch_results),
        "images_success": len(success_items),
        "images_with_detection": sum(1 for item in success_items if item.get("detections")),
        "detections_total": det_count,
        "avg_confidence": (conf_sum / det_count) if det_count > 0 else 0.0,
        "per_class_counts": class_rows,
        "avg_speed_pre_ms": (pre_sum / speed_count) if speed_count > 0 else 0.0,
        "avg_speed_inf_ms": (inf_sum / speed_count) if speed_count > 0 else 0.0,
        "avg_speed_post_ms": (post_sum / speed_count) if speed_count > 0 else 0.0,
    }


def get_model_classes() -> list[str]:
    if not MODEL_PATH.exists():
        return []
    try:
        names = get_model().names
        return [str(names[i]) for i in sorted(names.keys())]
    except Exception:
        return []


def training_context() -> dict[str, Any]:
    eval_dir = latest_eval_dir()
    eval_summary = load_eval_summary(eval_dir)

    if eval_summary:
        summary = {
            "precision": eval_summary.get("precision", 0.0),
            "recall": eval_summary.get("recall", 0.0),
            "map50": eval_summary.get("map50", 0.0),
            "map5095": eval_summary.get("map5095", 0.0),
            "speed_pre": f"{eval_summary.get('speed', {}).get('preprocess', 0.0):.2f} ms",
            "speed_inf": f"{eval_summary.get('speed', {}).get('inference', 0.0):.2f} ms",
            "speed_post": f"{eval_summary.get('speed', {}).get('postprocess', 0.0):.2f} ms",
        }
        per_class = eval_summary.get("per_class", [])
    else:
        summary = {
            "precision": 0.0,
            "recall": 0.0,
            "map50": 0.0,
            "map5095": 0.0,
            "speed_pre": "0.0 ms",
            "speed_inf": "0.0 ms",
            "speed_post": "0.0 ms",
        }
        per_class = []

    artifacts = []
    if eval_dir:
        for item in [
            ("Confusion Matrix", "confusion_matrix.png", "Matriks prediksi evaluasi terbaru."),
            ("PR Curve", "BoxPR_curve.png", "Trade-off precision vs recall (evaluasi terbaru)."),
            ("F1 Curve", "BoxF1_curve.png", "F1 score pada confidence threshold (evaluasi terbaru)."),
        ]:
            path = eval_dir / item[1]
            if path.exists():
                artifacts.append({"title": item[0], "description": item[2], "url": f"/eval-artifact/{eval_dir.name}/{item[1]}"})

    notes = [
        "Metrik utama di dashboard diambil dari hasil evaluasi terbaru di runs/eval.",
        "Jika summary.json belum ada, jalankan evaluate_labeled_dataset.py sekali lagi.",
        "Pseudo-label cenderung optimistis dibanding label manual ground-truth.",
    ]

    return {
        "summary": summary,
        "per_class": per_class,
        "artifacts": artifacts,
        "notes": notes,
        "model_ready": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH.relative_to(BASE_DIR)) if MODEL_PATH.exists() else str(MODEL_PATH),
        "model_classes": get_model_classes(),
        "default_conf": 0.25,
        "default_imgsz": 640,
        "imgsz_options": IMGSZ_OPTIONS,
        "eval_run_name": eval_dir.name if eval_dir else None,
    }


@app.route("/")
def dashboard():
    context = training_context()
    context["single_result"] = None
    context["batch_results"] = []
    context["batch_summary"] = None
    context["message"] = None
    return render_template("index.html", **context)


@app.route("/predict-single", methods=["POST"])
def predict_single():
    context = training_context()
    context["batch_results"] = []
    context["batch_summary"] = None

    conf = parse_conf(request.form.get("conf"))
    imgsz = parse_imgsz(request.form.get("imgsz"))
    context["default_conf"] = conf
    context["default_imgsz"] = imgsz

    if not context["model_ready"]:
        context["single_result"] = None
        context["message"] = "Model best.pt belum ditemukan."
        return render_template("index.html", **context)

    file = request.files.get("image")
    if not file or not file.filename:
        context["single_result"] = None
        context["message"] = "Silakan pilih satu gambar terlebih dahulu."
        return render_template("index.html", **context)

    if not allowed_file(file.filename):
        context["single_result"] = None
        context["message"] = "Format file tidak didukung. Gunakan jpg/jpeg/png/bmp/webp."
        return render_template("index.html", **context)

    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = secure_filename(file.filename)
    upload_path = PREDICTION_DIR / f"single_src_{stamp}_{safe_name}"
    result_path = PREDICTION_DIR / f"single_pred_{stamp}_{safe_name}"
    file.save(upload_path)

    context["single_result"] = run_prediction_on_file(upload_path, result_path, conf=conf, imgsz=imgsz)
    context["message"] = f"Deteksi single image selesai (conf={conf:.2f}, imgsz={imgsz})."
    return render_template("index.html", **context)


@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    context = training_context()
    context["single_result"] = None

    conf = parse_conf(request.form.get("conf"))
    imgsz = parse_imgsz(request.form.get("imgsz"))
    context["default_conf"] = conf
    context["default_imgsz"] = imgsz

    if not context["model_ready"]:
        context["batch_results"] = []
        context["message"] = "Model best.pt belum ditemukan."
        return render_template("index.html", **context)

    files = request.files.getlist("images")
    valid_files = [f for f in files if f and f.filename and allowed_file(f.filename)]

    if not valid_files:
        context["batch_results"] = []
        context["message"] = "Tidak ada gambar valid. Pilih banyak file atau pilih folder gambar."
        return render_template("index.html", **context)

    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_results: list[dict[str, Any]] = []

    for idx, file in enumerate(valid_files, start=1):
        safe_name = secure_filename(Path(file.filename).name)
        upload_path = PREDICTION_DIR / f"batch_{stamp}_{idx:03d}_src_{safe_name}"
        result_path = PREDICTION_DIR / f"batch_{stamp}_{idx:03d}_pred_{safe_name}"
        file.save(upload_path)
        batch_results.append(run_prediction_on_file(upload_path, result_path, conf=conf, imgsz=imgsz))

    context["batch_results"] = batch_results
    context["batch_summary"] = summarize_batch_results(batch_results)
    context["message"] = f"Deteksi batch selesai untuk {len(batch_results)} gambar (conf={conf:.2f}, imgsz={imgsz})."
    return render_template("index.html", **context)


@app.route("/artifact/<path:filename>")
def artifact(filename: str):
    return send_from_directory(RUN_ARTIFACT_DIR, filename)


@app.route("/eval-artifact/<run_name>/<path:filename>")
def eval_artifact(run_name: str, filename: str):
    return send_from_directory(EVAL_BASE_DIR / run_name, filename)


@app.route("/health")
def health():
    if not MODEL_PATH.exists():
        return {
            "status": "warning",
            "message": "Model best.pt tidak ditemukan",
            "model_path": str(MODEL_PATH),
        }, 200
    return {"status": "ok", "model_path": str(MODEL_PATH)}, 200


if __name__ == "__main__":
    app.run(debug=True)
