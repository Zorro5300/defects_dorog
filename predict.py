"""
Распознавание дефектов на фото или видео (общий модуль для ноутбука, run_all.py и консоли).

    python predict.py --source photo.jpg
    python predict.py --source video.mp4 --weights runs/detect/road_defects/weights/best.pt --conf 0.3

Результат сохраняется в папку outputs/ и открывается в программе просмотра по умолчанию.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
DEFAULT_WEIGHTS = "runs/detect/road_defects/weights/best.pt"

RU = {
    "longitudinal_crack": "продольная трещина",
    "transverse_crack": "поперечная трещина",
    "alligator_crack": "сетчатая трещина",
    "pothole": "выбоина",
}


def format_counts(counts):
    if not counts:
        return "дефекты не обнаружены"
    return ", ".join(f"{RU.get(k, k)}: {v}" for k, v in counts.items())


def _safe_name(stem):
    """ASCII-имя файла: OpenCV на Windows плохо работает с кириллицей в путях."""
    s = "".join(c if (c.isascii() and (c.isalnum() or c in "-_")) else "_" for c in stem)
    return s or "file"


def _ascii_path(path):
    path = Path(path)
    if str(path).isascii():
        return path
    tmp = Path(tempfile.gettempdir()) / f"yolo_src_{int(time.time())}{path.suffix}"
    shutil.copy(path, tmp)
    return tmp


def _imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix or ".jpg", img)
    if ok:
        buf.tofile(str(path))


def predict_image(model, path, conf=0.25, out_dir="outputs", imgsz=640):
    """Возвращает (картинка с рамками BGR, путь сохранения, Counter классов, мс)."""
    img = _imread(path)
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    t0 = time.time()
    res = model.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
    ms = (time.time() - t0) * 1000
    annotated = res.plot()
    counts = Counter(model.names[int(c)] for c in res.boxes.cls)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"{_safe_name(Path(path).stem)}_result.jpg"
    _imwrite(out_path, annotated)
    return annotated, out_path, counts, ms


def predict_video(model, path, conf=0.25, out_dir="outputs", imgsz=640,
                  progress=None, n_samples=6):
    """
    Обрабатывает видео покадрово, сохраняет mp4 с рамками.
    progress(n, total) - необязательная функция для индикатора.
    Возвращает словарь с итогами.
    """
    src = _ascii_path(path)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео: {path}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = _safe_name(Path(path).stem)
    tmp_path = out / f"{name}_tmp.mp4"
    final_path = out / f"{name}_result.mp4"

    sample_idx = set(np.linspace(0, max(total - 1, 0), n_samples, dtype=int)) if total else set()
    writer = None
    total_counts, frames_with, samples = Counter(), Counter(), []
    n = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        ann = res.plot()
        if writer is None:
            h, w = ann.shape[:2]
            writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
        writer.write(ann)
        c = Counter(model.names[int(k)] for k in res.boxes.cls)
        total_counts.update(c)
        frames_with.update(c.keys())
        if n in sample_idx:
            samples.append(ann.copy())
        n += 1
        if progress and total:
            progress(n, total)
    cap.release()
    if writer is not None:
        writer.release()
    elapsed = time.time() - t0

    # Перекодируем в H.264, чтобы файл воспроизводился везде (если установлен ffmpeg)
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_path),
                            "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(final_path)])
        if r.returncode == 0:
            tmp_path.unlink(missing_ok=True)
        else:
            tmp_path.replace(final_path)
    else:
        tmp_path.replace(final_path)

    return {
        "out_path": final_path, "frames": n, "fps": n / max(elapsed, 1e-6),
        "counts": total_counts, "frames_with": frames_with, "samples": samples,
    }


def open_file(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)])
        else:
            subprocess.run(["xdg-open", str(path)])
    except Exception as e:
        print("Не удалось открыть файл автоматически:", e)


def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="путь к фото или видео")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-open", action="store_true", help="не открывать результат")
    args = ap.parse_args()

    model = YOLO(args.weights)
    src = Path(args.source)
    ext = src.suffix.lower()
    if ext in IMG_EXT:
        _, out_path, counts, ms = predict_image(model, src, args.conf)
        print(f"Найдено: {format_counts(counts)} | {ms:.0f} мс")
    elif ext in VID_EXT:
        def bar(n, t):
            print(f"\rКадр {n}/{t}", end="", flush=True)
        r = predict_video(model, src, args.conf, progress=bar)
        out_path = r["out_path"]
        print(f"\nКадров: {r['frames']}, скорость: {r['fps']:.1f} FPS")
        print("Всего обнаружений:", format_counts(r["counts"]))
        print("Кадров с дефектом:", format_counts(r["frames_with"]))
    else:
        raise SystemExit(f"Неподдерживаемый формат: {ext}")
    print("Результат сохранён:", out_path)
    if not args.no_open:
        open_file(out_path)


if __name__ == "__main__":
    main()
