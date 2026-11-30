"""
Сравнение моделей YOLOv8 разного размера в одинаковых условиях.
Результат: model_comparison.csv и таблица для раздела 6.7 отчёта.

    python compare_models.py --data dataset/data.yaml --epochs 50 --device 0
"""
import argparse
import csv
import time
from pathlib import Path

from ultralytics import YOLO


def measure_speed(model, img_dir, n=50, imgsz=640, device=None):
    files = sorted(Path(img_dir).glob("*"))[:n]
    if not files:
        return float("nan"), float("nan")
    model.predict(str(files[0]), imgsz=imgsz, device=device, verbose=False)  # прогрев
    t0 = time.time()
    for f in files:
        model.predict(str(f), imgsz=imgsz, device=device, verbose=False)
    ms = (time.time() - t0) / len(files) * 1000
    return ms, 1000 / ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--test-images", default="dataset/images/test")
    args = ap.parse_args()

    rows = []
    for weights in args.models:
        name = "cmp_" + Path(weights).stem
        model = YOLO(weights)
        model.train(data=args.data, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                    optimizer="AdamW", lr0=0.01, patience=20, seed=42,
                    device=args.device, name=name, plots=True)
        best = YOLO(f"runs/detect/{name}/weights/best.pt")
        m = best.val(data=args.data, split="test", device=args.device, name=name + "_test")
        p, r = m.box.mp, m.box.mr
        f1 = 2 * p * r / (p + r + 1e-9)
        params = sum(x.numel() for x in best.model.parameters()) / 1e6
        ms, fps = measure_speed(best, args.test_images, imgsz=args.imgsz, device=args.device)
        rows.append({
            "model": Path(weights).stem, "params_M": round(params, 1),
            "mAP50": round(m.box.map50, 3), "mAP50-95": round(m.box.map, 3),
            "F1": round(f1, 3), "ms_per_img": round(ms, 1), "FPS": round(fps, 1),
        })

    with open("model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print("\n| Модель | Параметры, млн | mAP50 | mAP50-95 | F1 | мс/кадр | FPS |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['params_M']} | {r['mAP50']} | {r['mAP50-95']} | "
              f"{r['F1']} | {r['ms_per_img']} | {r['FPS']} |")


if __name__ == "__main__":
    main()
