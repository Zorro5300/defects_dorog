"""
Обучение YOLO (Ultralytics) для обнаружения дефектов дорожного покрытия.

    python train.py --data dataset/data.yaml --model yolov8s.pt --epochs 100 --batch 16

Результаты: runs/detect/road_defects/
    results.png, results.csv      - графики loss, precision, recall, mAP по эпохам
    confusion_matrix*.png         - матрица ошибок
    PR_curve.png, P_curve.png, R_curve.png, F1_curve.png
    weights/best.pt, last.pt
"""
import argparse
import os
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--model", default="yolov8s.pt",
                    help="yolov8n/s/m.pt или yolo11n/s/m.pt (предобученные веса COCO)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--optimizer", default="AdamW")  # SGD / Adam / AdamW / auto
    ap.add_argument("--device", default=None, help="0 для GPU, cpu для процессора")
    ap.add_argument("--name", default="road_defects")
    ap.add_argument("--fraction", type=float, default=1.0, help="доля обучающих данных (для быстрых тестов)")
    args = ap.parse_args()

    model = YOLO(args.model)  # transfer learning с весов COCO
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=0.01,            # итоговый lr = lr0 * lrf (cosine/linear decay)
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=3,
        patience=30,         # early stopping
        # аугментации
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        degrees=5.0, translate=0.1, scale=0.5,
        fliplr=0.5, mosaic=1.0,
        plots=True,
        device=args.device,
        name=args.name,
        seed=42,
        fraction=args.fraction,
        exist_ok=True,  # веса всегда в runs/detect/<name>/weights/best.pt
        workers=0 if os.name == "nt" else 8,
    )

    # Итоговая оценка на тестовой выборке
    best = YOLO(f"runs/detect/{args.name}/weights/best.pt")
    metrics = best.val(data=args.data, split="test", plots=True, name=f"{args.name}_test", exist_ok=True)
    print(f"mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}  "
          f"P={metrics.box.mp:.3f}  R={metrics.box.mr:.3f}")


if __name__ == "__main__":
    main()
