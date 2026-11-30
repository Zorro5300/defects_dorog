"""
Оценка обученной модели: Precision, Recall, F1, AP по классам, mAP,
а также построение PR-кривых и вычисление AUC (площадь под PR-кривой).

    python evaluate.py --weights runs/detect/road_defects/weights/best.pt --data dataset/data.yaml

Примечание: в задачах детекции классическая ROC-кривая не определена (нет "отрицательных"
примеров как таковых), поэтому вместо ROC/AUC используют PR-кривую и AP = AUC(PR).
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    model = YOLO(args.weights)
    m = model.val(data=args.data, split=args.split, plots=True)
    box = m.box
    names = model.names

    print(f"\n{'Класс':<22}{'P':>8}{'R':>8}{'F1':>8}{'AP50':>8}{'AP50-95':>9}")
    for i, c in enumerate(box.ap_class_index):
        p, r = box.p[i], box.r[i]
        f1 = 2 * p * r / (p + r + 1e-9)
        print(f"{names[c]:<22}{p:8.3f}{r:8.3f}{f1:8.3f}{box.ap50[i]:8.3f}{box.ap[i]:9.3f}")
    f1_all = 2 * box.mp * box.mr / (box.mp + box.mr + 1e-9)
    print(f"{'ВСЕ':<22}{box.mp:8.3f}{box.mr:8.3f}{f1_all:8.3f}{box.map50:8.3f}{box.map:9.3f}")

    # PR-кривые и AUC
    px = np.linspace(0, 1, 1000)
    plt.figure(figsize=(7, 5))
    for i, c in enumerate(box.ap_class_index):
        recall = px
        precision = box.curves_results[0][1][i]  # Precision(Recall) для класса
        auc = np.trapz(precision, recall)
        plt.plot(recall, precision, label=f"{names[c]} (AUC={auc:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR-кривые по классам")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("pr_curves_auc.png", dpi=150)
    print("Сохранено: pr_curves_auc.png")


if __name__ == "__main__":
    main()
