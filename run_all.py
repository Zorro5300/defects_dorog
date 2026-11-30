"""
Запуск всего пайплайна одной командой: данные -> обучение -> оценка -> распознавание.

Полный запуск:
    python run_all.py --images RDD2022/Czech/train/images --xmls RDD2022/Czech/train/annotations/xmls

Быстрая проверка, что всё работает (3 эпохи, маленькая модель, 10% данных):
    python run_all.py --images ... --xmls ... --quick

Только демонстрация на уже обученной модели:
    python run_all.py --skip-train
    python run_all.py --skip-train --source photo.jpg

В конце, если --source не указан, откроется окно выбора фото/видео.
"""
import argparse
import subprocess
import sys
from pathlib import Path

PY = sys.executable


def step(title, cmd):
    print(f"\n{'=' * 70}\n>>> {title}\n{'=' * 70}")
    subprocess.run([PY] + cmd, check=True)


def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Выберите фото или видео",
            filetypes=[("Фото и видео", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv"),
                       ("Все файлы", "*.*")])
        root.destroy()
        return path
    except Exception:
        return input("Путь к фото/видео (Enter - пропустить): ").strip().strip('"')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="папка с изображениями RDD2022")
    ap.add_argument("--xmls", help="папка с XML-разметкой RDD2022")
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 для GPU, cpu для процессора")
    ap.add_argument("--name", default="road_defects")
    ap.add_argument("--source", help="фото или видео для финальной проверки")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--quick", action="store_true", help="быстрая проверка пайплайна")
    ap.add_argument("--skip-prepare", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--gui", action="store_true", help="в конце открыть окно app.py")
    args = ap.parse_args()

    if args.quick:
        args.epochs, args.model = 3, "yolov8n.pt"

    data = Path(args.data)
    weights = f"runs/detect/{args.name}/weights/best.pt"

    # 1. Подготовка данных
    if not args.skip_prepare and not data.exists():
        if not (args.images and args.xmls):
            sys.exit("Нет датасета. Укажите --images и --xmls (или подготовьте dataset/data.yaml).")
        step("1/4 Подготовка датасета",
             ["prepare_dataset.py", "--images", args.images, "--xmls", args.xmls,
              "--out", str(data.parent)])
    else:
        print("1/4 Датасет уже готов - пропускаю.")

    # 2. Обучение
    if not args.skip_train:
        cmd = ["train.py", "--data", str(data), "--model", args.model,
               "--epochs", str(args.epochs), "--batch", str(args.batch), "--name", args.name]
        if args.device is not None:
            cmd += ["--device", str(args.device)]
        if args.quick:
            cmd += ["--fraction", "0.1"]
        step("2/4 Обучение YOLO", cmd)
    else:
        print("2/4 Обучение пропущено.")

    # 3. Оценка
    if not args.skip_eval:
        try:
            step("3/4 Оценка качества", ["evaluate.py", "--weights", weights, "--data", str(data)])
        except subprocess.CalledProcessError:
            print("Оценка завершилась ошибкой - продолжаю (метрики есть в runs/detect/).")
    else:
        print("3/4 Оценка пропущена.")

    # 4. Распознавание
    if not Path(weights).exists():
        sys.exit(f"Не найдены веса {weights}. Сначала выполните обучение.")
    if args.gui:
        step("4/4 Запуск приложения", ["app.py"])
        return
    source = args.source or pick_file()
    if source:
        step("4/4 Распознавание", ["predict.py", "--source", source,
                                   "--weights", weights, "--conf", str(args.conf)])
    else:
        print("Файл не выбран. Запустите позже: python predict.py --source <файл> или python app.py")


if __name__ == "__main__":
    main()
