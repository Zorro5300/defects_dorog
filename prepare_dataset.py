"""
Конвертация датасета с разметкой Pascal VOC (XML) в формат YOLO + разбиение train/val/test.
Подходит для RDD2022 и для любых своих данных в формате VOC (LabelImg, CVAT, Roboflow).

    python prepare_dataset.py --images папка/с/фото --xmls папка/с/xml --out dataset
(картинки и XML могут лежать в одной папке - тогда укажите её в обоих параметрах)

Классы:
  - если в XML есть коды RDD2022 (D00, D10, D20, D40) - используются они (4 класса):
        D00 - продольная трещина, D10 - поперечная трещина,
        D20 - сетчатая трещина,   D40 - выбоина (яма); остальные коды игнорируются;
  - иначе классы берутся автоматически из названий в XML (от 2 до 8 классов).
"""
import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

RDD = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}
RDD_NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def xml_class_names(xml_path):
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return []
    return [o.findtext("name", "").strip() for o in root.findall("object")]


def image_size(img_path, root):
    size = root.find("size")
    try:
        w, h = float(size.find("width").text), float(size.find("height").text)
        if w > 0 and h > 0:
            return w, h
    except (AttributeError, TypeError, ValueError):
        pass
    import cv2
    import numpy as np
    img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return 0.0, 0.0
    return float(img.shape[1]), float(img.shape[0])


def voc_to_yolo(xml_path, img_path, mapping):
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return []
    w, h = image_size(img_path, root)
    if w <= 0 or h <= 0:
        return []
    lines = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        if name not in mapping:
            continue
        bb = obj.find("bndbox")
        x1, y1 = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
        x2, y2 = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        if bw <= 0 or bh <= 0:
            continue
        xc, yc = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        lines.append(f"{mapping[name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--xmls", required=True)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-empty", action="store_true",
                    help="оставлять изображения без дефектов (фоновые)")
    args = ap.parse_args()

    images, xmls, out = Path(args.images), Path(args.xmls), Path(args.out)

    pairs = []
    for img in sorted(images.iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        xml = xmls / (img.stem + ".xml")
        if xml.exists():
            pairs.append((img, xml))
    if not pairs:
        raise SystemExit(f"Не найдено пар 'картинка + XML' (искал в {images} и {xmls}). "
                         "Имена XML должны совпадать с именами картинок.")

    # Определяем классы
    found = Counter()
    for _, xml in pairs:
        found.update(xml_class_names(xml))
    print(f"Пар картинка+XML: {len(pairs)}")
    print("Названия классов в XML:", dict(found))

    if any(n in RDD for n in found):
        mapping, names = RDD, RDD_NAMES
        ignored = {n: c for n, c in found.items() if n not in RDD}
        print("Режим RDD2022 (4 класса). Игнорируются:", ignored or "нет")
    else:
        names = sorted(n for n in found if n)
        mapping = {n: i for i, n in enumerate(names)}
        print(f"Режим 'авто': {len(names)} классов -> {names}")
        if not (2 <= len(names) <= 8):
            print("ВНИМАНИЕ: по заданию нужно от 2 до 8 классов.")
    if not mapping:
        raise SystemExit("В XML не найдено ни одного объекта.")

    samples = []
    for img, xml in pairs:
        lines = voc_to_yolo(xml, img, mapping)
        if lines or args.keep_empty:
            samples.append((img, lines))
    if not samples:
        raise SystemExit("После конвертации не осталось изображений с объектами.")

    random.seed(args.seed)
    random.shuffle(samples)
    n = len(samples)
    n_test, n_val = int(n * args.test), int(n * args.val)
    splits = {
        "test": samples[:n_test],
        "val": samples[n_test:n_test + n_val],
        "train": samples[n_test + n_val:],
    }

    inst = Counter()
    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, lines in items:
            shutil.copy(img, out / "images" / split / img.name)
            (out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            for ln in lines:
                inst[names[int(ln.split()[0])]] += 1
        print(f"{split}: {len(items)} изображений")
    print("Объектов по классам:", dict(inst))

    yaml = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        + ("test: images/test\n" if n_test else "")
        + f"nc: {len(names)}\n"
        f"names: {json.dumps(names, ensure_ascii=False)}\n"
    )
    (out / "data.yaml").write_text(yaml, encoding="utf-8")  # UTF-8 важен для русских путей на Windows
    print("Готово. Конфиг:", out / "data.yaml")


if __name__ == "__main__":
    main()
