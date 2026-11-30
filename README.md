# Обнаружение дефектов дорожного покрытия (YOLO)

## Классы (4)
| id | Код RDD2022 | Класс |
|----|-------------|-------|
| 0 | D00 | longitudinal_crack – продольная трещина |
| 1 | D10 | transverse_crack – поперечная трещина |
| 2 | D20 | alligator_crack – сетчатая трещина |
| 3 | D40 | pothole – выбоина |

## Порядок работы
1. `pip install -r requirements.txt`
2. Датасет: **RDD2022** (Road Damage Detection, например страна Czech/Norway/China_MotorBike)
   или «Pothole Detection» на Roboflow Universe / Kaggle (в формате YOLO).
   Для RDD2022 (Pascal VOC):
   `python prepare_dataset.py --images <...>/images --xmls <...>/annotations/xmls --out dataset`
3. Обучение: `python train.py --data dataset/data.yaml --model yolov8s.pt --epochs 100 --batch 16 --device 0`
4. Метрики: `python evaluate.py --weights runs/detect/road_defects/weights/best.pt`
5. GUI: `python app.py` (по умолчанию берёт `runs/detect/road_defects/weights/best.pt`)

## Что вставить в отчёт

**Конфигурация / гиперпараметры** (train.py): YOLOv8s, предобучение COCO (transfer learning),
imgsz=640, batch=16, epochs=100, оптимизатор AdamW, lr0=0.01 → lrf=0.01, weight_decay=5e-4,
warmup 3 эпохи, early stopping (patience=30), аугментации: mosaic, HSV, flip, scale, translate.

**Графики** (папка `runs/detect/road_defects/`) и как их описывать:
- `results.png`: train/val `box_loss` (ошибка координат рамок), `cls_loss` (ошибка классификации),
  `dfl_loss` (распределение границ) – должны монотонно падать; расхождение train и val
  (val растёт при падающем train) означает переобучение. Также `precision`, `recall`, `mAP50`, `mAP50-95` по эпохам.
- `PR_curve.png`: чем ближе кривая к правому верхнему углу, тем лучше; площадь под кривой = AP (AUC-PR).
- `F1_curve.png`: F1 от порога уверенности, пик показывает оптимальный порог (обычно 0.3–0.4).
- `P_curve.png`, `R_curve.png`: precision/recall в зависимости от порога.
- `confusion_matrix_normalized.png`: путаница между классами (обычно продольная ↔ поперечная трещины,
  трещины ↔ фон; выбоины распознаются лучше).
- ROC/AUC: в детекции не определена классическая ROC, поэтому используют PR-кривые и AP
  (см. `evaluate.py`, файл `pr_curves_auc.png`) – это стоит явно написать в отчёте.

**Метрики:** Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R),
AP – площадь под PR-кривой класса, mAP50 – среднее AP по классам при IoU=0.5,
mAP50-95 – усреднение по порогам IoU 0.5…0.95.

**Приложения:** фрагменты кода (`train.py`, `app.py`), примеры разметки (`dataset/labels/*.txt`,
формат: `class x_center y_center width height`, нормировано на [0,1]) и скриншоты GUI.

## Если размечаете свои фото
Снимите 300+ изображений дороги, разметьте в CVAT / LabelImg / Roboflow (формат YOLO),
разложите в `dataset/images|labels/{train,val,test}` и создайте `data.yaml` по образцу из `prepare_dataset.py`.

## Быстрый запуск (самый простой способ)

**VS Code + ноутбук:** откройте `road_defects.ipynb`, выберите Python-ядро, поправьте пути в ячейке «Настройки» и нажмите *Run All*.
В последней ячейке — кнопка загрузки фото/видео. Для проверки сначала поставьте `QUICK_TEST = True`.

**Без ноутбука (одна команда):**
`python run_all.py --images <папка с фото> --xmls <папка с xml> [--quick]` — выполнит подготовку, обучение, оценку и в конце откроет окно выбора фото/видео.
Если модель уже обучена: `python run_all.py --skip-train` или `python predict.py --source файл.jpg`.
# defects_dorog
