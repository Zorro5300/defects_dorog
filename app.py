"""
GUI-приложение для проверки обученной YOLO на изображениях, видеофайлах и камере.

    python app.py
"""
import os
import sys
import time
from collections import Counter

import cv2
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSlider, QTextEdit, QVBoxLayout, QWidget,
)
from ultralytics import YOLO

DEFAULT_WEIGHTS = os.environ.get("ROAD_WEIGHTS", "road_defects/weights/best.pt")

# Русские названия классов для отчёта
RU = {
    "longitudinal_crack": "продольная трещина",
    "transverse_crack": "поперечная трещина",
    "alligator_crack": "сетчатая трещина",
    "pothole": "выбоина",
}


def to_qimage(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


class VideoThread(QThread):
    frame_ready = pyqtSignal(object, dict, float)  # кадр, счётчик классов, FPS
    finished_signal = pyqtSignal()

    def __init__(self, model, source, conf):
        super().__init__()
        self.model, self.source, self.conf = model, source, conf
        self.running = True

    def run(self):
        cap = cv2.VideoCapture(self.source)
        while self.running and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.time()
            res = self.model.predict(frame, conf=self.conf, verbose=False)[0]
            annotated = res.plot()
            counts = Counter(self.model.names[int(c)] for c in res.boxes.cls)
            fps = 1.0 / max(time.time() - t0, 1e-6)
            self.frame_ready.emit(annotated, dict(counts), fps)
        cap.release()
        self.finished_signal.emit()

    def stop(self):
        self.running = False
        self.wait()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Обнаружение дефектов дорожного покрытия (YOLO)")
        self.resize(1100, 750)
        self.model = None
        self.thread = None
        self.last_frame = None

        self.view = QLabel("Загрузите модель и выберите источник")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(800, 600)
        self.view.setStyleSheet("background:#222;color:#ccc;font-size:16px;")

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(120)

        self.btn_model = QPushButton("Загрузить модель (.pt)")
        self.btn_img = QPushButton("Изображение")
        self.btn_video = QPushButton("Видео")
        self.btn_cam = QPushButton("Камера")
        self.btn_stop = QPushButton("Стоп")
        self.btn_save = QPushButton("Сохранить результат")

        self.conf_label = QLabel("Порог уверенности: 0.25")
        self.conf = QSlider(Qt.Horizontal)
        self.conf.setRange(5, 95)
        self.conf.setValue(25)
        self.conf.valueChanged.connect(
            lambda v: self.conf_label.setText(f"Порог уверенности: {v / 100:.2f}"))

        panel = QHBoxLayout()
        for b in (self.btn_model, self.btn_img, self.btn_video, self.btn_cam,
                  self.btn_stop, self.btn_save):
            panel.addWidget(b)
        conf_row = QHBoxLayout()
        conf_row.addWidget(self.conf_label)
        conf_row.addWidget(self.conf)

        layout = QVBoxLayout()
        layout.addLayout(panel)
        layout.addLayout(conf_row)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.log)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)

        self.btn_model.clicked.connect(self.load_model)
        self.btn_img.clicked.connect(self.open_image)
        self.btn_video.clicked.connect(self.open_video)
        self.btn_cam.clicked.connect(lambda: self.start_stream(0))
        self.btn_stop.clicked.connect(self.stop_stream)
        self.btn_save.clicked.connect(self.save_result)

        try:
            self.model = YOLO(DEFAULT_WEIGHTS)
            self.log.append(f"Модель загружена: {DEFAULT_WEIGHTS}")
        except Exception:
            self.log.append("Модель по умолчанию не найдена - загрузите .pt вручную.")

    # ---------- модель ----------
    def load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Веса модели", "", "PyTorch (*.pt)")
        if path:
            self.model = YOLO(path)
            self.log.append(f"Модель загружена: {path}")

    def check_model(self):
        if self.model is None:
            QMessageBox.warning(self, "Ошибка", "Сначала загрузите модель.")
            return False
        return True

    def conf_value(self):
        return self.conf.value() / 100

    # ---------- изображение ----------
    def open_image(self):
        if not self.check_model():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Изображение", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if not path:
            return
        self.stop_stream()
        img = cv2.imread(path)
        t0 = time.time()
        res = self.model.predict(img, conf=self.conf_value(), verbose=False)[0]
        dt = (time.time() - t0) * 1000
        counts = Counter(self.model.names[int(c)] for c in res.boxes.cls)
        self.show_frame(res.plot())
        self.report(counts, f"{dt:.0f} мс")

    # ---------- видео / камера ----------
    def open_video(self):
        if not self.check_model():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Видео", "", "Video (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self.start_stream(path)

    def start_stream(self, source):
        if not self.check_model():
            return
        self.stop_stream()
        self.thread = VideoThread(self.model, source, self.conf_value())
        self.thread.frame_ready.connect(self.on_frame)
        self.thread.start()

    def stop_stream(self):
        if self.thread and self.thread.isRunning():
            self.thread.stop()
        self.thread = None

    def on_frame(self, frame, counts, fps):
        self.show_frame(frame)
        self.report(counts, f"{fps:.1f} FPS")

    # ---------- вывод ----------
    def show_frame(self, bgr):
        self.last_frame = bgr
        pix = QPixmap.fromImage(to_qimage(bgr)).scaled(
            self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.view.setPixmap(pix)

    def report(self, counts, perf):
        if counts:
            txt = ", ".join(f"{RU.get(k, k)}: {v}" for k, v in counts.items())
        else:
            txt = "дефекты не обнаружены"
        self.log.setPlainText(f"Найдено: {txt}\nПроизводительность: {perf}")

    def save_result(self):
        if self.last_frame is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить", "result.jpg", "JPEG (*.jpg)")
        if path:
            cv2.imwrite(path, self.last_frame)

    def closeEvent(self, e):
        self.stop_stream()
        e.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
