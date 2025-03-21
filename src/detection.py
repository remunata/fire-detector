import os
import sys

import cv2
from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from model import Model


class Worker(QObject):
    frameCaptured = pyqtSignal(object)
    firePredicted = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self._is_running = False

    def get_model_cfg(self):
        if "DETECTION_MODEL" in os.environ:
            model_dir = os.environ["DETECTION_MODEL"]
            cfg_path = os.path.join(model_dir, "config.yaml")
            weight_path = os.path.join(model_dir, "model_final.pth")
            return cfg_path, weight_path
        else:
            print("Model directory not found in environment variables")
            sys.exit(1)

    def run(self):
        cfg_path, weight_path = self.get_model_cfg()
        model = Model(cfg_path, weight_path)
        cap = cv2.VideoCapture(0)

        self._is_running = True
        while self._is_running:
            res, frame = cap.read()
            if res:
                frame, fire = model.predict_frame(frame)
                self.frameCaptured.emit(frame)
                self.firePredicted.emit(fire)
            else:
                break

        cap.release()

    def stop(self):
        self._is_running = False


class Detection(QMainWindow):
    def __init__(self):
        super().__init__()
        self.label = QLabel("Fire Detection with Mask R-CNN")
        self.label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.label.setStyleSheet("font-size: 24px; font-weight: 600;")

        self.graphicsView = QGraphicsView()
        self.scene = QGraphicsScene()
        self.graphicsView.setScene(self.scene)
        self.scenePixmapItem = None

        self.count = 0
        self.history = QLabel(f"{self.count} frame(s) detected as fire.")
        self.history.setStyleSheet("font-size: 16px;")

        self.back_btn = QPushButton("Back to Main Menu")
        self.back_btn.clicked.connect(self.stop_runtime)
        self.back_btn.setStyleSheet(
            "padding: 5px 10px; font-weight: 500; font-size: 16px;"
        )

        self.bottom_layout = QHBoxLayout()
        self.bottom_layout.addWidget(self.history)
        self.bottom_layout.addStretch(1)
        self.bottom_layout.addWidget(self.back_btn)

        self.bottom_container = QWidget()
        self.bottom_container.setLayout(self.bottom_layout)

        self.layout = QVBoxLayout()
        self.layout.addWidget(self.label)
        self.layout.addWidget(self.graphicsView)
        self.layout.addWidget(self.bottom_container)
        self.layout.setSpacing(20)

        self.container = QWidget()
        self.container.setLayout(self.layout)
        self.container.setContentsMargins(20, 20, 20, 20)

        self.setCentralWidget(self.container)

    def start_runtime(self):
        self.worker = Worker()
        self.thread = QThread()
        self.worker.moveToThread(self.thread)

        self.worker.frameCaptured.connect(self.process_frame)
        self.worker.firePredicted.connect(self.set_status)

        self.thread.started.connect(self.worker.run)
        self.thread.start()

    def process_frame(self, frame):
        image = QImage(
            frame.data,
            frame.shape[1],
            frame.shape[0],
            QImage.Format.Format_BGR888,
        )
        pixmap = QPixmap.fromImage(image)

        if self.scenePixmapItem is None:
            self.scenePixmapItem = QGraphicsPixmapItem(pixmap)
            self.scene.addItem(self.scenePixmapItem)
            self.scenePixmapItem.setZValue(0)
            self.graphicsView.fitInView(
                self.scene.sceneRect(),
                Qt.AspectRatioMode.KeepAspectRatio,
            )
        else:
            self.scenePixmapItem.setPixmap(pixmap)

    def set_status(self, fire):
        if fire:
            self.count = self.count + 1
            self.history.setText(f"{self.count} frame(s) detected as fire.")
            self.container.setStyleSheet("background-color: red;")
        else:
            self.container.setStyleSheet("")

    def stop_runtime(self):
        self.worker.stop()
        self.thread.quit()
        self.thread.wait()
        self.worker.deleteLater()
        self.thread.deleteLater()
