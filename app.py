#!/usr/bin/env python3

import cv2
from model import Model
from model import setup_cfg, get_parser
from PyQt6.QtCore import Qt, QObject, QThread, pyqtSignal, QSize
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QGraphicsView,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class Worker(QObject):
    frameCaptured = pyqtSignal(object)
    firePredicted = pyqtSignal(bool)

    def __init__(self, cfg):
        super().__init__()
        self.model = Model(cfg)
        self.running = False

    def run(self):
        self.running = True
        cap = cv2.VideoCapture(0)
        while self.running:
            res, frame = cap.read()
            if res:
                frame, fire = self.model.predict_frame(frame)
                self.frameCaptured.emit(frame)
                self.firePredicted.emit(fire)
            else:
                break
        cap.release()

    def stop(self):
        self.running = False


class MainWindow(QMainWindow):
    def __init__(self, cfg):
        super().__init__()

        self.thread = QThread()
        self.worker = Worker(cfg)
        self.worker.moveToThread(self.thread)
        self.worker.frameCaptured.connect(self.process_frame)
        self.worker.firePredicted.connect(self.append_history)
        self.thread.started.connect(self.worker.run)
        self.thread.start()

        self.setWindowTitle("Fire Detector")
        self.setMinimumSize(QSize(1067, 800))

        self.label = QLabel("Fire Detection using Mask R-CNN")
        font = self.label.font()
        font.setPointSize(24)
        self.label.setFont(font)
        self.label.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.graphicsView = QGraphicsView()
        self.scene = QGraphicsScene()
        self.graphicsView.setScene(self.scene)
        self.scenePixmapItem = None

        self.count = 0
        self.history = QLabel(f"{self.count} frame(s) contained fire.")

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.graphicsView)
        layout.addWidget(self.history)

        container = QWidget()
        container.setLayout(layout)

        self.setCentralWidget(container)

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

    def append_history(self, fire):
        if fire:
            self.count = self.count + 1
            self.history.setText(f"{self.count} frame(s) contained fire.")

    def stop_camera(self):
        self.worker.stop()
        self.thread.quit()
        self.thread.wait()


if __name__ == "__main__":
    args = get_parser().parse_args()
    cfg = setup_cfg(args)

    app = QApplication([])
    window = MainWindow(cfg)
    window.show()
    app.exec()
    window.stop_camera()
