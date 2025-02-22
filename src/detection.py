import cv2
from model import Model
from PyQt6.QtCore import Qt, QObject, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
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

    def __init__(self, cfg_path, weight_path):
        super().__init__()
        self.model = Model(cfg_path, weight_path)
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

        self.layout = QVBoxLayout()
        self.layout.addWidget(self.label)
        self.layout.addWidget(self.graphicsView)
        self.layout.addWidget(self.history)
        self.layout.setSpacing(20)

        self.container = QWidget()
        self.container.setLayout(self.layout)
        self.container.setContentsMargins(20, 20, 20, 20)

        self.setCentralWidget(self.container)

    def start_runtime(self, cfg_path, weight_path):
        self.worker = Worker(cfg_path, weight_path)
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.worker.frameCaptured.connect(self.process_frame)
        self.worker.firePredicted.connect(self.append_history)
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

    def append_history(self, fire):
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
