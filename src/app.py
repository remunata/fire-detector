#!/usr/bin/env python3

import sys

from dotenv import load_dotenv
from PyQt6.QtWidgets import QApplication, QMainWindow, QStackedWidget

from detection import Detection
from evaluation import Evaluation
from mainmenu import MainMenu


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fire Detection with Mask R-CNN")

        self.main = MainMenu()
        self.detection = Detection()
        self.evaluation = Evaluation()
        self.widgets = QStackedWidget()
        self.widgets.addWidget(self.main)
        self.widgets.addWidget(self.detection)
        self.widgets.addWidget(self.evaluation)

        self.main.detection_btn.clicked.connect(self.run_detection)
        self.main.evaluation_btn.clicked.connect(self.run_evaluation)

        self.detection.back_btn.clicked.connect(self.back_to_menu)
        self.evaluation.back_btn.clicked.connect(self.back_to_menu)

        self.setCentralWidget(self.widgets)
        self.center()
        self.show()

    def center(self):
        screen = self.screen().geometry()
        size = self.geometry()

        x = (screen.width() - size.width()) // 2
        y = (screen.height() - size.height()) // 2

        self.move(x, y)

    def run_detection(self):
        self.resize(1067, 900)
        self.center()

        self.widgets.setCurrentIndex(1)
        self.detection.start_runtime()

    def run_evaluation(self):
        self.resize(800, 500)
        self.center()
        self.widgets.setCurrentIndex(2)

    def back_to_menu(self):
        self.widgets.setCurrentIndex(0)
        self.resize(650, 500)
        self.adjustSize()
        self.center()


if __name__ == "__main__":
    load_dotenv()
    app = QApplication(sys.argv)
    window = MainWindow()
    app.exec()

    if hasattr(window.detection, "worker") and window.detection.worker._is_running:
        window.detection.stop_runtime()
