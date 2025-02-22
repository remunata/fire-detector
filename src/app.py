#!/usr/bin/env python3

import sys
from detection import Detection
from mainmenu import MainMenu
from PyQt6.QtWidgets import QApplication, QMainWindow, QStackedWidget


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fire Detection with Mask R-CNN")

        self.main = MainMenu()
        self.detection = Detection()
        self.widgets = QStackedWidget()
        self.widgets.addWidget(self.main)
        self.widgets.addWidget(self.detection)

        self.main.detection_btn.clicked.connect(self.run_detection)

        self.setCentralWidget(self.widgets)
        self.show()

    def run_detection(self):
        self.setGeometry(100, 100, 1067, 800)
        self.widgets.setCurrentIndex(1)

        cfg_path = self.main.config_line.text()
        weight_path = self.main.weight_line.text()
        self.detection.start_runtime(cfg_path, weight_path)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    app.exec()
    window.detection.stop_runtime()
