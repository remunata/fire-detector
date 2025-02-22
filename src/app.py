#!/usr/bin/env python3

import sys
from detection import Detection
from evaluation import Evaluation
from mainmenu import MainMenu
from PyQt6.QtWidgets import QApplication, QMainWindow, QStackedWidget, QMessageBox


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

        self.setCentralWidget(self.widgets)
        self.show()

    def show_warning(self):
        msg_box = QMessageBox(self)
        msg_box.setText("Please fill all the required forms!")
        msg_box.setIcon(QMessageBox.Icon.Warning)
        msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
        msg_box.exec()

    def run_detection(self):
        cfg_path = self.main.config_line.text()
        weight_path = self.main.weight_line.text()

        if not cfg_path or not weight_path:
            self.show_warning()
        else:
            self.setGeometry(100, 100, 1067, 900)
            self.widgets.setCurrentIndex(1)
            self.detection.start_runtime(cfg_path, weight_path)

    def run_evaluation(self):
        cfg_path = self.main.config_line.text()
        weight_path = self.main.weight_line.text()

        if not cfg_path or not weight_path:
            self.show_warning()
        else:
            self.widgets.setCurrentIndex(2)
            self.evaluation.set_model_cfg(cfg_path, weight_path)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    app.exec()
    window.detection.stop_runtime()
