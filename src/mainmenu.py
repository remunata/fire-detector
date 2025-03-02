from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QLabel,
    QPushButton,
)


class MainMenu(QMainWindow):
    def __init__(self):
        super().__init__()
        self.create_ui()

    def create_ui(self):
        self.container = QWidget()
        self.container.setMinimumWidth(650)
        self.setCentralWidget(self.container)
        self.main_layout = QVBoxLayout(self.container)
        self.main_layout.setContentsMargins(80, 80, 80, 80)
        self.main_layout.setSpacing(120)

        self.title = QLabel("Fire Detection with Mask R-CNN")
        self.title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.main_layout.addWidget(self.title)

        self.btn_container = QWidget()
        self.main_layout.addWidget(self.btn_container)
        self.btn_layout = QVBoxLayout(self.btn_container)
        self.btn_layout.setSpacing(15)

        self.detection_btn = QPushButton("Detection")
        self.evaluation_btn = QPushButton("Evaluation")
        self.btn_layout.addWidget(self.detection_btn)
        self.btn_layout.addWidget(self.evaluation_btn)

        self.title.setStyleSheet("QLabel {font-size: 24px; font-weight: 600;}")
        self.btn_container.setStyleSheet(
            "QPushButton {font-size: 18px; padding: 6px 0px}"
        )
