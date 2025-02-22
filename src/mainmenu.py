from PyQt6.QtCore import Qt, QDir
from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QLineEdit,
    QFileDialog,
)


class MainMenu(QMainWindow):
    def __init__(self):
        super().__init__()
        self.create_ui()

    def create_ui(self):
        self.container = QWidget()
        self.container.setMinimumWidth(800)
        self.setCentralWidget(self.container)
        self.main_layout = QVBoxLayout(self.container)
        self.main_layout.setContentsMargins(50, 50, 50, 50)
        self.main_layout.setSpacing(40)

        self.title = QLabel("Fire Detection with Mask R-CNN")
        self.title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.title.setContentsMargins(0, 0, 0, 100)
        self.main_layout.addWidget(self.title)

        self.file_container = QWidget()
        self.main_layout.addWidget(self.file_container)
        self.file_layout = QVBoxLayout(self.file_container)

        self.config_label = QLabel("Type or browse config file")
        self.file_layout.addWidget(self.config_label)

        self.config_container = QWidget()
        self.file_layout.addWidget(self.config_container)
        self.config_layout = QHBoxLayout(self.config_container)
        self.config_line = QLineEdit()
        self.config_line.setPlaceholderText("Enter config file path")
        self.config_btn = QPushButton("Browse")
        self.config_btn.clicked.connect(self.browse_config)
        self.config_layout.addWidget(self.config_line)
        self.config_layout.addWidget(self.config_btn)
        self.config_container.setContentsMargins(0, 0, 0, 20)

        self.weight_label = QLabel("Type or browse weights file")
        self.file_layout.addWidget(self.weight_label)

        self.weight_container = QWidget()
        self.file_layout.addWidget(self.weight_container)
        self.weight_layout = QHBoxLayout(self.weight_container)
        self.weight_line = QLineEdit()
        self.weight_line.setPlaceholderText("Enter weights file path")
        self.weight_btn = QPushButton("Browse")
        self.weight_btn.clicked.connect(self.browse_weights)
        self.weight_layout.addWidget(self.weight_line)
        self.weight_layout.addWidget(self.weight_btn)

        self.btn_container = QWidget()
        self.main_layout.addWidget(self.btn_container)
        self.btn_layout = QVBoxLayout(self.btn_container)
        self.btn_layout.setSpacing(15)

        self.detection_btn = QPushButton("Detection")
        self.evaluation_btn = QPushButton("Evaluation")
        self.btn_layout.addWidget(self.detection_btn)
        self.btn_layout.addWidget(self.evaluation_btn)

        self.title.setStyleSheet("font-size: 24px; font-weight: 600;")
        self.file_container.setStyleSheet(
            """
            QLabel {
                font-size: 12px;
                margin-left: 2px;
            }

            QLineEdit {
                font-size: 16px;
                padding: 5px 10px;
            }

            QPushButton {
                font-size: 18px;
                padding: 5px 20px;
            }
            """
        )
        self.btn_container.setStyleSheet("font-size: 18px; padding: 6px 0px")

    def browse_config(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Browse Model Config File", QDir.homePath(), "*.yaml"
        )
        if filename:
            self.config_line.setText(filename)

    def browse_weights(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Browse Model Weight File", QDir.homePath(), "*.pth"
        )
        if filename:
            self.weight_line.setText(filename)
