from PyQt6.QtCore import Qt, QDir, QObject, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QMainWindow,
    QLabel,
    QTextEdit,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QFileDialog,
    QMessageBox,
)
from model_eval import coco_evaluation


class Worker(QObject):
    finished = pyqtSignal(object)

    def __init__(self, cfg_path, weight_path, dataset_dir):
        super().__init__()
        self.cfg_path = cfg_path
        self.weight_path = weight_path
        self.dataset_dir = dataset_dir

    def run(self):
        result = coco_evaluation(self.cfg_path, self.weight_path, self.dataset_dir)
        self.finished.emit(result)


class Evaluation(QMainWindow):
    def __init__(self):
        super().__init__()
        self.label = QLabel("Mask R-CNN Evaluation")
        self.label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.label.setStyleSheet("font-size: 24px; font-weight: 600;")

        self.dataset_line = QLineEdit()
        self.dataset_line.setPlaceholderText("Enter dataset directory path")
        self.dataset_btn = QPushButton("Browse")
        self.dataset_btn.clicked.connect(self.browse_dataset)

        self.dataset_layout = QHBoxLayout()
        self.dataset_layout.addWidget(self.dataset_line)
        self.dataset_layout.addWidget(self.dataset_btn)

        self.dataset_container = QWidget()
        self.dataset_container.setLayout(self.dataset_layout)

        self.start_btn = QPushButton("Start Evaluation")
        self.start_btn.clicked.connect(self.start_evaluation)

        self.util_layout = QVBoxLayout()
        self.util_layout.addWidget(self.dataset_container)
        self.util_layout.addWidget(self.start_btn)

        self.util_container = QWidget()
        self.util_container.setLayout(self.util_layout)

        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)
        self.output_box.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.layout = QVBoxLayout()
        self.layout.addWidget(self.label)
        self.layout.addWidget(self.util_container)
        self.layout.addWidget(self.output_box)
        self.layout.setSpacing(20)

        self.container = QWidget()
        self.container.setLayout(self.layout)
        self.container.setContentsMargins(20, 20, 20, 20)

        self.setCentralWidget(self.container)

    def set_model_cfg(self, cfg_path, weight_path):
        self.cfg_path = cfg_path
        self.weight_path = weight_path

    def browse_dataset(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Select Dataset Directory", QDir.homePath()
        )
        if directory:
            self.dataset_line.setText(directory)

    def start_evaluation(self):
        dataset_dir = self.dataset_line.text()
        if not dataset_dir:
            msg_box = QMessageBox(self)
            msg_box.setText("Please fill all the required forms!")
            msg_box.setIcon(QMessageBox.Icon.Warning)
            msg_box.setStandardButtons(QMessageBox.StandardButton.Ok)
            msg_box.exec()
            return

        self.start_btn.setEnabled(False)
        self.output_box.setText("Running...")

        self.worker = Worker(self.cfg_path, self.weight_path, dataset_dir)
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.worker.finished.connect(self.show_result)
        self.thread.started.connect(self.worker.run)
        self.thread.start()

    def show_result(self, result):
        result = result["segm"]
        ap50 = result["AP50"]
        ap75 = result["AP75"]
        ap = result["AP"]
        display = f"AP50\t: {ap50}\nAP75\t: {ap75}\nAP\t: {ap}"
        self.output_box.setText(display)
