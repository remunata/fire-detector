import os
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
    QComboBox,
)
from evaluator import evaluate_model


class Worker(QObject):
    finished = pyqtSignal(object)

    def __init__(self, cfg_path, weight_path, dataset_dir):
        super().__init__()
        self.cfg_path = cfg_path
        self.weight_path = weight_path
        self.dataset_dir = dataset_dir

    def run(self):
        result = evaluate_model(self.cfg_path, self.weight_path, self.dataset_dir)
        self.finished.emit(result)


class ModelDropdown(QWidget):
    def __init__(self):
        super().__init__()

        self.model = QComboBox()
        self.model.addItem("ResNet50 | 1000 Proposals | LR: 5e-4")
        self.model.addItem("ResNet50 | 1000 Proposals | LR: 8e-4")
        self.model.addItem("ResNet50 | 1000 Proposals | LR: 25e-5")

        self.model.addItem("ResNet50 | 2000 Proposals | LR: 5e-4")
        self.model.addItem("ResNet50 | 2000 Proposals | LR: 8e-4")
        self.model.addItem("ResNet50 | 2000 Proposals | LR: 25e-5")

        self.model.addItem("ResNet101 | 1000 Proposals | LR: 5e-4")
        self.model.addItem("ResNet101 | 1000 Proposals | LR: 8e-4")
        self.model.addItem("ResNet101 | 1000 Proposals | LR: 25e-5")

        self.model.addItem("ResNet101 | 2000 Proposals | LR: 5e-4")
        self.model.addItem("ResNet101 | 2000 Proposals | LR: 8e-4")
        self.model.addItem("ResNet101 | 2000 Proposals | LR: 25e-5")

        self.weight = QComboBox()
        self.weight.addItem("500 Iterations")
        self.weight.addItem("1000 Iterations")
        self.weight.addItem("2000 Iterations")

        self.layout = QHBoxLayout(self)
        self.layout.addWidget(self.model)
        self.layout.addWidget(self.weight)
        self.layout.setStretch(0, 1)
        self.setStyleSheet("QComboBox { font-size: 16px; padding: 5px 10px; }")


class Evaluation(QMainWindow):
    def __init__(self):
        super().__init__()
        self.label = QLabel("Mask R-CNN Evaluation")
        self.label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.label.setStyleSheet("QLabel {font-size: 24px; font-weight: 600;}")

        self.model_dropdown = ModelDropdown()

        self.dataset_line = QLineEdit()
        self.dataset_line.setPlaceholderText("Enter dataset directory path")
        self.dataset_line.setStyleSheet("QLineEdit { font-size: 16px; }")
        self.dataset_btn = QPushButton("Browse")
        self.dataset_btn.clicked.connect(self.browse_dataset)
        self.dataset_btn.setStyleSheet("QPushButton { padding: 6px 10px; }")

        self.dataset_layout = QHBoxLayout()
        self.dataset_layout.addWidget(self.dataset_line)
        self.dataset_layout.addWidget(self.dataset_btn)

        self.dataset_container = QWidget()
        self.dataset_container.setLayout(self.dataset_layout)

        self.start_btn = QPushButton("Start Evaluation")
        self.start_btn.clicked.connect(self.start_evaluation)

        self.util_layout = QVBoxLayout()
        self.util_layout.addWidget(self.model_dropdown)
        self.util_layout.addWidget(self.dataset_container)
        self.util_layout.addWidget(self.start_btn)

        self.util_container = QWidget()
        self.util_container.setLayout(self.util_layout)

        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)
        self.output_box.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.output_box.setStyleSheet("QTextEdit {font-size: 16px;}")

        self.back_btn = QPushButton("Back to Main Menu")
        self.setStyleSheet("QPushButton {font-weight: 500;}")

        self.layout = QVBoxLayout()
        self.layout.addWidget(self.label)
        self.layout.addWidget(self.util_container)
        self.layout.addWidget(self.output_box)
        self.layout.addWidget(self.back_btn)
        self.layout.setSpacing(20)

        self.container = QWidget()
        self.container.setLayout(self.layout)
        self.container.setContentsMargins(20, 20, 20, 20)

        self.setCentralWidget(self.container)
        self.container.setStyleSheet("QPushButton {font-size: 16px; padding: 6px 0px;}")

    def set_model_cfg(self, cfg_path, weight_path):
        self.cfg_path = cfg_path
        self.weight_path = weight_path

    def browse_dataset(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Select Dataset Directory", QDir.homePath()
        )
        if directory:
            self.dataset_line.setText(directory)

    def get_model_cfg(self):
        idx = self.model_dropdown.model.currentIndex()
        weight_idx = self.model_dropdown.weight.currentIndex()

        idx = f"MODEL_{idx}"
        model_dir = os.environ[idx]

        WEIGHTS = ["0000499", "0000999", "final"]
        weight = f"model_{WEIGHTS[weight_idx]}.pth"

        cfg_path = os.path.join(model_dir, "config.yaml")
        weight_path = os.path.join(model_dir, weight)
        return cfg_path, weight_path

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

        cfg_path, weight_path = self.get_model_cfg()
        self.worker = Worker(cfg_path, weight_path, dataset_dir)
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.worker.finished.connect(self.show_result)
        self.thread.started.connect(self.worker.run)
        self.thread.start()

    def show_result(self, result):
        segm = result["segm"]
        ap50 = segm["AP50"]
        ap75 = segm["AP75"]
        ap = segm["AP"]
        m_iou = result["m_iou"]
        display = (
            "AP50\t: {:.2f}\nAP75\t: {:.2f}\nAP\t: {:.2f}\n\nMean IoU\t: {:.5f}".format(
                ap50, ap75, ap, m_iou
            )
        )
        self.output_box.setText(display)
        self.stop_worker()

    def stop_worker(self):
        self.thread.quit()
        self.thread.wait()
        self.start_btn.setEnabled(True)

        self.worker.deleteLater()
        self.thread.deleteLater()
