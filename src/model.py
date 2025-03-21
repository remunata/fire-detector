import cv2
import torch
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.engine.defaults import DefaultPredictor
from detectron2.utils.video_visualizer import VideoVisualizer
from detectron2.utils.visualizer import ColorMode


class Model:
    def __init__(self, cfg_path, weight_path):
        self.cfg = setup_cfg(cfg_path, weight_path)
        self.metadata = MetadataCatalog.get(self.cfg.DATASETS.TEST[0])
        self.predictor = DefaultPredictor(self.cfg)
        self.visualizer = VideoVisualizer(self.metadata, ColorMode.IMAGE)

    def predict_frame(self, frame):
        predictions = self.predictor(frame)
        predictions = predictions["instances"].to(torch.device("cpu"))
        classes = predictions.pred_classes.tolist()

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        vis_frame = self.visualizer.draw_instance_predictions(frame, predictions)
        vis_frame = cv2.cvtColor(vis_frame.get_image(), cv2.COLOR_RGB2BGR)

        if 0 in classes:
            return vis_frame, True
        else:
            return vis_frame, False


def setup_cfg(cfg_path, weight_path):
    cfg = get_cfg()
    cfg.merge_from_file(cfg_path)
    cfg.MODEL.WEIGHTS = weight_path
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.7
    cfg.freeze()

    MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes = ["fire", "non-fire"]
    return cfg
