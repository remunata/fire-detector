import os
import argparse
import cv2
import torch
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.engine.defaults import DefaultPredictor
from detectron2.utils.visualizer import ColorMode
from detectron2.utils.video_visualizer import VideoVisualizer


class Model:
    def __init__(self, cfg):
        self.metadata = MetadataCatalog.get(cfg.DATASETS.TEST[0])
        self.predictor = DefaultPredictor(cfg)
        self.visualizer = VideoVisualizer(self.metadata, ColorMode.IMAGE)

    def predict_frame(self, frame):
        predictions = self.predictor(frame)
        predictions = predictions["instances"].to(torch.device("cpu"))
        classes = predictions.pred_classes.tolist()

        if 0 in classes:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            vis_frame = self.visualizer.draw_instance_predictions(frame, predictions)
            vis_frame = cv2.cvtColor(vis_frame.get_image(), cv2.COLOR_RGB2BGR)
            return vis_frame, True
        else:
            return frame, False


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-file",
        default=(os.environ["CONFIG_FILE"] if "CONFIG_FILE" in os.environ else ""),
        metavar="FILE",
        help="Path to model config file",
    )
    parser.add_argument(
        "--weights",
        default=(os.environ["WEIGHTS"] if "WEIGHTS" in os.environ else ""),
        metavar="FILE",
        help="Path to model weights file",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.7, help="Score threshold ofor predictions"
    )
    return parser


def setup_cfg(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.threshold
    cfg.freeze()

    MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes = ["fire", "non-fire"]
    return cfg
