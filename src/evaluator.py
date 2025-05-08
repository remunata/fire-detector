import contextlib
import io
from collections import OrderedDict

import torch
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_test_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import (
    COCOEvaluator,
    DatasetEvaluator,
    DatasetEvaluators,
    inference_on_dataset,
)
from detectron2.modeling import build_model
from detectron2.structures import Boxes, BoxMode, pairwise_iou
from detectron2.utils.file_io import PathManager
from pycocotools.coco import COCO


class Evaluator(DatasetEvaluator):
    def __init__(self, dataset_name):
        self._metadata = MetadataCatalog.get(dataset_name)
        json_file = PathManager.get_local_path(self._metadata.json_file)
        with contextlib.redirect_stdout(io.StringIO()):
            self._coco_api = COCO(json_file)

        self._cpu_device = torch.device("cpu")

    def reset(self):
        self._predictions = []

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            prediction = {
                "image_id": input["image_id"],
                "boxes": output["instances"].pred_boxes.to(self._cpu_device),
            }

            if len(prediction) > 1:
                self._predictions.append(prediction)

    def evaluate(self):
        predictions = self._predictions
        coco_api = self._coco_api

        ious = self.compute_ious(predictions, coco_api)
        m_iou = ious.mean().item()

        self._results = OrderedDict()
        self._results["m_iou"] = m_iou
        return self._results

    def compute_ious(self, predictions, coco_api):
        result = []

        for prediction in predictions:
            ann_ids = coco_api.getAnnIds(imgIds=prediction["image_id"])
            anno = coco_api.loadAnns(ann_ids)
            gt_boxes = [
                BoxMode.convert(obj["bbox"], BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)
                for obj in anno
                if obj["iscrowd"] == 0
            ]
            gt_boxes = torch.as_tensor(gt_boxes).reshape(-1, 4)
            gt_boxes = Boxes(gt_boxes)

            if len(gt_boxes) == 0 or len(predictions) == 0:
                continue

            overlaps = pairwise_iou(prediction["boxes"], gt_boxes)

            _gt_overlaps = torch.zeros(len(gt_boxes))
            for j in range(min(len(predictions), len(gt_boxes))):
                # find which box maximally covers each gt box
                # and get the iou amount of coverage for each gt box
                max_overlaps, argmax_overlaps = overlaps.max(dim=0)

                # find which gt box is 'best' covered (i.e. 'best' = most iou)
                gt_ovr, gt_ind = max_overlaps.max(dim=0)
                assert gt_ovr >= 0
                # find the box that covers the best covered gt box
                box_ind = argmax_overlaps[gt_ind]
                # record the iou coverage of this gt box
                _gt_overlaps[j] = overlaps[box_ind, gt_ind]
                assert _gt_overlaps[j] == gt_ovr
                # mark the box and the gt box as used
                overlaps[box_ind, :] = -1
                overlaps[:, gt_ind] = -1

            result.append(_gt_overlaps.flatten())

        result = torch.cat(result, dim=0)
        return result


def register_dataset(dataset_dir):
    if "fire_eval" in DatasetCatalog.list():
        DatasetCatalog.remove("fire_eval")

    register_coco_instances(
        "fire_eval", {}, f"{dataset_dir}/annotation.json", f"{dataset_dir}"
    )


def evaluate_model(cfg_path, weight_path, dataset_dir):
    register_dataset(dataset_dir)

    cfg = get_cfg()
    cfg.merge_from_file(cfg_path)
    cfg.MODEL.WEIGHTS = weight_path
    cfg.freeze()

    model = build_model(cfg)
    model.eval()
    checkpointer = DetectionCheckpointer(model)
    checkpointer.load(weight_path)

    data_loader = build_detection_test_loader(cfg, "fire_eval")

    coco_evaluator = COCOEvaluator("fire_eval", tasks=["segm"])
    iou_evaluator = Evaluator("fire_eval")
    evaluators = DatasetEvaluators([coco_evaluator, iou_evaluator])

    result = inference_on_dataset(model, data_loader, evaluators)

    return result
