from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader, DatasetCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine.defaults import DefaultPredictor
from detectron2.evaluation import COCOEvaluator, inference_on_dataset


def register_dataset(dataset_dir):
    if "fire_eval" in DatasetCatalog.list():
        DatasetCatalog.remove("fire_eval")

    register_coco_instances(
        "fire_eval", {}, f"{dataset_dir}/annotation.json", f"{dataset_dir}"
    )


def coco_evaluation(cfg_path, weight_path, dataset_dir):
    register_dataset(dataset_dir)

    cfg = get_cfg()
    cfg.merge_from_file(cfg_path)
    cfg.MODEL.WEIGHTS = weight_path
    cfg.MODEL.DEVICE = "cuda"
    cfg.freeze()

    predictor = DefaultPredictor(cfg)
    data_loader = build_detection_test_loader(cfg, "fire_eval")
    evaluator = COCOEvaluator("fire_eval", output_dir="./output")

    result = inference_on_dataset(predictor.model, data_loader, evaluator)

    return result
