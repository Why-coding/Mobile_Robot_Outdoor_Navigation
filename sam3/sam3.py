# general libraries:
import cv2
import matplotlib
import numpy as np
import torch
import yaml
from PIL import Image
import copy

# transformers:
from transformers.models.sam3 import Sam3Processor as Sam3Processor_transformer, Sam3Model


class SAM3Configuration:
    def __init__(self, cfg):
        self.config_path = cfg["config_path"]
        self.device = cfg["device"]
        self.eval_mode = cfg["eval_mode"]
        self.enable_segmentation = cfg["enable_segmentation"]
        self.load_from_HF = cfg["load_from_HF"]
        self.enable_inst_interactivity = cfg["enable_inst_interactivity"]
        self.queries = cfg["queries"]
        self.detection_threshold = cfg["detection_threshold"]
        self.segmentation_threshold = cfg["segmentation_threshold"]
        self.max_dets_per_img = cfg["max_dets_per_img"]
        self.max_query_num = cfg["max_query_num"]
        self.color_map = np.array(cfg["color_map"]).reshape(-1, 3)[:, ::-1]

class SAMKeys:
    scores = "scores"
    masks = "masks"
    boxes = "boxes"
    labels = "labels"

class SAM3Tranformers:
    def __init__(self, sam_cfg: SAM3Configuration):
        self.sam_cfg = sam_cfg
        self.model = Sam3Model.from_pretrained(self.sam_cfg.config_path, local_files_only=True).to(self.sam_cfg.device)
        self.processor = Sam3Processor_transformer.from_pretrained(self.sam_cfg.config_path)

    def _process_one_batch(self, queries, image):
        inputs = self.processor(images=[image] * len(queries), text=queries,
                                return_tensors="pt").to(self.sam_cfg.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.sam_cfg.detection_threshold,
            mask_threshold=self.sam_cfg.segmentation_threshold,
            target_sizes=[inputs.get("original_sizes")[0].tolist()] * len(queries)
        )
        return results

    def _parse_results(self, output_results, input_results, idx=0):
        if SAMKeys.scores not in output_results:
            output_results[SAMKeys.scores] = []
        if SAMKeys.masks not in output_results:
            output_results[SAMKeys.masks] = []
        if SAMKeys.boxes not in output_results:
            output_results[SAMKeys.boxes] = []
        if SAMKeys.labels not in output_results:
            output_results[SAMKeys.labels] = []
        for key_idx, result in enumerate(input_results):
            output_results[SAMKeys.scores] += result[SAMKeys.scores].detach().cpu().to(float).numpy().tolist()
            output_results[SAMKeys.boxes] += result[SAMKeys.boxes].detach().cpu().numpy().tolist()
            output_results[SAMKeys.masks] += result[SAMKeys.masks].detach().cpu().numpy().tolist()

            labels = [key_idx + idx] * len(result[SAMKeys.scores])
            output_results[SAMKeys.labels] += labels
        return output_results

    def segment(self, image):
        processed_results = {}
        if len(self.sam_cfg.queries) > self.sam_cfg.max_query_num:
            queries = []
            temp = []
            for query in self.sam_cfg.queries:
                temp.append(query)
                if len(temp) >= self.sam_cfg.max_query_num:
                    queries.append(temp)
                    temp = []
            for idx, query in enumerate(queries):
                single_results = self._process_one_batch(query, image)
                processed_results = self._parse_results(input_results=single_results, output_results=processed_results,
                                                        idx=idx*self.sam_cfg.max_query_num)
        else:
            single_results = self._process_one_batch(self.sam_cfg.queries, image)
            processed_results = self._parse_results(input_results=single_results, output_results=processed_results)
        processed_results[SAMKeys.masks] = np.array(processed_results[SAMKeys.masks])
        processed_results[SAMKeys.boxes] = np.array(processed_results[SAMKeys.boxes])
        return processed_results

def visualize_sam3(image, results: dict, color_map, alpha = 0.5):
    labels = results[SAMKeys.labels]
    scores = results[SAMKeys.scores]
    masks = results[SAMKeys.masks]

    for idx in range(len(scores)):
        label = labels[idx]
        color = color_map[label]
        current_mask = masks[idx]
        if current_mask.shape[:2] != image.shape[:2]:
            image = cv2.resize(image, (current_mask.shape[1], current_mask.shape[0]))
        mask_bool = current_mask > 0

        colored_mask = np.zeros_like(image, dtype=np.uint8)
        colored_mask[:] = color

        roi = image[mask_bool]
        blended = cv2.addWeighted(roi, 1 - alpha, colored_mask[mask_bool], alpha, 0)
        image[mask_bool] = blended
    return image

def get_sam3(config_file, use_repo=None):
    with open(config_file, "r") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    configuration = SAM3Configuration(cfg=cfg)
    return SAM3Tranformers(sam_cfg=configuration)