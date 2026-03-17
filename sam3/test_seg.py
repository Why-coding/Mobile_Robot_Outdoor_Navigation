import copy
import pickle
import time
from os import path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
import torch
from sam3 import get_sam3, visualize_sam3

def test_sam(rgb, im_id=0):
    data_root = "outodor1"
    config_dir = "sam3.yaml"
    test_sam = get_sam3(config_dir, use_repo=True)

    rgb_pil = Image.fromarray(rgb.astype(np.uint8))
    processed_results = test_sam.segment(rgb_pil)
    rgb_results = visualize_sam3(rgb, processed_results, color_map=test_sam.sam_cfg.color_map)
    cv2.imwrite(data_root + '/segmentation/{}.png'.format(im_id), rgb_results)

if __name__ == "__main__":
    rgb = np.load("rgb.npy")
    test_sam(rgb)
