#%%
import cv2
import numpy as np
import sys
import torch
from src.fusionModel.nn.segment import SegmentPostProcessing
torch.set_float32_matmul_precision('medium')
#%%