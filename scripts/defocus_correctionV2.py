#%%
import skimage.morphology
import torch
from torch import nn
from skimage.metrics import normalized_mutual_information as nmi
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import cv2
import numpy as np
from skimage import morphology
import skimage
import random
from oct2py import octave
import os
from config.paths import EXP_ROOT, TEST_SETS
# MATLAB/Octave metric code: https://github.com/xytmhy/Evaluation-Metrics-for-Image-Fusion
octave.addpath(os.environ.get("FUSION_METRICS_DIR", "Evaluation-Metrics-for-Image-Fusion"))
octave.eval('pkg load image')
from scripts.metrics import Qabf, Qcb, Qncie
import matplotlib as mpl
mpl.rcParams['font.size'] = 14
model_name = 'segment_focus_32_4_1'
#%%
# Load images and convert to tensors (assuming BGR format)

def cv2_image(path, mask=False):
    print(path)
    image = cv2.imread(path, 0 if mask else 1)
    if not mask:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

#%%
def fuse_image(imageA, imageB, mask):
    # Ensure the mask is boolean
    mask = mask.astype(bool)
    mask = mask[..., np.newaxis]
    # Use the mask to select pixels from imageA and imageB
    fused_image = np.where(mask, imageA, imageB)

    return fused_image


index = 13
# for index in range(1, 14):

mask = cv2_image(str(EXP_ROOT / model_name / 'MFFW' / 'mask' / f'mask_{index}.png'), mask=False)
imageA = cv2_image(str(TEST_SETS['MFFW'] / 'source_1' / f'mffw_{index:02}_A.jpg'))
imageB = cv2_image(str(TEST_SETS['MFFW'] / 'source_2' / f'mffw_{index:02}_B.jpg'))

mask = mask[...,0]

h, w = mask.shape
area_ratio = 0.2
dm = skimage.morphology.area_opening(mask, area_ratio * h * w)
plt.imshow(dm/255, cmap='nipy_spectral')
plt.colorbar(label="Focused region probabilities")
plt.axis('off')
plt.show()

dm = skimage.morphology.area_closing(dm, area_ratio * h * w)
plt.imshow(dm/255, cmap='nipy_spectral')
plt.colorbar(label="Focused region probabilities")
plt.axis('off')
plt.show()
#%%
def fitness_func(solution):
    _, dm_th = cv2.threshold(dm, int(solution), 255, cv2.THRESH_BINARY)
    fused_image = fuse_image(imageA, imageB, dm_th)
    resized_imageA = cv2.resize(imageA, (128, 128))
    resized_imageB = cv2.resize(imageB, (128, 128))
    resized_imageF = cv2.resize(fused_image, (128, 128))
    resized_imageA = cv2.cvtColor(resized_imageA, cv2.COLOR_RGB2GRAY)
    resized_imageB = cv2.cvtColor(resized_imageB, cv2.COLOR_RGB2GRAY)
    resized_imageF = cv2.cvtColor(resized_imageF, cv2.COLOR_RGB2GRAY)
    # fitness = octave.metricXydeas(resized_imageA,resized_imageB, resized_imageF, nout=1)
    fitness = Qabf(resized_imageA, resized_imageB, resized_imageF) #+ Qcb(resized_imageA, resized_imageB, resized_imageF) + Qncie(resized_imageA, resized_imageB, resized_imageF)
    return fitness

area_range = np.arange(9, 20)
unique_regions = np.unique(dm)
fitness_values = np.zeros((len(area_range), unique_regions.shape[0]))
# for i, area in enumerate(area_range):
#     for j, index in enumerate(unique_regions):
#         fitness_values[i][j] = fitness_func(index, area/100)
#         print(index, area)
#%%
import concurrent.futures

unique_regions = np.unique(dm)

# Compute fitness values using multiprocessing
with concurrent.futures.ProcessPoolExecutor() as executor:
    fitness_values = list(executor.map(fitness_func, unique_regions))


#%%
threshold = unique_regions[np.argsort(fitness_values)[-2]]

_, dm_th = cv2.threshold(dm, threshold, 255, cv2.THRESH_BINARY)
plt.imshow(dm_th/255, cmap='nipy_spectral')
plt.axis('off')
plt.colorbar(label="Focused region probabilities")
plt.show()
fused_image = fuse_image(imageA, imageB, dm_th)

plt.imshow(fused_image)
plt.axis('off')
plt.show()
#%%
kernel = np.ones((5,5),np.uint8)
inv_dm_th = cv2.bitwise_not(dm_th)
gradient = cv2.morphologyEx(inv_dm_th, cv2.MORPH_GRADIENT, kernel)
zeros = np.zeros_like(dm_th)
zeros[dm_th==255] = dm_th[dm_th==255]
zeros[gradient==255] = 210
#%%
boundary_aware_mask = cv2.GaussianBlur(zeros, (5, 5), 0)
plt.imshow(boundary_aware_mask, cmap='nipy_spectral')
plt.axis('off')
plt.show()

new_mask = boundary_aware_mask / 255
new_mask = new_mask[..., np.newaxis]
fused_image = np.where(new_mask==1, imageA, np.where(new_mask==0, imageB, imageA * new_mask + imageB * (1 - new_mask)))
fused_image = fused_image.astype(np.uint8)
plt.imshow(fused_image)
plt.axis('off')
plt.show()

# _, dm_th = cv2.threshold(dm, 20, 255, cv2.THRESH_BINARY)
# plt.imshow(dm_th)
# #%%
# cv2.imwrite(f'/home/anirudhan/project/image-fusion/experiments/segment_focus_v17/MFFW/post_mask/mask_{index}.png', dm)
#

plt.imshow(fused_image)
fused_image = cv2.cvtColor(fused_image, cv2.COLOR_RGB2BGR)
cv2.imwrite(str(EXP_ROOT / model_name / 'MFFW' / 'full_clear' / f'output_{index}.png'), fused_image)
# %%
# MI:1.1672   Qg:0.6911   Qy:0.9840      NaN   0.8359   1.1672
# %%
