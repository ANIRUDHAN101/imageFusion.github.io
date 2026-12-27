from config import paths
#%%
import numpy as np
import cv2
import pywt

import matplotlib.pyplot as plt
from pytorch_wavelets import DWTForward

import torch
from PIL import Image
from torchvision.transforms import ToTensor
from torchvision.transforms.functional import rgb_to_grayscale
xfm = DWTForward(J=3, mode='zero', wave='haar')
# Load the image
#%%
image = Image.open(str(paths.TEST_SETS['MFFW'] / 'source_1' / 'mffw_11_A.jpg'))

# Convert the image to a PyTorch tensor
transform = ToTensor()
image_tensor = transform(image)


#%%
def plot_tensor_image(image_tensor):
    # Rearrange dimensions to Height x Width x Channels
    image_np = image_tensor.permute(1, 2, 0).numpy()
    
    # Plot the image
    plt.imshow(image_np)
    plt.show()
#%%
image1_gray = rgb_to_grayscale(image_tensor)
_, dwt_image1 = xfm(image1_gray.unsqueeze(0))

# %%
