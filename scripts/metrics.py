#%%
import cv2
import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import convolve
import matplotlib.pyplot as plt
import scipy.fftpack as fft
import scipy.ndimage as ndimage
from scipy.fftpack import fft, ifft, fftshift, ifftshift

from config.paths import EXP_ROOT, TEST_SETS

index = 6
model_name = 'segment_focus_32_4_3'  # experiment folder under EXP_ROOT
# Load the images
img1 = cv2.imread(str(TEST_SETS['MFFW'] / 'source_1' / f'mffw_{index:02}_A.jpg'), 0)#.astype(float)
img2 = cv2.imread(str(TEST_SETS['MFFW'] / 'source_2' / f'mffw_{index:02}_B.jpg'), 0)#.astype(float)
fuse = cv2.imread(str(EXP_ROOT / model_name / 'MFFW' / 'full_clear' / f'output_{index}.png'), 0)#.astype(float)

def Qabf(img1, img2, fuse):
    # Normalize images to double
    img1 = img1 / 255.0
    img2 = img2 / 255.0
    fuse = fuse / 255.0

    # Define Sobel filters
    flt1 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    flt2 = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    # Define a small value to avoid division by zero
    epsilon = 1e-5

    # Apply filters to the fused image to get gradient components
    fuseX = convolve(fuse, flt1, mode='reflect', cval=0.0)
    fuseY = convolve(fuse, flt2, mode='reflect', cval=0.0)
    fuseG = np.sqrt(fuseX**2 + fuseY**2)

    # Prevent division by zero in gradient angle calculation
    fuseX = np.where(fuseX == 0, fuseX + epsilon, fuseX)
    fuseA = np.arctan(fuseY / fuseX)

    # Apply filters to img1 to get gradient components
    img1X = convolve(img1, flt1, mode='reflect', cval=0.0)
    img1Y = convolve(img1, flt2, mode='reflect', cval=0.0)
    img1G = np.sqrt(img1X**2 + img1Y**2)
    img1X = np.where(img1X == 0, img1X + epsilon, img1X)
    img1A = np.arctan(img1Y / img1X)

    # Apply filters to img2 to get gradient components
    img2X = convolve(img2, flt1, mode='reflect', cval=0.0)
    img2Y = convolve(img2, flt2, mode='reflect', cval=0.0)
    img2G = np.sqrt(img2X**2 + img2Y**2)
    img2X = np.where(img2X == 0, img2X + epsilon, img2X)
    img2A = np.arctan(img2Y / img2X)

    # Compute the map for img1
    bimap1 = img1G > fuseG
    buffer1 = np.where(img1G == 0, epsilon, 1) * fuseG / np.where(img1G == 0, epsilon, img1G)
    buffer2 = np.where(fuseG == 0, epsilon, 1) * img1G / np.where(fuseG == 0, epsilon, fuseG)
    Gaf = bimap1 * buffer1 + (1 - bimap1) * buffer2
    Aaf = np.abs(np.abs(img1A - fuseA) - np.pi / 2) * 2 / np.pi

    # Compute the map for img2
    bimap2 = img2G > fuseG
    buffer1 = np.where(img2G == 0, epsilon, 1) * fuseG / np.where(img2G == 0, epsilon, img2G)
    buffer2 = np.where(fuseG == 0, epsilon, 1) * img2G / np.where(fuseG == 0, epsilon, fuseG)
    Gbf = bimap2 * buffer1 + (1 - bimap2) * buffer2
    Abf = np.abs(np.abs(img2A - fuseA) - np.pi / 2) * 2 / np.pi

    # Parameters for quality calculation
    gama1 = 1
    gama2 = 1
    k1 = -10
    k2 = -20
    delta1 = 0.5
    delta2 = 0.75

    Qg_AF = gama1 / (1 + np.exp(k1 * (Gaf - delta1)))
    Qalpha_AF = gama2 / (1 + np.exp(k2 * (Aaf - delta2)))
    Qaf = Qg_AF * Qalpha_AF

    Qg_BF = gama1 / (1 + np.exp(k1 * (Gbf - delta1)))
    Qalpha_BF = gama2 / (1 + np.exp(k2 * (Abf - delta2)))
    Qbf = Qg_BF * Qalpha_BF

    # Compute the weighting matrix
    L = 1
    Wa = img1G ** L
    Wb = img2G ** L

    res = np.mean(np.divide((Qaf * Wa + Qbf * Wb), (Wa + Wb), out=np.zeros_like(Wa), where=(Wa + Wb) != 0))
    return res

# %%


def normalize1(img):
    return (img - np.min(img)) / (np.max(img) - np.min(img))

def gaussian2d(n1, n2, sigma):
    x, y = np.meshgrid(np.arange(-15, 16), np.arange(-15, 16))
    G = np.exp(-(x**2 + y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    return G

def contrast(G1, G2, im):
    buff = ndimage.convolve(im, G1, mode='reflect')
    buff1 = ndimage.convolve(im, G2, mode='reflect')
    return buff / buff1 - 1

def freqspace(n1, n2):
    u, v = np.meshgrid(np.fft.fftfreq(n1), np.fft.fftfreq(n2))
    return u, v

def apply_dog_filter(image, Sd):
    return ifft2(ifftshift(fftshift(fft2(image)) @ Sd)).real

def Qcb(img1, img2, fuse):
    # Normalize images
    im1 = normalize1(img1)
    im2 = normalize1(img2)
    fim = normalize1(fuse)

    # Set up some constant values for experiment
    f0 = 15.3870
    f1 = 1.3456
    a = 0.7622

    # Parameters for local contrast computation
    k = 1
    h = 1
    p = 3
    q = 2
    Z = 0.0001
    sigma = 2

    # Calculate the quality Q
    hang, lie = im1.shape

    # DoG filter
    HH = hang // 30
    LL = lie // 30

    # Frequency space
    u, v = freqspace(hang, lie)
    u = LL * u
    v = HH * v
    r = np.sqrt(u**2 + v**2)

    Sd = np.exp(-(r / f0)**2) - a * np.exp(-(r / f1)**2)

    # Adjust the size of Sd to match the input image size
    Sd = Sd[:hang, :lie]

    # Contrast sensitivity filtering
    fim1 = apply_dog_filter(im1, Sd)
    fim2 = apply_dog_filter(im2, Sd)
    ffim = apply_dog_filter(fim, Sd)

    # Local contrast computation
    G1 = gaussian2d(hang, lie, 2)
    G2 = gaussian2d(hang, lie, 4)

    # Filtering in frequency domain
    C1 = contrast(G1, G2, fim1)
    C1 = np.abs(C1)
    C1P = (k * (C1 ** p)) / (h * (C1 ** q) + Z)

    C2 = contrast(G1, G2, fim2)
    C2 = np.abs(C2)
    C2P = (k * (C2 ** p)) / (h * (C2 ** q) + Z)

    Cf = contrast(G1, G2, ffim)
    Cf = np.abs(Cf)
    CfP = (k * (Cf ** p)) / (h * (Cf ** q) + Z)

    # Contrast preservation calculation
    mask1 = C1P < CfP
    Q1F = (C1P / CfP) * mask1 + (CfP / C1P) * (~mask1)

    mask2 = C2P < CfP
    Q2F = (C2P / CfP) * mask2 + (CfP / C2P) * (~mask2)

    # Saliency map generation
    ramda1 = (C1P ** 2) / (C1P ** 2 + C2P ** 2)
    ramda2 = (C2P ** 2) / (C1P ** 2 + C2P ** 2)

    # Global quality map
    Q = ramda1 * Q1F + ramda2 * Q2F

    res = np.mean(Q)
    return res

# %%
import numpy as np
from sklearn.preprocessing import normalize

def normalize1(img):
    return (img - np.min(img)) / (np.max(img) - np.min(img))

def ncc(img1, img2):
    img1_mean = np.mean(img1)
    img2_mean = np.mean(img2)
    
    img1 = img1 - img1_mean
    img2 = img2 - img2_mean
    
    numerator = np.sum(img1 * img2)
    denominator = np.sqrt(np.sum(img1**2) * np.sum(img2**2))
    
    return numerator / denominator

def Qncie(im1, im2, fim, b=256, K=3):
    # Normalize images
    im1 = normalize1(im1)
    im2 = normalize1(im2)
    fim = normalize1(fim)

    # Calculate NCC
    NCCxy = ncc(im1, im2)
    NCCxf = ncc(im1, fim)
    NCCyf = ncc(im2, fim)

    # Construct the correlation matrix
    R = np.array([
        [1, NCCxy, NCCxf],
        [NCCxy, 1, NCCyf],
        [NCCxf, NCCyf, 1]
    ])

    # Compute eigenvalues
    r = np.linalg.eigvals(R)

    # Calculate HR
    HR = np.sum(r * np.log2(r / K) / K)
    HR = -HR / np.log2(b)

    # Calculate NCIE
    NCIE = 1 - HR

    return NCIE


# %%
# Calculate the quality metrics
qabf = Qabf(img1, img2, fuse)
qcb = Qcb(img1, img2, fuse)
qncie = Qncie(img1, img2, fuse)

# Print the results
print("Qabf:", qabf)
print("Qcb:", qcb)
print("Qncie:", qncie)

# %%
