"""Train SegmentFocus.  Run from the repo root:

    python -m scripts.train --feature-dim 32 32 32 --depth 4 --batch-size 4
    python -m scripts.train --feature-dim 32 32 32 --depth 4 --resume 23   # continue from model_23.pth
"""
import argparse

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--feature-dim', type=int, nargs='+', default=[32] * 6, help='channels per encoder/decoder level')
parser.add_argument('--depth', type=int, default=4, help='conv blocks per level')
parser.add_argument('--batch-size', type=int, default=4)
parser.add_argument('--grad-acc', type=int, default=3, help='batches accumulated per optimizer step (effective batch = batch-size * grad-acc)')
parser.add_argument('--data', choices=['coco', 'simulation'], default='coco', help='training data source')
parser.add_argument('--name', default=None, help='experiment folder name (default: segment_focus_<dim>_<depth>_<levels>)')
parser.add_argument('--epochs', type=int, default=300, help='last epoch number')
parser.add_argument('--resume', type=int, default=0, help='epoch of a checkpoint to resume from (0 = from scratch)')
args = parser.parse_args()
#%%
import gc
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import tensorflow as tf
import numpy as np
import albumentations as A
import torch
from src.dataset.train_val import create_split
from src.dataset.coco_dataset import COCODataset
from src.dataset.test import MFI_Dataset 
from src.fusionModel.dataSimulation.algorithm.util.gaussianBlur import RandomGaussianBlur
from config.data_pipeline_config import get_train_val_pipeline_config
from utils.data import save_data_plots
from config.data_pipeline_config import get_test_pipeline_config
import torch._dynamo
torch._dynamo.config.suppress_errors = True
from src.fusionModel.nn.segment import SegmentFocus
from utils.train import convert_grayscale_mask_to_multiclass, mask_to_multiclass, check_and_replace_nan
from src.loss.train_loss import GALoss
from src.loss.losses import FFTLoss, EdgeLoss, MSELoss
from torch import optim
from torchvision.utils import make_grid
from torch.utils.data import DataLoader
from scripts.train_step import train_step
from scripts.val_step import val_step
from torch.utils.tensorboard import SummaryWriter
from src.dataset.get_dataset import train, val, test
from config.paths import EXP_ROOT
import pathlib

IMAGE_SIZE = 128
MULTIPLE_BLUR_CHOICES = 5

FEATURE_DIM = args.feature_dim
DEPTH = args.depth
exp_name = args.name or f'segment_focus_{FEATURE_DIM[0]}_{DEPTH}_{len(FEATURE_DIM)}'  # e.g. segment_focus_32_4_6
RESUME_FROM = args.resume
OUT_DIR = str(EXP_ROOT)
torch.set_float32_matmul_precision('medium')
torch.backends.cudnn.benchmark = True

pathlib.Path(f'{OUT_DIR}/{exp_name}/checkpoints').mkdir(parents=True, exist_ok=True)
pathlib.Path(f'{OUT_DIR}/{exp_name}/logs').mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = f'{OUT_DIR}/{exp_name}/checkpoints'
LOG_PATH = f'{OUT_DIR}/{exp_name}/logs'

train_data_iter = train(data=args.data, batch_ize=args.batch_size)
val_data_iter = val(batch_size=1)
# test_data_iter = test(dataset='RealMFF', batch_size=20)

# model
start_step = RESUME_FROM
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SegmentFocus(FEATURE_DIM, DEPTH)
model = model.to(device)
opt_model = model
opt_model = torch.compile(model)
if start_step > 0:
    ckpt = torch.load(f'{CHECKPOINT_PATH}/model_{start_step}.pth')
    opt_model.load_state_dict(ckpt['model_state_dict'])
# dummpy_out = model(torch.randn((1,3,12
# Pytorch hooks for model debuging
# activation = {}
# def getActivation(name):
#     def hook(model, input, output):
#         activation[name] = output
#     return hook

# encoder_hooks = []
# decoder_hooks = []
# encoder_hooks.append(opt_model.initial_feature_extractor(getActivation('initial_feature_extractor')))
# encoder_hooks.append(opt_model.encoder_blocks[0](getActivation('encoder1')))
# encoder_hooks.append(opt_model.encoder_blocks[1](getActivation('encoder2')))
# encoder_hooks.append(opt_model.encoder_blocks[2](getActivation('encoder3')))
# encoder_hooks.append(opt_model.encoder_blocks[3](getActivation('encoder4')))
# encoder_hooks.append(opt_model.encoder_blocks[4](getActivation('encoder5')))
# decoder_hooks.append(opt_model.decoder_blocks[0](getActivation('decoder1')))
# decoder_hooks.append(opt_model.decoder_blocks[1](getActivation('decoder2')))
# decoder_hooks.append(opt_model.decoder_blocks[2](getActivation('decoder3')))
# decoder_hooks.append(opt_model.decoder_blocks[3](getActivation('decoder4')))

# decoder_hooks.append(opt_model.output_conv_final(getActivation('output_conv_final')))
# decoder_hooks.append(opt_model.guided_filter(getActivation('guided_filter')))

# Training

train_steps = 150
grad_acc = 24

val_steps = 5
diffusion_mask_w = 0.5

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weight_decay = 0.0001
optimizer = optim.Adam(opt_model.parameters(), lr=0.0001, weight_decay=weight_decay)

criterion1 = MSELoss().to(device)
criterion2 = FFTLoss().to(device)
criterion3 = EdgeLoss(channels=3).to(device)
grad_acc = args.grad_acc

opt_model.train()
writer = SummaryWriter(LOG_PATH)
#%%
if start_step > 0:
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])

for epoch in range(start_step+1, args.epochs + 1):
    train_loss_sum = 0
    n_train_batches = 0
    val_loss = 0
    opt_model.train()
    for i, data in enumerate(train_data_iter):
        model, optimizer, batch_loss = train_step(data, opt_model, [criterion1, criterion2, criterion3], None, optimizer, grad_acc, start_step, writer, device)
        train_loss_sum += batch_loss
        n_train_batches += 1

        if (i + 1) % grad_acc == 0:  # step once every `grad_acc` batches
            # print(f"Epoch {epoch+1}, Batch {i+1}, Loss: {loss.item()}")
            optimizer.step()
            optimizer.zero_grad()

        if n_train_batches >= train_steps: break

    val_loss = val_step(val_data_iter, opt_model, [criterion1, criterion2, criterion3], None, val_steps, epoch, writer, device)

    train_loss = train_loss_sum / max(n_train_batches, 1)  # mean per-batch loss (val_step already returns a mean)

    writer.add_scalar('Loss/train', train_loss, epoch)
    writer.add_scalar('Loss/val', val_loss, epoch)
    
    print(f"Epoch {epoch}, Train Loss: {train_loss}, Val Loss: {val_loss}")

    torch.save(
        {
            'epoch': epoch,
            'model_state_dict': opt_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': val_loss,
        },CHECKPOINT_PATH+f'/model_{epoch}.pth'
    )

writer.close()
# %%
