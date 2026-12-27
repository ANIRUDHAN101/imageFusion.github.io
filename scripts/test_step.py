#%%
from skimage.metrics import structural_similarity, normalized_mutual_information, variation_of_information
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
import torch
from torchvision.utils import save_image
from src.dataset.get_dataset import test
import os
import pathlib

transform = transforms.Compose([
    # transforms.Resize((128, 12)),
    # transforms.ToTensor(),
    # transforms.Normalize(mean=MEAN, std=STD)
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

from config.paths import EXP_ROOT
OUT_DIR = str(EXP_ROOT)

#%%
def test_step(model, dataset, device, val_data, exp_name):
    pathlib.Path(f'{OUT_DIR}/{exp_name}/{val_data}/full_clear').mkdir(parents=True, exist_ok=True) 
    pathlib.Path(f'{OUT_DIR}/{exp_name}/{val_data}/mask').mkdir(parents=True, exist_ok=True) 

    model = model.eval()
    with torch.no_grad():
        for i, image in enumerate(dataset):  # Iterate through the dataset
            image['source_1'] = transform(image['source_1'])
            image['source_2'] = transform(image['source_2'])
            # image['full_clear'] = transform(image['full_clear'])

            prediction, mask, _ = model(
                image['source_1'].to(device), 
                image['source_2'].to(device), 
                image['source_1'].to(device), 
                gt_mask = torch.ones_like( image['source_1'].to(device)))
            
            output_image_path = os.path.join(OUT_DIR, exp_name, val_data,'full_clear', f'output_{i+1}.png')
            output_mask_path = os.path.join(OUT_DIR, exp_name, val_data, 'mask', f'mask_{i+1}.png')

            prediction = inv_normalize(prediction)

            save_image(prediction, output_image_path)
            save_image(mask, output_mask_path)
            print(i)
            
#%%
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fuse a test set with a trained checkpoint.\n"
        "  python -m scripts.test_step --model-name segment_focus_32_4_3 --epoch 57 --feature-dim 32 32 32 --depth 4 --dataset MFFW",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model-name', required=True, help='experiment folder under the experiments root')
    parser.add_argument('--epoch', type=int, required=True, help='checkpoint number (model_<epoch>.pth)')
    parser.add_argument('--feature-dim', type=int, nargs='+', required=True, help='must match the trained model')
    parser.add_argument('--depth', type=int, required=True, help='must match the trained model')
    parser.add_argument('--dataset', choices=['Lytro', 'MFFW', 'MFI-WHU', 'RealMFF'], default='MFFW')
    args = parser.parse_args()

    from src.fusionModel.nn.segment import SegmentFocus
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SegmentFocus(args.feature_dim, args.depth).to(device)
    opt_model = torch.compile(model)
    ckpt = torch.load(f'{OUT_DIR}/{args.model_name}/checkpoints/model_{args.epoch}.pth', map_location=device)
    opt_model.load_state_dict(ckpt['model_state_dict'])

    test_step(opt_model, dataset=test(args.dataset, batch_size=1), device=device,
              val_data=args.dataset, exp_name=args.model_name)


if __name__ == "__main__":
    main()
