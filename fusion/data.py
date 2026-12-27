"""Training pairs made from COCO, and loaders for the real test sets.

There is no large set of real photo pairs with a sharp ground truth, so training pairs are simulated: take a
sharp COCO photo and the mask of its main object, blur the object in one copy and the background in the other.
"""
import random
from pathlib import Path

import albumentations as A
import cv2
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import gaussian_blur, normalize, to_tensor

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def read_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_input(image):
    """uint8 RGB image (H, W, 3) -> normalised tensor (3, H, W)."""
    return normalize(to_tensor(image), MEAN, STD)


def denormalize(x):
    """Undo to_input: back to [0, 1] RGB."""
    mean, std = (torch.tensor(v, device=x.device).view(3, 1, 1) for v in (MEAN, STD))
    return (x * std + mean).clamp(0, 1)


def simulate_defocus(image, mask, max_blurs=50, rng=random):
    """Make two differently focused copies of a sharp image.

    The blur is a small Gaussian applied a random number of times.

    Args:
        image: sharp image (3, H, W).
        mask: object mask (3, H, W), 1 on the object.

    Returns:
        (object blurred, background blurred, focus), where focus is 0 on the background, 1 on the object and
        0.5 in the band around the object where its blur spreads into the background.
    """
    blurred, spread = image, mask
    for _ in range(max(1, rng.randrange(max_blurs))):
        blurred = gaussian_blur(blurred, 3, (1, 30))
        spread = gaussian_blur(spread, 3, (1, 30))
    spread = (1 - mask) * spread + mask

    object_blurred = torch.where(spread <= 0.1, image, blurred)
    background_blurred = (1 - mask) * blurred + mask * image
    focus = torch.where(spread <= 0.1, 0.0, torch.where(spread <= 0.7, 0.5, 1.0))
    return object_blurred, background_blurred, focus


class CocoPairs(Dataset):
    """Simulated training pairs. The last `n_val` images are held out for validation, with a fixed blur each."""

    def __init__(self, images, masks, split="train", size=512, n_val=100):
        self.images, self.masks, self.split = Path(images), Path(masks), split
        names = sorted(p.name for p in self.masks.glob("*.jpg")) if self.masks.is_dir() else []
        if len(names) <= n_val:
            raise FileNotFoundError(
                f"found {len(names)} masks in {self.masks}, need more than {n_val}. "
                "Run `python -m scripts.prepare_coco` first (see 'Training images' in the README)."
            )
        self.names = names[-n_val:] if split == "val" else names[:-n_val]
        steps = [A.Resize(height=size, width=size)]
        if split == "train":
            steps += [A.Rotate(limit=45), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)]
        # the mask is transformed like an image, then made binary again below
        self.transform = A.Compose(steps, additional_targets={"mask": "image"}, is_check_shapes=False)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        out = self.transform(image=read_rgb(self.images / name), mask=read_rgb(self.masks / name))
        image = to_input(out["image"])
        mask = (to_tensor(out["mask"]) > 0.5).float()
        rng = random.Random(index) if self.split == "val" else random
        source_1, source_2, focus = simulate_defocus(image, mask, rng=rng)
        focus = focus[0]
        classes = torch.stack([focus == 0, focus == 0.5, focus == 1]).float()  # sharp in 1, edge band, sharp in 2
        return {"source_1": source_1, "source_2": source_2, "target": image, "mask": classes}


class TestPairs(Dataset):
    """Real photo pairs: <root>/source_1, <root>/source_2 and optionally <root>/full_clear, matched by sorted name."""

    def __init__(self, root):
        root = Path(root)
        if not (root / "source_1").is_dir():
            raise FileNotFoundError(f"no source_1/ folder in {root} (see 'Test sets' in the README)")
        folders = [root / n for n in ("source_1", "source_2", "full_clear") if (root / n).is_dir()]
        files = [sorted(p for p in folder.iterdir() if p.is_file()) for folder in folders]
        if len({len(f) for f in files}) != 1:
            raise ValueError(f"folders in {root} do not hold the same number of images")
        self.items = list(zip(*files))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        paths = self.items[index]
        images = [read_rgb(p) for p in paths]
        return {
            "name": paths[0].stem,
            "source_1": images[0],
            "source_2": images[1],
            "target": images[2] if len(images) == 3 else None,
        }
