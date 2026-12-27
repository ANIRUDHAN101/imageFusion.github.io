"""Train SegmentFocus on simulated COCO pairs.

    python -m scripts.train                                                  # the published settings
    python -m scripts.train --resume experiments/segment_focus/model_23.pth  # continue a run

Writes model_<epoch>.pth, best.pth (lowest validation loss) and TensorBoard logs to experiments/<name>/.
"""
import argparse
from itertools import islice

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from fusion import paths
from fusion.data import CocoPairs, denormalize
from fusion.losses import FusionLoss
from fusion.model import SegmentFocus, clean_state_dict


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="segment_focus", help="folder name under experiments/")
    parser.add_argument("--feature-dim", type=int, nargs="+", default=[32, 32, 32], help="channels per level")
    parser.add_argument("--depth", type=int, default=4, help="conv blocks per level")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--steps", type=int, default=150, help="batches per epoch")
    parser.add_argument("--batch-size", type=int, default=2, help="2 needs about 9 GB of GPU memory at size 512")
    parser.add_argument("--grad-acc", type=int, default=6, help="batches per optimizer step")
    parser.add_argument("--size", type=int, default=512, help="training image size")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", help="checkpoint to continue from")
    return parser.parse_args()


def predict(model, batch, device):
    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    fused, weights = model(batch["source_1"], batch["source_2"], batch["target"], batch["mask"])
    return fused, weights, batch


def train_epoch(model, loader, criterion, optimizer, args, device):
    model.train()
    optimizer.zero_grad()
    total = n = 0
    for batch in islice(loader, args.steps):
        fused, _, batch = predict(model, batch, device)
        loss = criterion(fused, batch["target"])
        (loss / args.grad_acc).backward()
        total, n = total + loss.item(), n + 1
        if n % args.grad_acc == 0:
            optimizer.step()
            optimizer.zero_grad()
    return total / n


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total = 0
    for batch in loader:
        fused, weights, batch = predict(model, batch, device)
        total += criterion(fused, batch["target"]).item()
    preview = [denormalize(fused[0]), denormalize(batch["target"][0]), weights[0], batch["mask"][0]]
    return total / len(loader), torch.stack(preview)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    out = paths.EXPERIMENTS / args.name
    out.mkdir(parents=True, exist_ok=True)

    train_set = CocoPairs(paths.COCO_IMAGES, paths.COCO_MASKS, "train", args.size)
    val_set = CocoPairs(paths.COCO_IMAGES, paths.COCO_MASKS, "val", args.size)
    options = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, drop_last=True, **options)
    val_loader = DataLoader(val_set, args.batch_size, **options)

    model = SegmentFocus(args.feature_dim, args.depth).to(device)
    criterion = FusionLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    epoch, best = 0, float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(clean_state_dict(ckpt["model_state_dict"]))
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        epoch, best = ckpt["epoch"], ckpt["best"]
    compiled = torch.compile(model)  # shares its weights with `model`

    with SummaryWriter(str(out / "logs")) as writer:
        for epoch in range(epoch + 1, args.epochs + 1):
            train_loss = train_epoch(compiled, train_loader, criterion, optimizer, args, device)
            val_loss, preview = validate(compiled, val_loader, criterion, device)
            print(f"epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}", flush=True)
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_images("fused, target, weights, mask", preview, epoch)

            improved = val_loss < best
            best = min(best, val_loss)
            ckpt = {
                "epoch": epoch,
                "config": {"feature_dim": args.feature_dim, "depth": args.depth},
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": val_loss,
                "best": best,
            }
            torch.save(ckpt, out / f"model_{epoch}.pth")
            if improved:
                torch.save(ckpt, out / "best.pth")


if __name__ == "__main__":
    main()
