"""Set up the training images: COCO train2017 photos, plus one object mask per photo.

    python -m scripts.prepare_coco --download --limit 2000   # small set to try things out (about 350 MB)
    python -m scripts.prepare_coco --download                # everything (about 20 GB)
    python -m scripts.prepare_coco                           # you already have COCO: only make the masks

The mask is the largest annotated object in the photo. Files that already exist are kept, so the script can be
stopped and started again.
"""
import argparse
import json
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import cv2
from pycocotools import mask as coco_mask

from fusion import paths

COCO_URL = "http://images.cocodataset.org"


def download(url, target, progress=False):
    """Download to a .part file first; a second call continues where an interrupted one stopped."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206:  # the server sends the whole file
            done = 0
        total = done + int(response.headers["Content-Length"])
        with open(part, "ab" if done else "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if progress:
                    print(f"\r  {done / 1e6:.0f} of {total / 1e6:.0f} MB", end="", flush=True)
    if progress:
        print()
    if done != total:
        raise OSError(f"{url}: connection lost, run the same command again to continue")
    part.rename(target)


def largest_objects(annotation_file):
    """-> [(file name, height, width, segmentation)] for every image with at least one object."""
    data = json.loads(annotation_file.read_text())
    largest = {}
    for ann in data["annotations"]:
        best = largest.get(ann["image_id"])
        if best is None or ann["area"] > best["area"]:
            largest[ann["image_id"]] = ann
    images = sorted((im for im in data["images"] if im["id"] in largest), key=lambda im: im["file_name"])
    return [(im["file_name"], im["height"], im["width"], largest[im["id"]]["segmentation"]) for im in images]


def make_mask(item, folder):
    name, height, width, segmentation = item
    target = folder / name
    if target.exists():
        return
    if isinstance(segmentation, list):  # polygons
        rle = coco_mask.merge(coco_mask.frPyObjects(segmentation, height, width))
    else:
        rle = coco_mask.frPyObjects(segmentation, height, width)
    if not cv2.imwrite(str(target), coco_mask.decode(rle) * 255):
        raise OSError(f"cannot write {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="download COCO (otherwise it must be in place already)")
    parser.add_argument("--limit", type=int, help="use only the first N photos")
    args = parser.parse_args()

    if args.download and not paths.COCO_ANNOTATIONS.exists():
        archive = paths.DATA / "coco" / "annotations_trainval2017.zip"
        print("downloading the annotations (241 MB) ...")
        download(f"{COCO_URL}/annotations/{archive.name}", archive, progress=True)
        with zipfile.ZipFile(archive) as z:
            z.extract("annotations/instances_train2017.json", paths.DATA / "coco")
        archive.unlink()
    if not paths.COCO_ANNOTATIONS.exists():
        raise SystemExit(f"{paths.COCO_ANNOTATIONS} not found: add --download, or put COCO there")

    print("reading the annotations ...")
    items = largest_objects(paths.COCO_ANNOTATIONS)[: args.limit]
    missing = [name for name, *_ in items if not (paths.COCO_IMAGES / name).exists()]
    if missing and not args.download:
        raise SystemExit(f"{len(missing)} photos are missing in {paths.COCO_IMAGES}: add --download to get them")
    if missing and args.limit:
        print(f"downloading {len(missing)} photos ...")
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda n: download(f"{COCO_URL}/train2017/{n}", paths.COCO_IMAGES / n), missing))
    elif missing:
        archive = paths.COCO_IMAGES.parent / "train2017.zip"
        print("downloading all photos (18 GB, this takes a while) ...")
        download(f"{COCO_URL}/zips/train2017.zip", archive, progress=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(archive.parent)
        archive.unlink()

    print(f"making {len(items)} masks ...")
    paths.COCO_MASKS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        list(pool.map(partial(make_mask, folder=paths.COCO_MASKS), items, chunksize=256))
    print(f"done: photos in {paths.COCO_IMAGES}, masks in {paths.COCO_MASKS}")


if __name__ == "__main__":
    main()
