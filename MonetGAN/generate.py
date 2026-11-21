"""Turn all 7,038 photos into Monets with a trained G_pm and write images.zip. This was
Kaggle's submission format: 7,000-10,000 JPEGs, 256x256x3, in one zip.

    python3 generate.py --name base             # runs/base/ckpt.pt -> runs/base/images.zip
    python3 generate.py --name base --epoch 12  # runs/base/G_pm/e012.pt -> images_e012.zip
"""

import argparse
import zipfile

import torch
from torchvision.io import encode_jpeg

from data import images, load, to_uint8
from train import RUNS, make_generator

BATCH = 16


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--epoch", type=int, help="load G_pm/eNNN.pt instead of ckpt.pt")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = RUNS / args.name
    g = make_generator(args.name).to(device)  # transpose or resize, per config.json
    if args.epoch is None:
        state = torch.load(out / "ckpt.pt", map_location=device)
        g.load_state_dict(state["G_pm"])
        print(f"G_pm: epoch {state['epoch']}, step {state['step']}")
        dest = out / "images.zip"
    else:
        path = out / "G_pm" / f"e{args.epoch:03d}.pt"
        g.load_state_dict(torch.load(path, map_location=device))
        print(f"G_pm: {path}")
        dest = out / f"images_e{args.epoch:03d}.zip"

    photos = images("photo")
    # ZIP_STORED: JPEGs are already compressed
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as z:
        for i in range(0, len(photos), BATCH):
            batch = photos[i : i + BATCH]
            fake = to_uint8(g(torch.stack([load(p) for p in batch]).to(device))).cpu()
            for p, jpg in zip(batch, encode_jpeg(list(fake), quality=args.quality)):
                z.writestr(f"{p.stem}.jpg", jpg.numpy().tobytes())
    print(f"{len(photos)} images -> {dest}")


if __name__ == "__main__":
    main()
