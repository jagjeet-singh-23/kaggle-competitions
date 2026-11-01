"""Trained G_pm se saari 7,038 photos ko Monet banao aur images.zip likho. Kaggle ka
submission format yahi tha: 7,000-10,000 JPEG, 256x256x3, ek zip mein.

    python3 generate.py --name base             # runs/base/ckpt.pt -> runs/base/images.zip
    python3 generate.py --name base --epoch 12  # runs/base/G_pm/e012.pt -> images_e012.zip
"""

import argparse
import zipfile

import torch
from torchvision.io import encode_jpeg

from data import images, load, to_uint8
from model import Generator
from train import RUNS

BATCH = 16


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--epoch", type=int, help="G_pm/eNNN.pt, ckpt.pt ki jagah")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = RUNS / args.name
    g = Generator().to(device)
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
    # ZIP_STORED: JPEG pehle se compressed hai
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as z:
        for i in range(0, len(photos), BATCH):
            batch = photos[i : i + BATCH]
            fake = to_uint8(g(torch.stack([load(p) for p in batch]).to(device))).cpu()
            for p, jpg in zip(batch, encode_jpeg(list(fake), quality=args.quality)):
                z.writestr(f"{p.stem}.jpg", jpg.numpy().tobytes())
    print(f"{len(photos)} images -> {dest}")


if __name__ == "__main__":
    main()
