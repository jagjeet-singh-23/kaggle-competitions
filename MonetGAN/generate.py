"""Trained G_pm se saari 7,038 photos ko Monet banao aur images.zip likho. Kaggle ka
submission format yahi tha: 7,000-10,000 JPEG, 256x256x3, ek zip mein.

    python3 generate.py --name base          # runs/base/ckpt.pt -> runs/base/images.zip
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
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = RUNS / args.name
    state = torch.load(out / "ckpt.pt", map_location=device)
    g = Generator().to(device)
    g.load_state_dict(state["G_pm"])
    print(f"G_pm: epoch {state['epoch']}, step {state['step']}")

    photos = images("photo")
    with zipfile.ZipFile(out / "images.zip", "w", zipfile.ZIP_STORED) as z:  # JPEG pehle se compressed
        for i in range(0, len(photos), BATCH):
            batch = photos[i : i + BATCH]
            fake = to_uint8(g(torch.stack([load(p) for p in batch]).to(device))).cpu()
            for p, jpg in zip(batch, encode_jpeg(list(fake), quality=args.quality)):
                z.writestr(f"{p.stem}.jpg", jpg.numpy().tobytes())
    print(f"{len(photos)} images -> {out / 'images.zip'}")


if __name__ == "__main__":
    main()
