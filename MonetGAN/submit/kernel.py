"""MonetGAN submission kernel (Kaggle code competition gan-getting-started).

base run ke e028 G_pm (local MiFID 107.52) se competition ki saari photos ko Monet banao
aur /kaggle/working/images.zip likho. Weights, model.py aur data.py private dataset
jagjeetsingh23/monetgan-weights se aate hain (dataset/ folder dekho). Loop generate.py
jaisa hi hai.

Local check ke liye KAGGLE_INPUT aur KAGGLE_WORKING env se paths badal sakte ho.
"""

import os
import sys
import zipfile
from pathlib import Path

import torch
from torchvision.io import encode_jpeg

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORKING = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
WEIGHTS = "e028.pt"
BATCH = 16

# Kaggle mount ka exact folder naam badalta rehta hai, toh dhundh lo.
weights = next(INPUT.rglob(WEIGHTS))
photo_dir = next(p for p in INPUT.rglob("photo_jpg") if p.is_dir())
os.environ["MONET_DATA"] = str(photo_dir.parent)
sys.path.insert(0, str(weights.parent))
from data import images, load, to_uint8  # noqa: E402
from model import Generator  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"{weights} on {device}, photos from {photo_dir}", flush=True)
g = Generator().to(device).eval()
g.load_state_dict(torch.load(weights, map_location=device, weights_only=True))

photos = images("photo")
dest = WORKING / "images.zip"
# ZIP_STORED: JPEG pehle se compressed hai
with torch.no_grad(), zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as z:
    for i in range(0, len(photos), BATCH):
        batch = photos[i : i + BATCH]
        fake = to_uint8(g(torch.stack([load(p) for p in batch]).to(device))).cpu()
        for p, jpg in zip(batch, encode_jpeg(list(fake), quality=95)):
            z.writestr(f"{p.stem}.jpg", jpg.numpy().tobytes())
print(f"{len(photos)} images -> {dest}")
