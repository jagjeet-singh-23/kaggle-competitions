"""Local MiFID: the paintings in images.zip vs the 300 real Monets. Lower is better.

MiFID = FID / d_thr. FID measures how far apart the distributions of the Inception
features of the fake and the real images are. d = the cosine distance from each fake to
its nearest real image, averaged over all fakes. If d < 0.1 (the fakes look like copies
of real paintings), then d_thr = d and the score goes up; otherwise d_thr = 1 and
MiFID = FID.

This number is not directly comparable with the Kaggle LB: Kaggle's real set was hidden
and it used the TF Inception, and here there are only 300 real images, which biases FID
upwards. It is good enough for comparing our own runs with each other.
Inception runs on MPS (~106 img/s on the M4 vs ~12 on CPU, features equal to within
1.6e-5), but the float64 MiFID math runs on CPU, because MPS has no float64. The first
run downloads the Inception weights (~90 MB).

    python3 mifid.py runs/base/images.zip
    python3 mifid.py --photos        # score of the unchanged photos: the baseline to beat
"""
import sys
import zipfile

import torch
from torch import nn
from torchmetrics.image.fid import NoTrainInceptionV3
from torchmetrics.image.mifid import MemorizationInformedFrechetInceptionDistance
from torchvision.io import ImageReadMode, decode_image

from data import images

BATCH = 64
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class Inception(nn.Module):
    """The FID Inception (2048 features) on DEVICE; returns the features on the CPU."""

    def __init__(self):
        super().__init__()
        self.net = NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).to(DEVICE)

    def forward(self, x):
        return self.net(x.to(DEVICE)).cpu()


def chunks(imgs):
    batch = []
    for img in imgs:
        batch.append(img)
        if len(batch) == BATCH:
            yield torch.stack(batch)
            batch = []
    if batch:
        yield torch.stack(batch)


def from_zip(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not 7000 <= len(names) <= 10000:
            print(f"warning: {len(names)} images; Kaggle asked for 7,000-10,000")
        for n in names:
            yield decode_image(torch.frombuffer(bytearray(z.read(n)), dtype=torch.uint8), ImageReadMode.RGB)


@torch.no_grad()
def score(fakes):
    """fakes: an iterable of uint8 [3, 256, 256] images."""
    m = MemorizationInformedFrechetInceptionDistance(feature=Inception())
    for b in chunks(decode_image(str(p), ImageReadMode.RGB) for p in images("monet")):
        m.update(b, real=True)
    n = 0
    for b in chunks(fakes):
        m.update(b, real=False)
        n += len(b)
        print(f"\r{n} fakes", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return m.compute().item()


def main():
    if sys.argv[1:] == ["--photos"]:
        fakes = (decode_image(str(p), ImageReadMode.RGB) for p in images("photo"))
    elif len(sys.argv) == 2:
        fakes = from_zip(sys.argv[1])
    else:
        sys.exit(__doc__)
    print(f"MiFID {score(fakes):.2f}")


if __name__ == "__main__":
    main()
