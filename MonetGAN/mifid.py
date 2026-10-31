"""Local MiFID: images.zip ki paintings vs 300 asli Monet. Kam = behtar.

MiFID = FID / d_thr. FID batata hai ki fake aur asli images ke Inception features ki
distributions kitni door hain. d = har fake ki sabse paas wali asli image se cosine
distance, sab fakes ka average. Agar d < 0.1 (fakes asli paintings ki copy jaise lagte
hain), toh d_thr = d aur score badh jaata hai; warna d_thr = 1 aur MiFID = FID.

Yeh number Kaggle LB se seedha compare nahi hoga: Kaggle ka real set hidden tha aur
uska Inception TF wala tha, aur yahan sirf 300 real images hain, jisse FID upar ki taraf
biased hai. Apne runs ko aapas mein compare karne ke liye kaafi hai.
Inception MPS par chalta hai (M4 par ~106 img/s vs CPU ~12, features 1.6e-5 tak same),
lekin MiFID ka float64 hisaab CPU par, kyunki MPS float64 nahi karta. Pehli baar
Inception weights (~90 MB) download hote hain.

    python3 mifid.py runs/base/images.zip
    python3 mifid.py --photos        # bina badle photos ka score: yeh baseline harana hai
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
    """FID wala Inception (2048 features) DEVICE par; features CPU par lautata hai."""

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
            print(f"warning: {len(names)} images; Kaggle 7,000-10,000 maangta tha")
        for n in names:
            yield decode_image(torch.frombuffer(bytearray(z.read(n)), dtype=torch.uint8), ImageReadMode.RGB)


@torch.no_grad()
def score(fakes):
    """fakes: uint8 [3, 256, 256] images ka iterable."""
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
