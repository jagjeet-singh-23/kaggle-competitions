"""Competition ki images: 300 Monet paintings aur 7,038 photos, sab 256x256 JPEG.

Images $MONET_DATA (default: ./data, SSD ka symlink) mein hongi, jaisa
`../fetch_data.sh monet` rakhta hai:
    data/monet_jpg/*.jpg
    data/photo_jpg/*.jpg

    python3 data.py --selftest
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image

DATA = Path(os.environ.get("MONET_DATA", Path(__file__).resolve().parent / "data"))
JITTER = 286 / 256  # paper: 286 tak bada karo, phir random 256 crop


def images(kind):
    """kind 'monet' ya 'photo'. Paths sorted hain, taaki order har machine par same rahe."""
    d = DATA / f"{kind}_jpg"
    # SSD exFAT hai: macOS wahan har file ke xattrs `._<name>.jpg` mein rakhta hai, jo JPEG nahi hai.
    files = sorted(p for p in d.glob("*.jpg") if not p.name.startswith("._"))
    if not files:
        raise FileNotFoundError(f"{d} mein koi JPEG nahi -- pehle `../fetch_data.sh monet` chalao")
    return files


def load(path):
    """JPEG -> float [3, H, W] in [-1, 1]. Generator ka Tanh bhi isi range mein deta hai."""
    return decode_image(str(path), ImageReadMode.RGB).float() / 127.5 - 1


def to_uint8(x):
    """[-1, 1] float -> uint8 [0, 255], JPEG likhne aur MiFID ke liye."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def resize(x, size):
    return F.interpolate(x[None], size=(size, size), mode="bilinear", antialias=True)[0]


class Unpaired(Dataset):
    """Har item ek (photo, monet) jodi hai jinka aapas mein koi rishta nahi: CycleGAN ko
    paired data nahi chahiye. Photo index se aati hai aur Monet random, taaki har epoch
    mein nayi jodiyan banein. Randomness torch se hai, numpy se nahi, kyunki DataLoader
    har worker ka torch seed alag set karta hai, numpy ka nahi.

    size < 256 sirf --smoke aur selftest ke liye hai (chhoti images, tez run).
    jitter: thoda bada karke random crop. 300 Monet bahut kam hain, isliye flip ke saath
    yeh augmentation discriminator ko unhe ratne se rokta hai.
    """

    def __init__(self, size=256, jitter=True):
        self.photo, self.monet = images("photo"), images("monet")
        self.size, self.jitter = size, jitter

    def __len__(self):
        return len(self.photo)

    def augment(self, x):
        if self.jitter:
            big = round(self.size * JITTER)
            x = resize(x, big)
            i, j = (int(v) for v in torch.randint(0, big - self.size + 1, (2,)))
            x = x[:, i : i + self.size, j : j + self.size]
        elif x.shape[-1] != self.size:
            x = resize(x, self.size)
        if torch.rand(()) < 0.5:
            x = x.flip(-1)
        return x

    def __getitem__(self, i):
        m = int(torch.randint(len(self.monet), ()))
        return self.augment(load(self.photo[i])), self.augment(load(self.monet[m]))


def selftest():
    import tempfile

    from torch.utils.data import DataLoader
    from torchvision.io import encode_jpeg

    global DATA
    real = DATA
    with tempfile.TemporaryDirectory() as d:
        DATA = Path(d)
        for kind, n in (("monet", 3), ("photo", 4)):
            (DATA / f"{kind}_jpg").mkdir()
            for k in range(n):
                img = torch.full((3, 256, 256), 40 * k + (kind == "monet") * 120, dtype=torch.uint8)
                (DATA / f"{kind}_jpg" / f"{k}.jpg").write_bytes(encode_jpeg([img], quality=100)[0].numpy())

        x = load(DATA / "photo_jpg" / "2.jpg")
        assert x.shape == (3, 256, 256) and x.min() >= -1 and x.max() <= 1
        assert (to_uint8(x).int() - 80).abs().max() <= 1, "load -> to_uint8 round trip"

        for size, jitter in ((256, True), (64, True), (64, False)):
            p, m = Unpaired(size, jitter)[1]
            assert p.shape == m.shape == (3, size, size), (size, jitter, p.shape)
            assert p.min() >= -1 and p.max() <= 1

        # Har worker ko dataset ki copy milti hai; agar sabka RNG ek hi hota, toh
        # worker 0 aur worker 1 same Monet chunte.
        ds = Unpaired(64, jitter=False)
        ds.photo = ds.photo[:1] * 64
        picks = torch.cat([m.flatten(1)[:, 0] for _, m in DataLoader(ds, batch_size=8, num_workers=2)])
        assert picks.unique().numel() == 3, "kuch Monet kabhi nahi chune gaye"
        a, b = picks.view(-1, 8)[:2]
        assert not torch.equal(a, b), "dono workers ne same Monet chune"
    DATA = real

    if (DATA / "monet_jpg").is_dir():
        assert len(images("monet")) == 300 and len(images("photo")) == 7038
        assert load(images("monet")[0]).shape == (3, 256, 256)
    print("data selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else print(__doc__)
