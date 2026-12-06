"""Competition images: 300 Monet paintings and 7,038 photos, all 256x256 JPEG.

Images live in $MONET_DATA (default: ./data, a symlink to the SSD), laid out the way
`../fetch_data.sh monet` writes them:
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
JITTER = 286 / 256  # paper: resize to 286, then take a random 256 crop


def images(kind):
    """kind is 'monet' or 'photo'. Paths are sorted so the order is the same on every machine."""
    d = DATA / f"{kind}_jpg"
    # The SSD is exFAT: macOS keeps each file's xattrs in `._<name>.jpg`, which is not a JPEG.
    files = sorted(p for p in d.glob("*.jpg") if not p.name.startswith("._"))
    if not files:
        raise FileNotFoundError(f"no JPEGs in {d} -- run `../fetch_data.sh monet` first")
    return files


def load(path):
    """JPEG -> float [3, H, W] in [-1, 1], the same range the generator's Tanh outputs."""
    return decode_image(str(path), ImageReadMode.RGB).float() / 127.5 - 1


def to_uint8(x):
    """[-1, 1] float -> uint8 [0, 255], for writing JPEGs and for MiFID."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def resize(x, size):
    return F.interpolate(x[None], size=(size, size), mode="bilinear", antialias=True)[0]


class Unpaired(Dataset):
    """Each item is a (photo, monet) pair with no relation between the two: CycleGAN does
    not need paired data. The photo comes from the index and the Monet is random, so every
    epoch makes new pairs. The randomness comes from torch, not numpy, because DataLoader
    gives each worker a different torch seed but not a different numpy seed.

    size < 256 is only for --smoke and the selftest (small images, fast runs).
    jitter: upscale a little, then random crop. 300 Monets are very few, so together with
    the flip this augmentation stops the discriminator from memorizing them.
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

        # Each worker gets its own copy of the dataset; if they all shared one RNG,
        # worker 0 and worker 1 would pick the same Monets.
        ds = Unpaired(64, jitter=False)
        ds.photo = ds.photo[:1] * 64
        picks = torch.cat([m.flatten(1)[:, 0] for _, m in DataLoader(ds, batch_size=8, num_workers=2)])
        assert picks.unique().numel() == 3, "some Monets were never picked"
        a, b = picks.view(-1, 8)[:2]
        assert not torch.equal(a, b), "both workers picked the same Monets"
    DATA = real

    if (DATA / "monet_jpg").is_dir():
        assert len(images("monet")) == 300 and len(images("photo")) == 7038
        assert load(images("monet")[0]).shape == (3, 256, 256)
    print("data selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else print(__doc__)
