"""Checkerboard check: does G stamp a fixed 2- or 4-pixel grid onto its outputs?

Both base e028 and pool e027 show a fine grid in flat areas (sky, fog). The suspect is
the two ConvTranspose2d layers (u128, u64): kernel 3 with stride 2 overlaps unevenly, so
neighbouring output pixels get different amounts of input (Odena et al. 2016,
"Deconvolution and Checkerboard Artifacts", Distill).

The test: average the power spectra of many images. Photo content sits in a different
place in every image, so it averages out into a smooth falloff. A grid that G puts at
the same pixel positions in every image adds up into a bright dot. In a 256 px image a
pattern that repeats every p pixels lands at frequency k = 256 / p:

    u64  (128 -> 256): period 2 at 256 px                 -> k = 128 (the highest)
    u128 (64 -> 128):  period 2 at 128 px = 4 px at 256    -> k = 64

The photos are the control: they are JPEGs, and JPEG's 8x8 blocks could give dots at
k = 32, 64, 96, 128 (on these photos they turned out too weak to show). For the same
reason the G outputs are used as float tensors here, never read back from images.zip
(quality-95 JPEGs). Results and the predictions made beforehand: PROBLEM.md.

Write down your prediction before running main: where do you expect dots for photos,
base and pool, and should base and pool differ? Before --init: does a G that has not
been trained at all already show the grid, with transpose and with resize?

    python3 fft_check.py --selftest
    python3 fft_check.py                   # base:28 pool:27 -> runs/pool/fft_spectra.png
    python3 fft_check.py base:28 resize:27 # any run:epoch; the png goes to the last run
    python3 fft_check.py --init            # untrained G, transpose vs resize
"""

import math
import sys

import torch
import torch.nn.functional as F
from data import images, load
from model import UPSAMPLE, Generator, init_weights
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import rgb_to_grayscale
from train import RUNS, make_generator

EPS = (
    1e-10  # added to the power before the log, so a zero power gives log(EPS), not -inf
)
N_PHOTOS, BATCH = 200, 16
DEFAULT_RUNS = ["base:28", "pool:27"]  # run:epoch, loads runs/<run>/G_pm/e<epoch>.pt
# (ky, kx) to report. The first six are where ConvTranspose2d should put dots; the last
# four could only light up from JPEG blocks.
FREQS = [
    (0, 64),
    (64, 0),
    (64, 64),
    (0, 128),
    (128, 0),
    (128, 128),
    (0, 32),
    (32, 0),
    (0, 96),
    (96, 0),
]


def hann_2d(h: int, w: int) -> torch.Tensor:
    """[h, w] window: 1 in the centre, falling smoothly to 0 at all four borders."""
    return torch.outer(
        torch.hann_window(h, periodic=False), torch.hann_window(w, periodic=False)
    )


def to_grayscale(x: torch.Tensor) -> torch.Tensor:
    """convert a RGB image to Grayscale"""
    return rgb_to_grayscale(x, num_output_channels=1).squeeze(1)


def spectrum(x: torch.Tensor) -> torch.Tensor:
    """Average log power spectrum of a batch of images.

    x: [N, 3, H, W] images. Returns [H, W]: log of the power at each frequency, averaged
    over the N images, with frequency 0 (DC) moved to the centre, (H // 2, W // 2).

    Steps:
      1. Grayscale: average the 3 channels -> [N, H, W].
      2. Subtract each image's own mean. The mean is the DC term; left in, it is so
         large that it drowns everything near the centre.
      3. Multiply by hann_2d(H, W), so every image fades to 0 at its borders. The FFT
         treats an image as if it tiled the plane, so the jump from the right edge back
         to the left edge would show up as a bright + along both axes.
      4. torch.fft.fft2 over the last two dims gives complex [N, H, W].
         Power = abs() ** 2.
      5. Average the power over the N images: average the power, not its log.
      6. torch.log(power + EPS), then torch.fft.fftshift to move DC to the centre.
    """
    grayscaled = to_grayscale(x)
    centered = grayscaled - grayscaled.mean(dim=(-2, -1), keepdim=True)
    hann = hann_2d(centered.shape[-2], centered.shape[-1])
    hann = centered * hann
    fft = torch.fft.fft2(hann)
    power = torch.abs(fft) ** 2
    avg_power = power.mean(dim=0)
    log_power = torch.log(avg_power + EPS)
    return torch.fft.fftshift(log_power)


def peak_ratio(spec: torch.Tensor, ky: int, kx: int, r: int = 6) -> float:
    """How many times more power frequency (ky, kx) has than its neighbourhood: ~1 means
    no peak. spec: a log spectrum from spectrum(), DC at the centre. Frequency k sits
    at index k + H // 2, wrapping around, so k = H // 2 is at the border (index 0)."""
    h, w = spec.shape
    py, px = (ky + h // 2) % h, (kx + w // 2) % w
    # Move the target to the centre so the box around it never falls off the edge.
    s = torch.roll(spec, (h // 2 - py, w // 2 - px), (0, 1))
    box = s[h // 2 - r : h // 2 + r + 1, w // 2 - r : w // 2 + r + 1].clone()
    peak = box[r, r].item()
    # The window spreads a peak over ~2 bins each way; leave those out of "neighbours".
    box[r - 2 : r + 3, r - 2 : r + 3] = float("nan")
    return math.exp(peak - box.nanmedian().item())


def save_panels(specs: dict[str, torch.Tensor], path):
    """Spectra side by side, each scaled to its own min..max, 2x nearest upscale."""
    size, label_h = 512, 28
    canvas = Image.new("RGB", (size * len(specs), size + label_h), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except OSError:
        font = ImageFont.load_default()
    for i, (name, s) in enumerate(specs.items()):
        g = ((s - s.min()) / (s.max() - s.min()) * 255).round().to(torch.uint8)
        g = g.repeat_interleave(2, 0).repeat_interleave(2, 1)
        canvas.paste(Image.fromarray(g.numpy()).convert("RGB"), (i * size, label_h))
        draw.text((i * size + 8, 4), name, fill="black", font=font)
    canvas.save(path)


def load_generators(runs: list[str]) -> dict[str, Generator]:
    """Each run:epoch, e.g. pool:27, becomes {"pool e027": G_pm from
    runs/pool/G_pm/e027.pt}, built with the architecture that run used."""
    gens = {}
    for arg in runs:
        if ":" not in arg:
            sys.exit(f"expected run:epoch, like pool:27, got {arg!r}")
        name, epoch = arg.split(":")
        g = make_generator(name)
        path = RUNS / name / "G_pm" / f"e{int(epoch):03d}.pt"
        g.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        gens[f"{name} e{int(epoch):03d}"] = g
    return gens


def untrained_generators() -> dict[str, Generator]:
    """One G per upsample mode, with the same init as train.py and no training: what the
    architecture does on its own."""
    gens = {}
    for mode in UPSAMPLE:
        torch.manual_seed(0)
        g = Generator(upsample=mode)
        init_weights(g)
        gens[f"{mode} init"] = g
    return gens


@torch.no_grad()
def main(argv: list[str]):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    photos = images("photo")
    pick = [photos[i] for i in torch.randperm(len(photos))[:N_PHOTOS].tolist()]
    x = torch.stack([load(p) for p in pick])

    if "--init" in argv:
        gens, path = untrained_generators(), RUNS / "fft_init.png"
    else:
        runs = [a for a in argv if not a.startswith("--")] or DEFAULT_RUNS
        gens = load_generators(runs)
        path = RUNS / runs[-1].split(":")[0] / "fft_spectra.png"

    specs = {"photos": spectrum(x)}
    for name, g in gens.items():
        g = g.to(device).eval()
        out = torch.cat([g(b.to(device)).cpu() for b in x.split(BATCH)])
        specs[name] = spectrum(out)

    w = max(11, *(len(n) + 2 for n in specs))
    print(f"peak ratio over {N_PHOTOS} images (~1 = no peak)")
    print(f"{'(ky, kx)':>11}" + "".join(f"{n:>{w}}" for n in specs))
    for ky, kx in FREQS:
        row = "".join(f"{peak_ratio(s, ky, kx):{w}.1f}" for s in specs.values())
        print(f"{(ky, kx)!s:>11}{row}")
    save_panels(specs, path)
    print(path)


def selftest():
    """spectrum() on synthetic images whose answer is known, at 64 px (so k = 32 is the
    highest frequency, period 2, and k = 16 is period 4)."""
    torch.manual_seed(0)
    n, c = 64, 32
    yy, xx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    checker = 1.0 - 2.0 * ((yy + xx) % 2)  # +1/-1 alternating: period 2 both ways
    stripes = torch.cos(torch.pi * xx / 2)  # period 4 along x only

    def smooth(k):
        """k smooth random images [k, 3, n, n] (8x8 noise, upscaled), like photo content."""
        low = torch.rand(k, 3, 8, 8) * 2 - 1
        return 0.5 * F.interpolate(low, size=(n, n), mode="bilinear")

    s = spectrum(torch.rand(4, 3, n, n))
    assert s.shape == (n, n), (
        f"spectrum returned {tuple(s.shape)}, expected ({n}, {n}): average the 3 "
        "channels first, and average over the N images"
    )
    flat = spectrum(torch.full((2, 3, n, n), 0.3))
    assert torch.isfinite(
        flat
    ).all(), "a flat image has zero power: use log(power + EPS)"

    s = spectrum(smooth(8))
    py, px = divmod(int(s.argmax()), n)
    assert abs(py - c) <= 2 and abs(px - c) <= 2, (
        f"smooth images have most power at low frequencies, which belong at the centre "
        f"({c}, {c}); the brightest point is ({py}, {px}). Did you fftshift?"
    )

    # A ramp across x jumps from +1 back to -1 at the borders. Without the window that
    # jump puts power at every kx; with it the power falls off fast.
    a = torch.rand(4, 1, 1, 1) + 0.5
    ramp = (a * (xx / (n - 1) * 2 - 1)).expand(4, 3, n, n)
    s = spectrum(ramp)
    falloff = (s[c, c + 2] - s[c, c + 28]).item()
    assert falloff > 12, (
        f"for a ramp, log power drops only {falloff:.1f} from kx = 2 to kx = 28: "
        "multiply by hann_2d before the FFT"
    )

    s = spectrum(smooth(8) + 0.05 * checker)
    r = peak_ratio(s, c, c)
    assert r > 100, (
        f"a checkerboard should give a strong peak at k = ({c}, {c}), which is the "
        f"corner after fftshift; peak ratio {r:.1f}. Did you fftshift?"
    )
    r = peak_ratio(s, c // 2, c // 2)
    assert r < 3, f"no pattern at k = ({c // 2}, {c // 2}), but peak ratio {r:.1f}"

    s = spectrum(smooth(8) + 0.05 * stripes)
    r_x, r_y = peak_ratio(s, 0, c // 2), peak_ratio(s, c // 2, 0)
    assert r_x > 100 and r_y < 3, (
        f"stripes along x should peak at (ky, kx) = (0, {c // 2}), not ({c // 2}, 0); "
        f"peak ratios {r_x:.1f} and {r_y:.1f}. fft2 over the last two dims?"
    )

    # Offsets 3 and -1: one mean for the whole batch (1) would still leave +2 and -2
    # behind, so each image needs its own mean.
    offsets = torch.tensor([3.0, -1.0]).view(2, 1, 1, 1)
    s = spectrum((offsets + 0.05 * checker).expand(2, 3, n, n))
    py, px = divmod(int(s.argmax()), n)
    assert (py, px) == (0, 0), (
        f"with constant offsets of 3 and -1, the brightest point is ({py}, {px}), not "
        "the checkerboard corner (0, 0): subtract each image's own mean, over H and W"
    )

    one = (0.05 * checker).expand(1, 3, n, n)
    two = torch.cat([one, torch.full((1, 3, n, n), 0.2)])
    diff = (spectrum(one)[0, 0] - spectrum(two)[0, 0]).item()
    assert abs(diff - math.log(2)) < 1e-3, (
        f"adding a flat image (zero power) should halve the average power at the "
        f"corner, a log drop of {math.log(2):.3f}, not {diff:.3f}: average the power "
        "over the images, then take the log"
    )
    print("fft_check selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main(sys.argv[1:])
