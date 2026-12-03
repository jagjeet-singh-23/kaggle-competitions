"""Is diffaug's D underfit? Which DiffAugment op hurts D_m's eye the most?

At e11 the diffaug run's D loss was ~0.49, close to the 0.5 that a blind D (always 0.5)
gets; pool's was 0.41. A D loss near 0.5 can mean G is winning or D is blind, and the
loss alone cannot tell the two apart. So freeze D_m and measure it on fixed images: how
often does it give a real Monet a higher score than a fake (AUC: 0.5 = blind,
1 = perfect)? Do that with no aug, with each op on its own, and with all three (the
training condition), on real Monets and fakes alike. The op whose AUC falls the most
below "none" is the one that hides the most of what D uses to tell them apart.

G_pm and D_m come from the same checkpoint. ckpt.pt is overwritten every epoch, so the
e11 one was copied to runs/diffaug/ckpt_e011.pt. Criteria and the prediction made
beforehand: PROBLEM.md (DiffAugment, step 4a).

    python3 dprobe.py --selftest
    python3 dprobe.py                         # runs/diffaug/ckpt_e011.pt
    python3 dprobe.py runs/pool/ckpt.pt       # any run's checkpoint
"""

import functools
import sys
from collections.abc import Callable
from pathlib import Path

import torch
from data import images, load
from diffaug import DiffAugment
from fft_check import BATCH, sample_photos
from model import Discriminator
from torch import nn
from train import RUNS, make_generator, no_aug

OPS = ["color", "translation", "cutout"]
POLICIES = [*OPS, "color,translation,cutout"]  # each one is compared with no aug
DRAWS, SEEDS = 4, (0, 1, 2)  # random draws of each aug per seed; seeds per policy
PREDICTED = "color"  # the user's prediction, PROBLEM.md step 4a


def auc(real: torch.Tensor, fake: torch.Tensor) -> float:
    """real: [N], fake: [M] scores. P(a random real scores higher than a random fake);
    a tie counts as half."""
    diff = real[:, None] - fake[None, :]
    return ((diff > 0).float() + 0.5 * (diff == 0).float()).mean().item()


def verdict(drops: dict[str, list[float]], predicted: str) -> str:
    """drops: op -> its AUC drop in each seed. 'sahi' if `predicted` has the largest drop
    in every seed, 'galat' if one other op has the largest in every seed, else
    'undecided'."""
    n_seeds = len(next(iter(drops.values())))
    winners = {max(drops, key=lambda op: drops[op][i]) for i in range(n_seeds)}
    if winners == {predicted}:
        return "sahi"
    return "galat" if len(winners) == 1 else "undecided"


@torch.no_grad()
def scores(
    D: nn.Module, imgs: torch.Tensor, aug: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """imgs: [N, 3, H, W] on the CPU. D(aug(batch)) on D's device, then the mean over each
    image's patch scores: [N] on the CPU."""
    device = next(D.parameters()).device
    out = [D(aug(b.to(device))).mean(dim=(1, 2, 3)).cpu() for b in imgs.split(BATCH)]
    return torch.cat(out)


def main(argv: list[str]):
    ckpt = Path(argv[0]) if argv else RUNS / "diffaug" / "ckpt_e011.pt"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    g = make_generator(ckpt.parent.name)  # its config.json says transpose or resize
    g.load_state_dict(state["G_pm"])
    g = g.to(device).eval()
    with torch.no_grad():
        fakes = torch.cat([g(b.to(device)).cpu() for b in sample_photos().split(BATCH)])
    del g
    monets = torch.stack([load(p) for p in images("monet")])
    D = Discriminator()
    D.load_state_dict(state["D_m"])
    D = D.to(device).eval()

    real, fake = scores(D, monets, no_aug), scores(D, fakes, no_aug)
    none = auc(real, fake)
    print(
        f"G_pm, D_m: {ckpt} (epoch {state['epoch']}, step {state['step']}); "
        f"{len(monets)} Monets, {len(fakes)} fakes; {DRAWS} draws x seeds {SEEDS}"
    )
    print("AUC: P(real Monet scores above a fake), 0.5 = blind; drop = none - policy")
    print(
        f"{'policy':>26} {'AUC':>6} {'seed range':>12} {'drop':>6} {'real':>6} {'fake':>6}"
    )
    print(
        f"{'none':>26} {none:6.3f} {'':>12} {'':>6} {real.mean():6.3f} {fake.mean():6.3f}"
    )
    drops: dict[str, list[float]] = {}
    for policy in POLICIES:
        aug = functools.partial(DiffAugment, policy=policy)
        per_seed, r_mean, f_mean = [], 0.0, 0.0
        for seed in SEEDS:
            torch.manual_seed(seed)
            draws = []
            for _ in range(DRAWS):
                r, f = scores(D, monets, aug), scores(D, fakes, aug)
                draws.append(auc(r, f))
                r_mean += r.mean().item() / (DRAWS * len(SEEDS))
                f_mean += f.mean().item() / (DRAWS * len(SEEDS))
            per_seed.append(sum(draws) / DRAWS)
        if policy in OPS:
            drops[policy] = [none - a for a in per_seed]
        mean = sum(per_seed) / len(per_seed)
        rng = f"{min(per_seed):.3f}-{max(per_seed):.3f}"
        print(
            f"{policy:>26} {mean:6.3f} {rng:>12} {none - mean:6.3f} {r_mean:6.3f} {f_mean:6.3f}"
        )
    winners = [max(drops, key=lambda op: drops[op][i]) for i in range(len(SEEDS))]
    print(f"largest drop per seed: {', '.join(winners)}")
    print(f"prediction ({PREDICTED} hurts the most): {verdict(drops, PREDICTED)}")


def selftest():
    # auc: hand-counted pairs
    t = torch.tensor
    assert auc(t([2.0, 3.0]), t([0.0, 1.0])) == 1.0, "every real above every fake -> 1"
    assert auc(t([0.0, 1.0]), t([2.0, 3.0])) == 0.0, "every real below every fake -> 0"
    assert auc(t([1.0]), t([1.0])) == 0.5, "a tie counts as half"
    # (1,0) y (1,2.5) n (2,0) y (2,2.5) n (3,0) y (3,2.5) y -> 4 of 6
    assert abs(auc(t([1.0, 2.0, 3.0]), t([0.0, 2.5])) - 4 / 6) < 1e-6
    print("auc OK")

    # verdict: the largest drop per seed decides
    sahi = {"color": [0.3, 0.2], "translation": [0.1, 0.1], "cutout": [0.0, 0.1]}
    galat = {"color": [0.1, 0.1], "translation": [0.3, 0.2], "cutout": [0.0, 0.1]}
    mixed = {"color": [0.3, 0.1], "translation": [0.1, 0.2], "cutout": [0.0, 0.1]}
    assert verdict(sahi, "color") == "sahi"
    assert verdict(galat, "color") == "galat"
    assert verdict(mixed, "color") == "undecided"
    print("verdict OK")

    # scores: a 1x1 conv that averages the channels, so the score is the image mean
    D = nn.Conv2d(3, 1, 1, bias=False)
    nn.init.constant_(D.weight, 1 / 3)
    imgs = torch.randn(5, 3, 8, 8)
    s = scores(D, imgs, no_aug)
    assert s.shape == (5,), f"one score per image, got shape {tuple(s.shape)}"
    assert torch.allclose(s, imgs.mean(dim=(1, 2, 3)), atol=1e-6)
    assert torch.allclose(
        scores(D, imgs, lambda x: x + 1), s + 1, atol=1e-6
    ), "aug unused"
    print("scores OK\ndprobe selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main(sys.argv[1:])
