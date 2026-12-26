"""CycleGAN training, photo <-> Monet, on the Mac mini's MPS or a CUDA GPU (Kaggle:
kaggle_train/).

The loop, optimizers, LR schedule, checkpoints and samples are ready. Your part is
train_step(), the actual heart of the GAN. Finish model.py first.

Outputs, in runs/<name>/ (runs is a symlink to the SSD):
    ckpt.pt           all four networks, the optimizers, epoch and step. Written atomically
                      every CKPT_MIN minutes and at the end of every epoch. After a power
                      cut, run the same command again and it resumes from there.
    log.csv           epoch, step, lr, G, D, adv, cyc, id, sec, steps_per_sec
    samples/eNNN.png  after each epoch: 4 fixed photos on top, their Monet versions below
    G_pm/eNNN.pt      G_pm at that point (~45 MB). ckpt.pt only keeps the latest state,
                      and the best epoch is not necessarily the last: generate.py --epoch NNN
    config.json       the options of the latest start. generate.py and fft_check.py read
                      --upsample and --first-norm from it to build the right G (base and
                      pool predate it)

    python3 train.py --selftest
    python3 train.py --smoke                     # 64x64, 2 x 10 steps, fresh runs/smoke
    caffeinate -ims ../guard.sh python3 -u train.py --name base
    caffeinate -ims ../guard.sh python3 -u train.py --name pool --pool 50   # pool.py
    caffeinate -ims ../guard.sh python3 -u train.py --name resize --pool 50 --upsample resize
    caffeinate -ims ../guard.sh python3 -u train.py --name diffaug --pool 50 --diffaug color,translation,cutout
"""

import argparse
import csv
import functools
import json
import math
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from data import Unpaired, images, load, resize
from diffaug import DiffAugment, parse_policy
from model import FIRST_NORM, UPSAMPLE, Discriminator, Generator, init_weights
from pool import ImagePool
from torch.types import Number
from torch.utils.data import DataLoader
from torchvision.utils import save_image

RUNS = Path(os.environ.get("MONET_RUNS", Path(__file__).resolve().parent / "runs"))
EPOCHS, DECAY_FROM, STEPS = (
    30,
    15,
    1000,
)  # epoch = STEPS photos; LR goes linearly to 0 after DECAY_FROM
LR, BETAS = 2e-4, (0.5, 0.999)
LAMBDA_CYC, LAMBDA_ID = 10.0, 0.5
CKPT_MIN, LOG_EVERY = 10, 100
LOSSES = ("G", "D", "adv", "cyc", "id")


def build(
    ch=64,
    n_blocks=9,
    upsample: UPSAMPLE = UPSAMPLE.TRANSPOSE,
    first_norm: FIRST_NORM = FIRST_NORM.INSTANCE,
) -> dict[str, torch.nn.Module]:
    """G_pm: photo -> Monet, G_mp: Monet -> photo. D_m: is a Monet real or made by G_pm;
    D_p: the same for photos."""
    return {
        "G_pm": Generator(ch, n_blocks, upsample, first_norm),
        "G_mp": Generator(ch, n_blocks, upsample, first_norm),
        "D_m": Discriminator(ch),
        "D_p": Discriminator(ch),
    }


def run_config(name: str) -> dict:
    """The options runs/<name> was last started with (config.json); {} for runs from
    before config.json existed (base, pool), which used the defaults."""
    path = RUNS / name / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def make_generator(name: str) -> Generator:
    """An untrained G with the architecture runs/<name> used, ready for load_state_dict.
    Runs from before --first-norm have no first_norm in config.json: they used
    "instance". A wrong first_norm would load without any error, because
    InstanceNorm2d(affine=False) has no parameters."""
    cfg = run_config(name)
    return Generator(
        upsample=UPSAMPLE(cfg.get("upsample", "transpose")),
        first_norm=FIRST_NORM(cfg.get("first_norm", "instance")),
    )


def optimizers(nets) -> dict[str, torch.optim.Adam]:
    """One Adam for both generators and one for both discriminators, as in the original
    code."""
    g = list(nets["G_pm"].parameters()) + list(nets["G_mp"].parameters())
    d = list(nets["D_m"].parameters()) + list(nets["D_p"].parameters())
    return {
        "G": torch.optim.Adam(g, LR, betas=BETAS),
        "D": torch.optim.Adam(d, LR, betas=BETAS),
    }


def set_requires_grad(nets: list[torch.nn.Module], flag: bool):
    """With False, backward() computes no gradients for these networks' weights."""
    for net in nets:
        for p in net.parameters():
            p.requires_grad_(flag)


def no_aug(x: torch.Tensor) -> torch.Tensor:
    """train_step's aug when --diffaug is off: D sees the images as they are."""
    return x


def compute_lsgan_loss(score: torch.Tensor, real: bool = True) -> torch.Tensor:
    target = torch.ones_like(score) if real else torch.zeros_like(score)
    return F.mse_loss(score, target)


def compute_d_loss(
    D: torch.nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    aug: Callable[[torch.Tensor], torch.Tensor] = no_aug,
) -> torch.Tensor:
    return 0.5 * (
        compute_lsgan_loss(D(aug(real)), real=True)
        + compute_lsgan_loss(D(aug(fake.detach())), real=False)
    )


def train_step(
    photo: torch.Tensor,
    monet: torch.Tensor,
    nets: dict[str, torch.nn.Module],
    opts: dict[str, torch.optim.Adam],
    pools: dict[str, ImagePool],
    aug: Callable[[torch.Tensor], torch.Tensor] = no_aug,
) -> dict[str, Number]:
    """One CycleGAN update. photo, monet: [B, 3, H, W] in [-1, 1], unpaired with each other.
    pools: {"monet": pool of fake Monets (for D_m), "photo": pool of fake photos (for D_p)}.
    aug: DiffAugment with --diffaug's policy, or no_aug; see "DiffAugment:" below.
    Returns: {"G", "D", "adv", "cyc", "id"} -> python floats (loss.item()), for log.csv.
    Remember: set_requires_grad([D_m, D_p], False) in step 1, and True again before step 2.
    Otherwise loss_G's gradient also flows into D's weights.
    """
    # 1. Generators (D frozen). Three losses:
    #    adv  D_m should call G_pm(photo) "real" (target 1), and D_p should call G_mp(monet)
    #         real.
    #    cyc  photo -> Monet -> photo should give back the same photo (L1), and
    #         monet -> photo -> monet too. Without it, G_pm could turn a photo into any
    #         Monet-like image unrelated to the photo. With unpaired data, this is what
    #         keeps the content.
    #    id   Given a real Monet, G_pm should leave it unchanged (L1), and G_mp should do
    #         the same for a photo. This keeps the colours from drifting.
    #    loss_G = adv + LAMBDA_CYC * cyc + LAMBDA_ID * LAMBDA_CYC * id
    #
    # DiffAugment: every image D sees goes through aug, in both steps
    #    (diffaug.py; with --diffaug off, aug is no_aug and nothing changes).
    #      G's step: D_m(aug(fake_monet)) and D_p(aug(fake_photo)). The gradient has to
    #                flow back through aug into G, so nothing is detached here.
    #      D's step: the real image and the pool's answer, each through aug. aug comes
    #                after pools[...].query, so the pool keeps plain fakes and its answer
    #                gets a fresh augmentation every step.
    #    Think: if only the real images were augmented, what would G learn to paint?

    G_pm, G_mp, D_m, D_p = nets["G_pm"], nets["G_mp"], nets["D_m"], nets["D_p"]
    set_requires_grad([D_m, D_p], False)
    opts["G"].zero_grad()

    fake_monet: torch.Tensor = G_pm(photo)
    fake_photo: torch.Tensor = G_mp(monet)

    score_m = D_m(aug(fake_monet))
    score_p = D_p(aug(fake_photo))
    adv = compute_lsgan_loss(score_m) + compute_lsgan_loss(score_p)

    fake_monet_inverse = G_mp(fake_monet)
    fake_photo_inverse = G_pm(fake_photo)
    cyc = F.l1_loss(fake_monet_inverse, photo) + F.l1_loss(fake_photo_inverse, monet)

    g_mp_with_photo = G_mp(photo)
    g_pm_with_monet = G_pm(monet)
    id = F.l1_loss(g_mp_with_photo, photo) + F.l1_loss(g_pm_with_monet, monet)

    loss_G = adv + LAMBDA_CYC * cyc + LAMBDA_ID * LAMBDA_CYC * id
    loss_G.backward()
    opts["G"].step()

    # 2. Discriminators. Teach D_m 1 on a real monet and 0 on G_pm(photo) (MSE), and D_p
    #    the same on photo / G_mp(monet). Multiply each D's loss by 0.5 (let D learn a
    #    little slower than G). Reuse the fake images from step 1, but .detach()ed.
    #    Think: without detach, how far back does loss_D.backward() send gradients?
    #    Answer: you get a "backward through the graph a second time" error, since
    #    without detach loss_D's gradient would go through fake_monet into G's weights.
    #    The graph has already been freed, which is why the error appears.
    #    But if the graph were still there (retain_graph=True),
    #    there would be no error and the bug would run silently.
    #    G would get a gradient that lowers D's loss,
    #    i.e. "make the fakes look more fake", the exact opposite of G's job.
    #    The real job of .detach() is this: in D's step, turn the fakes into plain data.
    #
    # Pool: D is not given the fakes from step 1 directly. They go through the pool
    #    first, and D sees the pool's answer. Fake Monets go into pools["monet"], fake
    #    photos into pools["photo"]. With --pool 0 the pool returns its input unchanged,
    #    so the run then behaves exactly like base.
    #
    # DiffAugment (see above): here too, D sees aug(real) and aug(the pool's answer).

    set_requires_grad([D_m, D_p], True)
    opts["D"].zero_grad()

    loss_d_m = compute_d_loss(D_m, monet, pools["monet"].query(fake_monet), aug)
    loss_d_p = compute_d_loss(D_p, photo, pools["photo"].query(fake_photo), aug)
    loss_D = loss_d_m + loss_d_p

    loss_D.backward()
    opts["D"].step()

    return {
        "G": loss_G.item(),
        "D": loss_D.item(),
        "adv": adv.item(),
        "cyc": cyc.item(),
        "id": id.item(),
    }


def lr_at(epoch, epochs, decay_from):
    """The paper's schedule: constant at first, then linear from DECAY_FROM down to ~0 at
    the last epoch."""
    return LR * min(1.0, (epochs - epoch) / max(1, epochs - decay_from))


def pick_device(cuda: bool, mps: bool) -> str:
    """CUDA if there is one (Kaggle), then the Mac's MPS, then the CPU."""
    return "cuda" if cuda else "mps" if mps else "cpu"


def forever(loader):
    while True:
        yield from loader


def save(path, nets, opts, epoch, step):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            **{k: n.state_dict() for k, n in nets.items()},
            **{f"opt_{k}": o.state_dict() for k, o in opts.items()},
        },
        tmp,
    )
    os.replace(tmp, path)  # if the power goes out midway, the old ckpt.pt survives


@torch.no_grad()
def samples(path, G_pm, fixed):
    save_image(torch.cat([fixed, G_pm(fixed)]).add(1).div(2), path, nrow=len(fixed))


def make_loader(size, batch):
    return DataLoader(
        Unpaired(size),
        batch_size=batch,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        drop_last=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--decay-from", type=int, default=DECAY_FROM)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument(
        "--pool", type=int, default=0, help="image pool size (paper: 50); 0 = off"
    )
    ap.add_argument(
        "--upsample",
        type=UPSAMPLE,
        choices=list(UPSAMPLE),
        default=UPSAMPLE.TRANSPOSE,
        help="how G doubles the size: transpose (paper) or resize (Upsample + Conv2d)",
    )
    ap.add_argument(
        "--first-norm",
        type=FIRST_NORM,
        choices=list(FIRST_NORM),
        default=FIRST_NORM.INSTANCE,
        help="G's first layer (c7s1-64): instance (paper) or none (no InstanceNorm)",
    )
    ap.add_argument(
        "--diffaug",
        type=parse_policy,
        default="",
        metavar="POLICY",
        help="DiffAugment on every image D sees, e.g. color,translation,cutout "
        "(diffaug.py); empty = off",
    )
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.name, args.epochs, args.decay_from, args.steps, args.size = (
            "smoke",
            2,
            1,
            10,
            64,
        )

    device = pick_device(torch.cuda.is_available(), torch.backends.mps.is_available())
    if device == "cuda":
        # The input is always the same size, so cuDNN can time its conv algorithms once
        # and keep the fastest. The math stays the same.
        torch.backends.cudnn.benchmark = True
    out = RUNS / args.name
    if args.smoke:
        # A throwaway check: start fresh every time. Resuming would pick up the last
        # smoke run, which has already finished, and train nothing.
        shutil.rmtree(out, ignore_errors=True)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "G_pm").mkdir(exist_ok=True)
    if (out / "ckpt.pt").exists():
        cfg = run_config(args.name)
        trained = cfg.get("upsample", "transpose")
        if trained != args.upsample:
            sys.exit(
                f"runs/{args.name} was trained with --upsample {trained}; resume with "
                "the same, or pick a new --name"
            )
        # A different first layer would load without any error (InstanceNorm2d has no
        # parameters) and quietly mix two experiments.
        trained = cfg.get("first_norm", "instance")
        if trained != args.first_norm:
            sys.exit(
                f"runs/{args.name} was trained with --first-norm {trained}; resume with "
                "the same, or pick a new --name"
            )
        # A different policy would not crash, it would quietly mix two experiments.
        policy = cfg.get("diffaug", "")
        if policy != args.diffaug:
            sys.exit(
                f"runs/{args.name} was trained with --diffaug {policy!r}; resume with "
                "the same, or pick a new --name"
            )
        # Same as --diffaug: a different batch would quietly mix two experiments.
        trained_batch = cfg.get("batch", 1)
        if trained_batch != args.batch:
            sys.exit(
                f"runs/{args.name} was trained with --batch {trained_batch}; resume with "
                "the same, or pick a new --name"
            )
    (out / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    nets = build(upsample=args.upsample, first_norm=args.first_norm)
    for net in nets.values():
        init_weights(net)
        net.to(device)
    opts = optimizers(nets)
    # Not saved in ckpt.pt: they start empty after a resume (see pool.py)
    pools = {"monet": ImagePool(args.pool), "photo": ImagePool(args.pool)}
    aug = (
        functools.partial(DiffAugment, policy=args.diffaug) if args.diffaug else no_aug
    )

    ckpt, epoch, step = out / "ckpt.pt", 0, 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        for k, net in nets.items():
            net.load_state_dict(state[k])
        for k, opt in opts.items():
            opt.load_state_dict(state[f"opt_{k}"])
        epoch, step = state["epoch"], state["step"]
        print(f"resume: epoch {epoch}, step {step}")

    loader = make_loader(args.size, args.batch)
    batches = forever(loader)
    fixed = torch.stack([resize(load(p), args.size) for p in images("photo")[:4]]).to(
        device
    )

    log = out / "log.csv"
    new_log = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["epoch", "step", "lr", *LOSSES, "sec", "steps_per_sec"])
        t0 = t_log = t_ckpt = time.time()
        sums, n = dict.fromkeys(LOSSES, 0.0), 0
        while epoch < args.epochs:
            lr = lr_at(epoch, args.epochs, args.decay_from)
            for opt in opts.values():
                for g in opt.param_groups:
                    g["lr"] = lr
            while step < args.steps:
                photo, monet = (t.to(device) for t in next(batches))
                losses = train_step(photo, monet, nets, opts, pools, aug)
                for k in LOSSES:
                    sums[k] += losses[k]
                n, step = n + 1, step + 1
                if n == LOG_EVERY or step == args.steps:
                    now = time.time()
                    w.writerow(
                        [
                            epoch,
                            step,
                            f"{lr:.2e}",
                            *(f"{sums[k] / n:.4f}" for k in LOSSES),
                            round(now - t0),
                            round(n / (now - t_log), 2),
                        ]
                    )
                    f.flush()
                    print(
                        f"e{epoch} s{step} "
                        + " ".join(f"{k}={sums[k] / n:.3f}" for k in LOSSES)
                        + f" {n / (now - t_log):.2f} it/s",
                        flush=True,
                    )
                    if not all(math.isfinite(sums[k]) for k in LOSSES):
                        sys.exit("loss became NaN/inf -- stopping training")
                    sums, n, t_log = dict.fromkeys(LOSSES, 0.0), 0, now
                if time.time() - t_ckpt > CKPT_MIN * 60:
                    save(ckpt, nets, opts, epoch, step)
                    t_ckpt = time.time()
            samples(out / "samples" / f"e{epoch:03d}.png", nets["G_pm"], fixed)
            if device == "cuda":
                peak = torch.cuda.max_memory_allocated() / 2**30
                print(f"e{epoch} peak CUDA memory {peak:.2f} GiB")
            # ckpt.pt is written after this, so if the power goes out here, the resume
            # reruns this epoch and overwrites the partial file.
            torch.save(nets["G_pm"].state_dict(), out / "G_pm" / f"e{epoch:03d}.pt")
            epoch, step = epoch + 1, 0
            save(ckpt, nets, opts, epoch, step)
            t_ckpt = time.time()
    print(f"done: {ckpt}")


def selftest():
    """One train_step on CPU, with small networks (ch=8, 2 blocks) and 64x64 random
    images."""
    assert pick_device(cuda=True, mps=True) == "cuda", "CUDA comes first (Kaggle)"
    assert pick_device(cuda=True, mps=False) == "cuda"
    assert pick_device(cuda=False, mps=True) == "mps"
    assert pick_device(cuda=False, mps=False) == "cpu"
    print("pick_device OK")

    torch.manual_seed(0)
    nets = build(ch=8, n_blocks=2)
    for net in nets.values():
        init_weights(net)
    opts = optimizers(nets)
    before = {
        k: [p.detach().clone() for p in net.parameters()] for k, net in nets.items()
    }

    # In one train_step every parameter's gradient should come from exactly one backward:
    # G's from loss_G, D's from loss_D. Two means a detach or requires_grad was missed.
    hits = {k: 0 for k in nets}
    for k, net in nets.items():
        next(net.parameters()).register_post_accumulate_grad_hook(
            lambda p, k=k: hits.__setitem__(k, hits[k] + 1)
        )

    class SpyPool(ImagePool):
        """Stands in for the real ImagePool: counts how often it is queried, and returns
        a copy in new storage so we can tell whether D was shown this answer."""

        def __init__(self):
            super().__init__(0)
            self.calls, self.ptrs = 0, []

        def query(self, fakes):
            self.calls += 1
            out = fakes.detach().clone()
            self.ptrs.append(out.data_ptr())
            return out

    spies = {"monet": SpyPool(), "photo": SpyPool()}
    pools: dict[str, ImagePool] = dict(spies)
    # Record the storage of D's input. .detach() shares storage, so if the pool's answer
    # reaches D, even after another detach, the pointer will match.
    d_inputs: dict[str, set[int]] = {"D_m": set(), "D_p": set()}

    def note_input(k):
        return lambda m, args: d_inputs[k].add(args[0].data_ptr())

    for k in d_inputs:
        nets[k].register_forward_pre_hook(note_input(k))

    photo, monet = torch.rand(2, 3, 64, 64) * 2 - 1, torch.rand(2, 3, 64, 64) * 2 - 1
    try:
        out = train_step(photo, monet, nets, opts, pools)
    except RuntimeError as e:
        if "second time" in str(e) or "inplace operation" in str(e):
            raise AssertionError(
                "loss_D.backward() went into the generators' graph -- did you "
                ".detach() the fake images in D's loss?"
            ) from e
        raise
    assert isinstance(out, dict) and set(LOSSES) <= set(
        out
    ), f"expected keys {LOSSES}, got {out!r}"
    for k in LOSSES:
        assert isinstance(out[k], float) and math.isfinite(
            out[k]
        ), f"{k} = {out[k]!r}: expected a finite float (.item())"
    assert out["cyc"] > 0 and out["id"] > 0 and out["adv"] > 0

    for k, net in nets.items():
        assert any(
            not torch.equal(a, p) for a, p in zip(before[k], net.parameters())
        ), f"{k}'s weights were not updated"
    assert all(
        p.requires_grad for net in nets.values() for p in net.parameters()
    ), "a network's requires_grad was left False -- it won't learn in the next step"
    for k in ("D_m", "D_p"):
        assert (
            hits[k] == 1
        ), f"{k} got gradients from {hits[k]} backward passes, expected 1 -- was D frozen in G's step?"
    for k in ("G_pm", "G_mp"):
        assert (
            hits[k] == 1
        ), f"{k} got gradients from {hits[k]} backward passes, expected 1 -- was the fake .detach()ed in D's loss?"
    for name, d in (("monet", "D_m"), ("photo", "D_p")):
        pool = spies[name]
        assert (
            pool.calls == 1
        ), f'pools["{name}"].query ran {pool.calls} times, expected once per step (see "Pool:" in train_step)'
        assert (
            pool.ptrs[0] in d_inputs[d]
        ), f'{d} was not shown the answer from pools["{name}"] -- did the return value of query go into the D loss?'
    print("train_step OK")

    class SpyAug:
        """Stands in for DiffAugment: returns x * 1.0 (new storage, same values, still
        differentiable). Remembers the storage of every output, and counts the outputs
        that a gradient flows back into."""

        def __init__(self):
            self.ptrs: set[int] = set()
            self.outs: list[torch.Tensor] = []  # kept alive, so no storage is reused
            self.grads = 0

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            out = x * 1.0
            self.ptrs.add(out.data_ptr())
            self.outs.append(out)
            if out.requires_grad:
                out.register_hook(self._count)
            return out

        def _count(self, grad: torch.Tensor):
            self.grads += 1

    cur = {"spy": SpyAug()}

    class CheckPool(ImagePool):
        """A real pool that also notes whether it was handed an augmented image, and the
        storage of its answer."""

        def query(self, fakes):
            self.got_aug = fakes.data_ptr() in cur["spy"].ptrs
            out = super().query(fakes)
            self.answer = out.data_ptr()
            return out

    calls: dict[str, list[int]] = {"D_m": [], "D_p": []}

    def note_call(k):
        return lambda m, args: calls[k].append(args[0].data_ptr())

    for k in calls:
        nets[k].register_forward_pre_hook(note_call(k))
    check_pools = {"monet": CheckPool(1), "photo": CheckPool(1)}
    # 8 steps: a pool of 1 is full after the first, and from then on it often answers
    # with an older fake instead of the new one.
    for _ in range(8):
        spy = cur["spy"] = SpyAug()
        for c in calls.values():
            c.clear()
        train_step(photo, monet, nets, opts, dict(check_pools), aug=spy)
        for d, real, name in (("D_m", monet, "monet"), ("D_p", photo, "photo")):
            seen, pool = calls[d], check_pools[name]
            assert (
                len(seen) == 3
            ), f"{d} ran {len(seen)} times in one step, expected 3: once in G's step, twice in D's"
            assert any(
                p in spy.ptrs for p in seen
            ), f'{d} saw none of its 3 images through aug: TODO(diffaug), see "DiffAugment" in train_step'
            assert (
                real.data_ptr() not in seen
            ), f"{d} saw the real {name} without aug (TODO(diffaug)): augment the reals too, or D learns 'augmented = fake'"
            assert (
                not pool.got_aug
            ), f'pools["{name}"] was handed an augmented image: augment the pool\'s answer instead, fresh every step, so the pool keeps plain fakes'
            assert (
                seen[0] in spy.ptrs
            ), f"in G's step {d} saw the fake without aug (TODO(diffaug)): D(aug(fake)), so G is judged the way D is trained"
            assert (
                pool.answer not in seen
            ), f'{d} saw the answer of pools["{name}"] without aug (TODO(diffaug))'
            missed = [p for p in seen if p not in spy.ptrs]
            assert (
                not missed
            ), f"{d} saw {len(missed)} of its 3 images without aug (TODO(diffaug))"
        assert (
            spy.grads == 2
        ), f"in G's step the gradient should flow back through aug into both fakes; it reached {spy.grads} of 2. Don't .detach() before aug in G's step"
    # Batch 2: train_step must have no hidden batch-1 assumption.
    torch.manual_seed(0)
    photo2, monet2 = (torch.rand(2, 3, 64, 64) * 2 - 1 for _ in range(2))
    out2 = train_step(photo2, monet2, nets, opts, {"monet": ImagePool(50), "photo": ImagePool(50)})
    assert all(math.isfinite(out2[k]) for k in LOSSES), f"batch 2: losses {out2}"
    print("batch 2 train_step OK")

    try:
        p, m = next(iter(make_loader(64, 2)))
    except FileNotFoundError:
        print("no photos: make_loader check skipped")
    else:
        assert p.shape == m.shape == (2, 3, 64, 64), f"make_loader: {p.shape}, {m.shape}"
        print("make_loader OK")
    nets = build(first_norm=FIRST_NORM.NONE)
    assert nets["G_pm"].first_norm == nets["G_mp"].first_norm == FIRST_NORM.NONE, (
        "build() should pass first_norm to both generators")
    assert build()["G_pm"].first_norm == FIRST_NORM.INSTANCE
    # A knoin1 checkpoint loads into a default G without any error (InstanceNorm2d has
    # no parameters), so make_generator must take the architecture from config.json.
    saved = globals()["RUNS"]
    with tempfile.TemporaryDirectory() as d:
        globals()["RUNS"] = Path(d)
        cfgs = {"old": None, "plain": {"upsample": "transpose"},
                "noin": {"upsample": "resize", "first_norm": "none"}}
        for name, cfg in cfgs.items():
            (Path(d) / name).mkdir()
            if cfg is not None:
                (Path(d) / name / "config.json").write_text(json.dumps(cfg))
        try:
            assert make_generator("old").first_norm == FIRST_NORM.INSTANCE, "no config.json"
            assert make_generator("plain").first_norm == FIRST_NORM.INSTANCE, (
                "config.json without first_norm, i.e. every run before this flag")
            g = make_generator("noin")
            assert g.first_norm == FIRST_NORM.NONE
            assert any(isinstance(m, torch.nn.Upsample) for m in g.modules()), (
                "make_generator should still read upsample")
            g.load_state_dict(Generator(upsample="resize", first_norm="none").state_dict())
        finally:
            globals()["RUNS"] = saved
    print("first_norm wiring OK")
    print("diffaug wiring OK\ntrain selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
