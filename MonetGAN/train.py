"""CycleGAN training, photo <-> Monet, Mac mini ke MPS par.

Loop, optimizers, LR schedule, checkpoints aur samples ready hain. Tumhara kaam
train_step() hai, jo GAN ka asli dil hai. Pehle model.py poora karo.

Outputs, runs/<name>/ mein (runs SSD ka symlink hai):
    ckpt.pt           chaaron networks, optimizers, epoch aur step. Har CKPT_MIN minute aur
                      har epoch ke end mein atomically likha jaata hai. Power cut ke baad
                      wahi command dobara chalao, wahin se resume hoga.
    log.csv           epoch, step, lr, G, D, adv, cyc, id, sec, steps_per_sec
    samples/eNNN.png  har epoch ke baad: upar 4 fixed photos, neeche unke Monet versions
    G_pm/eNNN.pt      usi waqt ka G_pm (~45 MB). ckpt.pt sirf aakhri state rakhta hai, aur
                      sabse achha epoch zaroori nahi aakhri ho: generate.py --epoch NNN

    python3 train.py --selftest
    python3 train.py --smoke                     # 64x64, 2 x 10 steps: end-to-end check
    caffeinate -ims ../guard.sh python3 -u train.py --name base
    caffeinate -ims ../guard.sh python3 -u train.py --name pool --pool 50   # pool.py
"""

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from data import Unpaired, images, load, resize
from model import Discriminator, Generator, init_weights
from pool import ImagePool
from torch.types import Number
from torch.utils.data import DataLoader
from torchvision.utils import save_image

RUNS = Path(os.environ.get("MONET_RUNS", Path(__file__).resolve().parent / "runs"))
EPOCHS, DECAY_FROM, STEPS = (
    30,
    15,
    1000,
)  # epoch = STEPS photos; DECAY_FROM ke baad LR linearly 0 tak
LR, BETAS = 2e-4, (0.5, 0.999)
LAMBDA_CYC, LAMBDA_ID = 10.0, 0.5
CKPT_MIN, LOG_EVERY = 10, 100
LOSSES = ("G", "D", "adv", "cyc", "id")


def build(ch=64, n_blocks=9) -> dict[str, torch.nn.Module]:
    """G_pm: photo -> Monet, G_mp: Monet -> photo. D_m: Monet asli hai ya G_pm ki banayi,
    D_p: photo ke liye wahi."""
    return {
        "G_pm": Generator(ch, n_blocks),
        "G_mp": Generator(ch, n_blocks),
        "D_m": Discriminator(ch),
        "D_p": Discriminator(ch),
    }


def optimizers(nets) -> dict[str, torch.optim.Adam]:
    """Dono generators ka ek Adam, dono discriminators ka ek, jaise original code mein."""
    g = list(nets["G_pm"].parameters()) + list(nets["G_mp"].parameters())
    d = list(nets["D_m"].parameters()) + list(nets["D_p"].parameters())
    return {
        "G": torch.optim.Adam(g, LR, betas=BETAS),
        "D": torch.optim.Adam(d, LR, betas=BETAS),
    }


def set_requires_grad(nets: list[torch.nn.Module], flag: bool):
    """False karne par backward() in networks ke weights ke liye gradient nahi banata."""
    for net in nets:
        for p in net.parameters():
            p.requires_grad_(flag)


def compute_lsgan_loss(score: torch.Tensor, real: bool = True) -> torch.Tensor:
    target = torch.ones_like(score) if real else torch.zeros_like(score)
    return F.mse_loss(score, target)


def compute_d_loss(
    D: torch.nn.Module, real: torch.Tensor, fake: torch.Tensor
) -> torch.Tensor:
    return 0.5 * (
        compute_lsgan_loss(D(real), real=True)
        + compute_lsgan_loss(D(fake.detach()), real=False)
    )


def train_step(
    photo: torch.Tensor,
    monet: torch.Tensor,
    nets: dict[str, torch.nn.Module],
    opts: dict[str, torch.optim.Adam],
    pools: dict[str, ImagePool],
) -> dict[str, Number]:
    """Ek CycleGAN update. photo, monet: [B, 3, H, W] in [-1, 1], aapas mein unpaired.
    pools: {"monet": fake Monets ka pool (D_m ke liye), "photo": fake photos ka (D_p)}.
    Return: {"G", "D", "adv", "cyc", "id"} -> python floats (loss.item()), log.csv ke liye.
    Dhyan rahe: step 1 mein set_requires_grad([D_m, D_p], False), aur step 2 se pehle True.
    Warna loss_G ka gradient D ke weights mein bhi jaata hai.
    """
    # 1. Generators (D frozen). Teen losses:
    #    adv  G_pm(photo) ko D_m "asli" (target 1) bole, aur G_mp(monet) ko D_p.
    #    cyc  photo -> Monet -> photo wapas wahi photo ho (L1), aur monet -> photo -> monet bhi.
    #         Iske bina G_pm photo ko koi bhi Monet jaisi image bana sakta hai jiska photo se
    #         koi lena-dena na ho. Unpaired data mein yahi content bachata hai.
    #    id   G_pm ko asli Monet do toh woh use mat badle (L1), G_mp ko photo do toh woh bhi
    #         nahi. Isse colours bhatakte nahi.
    #    loss_G = adv + LAMBDA_CYC * cyc + LAMBDA_ID * LAMBDA_CYC * id

    G_pm, G_mp, D_m, D_p = nets["G_pm"], nets["G_mp"], nets["D_m"], nets["D_p"]
    set_requires_grad([D_m, D_p], False)
    opts["G"].zero_grad()

    fake_monet: torch.Tensor = G_pm(photo)
    fake_photo: torch.Tensor = G_mp(monet)

    score_m = D_m(fake_monet)
    score_p = D_p(fake_photo)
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

    # 2. Discriminators. D_m ko asli monet par 1 aur G_pm(photo) par 0 sikhao (MSE), aur D_p
    #    ko photo / G_mp(monet) par wahi. Har D ka loss 0.5 se multiply karo (D ko G se thoda
    #    dheere seekhne do). Step 1 ki fake images dobara use karo, lekin .detach() karke.
    #    Socho: detach ke bina loss_D.backward() kahan tak gradient bhejega?
    #    Answer: "backward through the graph a second time" error aaega since
    #    detach ke bina loss_D ka gradient fake_monet se hote hue G ke weights tak jaata.
    #    Graph free ho chuka hai, isliye error aata hai.
    #    Lekin agar graph bacha hota (retain_graph=True),
    #    toh error nahi aata aur bug chupchap chal jaata.
    #    G ko D ka loss kam karne wala gradient milta,
    #    yaani "fakes ko aur fake dikhao", jo G ke kaam ka bilkul ulta hai.
    #    .detach() ka asli kaam yeh hai: D ke step mein fakes ko sirf data bana dena.
    #
    # TODO(pool): D ko step 1 ki fakes seedhe mat do, pehle unhe pool se guzaaro, aur D ko
    #    pool ka jawab dikhao. Fake Monets pools["monet"] mein, fake photos pools["photo"]
    #    mein. --pool 0 par pool input waisa hi lautata hai, toh tab base run jaisa hi chalega.

    set_requires_grad([D_m, D_p], True)
    opts["D"].zero_grad()

    loss_d_m = compute_d_loss(D_m, monet, fake_monet)
    loss_d_p = compute_d_loss(D_p, photo, fake_photo)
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
    """Paper ka schedule: pehle constant, phir DECAY_FROM se last epoch tak linearly ~0."""
    return LR * min(1.0, (epochs - epoch) / max(1, epochs - decay_from))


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
    os.replace(tmp, path)  # beech mein bijli gayi toh purana ckpt.pt salamat rahega


@torch.no_grad()
def samples(path, G_pm, fixed):
    save_image(torch.cat([fixed, G_pm(fixed)]).add(1).div(2), path, nrow=len(fixed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="base")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--decay-from", type=int, default=DECAY_FROM)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument(
        "--pool", type=int, default=0, help="image pool size, paper 50; 0 = band"
    )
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

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = RUNS / args.name
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "G_pm").mkdir(exist_ok=True)
    nets = build()
    for net in nets.values():
        init_weights(net)
        net.to(device)
    opts = optimizers(nets)
    # ckpt.pt mein nahi jaate: resume ke baad khaali shuru hote hain (pool.py dekho)
    pools = {"monet": ImagePool(args.pool), "photo": ImagePool(args.pool)}

    ckpt, epoch, step = out / "ckpt.pt", 0, 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        for k, net in nets.items():
            net.load_state_dict(state[k])
        for k, opt in opts.items():
            opt.load_state_dict(state[f"opt_{k}"])
        epoch, step = state["epoch"], state["step"]
        print(f"resume: epoch {epoch}, step {step}")

    loader = DataLoader(
        Unpaired(args.size),
        batch_size=1,
        shuffle=True,
        num_workers=2,
        persistent_workers=True,
        drop_last=True,
    )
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
                losses = train_step(photo, monet, nets, opts, pools)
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
                        sys.exit("loss NaN/inf ho gaya -- training rok di")
                    sums, n, t_log = dict.fromkeys(LOSSES, 0.0), 0, now
                if time.time() - t_ckpt > CKPT_MIN * 60:
                    save(ckpt, nets, opts, epoch, step)
                    t_ckpt = time.time()
            samples(out / "samples" / f"e{epoch:03d}.png", nets["G_pm"], fixed)
            # ckpt.pt iske baad likha jaata hai, toh yahan bijli gayi toh resume yeh
            # epoch dobara chalayega aur adhoori file overwrite ho jaayegi.
            torch.save(nets["G_pm"].state_dict(), out / "G_pm" / f"e{epoch:03d}.pt")
            epoch, step = epoch + 1, 0
            save(ckpt, nets, opts, epoch, step)
            t_ckpt = time.time()
    print(f"done: {ckpt}")


def selftest():
    """Chhote networks (ch=8, 2 blocks) aur 64x64 random images par ek train_step, CPU par."""
    torch.manual_seed(0)
    nets = build(ch=8, n_blocks=2)
    for net in nets.values():
        init_weights(net)
    opts = optimizers(nets)
    before = {
        k: [p.detach().clone() for p in net.parameters()] for k, net in nets.items()
    }

    # Ek train_step mein har parameter ka gradient theek ek backward se aana chahiye:
    # G ka loss_G se, D ka loss_D se. Do baar aaya matlab detach ya requires_grad chhoot gaya.
    hits = {k: 0 for k in nets}
    for k, net in nets.items():
        next(net.parameters()).register_post_accumulate_grad_hook(
            lambda p, k=k: hits.__setitem__(k, hits[k] + 1)
        )

    class SpyPool(ImagePool):
        """Asli ImagePool ki jagah: ginta hai kitni baar pucha gaya, aur nayi storage
        mein copy lautata hai taaki pata chale D ko yahi jawab dikha ya nahi."""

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
    # D ke input ki storage note karo. .detach() storage share karta hai, toh pool ka jawab
    # detach hokar bhi D tak pahuncha toh pointer match karega.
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
                "loss_D.backward() generators ke graph mein ghus gaya -- D ke loss "
                "mein fake images .detach() kiye?"
            ) from e
        raise
    assert isinstance(out, dict) and set(LOSSES) <= set(
        out
    ), f"keys chahiye {LOSSES}, mile {out!r}"
    for k in LOSSES:
        assert isinstance(out[k], float) and math.isfinite(
            out[k]
        ), f"{k} = {out[k]!r}: finite float chahiye (.item())"
    assert out["cyc"] > 0 and out["id"] > 0 and out["adv"] > 0

    for k, net in nets.items():
        assert any(
            not torch.equal(a, p) for a, p in zip(before[k], net.parameters())
        ), f"{k} ke weights update nahi hue"
    assert all(
        p.requires_grad for net in nets.values() for p in net.parameters()
    ), "kisi network ka requires_grad False reh gaya -- agle step mein woh seekhega nahi"
    for k in ("D_m", "D_p"):
        assert (
            hits[k] == 1
        ), f"{k} ko {hits[k]} backward se gradient mila, 1 chahiye -- G ke step mein D frozen tha?"
    for k in ("G_pm", "G_mp"):
        assert (
            hits[k] == 1
        ), f"{k} ko {hits[k]} backward se gradient mila, 1 chahiye -- D ke loss mein fake .detach() kiya?"
    for name, d in (("monet", "D_m"), ("photo", "D_p")):
        pool = spies[name]
        assert (
            pool.calls == 1
        ), f'pools["{name}"].query {pool.calls} baar chala, ek step mein 1 baar chahiye (TODO(pool))'
        assert (
            pool.ptrs[0] in d_inputs[d]
        ), f'{d} ko pools["{name}"] ka jawab nahi dikha -- query ka return value D ke loss mein gaya?'
    print("train selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
