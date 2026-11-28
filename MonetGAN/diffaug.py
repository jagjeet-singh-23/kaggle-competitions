"""DiffAugment: augment every image D sees, real and fake alike, with differentiable ops.

Zhao et al. 2020, "Differentiable Augmentation for Data-Efficient GAN Training". With only
300 Monets, D soon memorizes them: it learns these 300 paintings instead of "what a Monet
looks like", and its signal to G gets worse. Augmenting D's inputs gives it new-looking
paintings every step.

Two rules make it work:
  - The same kind of augmentation T goes on the real images and on the fakes. If only the
    reals were augmented, D would learn "augmented = real", and G would learn to paint
    shifted borders and cut-out holes: the augmentation "leaks" into G's outputs.
  - T is differentiable, because in G's step the loss is D(T(G(photo))): G only gets a
    gradient if it can flow back through T. So every op here is tensor maths (add,
    multiply, pad, index), never PIL or numpy.

The ops and their values follow the paper's code (DiffAugment-pytorch). Every random
number is drawn per image:
  color        brightness + U[-0.5, 0.5), saturation x U[0, 2), contrast x U[0.5, 1.5)
  translation  shift by whole pixels, up to 1/8 of the size each way, empty area = 0
  cutout       zero one box of 1/2 x 1/2 the size, centred anywhere (clipped at borders)

Translation is also a test of PROBLEM.md's grid story: D's gradient is a lattice with an
8-pixel period, fixed to D's input pixels. With a random shift every step, that lattice
lands somewhere else on G's image each time, so its push could average out.

    python3 diffaug.py --selftest
    python3 train.py --diffaug color,translation,cutout ...
"""

import argparse
import sys
from collections.abc import Callable

import torch
import torch.nn.functional as F


def _per_image(x: torch.Tensor) -> torch.Tensor:
    """One U[0, 1) number per image, shaped [N, 1, 1, 1] to broadcast over C, H, W."""
    return torch.rand(x.shape[0], 1, 1, 1, dtype=x.dtype, device=x.device)


def color(x: torch.Tensor) -> torch.Tensor:
    """Random brightness, saturation and contrast, one draw of each per image."""
    x = x + (_per_image(x) - 0.5)
    # Saturation: scale each pixel's distance from its own grey (the channel mean).
    grey = x.mean(dim=1, keepdim=True)
    x = (x - grey) * (_per_image(x) * 2) + grey
    # Contrast: scale every pixel's distance from the whole image's mean.
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return (x - mean) * (_per_image(x) + 0.5) + mean


def translation(x: torch.Tensor, ratio: float = 0.125) -> torch.Tensor:
    """Move every image by its own random whole number of pixels, along both axes, and
    fill the area left empty with 0.

    x: [N, C, H, W]. Returns a new [N, C, H, W] tensor; x itself stays unchanged.

    Steps:
      1. The largest shift, from x's own size: shift_y = int(H * ratio + 0.5) and
         shift_x = int(W * ratio + 0.5). That is 32 at 256 px and 8 at the 64 px smoke run.
      2. For every image, draw dy in [-shift_y, shift_y] and dx in [-shift_x, shift_x] as
         integers, independently of each other (torch.randint, with device=x.device).
      3. Output pixel (r, c) of image i is input pixel (r - dy_i, c - dx_i), or 0 when that
         falls outside the image. The same (dy, dx) applies to all channels of an image.
         Not torch.roll: it wraps the pixels that leave one side back in on the other.
      4. Keep it differentiable: use only tensor operations (F.pad, slicing, indexing,
         torch.stack), so that in G's step the gradient can flow back through it.

    One way: F.pad x with shift_y rows and shift_x columns of zeros on every side, then
    cut each image's H x W window out of the padded tensor at its own offset.
    """
    n, ch, h, w = x.shape
    shift_y = int(h * ratio + 0.5)
    shift_x = int(w * ratio + 0.5)

    dy = torch.randint(-shift_y, shift_y + 1, (n,), device=x.device)
    dx = torch.randint(-shift_x, shift_x + 1, (n,), device=x.device)
    xp = F.pad(x, (shift_x, shift_x, shift_y, shift_y))

    rows = (shift_y - dy)[:, None, None, None] + torch.arange(h, device=x.device)[
        None, None, :, None
    ]
    cols = (shift_x - dx)[:, None, None, None] + torch.arange(w, device=x.device)[
        None, None, None, :
    ]

    n_idx = torch.arange(n, device=x.device)[:, None, None, None]
    c_idx = torch.arange(ch, device=x.device)[None, :, None, None]
    return xp[n_idx, c_idx, rows, cols]


def cutout(x: torch.Tensor, ratio: float = 0.5) -> torch.Tensor:
    """Zero one box per image, ratio x the height and width, centred at a random pixel
    and clipped where it runs over a border."""
    n, _, h, w = x.shape
    bh, bw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    top = torch.randint(0, h, (n, 1, 1), device=x.device) - bh // 2
    left = torch.randint(0, w, (n, 1, 1), device=x.device) - bw // 2
    rows = torch.arange(h, device=x.device).view(1, h, 1)
    cols = torch.arange(w, device=x.device).view(1, 1, w)
    inside = (rows >= top) & (rows < top + bh) & (cols >= left) & (cols < left + bw)
    return x * (~inside).unsqueeze(1).to(x.dtype)


OPS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "color": color,
    "translation": translation,
    "cutout": cutout,
}


def parse_policy(s: str) -> str:
    """--diffaug's type: "color, cutout" -> "color,cutout"; "" means off. An unknown op
    is an argparse error that lists the valid ones."""
    ops = [op.strip() for op in s.split(",") if op.strip()]
    unknown = [op for op in ops if op not in OPS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown DiffAugment op {', '.join(unknown)}; valid: {', '.join(OPS)}"
        )
    return ",".join(ops)


def DiffAugment(x: torch.Tensor, policy: str) -> torch.Tensor:
    """Apply the policy's ops in order. With policy "" this returns x itself and draws no
    random numbers, so a run without --diffaug trains exactly as before."""
    if not policy:
        return x
    for op in policy.split(","):
        x = OPS[op](x)
    return x


def _shifts(y: torch.Tensor, w: int) -> list[tuple[int, int]]:
    """For translated copies of a coded image (pixel (r, c) of channel 0 holds
    r * w + c + 1), recover each image's (dy, dx) from its first nonzero pixel."""
    out = []
    for img in y[:, 0]:
        nz = img.nonzero()
        if len(nz) == 0:
            raise AssertionError("translation returned an all-zero image")
        r, c = (int(v) for v in nz[0])
        v = round(img[r, c].item()) - 1
        out.append((r - v // w, c - v % w))
    return out


def _shifted(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """x [C, H, W] moved by (dy, dx) whole pixels, with 0 where nothing moved in."""
    _, h, w = x.shape
    out = torch.zeros_like(x)
    out[:, max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = x[
        :, max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
    ]
    return out


def _coded(n: int, h: int, w: int) -> torch.Tensor:
    """n identical images whose every pixel value is unique and nonzero, so a shifted
    copy tells exactly where each pixel went."""
    base = torch.arange(1, h * w + 1, dtype=torch.float32).view(1, h, w)
    chans = torch.cat([base + k * h * w for k in range(3)])
    return chans.expand(n, 3, h, w).clone()


def selftest():
    torch.manual_seed(0)

    # Policy: what --diffaug accepts.
    assert parse_policy("") == ""
    assert parse_policy(" color, cutout ") == "color,cutout"
    try:
        parse_policy("translate")
    except argparse.ArgumentTypeError as e:
        assert "translation" in str(e), f"the error should list the valid ops: {e}"
    else:
        raise AssertionError("parse_policy accepted the unknown op 'translate'")
    x = torch.rand(4, 3, 16, 16) * 2 - 1
    state = torch.get_rng_state()
    assert DiffAugment(x, "") is x, "policy '' must return x itself"
    assert torch.equal(torch.get_rng_state(), state), "policy '' drew random numbers"
    print("policy OK")

    # color on flat grey images: saturation and contrast leave them alone, so only the
    # brightness shows, as one constant per image in [-0.5, 0.5).
    flat = torch.full((16, 3, 8, 8), 0.2, requires_grad=True)
    y = color(flat)
    assert y.shape == flat.shape
    d = (y - flat).detach()
    per_image = d.flatten(1)
    assert (per_image.std(1) < 1e-6).all(), "brightness should be one number per image"
    b = per_image[:, 0]
    assert (b >= -0.5).all() and (b < 0.5).all(), f"brightness out of range: {b}"
    assert b.std() > 0.1, "every image should get its own brightness"
    y.sum().backward()
    assert flat.grad is not None and torch.isfinite(flat.grad).all()
    x = torch.rand(16, 3, 8, 8) * 2 - 1
    assert (color(x) - x).abs().amax() > 0.01
    print("color OK")

    # cutout: values in [1, 2), so a 0 can only come from the box.
    for h, w in ((64, 64), (32, 48)):
        x = (torch.rand(32, 3, h, w) + 1).requires_grad_()
        y = cutout(x)
        assert y.shape == x.shape
        zero = (y == 0).all(dim=1)
        ch, cw = int(h * 0.5 + 0.5), int(w * 0.5 + 0.5)
        for i in range(len(x)):
            rows, cols = zero[i].any(1).nonzero(), zero[i].any(0).nonzero()
            assert len(rows) > 0, "an image came out with no cutout box"
            top, bottom = int(rows.min()), int(rows.max())
            left, right = int(cols.min()), int(cols.max())
            bh, bw = bottom - top + 1, right - left + 1
            assert int(zero[i].sum()) == bh * bw, "the zeroed area is not one box"
            assert bh <= ch and bw <= cw, f"box {bh}x{bw} bigger than {ch}x{cw}"
            if 0 < top and bottom < h - 1:
                assert bh == ch, f"box height {bh}, expected {ch} away from borders"
            if 0 < left and right < w - 1:
                assert bw == cw, f"box width {bw}, expected {cw} away from borders"
        keep = ~zero.unsqueeze(1).expand_as(y)
        assert torch.equal(
            y[keep], x.detach()[keep]
        ), "cutout changed pixels outside the box"
        y.sum().backward()
        assert x.grad is not None and torch.equal(x.grad, keep.float())
    print("cutout OK")

    # translation on coded images: every pixel value is unique, so the output tells
    # exactly how far each image moved.
    n, h, w = 64, 64, 64
    sy = sx = int(h * 0.125 + 0.5)  # 8 at 64 px
    x = _coded(n, h, w)
    before = x.clone()
    y = translation(x)
    assert (
        isinstance(y, torch.Tensor) and y.shape == x.shape and y.dtype == x.dtype
    ), f"translation should return a tensor shaped {tuple(x.shape)}, {x.dtype}"
    assert torch.equal(x, before), (
        "translation changed its input x: build a new tensor (F.pad, indexing), don't "
        "write into x"
    )
    shifts = _shifts(y, w)
    for i, (dy, dx) in enumerate(shifts):
        if torch.equal(y[i], torch.roll(x[i], (dy, dx), (1, 2))) and (dy, dx) != (0, 0):
            raise AssertionError(
                "the pixels that leave one side came back on the other: that is "
                "torch.roll's wrap-around. Fill the area left empty with 0 instead"
            )
        assert torch.equal(y[i], _shifted(x[i], dy, dx)), (
            f"image {i} is not x moved by whole pixels with 0 where nothing moved in: "
            "every output pixel (r, c) should be input pixel (r - dy, c - dx), or 0 "
            "outside the image, the same (dy, dx) for all 3 channels"
        )
    dys = torch.tensor([s[0] for s in shifts])
    dxs = torch.tensor([s[1] for s in shifts])
    assert dys.abs().max() <= sy and dxs.abs().max() <= sx, (
        f"shifts up to ({int(dys.abs().max())}, {int(dxs.abs().max())}) at {h} px; the "
        f"limit is int(size * ratio + 0.5) = {sy}, from x's own H and W (32 only at 256)"
    )
    assert (
        len(set(shifts)) > 1
    ), "every image got the same shift: draw one (dy, dx) per image"
    assert (
        (dys < 0).any() and (dys > 0).any() and (dxs < 0).any() and (dxs > 0).any()
    ), (
        f"shifts should go both ways, in [-{sy}, {sy}]; got dy in "
        f"[{int(dys.min())}, {int(dys.max())}], dx in [{int(dxs.min())}, {int(dxs.max())}]"
    )
    assert not torch.equal(dys, dxs), "dy and dx should be drawn independently"

    xg = _coded(8, h, w).requires_grad_()
    y = translation(xg)
    y.sum().backward()
    assert xg.grad is not None, "no gradient reached x: use tensor ops only"
    for i, (dy, dx) in enumerate(_shifts(y.detach(), w)):
        stays = _shifted(_shifted(torch.ones(3, h, w), dy, dx), -dy, -dx)
        assert torch.equal(xg.grad[i], stays), (
            "the gradient should be 1 on the pixels that stay in view and 0 on those "
            "that move out"
        )

    assert translation(_coded(1, h, w)).shape == (1, 3, h, w), "batch 1 should work"
    y = translation(_coded(64, 32, 48))
    s = _shifts(y, 48)
    my, mx = max(abs(a) for a, _ in s), max(abs(b) for _, b in s)
    assert my <= 4 and mx <= 6 and mx > 4, (
        f"at 32x48 the limits are int(32 * 0.125 + 0.5) = 4 in y and "
        f"int(48 * 0.125 + 0.5) = 6 in x; got up to {my} and {mx}"
    )
    print("translation OK\ndiffaug selftest OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
