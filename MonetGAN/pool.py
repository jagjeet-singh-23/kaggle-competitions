"""Image pool: D ko sirf abhi bani fakes nahi, purani fakes ka mix dikhao.

CycleGAN paper (section 4, Shrivastava et al. 2017 se liya): "we update the
discriminators using a history of generated images rather than the ones produced by
the latest generators. We keep an image buffer that stores the 50 previously created
images."

Kyun: bina pool ke D har step sirf G ki *abhi wali* galti pakadna seekhta hai. G thoda
badla, D us nayi galti ke peeche bhaagta hai, aur dono gol-gol ghoomte hain. base run
mein yahi dikha: LR ~1e-5 par bhi lagaatar epochs ka MiFID 107.5 se 121.9 tak uchhla.
Purani fakes bhi dikhaane se D ko G ki pichhli galtiyan yaad rehti hain, aur uske
update kam jhatkedaar hote hain.

Pool ckpt.pt mein save nahi hota, jaise original code mein. Resume ke baad woh khaali
shuru hota hai aur 50 steps mein phir bhar jaata hai.

    python3 pool.py --selftest
"""

import sys

import torch


def _make_random_choice(threshold: float) -> bool:
    return torch.rand(1).item() < threshold


def _make_random_selection(
    sequence: list[tuple[int, torch.Tensor]],
) -> tuple[int, torch.Tensor]:
    idx = int(torch.randint(0, len(sequence), (1,)).item())
    return sequence[idx]


class ImagePool:
    threshold = 0.5

    def __init__(self, size: int = 50):
        self.size = size
        self.images: list[torch.Tensor] = []  # har entry [1, 3, H, W]

    def query(self, fakes: torch.Tensor) -> torch.Tensor:
        """fakes: G ki abhi bani images, [B, 3, H, W]. Wapas: utni hi images, same shape,
        jo D ke step mein fake ki jagah jaayengi.

        Batch ki har image ke liye alag se faisla:
          - size == 0: pool band hai. Image waisi hi wapas (bas detach karke).
          - pool abhi bhara nahi (len < size): image pool mein daalo, aur wahi wapas do.
          - pool bhara hai: sikka uchhaalo.
              50%: pool ki koi random purani image wapas do, aur pool mein uski jagah
                   yeh nayi image rakh do.
              50%: nayi image hi wapas do, pool waisa hi rahe.

        Pool mein images .detach() karke rakhna. Socho: bina detach ke, pool mein padi
        image 40 steps baad bhi kis cheez ko zinda rakhegi, aur memory ka kya hoga?

        Random ke liye torch ka RNG use karo (torch.rand, torch.randint), Python ka
        random nahi. Selftest torch.manual_seed se seed karta hai.
        """
        detached = fakes.detach()
        if self.size == 0:
            # pool is closed, return incoming
            return detached
        return torch.cat(
            [self._push(fake.unsqueeze(dim=0)) for fake in detached.clone()], dim=0
        )

    def _push(self, fake: torch.Tensor) -> torch.Tensor:
        space_left = self.size - len(self.images) > 0
        if space_left:
            self._update_pool(len(self.images), fake)
        else:
            # pool filled, evict something
            evicted = self._evict(fake)
            fake = evicted
        return fake

    def _update_pool(self, chosen_idx: int, new_image: torch.Tensor):
        if chosen_idx == len(self.images):
            self.images.append(new_image)
        else:
            self.images[chosen_idx] = new_image

    def _evict(self, img: torch.Tensor):
        return_incoming = _make_random_choice(self.threshold)
        if return_incoming:
            return img

        chosen_image_idx, chosen_image = self._select_for_eviction(img)
        if chosen_image_idx is not None:
            self._update_pool(chosen_image_idx, img)
        return chosen_image

    def _select_for_eviction(
        self, fake: torch.Tensor
    ) -> tuple[int | None, torch.Tensor]:
        imgs_with_indices = [(idx, img) for idx, img in enumerate(self.images)]
        return _make_random_selection(sequence=imgs_with_indices)


def selftest():
    """Har image ek alag constant value se bharti hai, taaki pata chale kaun si wapas aayi."""
    torch.manual_seed(0)

    def img(v):
        return torch.full((1, 3, 4, 4), float(v))

    def value(x):
        return x.flatten()[0].item()

    # size 0: pool band, input waisa hi aur detached.
    p = ImagePool(0)
    x = torch.rand(2, 3, 4, 4, requires_grad=True) * 2
    out = p.query(x)
    assert out.shape == x.shape and torch.equal(
        out, x.detach()
    ), "size 0: input waisa hi wapas aana chahiye"
    assert (
        out.grad_fn is None and not out.requires_grad
    ), "size 0: wapas aayi image detached honi chahiye"
    assert p.images == [], "size 0: pool mein kuch nahi rakhna"

    # Bharne ka daur: pehli `size` images seedhi wapas aati hain aur pool mein jaati hain.
    p = ImagePool(3)
    for v in range(3):
        out = p.query(img(v))
        assert out.shape == (
            1,
            3,
            4,
            4,
        ), f"shape {tuple(out.shape)}, chahiye (1, 3, 4, 4)"
        assert (
            value(out) == v
        ), f"pool bhar raha hai, toh nayi image ({v}) hi wapas aani chahiye, aayi {value(out)}"
    assert (
        len(p.images) == 3
    ), f"3 images ke baad pool mein 3 honi chahiye, hain {len(p.images)}"
    assert all(
        t.shape == (1, 3, 4, 4) for t in p.images
    ), "pool ki har entry [1, 3, H, W] honi chahiye"

    # Bhara pool: ~50% nayi, baaki purani; purani wali ki jagah nayi aa jaati hai.
    new_back, n = 0, 2000
    for v in range(3, 3 + n):
        before = sorted(value(t) for t in p.images)
        out = p.query(img(v))
        got = value(out)
        assert (
            len(p.images) == 3
        ), f"pool size kabhi 3 se upar nahi jaana chahiye, hai {len(p.images)}"
        after = sorted(value(t) for t in p.images)
        if got == v:
            new_back += 1
            assert (
                after == before
            ), "nayi image wapas di, toh pool nahi badalna chahiye tha"
        else:
            assert got in before, f"wapas aayi {got} na nayi hai ({v}) na pool mein thi"
            assert (
                got not in after and v in after
            ), "purani image wapas di, toh pool mein uski jagah nayi aani chahiye"
    frac = new_back / n
    assert (
        0.45 < frac < 0.55
    ), f"bhare pool mein ~50% baar nayi image aani chahiye, aayi {frac:.0%}"

    # Batch: har image ka alag faisla. Pool ki har entry [1, 3, H, W] hi rehni chahiye,
    # poora batch ek entry nahi banta.
    p = ImagePool(3)
    out = p.query(torch.cat([img(v) for v in range(5)]))
    assert out.shape == (5, 3, 4, 4), f"batch 5 par shape {tuple(out.shape)}"
    assert [value(out[i]) for i in range(3)] == [
        0,
        1,
        2,
    ], "khaali pool (size 3) mein batch ki pehli 3 images pool mein jaakar seedhi wapas aani chahiye"
    assert len(p.images) == 3 and all(t.shape == (1, 3, 4, 4) for t in p.images), (
        f"5 ke batch ke baad pool mein 3 entries chahiye, har ek (1, 3, 4, 4); hain "
        f"{[tuple(t.shape) for t in p.images]} -- batch ko image-by-image chalao"
    )
    seen, new_back, n = set(range(5)), 0, 0
    for b in range(500):
        vals = [5 + 4 * b + j for j in range(4)]
        out = p.query(torch.cat([img(v) for v in vals]))
        assert out.shape == (4, 3, 4, 4), f"batch 4 par shape {tuple(out.shape)}"
        for j, v in enumerate(vals):
            got = value(out[j])
            if got == v:
                new_back += 1
            else:
                # Purani image pichhle batches se, ya isi batch ki pehle wali image jo
                # abhi-abhi pool mein gayi.
                assert (
                    got in seen or got in vals[:j]
                ), f"wapas aayi {got} kabhi pool mein thi hi nahi"
            n += 1
        seen.update(vals)
        assert len(p.images) == 3 and all(
            t.shape == (1, 3, 4, 4) for t in p.images
        ), "batch ke baad bhi pool mein 3 entries, har ek (1, 3, 4, 4)"
    frac = new_back / n
    assert (
        0.45 < frac < 0.55
    ), f"batch mein bhi har image ~50% baar nayi aani chahiye, aayi {frac:.0%}"

    # Detach: graph wali fake aaye toh bhi pool aur output graph se kat jaayein.
    p = ImagePool(2)
    w = torch.ones(1, requires_grad=True)
    for v in range(10):
        out = p.query(img(v) * w)
        assert out.grad_fn is None, "wapas aayi image detached honi chahiye"
    assert all(
        t.grad_fn is None for t in p.images
    ), "pool mein detached images rakhni hain"
    print("pool selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else print(__doc__)
