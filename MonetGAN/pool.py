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


class ImagePool:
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
        raise NotImplementedError("TODO: ImagePool.query")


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

    # Batch: har image ka alag faisla, shape same.
    out = p.query(torch.cat([img(10_000), img(10_001), img(10_002), img(10_003)]))
    assert out.shape == (4, 3, 4, 4), f"batch 4 par shape {tuple(out.shape)}"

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
