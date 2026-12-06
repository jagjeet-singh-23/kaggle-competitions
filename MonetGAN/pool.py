"""Image pool: show D a mix of older fakes, not only the ones just made.

CycleGAN paper (section 4, taken from Shrivastava et al. 2017): "we update the
discriminators using a history of generated images rather than the ones produced by
the latest generators. We keep an image buffer that stores the 50 previously created
images."

Why: without a pool, each step D only learns to catch G's *current* mistake. G changes a
little, D chases that new mistake, and the two go round in circles. The base run showed
exactly this: even at LR ~1e-5, MiFID jumped between 107.5 and 121.9 across consecutive
epochs. Showing older fakes too lets D remember G's earlier mistakes, and makes its
updates less jerky.

The pool is not saved in ckpt.pt, as in the original code. After a resume it starts
empty and fills up again within 50 steps.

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
        self.images: list[torch.Tensor] = []  # each entry is [1, 3, H, W]

    def query(self, fakes: torch.Tensor) -> torch.Tensor:
        """fakes: the images G just made, [B, 3, H, W]. Returns the same number of images,
        same shape, to use as the fakes in D's step.

        A separate decision for each image in the batch:
          - size == 0: the pool is off. Return the image as is (just detached).
          - pool not full yet (len < size): put the image in the pool and return it.
          - pool full: flip a coin.
              50%: return a random old image from the pool, and put the new image in
                   its place in the pool.
              50%: return the new image, and leave the pool as it is.
        """
        detached = fakes.detach()
        if self.size == 0:
            # pool is closed, return incoming
            return detached
        return torch.cat(
            [self._push(fake.unsqueeze(dim=0).clone()) for fake in detached], dim=0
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
        self._update_pool(chosen_image_idx, img)
        return chosen_image

    def _select_for_eviction(self, fake: torch.Tensor) -> tuple[int, torch.Tensor]:
        imgs_with_indices = [(idx, img) for idx, img in enumerate(self.images)]
        return _make_random_selection(sequence=imgs_with_indices)


def selftest():
    """Each image is filled with its own constant value, so we can tell which one came
    back."""
    torch.manual_seed(0)

    def img(v):
        return torch.full((1, 3, 4, 4), float(v))

    def value(x):
        return x.flatten()[0].item()

    # size 0: the pool is off; the input comes back as is, detached.
    p = ImagePool(0)
    x = torch.rand(2, 3, 4, 4, requires_grad=True) * 2
    out = p.query(x)
    assert out.shape == x.shape and torch.equal(
        out, x.detach()
    ), "size 0: the input should come back unchanged"
    assert (
        out.grad_fn is None and not out.requires_grad
    ), "size 0: the returned image should be detached"
    assert p.images == [], "size 0: the pool should stay empty"

    # Filling up: the first `size` images come straight back and go into the pool.
    p = ImagePool(3)
    for v in range(3):
        out = p.query(img(v))
        assert out.shape == (
            1,
            3,
            4,
            4,
        ), f"shape {tuple(out.shape)}, expected (1, 3, 4, 4)"
        assert (
            value(out) == v
        ), f"the pool is still filling, so the new image ({v}) should come back, got {value(out)}"
    assert (
        len(p.images) == 3
    ), f"after 3 images the pool should hold 3, it holds {len(p.images)}"
    assert all(
        t.shape == (1, 3, 4, 4) for t in p.images
    ), "every pool entry should be [1, 3, H, W]"

    # Full pool: ~50% new, the rest old; the new image takes the old one's place.
    new_back, n = 0, 2000
    for v in range(3, 3 + n):
        before = sorted(value(t) for t in p.images)
        out = p.query(img(v))
        got = value(out)
        assert (
            len(p.images) == 3
        ), f"the pool size should never go above 3, it is {len(p.images)}"
        after = sorted(value(t) for t in p.images)
        if got == v:
            new_back += 1
            assert (
                after == before
            ), "the new image came back, so the pool should not have changed"
        else:
            assert (
                got in before
            ), f"returned {got} is neither the new image ({v}) nor was it in the pool"
            assert (
                got not in after and v in after
            ), "an old image came back, so the new one should take its place in the pool"
    frac = new_back / n
    assert (
        0.45 < frac < 0.55
    ), f"a full pool should return the new image ~50% of the time, got {frac:.0%}"

    # Batch: a separate decision for each image. Every pool entry must stay [1, 3, H, W];
    # the whole batch does not become one entry.
    p = ImagePool(3)
    out = p.query(torch.cat([img(v) for v in range(5)]))
    assert out.shape == (5, 3, 4, 4), f"shape {tuple(out.shape)} for a batch of 5"
    assert [value(out[i]) for i in range(3)] == [
        0,
        1,
        2,
    ], "with an empty pool (size 3), the first 3 images of the batch should go into the pool and come straight back"
    assert len(p.images) == 3 and all(t.shape == (1, 3, 4, 4) for t in p.images), (
        f"after a batch of 5 the pool should hold 3 entries, each (1, 3, 4, 4); it holds "
        f"{[tuple(t.shape) for t in p.images]} -- go through the batch image by image"
    )
    seen, new_back, n = set(range(5)), 0, 0
    for b in range(500):
        vals = [5 + 4 * b + j for j in range(4)]
        out = p.query(torch.cat([img(v) for v in vals]))
        assert out.shape == (4, 3, 4, 4), f"shape {tuple(out.shape)} for a batch of 4"
        for j, v in enumerate(vals):
            got = value(out[j])
            if got == v:
                new_back += 1
            else:
                # An old image from an earlier batch, or an earlier image from this batch
                # that has just gone into the pool.
                assert (
                    got in seen or got in vals[:j]
                ), f"returned {got} was never in the pool"
            n += 1
        seen.update(vals)
        assert len(p.images) == 3 and all(
            t.shape == (1, 3, 4, 4) for t in p.images
        ), "after a batch the pool should still hold 3 entries, each (1, 3, 4, 4)"
    frac = new_back / n
    assert (
        0.45 < frac < 0.55
    ), f"in a batch too, each image should come back new ~50% of the time, got {frac:.0%}"

    # Detach: even when a fake with a graph comes in, the pool and the output are cut
    # off from the graph.
    p = ImagePool(2)
    w = torch.ones(1, requires_grad=True)
    for v in range(10):
        out = p.query(img(v) * w)
        assert out.grad_fn is None, "the returned image should be detached"
    assert all(
        t.grad_fn is None for t in p.images
    ), "the pool should store detached images"
    print("pool selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else print(__doc__)
