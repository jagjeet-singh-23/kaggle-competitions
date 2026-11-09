"""CycleGAN networks: a ResNet generator and a 70x70 PatchGAN discriminator.

Architecture from the CycleGAN paper (Zhu et al. 2017, arXiv 1703.10593, Appendix 7.2)
    c7s1-k  7x7 Conv, stride 1, k filters -> InstanceNorm -> ReLU
    dk      3x3 Conv, stride 2, k filters -> InstanceNorm -> ReLU       (halves the size)
    Rk      residual block, two 3x3 Convs (k filters)                   (same size)
    uk      3x3 ConvTranspose, stride 2, k filters -> InstanceNorm -> ReLU  (doubles the size)
    Ck      4x4 Conv, stride 2, k filters -> InstanceNorm -> LeakyReLU(0.2)

Order: ResnetBlock -> Generator -> Discriminator. Run the selftest after each one;
anything not built yet raises NotImplementedError.

    python3 model.py --selftest
"""

import sys

import torch
from torch import nn


def norm(ch):
    """InstanceNorm without a learnable affine, as in the original CycleGAN code. Not
    BatchNorm: the batch size is 1, and style transfer needs per-image statistics."""
    return nn.InstanceNorm2d(ch, affine=False)


def init_weights(net):
    """The paper's init: conv weights N(0, 0.02), bias 0. train.py calls this itself."""
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class ResnetBlock(nn.Module):
    """out = x + F(x), where
        F = ReflectionPad(1), Conv 3x3, norm, ReLU, ReflectionPad(1), Conv 3x3, norm
    Channels and size both stay the same, which is why x + F(x) can be added."""

    def __init__(self, ch):
        super().__init__()
        #  - nn.Conv2d(ch, ch, 3) after nn.ReflectionPad2d(1): keep padding=0, it is padded.
        #    Why reflection instead of zero padding? Zero padding creates artifacts at the
        #    image borders, and they show up in the generated images.
        self.f = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3, padding=0),
            norm(ch),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3, padding=0),
            norm(ch),
        )

    def forward(self, x):
        # skip connection
        return x + self.f(x)


def get_resnet(ch) -> ResnetBlock:
    return ResnetBlock(ch)


#  - c7s1-k:
def get_C7s1_k_blocks(
    in_channels: int, out_channels: int, last: bool = False
) -> nn.Module:
    # Why ConvTranspose2d doesn't work here:
    # that layer is for making the image bigger,
    # so it is only used in u128 and u64.
    # In the last layer, c7s1-3, the size has to stay 256,
    # so it uses a normal Conv2d, exactly like the first layer, c7s1-64.
    # Padding: at stride 1, out = in + 2 * pad - kernel + 1.
    # To keep the size the same, pad = (kernel - 1) / 2: 3 for 7x7, 1 for 3x3.
    # A 7x7 with padding=1 gives 256 + 2 * 1 - 7 + 1 = 252, hence ReflectionPad2d(3).
    layers: list[nn.Module] = [
        nn.ReflectionPad2d(3),
        nn.Conv2d(in_channels, out_channels, kernel_size=7),
    ]
    if last:
        layers.append(nn.Tanh())
    else:
        layers += [norm(out_channels), nn.ReLU(True)]
    return nn.Sequential(*layers)


def get_d_k(in_channels, out_channels: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
        ),
        norm(out_channels),
        nn.ReLU(True),
    )


def get_u_k_blocks(in_channels: int, out_channels: int) -> nn.Module:
    #  - uk:     nn.ConvTranspose2d(in, k, 3, stride=2, padding=1, output_padding=1), norm, ReLU
    #            Without output_padding=1, 64 becomes 127, not 128. Check with the formula:
    #            out = (in - 1) * stride - 2 * padding + kernel + output_padding
    return nn.Sequential(
        nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
        ),
        norm(out_channels),
        nn.ReLU(True),
    )


class Generator(nn.Module):
    """256x256 photo -> 256x256 painting (or the reverse: both generators are this class).
    The paper's 9-block ResNet:
        c7s1-64, d128, d256, R256 x 9, u128, u64, c7s1-3
    256 -> 128 -> 64, 9 residual blocks at 64, then back up to 256. The last c7s1-3 has
    no norm or ReLU but a Tanh instead, so the output is in [-1, 1] like data.py."""

    def __init__(self, ch=64, n_blocks=9):
        #  - Leave bias=True (the default) in the convs. InstanceNorm subtracts the mean,
        #    so the bias has no effect, but the original code has it, and the selftest's
        #    parameter count matches that.

        super().__init__()

        c7s1_k64 = get_C7s1_k_blocks(3, ch)
        c7s1_k3 = get_C7s1_k_blocks(ch, 3, last=True)
        d_ks: list[nn.Module] = [get_d_k(ch, 2 * ch), get_d_k(2 * ch, 4 * ch)]
        resnets: list[ResnetBlock] = [get_resnet(4 * ch) for _ in range(n_blocks)]
        uks: list[nn.Module] = [
            get_u_k_blocks(4 * ch, 2 * ch),
            get_u_k_blocks(2 * ch, ch),
        ]

        self.net = nn.Sequential(
            c7s1_k64,
            *d_ks,
            *resnets,
            *uks,
            c7s1_k3,
        )

    def forward(self, x):
        return self.net(x)


def get_C_k(
    in_channels: int, out_channels: int, stride: int = 2, use_norm: bool = True
) -> nn.Module:
    # C64 has no norm, and C512 has stride 1 (which is why the output is 30x30).
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1),
    ]
    if use_norm:
        layers.append(norm(out_channels))
    layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
    return nn.Sequential(*layers)


class Discriminator(nn.Module):
    """70x70 PatchGAN: C64-C128-C256-C512, then a 4x4 Conv down to 1 channel.
    It does not give one score for the whole image but a [N, 1, 30, 30] grid: each cell
    says whether one 70x70 patch of the input looks like a real Monet. This makes D judge
    texture and brush strokes, and it also needs fewer parameters."""

    def __init__(self, ch=64):
        super().__init__()

        c_ks: list[nn.Module] = [
            get_C_k(3, ch, use_norm=False),
            get_C_k(ch, 2 * ch),
            get_C_k(2 * ch, 4 * ch),
            get_C_k(4 * ch, 8 * ch, stride=1),
        ]
        # conv(512 -> 1): nothing after it, not even a sigmoid, because the LSGAN loss
        # works on raw scores.
        last = nn.Conv2d(8 * ch, 1, kernel_size=4, stride=1, padding=1)

        self.net = nn.Sequential(*c_ks, last)

    def forward(self, x):
        return self.net(x)


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def selftest():
    torch.manual_seed(0)

    blk = ResnetBlock(8)
    x = torch.randn(2, 8, 32, 32)
    assert blk(x).shape == x.shape, f"ResnetBlock changes the shape: {blk(x).shape}"
    # Zero all the weights: then F(x) = 0, and only the skip connection is left.
    with torch.no_grad():
        for p in blk.parameters():
            p.zero_()
    assert torch.allclose(
        blk(x), x
    ), "with all weights zero, ResnetBlock(x) should equal x -- skip connection?"
    print("ResnetBlock OK")

    g = Generator()
    x = torch.rand(2, 3, 256, 256) * 2 - 1
    y = g(x)
    assert (
        y.shape == x.shape
    ), f"Generator output {tuple(y.shape)}, expected {tuple(x.shape)}"
    assert y.abs().max() <= 1, "Generator output outside [-1, 1] -- Tanh at the end?"
    assert Generator()(torch.zeros(1, 3, 64, 64)).shape == (
        1,
        3,
        64,
        64,
    ), "should also work on 64x64"
    assert Generator(8, 2)(torch.zeros(1, 3, 64, 64)).shape == (
        1,
        3,
        64,
        64,
    ), "use ch and n_blocks"
    assert n_params(g) == 11_378_179, (
        f"Generator has {n_params(g):,} parameters, the paper's has 11,378,179. If the "
        "shapes are right, where is the difference: bias, the norm's affine, or a layer "
        "too many or too few? If you changed the architecture on purpose, remove this "
        "assert."
    )
    print("Generator OK")

    d = Discriminator()
    s = d(x)
    assert s.shape == (
        2,
        1,
        30,
        30,
    ), f"Discriminator output {tuple(s.shape)}, expected (2, 1, 30, 30)"
    assert not any(
        isinstance(m, nn.Sigmoid) for m in d.modules()
    ), "LSGAN uses no sigmoid"
    assert (
        n_params(d) == 2_764_737
    ), f"Discriminator has {n_params(d):,} parameters, the paper's has 2,764,737."
    print("Discriminator OK\nmodel selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else print(__doc__)
