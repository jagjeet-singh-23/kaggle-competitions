"""CycleGAN ke networks: ResNet generator aur 70x70 PatchGAN discriminator.

Architecture CycleGAN paper (Zhu et al. 2017, arXiv 1703.10593, Appendix 7.2)
    c7s1-k  7x7 Conv, stride 1, k filters -> InstanceNorm -> ReLU
    dk      3x3 Conv, stride 2, k filters -> InstanceNorm -> ReLU       (size aadha)
    Rk      residual block, do 3x3 Conv (k filters)                     (size same)
    uk      3x3 ConvTranspose, stride 2, k filters -> InstanceNorm -> ReLU  (size dugna)
    Ck      4x4 Conv, stride 2, k filters -> InstanceNorm -> LeakyReLU(0.2)

Order: ResnetBlock -> Generator -> Discriminator. Har ek ke baad selftest chalao; jo
abhi nahi bana, uska NotImplementedError aayega.

    python3 model.py --selftest
"""

import sys

import torch
from torch import nn


def norm(ch):
    """InstanceNorm bina learnable affine ke, original CycleGAN code jaisa. BatchNorm nahi:
    batch size 1 hai, aur style transfer mein har image ke apne statistics chahiye."""
    return nn.InstanceNorm2d(ch, affine=False)


def init_weights(net):
    """Paper wala init: conv weights N(0, 0.02), bias 0. train.py khud call karta hai."""
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class ResnetBlock(nn.Module):
    """out = x + F(x), jahan
        F = ReflectionPad(1), Conv 3x3, norm, ReLU, ReflectionPad(1), Conv 3x3, norm
    Channels aur size dono same rehte hain, isliye x + F(x) jud sakta hai."""

    def __init__(self, ch):
        super().__init__()
        #  - nn.ReflectionPad2d(1) ke baad nn.Conv2d(ch, ch, 3): padding=0 rakho, pad ho chuka hai.
        #    Zero padding ki jagah reflection kyun? Zero padding image ke kinaron par
        #    artifacts banata hai, jo generated images mein dikhte hain.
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
    # ConvTranspose2d yahan kyun nahi chalega:
    # yeh layer image ko bada karne ke liye hoti hai.
    # Isliye sirf u128 aur u64 mein lagti hai.
    # Aakhri layer c7s1-3 mein size 256 hi rehna chahiye,
    # toh wahan normal Conv2d lagega, bilkul pehli layer c7s1-64 jaisa.
    # Padding: stride 1 par out = in + 2 * pad - kernel + 1.
    # Size same rakhne ke liye pad = (kernel - 1) / 2: 7x7 ke liye 3, 3x3 ke liye 1.
    # padding=1 ke saath 7x7: 256 + 2 * 1 - 7 + 1 = 252, isliye ReflectionPad2d(3).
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
    #            output_padding=1 ke bina 64 -> 127 banta hai, 128 nahi. Formula se check karo:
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
    """256x256 photo -> 256x256 painting (ya ulta: dono generators same class hain).
    Paper ka 9-block ResNet:
        c7s1-64, d128, d256, R256 x 9, u128, u64, c7s1-3
    256 -> 128 -> 64 par 9 residual blocks, phir wapas 256. Aakhri c7s1-3 ke baad norm
    aur ReLU nahi, uski jagah Tanh, taaki output data.py ki tarah [-1, 1] mein ho."""

    def __init__(self, ch=64, n_blocks=9):
        #  - Conv mein bias=True (default) rehne do. InstanceNorm mean ghata deta hai, toh
        #    bias ka asar khatam ho jaata hai, lekin original code mein hai aur selftest ka
        #    parameter count usi se match hota hai.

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
    # C64 ke baad norm nahi lagta, aur C512 ka stride 1 hai (isliye output 30x30).
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=1),
    ]
    if use_norm:
        layers.append(norm(out_channels))
    layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
    return nn.Sequential(*layers)


class Discriminator(nn.Module):
    """70x70 PatchGAN: C64-C128-C256-C512, phir ek 4x4 Conv jo 1 channel deta hai.
    Poori image ka ek score nahi deta, balki [N, 1, 30, 30] ka grid: har cell batata hai
    ki input ka ek 70x70 patch asli Monet lagta hai ya nahi. Isse D texture aur brush
    strokes judge karta hai, aur parameters bhi kam lagte hain."""

    def __init__(self, ch=64):
        super().__init__()

        c_ks: list[nn.Module] = [
            get_C_k(3, ch, use_norm=False),
            get_C_k(ch, 2 * ch),
            get_C_k(2 * ch, 4 * ch),
            get_C_k(4 * ch, 8 * ch, stride=1),
        ]
        # conv(512 -> 1): iske baad kuch nahi, sigmoid bhi nahi, kyunki LSGAN loss
        # raw scores par lagta hai.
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
    assert blk(x).shape == x.shape, f"ResnetBlock shape badal raha hai: {blk(x).shape}"
    # Saare weights zero karo: tab F(x) = 0, aur bacha sirf skip connection.
    with torch.no_grad():
        for p in blk.parameters():
            p.zero_()
    assert torch.allclose(
        blk(x), x
    ), "weights zero hone par ResnetBlock(x) == x hona chahiye -- skip connection?"
    print("ResnetBlock OK")

    g = Generator()
    x = torch.rand(2, 3, 256, 256) * 2 - 1
    y = g(x)
    assert (
        y.shape == x.shape
    ), f"Generator output {tuple(y.shape)}, chahiye {tuple(x.shape)}"
    assert y.abs().max() <= 1, "Generator output [-1, 1] se bahar -- aakhir mein Tanh?"
    assert Generator()(torch.zeros(1, 3, 64, 64)).shape == (
        1,
        3,
        64,
        64,
    ), "64x64 par bhi chalna chahiye"
    assert Generator(8, 2)(torch.zeros(1, 3, 64, 64)).shape == (
        1,
        3,
        64,
        64,
    ), "ch aur n_blocks use karo"
    assert n_params(g) == 11_378_179, (
        f"Generator mein {n_params(g):,} parameters, paper wale mein 11,378,179. Shapes sahi "
        "hain toh farak kahan hai: bias, norm ka affine, ya koi layer zyada/kam? Agar "
        "architecture jaan-boojh kar badla hai, toh yeh assert hata do."
    )
    print("Generator OK")

    d = Discriminator()
    s = d(x)
    assert s.shape == (
        2,
        1,
        30,
        30,
    ), f"Discriminator output {tuple(s.shape)}, chahiye (2, 1, 30, 30)"
    assert not any(
        isinstance(m, nn.Sigmoid) for m in d.modules()
    ), "LSGAN mein sigmoid nahi lagta"
    assert (
        n_params(d) == 2_764_737
    ), f"Discriminator mein {n_params(d):,} parameters, paper wale mein 2,764,737."
    print("Discriminator OK\nmodel selftest OK")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else print(__doc__)
