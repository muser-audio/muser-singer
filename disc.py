"""第四条路用的：修饰网络（接在发声公式后面）和鉴别器（分辨真录音 / 合成的）。都很小，只为一个人的嗓子训练。
鉴别器照 HiFi-GAN 的两种：按周期折起来看（MPD）、按几种分辨率的频谱看（MRD）。"""
import torch, torch.nn as nn, torch.nn.functional as F

class Refiner(nn.Module):
    """发声公式出来的泛音和噪声（两路波形）→ 修饰过的波形。最后一层从零开始：一开始等于公式原样的输出。"""
    def __init__(self, c=32, dil=(1, 3, 9, 27, 1, 3, 9)):
        super().__init__(); self.inp = nn.Conv1d(2, c, 7, padding=3)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LeakyReLU(0.1), nn.Conv1d(c, c, 5, padding=2 * d, dilation=d), nn.LeakyReLU(0.1), nn.Conv1d(c, c, 1)) for d in dil])
        self.out = nn.Conv1d(c, 1, 7, padding=3); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self, harm, nz):
        x = self.inp(torch.stack([harm, nz], 1))
        for b in self.blocks: x = x + b(x)
        return harm + nz + self.out(F.leaky_relu(x, 0.1)).squeeze(1)

class _P(nn.Module):
    def __init__(self, period, ch=(16, 48, 128, 256)):
        super().__init__(); self.p = period; c0 = 1; L = []
        for c in ch: L.append(nn.utils.parametrizations.weight_norm(nn.Conv2d(c0, c, (5, 1), (3, 1), padding=(2, 0)))); c0 = c
        self.convs = nn.ModuleList(L); self.post = nn.utils.parametrizations.weight_norm(nn.Conv2d(c0, 1, (3, 1), padding=(1, 0)))
    def forward(self, x):
        b, n = x.shape; pad = (-n) % self.p; x = F.pad(x, (0, pad), mode="reflect").view(b, 1, -1, self.p); fm = []
        for c in self.convs: x = F.leaky_relu(c(x), 0.1); fm.append(x)
        return self.post(x).flatten(1), fm
class _R(nn.Module):
    def __init__(self, n_fft, ch=24):
        super().__init__(); self.n = n_fft; self.register_buffer("win", torch.hann_window(n_fft)); wn = nn.utils.parametrizations.weight_norm
        self.convs = nn.ModuleList([wn(nn.Conv2d(1, ch, (3, 9), padding=(1, 4))), wn(nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))), wn(nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))), wn(nn.Conv2d(ch, ch, (3, 3), padding=1))])
        self.post = wn(nn.Conv2d(ch, 1, (3, 3), padding=1))
    def forward(self, x):
        S = torch.stft(x, self.n, self.n // 4, self.n, self.win, return_complex=True).abs().transpose(1, 2).unsqueeze(1); S = torch.log(S + 1e-4); fm = []
        for c in self.convs: S = F.leaky_relu(c(S), 0.1); fm.append(S)
        return self.post(S).flatten(1), fm
class Discriminators(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), ffts=(1024, 2048, 512)):
        super().__init__(); self.ds = nn.ModuleList([_P(p) for p in periods] + [_R(n) for n in ffts])
    def forward(self, x): return [d(x) for d in self.ds]

def d_loss(D, real, fake):
    l = 0.0
    for (r, _), (f, _) in zip(D(real), D(fake.detach())): l = l + ((r - 1) ** 2).mean() + (f ** 2).mean()
    return l
def g_loss(D, real, fake):
    adv = 0.0; fm = 0.0
    with torch.no_grad(): R = D(real)
    for (_, fr), (f, ff) in zip(R, D(fake)):
        adv = adv + ((f - 1) ** 2).mean()
        for a, b in zip(fr, ff): fm = fm + (a - b).abs().mean()
    return adv, fm
