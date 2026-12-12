"""模型：一个小网络，每 5 毫秒输出"声道的包络"和"噪声的包络"；声音由谐波 + 滤过的噪声合成出来（可求导，所以能直接拿波形训练）。
输入是 muser 本来就算得出来的东西：这是哪个字（声母、韵母）、前一个字怎么收、后一个字的声母、离元音开头多久、离这个字结束多久、音高。"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import SR, HOP, INITIALS, split, ending

ENV = 30          # 包络上取多少个点。故意取得稀：低处两点隔 150 Hz 左右，比泛音之间的距离（220 Hz 上下）还小不了多少，
                  # 网络就没法给每个泛音单独记一个音量（96 个点的时候它就是这么干的：换个音高，泛音落到它没管过的地方，声音就散了）
ENV_BREAK = 2000.0
NOISE = 64        # 噪声分多少个带
K = 110           # 最多多少个谐波
NFFT = 512
PITCH_INPUT = False   # 音高要不要告诉网络。只录了三个音高，告诉它反而坏事：换个音高它就不认识了（留一个音高不训练量过）
PITCH_RANGE = None    # 告诉网络音高的时候：只在录过的范围里告诉（更高更低的一律按边上的算，免得它瞎猜）
ENDS = ["", "a", "o", "e", "i", "u", "ü", "n", "ng", "r"]

def warp(f): return torch.log1p(f / ENV_BREAK)
WARP_MAX = math.log1p((SR / 2) / ENV_BREAK)
def mel(f): return 2595.0 * torch.log10(1.0 + f / 700.0)
MEL_MAX = float(2595.0 * math.log10(1.0 + (SR / 2) / 700.0))

class Vocab:
    def __init__(self, finals, keep=None):
        # keep：接着上一个模型练的时候，旧的韵母编号不能动，新的只往后加
        self.finals = ["<sil>"] + (list(keep) + sorted(set(finals) - set(keep)) if keep else sorted(set(finals)))
    def ini(self, i): return INITIALS.index(i) + 1 if i in INITIALS else 1
    def fin(self, f):
        if f in self.finals: return self.finals.index(f)
        # 没见过的韵母：找收尾一样、开头最像的
        same = [x for x in self.finals[1:] if ending(x) == ending(f)] or self.finals[1:]
        return self.finals.index(max(same, key=lambda x: (x[0] == f[0], -abs(len(x) - len(f)))))
    def end(self, e): return ENDS.index(e) + 1 if e in ENDS else 1

def features(segs, idx, tv, te, du, f0, vocab, sung=0):
    """帧的标注 → 网络的输入。类别 [T,4]（声母、韵母、前一个字的收尾、后一个字的声母；0 是没在唱），数值 [T,6]（最后一个：这是平着念的 0 还是照旋律唱的 1）。"""
    T = len(idx); cat = np.zeros((T, 4), np.int64)
    for k, s in enumerate(segs):
        m = idx == k
        prev = segs[k - 1] if k > 0 and s["start"] - segs[k - 1]["end"] < 0.08 else None
        nxt = segs[k + 1] if k + 1 < len(segs) and segs[k + 1]["start"] - s["end"] < 0.08 else None
        cat[m] = [vocab.ini(s["ini"]), vocab.fin(s["fin"]), vocab.end(ending(prev["fin"])) if prev else 0, vocab.ini(nxt["ini"]) if nxt else 0]
    # 音高：没有音高的帧（清辅音、没在唱）从两边接过来
    f = f0.copy(); ok = f > 0
    f = np.interp(np.arange(T), np.arange(T)[ok], f[ok]) if ok.any() else np.full(T, 200.0)
    on = (idx >= 0).astype(np.float64)
    num = np.stack([np.clip(tv, -0.3, 1.5) * on, np.clip(te, 0, 1.5) * on, np.clip(du, 0, 3.0) * on, np.log2((np.clip(f, *PITCH_RANGE) if PITCH_RANGE else f) / 220.0) * (1.0 if PITCH_INPUT else 0.0), on, np.full(T, float(sung))], axis=1)
    return cat, num.astype(np.float32), f.astype(np.float32)

class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__(); self.c1 = nn.Conv1d(c, c, 5, padding=2 * d, dilation=d); self.c2 = nn.Conv1d(c, c, 1); self.n = nn.GroupNorm(1, c)
    def forward(self, x): return x + self.c2(F.gelu(self.c1(self.n(x))))

class Singer(nn.Module):
    def __init__(self, n_fin, width=160, n_num=6):
        super().__init__(); self.n_num = n_num      # 旧模型是 5（没有念 / 唱的标记）
        self.e_ini = nn.Embedding(len(INITIALS) + 2, 16); self.e_fin = nn.Embedding(n_fin + 1, 32); self.e_end = nn.Embedding(len(ENDS) + 2, 6); self.e_nxt = nn.Embedding(len(INITIALS) + 2, 8)
        self.inp = nn.Linear(16 + 32 + 6 + 8 + n_num + 12, width)
        self.blocks = nn.ModuleList([Block(width, d) for d in (1, 2, 4, 1, 2, 4)])
        self.gru = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.env = nn.Linear(width, ENV); self.noise = nn.Linear(width, NOISE)
        nn.init.constant_(self.env.bias, -6.0); nn.init.constant_(self.noise.bias, -7.0)
    def forward(self, cat, num):
        num = num[..., :self.n_num]
        t = num[..., 0:1]      # 离元音开头多久：再给几个不同粗细的版本（辅音只有几十毫秒，要看得清）
        four = torch.cat([torch.sin(t * w) for w in (8.0, 20.0, 50.0, 120.0, 300.0, 700.0)] + [torch.cos(t * w) for w in (8.0, 20.0, 50.0, 120.0, 300.0, 700.0)], -1) * num[..., 4:5]
        x = torch.cat([self.e_ini(cat[..., 0]), self.e_fin(cat[..., 1]), self.e_end(cat[..., 2]), self.e_nxt(cat[..., 3]), num, four], -1)
        x = self.inp(x).transpose(1, 2)
        for b in self.blocks: x = b(x)
        x, _ = self.gru(x.transpose(1, 2))
        return self.env(x), self.noise(x)      # 对数幅度

def synth(env, noise, f0, n_samples, noise_seed=None, floor=0.0, minphase=False, spread=0.0):
    """包络 [B,T,ENV]、噪声 [B,T,NOISE]（对数幅度）、音高 [B,T]（Hz）→ 波形 [B,N]。"""
    B, T, _ = env.shape; dev = env.device
    k = torch.arange(1, K + 1, device=dev).view(1, 1, K)
    fk = f0.unsqueeze(-1) * k                                           # 每个谐波的频率
    # 比录音里最低的音还低的地方，包络没人教过（那儿从来没有泛音），网络随手画成了一路掉下去：
    # 唱低音时基音就弱了十几 dB，只剩上面的泛音，听着又薄又破。嘴在 200 Hz 以下本来就不怎么管事，照最低那个音的值平着接过去。
    pos = (warp(fk.clamp(min=floor)) / WARP_MAX * (ENV - 1)).clamp(0, ENV - 1 - 1e-4)
    i0 = pos.floor().long(); w = pos - i0
    amp = torch.exp(torch.gather(env, 2, i0) * (1 - w) + torch.gather(env, 2, i0 + 1) * w) * (fk < SR / 2 - 200).float()
    # 帧 → 样本
    amp = F.interpolate(amp.transpose(1, 2), size=n_samples, mode="linear", align_corners=False).transpose(1, 2)
    f = F.interpolate(f0.unsqueeze(1), size=n_samples, mode="linear", align_corners=False).squeeze(1)
    phase = 2 * math.pi * torch.cumsum(f / SR, dim=1)
    if minphase:
        # 每个泛音的相位照"最小相位"排（嘴这根管子本来就是这样的）：不这么排，所有泛音同时到顶，每个周期是一根尖刺，低音时一根一根听得见
        M = 1024; bins = torch.linspace(0, SR / 2, M // 2 + 1, device=dev).clamp(min=floor)
        bp = (warp(bins) / WARP_MAX * (ENV - 1)).clamp(0, ENV - 1 - 1e-4); b0 = bp.floor().long(); bw = bp - b0
        logA = env[:, :, b0] * (1 - bw) + env[:, :, b0 + 1] * bw                                   # [B,T,513]
        c = torch.fft.irfft(logA, n=M); fold = torch.zeros(M, device=dev); fold[0] = 1; fold[1:M // 2] = 2; fold[M // 2] = 1
        ph = torch.fft.rfft(c * fold, n=M).imag                                                    # 最小相位（弧度），[B,T,513]
        hp = (fk / (SR / 2) * (M // 2)).clamp(0, M // 2 - 1e-3); h0 = hp.floor().long(); hw = hp - h0
        phk = torch.gather(ph, 2, h0) * (1 - hw) + torch.gather(ph, 2, (h0 + 1).clamp(max=M // 2)) * hw
        phk = F.interpolate(phk.transpose(1, 2), size=n_samples, mode="linear", align_corners=False).transpose(1, 2)
        harm = (amp * torch.sin(phase.unsqueeze(-1) * k + phk)).sum(-1)
    elif spread > 0:
        # 泛音不同时到顶：第 k 个泛音晚 spread·k² 弧度（一个固定的"色散"）。不这样每个周期是一根尖刺，低音时一根一根听得见，像毛刺
        harm = (amp * torch.sin(phase.unsqueeze(-1) * k + spread * (k.float() ** 2))).sum(-1)
    else:
        harm = (amp * torch.sin(phase.unsqueeze(-1) * k)).sum(-1)
    # 噪声：白噪声在频域里按带乘上增益
    g = torch.Generator(device="cpu"); g.manual_seed(noise_seed if noise_seed is not None else int(torch.randint(0, 2 ** 31, (1,)).item()))
    white = (torch.rand(B, n_samples, generator=g) * 2 - 1).to(dev)
    win = torch.hann_window(NFFT, device=dev)
    W = torch.stft(white, NFFT, HOP, NFFT, win, return_complex=True)             # [B, 257, T']
    bins = torch.linspace(0, SR / 2, NFFT // 2 + 1, device=dev)
    bp = (mel(bins) / MEL_MAX * (NOISE - 1)).clamp(0, NOISE - 1 - 1e-4); b0 = bp.floor().long(); bw = bp - b0
    gains = torch.exp(noise)                                                      # [B,T,NOISE]
    gains = F.interpolate(gains.transpose(1, 2), size=W.shape[-1], mode="linear", align_corners=False)      # [B,NOISE,T']
    gb = gains[:, b0, :] * (1 - bw).view(1, -1, 1) + gains[:, b0 + 1, :] * bw.view(1, -1, 1)
    nz = torch.istft(W * gb, NFFT, HOP, NFFT, win, length=n_samples)
    return harm + nz, harm, nz

def mrstft(x, y, ffts=(2048, 1024, 512, 256, 128)):
    """几种窗长的谱差（幅度和对数幅度各算一份）。"""
    loss = 0.0
    for n in ffts:
        w = torch.hann_window(n, device=x.device)
        X = torch.stft(x, n, n // 4, n, w, return_complex=True).abs(); Y = torch.stft(y, n, n // 4, n, w, return_complex=True).abs()
        loss = loss + (X - Y).abs().mean() + (torch.log(X + 1e-5) - torch.log(Y + 1e-5)).abs().mean()
    return loss / len(ffts)


def load_model(path):
    """读一个训练好的模型（新旧都认）→ (网络, 韵母表, 检查点)。顺手把"告不告诉音高"这些开关设好。"""
    import sys; me = sys.modules[__name__]
    ck = torch.load(path, map_location="cpu"); vocab = Vocab(ck["finals"], keep=ck["finals"])
    net = Singer(len(vocab.finals), width=ck["net"]["inp.weight"].shape[0], n_num=ck["net"]["inp.weight"].shape[1] - (16 + 32 + 6 + 8 + 12)); net.load_state_dict(ck["net"]); net.eval()
    me.PITCH_INPUT = ck.get("pitch_input", True); me.PITCH_RANGE = ck.get("pitch_range")
    if "refiner" in ck:      # 第四条路的模型：发声公式后面还有一个修饰网络
        from disc import Refiner
        net.refiner = Refiner(); net.refiner.load_state_dict(ck["refiner"]); net.refiner.eval()
    return net, vocab, ck

def voice(net, env, noise, f0, n_samples, **kw):
    """网络的输出 → 波形。带修饰网络的模型：公式出来的泛音、噪声再过它（训练时泛音是同相位的，这里也要一样）。"""
    if getattr(net, "refiner", None) is not None:
        kw = dict(kw, minphase=False, spread=0.0); _, harm, nz = synth(env, noise, f0, n_samples, **kw); return net.refiner(harm, nz)
    return synth(env, noise, f0, n_samples, **kw)[0]
