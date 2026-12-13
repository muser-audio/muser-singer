"""第二条路：网络不直接出声音，出一张 mel 谱（128 带，44.1 kHz，每帧 512 个样本 = 11.6 毫秒），再交给唱歌用的声码器（chiaki，NSF-HiFiGAN：mel + 音高 → 波形）。
网络的输入和原来一样（哪个字、前后是什么字、在这个字里的位置、音高），只是帧从 5 毫秒变成 11.6 毫秒。"""
import os, json, math, numpy as np, torch, torch.nn as nn
from common import *
import model
from model import Vocab, Block, features, INITIALS, ENDS
import vocode

MSR, MHOP, NMEL = 44100, 512, 128
FPS = MSR / MHOP
MEL_FLOOR = math.log(1e-5)

def mel_frames(segs, n):
    """和 feats.frames 一样，只是按 mel 的帧（第 i 帧的中心在 (i+0.5)·512 个样本处）。"""
    idx = -np.ones(n, int); tv = np.zeros(n); te = np.zeros(n); du = np.zeros(n); t = (np.arange(n) + 0.5) / FPS
    for k, s in enumerate(segs):
        m = (t >= s["start"]) & (t < s["end"]); idx[m] = k; tv[m] = t[m] - s["vowel"]; te[m] = s["end"] - t[m]; du[m] = s["end"] - s["vowel"]
    return idx, tv, te, du

def f0_to_frames(f0_5ms, n):
    """5 毫秒一格的音高 → mel 的帧（没有音高的格子是 0）。"""
    t = (np.arange(n) + 0.5) / FPS; tf = np.arange(len(f0_5ms)) * HOP / SR; v = f0_5ms > 0
    if not v.any(): return np.zeros(n, np.float32)
    lf = np.interp(t, tf[v], np.log(f0_5ms[v])); voiced = np.interp(t, tf, v.astype(float)) > 0.5
    return np.where(voiced, np.exp(lf), 0.0).astype(np.float32)

def mel_of_wave(y44):
    """44.1 kHz 的波形 → [T,128] 的 mel（自然对数的幅度；和声码器训练时用的一样）。"""
    return vocode.mel_of(torch.from_numpy(np.asarray(y44)).float(), vocode.CHIAKI).squeeze(0).T.numpy()

class MelSinger(nn.Module):
    def __init__(self, n_fin, width=256, n_num=6):
        super().__init__(); self.n_num = n_num
        self.e_ini = nn.Embedding(len(INITIALS) + 2, 16); self.e_fin = nn.Embedding(n_fin + 1, 32); self.e_end = nn.Embedding(len(ENDS) + 2, 6); self.e_nxt = nn.Embedding(len(INITIALS) + 2, 8)
        self.inp = nn.Linear(16 + 32 + 6 + 8 + n_num + 12, width)
        self.blocks = nn.ModuleList([Block(width, d) for d in (1, 2, 4, 1, 2, 4)])
        self.gru = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(width, NMEL); nn.init.constant_(self.out.bias, -6.0)
    def forward(self, cat, num):
        num = num[..., :self.n_num]; t = num[..., 0:1]
        four = torch.cat([torch.sin(t * w) for w in (8.0, 20.0, 50.0, 120.0, 300.0, 700.0)] + [torch.cos(t * w) for w in (8.0, 20.0, 50.0, 120.0, 300.0, 700.0)], -1) * num[..., 4:5]
        x = torch.cat([self.e_ini(cat[..., 0]), self.e_fin(cat[..., 1]), self.e_end(cat[..., 2]), self.e_nxt(cat[..., 3]), num, four], -1)
        x = self.inp(x).transpose(1, 2)
        for b in self.blocks: x = b(x)
        x, _ = self.gru(x.transpose(1, 2))
        return self.out(x)

def load_mel_model(path):
    ck = torch.load(path, map_location="cpu"); vocab = Vocab(ck["finals"], keep=ck["finals"])
    net = MelSinger(len(vocab.finals), width=ck["net"]["inp.weight"].shape[0]); net.load_state_dict(ck["net"]); net.eval()
    model.PITCH_INPUT = True; model.PITCH_RANGE = ck.get("pitch_range")
    return net, vocab, ck

def snap_pitch(f0, recorded, segs):
    """告诉网络的音高：每个字取离它最近的那个"录过的音高"（Hz）。网络只见过那几个音高，在它们上面出的频谱图泛音最清楚；
    真正的音高交给声码器去挪（它本来就支持频谱图和音高差几个半音）。"""
    n = len(f0); t = (np.arange(n) + 0.5) / FPS; out = np.array(f0, dtype=np.float64); rec = np.array(sorted(recorded), float)
    for s in segs:
        m = (t >= s["start"]) & (t < s["end"]) & (f0 > 0)
        if m.any(): out[m] = rec[np.argmin(np.abs(np.log(rec) - np.log(np.median(f0[m]))))]
    return out
def render(net, vocab, segs, f0, sung=0, f0_net=None):
    """字的位置（秒）+ 每个 mel 帧的音高（Hz，0 = 没有）→ 波形（44.1 kHz）。f0_net：告诉网络的音高（不给就和 f0 一样）。"""
    n = len(f0); idx, tv, te, du = mel_frames(segs, n); cat, num, f = features(segs, idx, tv, te, du, f0.astype(np.float64), vocab, sung)
    if f0_net is not None: cat, num, _ = features(segs, idx, tv, te, du, np.asarray(f0_net, np.float64), vocab, sung)
    with torch.no_grad(): mel = net(torch.from_numpy(cat)[None], torch.from_numpy(num)[None])[0].numpy()
    mel = np.maximum(mel, MEL_FLOOR)
    return vocode.chiaki(mel, f), mel      # 音高给声码器的是接过去的那条（没有音高的地方从两边接）
