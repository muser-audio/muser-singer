"""这条路的上限在哪：python3 oracle.py <歌手> <句子 key> <输出目录>
不经过网络，直接从录音里量出每 5 毫秒每个泛音多响、泛音之间的杂音多大，再用同一个合成公式放出来。
  A  录音
  B  公式的上限：每个泛音的音量都照录音量的（最多 110 个泛音）
  C  嘴型只用 30 个点来画（现在模型的画法）的上限
  D  现在的模型（网络猜的嘴型）
B 不好 = 泛音 + 噪声这个公式本身不够；B 好 C 不好 = 30 个点太粗；C 好 D 不好 = 网络没学好（数据少）。"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))      # 公用的模块在上一层
import sys, os, json, math, numpy as np, torch, torch.nn.functional as F
from common import *; import model; from model import *
d = singer_dir(sys.argv[1]); key = sys.argv[2]; out = sys.argv[3]; os.makedirs(out, exist_ok=True)
z = np.load(os.path.join(d, "feats", key.replace("/", "_") + ".npz")); segs = json.loads(str(z["segs"])); y = load_take(os.path.join(d, "takes", str(z["wav"])), cut=read_json(os.path.join(d, "stats.json"), {}).get("hp", 70.0))
T = min(len(z["f0"]), len(y) // HOP); f0 = z["f0"][:T].copy(); voiced = (f0 > 0) & (z["conf"][:T] > 0.5)
ok = f0 > 0; f0i = np.interp(np.arange(T), np.arange(T)[ok], f0[ok]).astype(np.float32)
# 每帧的谱（窗 40 毫秒：分得开 140 Hz 的泛音）
W = 1280; win = np.hanning(W); pad = np.pad(y, (W // 2, W // 2)); NF = 4096; fr = np.fft.rfftfreq(NF, 1 / SR)
S = np.array([np.abs(np.fft.rfft(pad[t * HOP:t * HOP + W] * win, NF)) for t in range(T)])          # [T, 2049]
amp = np.zeros((T, K), np.float32); bins = np.arange(NF // 2 + 1)
for t in range(T):
    if not voiced[t]: continue
    fk = f0i[t] * np.arange(1, K + 1); m = fk < SR / 2 - 200; b = np.round(fk[m] / (SR / NF)).astype(int)
    pk = np.maximum.reduce([S[t, np.clip(b + o, 0, NF // 2)] for o in (-2, -1, 0, 1, 2)])           # 峰附近取最大（音高量得不那么准）
    amp[t, :m.sum()] = pk * 2 / win.sum()
# 杂音：有声的帧取泛音之间的谷底，没声的帧整个谱都是杂音；分到 64 个带
nb = np.zeros((T, NOISE), np.float32); bm = (2595 * np.log10(1 + fr / 700) / MEL_MAX * (NOISE - 1)); bi = np.clip(np.round(bm).astype(int), 0, NOISE - 1)
ref = math.sqrt((win ** 2).sum() / 3)                                                                  # 均匀白噪声过这个窗，每个频点的大小
for t in range(T):
    s = S[t].copy()
    if voiced[t]:
        h = max(2, int(f0i[t] / (SR / NF)))
        from scipy.ndimage import minimum_filter1d, uniform_filter1d
        s = uniform_filter1d(minimum_filter1d(s, h), h) * 1.6                                          # 谷底比平均低一截：瑞利分布的最小值，补回来（常规的估法）
    for b in range(NOISE):
        m = bi == b
        if m.any(): nb[t, b] = np.sqrt(np.mean(s[m] ** 2)) / ref
nb = np.maximum(nb, 1e-7)
def harm_synth(amp, f0):
    a = F.interpolate(torch.from_numpy(amp).T[None], size=T * HOP, mode="linear", align_corners=False)[0].T
    f = F.interpolate(torch.from_numpy(f0)[None, None], size=T * HOP, mode="linear", align_corners=False)[0, 0]
    ph = 2 * math.pi * torch.cumsum(f / SR, 0); k = torch.arange(1, K + 1)
    return (a * torch.sin(ph[:, None] * k)).sum(-1).numpy()
def noise_synth(nb):
    env0 = torch.full((1, T, ENV), -30.0); _, _, nz = synth(env0, torch.log(torch.from_numpy(nb))[None], torch.from_numpy(f0i)[None], T * HOP, noise_seed=1); return nz[0].numpy()
nz = noise_synth(nb); B = harm_synth(amp, f0i) + nz
# C：把量到的泛音音量压成 30 个点（最小二乘，对数域，加一点平滑）
pos = lambda hz: np.log1p(hz / ENV_BREAK) / WARP_MAX * (ENV - 1)
envs = np.full((T, ENV), -30.0, np.float32); L = np.diff(np.eye(ENV), 2, axis=0)
for t in range(T):
    if not voiced[t]: continue
    fk = f0i[t] * np.arange(1, K + 1); m = (fk < SR / 2 - 200) & (amp[t] > 0); p = pos(fk[m]); i0 = np.floor(p).astype(int).clip(0, ENV - 2); w = p - i0
    A = np.zeros((m.sum(), ENV)); A[np.arange(m.sum()), i0] = 1 - w; A[np.arange(m.sum()), i0 + 1] = w
    envs[t] = np.linalg.solve(A.T @ A + 0.05 * L.T @ L + 1e-4 * np.eye(ENV), A.T @ np.log(amp[t][m] + 1e-7))
with torch.no_grad(): Ch = synth(torch.from_numpy(envs)[None], torch.full((1, T, NOISE), -30.0), torch.from_numpy(f0i)[None], T * HOP, noise_seed=1)[1][0].numpy()
vmask = np.repeat(voiced.astype(np.float32), HOP); vmask = np.convolve(vmask, np.hanning(161) / np.hanning(161).sum(), "same"); C = Ch * vmask + nz
net, vocab, ck = load_model(os.path.join(d, "model.pt")); model.PITCH_INPUT = ck.get("pitch_input", True); model.PITCH_RANGE = ck.get("pitch_range")
cat, num, f = features(segs, z["idx"][:T], z["tv"][:T], z["te"][:T], z["du"][:T], z["f0"][:T], vocab)
with torch.no_grad(): e, n = net(torch.from_numpy(cat)[None], torch.from_numpy(num)[None]); D = synth(e, n, torch.from_numpy(f)[None], T * HOP, noise_seed=1)[0][0].numpy()
from scipy.signal import stft
def bands(x):
    q, _, P = stft(x, SR, nperseg=1024, noverlap=768); P = np.abs(P) ** 2; ed = [100 * 2 ** (k / 3) for k in range(22)]
    return 10 * np.log10(np.array([P[(q >= a) & (q < b)].sum(axis=0) for a, b in zip(ed[:-1], ed[1:])]) + 1e-10)
A0 = bands(y[:T * HOP]); on = A0.max(axis=0) > A0.max() - 35; rms = lambda x: np.sqrt(np.mean(x ** 2))
for name, v in (("A-录音", y[:T * HOP]), ("B-公式的上限（每个泛音照录音量）", B), ("C-嘴型只用30个点的上限", C), ("D-现在的模型", D)):
    v = v * rms(y[:T * HOP]) / rms(v); save(os.path.join(out, name + ".wav"), v / np.abs(y).max() * 0.7)
    if name[0] != "A":
        Dd = (A0 - bands(v))[:, on]; Dd -= np.median(Dd); print("%s：和录音的谱差 %.1f dB" % (name, np.abs(Dd).mean()))
