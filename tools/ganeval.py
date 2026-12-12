"""比两个模型照同一句录音重唱：python3 ganeval.py <歌手> <录音 key，如 57_tiwochang-008> <输出目录> <模型:名字> …"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))      # 公用的模块在上一层
import sys, os, json, numpy as np, torch
from scipy.signal import stft
from common import *; import model; from model import *
d = singer_dir(sys.argv[1]); key = sys.argv[2]; out = sys.argv[3]; os.makedirs(out, exist_ok=True); hp = read_json(os.path.join(d, "stats.json"))["hp"]
z = np.load(os.path.join(d, "feats", key + ".npz")); segs = json.loads(str(z["segs"])); y = load_take(os.path.join(d, "takes", str(z["wav"])), cut=hp); T = min(len(z["f0"]), len(y) // HOP); y = y[:T * HOP]
def bands(x):
    fr, t, S = stft(x, SR, nperseg=1024, noverlap=768); P = np.abs(S) ** 2; e = [100 * 2 ** (k / 3) for k in range(22)]; return 10 * np.log10(np.array([P[(fr >= a) & (fr < b)].sum(axis=0) for a, b in zip(e[:-1], e[1:])]) + 1e-10)
def flutter(x, lo, hi):
    fr, t, S = stft(x, SR, nperseg=256, noverlap=256 - 160); P = (np.abs(S[(fr > lo) & (fr < hi)]) ** 2).sum(axis=0); o = []
    for s in segs:
        m = (t > s["vowel"] + 0.1) & (t < s["end"] - 0.1)
        if m.sum() > 20: o.append(np.median(np.abs(np.diff(10 * np.log10(P[m] + 1e-14)))))
    return np.median(o)
def hn(x, lo, hi):
    o = []
    for s in segs:
        seg = x[int((s["vowel"] + 0.12) * SR):int((s["end"] - 0.1) * SR)]; W = 4096
        if len(seg) < W: continue
        hz = float(np.median(z["f0"][int((s["vowel"] + 0.12) * 200):int((s["end"] - 0.1) * 200)])); Sp = np.mean([np.abs(np.fft.rfft(seg[i:i + W] * np.hanning(W))) ** 2 for i in range(0, len(seg) - W + 1, W // 2)], axis=0); q = np.fft.rfftfreq(W, 1 / SR); H = G = 0; m = int(lo / hz) + 1
        while m * hz < hi: f = m * hz; H += Sp[(q > f - 0.12 * hz) & (q < f + 0.12 * hz)].sum(); G += Sp[(q > f + 0.25 * hz) & (q < f + 0.75 * hz)].sum(); m += 1
        o.append(10 * np.log10(H / G))
    return np.median(o)
def crest(x):
    o = []
    for s in segs:
        seg = x[int((s["vowel"] + 0.12) * SR):int((s["end"] - 0.1) * SR)]
        if len(seg) > 3000: o.append(20 * np.log10(np.abs(seg).max() / np.sqrt(np.mean(seg ** 2))))
    return np.median(o)
A = bands(y); on = A.max(axis=0) > A.max() - 35; r = lambda x: np.sqrt(np.mean(x ** 2)); pk = np.abs(y).max()
print("%-34s 谱差   毛刺 1–2k / 2–4k   泛音比泛音之间高 0.3–1.5k / 1.5–4k / 4–8k   峰值÷有效值" % "")
def show(nm, v):
    v = v * r(y) / r(v); save(os.path.join(out, nm + ".wav"), v / pk * 0.7); D = (A - bands(v))[:, on]; D -= np.median(D)
    print("%-32s %4.1f dB    %.2f / %.2f          %4.0f / %4.0f / %4.0f                    %.1f dB" % (nm[:30], np.abs(D).mean(), flutter(v, 1000, 2000), flutter(v, 2000, 4000), hn(v, 300, 1500), hn(v, 1500, 4000), hn(v, 4000, 8000), crest(v)))
show("A-录音", y)
for spec in sys.argv[4:]:
    name, tag = spec.split(":"); net, vocab, ck = load_model(os.path.join(d, name)); cat, num, f0 = features(segs, z["idx"][:T], z["tv"][:T], z["te"][:T], z["du"][:T], z["f0"][:T], vocab, int(z["sung"]))
    with torch.no_grad(): e, n = net(torch.from_numpy(cat)[None], torch.from_numpy(num)[None]); v = voice(net, e, n, torch.from_numpy(f0)[None], T * HOP, noise_seed=1, minphase=True)[0].numpy()
    show(tag, v)
