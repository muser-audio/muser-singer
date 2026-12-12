"""第二条路的检验：python3 meleval.py <歌手> <模型> <录音名字的开头> [输出目录]
让模型照这些录音的时间和音高出 mel、过声码器，和录音比（和 holdout.py 同一个量法）；也给出"录音自己的 mel 过声码器"的数（声码器的上限）。"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))      # 公用的模块在上一层
import sys, glob, json, os, numpy as np, torch
from scipy.signal import stft, resample_poly
from common import *
from melmodel import *
import vocode
def bands(y):
    fr, t, S = stft(y, SR, nperseg=1024, noverlap=768); P = np.abs(S) ** 2; e = [100 * 2 ** (k / 3) for k in range(22)]
    return 10 * np.log10(np.array([P[(fr >= a) & (fr < b)].sum(axis=0) for a, b in zip(e[:-1], e[1:])]) + 1e-10)
def to32(y): return resample_poly(y, 320, 441)
d = singer_dir(sys.argv[1]); net, vocab, ck = load_mel_model(os.path.join(d, sys.argv[2])); hp = read_json(os.path.join(d, "stats.json"))["hp"]; out = sys.argv[4] if len(sys.argv) > 4 else None
dm, dc, dmel = [], [], []
for f in sorted(glob.glob(os.path.join(d, "feats", sys.argv[3] + "*.npz"))):
    z = np.load(f); segs = json.loads(str(z["segs"])); y = load_take(os.path.join(d, "takes", str(z["wav"])), sr=MSR, cut=hp); e = np.sqrt(np.convolve(y ** 2, np.ones(2205) / 2205, "same")); y = y * (0.1 / max(1e-5, np.percentile(e, 90)))
    mel = mel_of_wave(y); n = len(mel); f0 = f0_to_frames(z["f0"], n); w, pm = render(net, vocab, segs, f0, int(z["sung"]))
    idx, _, _, _ = mel_frames(segs, n); f0c = np.where(f0 > 0, f0, 0); ok = f0c > 0; f0c = np.interp(np.arange(n), np.arange(n)[ok], f0c[ok]).astype(np.float32) if ok.any() else f0c
    c = vocode.chiaki(np.maximum(mel, MEL_FLOOR), f0c)
    A = bands(to32(y)); m = lambda B: min(A.shape[1], B.shape[1])
    for wav, acc in ((w, dm), (c, dc)):
        B = bands(to32(wav)); k = m(B); on = A[:, :k].max(axis=0) > A.max() - 35; D = A[:, :k][:, on] - B[:, :k][:, on]; D -= np.median(D); acc.append(np.abs(D).mean())
    on = idx >= 0; dmel.append(np.abs(pm[on] - np.maximum(mel, MEL_FLOOR)[on]).mean() * 8.686)
    if out:
        os.makedirs(out, exist_ok=True); from scipy.io import wavfile; b = os.path.basename(f)[:-4]; pk = max(np.abs(y).max(), np.abs(w).max(), np.abs(c).max()) / 0.8
        for tag, v in (("a-录音", y), ("b-录音的 mel 过声码器", c), ("c-模型出的 mel 过声码器", w)): wavfile.write(os.path.join(out, "%s-%s.wav" % (b, tag)), MSR, (np.clip(v / pk, -1, 1) * 32767).astype(np.int16))
print("%s 对 %s*（%d 句）：模型 → 声码器 谱差 %.1f dB；录音的 mel → 声码器（上限）%.1f dB；mel 本身差 %.1f dB" % (sys.argv[2], sys.argv[3], len(dm), np.mean(dm), np.mean(dc), np.mean(dmel)))
