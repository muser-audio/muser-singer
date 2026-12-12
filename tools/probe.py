"""查"听不听得清"：拿录音里每个韵母的样子当模板，看一段声音里每个字的元音像不像它该是的那个韵母。
量的是元音中段的谱包络（去掉音高的影响：倒谱的前 24 项），最近邻。准不准只说明元音对不对，辅音另外看。"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))      # 公用的模块在上一层
import glob, json, os, sys, numpy as np
from common import *

def ceps(y, t, n=24):
    W = 1024; i = int(t * SR); s = y[max(0, i - W // 2):i + W // 2]
    if len(s) < W: return None
    S = np.log(np.abs(np.fft.rfft(s * np.hanning(W))) + 1e-7)
    return np.fft.irfft(S)[1:n + 1]

def templates(d):
    X = []
    for f in sorted(glob.glob(d + "/feats/*.npz")):
        z = np.load(f); segs = json.loads(str(z["segs"])); y = load(os.path.join(d, "takes", str(z["wav"])))
        y = y / (np.abs(y).max() + 1e-9)
        for s in segs:
            L = s["end"] - s["vowel"]
            for frac in (0.35, 0.6):
                c = ceps(y, s["vowel"] + frac * L)
                if c is not None: X.append((s["fin"], f, c, s["syl"]))
    return X

def classify(c, X, skip=None):
    best, lab = 1e18, None
    for fin, f, t, _ in X:
        if f == skip: continue
        dd = np.sum((c - t) ** 2)
        if dd < best: best, lab = dd, fin
    return lab

def score(y, segs, X, skip=None):
    y = y / (np.abs(y).max() + 1e-9); ok = 0; n = 0; wrong = []
    for s in segs:
        L = s["end"] - s["vowel"]; c = ceps(y, s["vowel"] + 0.5 * L)
        if c is None: continue
        lab = classify(c, X, skip); n += 1; ok += lab == s["fin"]
        if lab != s["fin"]: wrong.append("%s→%s" % (s["fin"], lab))
    return ok, n, wrong
