"""检验：python3 holdout.py <歌手> <模型文件> <没训练过的录音的名字开头>
让模型照那些没训练过的录音的时间和音高唱一遍，和录音本身比（三分之一倍频程、逐帧的谱差，dB；越小越像）。"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))      # 公用的模块在上一层
import sys, glob, json, os, numpy as np, torch
from common import *; import model; from model import *
from scipy.signal import stft
def bands(y):
    fr, t, S = stft(y, SR, nperseg=1024, noverlap=768); P = np.abs(S) ** 2; edges = [100 * 2 ** (k / 3) for k in range(22)]
    return 10 * np.log10(np.array([P[(fr >= a) & (fr < b)].sum(axis=0) for a, b in zip(edges[:-1], edges[1:])]) + 1e-10)
def evaluate(d, name, prefix, f0_of=None, style=None):
    net, vocab, ck = load_model(os.path.join(d, name)); model.PITCH_INPUT = ck.get("pitch_input", True); model.PITCH_RANGE = ck.get("pitch_range")
    ds = []; lv = []
    for f in sorted(glob.glob(os.path.join(d, "feats", prefix + "*.npz"))):
        z = np.load(f); segs = json.loads(str(z["segs"])); y = load_take(os.path.join(d, "takes", str(z["wav"])), cut=read_json(os.path.join(d, "stats.json"), {}).get("hp", 70.0))
        cat, num, f0 = features(segs, z["idx"], z["tv"], z["te"], z["du"], z["f0"], vocab, (int(z["sung"]) if "sung" in z else 0) if style is None else style); T = len(f0)
        with torch.no_grad():
            e, n = net(torch.from_numpy(cat)[None], torch.from_numpy(num)[None]); o = voice(net, e, n, torch.from_numpy(f0)[None], T * HOP, noise_seed=1)      # 带修饰网络的模型也算上
        A = bands(y[:T * HOP]); B = bands(o[0].numpy()); m = min(A.shape[1], B.shape[1]); on = A[:, :m].max(axis=0) > A.max() - 35
        D = A[:, :m][:, on] - B[:, :m][:, on]; lv.append(abs(np.median(D))); D = D - np.median(D)      # 整句的音量差另外算，不算进谱差
        ds.append(np.abs(D).mean())
    return float(np.mean(ds)), float(np.mean(lv)), len(ds)
if __name__ == "__main__":
    st = int(sys.argv[4]) if len(sys.argv) > 4 else None
    d = singer_dir(sys.argv[1]); print("%s 对 %s*：谱差 %.1f dB，另有整句音量差 %.1f dB（%d 句）" % (sys.argv[2], sys.argv[3], *evaluate(d, sys.argv[2], sys.argv[3], style=st)))
