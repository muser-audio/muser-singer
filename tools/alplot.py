"""看对齐：python3 alplot.py <歌手> <out.png> <句子 key…>  白线=字的开头，绿虚线=元音开头，黄=拍子。"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))      # 公用的模块在上一层
import sys, json, os, numpy as np
from common import *
from scipy.signal import stft
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = singer_dir(sys.argv[1]); T = json.load(open(d + "/takes.json")); keys = sys.argv[3:]
fig, ax = plt.subplots(len(keys), 1, figsize=(20, 4.3 * len(keys))); ax = np.atleast_1d(ax)
for a, k in zip(ax, keys):
    z = np.load(d + "/feats/" + k.replace("/", "_") + ".npz"); segs = json.loads(str(z["segs"])); y = load(os.path.join(d, "takes", T[k]["file"]))
    fr, t, S = stft(y, SR, nperseg=512, noverlap=512 - 80); m = fr < 8000
    a.imshow(20 * np.log10(np.abs(S[m]) + 1e-6), origin="lower", aspect="auto", extent=[0, len(y) / SR, 0, 8000], cmap="magma", vmin=-95, vmax=-30)
    for i, s in enumerate(segs):
        a.axvline(s["start"], color="w", lw=1); a.axvline(s["vowel"], color="lime", lw=1, ls="--"); a.text(s["start"] + 0.01, 7300, s["syl"], color="w", fontsize=11)
        a.axvline(T[k]["first"] + i * T[k]["beat"], color="yellow", lw=1.5, ymax=0.08)
    a.axvline(segs[-1]["end"], color="r", lw=1); a.set_xlim(1.0, len(y) / SR); a.set_title(k)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=50)
