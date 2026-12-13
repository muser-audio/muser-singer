"""找毛病用：同一句，一次只换一样。A 录音；B 模型照录音的时间和音高重唱；C 时间照录音、音高换成歌里的；D 音高平着、时间换成歌里的；E 都换成歌里的。"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))      # 公用的模块在上一层
import sys, os, json, numpy as np, torch
from common import *; from model import *; from score import sung_notes; from feats import frames
d = singer_dir(sys.argv[1]); key = sys.argv[2]; proj = sys.argv[3]; out = sys.argv[4]; os.makedirs(out, exist_ok=True)
net, vocab, ck = load_model(os.path.join(d, "model.pt"))
import model; model.PITCH_INPUT = ck.get("pitch_input", True); model.PITCH_RANGE = ck.get("pitch_range")
z = np.load(os.path.join(d, "feats", key.replace("/", "_") + ".npz")); segs = json.loads(str(z["segs"])); y = load_take(os.path.join(d, "takes", str(z["wav"])), cut=read_json(os.path.join(d, "stats.json"), {}).get("hp", 70.0))
syl = [s["syl"] for s in segs]
notes, _ = sung_notes(proj)
# 歌里第一次出现这一句的地方
i0 = next(i for i in range(len(notes)) if [n["lyric"] for n in notes[i:i + len(syl)]] == syl); ns = notes[i0:i0 + len(syl)]
lead = read_json(os.path.join(d, "stats.json"))["lead"]; fs = SR / HOP
def run(segs, f0):
    T = len(f0); idx, tv, te, du = frames(segs, T); cat, num, f = features(segs, idx, tv, te, du, f0, vocab)
    with torch.no_grad():
        e, n = net(torch.from_numpy(cat)[None], torch.from_numpy(num)[None]); o, h, nz = synth(e, n, torch.from_numpy(f)[None], T * HOP, noise_seed=1)
    return o[0].numpy()
def song_segs():
    base = ns[0]["start"] - 0.5; s2 = []
    for n, s in zip(ns, segs):
        v = n["start"] - base; s2.append(dict(s, vowel=v, start=v - lead.get(s["ini"], 0.05), end=v + n["length"]))
    for i in range(1, len(s2)):
        p, s = s2[i - 1], s2[i]; s["start"] = max(s["start"], p["vowel"] + 0.5 * (min(p["end"], s["vowel"]) - p["vowel"]))
        if s["start"] < p["end"] + 0.08: p["end"] = s["start"]
    return s2
def melody(sg, T):
    semi = np.full(T, np.nan)
    for s, n in zip(sg, ns): semi[int(s["start"] * fs):min(T, int(s["end"] * fs))] = n["pitches"][0][1]
    ok = ~np.isnan(semi); semi = np.interp(np.arange(T), np.arange(T)[ok], semi[ok]); k = np.hanning(13); k /= k.sum()
    return midi_hz(np.convolve(np.pad(semi, 6, mode="edge"), k, "valid"))
f0r = z["f0"].copy(); ok = f0r > 0; f0r = np.interp(np.arange(len(f0r)), np.arange(len(f0r))[ok], f0r[ok])
T = len(f0r); sg = song_segs(); T2 = int((sg[-1]["end"] + 0.5) * fs); flat = np.full(T2, np.median(z["f0"][z["f0"] > 0]))
def w(name, v): save(os.path.join(out, name + ".wav"), v / max(1e-6, np.abs(v).max()) * 0.7)
w("A-录音", y[:T * HOP]); w("B-模型照录音的时间和音高重唱", run(segs, z["f0"]))
w("C-时间照录音，音高换成歌里的", run(segs, melody(segs, T))); w("D-音高平着，时间换成歌里的", run(sg, flat)); w("E-时间和音高都是歌里的", run(sg, melody(sg, T2)))
print("这一句：", " ".join(syl), "；录音里每个字 %.2f 秒，歌里 %s 秒" % (np.median([s["end"] - s["start"] for s in segs]), [round(n["length"], 2) for n in ns]))
