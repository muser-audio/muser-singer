"""第二条路的"唱"：python3 melsing.py <歌手> <工程.muser.json> -o out.wav [--track 歌声] [--from 秒] [--to 秒] [--model mel.pt]
字的位置、音高曲线和 sing.py 一样（同一套规则）；网络出 mel，chiaki 声码器出声音（44.1 kHz）。"""
import argparse, os, json, math, numpy as np, torch
from scipy.io import wavfile
from common import *
from score import sung_notes
from melmodel import *

ap = argparse.ArgumentParser(); ap.add_argument("singer"); ap.add_argument("project"); ap.add_argument("-o", "--out", default="sing.wav"); ap.add_argument("--track"); ap.add_argument("--model", default="mel.pt")
ap.add_argument("--from", dest="t0", type=float, default=0.0); ap.add_argument("--to", dest="t1", type=float, default=1e9); ap.add_argument("--transpose", type=int, default=0); ap.add_argument("--vibrato", type=float, default=None); ap.add_argument("--wobble", type=float, default=1.0); ap.add_argument("--no-snap", dest="snap", action="store_false", help="对比用：把谱上的音高原样告诉网络（默认是取最近的录过的音高，真正的音高只给声码器——没录过的音高上泛音清楚得多）")
a = ap.parse_args(); d = singer_dir(a.singer); net, vocab, ck = load_mel_model(os.path.join(d, a.model))
_st = read_json(os.path.join(d, "stats.json")); lead = _st["lead"]; style = (_st.get("style") or {}) if ck.get("sung", 0) > 0 else {}
VIB_HZ = style.get("vibrato_hz", 5.5); VIB = a.vibrato if a.vibrato is not None else style.get("vibrato_cents", 18.0); ONSET = style.get("onset_cents", -7.0)
notes, _ = sung_notes(a.project, a.track); notes = [n for n in notes if a.t0 <= n["start"] < a.t1]; base = notes[0]["start"] - 0.5; segs = []
for n in notes:
    ini, fin = split(n["lyric"]); v = n["start"] - base
    segs.append(dict(syl=n["lyric"], ini=ini, fin=fin, vowel=v, start=v - lead.get(ini, 0.05), end=v + n["length"], pitches=n["pitches"]))
for i in range(1, len(segs)):
    p, s = segs[i - 1], segs[i]; s["start"] = max(s["start"], p["vowel"] + 0.5 * (min(p["end"], s["vowel"]) - p["vowel"]))
    if s["start"] < p["end"] + 0.08: p["end"] = s["start"]
total = segs[-1]["end"] + 0.6; T = int(total * FPS); fs = FPS
semi = np.full(T, np.nan)
for s in segs:
    for j, (t, p) in enumerate(s["pitches"]):
        a0 = int((s["vowel"] + t) * fs) if j else int(s["start"] * fs); b0 = int((s["vowel"] + (s["pitches"][j + 1][0] if j + 1 < len(s["pitches"]) else s["end"] - s["vowel"])) * fs)
        semi[max(0, a0):min(T, b0)] = p + a.transpose
ok = ~np.isnan(semi); semi = np.interp(np.arange(T), np.arange(T)[ok], semi[ok])
ker = np.hanning(int(0.06 * fs) | 1); ker /= ker.sum(); semi = np.convolve(np.pad(semi, len(ker) // 2, mode="edge"), ker, "valid")
for s in segs:
    if s["end"] - s["vowel"] > 0.6:
        a0, b0 = int((s["vowel"] + 0.35) * fs), int(s["end"] * fs); t = np.arange(b0 - a0) / fs; semi[a0:b0] += VIB / 100 * np.minimum(1, t / 0.3) * np.sin(2 * np.pi * VIB_HZ * t)
if a.wobble > 0:
    rng = np.random.default_rng(7)
    def band(n, taps): x = np.convolve(rng.standard_normal(n + taps), np.hanning(taps) / np.hanning(taps).sum(), "same")[:n]; return x / x.std()
    w = 7.0 * band(T, 27)
    for i, s in enumerate(segs):
        a0, b0 = int(s["vowel"] * fs), min(T, int(s["end"] * fs)); t = np.arange(b0 - a0) / fs; w[a0:b0] += ONSET * np.exp(-t / 0.12)
        if i + 1 == len(segs) or segs[i + 1]["start"] - s["end"] > 0.08: k = min(5, b0 - a0); w[b0 - k:b0] += -25.0 * (np.arange(k) / k) ** 2
    semi = semi + a.wobble * w / 100
f0 = midi_hz(semi).astype(np.float32)
f0_net = None
if a.snap:
    import glob
    meds = sorted(float(np.median(z["f0"][z["f0"] > 0])) for z in (np.load(x) for x in glob.glob(os.path.join(d, "feats", "*.npz"))) if not int(z["sung"])); rec = []
    for m in meds:      # 录过的音高：把各句的中位音高按半音归堆
        if not rec or abs(12 * math.log2(m / rec[-1][0])) > 0.7: rec.append([m, 1])
        else: rec[-1][0] = (rec[-1][0] * rec[-1][1] + m) / (rec[-1][1] + 1); rec[-1][1] += 1
    f0_net = snap_pitch(f0, [r[0] for r in rec if r[1] >= 5], segs)
y, mel = render(net, vocab, segs, f0, 0, f0_net)
y = y / max(1e-6, np.abs(y).max()) * 0.7; wavfile.write(a.out, MSR, (y * 32767).astype(np.int16)); print("写好了 %s：%.1f 秒，%d 个字" % (a.out, len(y) / MSR, len(segs)))
