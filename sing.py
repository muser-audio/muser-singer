"""唱：python3 sing.py <歌手名> <工程.muser.json> -o out.wav [--method ddsp|ddsp-gan|mel|base] [--track 歌声] [--from 秒] [--to 秒] [--transpose 半音]
--method 和训练时用的一样（默认 ddsp；mel 出 44.1 kHz，别的 32 kHz）。
照工程里唱的那条轨（每个字的拼音、音高、时间）用训练好的模型唱出来。只出人声。"""
import sys, os, runpy
if "--method" in sys.argv:      # 方法不是 ddsp 的：交给那种方法的脚本（参数原样）
    _i = sys.argv.index("--method"); _m = sys.argv[_i + 1]; del sys.argv[_i:_i + 2]
    if _m == "mel": sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "melsing.py"); runpy.run_path(sys.argv[0], run_name="__main__"); sys.exit(0)
    if _m == "base": sys.argv[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "basesing.py"); runpy.run_path(sys.argv[0], run_name="__main__"); sys.exit(0)
    if _m == "ddsp-gan" and "--model" not in sys.argv: sys.argv += ["--model", "model_gan.pt"]
import argparse, os, json, math, numpy as np, torch
from common import *
from model import *
from score import sung_notes
from feats import frames

ap = argparse.ArgumentParser(); ap.add_argument("singer"); ap.add_argument("project"); ap.add_argument("-o", "--out", default="sing.wav"); ap.add_argument("--track")
ap.add_argument("--from", dest="t0", type=float, default=0.0); ap.add_argument("--to", dest="t1", type=float, default=1e9); ap.add_argument("--transpose", type=int, default=0); ap.add_argument("--vibrato", type=float, default=None)
ap.add_argument("--wobble", type=float, default=1.0, help="音高不那么死：1 = 和录音里量到的一样（慢的起伏 7 音分、快的抖动 5 音分，字头先低 7 音分，句尾掉 25 音分）")
ap.add_argument("--model", default="model.pt"); ap.add_argument("--lead-scale", action="store_true", help="短的字声母也跟着短一点（√倍）：配 train.py --keep-consonant")
ap.add_argument("--style", default="auto", help="用哪种嗓音：念（平着念的录音）/ 唱（照旋律唱的录音）/ auto = 录过唱的就用唱")
ap.add_argument("--spread", type=float, default=0.0, help="泛音的相位色散（0 = 所有泛音同时到顶；0.4 上下和录音里量到的最接近）")
ap.add_argument("--breath", type=float, default=1.0, help="气声（噪声那一路）乘多少；0 = 只有泛音（和 muser 里 yssinger 的 breath 是一回事）")
ap.add_argument("--consonant", type=float, default=0.0, help="字头（元音开始之前）的气声、擦声加减多少 dB")
ap.add_argument("--vowel-noise", type=float, default=0.0, help="元音里的气声加减多少 dB（负的是减）。辅音不动")
ap.add_argument("--no-minphase", dest="minphase", action="store_false", help="对比用：泛音同时到顶（默认按声道的规律排开——听过对比后定的）"); ap.add_argument("--jitter", type=float, default=1.0, help="快的抖动乘多少（0 = 只留慢的起伏）")
ap.add_argument("--no-floor", action="store_true", help="对比用：不做低音的修正")
a = ap.parse_args(); d = singer_dir(a.singer)
import glob
_f = np.concatenate([np.load(x)["f0"] for x in glob.glob(os.path.join(d, "feats", "*.npz"))]); lowest = float(np.percentile(_f[_f > 0], 5))      # 录音里最低的音（Hz）
net, vocab, ck = load_model(os.path.join(d, a.model))
import model; model.PITCH_INPUT = ck.get("pitch_input", True); model.PITCH_RANGE = ck.get("pitch_range")
_st = read_json(os.path.join(d, "stats.json")); lead = _st["lead"]; style = (_st.get("style") or {}) if ck.get("sung", 0) > 0 else {}      # 模型没用过照旋律唱的录音：什么都不从它们那里取
# 揉音、字头的滑：录过照旋律唱的，用从那些录音里量到的；没有就用常规值（5.5 Hz、±18 音分、字头低 7 音分）
VIB_HZ = style.get("vibrato_hz", 5.5); VIB = a.vibrato if a.vibrato is not None else style.get("vibrato_cents", 18.0); ONSET = style.get("onset_cents", -7.0)
notes, _ = sung_notes(a.project, a.track); notes = [n for n in notes if a.t0 <= n["start"] < a.t1]
base = notes[0]["start"] - 0.5
TYP = 0.74      # 录音里一个字的元音多长（一拍 0.79 秒减掉声母）
segs = []
for i, n in enumerate(notes):
    ini, fin = split(n["lyric"]); v = n["start"] - base
    ld = lead.get(ini, 0.05) / (max(1.0, TYP / max(0.05, n["length"])) ** 0.5 if a.lead_scale else 1.0)
    segs.append(dict(syl=n["lyric"], ini=ini, fin=fin, vowel=v, start=v - ld, end=v + n["length"], pitches=n["pitches"]))
for i in range(1, len(segs)):
    # 前一个字让出后一个字辅音的位置；辅音不能挤掉前一个字一半以上
    p, s = segs[i - 1], segs[i]
    s["start"] = max(s["start"], p["vowel"] + 0.5 * (min(p["end"], s["vowel"]) - p["vowel"]))
    if s["start"] < p["end"] + 0.08: p["end"] = s["start"]
total = segs[-1]["end"] + 0.6; T = int(total * SR / HOP); fs = SR / HOP
idx, tv, te, du = frames(segs, T)
# 音高：每个音平在谱子的音上，换音的地方滑过去（60 毫秒），长音过了 0.35 秒开始揉（5.5 Hz，深度 --vibrato 音分；常规值）
semi = np.full(T, np.nan)
for s in segs:
    for j, (t, p) in enumerate(s["pitches"]):
        a0 = int((s["vowel"] + t) * fs) if j else int(s["start"] * fs); b0 = int((s["vowel"] + (s["pitches"][j + 1][0] if j + 1 < len(s["pitches"]) else s["end"] - s["vowel"])) * fs)
        semi[max(0, a0):min(T, b0)] = p + a.transpose
ok = ~np.isnan(semi); semi = np.interp(np.arange(T), np.arange(T)[ok], semi[ok])
ker = np.hanning(int(0.06 * fs) | 1); ker /= ker.sum(); semi = np.convolve(np.pad(semi, len(ker) // 2, mode="edge"), ker, "valid")
for s in segs:
    L = s["end"] - s["vowel"]
    if L > 0.6:
        a0, b0 = int((s["vowel"] + 0.35) * fs), int(s["end"] * fs); t = np.arange(b0 - a0) / fs
        semi[a0:b0] += VIB / 100 * np.minimum(1, t / 0.3) * np.sin(2 * np.pi * VIB_HZ * t)
if a.wobble > 0:
    rng = np.random.default_rng(7)
    def band(n, taps): x = np.convolve(rng.standard_normal(n + taps), np.hanning(taps) / np.hanning(taps).sum(), "same")[:n]; return x / x.std()
    w = 7.0 * band(T, 61) + a.jitter * 4.9 * (lambda x: (x - np.convolve(x, np.ones(21) / 21, "same")) / 0.9)(band(T, 7))
    for i, s in enumerate(segs):
        a0, b0 = int(s["vowel"] * fs), min(T, int(s["end"] * fs)); t = np.arange(b0 - a0) / fs
        w[a0:b0] += ONSET * np.exp(-t / 0.12)                                   # 字头：略低一点，0.2 秒里回来
        if i + 1 == len(segs) or segs[i + 1]["start"] - s["end"] > 0.08:       # 后面没字了：最后 50 毫秒掉下去
            k = min(10, b0 - a0); w[b0 - k:b0] += -25.0 * (np.arange(k) / k) ** 2
    semi = semi + a.wobble * w / 100
f0 = midi_hz(semi)
sung = 1 if a.style == "唱" or (a.style == "auto" and ck.get("sung", 0) > 0) else 0
cat, num, f = features(segs, idx, tv, te, du, f0, vocab, sung)
with torch.no_grad():
    env, noise = net(torch.from_numpy(cat)[None], torch.from_numpy(num)[None])
    if a.consonant:
        g = np.where((idx >= 0) & (tv <= 0.01), a.consonant, 0.0); g = np.convolve(g, np.hanning(5) / np.hanning(5).sum(), "same")
        noise = noise + torch.from_numpy(g.astype(np.float32))[None, :, None] * (math.log(10) / 20)
    if a.vowel_noise:
        g = np.where((idx >= 0) & (tv > 0.03), a.vowel_noise, 0.0); g = np.convolve(g, np.hanning(9) / np.hanning(9).sum(), "same")      # 元音开头 30 毫秒之后才动，前后 20 毫秒渐变
        noise = noise + torch.from_numpy(g.astype(np.float32))[None, :, None] * (math.log(10) / 20)
    if a.breath != 1.0: noise = noise + math.log(max(a.breath, 1e-9))
    y = voice(net, env, noise, torch.from_numpy(f)[None], T * HOP, noise_seed=1, floor=0.0 if a.no_floor else lowest, minphase=a.minphase, spread=a.spread)
y = y[0].numpy(); y = y / max(1e-6, np.abs(y).max()) * 0.7
save(a.out, y); print("写好了 %s：%.1f 秒，%d 个字" % (a.out, len(y) / SR, len(segs)))
