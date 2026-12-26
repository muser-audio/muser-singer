"""唱（base 方法）：python3 sing.py <歌手> <工程.muser.json> --method base -o out.wav [--track 歌声] [--from 秒] [--to 秒] [--transpose 半音]
歌词、每个字多长、多高照谱子；音色是这个人的；滑音、颤音、轻重是几条固定的规则（不看任何人的演唱）。不需要显卡。"""
import argparse, os, numpy as np, torch
from common import *
from score import sung_notes
from basemodel import *

BEAT = 0.79      # 念的时候一拍多长（76 拍，一拍一字）

def segments(notes, lead, base):
    """谱上的音 → 每个字从哪儿到哪儿。元音落在音头上，声母往前伸；不能挤掉前一个字一半以上。"""
    S = []
    for n in notes: ini, fin = split(n["lyric"]); v = n["start"] - base; S.append(dict(syl=n["lyric"], ini=ini, fin=fin, vowel=v, start=v - lead.get(ini, 0.05), end=v + n["length"], pitches=n["pitches"]))
    for p, s in zip(S, S[1:]):
        s["start"] = max(s["start"], p["vowel"] + 0.5 * (min(p["end"], s["vowel"]) - p["vowel"]))
        if s["start"] < p["end"] + 0.08: p["end"] = s["start"]
    return S

def pitch_line(S, T, shift, seed=7):
    """音高：每个音平在谱上，换音的地方 60 毫秒滑过去，带一点很小的不稳。"""
    m = np.full(T, np.nan)
    for s in S:
        for j, (t, p) in enumerate(s["pitches"]):
            a = int((s["vowel"] + t) * FPS) if j else int(s["start"] * FPS); b = int((s["vowel"] + (s["pitches"][j + 1][0] if j + 1 < len(s["pitches"]) else s["end"] - s["vowel"])) * FPS); m[max(0, a):min(T, b)] = p + shift
    ok = ~np.isnan(m); m = np.interp(np.arange(T), np.flatnonzero(ok), m[ok]); k = np.hanning(int(0.06 * FPS) | 1); k /= k.sum(); m = np.convolve(np.pad(m, len(k) // 2, mode="edge"), k, "valid"); rng = np.random.default_rng(seed)
    def band(taps): x = np.convolve(rng.standard_normal(T + taps), np.hanning(taps) / np.hanning(taps).sum(), "same")[:T]; return x / x.std()
    q = band(7); return midi_hz(m + (7.0 * band(61) + 4.9 * (q - np.convolve(q, np.ones(21) / 21, "same")) / 0.9) / 100)

def phrases(S, gap=0.12):
    P = [[S[0]]]
    for a, b in zip(S, S[1:]):
        if b["start"] - a["end"] > gap: P.append([])
        P[-1].append(b)
    return P

def run(net, cfg, segs, n, f0):
    c, u = features(segs, n, f0, cfg)
    with torch.no_grad(): return net(torch.from_numpy(c)[None], torch.from_numpy(u)[None])[0].numpy()

def as_chanted(net, cfg, ts, lead):
    """同一句，让它照念的节奏发音，再把每个字拉到谱上的位置（字头字尾 60 毫秒不拉）。返回 (起帧, 止帧, 参数)。"""
    C = []
    for i, t in enumerate(ts): v = 0.5 + i * BEAT; C.append(dict(t, vowel=v, start=v - lead.get(t["ini"], 0.05), end=v + BEAT))
    for a, b in zip(C, C[1:]): a["end"] = b["start"]
    C[-1]["end"] = C[-1]["vowel"] + 0.72; n = int((C[-1]["end"] + 0.4) * FPS); o = run(net, cfg, C, n, np.full(n, 261.6)); src, dst = [], []
    def pin(x, y):
        if not src or (x > src[-1] + 0.001 and y > dst[-1] + 0.001): src.append(x); dst.append(y)
    pin(C[0]["start"] - 0.06, ts[0]["start"] - 0.06)
    for s, t in zip(C, ts):
        x, y = s["end"] - s["vowel"], t["end"] - t["vowel"]; h = min(0.06, 0.25 * x, 0.25 * y); pin(s["start"], t["start"]); pin(s["vowel"], t["vowel"]); pin(s["vowel"] + h, t["vowel"] + h); pin(s["end"] - h, t["end"] - h); pin(s["end"], t["end"])
    pin(C[-1]["end"] + 0.05, ts[-1]["end"] + 0.05); a, b = max(0, round(dst[0] * FPS)), round(dst[-1] * FPS); u = np.clip(np.interp(np.arange(a, b) / FPS, dst, src) * FPS, 0, n - 1.01); j = u.astype(int); r = (u - j)[:, None]
    return a, b, o[j] * (1 - r) + o[j + 1] * r

def predict(net, cfg, S, T, f0, lead, chanted=0.2):
    """整首歌每一帧的参数。八成直接照谱子的节奏出，两成是"先念后拉"——念的节奏它最熟，字更稳。"""
    out = []
    for slow in (False, True):
        X = np.zeros((T, OUT)); X[:, :NB] = -1.5; X[:, NB:NB + 4] = -0.05; G = np.zeros(T)
        for ts in phrases(S):
            if slow: a, b, o = as_chanted(net, cfg, ts, lead); b = min(b, T); o = o[:b - a]
            else: a = max(0, round(ts[0]["start"] * FPS) - 40); b = min(T, round(ts[-1]["end"] * FPS) + 40); z = a / FPS; o = run(net, cfg, [dict(s, start=s["start"] - z, vowel=s["vowel"] - z, end=s["end"] - z) for s in ts], b - a, f0[a:b])
            g = np.interp(np.arange(a, b) / FPS, [ts[0]["start"] - 0.06, ts[0]["start"] - 0.01, ts[-1]["end"] - 0.03, ts[-1]["end"] + 0.05], [0, 1, 1, 0]); w = g >= G[a:b]; X[a:b][w] = o[w]; G[a:b] = np.maximum(G[a:b], g)
        out.append((X, G))
    (x1, g1), (x2, g2) = out; e1, c1, _ = unpack(x1); e2, c2, v = unpack(x2); k = 1 - chanted
    for s in S: v[round(s["vowel"] * FPS) + 3:round(s["end"] * FPS) - 2] = True
    return e1 * k + e2 * chanted, c1 * k + c2 * chanted, v, np.maximum(g1, g2)

def phrasing(S, f0, e, seed=3):
    """唱腔：字头从低一点滑上来；长音后半轻轻颤；一口气慢慢弱下去，句尾收住。"""
    f0, e = f0.copy(), e.copy(); rng = np.random.default_rng(seed)
    for i, s in enumerate(S):
        a, b = round(s["vowel"] * FPS), min(len(f0), round(s["end"] * FPS)); n = b - a; t = np.arange(n) / FPS; d = n / FPS; last = i + 1 == len(S) or S[i + 1]["start"] - s["end"] > 0.08
        if n < 16: continue
        c = -35 * np.exp(-t / 0.035); hz = rng.uniform(5.2, 5.9)
        if d > 0.45: c += np.clip((t - 0.25) / 0.3, 0, 1) * 18 * np.sin(2 * np.pi * hz * t + rng.uniform(0, 6))
        c += gaussian_filter1d(rng.normal(0, 1, n), 12) * 20
        if not last: c *= np.minimum(1, np.arange(n)[::-1] / 10)
        f0[a:b] *= 2 ** (c / 1200); x = t / d; want = -(4.5 * x if d > 0.3 else 2 * x) - (5 * np.clip((x - 0.85) / 0.15, 0, 1) if last else 0); now = gaussian_filter1d(e[a:b, 4:90].mean(1) * 8.686, 3); g = np.clip(want - (now - now.max()), -12, 6); g[:6] *= np.linspace(0, 1, 6); e[a:b] += g[:, None] / 8.686
    return f0, e

def sing(singer_file, notes, transpose=0, seed=3, consonants=True):
    """→ (波形 32 kHz，第一个采样在歌里的第几秒)。"""
    net, cfg, bank = load_singer(singer_file); lead = cfg["lead"]; base = notes[0]["start"] - 0.5; S = segments(notes, lead, base); T = int((S[-1]["end"] + 0.6) * FPS); f0 = pitch_line(S, T, transpose)
    e, c, v, g = predict(net, cfg, S, T, f0, lead); f0, e = phrasing(S, f0, e, seed); c = np.where(c < 0, np.minimum(c + 3 * np.array([0.4, 0.8, 1, 1]), -0.5), c)      # 气声补一点：平均出来的偏干净
    y = synth(e + np.log(g + 1e-4)[:, None], c, v, f0); return (paste_consonants(y, S, bank) if consonants else y), base

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("singer"); ap.add_argument("project"); ap.add_argument("-o", "--out", default="sing.wav"); ap.add_argument("--track"); ap.add_argument("--model", default="base.safetensors")
    ap.add_argument("--from", dest="t0", type=float, default=0.0); ap.add_argument("--to", dest="t1", type=float, default=1e9); ap.add_argument("--transpose", type=int, default=0, help="整体移几个半音（-12 = 低八度）"); ap.add_argument("--seed", type=int, default=3, help="换一个数，滑音颤音的细节不一样（叠唱用）")
    ap.add_argument("--no-consonants", dest="cons", action="store_false", help="对比用：清声母也由模型发"); a = ap.parse_args(); path = a.model if os.sep in a.model else os.path.join(singer_dir(a.singer), a.model)
    if not os.path.exists(path): raise SystemExit("还没训：python3 trainer.py %s --method base" % a.singer)
    notes = [n for n in sung_notes(a.project, a.track)[0] if a.t0 <= n["start"] < a.t1]; y, base = sing(path, notes, a.transpose, a.seed, a.cons); save(a.out, y / max(1e-6, np.abs(y).max()) * 0.7); print("写好了 %s：%.1f 秒，%d 个字（从歌的 %.2f 秒开始）" % (a.out, len(y) / SR, len(notes), base))
