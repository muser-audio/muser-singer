"""训练出 mel 的模型：python3 meltrain.py <歌手> [--steps 8000] [--resume] [--focus 名字:0.6] [--only 名字] [--no-sung]
读 feats/ 和 takes/，写 <歌手目录>/mel.pt。只比 mel（不用合成声音），所以一步比原来的快得多。"""
import argparse, os, glob, time, json, subprocess, tempfile, math, numpy as np, torch
from scipy.signal import resample_poly
from common import *
import model
from melmodel import *

ap = argparse.ArgumentParser(); ap.add_argument("singer"); ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--seconds", type=float, default=2.4)
ap.add_argument("--device", default="auto", help="auto：有 Apple 的 MPS 用 MPS，有 CUDA 用 CUDA，都没有用 CPU"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--out", default="mel.pt"); ap.add_argument("--width", type=int, default=256)
ap.add_argument("--fast", default="1.5,2.2"); ap.add_argument("--only", default=""); ap.add_argument("--holdout", default=""); ap.add_argument("--focus", default=""); ap.add_argument("--no-sung", action="store_true", help="不用照旋律唱的录音（只用平着念的）")
ap.add_argument("--snapshots", default="")
ap.add_argument("--shifts", default="", help="把每句录音升降这么多个半音也拿来训练（重采样：音高和快慢一起变），比如 -2,-1,1,2。默认不做：试过，数据多了三倍、同样的步数学不透，反而更沙；没录过的音高现在靠唱的时候 snap 解决")
ap.add_argument("--top-shifts", default="", help="最高的那个音高的录音另外再升这么多（歌里比录音高的音）")
a = ap.parse_args(); d = singer_dir(a.singer); dev = torch.device(("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device); model.PITCH_INPUT = True
hp = read_json(os.path.join(d, "stats.json"), {}).get("hp", 70.0); cache = os.path.join(d, "melcache"); os.makedirs(cache, exist_ok=True)
def take44(name):
    """读一句录音（44.1 kHz，滤掉低频、做过降噪），调到一样响。"""
    y = load_take(os.path.join(d, "takes", name), sr=MSR, cut=hp); e = np.sqrt(np.convolve(y ** 2, np.ones(2205) / 2205, "same")); return y * (0.1 / max(1e-5, np.percentile(e, 90)))
def faster(y, k):
    with tempfile.TemporaryDirectory() as t:
        from scipy.io import wavfile
        wavfile.write(t + "/a.wav", MSR, (np.clip(y, -1, 1) * 32767).astype(np.int16)); subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", t + "/a.wav", "-filter:a", "atempo=%g" % k, t + "/b.wav"], check=True); r, x = wavfile.read(t + "/b.wav"); return x.astype(np.float64) / 32768
items, finals = [], []
for f in sorted(glob.glob(os.path.join(d, "feats", "*.npz"))):
    b = os.path.basename(f)
    if a.only and a.only not in b: continue
    if a.holdout and any(b.startswith(h) or b.endswith(h + ".npz") for h in a.holdout.split(",")): continue
    z = np.load(f, allow_pickle=False)
    if int(z["doubt"]) or (a.no_sung and int(z["sung"])): continue
    segs = json.loads(str(z["segs"])); finals += [s["fin"] for s in segs]; items.append((b, z, segs))
ckpt = os.path.join(d, a.out); old = torch.load(ckpt, map_location="cpu") if a.resume and os.path.exists(ckpt) else None
vocab = Vocab(finals, keep=old["finals"] if old else None); data, names = [], []
def add(name, segs, f0_5ms, y, sung):
    mel = mel_of_wave(y); n = len(mel); f0 = f0_to_frames(f0_5ms, n); idx, tv, te, du = mel_frames(segs, n); cat, num, f = features(segs, idx, tv, te, du, f0.astype(np.float64), vocab, sung)
    on = np.where(idx >= 0)[0]
    if len(on) == 0: return
    a0, b0 = max(0, on[0] - 43), min(n, on[-1] + 43); data.append((cat[a0:b0], num[a0:b0], np.maximum(mel[a0:b0], MEL_FLOOR).astype(np.float32))); names.append(name)
from fractions import Fraction
max_pitch = max(float(np.median(z["f0"][z["f0"] > 0])) for _, z, _ in items if not int(z["sung"]))
t0 = time.time()
for b, z, segs in items:
    sung = int(z["sung"]); key = os.path.join(cache, b[:-4])
    for k in [1.0] + ([] if sung else [float(x) for x in a.fast.split(",") if x]):
        cf = "%s_%g.npy" % (key, k)
        if os.path.exists(cf): y = np.load(cf)
        else:
            y = take44(str(z["wav"])); y = y if k == 1.0 else faster(y, k); np.save(cf, y.astype(np.float32))
        s2 = [dict(s, start=s["start"] / k, vowel=s["vowel"] / k, end=s["end"] / k) for s in segs]
        n5 = int(len(z["f0"]) / k); f2 = np.interp(np.arange(n5) * k, np.arange(len(z["f0"])), z["f0"]); f2[np.interp(np.arange(n5) * k, np.arange(len(z["f0"])), (z["f0"] > 0).astype(float)) < 0.99] = 0
        add(b, s2, f2 if k != 1.0 else z["f0"], y, sung)
    if sung: continue
    med = float(np.median(z["f0"][z["f0"] > 0])); top = med > 0.94 * max_pitch
    y0 = np.load("%s_%g.npy" % (key, 1.0)).astype(np.float64)
    for st in [float(x) for x in a.shifts.split(",") if x] + ([float(x) for x in a.top_shifts.split(",") if x] if top else []):
        r = 2 ** (st / 12); fr = Fraction(r).limit_denominator(60); y = resample_poly(y0, fr.denominator, fr.numerator); r = fr.numerator / fr.denominator      # 重采样：短了 r 倍、高了 r 倍
        s2 = [dict(s, start=s["start"] / r, vowel=s["vowel"] / r, end=s["end"] / r) for s in segs]
        n5 = int(len(z["f0"]) / r); f2 = np.interp(np.arange(n5) * r, np.arange(len(z["f0"])), z["f0"]) * r; f2[np.interp(np.arange(n5) * r, np.arange(len(z["f0"])), (z["f0"] > 0).astype(float)) < 0.99] = 0
        add(b, s2, f2, y, sung)
tot = sum(len(x[0]) for x in data) / FPS
print("%d 段，%.1f 分钟；韵母 %d 种；准备数据用了 %.0f 秒" % (len(data), tot / 60, len(vocab.finals) - 1, time.time() - t0), flush=True)
_f = np.concatenate([z["f0"] for _, z, _ in items]); _f = _f[_f > 0]; prange = [float(np.percentile(_f, 2)) * 2 ** (min([0.0] + [float(x) for x in a.shifts.split(",") if x]) / 12), float(np.percentile(_f, 98)) * 2 ** (max([0.0] + [float(x) for x in (a.shifts + "," + a.top_shifts).split(",") if x]) / 12)]
for i, (cat, num, mel) in enumerate(data):      # 音高的输入只在录过的范围里
    pass
model.PITCH_RANGE = None
net = MelSinger(len(vocab.finals), width=a.width).to(dev)
if old:
    sd = net.state_dict(); n_old = old["net"]["e_fin.weight"].shape[0]
    for k, v in old["net"].items():
        if k == "e_fin.weight": sd[k][:n_old] = v
        elif sd[k].shape == v.shape: sd[k] = v
    net.load_state_dict(sd)
opt = torch.optim.Adam(net.parameters(), 1e-3); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=max(0.05, 2.5 / a.steps))
Tw = int(a.seconds * FPS); rng = np.random.default_rng(0); w = np.array([len(x[0]) for x in data], float); w /= w.sum()
if a.focus:
    pat, share = a.focus.split(":"); hit = np.array([pat in nm for nm in names]); share = float(share)
    if hit.any() and not hit.all(): w[hit] *= share / w[hit].sum(); w[~hit] *= (1 - share) / w[~hit].sum()
print("参数 %d 个" % sum(p.numel() for p in net.parameters()), flush=True)
def save_ck(path, step): torch.save(dict(net=net.state_dict(), finals=vocab.finals[1:], steps=step, minutes=tot / 60, pitch_range=prange, kind="mel", sung=sum(int(z["sung"]) for _, z, _ in items)), path)
t0 = time.time(); run = 0.0
for step in range(1, a.steps + 1):
    C = np.zeros((a.batch, Tw, 4), np.int64); Nn = np.zeros((a.batch, Tw, 6), np.float32); Y = np.full((a.batch, Tw, NMEL), MEL_FLOOR, np.float32); Mk = np.zeros((a.batch, Tw, 1), np.float32)
    for b in range(a.batch):
        cat, num, mel = data[rng.choice(len(data), p=w)]; T = len(cat)
        if T > Tw: s = rng.integers(0, T - Tw); C[b], Nn[b], Y[b], Mk[b] = cat[s:s + Tw], num[s:s + Tw], mel[s:s + Tw], 1
        else: s = rng.integers(0, Tw - T + 1); C[b, s:s + T], Nn[b, s:s + T], Y[b, s:s + T], Mk[b, s:s + T] = cat, num, mel, 1; Nn[b, :, 5] = num[0, 5]; Nn[b, :s, 3] = num[0, 3]; Nn[b, s + T:, 3] = num[-1, 3]
    Nn[..., 3] = np.clip(Nn[..., 3], math.log2(prange[0] / 220), math.log2(prange[1] / 220))
    C, Nn, Y, Mk = [torch.from_numpy(v).to(dev) for v in (C, Nn, Y, Mk)]
    out = net(C, Nn); loss = ((out - Y).abs() * Mk).sum() / (Mk.sum() * NMEL)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sched.step()
    run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
    if step % 500 == 0 or step == a.steps: print("第 %d 步  mel 的差 %.3f（自然对数；×8.7 = dB）  已用 %.0f 秒" % (step, run, time.time() - t0), flush=True)
    if str(step) in a.snapshots.split(","): save_ck(ckpt.replace(".pt", ".step%d.pt" % step), step)
    if step % 1000 == 0 or step == a.steps: save_ck(ckpt, step)
print("写好了", ckpt, "%.1f MB" % (os.path.getsize(ckpt) / 1e6))
