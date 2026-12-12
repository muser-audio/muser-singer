"""训练：python3 train.py <歌手名> [--steps 4000]。读 feats/ 和 takes/，写 <歌手目录>/model.pt。"""
import argparse, os, glob, time, json, numpy as np, torch
from common import *
from model import *

ap = argparse.ArgumentParser(); ap.add_argument("singer"); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--seconds", type=float, default=1.6); ap.add_argument("--device", default="auto", help="auto：有 Apple 的 MPS 用 MPS，有 CUDA 用 CUDA，都没有用 CPU"); ap.add_argument("--resume", action="store_true")
ap.add_argument("--holdout", default="", help="不拿来训练的录音（名字开头，比如 60_ 是 C4 那一遍）：留着检验")
ap.add_argument("--pitch-input", action="store_true")
ap.add_argument("--keep-consonant", action="store_true", help="加快的时候声母少压（只压到 √倍），主要压元音；唱的时候 sing.py 要配 --lead-scale")
ap.add_argument("--snapshots", default="", help="这些步数上另存一份（model.step500.pt …），用来听训练到一半是什么样：500,1000,2000")
ap.add_argument("--focus", default="", help="名字里带这个字的录音多练：tiwochang:0.6 = 六成的时间练它（新加一首歌、接着旧模型练的时候用）")
ap.add_argument("--no-sung", action="store_true", help="不用照旋律唱的录音（只用平着念的）")
ap.add_argument("--only", default="", help="只拿名字里带这个字的录音来训练（做试验用）")
ap.add_argument("--gan", type=float, default=0.0, help="第四条路：发声公式后面接一个小的修饰网络，加鉴别器一起练（数字是对抗损失的权重，1 上下；0 = 不用）。建议接着一个练好的模型（--resume）")
ap.add_argument("--crop", type=float, default=0.5, help="--gan：鉴别器每次看多长的一段（秒）")
ap.add_argument("--width", type=int, default=160, help="网络的宽度（160 ≈ 107 万参数；录音多了以后要宽一点）")
ap.add_argument("--denoise", type=float, default=-12.0, help="训练前的降噪最多压多少 dB（0 = 不降噪）")
ap.add_argument("--preemph", type=float, default=0.0, help="比谱的时候把高处抬起来再比一遍（0.95 上下）：不这样高处总是少一两 dB"); ap.add_argument("--out", default="model.pt")
ap.add_argument("--fast", default="1.5,2.2", help="把录音加快这么多倍也拿来训练（音高不变），让它见过短的字；空着就不加")
a = ap.parse_args(); d = singer_dir(a.singer); dev = torch.device(("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
import model, subprocess, tempfile
from align import frames
model.PITCH_INPUT = a.pitch_input
items, finals = [], []
for f in sorted(glob.glob(os.path.join(d, "feats", "*.npz"))):
    if a.holdout and any(os.path.basename(f).startswith(h) or os.path.basename(f).endswith(h + ".npz") for h in a.holdout.split(",")): continue
    if a.only and a.only not in os.path.basename(f): continue
    z = np.load(f, allow_pickle=False)
    if "doubt" in z and int(z["doubt"]): continue
    if a.no_sung and "sung" in z and int(z["sung"]): continue
    segs = json.loads(str(z["segs"])); finals += [s["fin"] for s in segs]
    items.append((z, segs))
ckpt = os.path.join(d, a.out); old = torch.load(ckpt, map_location="cpu") if a.resume and os.path.exists(ckpt) else None
vocab = Vocab(finals, keep=old["finals"] if old else None); data = []; n_sung = 0
def faster(y, k):
    """加快 k 倍、音高不变（ffmpeg 的 atempo）。"""
    with tempfile.TemporaryDirectory() as t:
        save(t + "/a.wav", y); subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", t + "/a.wav", "-filter:a", "atempo=%g" % k, "-ar", str(SR), t + "/b.wav"], check=True); return load(t + "/b.wav")
class TMap:
    def __init__(self, inp, out): self.inp, self.out = np.array(inp), np.array(out)
    def __call__(self, t): return float(np.interp(t, self.inp, self.out))
def warp_take(y, segs, k):
    """加快，但每个字里声母只快 √k 倍，元音快 k 倍（音高不变；自己做的叠接，不用 ffmpeg，因为快慢是一段一段变的）。"""
    inp, out = [0.0], [0.0]
    def to(t, rate):
        if t > inp[-1]: out.append(out[-1] + (t - inp[-1]) / rate); inp.append(t)
    for s in segs:
        to(s["start"], k); to(s["vowel"], k ** 0.5); to(s["end"], k)
    to(len(y) / SR, k); tm = TMap(inp, out)
    W, Ho, S = 800, 200, 240; win = np.hanning(W); n_out = int(out[-1] * SR); o = np.zeros(n_out + W); wsum = np.zeros(n_out + W); prev = None
    for j in range(0, n_out - W, Ho):
        c = int(np.interp(j / SR, tm.out, tm.inp) * SR)
        if prev is not None and c - S >= 0 and c + S + W < len(y) and prev + Ho + W < len(y):
            ref = y[prev + Ho:prev + Ho + W]; cand = y[c - S:c + S + W]; cc = np.correlate(cand, ref, "valid"); c = c - S + int(np.argmax(cc))
        c = max(0, min(len(y) - W, c)); o[j:j + W] += y[c:c + W] * win; wsum[j:j + W] += win; prev = c
    return (o / np.maximum(wsum, 1e-3))[:n_out].astype(np.float32), tm
def add(segs, f0, idx, tv, te, du, y, sung=0):
    T = min(len(f0), len(y) // HOP); cat, num, f = features(segs, idx[:T], tv[:T], te[:T], du[:T], f0[:T], vocab, sung)
    # 唱着的那一段，前后各留 0.5 秒没声音的（要学会不唱的时候不出声）
    on = np.where(idx[:T] >= 0)[0]
    if len(on) == 0: return
    a0, b0 = max(0, on[0] - 100), min(T, on[-1] + 100)
    data.append((cat[a0:b0], num[a0:b0], f[a0:b0], y[a0 * HOP:b0 * HOP].astype(np.float32))); names.append(cur)
names = []; cur = ""
for z, segs in items:
    cur = str(z["wav"])
    y = load_take(os.path.join(d, "takes", str(z["wav"])), cut=read_json(os.path.join(d, "stats.json"), {}).get("hp", 70.0), floor_db=a.denoise)
    # 每一句各自调到一样响：高的那一遍念得比低的响 5 dB，那是念的人的事，不该让模型去猜
    e = np.sqrt(np.convolve(y ** 2, np.ones(1600) / 1600, "same")); y = y * (0.1 / max(1e-5, np.percentile(e, 90)))
    sung = int(z["sung"]) if "sung" in z else 0; n_sung += sung
    add(segs, z["f0"], z["idx"], z["tv"], z["te"], z["du"], y, sung)
    if sung: continue                     # 照旋律唱的本来就有快有慢，不用再加快
    for k in [float(x) for x in a.fast.split(",") if x]:
        if a.keep_consonant:
            y2, tmap = warp_take(y, segs, k); s2 = [dict(s, start=tmap(s["start"]), vowel=tmap(s["vowel"]), end=tmap(s["end"])) for s in segs]
            T2 = len(y2) // HOP; src = np.interp(np.arange(T2) * HOP / SR, tmap.out, tmap.inp) * SR / HOP
            f2 = np.interp(src, np.arange(len(z["f0"])), z["f0"]); f2[np.interp(src, np.arange(len(z["f0"])), (z["f0"] > 0).astype(float)) < 0.99] = 0
            add(s2, f2, *frames(s2, T2), y2); continue
        y2 = faster(y, k); s2 = [dict(s, start=s["start"] / k, vowel=s["vowel"] / k, end=s["end"] / k) for s in segs]
        T2 = len(y2) // HOP; f2 = np.interp(np.arange(T2) * k, np.arange(len(z["f0"])), z["f0"]); f2[np.interp(np.arange(T2) * k, np.arange(len(z["f0"])), (z["f0"] > 0).astype(float)) < 0.99] = 0
        add(s2, f2, *frames(s2, T2), y2)
tot = sum(len(x[0]) for x in data) * HOP / SR
print("%d 句（照旋律唱的 %d 句），%.1f 分钟；韵母 %d 种" % (len(data), n_sung, tot / 60, len(vocab.finals) - 1))
n0 = len(items)
_f = np.concatenate([z["f0"] for z, _ in items]); _f = _f[_f > 0]; prange = [float(np.percentile(_f, 2)), float(np.percentile(_f, 98))]
# 响度对齐：录音整体乘到一个固定的大小（各句之间的相对大小不动）
peak = np.percentile(np.abs(np.concatenate([x[3] for x in data])), 99.9); scale = 0.5 / peak
net = Singer(len(vocab.finals), width=a.width).to(dev); opt = torch.optim.Adam(net.parameters(), 2e-3)
if old:
    sd = net.state_dict(); n_old = old["net"]["e_fin.weight"].shape[0]
    for k, v in old["net"].items():
        if k == "e_fin.weight": sd[k][:n_old] = v          # 新加的韵母留着随机的开头
        elif sd[k].shape == v.shape: sd[k] = v
    net.load_state_dict(sd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=max(0.05, 2.5 / a.steps))
Tw = int(a.seconds * SR / HOP); rng = np.random.default_rng(0); weights = np.array([len(x[0]) for x in data], float); weights /= weights.sum()
if a.focus:
    pat, share = a.focus.split(":"); hit = np.array([pat in nm for nm in names]); share = float(share)
    if hit.any() and not hit.all(): weights[hit] *= share / weights[hit].sum(); weights[~hit] *= (1 - share) / weights[~hit].sum()
    print("多练 %s：%d 段，占 %.0f%% 的时间" % (pat, hit.sum(), 100 * weights[hit].sum()))
print("参数 %d 个" % sum(p.numel() for p in net.parameters()))
ref = D = None
if a.gan > 0:
    from disc import Refiner, Discriminators, d_loss, g_loss
    ref = Refiner().to(dev); D = Discriminators().to(dev)
    if old and "refiner" in old: ref.load_state_dict(old["refiner"])
    opt = torch.optim.Adam(list(net.parameters()) + list(ref.parameters()), 3e-4, betas=(0.8, 0.99)); optd = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.8, 0.99))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.9998); nc = int(a.crop * SR)
    print("修饰网络 %d 个参数，鉴别器 %d 个" % (sum(p.numel() for p in ref.parameters()), sum(p.numel() for p in D.parameters())))
t0 = time.time(); run = 0.0
for step in range(1, a.steps + 1):
    C = np.zeros((a.batch, Tw, 4), np.int64); Nn = np.zeros((a.batch, Tw, 6), np.float32); Fz = np.full((a.batch, Tw), 200.0, np.float32); Y = np.zeros((a.batch, Tw * HOP), np.float32)
    for b in range(a.batch):
        cat, num, f0, y = data[rng.choice(len(data), p=weights)]; T = len(cat)
        if T > Tw: s = rng.integers(0, T - Tw); sl = slice(s, s + Tw); C[b], Nn[b], Fz[b], Y[b] = cat[sl], num[sl], f0[sl], y[s * HOP:(s + Tw) * HOP]
        else:
            s = rng.integers(0, Tw - T + 1); C[b, s:s + T], Nn[b, s:s + T], Fz[b, s:s + T] = cat, num, f0; Y[b, s * HOP:s * HOP + len(y)] = y[:T * HOP]
            Fz[b, :s] = f0[0]; Fz[b, s + T:] = f0[-1]; Nn[b, :s, 3] = num[0, 3]; Nn[b, s + T:, 3] = num[-1, 3]; Nn[b, :, 5] = num[0, 5]
    # 音高整体挪一点（±1.5 个半音以内，波形不动是不行的——所以这里不挪波形，只让网络别太依赖音高这个输入：给它加一点点噪声）
    C, Nn, Fz, Y = [torch.from_numpy(v).to(dev) for v in (C, Nn, Fz, Y * scale)]
    env, noise = net(C, Nn); out, harm, nz = synth(env, noise, Fz, Tw * HOP)
    if ref is not None:
        out = ref(harm, nz); s0 = int(rng.integers(0, Tw * HOP - nc)); xr, xf = Y[:, s0:s0 + nc], out[:, s0:s0 + nc]
        ld = d_loss(D, xr, xf); optd.zero_grad(); ld.backward(); torch.nn.utils.clip_grad_norm_(D.parameters(), 10.0); optd.step()
        adv, fm = g_loss(D, xr, xf)
    loss = mrstft(out, Y)
    if ref is not None:
        spec = loss; loss = spec + a.gan * (adv / 8 + 2 * fm / 8); gan_log = (ld.item() / 8, adv.item() / 8, fm.item() / 8, spec.item())
    if a.preemph > 0: loss = 0.5 * loss + 0.5 * mrstft(out[:, 1:] - a.preemph * out[:, :-1], Y[:, 1:] - a.preemph * Y[:, :-1])
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sched.step()
    run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
    if step % 100 == 0 or step == a.steps:
        print("第 %d 步  损失 %.3f  已用 %.0f 秒" % (step, run, time.time() - t0) + ("  [鉴别器 %.3f  骗过 %.3f  特征 %.3f  谱 %.3f]" % gan_log if ref is not None else ""), flush=True)
    if str(step) in a.snapshots.split(","):
        torch.save(dict(net=net.state_dict(), finals=vocab.finals[1:], scale=float(scale), steps=step, minutes=tot / 60, pitch_input=a.pitch_input, pitch_range=prange, sung=n_sung), ckpt.replace(".pt", ".step%d.pt" % step))
    if step % 500 == 0 or step == a.steps:
        torch.save(dict(net=net.state_dict(), finals=vocab.finals[1:], scale=float(scale), steps=step, minutes=tot / 60, pitch_input=a.pitch_input, pitch_range=prange, sung=n_sung, **({"refiner": ref.state_dict()} if ref is not None else {})), ckpt)
print("写好了", ckpt, "%.1f MB" % (os.path.getsize(ckpt) / 1e6))
