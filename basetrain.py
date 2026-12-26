"""训练 base：python3 trainer.py <歌手> --method base [--steps 3000] [--resume] [--only 名字] [--mix 0.15]
从底模开始，用这个人的录音接着训（全部参数一起动），写 <歌手目录>/base.safetensors（30 MB，唱的时候不用再带底模）。
--resume：接着这个歌手上一次的模型训（写了新歌、又念了一遍以后用这个；不会忘掉旧歌）。"""
import argparse, glob, json, os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *
from basemodel import *

ap = argparse.ArgumentParser(); ap.add_argument("singer"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=24); ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--device", default="auto", help="auto：有 CUDA 用 CUDA，有 Apple 的 MPS 用 MPS，都没有用 CPU（很慢）"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--out", default="base.safetensors")
ap.add_argument("--only", default="", help="只用名字里有这几个字的录音，逗号隔开"); ap.add_argument("--no-sung", action="store_true", help="不用照旋律唱的录音"); ap.add_argument("--mix", type=float, default=0.15, help="掺多少别人的声音（底模的语料），免得忘掉普通话"); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args(); d = singer_dir(a.singer); dev = a.device if a.device != "auto" else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); L = 200      # 每段 1 秒
ckpt = os.path.join(d, a.out); t0 = time.time()
net, cfg, bdir = load_base()
if a.resume and os.path.exists(ckpt): net, old, _ = load_singer(ckpt); cfg = {k: v for k, v in old.items() if k != "consonants"}; print("接着 %s 训" % ckpt, flush=True)
hp = read_json(os.path.join(d, "stats.json"), {}).get("hp", 70.0); X, bank, secs = [], {}, 0.0

def cut_and_stretch(segs, e, c, f, k):
    """一句录音、快 k 倍 → 训练用的一条（只留字的前后各 0.2 秒）。"""
    n = len(f); p = max(0, int(segs[0]["start"] * FPS) - 40); q = min(n, int(segs[-1]["end"] * FPS) + 40); T = round((q - p) / k); t = np.minimum(p + np.arange(T) * k, n - 1.01); ok = f > 0
    s2 = [dict(s, **{z: (s[z] - p / FPS) / k for z in ("start", "vowel", "end")}) for s in segs]; C, U = features(s2, T, np.interp(t, np.flatnonzero(ok), f[ok]), cfg)
    i = t.astype(int); r = (t - i)[:, None]; at = lambda x: x[i] * (1 - r) + x[i + 1] * r; return C, U, pack(at(e), at(c), f[np.round(t).astype(int)])

for p in sorted(glob.glob(os.path.join(d, "feats", "*.npz"))):
    z = np.load(p, allow_pickle=False); name = os.path.basename(p)[:-4]
    if int(z["doubt"]) or (a.no_sung and int(z["sung"])) or (a.only and not any(o in name for o in a.only.split(","))): continue
    f = z["f0"]; f = f[f > 0]; segs = json.loads(str(z["segs"]))
    if len(f) < 40 or not segs: continue
    y = level(load_take(os.path.join(d, "takes", str(z["wav"])), cut=hp)); md = float(np.median(f)); e, c, f0 = analyse(y, max(65, md * 0.6), min(600, md * 1.7))
    if (f0 > 0).sum() < 40: continue
    e, c = clean_voiced(e, c, f0); cut_consonants(y, segs, bank); secs += sum(s["end"] - s["start"] for s in segs)
    for k in ((1.0,) if int(z["sung"]) else (1.0, 1.5, 2.2, 3.2)): X.append((*cut_and_stretch(segs, e, c, f0, k), 0))      # 念得慢，歌里快：另外加快几份
if not X: sys.exit("没有能用的录音")
miss = [k for k in UNVOICED if k not in bank]
print("录音 %.0f 秒，准备用了 %.0f 秒；%s" % (secs, time.time() - t0, "没录到的声母：" + " ".join(miss) + "（这些由模型自己发）" if miss else "清声母都录到了"), flush=True)

class Pool:
    """所有句子接成一条长的，抽片段快。"""
    def __init__(self, c, n, y, k, lens): self.c, self.n, self.y, self.k = [torch.as_tensor(v).to(dev) for v in (c, n, y, k)]; self.o = np.cumsum(np.r_[0, lens]); self.len = np.asarray(lens); self.p = np.cumsum(self.len / self.len.sum())
    def take(self, B):
        j = np.searchsorted(self.p, rng.random(B)).clip(0, len(self.len) - 1); s = self.o[j] + (rng.random(B) * np.maximum(1, self.len[j] - L + 1)).astype(int); m = np.minimum(L, self.o[j + 1] - s)
        r = torch.arange(L, device=dev)[None]; m = torch.as_tensor(m, device=dev)[:, None]; i = torch.as_tensor(s, device=dev)[:, None] + torch.minimum(r, m - 1); return self.c[i].long(), self.n[i].float(), self.y[i].float(), (r < m)[..., None].float(), self.k[torch.as_tensor(j, device=dev)]
mine = Pool(*(np.concatenate([x[i] for x in X]) for i in range(3)), np.zeros(len(X), np.int64), [len(x[0]) for x in X]); crowd = None
if a.mix > 0:
    from safetensors.numpy import load_file; r = load_file(os.path.join(bdir, "replay.safetensors")); crowd = Pool(r["cat"], r["num"], r["out"], r["speaker"], r["length"])

class Critic(nn.Module):
    """看一小块谱像不像真的：光比平均差，网络会把细节抹平，声音发闷。"""
    def __init__(self):
        super().__init__(); C = lambda i, o, st: nn.Sequential(nn.utils.spectral_norm(nn.Conv2d(i, o, (5, 5), st, 2)), nn.LeakyReLU(0.2)); self.l = nn.ModuleList([C(1, 32, (2, 1)), C(32, 64, (2, 2)), C(64, 96, (2, 2)), C(96, 96, (1, 1))]); self.o = nn.Conv2d(96, 1, 3, 1, 1)
    def forward(self, x):
        h = []
        for l in self.l: x = l(x); h.append(x)
        return self.o(x), h
def distance(p, y, m):
    loud = (1 + y[..., :NB].mean(-1, keepdim=True).clamp(-1, 1.5)).clamp(0.3) * m
    return ((p[..., :NB] - y[..., :NB]).abs() * loud).mean() + 0.5 * ((p[..., NB:NB + 4] - y[..., NB:NB + 4]).abs() * m).mean() + 0.1 * (F.binary_cross_entropy_with_logits(p[..., -1:], y[..., -1:], reduction="none") * m).mean() + 0.3 * ((p.diff(dim=1) - y.diff(dim=1))[..., :NB].abs() * m[:, 1:]).mean()

net = net.to(dev).train(); D = Critic().to(dev); od = torch.optim.AdamW(D.parameters(), 2e-4, betas=(0.5, 0.9)); opt = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.8, 0.98), weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05); avg = {k: v.clone() for k, v in net.state_dict().items()}; warm = a.steps // 3; t0 = time.time()
print("在 %s 上训 %d 步" % (dev, a.steps), flush=True)
for step in range(1, a.steps + 1):
    c, n, y, m, k = (crowd if crowd is not None and rng.random() < a.mix else mine).take(a.batch); n = n.clone(); B = len(n); R = lambda: torch.rand(B, 1, device=dev)
    n[..., 3] += torch.randn(B, 1, device=dev) * 0.03 + torch.where(R() < 0.5, R() * 1.2 - 0.35, torch.zeros(B, 1, device=dev))      # 一半的片段把音高随便移一移：没念过那么高的，唱到那儿也不慌
    p = net(c, n, k); loss = distance(p, y, m)
    if step > warm:
        im = lambda q: (q[..., :NB] * m).transpose(1, 2)[:, None]; D.requires_grad_(True); r_, _ = D(im(y)); g_, _ = D(im(p.detach())); ld = ((r_ - 1) ** 2).mean() + (g_ ** 2).mean(); od.zero_grad(); ld.backward(); od.step(); D.requires_grad_(False)
        g_, hg = D(im(p)); _, hr = D(im(y)); loss = loss + 0.04 * min(1, (step - warm) / 500) * ((g_ - 1) ** 2).mean() + 0.15 * sum((u - v.detach()).abs().mean() for u, v in zip(hg, hr)) / 4
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad():
        for q, v in net.state_dict().items(): avg[q].lerp_(v, 0.01 if step <= 3000 else 0.001)
    if step % 250 == 0 or step == a.steps: s = time.time() - t0; print("第 %d / %d 步  误差 %.3f  已用 %.0f 秒，还要约 %.0f 秒" % (step, a.steps, loss.item(), s, s / step * (a.steps - step)), flush=True)
save_singer(ckpt, avg, dict(cfg, method="base", base="%s@%s" % (REPO, TAG), seconds=round(secs), steps=a.steps, lead=read_json(os.path.join(d, "stats.json"), {}).get("lead", {})), bank)
print("写好了 %s（%.0f MB）。唱：python3 sing.py %s 工程.muser.json --method base -o out.wav" % (ckpt, os.path.getsize(ckpt) / 1e6, a.singer))
