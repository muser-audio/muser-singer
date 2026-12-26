"""第四种方法 base：底模（很多人的普通话朗读训成）+ 这个人几分钟的录音接着训。这里是网络、声音的分解和合成、下载底模。

声音每 5 毫秒一帧，用 WORLD 分解成 105 个数：谱包络 100 点（梅尔刻度，60 Hz–16 kHz，对数幅度）、气声 4 带、有没有嗓音。
音高不由网络给（来自谱子）。网络的输入和 ddsp 一样（字、位置、音高），多一个"谁在念"。"""
import hashlib, json, os, sys, time, urllib.request
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d, median_filter
from common import SR, HOP, INITIALS, midi_hz
import model as M
from feats import frames
try: import pyworld as pw
except ImportError: sys.exit("base 方法要用 pyworld：pip install pyworld-prebuilt（或 pyworld）")

FPS = SR // HOP; NB = 100; FFT = 2048; OUT = NB + 5
_mel = lambda f: 2595 * np.log10(1 + f / 700)
PTS = 700 * (10 ** (np.linspace(_mel(60), _mel(16000), NB) / 2595) - 1); BIN = np.arange(FFT // 2 + 1) * SR / FFT

# ———————————— 底模从哪儿来 ————————————
REPO, TAG = "muser-audio/muser-singer-base-zh-15m", "v0.1"
FILES = {"config.json": "6eafb0b6808971c2d432772c8ec6ed305e7855acfa1ebabfc39fff6478105725",
         "model.safetensors": "f51b802078fa424e9377a5bb7eed87b8493a2dbd6135c2d598b7a0b6d201550c",
         "replay.safetensors": "844cd56c54c65df8d4ed703f537abfe2d05823b0bf5798dd631582fec45fcce4"}      # 文件 → sha256，下载后核对
SOURCES = [("https://huggingface.co/muser-audio/muser-singer-base-zh-15m/resolve/%s/%s", True), ("https://modelscope.cn/models/cloudbeer/muser-singer-base-zh-15m/resolve/%s/%s", False),
           ("https://modelscope.cn/models/cloudbeer/muser-singer-base-zh-15m/resolve/%s/%s", True)]      # (地址, 走不走系统的代理)。两边内容一样；ModelScope 在国内，直连比走代理快
SLOW = 150e3      # 每秒不到这么多字节（量 10 秒）就换下一家

def fetch(url, proxy, path, want, may_switch):
    """下载一个文件（断了接着下），核对 sha256。连不上、太慢（还有别家可换的时候）、对不上都算失败。"""
    part = path + ".part"; op = urllib.request.build_opener(*([] if proxy else [urllib.request.ProxyHandler({})])); total = None; t0 = time.time(); start = done = os.path.getsize(part) if os.path.exists(part) else 0; shown = 0
    for again in range(30):
        q = urllib.request.Request(url, headers={"User-Agent": "muser-singer", **({"Range": "bytes=%d-" % done} if done else {})})
        try:
            with op.open(q, timeout=20) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                if r.status != 206: start = done = 0
                total = done + int(r.headers.get("Content-Length") or 0)
                while True:
                    b = r.read(1 << 16)
                    if not b: break
                    f.write(b); done += len(b); t = time.time() - t0
                    if may_switch and t > 10 and (done - start) / t < SLOW: raise ValueError("太慢（每秒 %.0f KB）" % ((done - start) / t / 1000))
                    if total > 1e6 and t - shown > 5: shown = t; print("  %.0f / %.0f MB" % (done / 1e6, total / 1e6), flush=True)
        except OSError as e:
            if getattr(e, "code", 0) == 416: total = done      # 已经下完了
            elif not done or hasattr(e, "code"): raise
        if total and done >= total: break
    h = hashlib.sha256(open(part, "rb").read()).hexdigest()
    if want and h != want: os.remove(part); raise ValueError("文件对不上（sha256），没有用它")
    os.replace(part, path)

def base_dir():
    """底模在本机的目录。MUSER_SINGER_BASE 可以指到自己的底模；没有就放 ~/Music/singer-base/<名字>-<版本>/，缺的文件现下：先 Hugging Face，连不上或太慢换 ModelScope。"""
    if os.environ.get("MUSER_SINGER_BASE"): return os.path.expanduser(os.environ["MUSER_SINGER_BASE"])
    d = os.path.expanduser("~/Music/singer-base/%s-%s" % (REPO.split("/")[1], TAG)); os.makedirs(d, exist_ok=True); order = list(SOURCES)
    for name, want in FILES.items():
        p = os.path.join(d, name); why = []
        if os.path.exists(p): continue
        for k, s in enumerate(order + order[:1]):      # 都不行的话，最后回第一家慢慢下
            try: print("下载底模：" + s[0] % (TAG, name), flush=True); fetch(s[0] % (TAG, name), s[1], p, want, k < len(order)); order.sort(key=lambda q: q != s); break
            except Exception as e: why.append(str(e)); print("  没成：%s" % e, flush=True)
        else: sys.exit("底模下载不了（%s）：%s" % (name, "；".join(why)))
    return d

# ———————————— 网络 ————————————
class Block(nn.Module):
    """膨胀卷积；"谁在念"用缩放和平移作用在每一层上。"""
    def __init__(self, w, d, ds):
        super().__init__(); self.n = nn.GroupNorm(1, w); self.c1 = nn.Conv1d(w, w, 5, padding=2 * d, dilation=d); self.c2 = nn.Conv1d(w, w, 1); self.s = nn.Linear(ds, w * 2); self.dp = nn.Dropout(0.1)
        nn.init.zeros_(self.s.weight); nn.init.zeros_(self.s.bias)
    def forward(self, x, k):
        a, b = self.s(k)[..., None].chunk(2, 1); return x + self.c2(self.dp(F.gelu(self.c1(self.n(x) * (1 + a) + b))))

class BaseNet(nn.Module):
    """参数的名字（e k i b g o ks）和发布的权重一致，不要改。0 号说话人是"新来的这个人"。"""
    def __init__(self, n_fin, n_spk, width=512, spk=96, dilations=(1, 2, 4, 8, 1, 2, 4, 8)):
        super().__init__(); w = width
        self.e = nn.ModuleList(nn.Embedding(a, b) for a, b in ((26, 24), (n_fin + 2, 48), (12, 8), (26, 12)))      # 声母、韵母、前一个字的收尾、后一个字的声母
        self.k = nn.Embedding(n_spk, spk); nn.init.normal_(self.k.weight, 0, 0.3)
        self.i = nn.Linear(24 + 48 + 8 + 12 + 5 + 12 + 12, w); self.b = nn.ModuleList(Block(w, d, spk) for d in dilations)
        self.g = nn.GRU(w, w // 2, batch_first=True, bidirectional=True); self.o = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, OUT)); self.ks = nn.Linear(spk, w)
    def forward(self, c, n, k=None):
        if k is None: k = torch.zeros(len(c), dtype=torch.long, device=c.device)
        k = self.k(k); t, u, on = n[..., 0:1], n[..., 1:2], n[..., 4:5]
        pos = [g(t * z) for z in (8., 20., 50., 120., 300., 700.) for g in (torch.sin, torch.cos)]
        near = [torch.exp(-u.clamp(0) * z) for z in (2., 4., 8., 16., 32., 64.)] + [torch.exp(-t.abs() * z) for z in (2., 4., 8., 16., 32., 64.)]
        x = torch.cat([e(c[..., i]) for i, e in enumerate(self.e)] + [n[..., :5], torch.cat(pos + near, -1) * on], -1)
        h = (self.i(x) + self.ks(k)[:, None]).transpose(1, 2)
        for b in self.b: h = b(h, k)
        h = h.transpose(1, 2); return self.o(h + self.g(h)[0])

def build(cfg): return BaseNet(len(M.Vocab(cfg["finals"], keep=cfg["finals"]).finals), cfg["speakers"], cfg["width"], cfg["speaker_dim"], tuple(cfg["dilations"]))

def load_base():
    """→ (网络, 配置, 目录)。新来的人从所有人的平均开始。"""
    from safetensors.torch import load_file
    d = base_dir(); cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8")); net = build(cfg)
    net.load_state_dict({k: v.float() for k, v in load_file(os.path.join(d, "model.safetensors")).items()})
    net.k.weight.data[0] = net.k.weight.data[1:].mean(0); return net, cfg, d

def load_singer(path):
    """训好的歌手（一个 safetensors 文件：网络 + 从录音里剪的清声母）→ (网络, 配置, 声母库)。"""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        cfg = json.loads(f.metadata()["muser"]); net = build(cfg); net.load_state_dict({k[4:]: f.get_tensor(k).float() for k in f.keys() if k.startswith("net.")})
        bank = {}
        for q in cfg["consonants"]: bank.setdefault(q["ini"], []).append(dict(q, x=f.get_tensor("cons.%d" % q["id"]).numpy().astype(np.float64)))
    return net.eval(), cfg, bank

def save_singer(path, net, cfg, bank):
    from safetensors.torch import save_file
    T = {"net." + k: v.detach().cpu().half().contiguous() for k, v in net.items()}; L = []
    for ini in sorted(bank):
        for q in bank[ini]: T["cons.%d" % len(L)] = torch.tensor(q["x"], dtype=torch.float32); L.append(dict(id=len(L), ini=ini, syl=q["syl"], fin=q["fin"], n=int(q["n"])))
    save_file(T, path + ".part", metadata={"muser": json.dumps(dict(cfg, consonants=L), ensure_ascii=False)}); os.replace(path + ".part", path)

# ———————————— 字 → 网络的输入 ————————————
def features(segs, n, f0, cfg):
    """segs（时间从 0 开始）、n 帧、每帧音高 → 类别 [n,4]、数值 [n,6]。"""
    voc = M.Vocab(cfg["finals"], keep=cfg["finals"]); old = M.PITCH_INPUT, M.PITCH_RANGE; M.PITCH_INPUT, M.PITCH_RANGE = True, tuple(cfg["pitch_range"])
    try: c, u, _ = M.features(segs, *frames(segs, n), f0, voc, 0)
    finally: M.PITCH_INPUT, M.PITCH_RANGE = old
    return c, u

# ———————————— WORLD ————————————
def level(y):
    """调到一样响（按 50 毫秒窗的响度，第 90 百分位）。"""
    return y * 0.087 / max(1e-5, np.percentile(np.sqrt(np.maximum(0, np.convolve(y * y, np.ones(1600) / 1600, "same"))), 90))

def analyse(y, lo, hi):
    """波形 → (谱包络 [n,100], 气声 [n,4], 音高 [n])。"""
    y = np.ascontiguousarray(y, np.float64); f, t = pw.harvest(y, SR, f0_floor=lo, f0_ceil=hi, frame_period=5); f = pw.stonemask(y, f, t, SR)
    l = np.log(pw.cheaptrick(y, f, t, SR, fft_size=FFT) + 1e-14) / 2; ap = pw.d4c(y, f, t, SR, fft_size=FFT)
    return np.stack([np.interp(PTS, BIN, r) for r in l]), pw.code_aperiodicity(ap, SR), f

def clean_voiced(e, c, f):
    """元音中间一瞬间的杂音（气声突然冒尖、包络突然跳）抹平。"""
    e, c = e.astype(float).copy(), c.astype(float).copy(); d = np.diff(np.r_[0, (f > 0).astype(int), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a < 12: continue
        i, j = a + 4, b - 4; m = median_filter(c[i:j], (21, 1), mode="nearest"); bad = gaussian_filter1d((c[i:j, :1] - m[:, :1] > 5).any(1).astype(float), 1.2) > 0.12
        c[i:j] = gaussian_filter1d(np.minimum(c[i:j], m + 1.5), 1.5, axis=0, mode="nearest"); me = median_filter(e[i:j], (9, 1), mode="nearest")
        w = (bad[:, None] | (np.abs(e[i:j] - me) > 0.7)).astype(float); e[i:j] = me * w + e[i:j] * (1 - w)
    return e, c

def synth(e, c, voiced, f0):
    sp = np.exp(2 * np.stack([np.interp(BIN, PTS, r) for r in e])); ap = pw.decode_aperiodicity(np.ascontiguousarray(np.minimum(c, -1e-6).astype(np.float64)), SR, FFT)
    v = gaussian_filter1d(voiced.astype(float), 1.0) > 0.5; return pw.synthesize(np.where(v, f0, 0.0).astype(np.float64), np.ascontiguousarray(sp), ap, SR, 5)

pack = lambda e, c, f: np.concatenate([(e + 6) / 2, c / 20, (f > 0)[:, None] * 1.0], 1).astype(np.float32)      # 网络学的数
unpack = lambda o: (o[:, :NB].astype(float) * 2 - 6, o[:, NB:NB + 4].astype(float) * 20, o[:, NB + 4] > 0)

# ———————————— 清声母：直接用录音里的 ————————————
UNVOICED = "b p d t g k j q x zh ch sh z c s f h".split()
LIMIT = {**{k: (0.032, -12, 300) for k in "bdg"}, **{k: (0.085, -10, 900) for k in ("j", "zh", "z")}, **{k: (0.13, -10, 450) for k in "ptk"}, **{k: (0.13, -10, 900) for k in ("q", "ch", "c")},
         **{k: (0.14, -9, 900) for k in ("x", "sh", "s")}, **{k: (0.14, -9, 450) for k in "fh"}}      # 最长几秒、最响几 dB（对着元音）、低于几 Hz 的滤掉
TAIL = int(0.012 * SR)

def cut_consonants(y, segs, bank):
    """从一句录音里剪清声母。长了只留贴着元音的那截（前面多半是气），响了压下来；低频滤掉：那是上一个字拖过来的嗓音，音高和歌对不上，听着像混进另一个人。"""
    from scipy.signal import butter, sosfiltfilt
    for s in segs:
        if s["ini"] not in UNVOICED: continue
        v = round(s["vowel"] * SR); a = round(max(s["start"] - 0.012, s["vowel"] - 0.2, 0) * SR); b = v + TAIL
        if b > len(y) or b - a < int(0.015 * SR): continue
        loud = np.sqrt((y[v + 800:v + 2400] ** 2).mean())
        if not loud >= 0.02: continue
        x = y[a:b]; r = np.sqrt(np.convolve(x ** 2, np.ones(96) / 96, "same")); x = x[int(np.argmin(r[:max(1, len(r) // 2)])):] / loud
        longest, top, cut = LIMIT[s["ini"]]; n = len(x) - TAIL
        if n < int(0.004 * SR): continue
        h = sosfiltfilt(butter(6, cut, fs=SR, btype="high", output="sos"), np.pad(x, 800, mode="reflect" if len(x) > 800 else "constant"))[800:-800]; w = np.zeros(len(x)); w[n:] = np.linspace(0, 1, TAIL); x = h * (1 - w) + x * w
        m = min(n, int(longest * SR)); x = x[n - m:].copy(); db = 20 * np.log10(np.sqrt((x[:m] ** 2).mean()) + 1e-6)
        if db > top: g = np.full(len(x), 10 ** ((top - db) / 20)); g[m:] = np.linspace(g[0], 1, TAIL); x *= g
        k = min(m // 2, int((0.004 if s["ini"] in "bdg" else 0.015) * SR)); x[:k] *= np.linspace(0, 1, k) ** 2
        bank.setdefault(s["ini"], []).append(dict(syl=s["syl"], fin=s["fin"], x=x, n=m))

def paste_consonants(y, segs, bank):
    """贴到合成的声音上：同一个字的优先，其次韵母开头一样的；同一条用多了换别的。"""
    y = y.copy(); used = {}
    for i, s in enumerate(segs):
        if s["ini"] not in bank: continue
        L = bank[s["ini"]]; cost = [(0 if q["syl"] == s["syl"] else 1 if q["fin"][:1] == s["fin"][:1] else 2) + used.get(id(q), 0) * 0.05 for q in L]; lo = min(cost)
        joined = i and s["start"] - segs[i - 1]["end"] < 0.1; room = s["vowel"] - (segs[i - 1]["end"] if joined else s["start"] - 0.06) + 0.03
        q = min((q for q, k in zip(L, cost) if k <= lo + 0.02), key=lambda q: abs(q["n"] / SR - min(room, 0.12))); used[id(q)] = used.get(id(q), 0) + 1
        v = round(s["vowel"] * SR); n = min(q["n"], int(max(room, 0.03) * SR), v); x = q["x"][q["n"] - n:]; a, b = v - n, v - n + len(x)
        if b > len(y) or not len(x): continue
        w = np.ones(len(x)); k1, k2 = int(0.004 * SR), int(0.010 * SR); w[:k1] = np.linspace(0, 1, k1); w[-k2:] = np.linspace(1, 0, k2)
        y[a:b] = y[a:b] * (1 - w) + x * np.sqrt((y[v + 500:v + 2000] ** 2).mean()) * w
    return y
