"""对齐：每一句录音里，每个字从哪儿开始、元音从哪儿开始、到哪儿结束。结果连同音高写到 <歌手目录>/feats/*.npz。
用法：python3 align.py <歌手名>
录的时候是一拍一个字，所以每个字大概在哪儿是已知的；这里只在那附近找准确的位置。"""
import sys, os, numpy as np
from common import *

UNVOICED = {"b", "p", "f", "d", "t", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "z", "c", "s"}
LEAD = {"": 0.0, "y": 0.04, "w": 0.04, "m": 0.07, "n": 0.06, "l": 0.05, "r": 0.07}      # 浊声母：元音之前占多久（常规值；清声母是量的）

def runs(mask):
    out, a = [], None
    for i, v in enumerate(mask):
        if v and a is None: a = i
        if not v and a is not None: out.append((a, i)); a = None
    if a is not None: out.append((a, len(mask)))
    return out

SNAPPED = [0]      # 有多少个清声母是靠找爆破的那一下定的
VIRT = [0]         # 有多少个字是按拍子定的（找不到变化的地方）
def align_take(y, syl, first, beat, pitch=None, grid=None, span=None):
    """grid：每个字的拍点离第一个字多少秒（平着念 = 一拍一个；照旋律唱 = 谱上的时间）。span：(最低, 最高) 的 MIDI 音（照旋律唱的时候找音高的范围）。"""
    if grid is None: grid = [i * beat for i in range(len(syl))]
    step = [beat] + [grid[i] - grid[i - 1] for i in range(1, len(grid))]
    # 念的音高是知道的：只在它上下几个半音里找，不会认成高八度、低八度
    # 提示音太高（或太低）的时候，人会自己低（高）八度念：三个八度都试，取"认得出周期的里面最高的那个"
    # （往低八度找永远找得到——两个周期也是周期——所以不能谁把握大用谁）
    if span:
        e0 = np.array([np.sqrt(np.mean(y[i * HOP:i * HOP + 2 * HOP] ** 2) + 1e-12) for i in range(len(y) // HOP)]); ld = e0 > 0.15 * np.percentile(e0, 95)
        tries = []
        for sh in (12, 0, -12):
            f, c = f0_track(y, midi_hz(span[0] + sh) * 0.75, midi_hz(span[1] + sh) * 1.33); m = min(len(c), len(ld)); tries.append((float(np.mean(c[:m][ld[:m]] >= 0.8)), sh, f, c))
        top = max(t[0] for t in tries); _, octave, f0, conf = next(t for t in tries if t[0] >= 0.85 * top)
        pitch = octave
    elif pitch:
        e0 = np.array([np.sqrt(np.mean(y[i * HOP:i * HOP + 2 * HOP] ** 2) + 1e-12) for i in range(len(y) // HOP)]); ld = e0 > 0.15 * np.percentile(e0, 95)
        tries = []
        for sh in (12, 0, -12):
            f, c = f0_track(y, midi_hz(pitch + sh) * 0.7, midi_hz(pitch + sh) * 1.45); m = min(len(c), len(ld)); tries.append((float(np.mean(c[:m][ld[:m]] >= 0.8)), sh, f, c))
        top = max(t[0] for t in tries); _, octave, f0, conf = next(t for t in tries if t[0] >= 0.85 * top)
        pitch += octave
    else: f0, conf = f0_track(y)
    n = len(f0); fs = SR / HOP
    env = np.array([np.sqrt(np.mean(y[i * HOP:i * HOP + 2 * HOP] ** 2) + 1e-12) for i in range(n)])
    loud = env > 0.06 * np.percentile(env, 95)
    # 擦音（h f s x sh）总的声音不大，但 2.5 kHz 以上有东西：单看高处，比录音里最安静的时候高出 10 dB 就算有
    from scipy.signal import butter, sosfilt
    hf = sosfilt(butter(4, 2500, "high", fs=SR, output="sos"), y)
    henv = np.array([np.sqrt(np.mean(hf[i * HOP:i * HOP + 2 * HOP] ** 2) + 1e-14) for i in range(n)])
    hiss = henv > 3.2 * np.percentile(henv, 10)
    active = loud | hiss
    # 有声：音高认得很有把握（送气、擦音里偶尔也能凑出一点周期，把握只有 0.5 上下），而且连着 20 毫秒以上
    voiced = (f0 > 0) & loud & (conf >= 0.7)
    for a0, b0 in runs(voiced):
        if b0 - a0 < 4: voiced[a0:b0] = False
    # 每个字的元音从哪儿开始。候选有两种：
    #   "断开再起"——没声（或清辅音）之后重新有声的那一刻；清声母的字只能落在这种上
    #   "连着变"——声音没断、但嘴型变了（谱变化最快）的那一刻；w y l m n r 和零声母的字连着念就是这样
    # 人不会正好踩在拍子上，还可能整句晚小半拍，所以不能"哪个离拍子近用哪个"：
    # 整句一起排（动态规划），顺序不能乱、类型要对、相邻两个字的间隔尽量是一拍。
    from scipy.signal import stft as _stft
    _, _, S = _stft(y, SR, nperseg=512, noverlap=512 - HOP, boundary=None, padded=False)
    P = np.abs(S[:160]) ** 2; B = np.log(np.array([P[4 * k:4 * k + 8].sum(axis=0) for k in range(39)]) + 1e-9)      # 0–5 kHz，分 39 带
    B = B[:, :n] if B.shape[1] >= n else np.pad(B, ((0, 0), (0, n - B.shape[1])), mode="edge")
    flux = np.zeros(n); flux[6:-6] = np.abs(B[:, 12:] - B[:, :-12]).mean(axis=0)                                     # 前后 30 毫秒的差
    flux = np.convolve(flux, np.hanning(9) / np.hanning(9).sum(), "same")
    cand = [(a / fs, "U") for a, e in runs(voiced) if e - a >= 6]
    thr = 0.45 * np.percentile(flux[voiced], 95) if voiced.any() else 1e9
    for k in range(8, n - 8):
        if voiced[k - 8:k + 8].all() and flux[k] > thr and flux[k] == flux[k - 10:k + 11].max(): cand.append((k / fs, "V"))
    cand.sort(); N, M = len(syl), len(cand); kinds = [split(s)[0] in UNVOICED for s in syl]
    def fit(i, c):
        """第 i 个字落在候选 c 上合不合适（秒当单位的罚分）。"""
        t, kind = c
        if kind == "G": return 0.35 if kinds[i] else 0.12        # 拍子上的"虚"候选：实在找不到变化的地方（"念一"这种连得很紧的）才用
        if kinds[i]: return 0.0 if kind == "U" else 0.6
        return 0.0 if kind == "V" else 0.08          # 浊声母、零声母：多半是连着的，前面正好换气也行
    seg = None; snapped = 0; virt = 0
    def solve(cand):
        M = len(cand)
        if M < N: return None
        INF = 1e9; cost = np.full((N, M), INF); back = np.zeros((N, M), int)
        for m in range(M): cost[0, m] = fit(0, cand[m]) + 0.5 * max(0.0, abs(cand[m][0] - first - 0.15) - 0.3)
        for i in range(1, N):
            for m in range(i, M):
                for p in range(i - 1, m):
                    gap = cand[m][0] - cand[p][0]
                    if gap < 0.3 * step[i] or cost[i - 1, p] >= INF: continue
                    c = cost[i - 1, p] + abs(gap - step[i]) + fit(i, cand[m])
                    if i == N - 1 and not voiced[int(cand[m][0] * fs):int(cand[m][0] * fs) + 60].any(): c += 1.0      # 最后一个字后面得有声音
                    if c < cost[i, m]: cost[i, m], back[i, m] = c, p
        m = int(np.argmin(cost[N - 1]))
        if cost[N - 1, m] >= INF: return None
        path = [m]
        for i in range(N - 1, 0, -1): path.append(back[i, path[-1]])
        return path[::-1]
    path = solve(cand)
    if path is not None and span is None:      # 只对平着念的做（照旋律唱的，人不照谱上的时间唱，拍点不可信）
        # 第二遍：照第一遍估出"整句比拍子晚多少"（取中位数，个别字排错了不怕），在每个拍点上补一个"虚"候选再排一次。
        # 不补的话，连得很紧、找不到变化的字（"念一个字"的"一"）会被跳过去，后面的字整个错一位，最后一个字落到没声的地方。
        off0 = float(np.median([cand[path[i]][0] - first - grid[i] for i in range(N)]))
        extra = [(first + off0 + grid[i], "G") for i in range(N) if not any(abs(c[0] - (first + off0 + grid[i])) < 0.1 for c in cand)]
        if extra:
            cand = sorted(cand + extra); path = solve(cand)
    if True:
        if path is not None:
            seg = []
            for i, s in enumerate(syl):
                ini, fin = split(s); t, kind = cand[path[i]]
                # "连着变"的那一刻是辅音的正中：元音再晚半个辅音
                if kind in ("V", "G") and ini in UNVOICED:
                    # 清声母却落在"连着变"上：声音没断过（b d g 连着念时，闭着嘴那一下声带还在响）。
                    # 那就找爆破的那一下——前后 150 毫秒里能量涨得最快的地方（先掉下去、再猛地起来）
                    k0 = int(t * fs); lo_, hi_ = max(4, k0 - 30), min(n - 5, k0 + 30)
                    rise = [20 * np.log10(env[k + 3] / env[k - 1]) for k in range(lo_, hi_)]
                    kb = lo_ + int(np.argmax(rise)); snapped += 1
                    seg.append([s, ini, fin, (kb + 1) / fs]); continue
                if kind == "U" and ini in ("b", "d", "g"):
                    # b d g：闭着嘴的那一下声带可能已经先响起来了（一条很弱的音），真正的字头是后面爆破的那一下。
                    # 往后 120 毫秒里要是有一下猛涨（20 毫秒里涨 8 dB 以上），元音从那儿算
                    k0 = int(t * fs); hi_ = min(n - 5, k0 + 24)
                    rise = [20 * np.log10(env[k + 3] / env[k - 1]) for k in range(k0 + 3, hi_)]
                    if rise and max(rise) >= 8.0:
                        snapped += 1; seg.append([s, ini, fin, (k0 + 3 + int(np.argmax(rise)) + 1) / fs]); continue
                seg.append([s, ini, fin, t + (0.5 * LEAD.get(ini, 0.05) if kind == "V" else 0.0)]); virt += kind == "G"
    if seg is None:      # 候选不够（念漏了字，或者太轻）：退回按拍子
        seg = [[s, *split(s), first + 0.15 + grid[i]] for i, s in enumerate(syl)]
    off = float(np.mean([v[3] - (first + grid[i]) for i, v in enumerate(seg)]))
    out = []
    for i, (s, ini, fin, v) in enumerate(seg):
        nxt = seg[i + 1][3] if i + 1 < len(seg) else None
        # 这个字到哪儿：下一个字的辅音开始；最后一个字到声音没了
        if ini in UNVOICED:
            # 清声母：从前面的声音停下（或者噪声起来）到元音开始
            k = int(v * fs); j = k
            while j > 0 and not voiced[j - 1] and (k - j) < int(0.22 * fs): j -= 1
            # 往回找到的那一段里，前面完全没声的不算
            while j < k and not active[j]: j += 1
            start = min(j / fs, v - 0.02)
        else:
            start = v - LEAD.get(ini, 0.05)
        out.append(dict(syl=s, ini=ini, fin=fin, start=max(0.0, start), vowel=v))
    for i, o in enumerate(out):
        # 这个字到哪儿：声音停下的地方（中间换气、谱上有休止的，不能把没声的那段也算进这个字），最晚到下一个字开始
        k = int(o["vowel"] * fs); j = k; lim = int(out[i + 1]["start"] * fs) if i + 1 < len(out) else n - 1; quiet = 0
        while j < min(lim, n - 1):
            quiet = 0 if (loud[j] or j - k < 10) else quiet + 1
            if quiet >= 12: j -= 11; break                      # 连着 60 毫秒没声：就停在刚没声的地方
            j += 1
        o["end"] = max(j / fs, o["vowel"] + 0.05)
    for i in range(1, len(out)): out[i]["start"] = min(out[i]["start"], out[i]["vowel"]); out[i - 1]["end"] = out[i]["start"] if out[i]["start"] - out[i - 1]["end"] < 0.12 else out[i - 1]["end"]
    SNAPPED[0] += snapped; VIRT[0] += virt
    return out, f0, conf, off, pitch

def frames(segs, n):
    """每帧的标注：第几个字（-1 是没在唱）、离元音开头几秒、离这个字结束几秒、这个字多长。"""
    idx = -np.ones(n, int); tv = np.zeros(n); te = np.zeros(n); du = np.zeros(n)
    fs = SR / HOP
    for k, s in enumerate(segs):
        a, b = int(round(s["start"] * fs)), min(n, int(round(s["end"] * fs)))
        t = np.arange(a, b) / fs
        idx[a:b] = k; tv[a:b] = t - s["vowel"]; te[a:b] = s["end"] - t; du[a:b] = s["end"] - s["vowel"]
    return idx, tv, te, du

if __name__ == "__main__":
    d = singer_dir(sys.argv[1]); os.makedirs(os.path.join(d, "feats"), exist_ok=True)
    sess = {l["id"]: l for l in read_json(os.path.join(d, "session.json"), {"lines": []})["lines"]}
    takes = read_json(os.path.join(d, "takes.json"), {}); leads = {}; total = 0; offs = []; shifted = []; doubts = []
    for key, t in sorted(takes.items()):
        y = load_take(os.path.join(d, "takes", t["file"]))
        syl = t.get("syllables") or sess[t["line"]]["syllables"]
        if "segments" in t: segs, (f0, conf), off = t["segments"], f0_track(y), 0.0         # 已经有标注的（从旧声库转来的）
        else:
            doubt = False
            if t.get("sung"):
                L = sess[t["line"]]; mel = L["melody"]; ps = [p + t.get("shift", 0) for m in mel for _, p in m["pitches"]]
                segs, f0, conf, off, real = align_take(y, syl, t["first"], 60.0 / L["tempo"], None, grid=[m["t"] for m in mel], span=(min(ps), max(ps)))
                if real: shifted.append("%s（照旋律唱，唱在 %+d 个八度上）" % (key, real // 12))
                # 标得对不对：每个字里量到的音高和谱上差得远的有三个以上，多半是字和声音没对上（唱的节奏和谱不一样）——这一句不拿去训练
                fs_ = SR / HOP; far = 0
                for s_, m in zip(segs, mel):
                    x = f0[int((s_["vowel"] + 0.05) * fs_):int(s_["end"] * fs_)]; x = x[x > 0]
                    if len(x) < 4 or abs(1200 * np.log2(np.median(x) / midi_hz(m["pitches"][0][1] + t.get("shift", 0) + (real or 0)))) > 150: far += 1
                doubt = far >= 3
                if doubt: doubts.append("%s（%s，%d 个字的音高对不上）" % (key, L.get("text", ""), far))
            else: segs, f0, conf, off, real = align_take(y, syl, t["first"], t["beat"], t.get("pitch"))
            if not t.get("sung") and real != t.get("pitch"): shifted.append("%s（给的 %s，念的 %s）" % (key, midi_name(t["pitch"]), midi_name(real)))
        n = len(f0); idx, tv, te, du = frames(segs, n)
        np.savez(os.path.join(d, "feats", key.replace("/", "_") + ".npz"), f0=f0, conf=conf, idx=idx, tv=tv, te=te, du=du, segs=np.array(json.dumps(segs, ensure_ascii=False)), wav=t["file"], sung=int(bool(t.get("sung"))), doubt=int(doubt))
        for s in segs: leads.setdefault(s["ini"], []).append(s["vowel"] - s["start"])
        total += sum(s["end"] - s["start"] for s in segs); offs.append(off)
    lows = np.concatenate([np.load(os.path.join(d, "feats", k.replace("/", "_") + ".npz"))["f0"] for k in takes]); lows = lows[lows > 0]
    hp = float(max(70.0, 0.7 * np.percentile(lows, 2))) if len(lows) else 70.0
    # 照旋律唱的录音里量这个人自己的唱法：长音揉多快、多深，字头比后面低多少（唱的时候 sing.py 照这个来；没录过唱的就用常规值）
    style = None; vr, vd, sc = [], [], []; fs = SR / HOP
    for key, t in takes.items():
        if not t.get("sung"): continue
        z = np.load(os.path.join(d, "feats", key.replace("/", "_") + ".npz"))
        if int(z["doubt"]): continue
        for s in json.loads(str(z["segs"])):
            x = z["f0"][int(s["vowel"] * fs):int(s["end"] * fs)]
            if len(x) < 30 or (x > 0).mean() < 0.9: continue
            x = np.interp(np.arange(len(x)), np.arange(len(x))[x > 0], x[x > 0]); ct = 1200 * np.log2(x / np.median(x[len(x) // 2:])); sc.append(ct[:3].mean())
            if len(x) >= 180:                                                    # 0.9 秒以上的长音：去掉慢的起伏，看 3–9 Hz 里最强的那个
                seg = ct[70:-20]; seg = (seg - np.convolve(seg, np.ones(41) / 41, "same"))[20:-20]; S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 2048)); fr = np.fft.rfftfreq(2048, 1 / fs); m = (fr > 3) & (fr < 9)
                vr.append(float(fr[m][np.argmax(S[m])])); vd.append(float(np.sqrt(2) * np.std(seg)))
    if len(vr) >= 5: style = dict(vibrato_hz=round(float(np.median(vr)), 2), vibrato_cents=round(float(np.median(vd)), 1), onset_cents=round(float(np.median(sc)), 1), long_notes=len(vr))
    write_json(os.path.join(d, "stats.json"), dict(style=style, hp=hp, lead={k: float(np.median(v)) for k, v in leads.items()}, seconds=total, takes=len(takes)))
    print("%d 句，唱着的部分共 %.1f 分钟；整句相对拍子平均晚 %.0f 毫秒" % (len(takes), total / 60, 1000 * float(np.mean(offs)) if offs else 0))
    print("各声母在元音之前占多久（毫秒）：", " ".join("%s:%d" % (k or "零", 1000 * np.median(v)) for k, v in sorted(leads.items())))
    if shifted: print("这些句子不是在给的那个八度上念的（照念的算，没关系）：", "、".join(shifted))
    print("训练时滤掉 %.0f Hz 以下（最低的音的 0.7 倍）" % hp)
    if doubts: print("这些句子没对上，不拿去训练（重录一遍，或者照导唱的节奏唱）：", "、".join(doubts))
    if style: print("这个人唱的时候：长音揉 %.1f Hz、±%.0f 音分，字头比后面低 %.0f 音分（%d 个长音量的）" % (style["vibrato_hz"], style["vibrato_cents"], -style["onset_cents"], style["long_notes"]))
    print("清声母但声音没断、靠找爆破定位的字：%d 个" % SNAPPED[0])
    print("找不到变化、按拍子定位的字：%d 个" % VIRT[0])
