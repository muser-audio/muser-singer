"""歌手试验：公用的东西（拼音拆分、读写音频、量音高）。试验代码，不是 muser 的一部分。"""
import json, os, re
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 32000          # 模型用的采样率
HOP = 160           # 一帧 5 毫秒
INITIALS = ["", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w"]
SIL = "sil"

def split(syl):
    """拼音音节 → (声母, 韵母)。y / w 也当声母（它们是滑进来的那一下）。"""
    s = syl.lower().strip().replace("v", "ü")
    for i in sorted(INITIALS, key=len, reverse=True):
        if i and s.startswith(i) and len(s) > len(i):
            return i, s[len(i):]
    return "", s

def ending(final):
    """韵母怎么收：ng / n / 最后一个元音。下一个字从它接过去。"""
    if final.endswith("ng"): return "ng"
    if final.endswith("n"): return "n"
    return final[-1] if final else ""

def load(path, sr=SR):
    r, y = wavfile.read(path)
    y = y.astype(np.float64)
    if y.dtype.kind != "f" or np.abs(y).max() > 2:
        y = y / 32768.0
    if y.ndim > 1: y = y.mean(axis=1)
    if r != sr:
        g = np.gcd(int(r), int(sr)); y = resample_poly(y, sr // g, r // g)
    return y

def save(path, y, sr=SR):
    y = np.clip(y, -1, 1)
    wavfile.write(path, sr, (y * 32767).astype(np.int16))

def f0_track(y, lo=70.0, hi=700.0, sr=SR, hop=HOP):
    """每帧的基频（Hz，0 是没有音高）和有声的把握（0…1）。自相关，取最短的那个周期。"""
    W = int(sr / lo * 2.5) | 1
    n = len(y) // hop
    f0 = np.zeros(n); conf = np.zeros(n)
    pad = np.concatenate([np.zeros(W // 2), y, np.zeros(W)])
    l0, l1 = int(sr / hi), int(sr / lo)
    norm = np.arange(W, W - l1 - 1, -1).astype(float)
    for i in range(n):
        s = pad[i * hop:i * hop + W]
        e = np.dot(s, s)
        if e < 1e-4 * W * 1e-2: continue
        s = s - s.mean()
        F = np.fft.rfft(s, 2 * W); ac = np.fft.irfft(F * np.conj(F))[:l1 + 1]
        if ac[0] <= 0: continue
        nac = ac / norm[:l1 + 1] / (ac[0] / W)
        seg = nac[l0:l1]
        if len(seg) < 3: continue
        peak = seg.max()
        if peak < 0.45: continue
        cand = [j for j in range(1, len(seg) - 1) if seg[j] >= 0.9 * peak and seg[j] >= seg[j - 1] and seg[j] >= seg[j + 1]]
        k = (cand[0] if cand else int(np.argmax(seg))) + l0
        a, b, c = nac[k - 1], nac[k], nac[k + 1]
        k2 = k + 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
        f0[i] = sr / k2; conf[i] = min(1.0, peak)
    return f0, conf

def midi_hz(m): return 440.0 * 2 ** ((m - 69) / 12)
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
def midi_name(m): return "%s%d" % (NAMES[m % 12], m // 12 - 1)
def name_midi(s):
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d)", s.strip())
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1).upper()]
    return 12 * (int(m.group(3)) + 1) + base + {"#": 1, "b": -1, "": 0}[m.group(2)]

def singer_dir(name):
    d = name if os.sep in name else os.path.expanduser("~/Music/singers/" + name)
    os.makedirs(os.path.join(d, "takes"), exist_ok=True)
    return d

def read_json(p, default=None):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else default
def write_json(p, v):
    json.dump(v, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def load_take(path, sr=SR, cut=70.0, clean=True, floor_db=-12.0):
    """读一句录音，顺手把低处滤掉（默认 70 Hz 以下；训练时用"这个人念的最低音的 0.7 倍"，muser 对齐时量好记在 stats.json 的 hp 里）：那儿只有风扇、桌子、电流的嗡声（人念的最低音也在 100 Hz 以上），不滤它会被当成嗓音学进去。"""
    from scipy.signal import butter, sosfiltfilt
    y = sosfiltfilt(butter(4, cut, "high", fs=sr, output="sos"), load(path, sr))
    return denoise(y, sr, floor_db) if clean and floor_db < 0 else y

def take_quality(y, sr=SR):
    """一句录音录得怎么样：峰值（0…1）、念着时多响、没念时多吵（dBFS）、两者差多少（信噪比）。
    不用知道字在哪：切成 50 毫秒一格，最响的那五分之一算"念着"，最静的那十分之一算"没念"。"""
    from scipy.signal import butter, sosfiltfilt
    x = denoise(sosfiltfilt(butter(4, 70.0, "high", fs=sr, output="sos"), y), sr); n = int(0.05 * sr)      # 量的是"训练时实际用的声音"：滤过低频、做过温和降噪之后的
    e = np.array([np.sqrt(np.mean(x[i:i + n] ** 2) + 1e-12) for i in range(0, len(x) - n, n)])
    if len(e) < 10: return dict(peak=float(np.abs(y).max()), loud=-99.0, noise=-99.0, snr=0.0)
    e = np.sort(e); loud = 20 * np.log10(np.sqrt(np.mean(e[-len(e) // 5:] ** 2))); noise = 20 * np.log10(np.sqrt(np.mean(e[:max(1, len(e) // 10)] ** 2)))
    return dict(peak=float(np.abs(y).max()), loud=float(loud), noise=float(noise), snr=float(loud - noise))


def denoise(y, sr=SR, floor_db=-12.0):
    """温和的降噪：这一句里最静的那些时刻（开头的预备拍、气口）就是环境声的样子，照它把每个频率上"不比环境声大多少"的部分压下去。
    最多只压 12 dB（floor_db），嗓音明显比环境声大的地方不动——宁可留一点底噪，不要把声音削出毛病。"""
    from scipy.signal import stft, istft
    n = 1024; f, t, S = stft(y, sr, nperseg=n, noverlap=n - 256); P = np.abs(S) ** 2
    e = P.sum(axis=0); q = np.argsort(e)[:max(4, len(e) // 10)]; N = P[:, q].mean(axis=1, keepdims=True)          # 环境声的谱
    from scipy.ndimage import uniform_filter
    snr = np.maximum(uniform_filter(P, (3, 5)) / (N + 1e-20) - 1.0, 0.0)                                              # 每个时间、频率上比环境声多出多少（先在时间和频率上抹平一点，免得一格一格地闪）
    g = np.maximum(snr / (snr + 1.0), 10 ** (floor_db / 20))
    _, x = istft(S * g, sr, nperseg=n, noverlap=n - 256)
    return x[:len(y)] if len(x) >= len(y) else np.pad(x, (0, len(y) - len(x)))
