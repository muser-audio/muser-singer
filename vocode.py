"""声码器：mel 谱（+ 音高）→ 声音。唱歌用的是 chiaki（NSF-HiFiGAN，Apache-2.0，ONNX）；BigVGAN 只作对照。
也能单独跑"拷贝合成"（录音 → mel → 声码器 → 声音），看声码器自己损失多少：
python3 vocode.py <in.wav> <out.wav> [chiaki | bigvgan_base_24khz_100band | bigvgan_v2_44khz_128band_512x]"""
import sys, os, json, math, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
# 声码器的权重不在仓库里（几十到几百 MB）：默认放 ~/Music/singer-vocoders/，或者用环境变量 MUSER_SINGER_VOCODERS 指到别处。下载地址见 README
VOC = os.environ.get("MUSER_SINGER_VOCODERS", os.path.expanduser("~/Music/singer-vocoders"))
from scipy.io import wavfile
from scipy.signal import resample_poly
from melfilter import mel as mel_fn

class H(dict):
    __getattr__ = dict.__getitem__
def load_bigvgan(name):
    """对照用的通用声码器（NVIDIA BigVGAN，MIT）：它的代码不在这个仓库里，放在 <声码器目录>/code/bigvgan/（从它的 Hugging Face 仓库取）。"""
    sys.path.insert(0, os.path.join(VOC, "code", "bigvgan")); sys.path.insert(0, os.path.join(VOC, "code", "shim"))
    import bigvgan
    h = H(json.load(open(os.path.join(VOC, name, "config.json")))); h["use_cuda_kernel"] = False
    g = bigvgan.BigVGAN(h, use_cuda_kernel=False); sd = torch.load(os.path.join(VOC, name, "bigvgan_generator.pt"), map_location="cpu")
    g.load_state_dict(sd["generator"]); g.remove_weight_norm(); g.eval(); return g, h
def mel_of(y, h):
    """和 BigVGAN 的 meldataset.mel_spectrogram 一样：反射补边、hann 窗、幅度谱 → mel → log(clamp(1e-5))。"""
    n_fft, hop, win = h.n_fft, h.hop_size, h.win_size; fmax = h.fmax if h.get("fmax") else h.sampling_rate / 2
    basis = torch.from_numpy(mel_fn(sr=h.sampling_rate, n_fft=n_fft, n_mels=h.num_mels, fmin=h.fmin, fmax=fmax)).float()
    pad = (n_fft - hop) // 2; y = torch.nn.functional.pad(y[None, None], (pad, pad), mode="reflect")[0]
    S = torch.stft(y, n_fft, hop_length=hop, win_length=win, window=torch.hann_window(win), center=False, pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    return torch.log(torch.clamp(basis @ torch.sqrt(S.real ** 2 + S.imag ** 2 + 1e-9), min=1e-5))
def read(path, sr):
    r, y = wavfile.read(path); y = y.astype(np.float64) / (32768.0 if y.dtype == np.int16 else 2 ** 31 if y.dtype == np.int32 else 1.0)
    if y.ndim > 1: y = y.mean(axis=1)
    if r != sr: g = math.gcd(r, sr); y = resample_poly(y, sr // g, r // g)
    return y
CHIAKI = H(sampling_rate=44100, num_mels=128, n_fft=2048, hop_size=512, win_size=2048, fmin=40, fmax=16000)
_sess = {}
def chiaki(mel, f0, name="chiaki_vocoder_2026.12.1"):
    """mel [T,128]（自然对数的幅度）、f0 [T]（Hz，0 = 没有音高）→ 波形（44.1 kHz）。NSF-HiFiGAN：音高是直接给它的。"""
    import onnxruntime as ort
    if name not in _sess: _sess[name] = ort.InferenceSession(os.path.join(VOC, name, name + ".onnx"), providers=["CPUExecutionProvider"])
    return _sess[name].run(None, {"mel": np.asarray(mel, np.float32)[None], "f0": np.asarray(f0, np.float32)[None]})[0][0]
def f0_frames(y44, n, lo=70.0, hi=900.0, fill=True):
    """每个 mel 帧（中心在 (i+0.5)·512 个样本处）的音高。fill：没有音高的帧从两边接过来（DiffSinger 的做法）；否则是 0。"""
    sys.path.insert(0, HERE); import common
    g = math.gcd(44100, common.SR); y = resample_poly(y44, common.SR // g, 44100 // g); f, c = common.f0_track(y, lo, hi)
    t = (np.arange(n) + 0.5) * 512 / 44100; tf = np.arange(len(f)) * common.HOP / common.SR; v = (f > 0) & (c > 0.5)
    if not v.any(): return np.zeros(n, np.float32)
    lf = np.interp(t, tf[v], np.log(f[v])); voiced = np.interp(t, tf, v.astype(float)) > 0.5
    return np.exp(lf).astype(np.float32) if fill else np.where(voiced, np.exp(lf), 0.0).astype(np.float32)
if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[3].startswith("chiaki"):
        y = read(sys.argv[1], 44100); pk = np.abs(y).max(); m = mel_of(torch.from_numpy(y / pk * 0.9).float(), CHIAKI)[0].T.numpy() if False else mel_of(torch.from_numpy(y / pk * 0.9).float(), CHIAKI).squeeze(0).T.numpy()
        out = chiaki(m, f0_frames(y, len(m), fill="nofill" not in sys.argv[3]))
        wavfile.write(sys.argv[2], 44100, (np.clip(out / 0.9 * pk, -1, 1) * 32767).astype(np.int16)); print("写好了", sys.argv[2], "%.1f 秒" % (len(out) / 44100)); sys.exit()
    name = sys.argv[3] if len(sys.argv) > 3 else "bigvgan_base_24khz_100band"; g, h = load_bigvgan(name)
    y = read(sys.argv[1], h.sampling_rate); pk = np.abs(y).max(); x = torch.from_numpy(y / pk * 0.9).float()
    with torch.no_grad(): out = g(mel_of(x, h))[0, 0].numpy()
    wavfile.write(sys.argv[2], h.sampling_rate, (np.clip(out / 0.9 * pk, -1, 1) * 32767).astype(np.int16)); print("写好了", sys.argv[2], "%.1f 秒" % (len(out) / h.sampling_rate), "参数 %.1fM" % (sum(p.numel() for p in g.parameters()) / 1e6))
