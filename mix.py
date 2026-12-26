"""把工程里唱歌的轨换成小模型唱的，连伴奏一起渲染：
python3 mix.py <歌手> <工程.muser.json> -o out.wav [--tracks 歌声,和声] [--model model.pt] [--keep <目录>]
每条歌声轨：sing.py 唱出干声 → 调到和原来那条轨（muser 自己的歌声）单独渲染时一样响 → 当音频轨放回工程（原来的效果、发送都留着）→ muser render。
原工程不动；中间文件在 --keep 给的目录里（不给就用临时目录）。"""
import argparse, json, os, subprocess, sys, tempfile, numpy as np
from common import *
from score import sung_notes

ap = argparse.ArgumentParser(); ap.add_argument("singer"); ap.add_argument("project"); ap.add_argument("-o", "--out", required=True); ap.add_argument("--tracks", default="歌声,和声"); ap.add_argument("--model"); ap.add_argument("--method", default="mel", help="mel / ddsp / ddsp-gan / base：和训练时用的一样"); ap.add_argument("--keep")
a, extra = ap.parse_known_args()      # 剩下的参数原样交给 sing.py
W = a.keep or tempfile.mkdtemp(); os.makedirs(W, exist_ok=True); here = os.path.dirname(os.path.abspath(__file__)); src = os.path.abspath(a.project); base = os.path.dirname(src)
p = json.load(open(src, encoding="utf-8")); spb = 60.0 / p["tempo"]
for t in p["tracks"]:                 # 工程里的音频文件是相对工程的：改成绝对的
    for c in t.get("clips", []):
        if "audio" in c and not os.path.isabs(c["audio"]["file"]): c["audio"]["file"] = os.path.join(base, c["audio"]["file"])
def active_rms(x):
    e = np.sqrt(np.convolve(x ** 2, np.ones(1600) / 1600, "same")); return np.sqrt(np.mean(x[e > 0.1 * np.percentile(e, 95)] ** 2))
for name in a.tracks.split(","):
    t = next((t for t in p["tracks"] if t["name"] == name), None)
    if t is None or not any(n.get("lyric") for c in t["clips"] for n in c.get("notes", []) or []): continue
    dry = os.path.join(W, name + "_dry.wav"); ref = os.path.join(W, name + "_ref")
    subprocess.run([sys.executable, os.path.join(here, "sing.py"), a.singer, src, "--method", a.method, "--track", name, *(["--model", a.model] if a.model else []), "-o", dry, *extra], check=True, capture_output=True)
    q = json.loads(json.dumps(p)); q["tracks"] = [dict(x, effects=[], sends={}) for x in q["tracks"] if x["name"] == name]; q["buses"] = []; q.pop("master_effects", None); q.pop("effects", None)
    json.dump(q, open(ref + ".json", "w"), ensure_ascii=False); subprocess.run(["muser", "render", ref + ".json", "-o", ref + ".wav"], check=True, capture_output=True)
    from scipy.io import wavfile
    sr_, y = wavfile.read(dry); y = y.astype(np.float64) / 32768; g = active_rms(load(ref + ".wav")) / active_rms(y)      # 干声保持它自己的采样率（mel 是 44.1 kHz）
    wavfile.write(os.path.join(W, name + ".wav"), sr_, (np.clip(y * g, -1, 1) * 32767).astype(np.int16))
    notes, _ = sung_notes(src, name); t0 = notes[0]["start"] - 0.5
    t["instrument"] = "audio"; t.pop("instrument_params", None); t.pop("humanize", None)
    t["clips"] = [{"start": t0 / spb, "length": len(y) / sr_ / spb, "audio": {"file": os.path.join(W, name + ".wav")}}]
    print("%s：%d 个字，调了 %+.1f dB" % (name, len(notes), 20 * np.log10(g)))
pj = os.path.join(W, "mix.muser.json"); json.dump(p, open(pj, "w"), ensure_ascii=False)
r = subprocess.run(["muser", "render", pj, "-o", a.out], capture_output=True, text=True); print((r.stdout + r.stderr).strip().split("\n")[0])
