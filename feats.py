"""把 muser 对齐的结果变成训练读的文件：<歌手目录>/align.json、feats/*.f0 → feats/*.npz。
用法：python3 feats.py <歌手名>        （trainer.py 开始之前自己会跑一遍）
对齐现在在 muser 里做：`muser singer align <歌手名>`，或者 muser studio 的"歌手"页（那里能看每一句对得怎么样）。
标了"不用"的、没对上的句子在 npz 里记 doubt=1，训练时跳过。不在 align.json 里的旧 npz 删掉。"""
import sys, os, json, glob, numpy as np
from common import singer_dir, read_json, SR, HOP

def frames(segs, n):
    """每帧的标注：第几个字（-1 是没在唱）、离元音开头几秒、离这个字结束几秒、这个字多长。"""
    idx = -np.ones(n, int); tv = np.zeros(n); te = np.zeros(n); du = np.zeros(n)
    fs = SR / HOP
    for k, s in enumerate(segs):
        a, b = int(round(s["start"] * fs)), min(n, int(round(s["end"] * fs)))
        t = np.arange(a, b) / fs
        idx[a:b] = k; tv[a:b] = t - s["vowel"]; te[a:b] = s["end"] - t; du[a:b] = s["end"] - s["vowel"]
    return idx, tv, te, du

def convert(d, quiet=False):
    al = read_json(os.path.join(d, "align.json"))
    if not al: return False
    if al.get("sample_rate") != SR or al.get("hop") != HOP: raise SystemExit("align.json 的采样率 / 帧长和这里的不一样：更新 muser 和 muser-singer")
    keep = set(); skipped = 0
    for key, e in al["takes"].items():
        name = key.replace("/", "_"); keep.add(name + ".npz")
        raw = np.fromfile(os.path.join(d, "feats", name + ".f0"), "<f4").astype(np.float64); n = len(raw) // 2
        idx, tv, te, du = frames(e["segs"], n); out = e.get("doubt") or e.get("exclude"); skipped += bool(out)
        np.savez(os.path.join(d, "feats", name + ".npz"), f0=raw[:n], conf=raw[n:], idx=idx, tv=tv, te=te, du=du, segs=np.array(json.dumps(e["segs"], ensure_ascii=False)), wav=e["file"], sung=int(bool(e.get("sung"))), doubt=int(bool(out)))
    for f in glob.glob(os.path.join(d, "feats", "*.npz")):
        if os.path.basename(f) not in keep: os.remove(f)
    if not quiet: print("用 muser 对齐的结果：%d 句（其中 %d 句不用）" % (len(keep), skipped), flush=True)
    return True

if __name__ == "__main__":
    if not convert(singer_dir(sys.argv[1])): sys.exit("没有 align.json：先 `muser singer align %s`" % sys.argv[1])
