"""把训练好的 ddsp 模型导出成 muser 能直接读的文件：python3 export.py <歌手> [--model model.pt] [--out singer.muser-singer]
muser 里写 "instrument": "yssinger:<歌手>" 就用它唱（见 muser 的文档）。

文件格式（小端）：8 字节 "MUSERSNG"，u32 版本（1），u32 头的字节数，头（UTF-8 的 JSON），补 0 到 4 的倍数，然后是所有张量的 f32，一个接一个。
头里：网络的尺寸、韵母表、声母表、各声母提前多久、录过的最低音、音高输入的范围、每个张量的名字 / 形状 / 从第几个 f32 开始。"""
import argparse, os, json, struct, glob, numpy as np, torch
from common import *
import model
from model import ENV, NOISE, K, NFFT, ENV_BREAK, ENDS

ap = argparse.ArgumentParser(); ap.add_argument("singer"); ap.add_argument("--model", default="model.pt"); ap.add_argument("--out", default="singer.muser-singer")
a = ap.parse_args(); d = singer_dir(a.singer); ck = torch.load(os.path.join(d, a.model), map_location="cpu"); sd = ck["net"]
if "refiner" in ck: raise SystemExit("这是 ddsp-gan 的模型（带修饰网络）：muser 现在只认 ddsp 的")
st = read_json(os.path.join(d, "stats.json"))
f0 = np.concatenate([np.load(x)["f0"] for x in glob.glob(os.path.join(d, "feats", "*.npz"))]); lowest = float(np.percentile(f0[f0 > 0], 5))
tensors, blob, off = [], [], 0
for k, v in sd.items():
    x = v.detach().cpu().numpy().astype("<f4"); tensors.append(dict(name=k, shape=list(x.shape), offset=off)); blob.append(x.tobytes()); off += x.size
head = dict(format="muser-singer", version=1, method="ddsp", sample_rate=SR, hop=HOP, env=ENV, noise=NOISE, harmonics=K, nfft=NFFT, env_break=ENV_BREAK,
            width=int(sd["inp.weight"].shape[0]), numeric=int(sd["inp.weight"].shape[1]) - (16 + 32 + 6 + 8 + 12),
            initials=INITIALS, finals=["<sil>"] + list(ck["finals"]), ends=ENDS,
            pitch_input=bool(ck.get("pitch_input", True)), pitch_range=ck.get("pitch_range"), lowest_hz=lowest,
            lead=st["lead"], style=(st.get("style") if ck.get("sung", 0) > 0 else None), sung=int(ck.get("sung", 0)),
            steps=int(ck.get("steps", 0)), minutes=float(ck.get("minutes", 0)), tensors=tensors)
h = json.dumps(head, ensure_ascii=False).encode("utf-8"); h += b" " * ((-len(h)) % 4)
out = os.path.join(d, a.out)
with open(out, "wb") as f:
    f.write(b"MUSERSNG"); f.write(struct.pack("<II", 1, len(h))); f.write(h)
    for b in blob: f.write(b)
print("写好了 %s（%.1f MB，%d 个张量）" % (out, os.path.getsize(out) / 1e6, len(tensors)))
