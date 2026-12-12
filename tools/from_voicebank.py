"""把现有的单字声库（muser voice record 录的：<音高>/<字>.wav + oto.ini）转成歌手目录里的"句子"（一句只有一个字）。
只为了在没有整句录音的时候把训练和合成跑通，也当对照：只用单字训练出来是什么样。
用法：python3 from_voicebank.py <歌手名> ~/Music/voices/cloudbeer"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))      # 公用的模块在上一层
import sys, os, shutil
from common import *
d = singer_dir(sys.argv[1]); src = os.path.expanduser(sys.argv[2]); takes = {}
for sub in sorted(os.listdir(src)):
    oto = os.path.join(src, sub, "oto.ini")
    if not os.path.exists(oto): continue
    pitch = name_midi(sub)
    for line in open(oto, encoding="utf-8"):
        if "=" not in line: continue
        f, rest = line.strip().split("=", 1); v = rest.split(","); syl = v[0].split()[-1].split("_")[0].lower()
        if not re.fullmatch(r"[a-zü]+", syl) or not os.path.exists(os.path.join(src, sub, f)): continue
        off, cons, cut, pre, ov = [float(x) / 1000 for x in v[1:6]]
        if cut >= 0: continue
        os.makedirs(os.path.join(d, "takes", str(pitch)), exist_ok=True)
        shutil.copy(os.path.join(src, sub, f), os.path.join(d, "takes", str(pitch), f))
        ini, fin = split(syl)
        takes["%d/%s" % (pitch, syl)] = dict(file="%d/%s" % (pitch, f), pitch=pitch, line=syl, syllables=[syl],
                                              segments=[dict(syl=syl, ini=ini, fin=fin, start=off, vowel=off + pre, end=off - cut)])
write_json(os.path.join(d, "takes.json"), takes)
print("%s: %d 个字" % (d, len(takes)))
