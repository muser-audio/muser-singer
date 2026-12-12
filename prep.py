"""准备录音：从一首歌的工程里取歌词，排成一句一句的，写进歌手目录的 session.json。
用法：python3 prep.py <歌手名> <工程.muser.json> [--pitches G3,B3,D4] [--bpm 76] [--track 歌声]
同一句歌词（唱了两遍的）只录一次。"""
import argparse, os, numpy as np
from common import singer_dir, write_json, read_json, midi_name, name_midi
from score import sung_notes, lyric_lines

ap = argparse.ArgumentParser()
ap.add_argument("singer"); ap.add_argument("project"); ap.add_argument("--pitches"); ap.add_argument("--bpm", type=float, default=76); ap.add_argument("--track"); ap.add_argument("--longest", type=int, default=12, help="一句最多几个字（再长就从中间断开）")
a = ap.parse_args()
notes, proj = sung_notes(a.project, a.track)
seen, rows = set(), []
# 音符上没写汉字的工程：汉字从工程的歌词里按行取（字数对得上才用）
hanzi = ["".join(x.split()) for x in (proj.get("lyrics") or "").splitlines() if x.strip() and not x.strip().startswith("[")]
for li, l in enumerate(lyric_lines(notes, proj, a.longest)):
    if not any(n["text"] for n in l) and li < len(hanzi) and len(hanzi[li]) == len(l):
        for n, ch in zip(l, hanzi[li]): n["text"] = ch
    key = " ".join(n["lyric"] for n in l)
    if key in seen: continue
    seen.add(key); rows.append(dict(id="%s-%03d" % (os.path.basename(a.project).split(".")[0], len(rows) + 1), syllables=[n["lyric"] for n in l], text="".join(n["text"] for n in l),
                     # 升级层（照旋律唱）用：每个字在这一句里第几秒开始、多长、唱哪些音（字内换音的是好几个）；时间从这一句第一个字算起
                     tempo=proj["tempo"], melody=[dict(t=round(n["start"] - l[0]["start"], 4), len=round(n["length"], 4), pitches=[[round(t, 4), p] for t, p in n["pitches"]]) for n in l]))
if a.pitches:
    pitches = [name_midi(x) for x in a.pitches.split(",")]
else:
    # 旋律的低处、中间、高处各一个音高（把音域三等分，取每一份的中间），念的时候就平在这个音上
    ps = sorted(p for n in notes for _, p in n["pitches"]); lo, hi = ps[len(ps) // 20], ps[-1 - len(ps) // 20]
    pitches = sorted({int(round(lo + (hi - lo) * f)) for f in (1 / 6, 1 / 2, 5 / 6)})
d = singer_dir(a.singer)
s = read_json(os.path.join(d, "session.json"), {"lines": []})
have = {" ".join(r["syllables"]) for r in s["lines"]}
s["lines"] += [r for r in rows if " ".join(r["syllables"]) not in have]
for old in s["lines"]:                      # 以前排的句子没有旋律：补上
    for r in rows:
        if r["syllables"] == old["syllables"] and "melody" not in old: old["melody"], old["tempo"] = r["melody"], r["tempo"]
s["bpm"] = a.bpm; s["pitches"] = pitches
write_json(os.path.join(d, "session.json"), s)
n = sum(len(r["syllables"]) for r in s["lines"])
print("%s: %d 句、%d 个字；音高 %s；每分钟 %g 拍（一拍一个字）" % (d, len(s["lines"]), n, " ".join(midi_name(p) for p in pitches), a.bpm))
print("每个音高念一遍约 %.1f 分钟（含每句前的四拍预备）；旋律的音域 %s–%s" % (sum(len(r["syllables"]) + 6 for r in s["lines"]) * 60 / a.bpm / 60, midi_name(min(p for n in notes for _, p in n["pitches"])), midi_name(max(p for n in notes for _, p in n["pitches"]))))
print("下一步：python3 serve.py %s   然后打开 http://127.0.0.1:8770/" % a.singer)
