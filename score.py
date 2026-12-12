"""从 muser 工程里取唱的那条轨：每个字的拼音、汉字、音高、起点和长度（秒）。只认速度不变、直接写在 clips 里的工程。"""
import json, re, sys

def sung_notes(project_path, track=None):
    p = json.load(open(project_path, encoding="utf-8"))
    spb = 60.0 / p["tempo"]
    best = None
    for t in p["tracks"]:
        if track is not None and t.get("name") != track: continue
        notes = []
        for c in t.get("clips", []):
            for n in c.get("notes", []) or []:
                if n.get("lyric"):
                    notes.append(dict(start=(c.get("start", 0) + n["start"]) * spb, length=n["length"] * spb, pitch=n["pitch"] + int(p.get("transpose", 0)),      # 工程整体移调：谱上的音不变，唱出来的要跟着移
                                      lyric=n["lyric"].strip().lower().split("@")[0], text=n.get("text", "")))
        notes.sort(key=lambda n: n["start"])
        if best is None or len(notes) > len(best): best = notes
    if not best: raise SystemExit("no sung track (notes with lyric) in " + project_path)
    # "+"：接着唱前一个字（一个字几个音）——并进前一个字，记下中途换的音高
    out = []
    for n in best:
        if n["lyric"] == "+" and out:
            s = out[-1]; s["pitches"].append((n["start"] - s["start"], n["pitch"])); s["length"] = n["start"] + n["length"] - s["start"]
        elif re.fullmatch(r"[a-zü]+", n["lyric"]):
            out.append(dict(start=n["start"], length=n["length"], lyric=n["lyric"], text=n["text"], pitches=[(0.0, n["pitch"])]))
    return out, p

def lines(notes, gap=0.6, longest=9):
    """按气口分句：两个字之间空了 gap 秒以上就断；一句最多 longest 个字（太长的从中间断）。"""
    out, cur = [], []
    for i, n in enumerate(notes):
        if cur and (n["start"] - (cur[-1]["start"] + cur[-1]["length"]) > gap or len(cur) >= longest):
            out.append(cur); cur = []
        cur.append(n)
    if cur: out.append(cur)
    return out

def lyric_lines(notes, project, longest=12):
    """照工程里 `lyrics` 的分行来分句（一行一句；太长的行在中间断开）。行数字数对不上就退回按气口分。"""
    text = project.get("lyrics") or ""
    rows = []
    for row in text.splitlines():
        row = re.sub(r"\[[^\]]*\]", "", row)
        han = re.findall(r"[\u4e00-\u9fff]", row)
        if han: rows.append(len(han))
    if not rows or sum(rows) > len(notes): return lines(notes)
    out, i = [], 0
    while i < len(notes):                       # 歌词唱了几遍：一遍一遍套
        for n in rows:
            if i >= len(notes): break
            seg = notes[i:i + n]; i += n
            while len(seg) > longest:
                h = len(seg) // 2; out.append(seg[:h]); seg = seg[h:]
            out.append(seg)
    return out

if __name__ == "__main__":
    notes, proj = sung_notes(sys.argv[1])
    for l in lyric_lines(notes, proj): print(" ".join(n["lyric"] for n in l), "|", "".join(n["text"] for n in l))
