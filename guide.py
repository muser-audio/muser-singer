"""导唱：用 muser 自带的共振峰人声把一句歌词照旋律唱出来（新用户还没有自己的模型，只能靠它）。
make_guide(line, shift, out_wav) → 第一个字的拍点在 wav 里第几秒。"""
import json, os, subprocess, tempfile, numpy as np

def voice_for(pitches):
    m = float(np.median(pitches))
    return "yinse.voice.soprano" if m >= 67 else "yinse.voice.alto" if m >= 60 else "yinse.voice.tenor" if m >= 50 else "yinse.voice.bass"

def make_guide(line, shift, out_wav):
    tempo = line["tempo"]; spb = 60.0 / tempo; pre = 2.0       # 前面空两拍：辅音要抢在拍子前面
    notes = []; allp = []
    for syl, m in zip(line["syllables"], line["melody"]):
        ps = m["pitches"]
        for j, (t, p) in enumerate(ps):
            end = ps[j + 1][0] if j + 1 < len(ps) else m["len"]
            notes.append(dict(start=pre + (m["t"] + t) / spb, length=max(0.05, (end - t) / spb), pitch=int(p + shift), lyric=syl if j == 0 else "+", velocity=0.8)); allp.append(p + shift)
    total = pre + (line["melody"][-1]["t"] + line["melody"][-1]["len"]) / spb + 2
    proj = dict(name="guide", tempo=tempo, tracks=[dict(name="guide", instrument=voice_for(allp), clips=[dict(start=0, length=total, notes=notes)])])
    with tempfile.TemporaryDirectory() as td:
        pj = os.path.join(td, "g.muser.json"); json.dump(proj, open(pj, "w"), ensure_ascii=False)
        r = subprocess.run(["muser", "render", pj, "-o", out_wav], capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError(r.stderr[-400:] or r.stdout[-400:])
    return pre * spb

if __name__ == "__main__":
    import sys; from common import singer_dir, read_json
    d = singer_dir(sys.argv[1]); s = read_json(os.path.join(d, "session.json")); i = int(sys.argv[2]); print(make_guide(s["lines"][i], int(sys.argv[3]) if len(sys.argv) > 3 else 0, "/tmp/research/singer-test/guide_%d.wav" % i))
