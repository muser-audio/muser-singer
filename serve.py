"""录音用的小网页服务（只在本机）：python3 serve.py <歌手名>，打开 http://127.0.0.1:8770/
页面一句一句提示歌词、给节拍和音高，录下来的每一句存到 <歌手目录>/takes/<音高>/<句子>.wav，时间记在 takes.json。"""
import sys, os, json, http.server, urllib.parse
from common import singer_dir, read_json, write_json, load, take_quality
from guide import make_guide
D = singer_dir(sys.argv[1]); HERE = os.path.dirname(os.path.abspath(__file__))

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype="application/json"):
        if isinstance(body, str): body = body.encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/": return self.send(200, open(os.path.join(HERE, "record.html"), encoding="utf-8").read(), "text/html")
        if u.path == "/session":
            s = read_json(os.path.join(D, "session.json"), {"lines": [], "pitches": [], "bpm": 76})
            tk = read_json(os.path.join(D, "takes.json"), {}); s["done"] = sorted(tk.keys()); s["dir"] = D
            s["quality"] = {k: [v.get("peak"), v.get("snr")] for k, v in tk.items() if "snr" in v}
            return self.send(200, json.dumps(s, ensure_ascii=False))
        if u.path == "/guide":                      # 导唱：共振峰人声照旋律唱这一句（第一次要现算，一两秒）
            q = dict(urllib.parse.parse_qsl(u.query)); s = read_json(os.path.join(D, "session.json"), {"lines": []})
            L = next((l for l in s["lines"] if l["id"] == q["line"]), None)
            if not L or "melody" not in L: return self.send(404, "{}")
            os.makedirs(os.path.join(D, "guides"), exist_ok=True); p = os.path.join(D, "guides", "%s_%+d.wav" % (L["id"], int(q.get("shift", 0))))
            try:
                if not os.path.exists(p): make_guide(L, int(q.get("shift", 0)), p)
            except Exception as e: return self.send(500, json.dumps({"error": str(e)}))
            return self.send(200, open(p, "rb").read(), "audio/wav")
        if u.path.startswith("/take/"):
            p = os.path.join(D, "takes", urllib.parse.unquote(u.path[6:]))
            if os.path.exists(p): return self.send(200, open(p, "rb").read(), "audio/wav")
        self.send(404, "{}")
    def do_POST(self):
        u = urllib.parse.urlparse(self.path); q = dict(urllib.parse.parse_qsl(u.query))
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if u.path == "/save":
            sung = q.get("sung") == "1"; folder = "sung" if sung else q["pitch"]; key = folder + "/" + q["line"]
            rel = os.path.join(folder, q["line"] + ".wav"); p = os.path.join(D, "takes", rel)
            os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(body)
            t = read_json(os.path.join(D, "takes.json"), {})
            # first：第一个字的拍子落在录音的第几秒（照页面的时钟；实际的延迟对齐时再找）
            t[key] = dict(file=rel, line=q["line"], first=float(q["first"]), beat=float(q["beat"]), latency=float(q.get("latency", 0)))
            t[key].update(dict(sung=True, shift=int(q.get("shift", 0))) if sung else dict(pitch=int(q["pitch"])))       # 照旋律唱的：记下整句移了几个半音
            qy = take_quality(load(p)); t[key].update(peak=round(qy["peak"], 3), snr=round(qy["snr"], 1), noise=round(qy["noise"], 1))
            write_json(os.path.join(D, "takes.json"), t)
            return self.send(200, json.dumps(qy))
        self.send(404, "{}")

print("歌手目录：", D); print("打开 http://127.0.0.1:8770/  （Ctrl+C 结束）")
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8770
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
