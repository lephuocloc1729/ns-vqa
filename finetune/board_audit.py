"""Check by eye whether Roboflow YOLO training frames hold guide boards or lane boards nobody boxed.

Test 2 (2026-12-23): the one-class detector found 1/33 guide boards and 0/6 lane boards on VLSP
train_dev. Hypothesis: Roboflow frames show such boards without a box, so YOLO learnt them as
background. The owner checks a sample by eye; no model labels or sorts the images.

    python finetune/board_audit.py serve      # local page, http://127.0.0.1:8766
    python finetune/board_audit.py summary    # share of frames with an unboxed board, estimate for all train

The sample: 200 TRAIN frames of data/external/roboflow59_yolo (kind "frame", split "train"), seed
fixed, spread over the videos (one frame from each video in a shuffled order, then a second round,
and so on), shown in a shuffled order. The page shows each frame with its existing boxes and three
buttons. Each click appends {"image", "choice"} to data/annotations/roboflow_board_audit_v1.jsonl;
the last line per image wins, nothing is overwritten. The page and the summary go to
reports/roboflow_board_audit/ (gitignored).

Roboflow's set is public domain (data/external/roboflow59_yolo/stats.json); no VLSP file is read.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
YOLO = ROOT / "data" / "external" / "roboflow59_yolo"
RESULTS = ROOT / "data" / "annotations" / "roboflow_board_audit_v1.jsonl"
OUT = ROOT / "reports" / "roboflow_board_audit"
HOST = "127.0.0.1"          # loopback only
SEED = 20261223
N = 200
CHOICES = {"unboxed_board": "Có bảng chỉ dẫn/bảng làn KHÔNG được khoanh",
           "none": "Không có",
           "unsure": "Không chắc"}
ID_RE = re.compile(r"[A-Za-z0-9_.\-]{1,200}")
_lock = threading.Lock()


def train_frames(index: Path | None = None) -> list[dict]:
    rows = [json.loads(line) for line in (index or YOLO / "index.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    out = []
    for r in rows:
        if r["split"] == "train" and r["kind"] == "frame":
            out.append({"id": Path(r["image"]).stem, "image": r["image"], "video": r["video"],
                        "size": r["size"], "boxes": r["boxes"]})
    return out


def sample(frames: list[dict], n: int = N, seed: int = SEED) -> list[dict]:
    """Round robin over the videos: every video gives one frame before any gives a second."""
    rng = random.Random(seed)
    by_video: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(frames, key=lambda f: f["id"]):
        by_video[f["video"]].append(f)
    videos = sorted(by_video)
    rng.shuffle(videos)
    for v in videos:
        rng.shuffle(by_video[v])
    picked, depth = [], 0
    while len(picked) < min(n, len(frames)):
        for v in videos:
            if depth < len(by_video[v]) and len(picked) < n:
                picked.append(by_video[v][depth])
        depth += 1
    taken = defaultdict(int)
    for f in picked:
        taken[f["video"]] += 1
    out = [{**f, "video_frames": len(by_video[f["video"]]), "video_sampled": taken[f["video"]]} for f in picked]
    rng.shuffle(out)                        # shown in a shuffled order, not video by video
    return out


def latest(path: Path | None = None) -> dict[str, str]:
    path, out = path or RESULTS, {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["image"]] = r["choice"]
    return out


def clean(body: dict, allowed: set[str]) -> dict:
    image, choice = body.get("image"), body.get("choice")
    if image not in allowed:
        raise ValueError("image not in the sample")
    if choice not in CHOICES:
        raise ValueError("unknown choice")
    return {"image": image, "choice": choice}           # ids and the choice only


def append(record: dict, path: Path | None = None) -> None:
    path = path or RESULTS
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize(picked: list[dict], choices: dict[str, str], total_frames: int, seed: int = SEED,
              rounds: int = 2000) -> dict:
    """Share of sampled frames with an unboxed board, and the estimate for every train frame.

    A frame of video v stands for n_v / k_v frames (n_v train frames in the video, k_v sampled), so
    big videos are not under-counted; the 95% interval is a bootstrap over videos."""
    rows = [(f, choices[f["id"]]) for f in picked if f["id"] in choices]
    counts = {c: sum(ch == c for _, ch in rows) for c in CHOICES}
    decided = [(f, ch) for f, ch in rows if ch != "unsure"]

    def weighted(items):
        w = sum(f["video_frames"] / f["video_sampled"] for f, _ in items)
        y = sum(f["video_frames"] / f["video_sampled"] for f, ch in items if ch == "unboxed_board")
        return y / w if w else None

    def interval(items):
        by_video = defaultdict(list)
        for f, ch in items:
            by_video[f["video"]].append((f, ch))
        vids, rng, est = sorted(by_video), random.Random(seed), []
        if not vids:
            return None
        for _ in range(rounds):
            draw = [x for v in (rng.choice(vids) for _ in vids) for x in by_video[v]]
            r = weighted(draw)
            if r is not None:
                est.append(r)
        est.sort()
        return [round(est[int(0.025 * len(est))], 4), round(est[int(0.975 * len(est)) - 1], 4)]

    plain = counts["unboxed_board"] / len(decided) if decided else None
    w = weighted(decided)
    unsure_as_yes = [(f, "unboxed_board" if ch == "unsure" else ch) for f, ch in rows]
    unsure_as_no = [(f, "none" if ch == "unsure" else ch) for f, ch in rows]
    return {
        "sample": len(picked), "checked": len(rows), "left": len(picked) - len(rows), "counts": counts,
        "share_of_decided": round(plain, 4) if plain is not None else None,
        "weighted_share_of_decided": round(w, 4) if w is not None else None,
        "weighted_95": interval(decided),
        "unsure_as_no_or_yes": [round(x, 4) if x is not None else None
                                for x in (weighted(unsure_as_no), weighted(unsure_as_yes))],
        "train_frames": total_frames,
        "estimated_frames_with_unboxed_board": round(w * total_frames) if w is not None else None,
        "videos_checked": len({f["video"] for f, _ in rows}),
        "videos_with_unboxed_board": len({f["video"] for f, ch in rows if ch == "unboxed_board"}),
        "images_with_unboxed_board": sorted(f["id"] for f, ch in rows if ch == "unboxed_board"),
        "images_unsure": sorted(f["id"] for f, ch in rows if ch == "unsure"),
    }


# ------------------------------------------------------------------ the page
PAGE = """<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>Roboflow: bảng chưa khoanh</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#1d1d1d;color:#eee}
header{display:flex;gap:12px;align-items:center;padding:8px 12px;background:#2a2a2a;flex-wrap:wrap}
#wrap{position:relative;margin:8px auto;width:fit-content}
#img{display:block;max-width:calc(100vw - 24px);max-height:calc(100vh - 140px)}
svg{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
button{font:inherit;padding:8px 14px;border-radius:6px;border:1px solid #555;background:#333;color:#eee;cursor:pointer}
button.on{outline:3px solid #ffd400}
#b1{background:#7a2d00}#b2{background:#1f4d1f}#b3{background:#444}
.muted{color:#aaa}
</style></head><body>
<header>
<button id="prev">◀ (←)</button><span id="pos"></span><button id="next">(→) ▶</button>
<button id="b1">1 · Có bảng chỉ dẫn/bảng làn KHÔNG được khoanh</button>
<button id="b2">2 · Không có</button><button id="b3">3 · Không chắc</button>
<button id="todo">Ảnh chưa xem tiếp theo</button><span id="prog" class="muted"></span>
<label class="muted"><input type="checkbox" id="hide"> ẩn khung (H)</label>
</header>
<div id="wrap"><img id="img" alt=""><svg id="svg"></svg></div>
<p class="muted" style="text-align:center">Khung vàng: biển đã được khoanh trong dữ liệu. Chỉ chọn 1 khi thấy bảng chỉ dẫn
(I., IE.: bảng tên đường, hướng đi, khoảng cách…) hoặc bảng làn (R.411/R.412/R.415) mà KHÔNG có khung vàng.</p>
<script>
let S = [], C = {}, i = 0;
const $ = id => document.getElementById(id), KEYS = ["unboxed_board", "none", "unsure"];
async function boot() {
  S = await (await fetch("/api/sample")).json();
  C = await (await fetch("/api/state")).json();
  const first = S.findIndex(s => !C[s.id]); show(first < 0 ? 0 : first);
}
function show(k) {
  i = Math.max(0, Math.min(S.length - 1, k)); const s = S[i];
  $("img").src = "/img/" + encodeURIComponent(s.id) + ".jpg";
  $("svg").setAttribute("viewBox", `0 0 ${s.size[0]} ${s.size[1]}`);
  $("svg").innerHTML = s.boxes.map(b => `<rect x="${b[0]}" y="${b[1]}" width="${b[2]-b[0]}" height="${b[3]-b[1]}"
     fill="none" stroke="#ffd400" stroke-width="${Math.max(2, s.size[0]/500)}"/>`).join("");
  $("svg").style.display = $("hide").checked ? "none" : "";
  $("pos").textContent = `${i + 1}/${S.length}`;
  KEYS.forEach((key, j) => $("b" + (j + 1)).classList.toggle("on", C[s.id] === key));
  $("prog").textContent = `đã xem ${Object.keys(C).filter(id => S.some(s => s.id === id)).length}/${S.length}`;
}
async function choose(j) {
  const s = S[i], r = await fetch("/api/save", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({image: s.id, choice: KEYS[j]})});
  if (!r.ok) { alert("Không lưu được: " + (await r.text())); return; }
  C[s.id] = KEYS[j]; show(i + 1);
}
$("b1").onclick = () => choose(0); $("b2").onclick = () => choose(1); $("b3").onclick = () => choose(2);
$("prev").onclick = () => show(i - 1); $("next").onclick = () => show(i + 1);
$("todo").onclick = () => { const k = S.findIndex((s, j) => j > i && !C[s.id]); show(k < 0 ? S.findIndex(s => !C[s.id]) : k); };
$("hide").onchange = () => show(i);
document.addEventListener("keydown", e => {
  if (e.key === "1" || e.key === "2" || e.key === "3") choose(+e.key - 1);
  else if (e.key === "ArrowLeft") show(i - 1); else if (e.key === "ArrowRight") show(i + 1);
  else if (e.key === "h" || e.key === "H") { $("hide").checked = !$("hide").checked; show(i); }
});
boot();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    picked: list[dict] = []
    files: dict[str, Path] = {}
    results: Path = RESULTS

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, (OUT / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/sample":
            return self._json([{k: f[k] for k in ("id", "size", "boxes")} for f in self.picked])
        if path == "/api/state":
            return self._json({k: v for k, v in latest(self.results).items() if k in self.files})
        if path.startswith("/img/") and path.endswith(".jpg"):
            image = unquote(path[len("/img/"):-len(".jpg")])
            if not ID_RE.fullmatch(image) or image not in self.files:
                return self._send(403, b"not in the sample", "text/plain")
            return self._send(200, self.files[image].read_bytes(), "image/jpeg")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            return self._send(404, b"not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            record = clean(body, set(self.files))
        except (ValueError, TypeError) as e:
            return self._json({"ok": False, "error": str(e)}, 400)
        append(record, self.results)
        self._json({"ok": True})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("serve", "summary"))
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    frames = train_frames()
    picked = sample(frames)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.json").write_text(json.dumps(
        {"what": "Roboflow YOLO train frames for the board audit; ids only", "seed": SEED, "n": len(picked),
         "train_frames": len(frames), "videos": len({f["video"] for f in frames}),
         "images": [{k: f[k] for k in ("id", "video", "video_frames", "video_sampled")} for f in picked]},
        indent=1) + "\n", encoding="utf-8")
    if args.command == "summary":
        s = summarize(picked, latest(), len(frames))
        (OUT / "summary.json").write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
        print(f"đã xem {s['checked']}/{s['sample']} ảnh: có bảng chưa khoanh {s['counts']['unboxed_board']}, "
              f"không có {s['counts']['none']}, không chắc {s['counts']['unsure']}")
        if s["share_of_decided"] is not None:
            print(f"tỉ lệ (bỏ 'không chắc'): {s['share_of_decided']:.1%}; có trọng số theo video "
                  f"{s['weighted_share_of_decided']:.1%}, 95% {s['weighted_95']}; 'không chắc' tính là không / có: "
                  f"{s['unsure_as_no_or_yes']}")
            print(f"ước lượng cho {s['train_frames']} khung hình train: khoảng {s['estimated_frames_with_unboxed_board']} "
                  f"khung có bảng chưa khoanh; {s['videos_with_unboxed_board']}/{s['videos_checked']} video")
        print(f"-> {OUT / 'summary.json'}")
        return
    (OUT / "index.html").write_text(PAGE, encoding="utf-8")
    Handler.picked = picked
    Handler.files = {f["id"]: YOLO / f["image"] for f in picked}
    missing = [i for i, p in Handler.files.items() if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} sampled images missing, e.g. {missing[:2]}")
    print(f"Trang kiểm tra bảng: http://{HOST}:{args.port}   ({len(picked)} khung hình train; Ctrl+C để dừng)")
    print(f"Kết quả ghi thêm vào: {RESULTS.relative_to(ROOT)}")
    ThreadingHTTPServer((HOST, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
