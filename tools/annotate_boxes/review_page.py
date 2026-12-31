"""Review page for one labelling set's boxes: every box cut out, grouped by code, plus progress per
annotator (pass 1 and pass 2) and agreement on every image labelled under two names.

Run:  python tools/annotate_boxes/review_page.py [--set train_dev|vlsp_train_clean]
- train_dev (default): data/annotations/vlsp_boxes_v1/ -> reports/vlsp_boxes_review.html
- vlsp_train_clean: data/annotations/vlsp_train_boxes_v1/ -> reports/vlsp_train_boxes_review.html
The page is local only (reports/ is gitignored). It shows each crop with CSS from the original image
file in the dataset folder (a relative link), so no VLSP image or crop is copied anywhere.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from urllib.parse import quote

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content  # noqa: E402
import server as S  # noqa: E402

OUT = S.ROOT / "reports/vlsp_boxes_review.html"
OUTS = {"train_dev": OUT, "vlsp_train_clean": S.ROOT / "reports/vlsp_train_boxes_review.html"}
THUMB_H = 110
THUMB_W_MAX = 260


def code_key(code: str):
    fam, _, rest = code.partition(".")
    num = "".join(ch for ch in rest if ch.isdigit())
    return (fam == "", fam, int(num or 0), rest[len(num):])


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def match(boxes_a: list[dict], boxes_b: list[dict], thr: float = 0.5) -> list[tuple[dict, dict]]:
    """Greedy one-to-one matching by IoU, highest first."""
    pairs = sorted(((iou(a["box"], b["box"]), i, j) for i, a in enumerate(boxes_a) for j, b in enumerate(boxes_b)),
                   reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i), used_b.add(j), out.append((boxes_a[i], boxes_b[j]))
    return out


def agreement(records: dict[tuple[str, str], dict], images: list[str] | None = None) -> dict:
    """Pairwise agreement between annotators who marked an image done (pass 1), on `images` or, by
    default, on every image labelled done under at least two names: the shared images of a team, or
    an image one person labelled again under a second name."""
    rows, tot = [], defaultdict(float)
    if images is None:
        images = sorted({i for (i, _), r in records.items() if r.get("done")})
    for img in images:
        done = {a: r for (i, a), r in records.items() if i == img and r.get("done")}
        for a, b in combinations(sorted(done), 2):
            ra, rb = done[a], done[b]
            m = match(ra["boxes"], rb["boxes"])
            na, nb = len(ra["boxes"]), len(rb["boxes"])
            coded = [(x, y) for x, y in m if x["code"] and y["code"] and not x["unreadable"] and not y["unreadable"]]
            same = sum(x["code"] == y["code"] for x, y in coded)
            f1 = 1.0 if na == nb == 0 else 2 * len(m) / (na + nb)
            rows.append({"image": img, "a": a, "b": b, "boxes_a": na, "boxes_b": nb, "matched": len(m),
                         "box_f1": f1, "codes_compared": len(coded), "codes_same": same,
                         "no_signs_same": ra["no_signs"] == rb["no_signs"]})
            tot["pairs"] += 1
            tot["f1"] += f1
            tot["coded"] += len(coded)
            tot["same"] += same
    summary = {"pairs": int(tot["pairs"]),
               "mean_box_f1": tot["f1"] / tot["pairs"] if tot["pairs"] else None,
               "code_agreement": tot["same"] / tot["coded"] if tot["coded"] else None}
    return {"summary": summary, "rows": rows}


def assigned(a: dict, part: str) -> list[str]:
    """The images of a part, shared first; "all" = one person labels every image (shared ones once)."""
    if part == "all":
        return list(dict.fromkeys(a["shared"] + [i for p in a["parts"].values() for i in p]))
    return a["shared"] + a["parts"][part] if part in a["parts"] else []


def thumb(img_url: str, size: tuple[int, int], box: list[int]) -> str:
    x0, y0, x1, y1 = box
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    s = min(THUMB_H / h, THUMB_W_MAX / w)
    return (f'<div class="t" style="width:{w * s:.0f}px;height:{h * s:.0f}px;background-image:url(\'{img_url}\');'
            f'background-size:{size[0] * s:.1f}px {size[1] * s:.1f}px;background-position:{-x0 * s:.1f}px {-y0 * s:.1f}px"></div>')


def _veh(v: dict) -> str:
    conds = ", ".join(f"{c.get('attr')} {content.OP_SYMBOL.get(c.get('op'), c.get('op'))} {c.get('value')}" for c in v.get("conditions") or [])
    return f"{v.get('class', '?')}" + (f" ({conds})" if conds else "")


def _times(ws: list[dict]) -> str:
    return ", ".join(f"{w.get('start', '?')}–{w.get('end', '?')}" for w in ws)


def fields_text(d: dict) -> list[str]:
    """The filled-in fields of a plate or a main sign, one short line each (as typed)."""
    out = []
    if d.get("value") is not None or d.get("unit"):
        out.append(f"value {d.get('value', '?')} {d.get('unit', '')}".strip())
    if d.get("value_unreadable"):
        out.append("value: không đọc được")
    if d.get("time_windows"):
        out.append("giờ " + _times(d["time_windows"]))
    if d.get("days"):
        out.append(f"days {d['days']}")
    if d.get("vehicles"):
        out.append("xe " + "; ".join(_veh(v) for v in d["vehicles"]))
    if d.get("actions"):
        out.append("actions " + ", ".join(d["actions"]))
    if d.get("lanes") and isinstance(d["lanes"][0], dict):
        out += [f"làn {r.get('lane', '?')}: " + ", ".join(x for x in (
            "; ".join(_veh(v) for v in r.get("vehicles") or []), f"max {r['max_speed']}" if r.get("max_speed") else "",
            f"min {r['min_speed']}" if r.get("min_speed") else "", "/".join(r.get("directions") or [])) if x) for r in d["lanes"]]
    elif d.get("lanes"):
        out.append("làn " + ", ".join(map(str, d["lanes"])))
    if d.get("distance_m") is not None:
        out.append(f"distance_m {d['distance_m']}")
    for k, g in enumerate(d.get("rules") or [], 1):
        out.append(f"nhóm {k}: " + " · ".join(x for x in (
            "; ".join(_veh(v) for v in g.get("vehicles") or []) or "mọi xe", _times(g.get("time_windows") or []) or "cả ngày",
            g.get("days") or "", g.get("text") or "") if x))
    return out


def board_text(g: dict) -> list[str]:
    """A guide board's fields, one short line each (as typed)."""
    out = []
    for e in g.get("entries") or []:
        d = e.get("distance_m")
        dist = "" if d in (None, "") else (f" — {d:g} m" if isinstance(d, (int, float)) else f" — {d}")
        arrow = content.ARROWS.get(e.get("direction") or "none", "?")
        out.append(f"{arrow} {e.get('text', '?')}{dist}")
    for s in g.get("speeds") or []:
        out.append(f"tốc độ {s.get('kind', '?')} {s.get('value', '?')}")
    if g.get("route"):
        out.append(f"route {g['route']}")
    for x in g.get("other") or []:
        out.append(f"other: {x}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", dest="set_name", choices=sorted(S.SETS), default="train_dev")
    args = ap.parse_args(argv)
    title, label_dir = S.SETS[args.set_name]
    out = OUTS[args.set_name]
    boxes_file = label_dir / "boxes.jsonl"
    images = S.set_images(args.set_name)
    a = S.assignment(args.set_name, images)
    names = {c["code"]: c["name"] for c in S.catalog()}
    records = {k: r for k, r in S.latest(boxes_file).items() if k[0] in set(images)}
    stray = sorted({i for i, _ in S.latest(boxes_file)} - set(images))
    if stray:
        raise SystemExit(f"{boxes_file} has images outside the {args.set_name} set: {stray[:3]}")
    rel = Path(os.path.relpath(S.TRAIN_IMAGES, out.parent))
    sizes, groups, n = {}, defaultdict(list), 0
    plate_groups: dict[str, list[str]] = defaultdict(list)
    boards: list[str] = []
    plate_codes = {c["code"] for c in S.catalog() if c["group"] == "phu"}
    for (img, who), r in sorted(records.items()):
        if img not in sizes:
            with Image.open(S.TRAIN_IMAGES / f"{img}.jpg") as im:
                sizes[img] = im.size
        url = quote((rel / f"{img}.jpg").as_posix())
        checked = content.check_record(r, plate_codes)["boxes"]
        for k, b in enumerate(r["boxes"]):
            res = checked[k]
            if content.is_board(b.get("code")):
                lines = [html.escape(x) for x in board_text(b.get("guide_board") or {})] or ["<i>chưa điền bảng chỉ dẫn</i>"]
                lines += [f'<span class="e">{html.escape(e["msg"])}</span>' for e in res["errors"] if e["path"].startswith("guide_board")]
                lines += [f'<span class="w">⚠ {html.escape(w["msg"])}</span>' for w in res.get("warnings", [])]
                boards.append(f'<figure class="pl">{thumb(url, sizes[img], b["box"])}<figcaption>{html.escape(img)} · '
                              f'{html.escape(who)} · {res["id"]} {html.escape(b["code"])}<br>{"<br>".join(lines)}</figcaption></figure>')
            for j, pl in enumerate(b.get("plates") or []):
                kind = "~ không đọc được" if pl.get("unreadable") else pl.get("kind") or "~ chưa chọn kind"
                errs = [e["msg"] for e in res["errors"] if e["path"] == f"plates.{j}" or e["path"].startswith(f"plates.{j}.")]
                lines = ([f"không đọc được · kind: {html.escape(pl.get('kind') or 'không rõ')}"] if pl.get("unreadable") else []) + \
                        ([f"<b>{html.escape(pl['code'])}</b>"] if pl.get("code") else []) + \
                        ([f"«{html.escape(pl['text'])}»"] if pl.get("text") else []) + \
                        [html.escape(x) for x in fields_text(pl)] + \
                        [f'<span class="e">{html.escape(e)}</span>' for e in errs]
                plate_groups[kind].append(
                    f'<figure class="pl"><div class="pair">{thumb(url, sizes[img], b["box"])}{thumb(url, sizes[img], pl["box"])}</div>'
                    f'<figcaption>{html.escape(img)} · {html.escape(who)} · {res["id"]} {html.escape(b["code"] or "?")} · phụ {j + 1}'
                    f'<br>{"<br>".join(lines) or "<i>chưa điền</i>"}</figcaption></figure>')
            n += 1
            key = ("~ không rõ" if b["unreadable"] else
                   "~ chưa có mã" if not b["code"] else b["code"])
            flags = " · ".join(x for x in ("biển phụ" if b["aux_plate"] else "",
                                           "không rõ" if b["unreadable"] else "",
                                           "" if r.get("done") else "chưa xong") if x)
            more = fields_text({x: b[x] for x in ("value", "unit", "value_unreadable", "rules", "lanes") if x in b})
            if b.get("local_notice"):
                more.insert(0, f"chữ trên bảng: «{b['local_notice']}»")
            cap = (f"#{n} {html.escape(img)} k{k + 1}<br>{html.escape(who)}"
                   + (f" · {b['code']}" if b["unreadable"] and b["code"] else "")
                   + (f"<br><i>{flags}</i>" if flags else "")
                   + "".join(f"<br>{html.escape(x)}" for x in more)
                   + "".join(f'<br><span class="e">{html.escape(e["msg"])}</span>' for e in res["errors"]
                             if not e["path"].startswith("plates.")))
            groups[key].append(f'<figure>{thumb(url, sizes[img], b["box"])}<figcaption>{cap}</figcaption></figure>')

    people = sorted({w for _, w in records})
    prog = []
    for w in people:
        mine = {i: r for (i, x), r in records.items() if x == w}
        part = next((r.get("part") for r in mine.values() if r.get("part")), "")
        listed = assigned(a, part) or list(mine)
        prog.append(f"<tr><td>{html.escape(w)}</td><td>{html.escape('tất cả' if part == 'all' else part)}</td>"
                    f"<td>{sum(1 for i in listed if mine.get(i, {}).get('done'))}/{len(listed)}</td>"
                    f"<td>{sum(1 for i in listed if mine.get(i, {}).get('content_done'))}/{len(listed)}</td>"
                    f"<td>{sum(len(r['boxes']) for r in mine.values())}</td>"
                    f"<td>{sum(1 for r in mine.values() if r['no_signs'])}</td></tr>")
    not_done = sorted({i for (i, _), r in records.items() if not r.get("done")})
    no_sign = sorted({f"{i} ({w})" for (i, w), r in records.items() if r["no_signs"]})
    ag = agreement(records)
    s = ag["summary"]
    ag_rows = "".join(
        f"<tr><td>{r['image']}{' (chung)' if r['image'] in a['shared'] else ''}</td><td>{html.escape(r['a'])} / {html.escape(r['b'])}</td><td>{r['boxes_a']} / {r['boxes_b']}</td>"
        f"<td>{r['matched']}</td><td>{r['box_f1']:.2f}</td><td>{r['codes_same']}/{r['codes_compared']}</td>"
        f"<td>{'có' if r['no_signs_same'] else 'KHÁC'}</td></tr>" for r in ag["rows"])
    sections = "".join(
        f'<h2 id="{html.escape(k)}">{html.escape(k)} <span>{html.escape(names.get(k, ""))} · {len(v)} khung</span></h2>'
        f'<div class="g">{"".join(v)}</div>'
        for k, v in sorted(groups.items(), key=lambda kv: code_key(kv[0]) if not kv[0].startswith("~") else (True, "~", 0, kv[0])))
    toc = " ".join(f'<a href="#{html.escape(k)}">{html.escape(k)} ({len(v)})</a>' for k, v in
                   sorted(groups.items(), key=lambda kv: code_key(kv[0]) if not kv[0].startswith("~") else (True, "~", 0, kv[0])))
    n_plates = sum(len(v) for v in plate_groups.values())
    plate_sections = "".join(
        f'<h3 id="pl-{html.escape(k)}">{html.escape(k)} <span>{html.escape(content.PLATE_KIND_VI.get(k, ""))} · {len(v)} biển phụ</span></h3>'
        f'<div class="g">{"".join(v)}</div>' for k, v in sorted(plate_groups.items(), key=lambda kv: (kv[0].startswith("~"), kv[0])))
    fmt = lambda v, p=True: "—" if v is None else (f"{v:.1%}" if p else f"{v:.2f}")  # noqa: E731
    page = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Soát khung {html.escape(title)}</title>
<style>body{{font:14px system-ui,sans-serif;margin:16px;color:#1d2433}} h2{{margin:22px 0 6px;font-size:16px;border-bottom:1px solid #ddd}}
h2 span{{font-weight:normal;color:#555;font-size:13px}} .g{{display:flex;flex-wrap:wrap;gap:8px}}
figure{{margin:0;padding:4px;border:1px solid #ddd;border-radius:4px;background:#fafafa}}
figcaption{{font-size:11px;color:#333;max-width:180px}} .t{{background-repeat:no-repeat;border:1px solid #999}}
figure.pl figcaption{{max-width:330px}} .pair{{display:flex;gap:4px;align-items:flex-end}} .e{{color:#c62828;font-weight:600}} .w{{color:#b45309;font-weight:600}}
h3{{font-size:14px;margin:14px 0 4px}} h3 span{{font-weight:normal;color:#555;font-size:12px}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ccc;padding:2px 8px}} .toc a{{margin-right:8px}}</style></head><body>
<h1>Soát khung biển báo, {html.escape(title)}</h1>
<p>{n} khung trên {len({i for i, _ in records})}/{len(images)} ảnh, {len(people)} người gán. Nguồn: {html.escape(boxes_file.relative_to(S.ROOT).as_posix() if boxes_file.is_relative_to(S.ROOT) else str(boxes_file))}
(bản ghi mới nhất cho mỗi ảnh và mỗi người). Ảnh cắt hiển thị trực tiếp từ thư mục dataset, không có bản sao.</p>
<h2>Tiến độ</h2><table><tr><th>Người gán</th><th>Phần</th><th>Xong lượt 1 (khung, mã)</th><th>Xong lượt 2 (nội dung)</th><th>Khung</th><th>Ảnh không có biển</th></tr>{"".join(prog)}</table>
<p>Ảnh chưa xong (ít nhất một người): {", ".join(not_done) or "không có"}<br>Ảnh không có biển: {", ".join(no_sign) or "không có"}</p>
<h2>Độ đồng thuận</h2>
<p>Trên mọi ảnh có ít nhất hai tên gán xong lượt 1: {len(a["shared"])} ảnh chung của nhóm, hoặc ảnh một người gán lại lần 2
dưới tên khác. {s["pairs"]} cặp (ảnh, hai tên). Trung bình F1 khung (IoU ≥ 0,5): {fmt(s["mean_box_f1"], False)};
cùng mã trên các khung khớp: {fmt(s["code_agreement"])}.</p>
<table><tr><th>Ảnh</th><th>Cặp</th><th>Số khung</th><th>Khớp</th><th>F1</th><th>Cùng mã</th><th>"Không có biển" giống</th></tr>{ag_rows}</table>
<h2>Theo mã</h2><p class="toc">{toc}</p>{sections}
<h2>Bảng chỉ dẫn ({len(boards)})</h2>
<p>Khung có mã I./IE.: các dòng (mũi tên, chữ, khoảng cách đã đổi ra mét), đĩa tốc độ, số hiệu đường và chữ khác, như người gán nhập
(GuideBoard, schema 1.3). Dòng vàng là cảnh báo (ví dụ có value trên bảng chỉ dẫn), dòng đỏ là lỗi.</p>
<div class="g">{"".join(boards) or "<p>Chưa có khung bảng chỉ dẫn nào.</p>"}</div>
<h2>Biển phụ ({n_plates}), theo kind</h2>
<p>Mỗi ô: khung biển chính, khung biển phụ, rồi mã, chữ nguyên văn và các trường đã điền (như người gán nhập).
Nhóm "~ không đọc được" là các biển phụ người gán không đọc được (giữ khung và kind nếu có; không nằm trong Sign, xuất riêng trong unreadable_plates).
Dòng đỏ là lỗi khi kiểm tra bằng model Pydantic (vqa/schemas.py).</p>{plate_sections or "<p>Chưa có khung biển phụ nào.</p>"}</body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"{out.relative_to(S.ROOT) if out.is_relative_to(S.ROOT) else out}: {n} khung, {n_plates} biển phụ, {len(groups)} nhóm, {len(people)} người; "
          f"đồng thuận: {s['pairs']} cặp, F1 {fmt(s['mean_box_f1'], False)}, cùng mã {fmt(s['code_agreement'])}")


if __name__ == "__main__":
    main()
