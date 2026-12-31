"""Export the VLSP train_dev labels as scene graphs, one line per (image, annotator).

    python tools/annotate_boxes/export_signs.py                 # images done in pass 1
    python tools/annotate_boxes/export_signs.py --content-done  # only images done in pass 2 (for stage-2 scoring)
    python tools/annotate_boxes/export_signs.py --all --annotator An

Each label goes through vqa/perception/wire.py (strict mode), as a model's scene reply does, so
every exported sign is a valid `Sign` of vqa/schemas.py: the stage-2 scoring compares these with
the system's `scene.signs`. Per line: image_id, annotator, done, no_signs, signs (by rank, s1 =
highest), unreadable (sign ids drawn as "không rõ"), not_in_catalog (NOT_IN_CATALOG boxes with no text,
exported as signs with code UNKNOWN), local_notices ({id n1.., text, box}: a NOT_IN_CATALOG box with its
text typed is a standalone local notice, not a sign, as prompts/scene/v6/spec.md: never in signs or the
SceneGraph; owner, 2026-12-22, unlike docs/gold_signs_guide.md), ignore_in_scoring ({id, box, why}: the
boxes Test 2's scoring skips, neither right nor wrong), unreadable_plates ({sign, kind, box}: plates that could not be read, kept out of the Sign's
plates; owner, 2026-12-22), guide_boards (one GuideBoard per I / IE box that was filled in, schema 1.3,
checked as a SceneGraph's guide_boards) with guide_board_sign_ids (the box's sign id, same order) and notes (an unreadable value, left out of the sign, as
docs/gold_signs_guide.md asks). `scene` is the image's full SceneGraph (everything but context: signs,
guide_boards, road with markings, vehicles numbered v1.., signals from the "Cả ảnh" form), checked with
SceneGraph.model_validate; `content_done` says whether pass 2 was finished. A label that does not pass
is listed with its errors, never fixed. Nothing is filled in from any model output.

The output holds ids and labels only, no image; by default it goes to the gitignored reports/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import content  # noqa: E402
import server  # noqa: E402

OUT = server.ROOT / "reports" / "vlsp_boxes_v1_signs.jsonl"


def export(records: list[dict], plate_codes: set[str] | None = None) -> list[dict]:
    from vqa.kb import load_catalog

    catalog = load_catalog()
    if plate_codes is None:
        plate_codes = {c["code"] for c in server.catalog() if c["group"] == "phu"}
    return [content.export_signs(r, catalog, plate_codes) for r in records]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all", action="store_true", help="also images not marked done")
    ap.add_argument("--content-done", action="store_true", help="only images done in pass 2 (content)")
    ap.add_argument("--annotator", help="only this annotator")
    ap.add_argument("--boxes", type=Path, default=server.BOXES)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    records = [r for (img, who), r in sorted(server.latest(args.boxes).items())
               if (args.all or r.get("done")) and (not args.content_done or r.get("content_done"))
               and (not args.annotator or who == args.annotator)]
    rows = export(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    bad = [r for r in rows if not r["ok"]]
    n_signs = sum(len(r.get("signs", [])) for r in rows)
    n_plates = sum(len(s["plates"]) for r in rows for s in r.get("signs", []))
    n_unr = sum(len(r.get("unreadable_plates", [])) for r in rows)
    n_notice = sum(len(r.get("local_notices", [])) for r in rows)
    print(f"{args.out}: {len(rows)} ảnh, {n_signs} biển, {n_plates} biển phụ, {n_unr} biển phụ không đọc được, "
          f"{n_notice} chữ trên bảng NOT_IN_CATALOG, {sum(len(r.get('guide_boards', [])) for r in rows)} bảng chỉ dẫn; "
          f"{sum(1 for r in rows if r.get('content_done'))} ảnh xong lượt 2; {len(bad)} bản ghi lỗi")
    for r in bad:
        print(f"  {r['image_id']} ({r['annotator']}): " + "; ".join(e["msg"] for e in r["errors"][:5]))


if __name__ == "__main__":
    main()
