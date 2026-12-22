"""Build the sign-code SFT files for Kaggle from the Roboflow crops (finetune/prepare_crops.py).

Reads data/external/roboflow59_crops/crops.jsonl and writes, next to it, train.jsonl and dev.jsonl
in conversation form: user = [crop image, the question], assistant = the sign code. Every row has
the same question: it lists every code in the data with its Vietnamese name from kb/sign_catalog*
and asks for exactly one code. Image paths are relative to the folder holding the jsonl files, so
the files work wherever the zip is unpacked (on Kaggle: /kaggle/input/<dataset>/).

It then packs crops + train.jsonl + dev.jsonl + meta.json into data/external/kaggle_crops.zip and
checks the zip: every member is one of those files, no member name points into the VLSP dataset,
and no member has the bytes of any file under VLSP2025-MLQA-Natural (sha256 only: no VLSP file is
opened as an image, and private files are only hashed, never named).

It refuses to run unless summary.json allows training (VLSP overlap check and required tests).
Trains nothing. Usage: python finetune/build_crop_sft.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finetune.check_external import catalog_names  # noqa: E402

CROPS = ROOT / "data/external/roboflow59_crops"
ZIP = ROOT / "data/external/kaggle_crops.zip"
VLSP = Path(os.environ.get("VQA_DATASET_DIR", ROOT / "VLSP2025-MLQA-Natural"))
SPLITS = ("train", "dev")
ZIP_TIME = (2026, 1, 1, 0, 0, 0)          # fixed, so a rebuild of the same data gives the same zip

QUESTION_HEAD = ("Ảnh là một biển báo giao thông Việt Nam đã được cắt sát. "
                 "Biển này có mã nào trong danh sách sau?")
QUESTION_TAIL = ("Chỉ trả lời đúng một mã trong danh sách trên, viết y như trong danh sách "
                 "(ví dụ: P.102). Không giải thích, không viết thêm gì khác.")


def code_key(code: str):
    """P.103a < P.103b < P.104: sort by family letters, number, then variant letter."""
    fam, _, rest = code.partition(".")
    num = "".join(ch for ch in rest if ch.isdigit())
    return fam, int(num or 0), rest[len(num):]


def question(codes: list[str], names: dict[str, str]) -> str:
    lines = [f"- {c}: {names[c]}" for c in codes]
    return "\n".join([QUESTION_HEAD, *lines, QUESTION_TAIL])


def conversation(row: dict, text: str) -> dict:
    image = "crops/" + row["crop"].split("crops/", 1)[1]        # relative to the jsonl folder
    return {
        "id": Path(row["crop"]).stem,
        "image": image,
        "code": row["code"],
        "video": row["video"],
        "group": row["group"],
        "split": row["split"],
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": text}]},
            {"role": "assistant", "content": [{"type": "text", "text": row["code"]}]},
        ],
    }


def allowed(summary: dict) -> None:
    if not str(summary.get("status", "")).startswith("ALLOWED"):
        raise SystemExit(f"summary.json does not allow training: {summary.get('status')!r}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def vlsp_hashes() -> set[str]:
    """sha256 of every file under the VLSP folder. Bytes only: nothing is decoded or named."""
    if not VLSP.is_dir():
        raise SystemExit(f"VLSP folder missing ({VLSP}): the zip cannot be checked against it")
    out = set()
    for p in VLSP.rglob("*"):
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            out.add(h.hexdigest())
    return out


def check_zip(path: Path, expected: set[str], vlsp: set[str]) -> dict:
    """Members are exactly the expected files; none is named after or equal to a VLSP file."""
    with zipfile.ZipFile(path) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        bad_name = [n for n in names if "vlsp" in n.lower() or "mlqa" in n.lower()
                    or n.startswith(("/", "..")) or ".." in n.split("/")]
        same = sum(sha256(z.read(n)) in vlsp for n in names)
    problems = []
    if set(names) != expected or len(names) != len(set(names)):
        problems.append(f"members differ from the expected files "
                        f"(extra {len(set(names) - expected)}, missing {len(expected - set(names))})")
    if bad_name:
        problems.append(f"{len(bad_name)} member names point outside or into VLSP: {bad_name[:5]}")
    if same:
        problems.append(f"{same} members have the bytes of a VLSP file")
    if problems:
        raise SystemExit("zip check failed: " + "; ".join(problems))
    return {"members": len(names), "vlsp_files_hashed": len(vlsp), "members_matching_vlsp": 0,
            "member_names_into_vlsp": 0}


def main() -> None:
    summary = json.loads((CROPS / "summary.json").read_text(encoding="utf-8"))
    allowed(summary)
    rows = [json.loads(line) for line in (CROPS / "crops.jsonl").read_text(encoding="utf-8").splitlines()]
    catalog = catalog_names()
    codes = sorted({r["code"] for r in rows}, key=code_key)
    unknown = [c for c in codes if c not in catalog]
    if unknown:
        raise SystemExit(f"codes not in the catalog: {unknown}")
    names = {c: catalog[c][1] for c in codes}
    text = question(codes, names)

    out = {s: [conversation(r, text) for r in rows if r["split"] == s] for s in SPLITS}
    if sum(map(len, out.values())) != len(rows):
        raise SystemExit("crops.jsonl has rows outside train/dev")
    for s in SPLITS:
        missing = [c["image"] for c in out[s] if not (CROPS / c["image"]).is_file()]
        if missing:
            raise SystemExit(f"{len(missing)} {s} crops missing on disk, e.g. {missing[:3]}")
        (CROPS / f"{s}.jsonl").write_text(
            "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out[s]), encoding="utf-8")

    measurable = [c["code"] for c in summary["classes"] if c["crops_dev"] and c["videos_dev"]]
    shared = Counter(names.values())
    meta = {
        "source": "Roboflow 'Vietnam-Traffic-Sign-Detection' v1 (License: Public Domain), "
                  "crops made by finetune/prepare_crops.py",
        "status": summary["status"],
        "question": text,
        "codes": codes,
        "names_vi": names,
        "codes_sharing_a_name": sorted([c for c in codes if shared[names[c]] > 1], key=code_key),
        "measurable_codes": sorted(measurable, key=code_key),
        "not_measurable_codes": sorted(set(codes) - set(measurable), key=code_key),
        "counts": {s: len(out[s]) for s in SPLITS},
        "per_code": {c: {s: sum(r["code"] == c for r in out[s]) for s in SPLITS} for c in codes},
    }
    (CROPS / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    files = ["train.jsonl", "dev.jsonl", "meta.json"] + sorted(c["image"] for s in SPLITS for c in out[s])
    tmp = ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        for name in files:
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED if name.endswith(".jpg") else zipfile.ZIP_DEFLATED
            z.writestr(info, (CROPS / name).read_bytes())
    report = check_zip(tmp, set(files), vlsp_hashes())
    tmp.replace(ZIP)

    print(f"train {meta['counts']['train']}, dev {meta['counts']['dev']}, codes {len(codes)} "
          f"(measurable {len(measurable)})")
    print(f"question: {len(text)} characters, {len(codes)} codes listed")
    print(f"codes sharing a catalog name: {meta['codes_sharing_a_name']}")
    print(f"zip: {ZIP.relative_to(ROOT)} {ZIP.stat().st_size / 2**20:.1f} MB, {report['members']} files; "
          f"checked against {report['vlsp_files_hashed']} VLSP files: 0 equal, 0 named")


if __name__ == "__main__":
    main()
