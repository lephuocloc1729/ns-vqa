"""The public test through the running RAG service, one question at a time (2026-12-06).

Checks the demo's configuration (one Qwen3.5-27B server for the captions and the answers,
`service.py`) end to end: each public question is sent to the service's `/answer` endpoint
exactly as the ns-vqa API sends it (the photo and the question), and the reply is recorded.
The questions come from `natural_qa_runner.load_rows`, which drops the reference answers.

    python experiments/service_public/run_public_service.py --out outputs/service_public_27b

Writes predictions.jsonl (id, answer, caption_status, config_version, seconds) and meta.json.
Refuses a non-empty output folder unless --resume. Prints counters only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

from text_based_rag import natural_qa_runner as runner

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--dataset-root", type=Path, default=ROOT / "data/raw/VLSP2025-MLQA-Natural/dataset")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    _, rows = runner.load_rows(a.dataset_root.resolve(), "public_test")
    pred = a.out / "predictions.jsonl"
    if a.out.exists() and any(a.out.iterdir()) and not a.resume:
        raise SystemExit(f"{a.out} is not empty (use a new folder or --resume)")
    a.out.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["id"] for x in pred.read_text().splitlines()} if pred.exists() else set()
    version = requests.get(a.url + "/version", timeout=30).json()
    (a.out / "meta.json").write_text(json.dumps({"what": "public_test through the RAG service, one at a time",
                                                 "service_version": version, "questions": len(rows)},
                                                ensure_ascii=False, indent=1))
    started = time.time()
    for n, row in enumerate(rows, 1):
        if row["id"] in done:
            continue
        t0 = time.time()
        with open(row["image"], "rb") as f:
            r = requests.post(a.url + "/answer", files={"image": (Path(row["image"]).name, f, "image/jpeg")},
                              data={"question": row["question"]}, timeout=(10, 1200))
        r.raise_for_status()
        res = r.json()
        rec = {"id": row["id"], "answer": res.get("answer", ""), "caption_status": res.get("caption_status"),
               "config_version": res.get("config_version"), "seconds": round(time.time() - t0, 2)}
        with pred.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{n}/{len(rows)} {rec['seconds']}s caption={rec['caption_status']} empty={not rec['answer'].strip()}",
              flush=True)
    recs = [json.loads(x) for x in pred.read_text().splitlines()]
    print(json.dumps({"count": len(recs), "unique": len({r['id'] for r in recs}),
                      "empty": sum(not r["answer"].strip() for r in recs),
                      "caption_status": {s: sum(r["caption_status"] == s for r in recs)
                                         for s in {r["caption_status"] for r in recs}},
                      "wall_seconds": round(time.time() - started, 1)}))


if __name__ == "__main__":
    main()
