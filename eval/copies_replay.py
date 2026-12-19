"""Free replay of the suspected-copy switch (owner, 2026-12-19). No API call.

Stored parses of train_dev, dev2, public_dev52 and public_holdout52 run on their stored scenes (the public
runs' scenes are rebuilt from their own stored replies, cache only) through the engine with phase54's settings,
without and with `suspected_copies`. Prints every same-code pair of overlapping boxes, the copies found and
every changed answer, by question id only. The validation set and the private test are never read.

    .venv/bin/python eval/copies_replay.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUNS = ROOT / "eval" / "runs"
E2E = {"dev": RUNS / "e2e" / "dev_reparse_v18_916b52fcedf2.jsonl",
       "dev2": RUNS / "e2e" / "dev2_reparse_v18_1780bb064874.jsonl"}
PUBLIC = {"public_dev": RUNS / "public_dev52" / "a30895cfad39", "public_holdout": RUNS / "public_holdout52" / "32cf475921a1"}


def _rows(path: Path) -> list[dict]:
    return [r for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
            and "id" in (r := json.loads(line))]


def main() -> None:
    from app.api.profiles import PROFILES
    from eval import gold_signs as gs
    from eval.e2e_public_dev52 import load_public
    from vqa.perception import copies, time_text
    from vqa.pipeline import CacheMissError, Pipeline, PipelineConfig
    from vqa.reasoning.engine import EngineError, _same
    from vqa.schemas import QueryProgram, SceneGraph

    def pipeline(cache_dir=None):
        return Pipeline(PipelineConfig(**PROFILES["phase54"], answer_fallback=False, cache_only=True, cache_dir=cache_dir))

    pipe = pipeline()
    cat, eng = pipe.engine.catalog, pipe.engine
    total = with_copy = changed = 0
    for name, path in {**E2E, **PUBLIC}.items():
        public = name in PUBLIC
        if public:                                   # each public run kept its scenes in its own folder
            pipe = pipeline(path / "scenes")
        images = {q["id"]: gs.image_path(q["image_id"], "public_dev") for q in load_public(name)} if public else {}
        n = missing = 0
        for r in _rows(path / "records.jsonl" if public else path):
            program = ((r.get("trace") or {}).get("parser") or {}).get("program")
            if public:
                try:
                    scene = pipe._perceive(Path(images[r["id"]]))[0].scene
                except CacheMissError:
                    scene = None
            else:
                scene = SceneGraph.model_validate(r["scene"]) if r.get("scene") else None
            if scene is None or not program:
                missing += 1
                continue
            n += 1
            scene, _ = time_text.complete(scene)
            for i, a in enumerate(scene.signs):
                for b in scene.signs[i + 1:]:
                    if (a.code == b.code != "UNKNOWN" and a.position.box and b.position.box
                            and (v := copies.overlap(a.position.box, b.position.box)) > 0):
                        print(f"  pair {name}:{r['id']} {a.id}/{b.id} {a.code} {a.confidence.value}/{b.confidence.value} "
                              f"overlap {v:.2f} plates {len(a.plates)}/{len(b.plates)}")
            found = copies.suspected(scene, cat)
            if not found:
                continue
            with_copy += 1
            q = QueryProgram.model_validate(program)
            try:
                off, on = eng.answer(scene, q), eng.answer(scene, q, copies=found)
            except EngineError as e:
                print(f"  {name}:{r['id']} copies {found}: engine error {e}")
                continue
            marked = copies.BASIS in on.basis
            changed += marked
            state = (f"CHANGED {off.verdict.value} -> {on.verdict.value}" if marked
                     else "same" if _same(off, on) else "same, the copy's own entry dropped")
            print(f"  COPY {name}:{r['id']} {found}: {state}")
        total += n
        print(f"{name}: {n} replayed, {missing} without a stored scene or program")
    print(f"total {total}, questions with a suspected copy {with_copy}, answers changed {changed}")


if __name__ == "__main__":
    main()
