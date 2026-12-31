"""Scoring and checkpoint choice for the short reading fine-tune (read_ft_v1), fixed before training.

Self-contained so the Kaggle notebook runs this very file: it needs only pydantic and the scene schema
(`vqa/schemas.py`, shipped next to it in the zip as `schemas.py`). A test checks that its plate comparison
gives the same result as Test 3's (`eval/vlsp_test3.plates_right` / `read_plates`).

Per sign (`score_reply`): value right (when the target has a number), plates right (when it has plates:
same kinds, and per kind the same meaning field, as in Test 3), invented (when it has no plate and the
reply lists any), json (the reply holds a JSON object).

Checkpoint (`checkpoint_score`, `choose`):
    S = mean(value_real, plates_real, value_synth, plates_synth) - (invented_real + invented_synth) / 2
Eligible only with invented_real <= INVENT_CAP and json >= JSON_FLOOR on both dev sets. The highest S
among the eligible wins, ties to the earlier checkpoint. If none is eligible, the one with the lowest
invented_real (then the highest S, then the earlier) is reported, marked not eligible; the conditions are
never loosened.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

try:
    from vqa.schemas import Plate, VehicleClass
except ImportError:                      # on Kaggle: schemas.py next to this file
    from schemas import Plate, VehicleClass   # type: ignore[no-redef]

from pydantic import ValidationError

INVENT_CAP = 0.05          # a checkpoint that makes up plates on more than 5% of plate-free real dev signs is out
JSON_FLOOR = 0.98
FORMULA = "mean(value_real, plates_real, value_synth, plates_synth) - (invented_real + invented_synth) / 2"
_CLASSES = {c.value for c in VehicleClass}


def parse_read(text: Any) -> dict | None:
    """The first JSON object in the reply (thinking and code fences removed), or None
    (vqa/perception/direction_b.parse_read)."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"(?s)<think>.*?</think>", "", text).split("</think>")[-1]
    t = re.sub(r"```(?:json)?", "", t)
    start = t.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"\s*\d+(?:[.,]\d+)?\s*", v):
        return float(v.replace(",", "."))
    return None


def norm_text(t: Any) -> str:
    t = unicodedata.normalize("NFC", str(t or "")).upper()
    return re.sub(r"[\s.,:;\-–_/()]+", "", t)


def _vehicles(items: Any) -> Any:
    if not isinstance(items, list):
        return items
    return [{"class": v} if isinstance(v, str) and v in _CLASSES else v for v in items]


def _groups(items: Any) -> Any:
    if not isinstance(items, list):
        return items
    return [{**g, "vehicles": _vehicles(g.get("vehicles", []))} if isinstance(g, dict) else g for g in items]


def read_plates(read: dict | None) -> list:
    """The reply's plates that validate as Plate (vehicles as bare names allowed); others dropped."""
    out = []
    for p in (read or {}).get("plates") or []:
        if not isinstance(p, dict):
            continue
        try:
            out.append(Plate.model_validate({**p, "vehicles": _vehicles(p.get("vehicles", [])),
                                             "rules": _groups(p.get("rules", []))}))
        except ValidationError:
            continue
    return out


def plate_key(kind: str, p: dict) -> Any:
    if kind == "distance":
        return _number(p.get("distance_m"))
    if kind == "time":
        return sorted((w.get("start"), w.get("end")) for w in p.get("time_windows") or [] if isinstance(w, dict))
    if kind in ("vehicle", "exception"):
        return sorted({(v.get("class") if isinstance(v, dict) else v) for v in p.get("vehicles") or []} - {None})
    if kind == "lane":
        return sorted(int(x) for x in p.get("lanes") or [] if str(x).isdigit())
    return norm_text(p.get("text"))


def plates_right(label: list[dict], read: list) -> bool:
    lab = [(p.get("kind"), plate_key(p.get("kind"), p)) for p in label]
    got = [(p.kind.value, plate_key(p.kind.value, p.model_dump(mode="json", by_alias=True))) for p in read]
    if sorted(k for k, _ in lab) != sorted(k for k, _ in got):
        return False
    for kind in {k for k, _ in lab}:
        a = [v for k, v in lab if k == kind]
        b = [v for k, v in got if k == kind]
        if sorted(map(json.dumps, a)) != sorted(map(json.dumps, b)):
            return False
    return True


def score_reply(reply: dict | None, target: dict) -> dict:
    out = {"json": reply is not None}
    if target["value"] is not None:
        v = (reply or {}).get("value")
        n = _number(v)
        out["value"] = n is not None and abs(n - float(target["value"])) < 1e-6
    if target["plates"]:
        out["plates"] = reply is not None and plates_right(target["plates"], read_plates(reply))
    else:
        out["invented"] = bool((reply or {}).get("plates"))      # any plate listed, valid or not
    return out


def share(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize_scores(scored: list[dict]) -> dict:
    return {"n": len(scored), "json": share([s["json"] for s in scored]),
            "value": share([s["value"] for s in scored if "value" in s]),
            "plates": share([s["plates"] for s in scored if "plates" in s]),
            "invented": share([s["invented"] for s in scored if "invented" in s]),
            "value_n": sum("value" in s for s in scored), "plates_n": sum("plates" in s for s in scored),
            "no_plate_n": sum("invented" in s for s in scored)}


def checkpoint_score(real: dict, synth: dict) -> dict:
    parts = [real["value"], real["plates"], synth["value"], synth["plates"]]
    parts = [p for p in parts if p is not None]
    s = (sum(parts) / len(parts) if parts else 0.0) - ((real["invented"] or 0) + (synth["invented"] or 0)) / 2
    eligible = (real["invented"] or 0) <= INVENT_CAP and min(real["json"] or 0, synth["json"] or 0) >= JSON_FLOOR
    return {"score": round(s, 4), "eligible": eligible}


def choose(checkpoints: list[dict]) -> dict:
    """checkpoints: [{"name", "step", "real": summary, "synth": summary}] in training order."""
    for c in checkpoints:
        c.update(checkpoint_score(c["real"], c["synth"]))
    ok = [c for c in checkpoints if c["eligible"]]
    if ok:
        return max(ok, key=lambda c: (c["score"], -c["step"]))
    return min(checkpoints, key=lambda c: (c["real"]["invented"] or 0, -c["score"], c["step"]))
