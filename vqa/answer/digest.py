"""The proof digest: what the answer writer sees, and what the guard checks against
(docs/plans/phase-4.md, item 1; DESIGN.md, "Grounded answer generation").

The engine's Answer carries a proof tree of raw Prolog goals. The writer needs
something small and readable, so the digest keeps:

- the verdict and the value;
- the signs the answer rests on (id, code, Vietnamese name, value, plate texts);
- the rules that fired (`cite` nodes), each with its source article;
- the reasons (sign, truth, the check that decided it);
- the citations, the uncertain signs, the note and the basis.

It is built from the Answer and the scene graph only (no image, no gold). The
guard allows a sign code or a number in the answer text only if it occurs in the
digest or in the question.
"""

from __future__ import annotations

import json
import re
from typing import Any

from vqa.kb import Catalog, load_catalog
from vqa.reasoning.explain import walk
from vqa.schemas import Answer, SceneGraph


def _sign_ids_in(value: Any) -> list[str]:
    """Sign ids named inside an Answer value (`sign_id` keys, `signs` / `candidates` lists)."""
    out: list[str] = []

    def visit(v: Any, key: str | None = None) -> None:
        if isinstance(v, dict):
            for k, x in v.items():
                visit(x, k)
        elif isinstance(v, list):
            for x in v:
                visit(x, key)
        elif isinstance(v, str) and key in ("sign_id", "signs", "candidates"):
            out.append(v)

    visit(value)
    return out


def _sign_entry(scene: SceneGraph, sid: str, catalog: Catalog) -> dict[str, Any] | None:
    try:
        s = scene.sign(sid)
    except (KeyError, ValueError, StopIteration):
        return None
    if s is None:
        return None
    known = catalog.has(s.code)
    entry: dict[str, Any] = {"id": s.id, "code": catalog.get(s.code).code if known else s.code,
                             "readable": known}
    if known:
        entry["name_vi"] = catalog.get(s.code).name_vi
    if s.value is not None:
        entry["value"] = s.value
        if s.unit:
            entry["unit"] = s.unit
    plates = [p.text for p in s.plates if getattr(p, "text", None)]
    if plates:
        entry["plates"] = plates
    if s.lanes:
        entry["lane_board"] = [ln.model_dump(mode="json", exclude_none=True) for ln in s.lanes]
    return entry


_OPEN_CHECKS = re.compile(r"checks_truth\(\[([^\]]*)\],unknown\)")

_ASSESSED = re.compile(r"assess\([^,]+,[^,]+,\[(.*)\],veh\((\w+),")
_SPEC_CLASS = re.compile(r"spec\((\w+),")


def _kind_open(proof: Any, parents: dict[str, str]) -> bool:
    """Whether the vehicle asked about is broader than every class the sign addresses (a "xe" or an
    "ô tô" against a truck ban), so its kind, not its weight, is the first fact missing."""
    for n in walk(proof):
        if n.goal and (m := _ASSESSED.match(n.goal)):
            asked, specs = m.group(2), _SPEC_CLASS.findall(m.group(1))

            def within(c: str, target: str) -> bool:
                seen = set()
                while c not in seen:
                    if c == target:
                        return True
                    seen.add(c)
                    c = parents.get(c, c)
                return False

            return bool(specs) and not any(within(asked, t) for t in specs)
    return False


def _open_fact(scene: SceneGraph | None, sid: str, checks: list[str], catalog: Catalog) -> dict[str, Any]:
    """What a sign with open checks says about them, from the scene and the catalog: its time windows,
    its day parity, its limit (attribute, comparison, number), for the undecided reply's wording."""
    fact: dict[str, Any] = {"id": sid, "checks": checks}
    try:
        s = scene.sign(sid) if scene is not None else None
    except (KeyError, ValueError, StopIteration):
        s = None
    if s is None:
        return fact
    row = catalog.get(s.code) if catalog.has(s.code) else None
    fact["code"] = row.code if row else s.code
    windows: list[list[str]] = []
    days = None
    for p in s.plates:
        for w in p.time_windows:
            if [w.start, w.end] not in windows:
                windows.append([w.start, w.end])
        days = days or (p.days.value if p.days else None)
    for g in s.rules:
        for w in g.time_windows:
            if [w.start, w.end] not in windows:
                windows.append([w.start, w.end])
        days = days or (g.days.value if g.days else None)
    if row is not None and row.effect.days and not days:
        days = row.effect.days.value
    if windows:
        fact["windows"] = windows
    if days:
        fact["days"] = days
    if row is not None and row.effect.value is not None and s.value is not None:
        fact["limit"] = {"attr": row.effect.value.attr.value, "op": row.effect.value.op.value,
                         "value": s.value, "unit": s.unit or row.effect.value.unit}
    return fact


def build(answer: Answer, scene: SceneGraph | None, catalog: Catalog | None = None, *,
          with_open_checks: bool = False, action: str | None = None,
          parents: dict[str, str] | None = None) -> dict[str, Any]:
    """The digest of one engine answer, as a JSON-ready dict. `with_open_checks` adds the checks each
    sign left open, for the template's undecided reply only: the writer's digest stays as it was.
    `parents` (the vehicle hierarchy, class -> parent) lets it tell when the vehicle's kind is open."""
    catalog = catalog or load_catalog()
    ids: list[str] = []
    for r in answer.reasons:
        if r.sign_id and r.sign_id not in ids:
            ids.append(r.sign_id)
    for sid in [*answer.uncertain_signs, *_sign_ids_in(answer.value)]:
        if sid not in ids:
            ids.append(sid)
    signs = []
    if scene is not None:
        for sid in ids:
            if (e := _sign_entry(scene, sid, catalog)) is not None:
                signs.append(e)

    rules: dict[str, dict[str, Any]] = {}
    for r in answer.reasons:
        if r.proof is None:
            continue
        for n in walk(r.proof):
            if n.type == "cite" and n.rule and n.rule not in rules:
                rules[n.rule] = {"rule": n.rule,
                                 **({"source": f"{n.source.law_id} {n.source.article_id}"}
                                    if n.source else {})}

    # owner, 2026-12-04: the checks a sign left open (truth unknown), named by the rules' own
    # checks_truth([vehicle-true, time-unknown, ...], unknown) step, so an undecided answer can say
    # which fact is missing (the time, the day, the vehicle's weight or kind, the lane)
    open_checks: dict[str, list[str]] = {}
    kind_open: set[str] = set()
    for r in answer.reasons:
        if r.proof is None or r.truth != "unknown" or not r.sign_id:
            continue
        if parents and _kind_open(r.proof, parents):
            kind_open.add(r.sign_id)
        for n in walk(r.proof):
            if n.goal and (m := _OPEN_CHECKS.match(n.goal)):
                for name in (x.split("-")[0] for x in m.group(1).split(",") if x.endswith("-unknown")):
                    if name not in open_checks.setdefault(r.sign_id, []):
                        open_checks[r.sign_id].append(name)

    reasons = []
    for r in answer.reasons:
        item = {"sign_id": r.sign_id, "truth": r.truth, "detail": r.detail}
        item = {k: v for k, v in item.items() if v is not None}
        if item not in reasons:
            reasons.append(item)

    out: dict[str, Any] = {
        "verdict": answer.verdict.value,
        "value": answer.value,
        "signs": signs,
        "rules": list(rules.values()),
        "reasons": reasons,
        "citations": [f"{c.law_id} {c.article_id}" for c in answer.citations],
    }
    if with_open_checks and open_checks:
        out["open_checks"] = open_checks
        out["open_facts"] = [_open_fact(scene, sid, checks, catalog) for sid, checks in open_checks.items()]
        for f in out["open_facts"]:
            if f["id"] in kind_open and "vehicle" in f["checks"]:
                f["kind_open"] = True
        if action:
            out["asked_action"] = action
    if answer.uncertain_signs:
        out["uncertain_signs"] = list(answer.uncertain_signs)
    if answer.note:
        out["note"] = answer.note
    if answer.basis:
        out["basis"] = list(answer.basis)
    if scene is not None:
        out["signs_in_scene"] = len(scene.signs)
    return out


def to_text(digest: dict[str, Any]) -> str:
    """The digest as the writer sees it (compact JSON, Vietnamese kept as is)."""
    return json.dumps(digest, ensure_ascii=False, separators=(",", ":"), default=str)
