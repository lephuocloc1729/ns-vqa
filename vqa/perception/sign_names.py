"""Joining a second model's sign names to a scene (docs/plans/finetune-perception-joined.md).

The fine-tuned 9B only names round and triangular signs; the scene's own model also reads numbers, plates, lanes and
boards. `join` puts the 9B's names into the scene:

1. a sign both name the same stays as it is;
2. a sign named differently but with the same shape and colours takes the 9B's name and keeps its number, plates and lane.
   When the scene's model read a number that the 9B's name gives no meaning to (km/h, tonnes, metres), its own name stays;
3. a sign only the 9B saw is added, without number, plates or side;
4. everything else stays.

It decides nothing about the law: the rules read the joined scene like any other.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from vqa.schemas import SceneGraph, Sign


def expand(code: str) -> set[str]:
    """W.203(a,b,c) -> W.203a, W.203b, W.203c."""
    m = re.fullmatch(r"([A-Z]+\.\d+)\(([a-z,]+)\)", code)
    return {m[1] + x for x in m[2].split(",")} if m else {code}


def _row(code: str, catalog: Any) -> Any:
    try:
        return catalog.get(code)
    except KeyError:
        return None


def _text(x: Any) -> str | None:
    return None if x is None else str(getattr(x, "value", x))


def look(code: str, catalog: Any, sign: Sign | None = None) -> tuple | None:
    """(shape, border, background) from the catalog; for a sign the scene's model couldn't name, as it saw it."""
    row = _row(code, catalog)
    v = row.visual if row is not None else sign
    return None if v is None or v.shape is None else (_text(v.shape), _text(v.border), _text(v.background))


def number_kind(code: str, catalog: Any) -> str | None:
    """What the number on the sign means, or None when the rules read none from it."""
    row = _row(code, catalog)
    e = row.effect if row is not None else None
    if e is None:
        return None
    if e.value:
        return _text(e.value.attr)
    return "speed" if e.max_speed or e.min_speed else None


def join(scene: SceneGraph, named: Iterable[str], listed: set[str], catalog: Any) -> tuple[SceneGraph, dict[str, int]]:
    """The scene with the second model's names (codes from `listed`; others are ignored), and what changed."""
    rest = [c for c in named if c in listed]
    signs, open_ = list(scene.signs), []
    for k, s in enumerate(signs):
        codes = expand(s.code)
        if codes & listed:
            hit = next((c for c in rest if c in codes), None)
            if hit is not None:
                rest.remove(hit)
                continue
        elif _row(s.code, catalog) is not None:
            continue                                           # a sign the 9B wasn't taught, e.g. a board
        open_.append(k)
    renamed = 0
    for k in open_:
        s = signs[k]
        seen = look(s.code, catalog, s)
        hit = next((c for c in rest if seen is not None and look(c, catalog) == seen), None)
        if hit is None:
            continue
        rest.remove(hit)                                       # the same sign, whichever name it keeps
        if s.value is None or number_kind(hit, catalog) == number_kind(s.code, catalog):
            signs[k] = s.model_copy(update={"code": hit, "alternatives": []})
            renamed += 1
    used, n = {s.id for s in signs} | {v.id for v in scene.vehicles}, 0
    for c in rest:
        n += 1
        while f"n{n}" in used:
            n += 1
        v = _row(c, catalog).visual
        signs.append(Sign(id=f"n{n}", code=c, shape=v.shape, border=v.border, background=v.background))
    out = scene.model_copy(update={"signs": signs}) if renamed or rest else scene
    return out, {"renamed": renamed, "added": len(rest)}
