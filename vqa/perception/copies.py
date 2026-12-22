"""Suspected copies: one physical sign listed twice by perception (owner, 2026-12-19, phase54 only).

Live case: P.124a with a time plate was also listed as a second, low-confidence P.124a with no plate and
a box beside the real one. Any one sign is enough to forbid an action, so the copy banned U-turns all day.

`suspected(scene, catalog)` gives the ids of the signs that look like copies: low confidence, the same
catalog row and value as a more confident sign, and a box overlapping that sign's. Two real signs with the
same code stand apart, so their boxes don't overlap and both are kept. Nothing is deleted on this evidence
alone: `Engine.answer(copies=...)` answers without the copies and marks the answer when they would have
changed it (basis `suspected_copy`).

Deterministic, no model call; it reads only the scene (model output). Live switch `suspected_copies`.
"""

from __future__ import annotations

from typing import Any

from vqa.kb import Catalog
from vqa.perception.matching import row_of
from vqa.schemas import Confidence, SceneGraph

BASIS = "suspected_copy"
# The share of the smaller box that the two boxes have in common. The live pair's was about 0.23.
MIN_OVERLAP = 0.15
_RANK = {Confidence.high: 3, Confidence.medium: 2, Confidence.low: 1}


def overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """The intersection over the smaller box's area."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def suspected(scene: SceneGraph, catalog: Catalog) -> list[str]:
    out = []
    for s in scene.signs:
        row = row_of(s.code, catalog)
        if row is None or s.confidence is not Confidence.low or s.position.box is None:
            continue
        if any(o.id != s.id and _RANK[o.confidence] > _RANK[s.confidence] and o.position.box is not None
               and row_of(o.code, catalog) == row and o.value == s.value
               and overlap(s.position.box, o.position.box) >= MIN_OVERLAP for o in scene.signs):
            out.append(s.id)
    return out


def without(scene: SceneGraph, ids: list[str]) -> SceneGraph:
    return scene.model_copy(update={"signs": [s for s in scene.signs if s.id not in ids]}) if ids else scene


def drop_entries(value: Any, ids: list[str]) -> Any:
    """An engine answer's value without the list entries about these signs (an entry with the sign's id, or the id)."""
    if isinstance(value, dict):
        return {k: drop_entries(v, ids) for k, v in value.items()}
    if isinstance(value, list):
        return [drop_entries(v, ids) for v in value
                if (v.get("sign_id") if isinstance(v, dict) else v) not in ids]
    return value


__all__ = ["BASIS", "MIN_OVERLAP", "drop_entries", "overlap", "suspected", "without"]
