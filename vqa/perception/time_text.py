"""Time windows a plate's own text shows but the scene reading left out (owner, 2026-12-08).

Photo B's plate was read as text "6:00- 8:30 16:00-20:" with one window, 6:00-8:30: the second line is cut
off at the photo's edge, and a truck at 17:00 was told "Được". Here every "start-end" pair in a time plate's
text becomes a window, and an end whose minutes are cut off ("20:", "20") is taken as the whole hour (20:00),
a guess the answer marks with basis `completed_time_window`. A pair with no end hour ("16:00-") is left alone.

Deterministic, no model call; it reads only the scene (model output). Live switch `complete_time_windows`.
"""

from __future__ import annotations

import re
from typing import Any

from vqa.schemas import PlateKind, SceneGraph, TimeWindow

# start: an hour with ":", "h" or "g" (and its minutes, if any); end: an hour, then optionally ":"/"h"/"g"
# and minutes. "3-5 tấn" or "ngày 15-20" have no time mark on the start, so they are not pairs.
_PAIR = re.compile(r"(?<![\d.,])(\d{1,2})\s*[:hHgG]\s*(\d{2})?\s*[-–—]\s*(\d{1,2})(?:\s*([:hHgG])\s*(\d{2})?)?"
                   r"(?![\d]|[.,]\d)")
BASIS = "completed_time_window"


def pairs(text: str) -> list[tuple[TimeWindow, bool]]:
    """The windows written in a plate's text, each with whether its end minutes were guessed."""
    out: list[tuple[TimeWindow, bool]] = []
    for m in _PAIR.finditer(text or ""):
        sh, sm, eh, mark, em = m.groups()
        guessed = em is None and mark in (":", None)  # "20:" or "20": no minutes, taken as ":00"
        if int(sh) > 24 or int(eh) > 24 or int(sm or 0) > 59 or int(em or 0) > 59:
            continue
        w = TimeWindow(start=f"{int(sh):02d}:{sm or '00'}", end=f"{int(eh):02d}:{em or '00'}")
        if w.start != w.end:
            out.append((w, guessed))
    return out


def complete(scene: SceneGraph) -> tuple[SceneGraph, list[dict[str, Any]]]:
    """The scene with each time plate's missing windows added, and what was added (for the trace).
    Only S.508 time plates; signs with condition groups are left alone (their windows are paired with
    vehicles in the groups)."""
    added: list[dict[str, Any]] = []
    signs = []
    for s in scene.signs:
        if s.rules:
            signs.append(s)
            continue
        plates = []
        for p in s.plates:
            # S.508 time plates only: a local notice can give different hours to different vehicles
            # (public 0029's board), and merging them into one list would be wrong
            if p.kind is PlateKind.time and p.text:
                have = {(w.start, w.end) for w in p.time_windows}
                new = [(w, g) for w, g in pairs(p.text) if (w.start, w.end) not in have]
                if new:
                    p = p.model_copy(update={"time_windows": [*p.time_windows, *(w for w, _ in new)]})
                    added += [{"sign": s.id, "text": p.text, "window": [w.start, w.end], "guessed_end": g}
                              for w, g in new]
            plates.append(p)
        signs.append(s.model_copy(update={"plates": plates}))
    if not added:
        return scene, []
    return scene.model_copy(update={"signs": signs}), added
