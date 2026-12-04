"""The scope check (committee Review 3; owner, 2026-12-01; docs/plans/committee-review-3.md part 1).

SignCite answers questions about road photos only. When perception finds no sign, guide board or
signal in a photo, one small extra call asks whether the photo is a road scene at all and, if not,
what it shows ("lớp học"). A photo that is not a road gets one fixed reply for every question
(`not_road_text`), with no rules, no fallback and no verdict.

- **When:** only on a scene with no traffic control (`Engine.has_traffic_control`), so a photo
  with signs never pays for it and its perception is unchanged.
- **Cache:** a region record over the whole image in the scene cache, keyed by image sha256 +
  model + effort + the scope prompt id. Model output only.
- **Failure or doubt:** treated as a road photo (`road_scene: true`), so a real road photo is
  never refused because of an error.
Nothing here decides what is allowed.

**v2 (phase54, live server only; plan part 6):** made on every photo, and it has three outcomes
(`kind`): `road`, `sign_chart` (a printed chart or poster of signs) or `other`. A sign chart's
questions get `CHART_TEXT` unless they don't depend on the photo (`pipeline.photo_independent`). v1 is unchanged:
its `kind` is `road` or `other`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from vqa.llm.client import LLMBadJSON, LLMRefusal, LLMTruncated, parse_json_reply
from vqa.perception.cache import RegionRecord, SceneCache
from vqa.perception.image import PreparedImage

VERSION = "v1"
PROMPTS = Path(__file__).resolve().parents[2] / "prompts" / "scope"
PROMPT_DIR = PROMPTS / VERSION
MAX_PLACE_CHARS = 40
KINDS = ("road", "sign_chart", "other")

NOT_ROAD_TEXT = ("Ảnh này là {place} (không phải cảnh đường giao thông). SignCite chỉ hỗ trợ ảnh có "
                 "đường giao thông hoặc biển báo; hãy gửi ảnh khác.")
NOT_ROAD_TEXT_NO_PLACE = ("Ảnh này không phải cảnh đường giao thông. SignCite chỉ hỗ trợ ảnh có "
                          "đường giao thông hoặc biển báo; hãy gửi ảnh khác.")
CHART_TEXT = ("Ảnh này là bảng tổng hợp biển báo, không phải cảnh đường thực tế. Hệ thống chưa đọc chính xác "
              "được từng biển trên bảng; hãy cắt riêng biển bạn muốn hỏi và gửi lại.")


@lru_cache(maxsize=4)
def config(version: str = VERSION) -> dict[str, Any]:
    return yaml.safe_load((PROMPTS / version / "config.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def system_prompt(version: str = VERSION) -> str:
    return (PROMPTS / version / "spec.md").read_text(encoding="utf-8").strip() + "\n"


def prompt_id(version: str = VERSION) -> str:
    h = hashlib.sha256((system_prompt(version) + "\n--config--\n" + (PROMPTS / version / "config.yaml")
                        .read_text(encoding="utf-8")).encode("utf-8")).hexdigest()
    return f"scope/{version}@{h[:12]}"


def effort_for(model: str, version: str = VERSION) -> str | None:
    return (config(version).get("effort") or {}).get(model)


def not_road_text(place: str | None) -> str:
    return NOT_ROAD_TEXT.format(place=place) if place else NOT_ROAD_TEXT_NO_PLACE


@dataclass
class ScopeResult:
    road_scene: bool = True          # the safe default: a failed or doubtful check is a road
    place: str | None = None
    kind: str = "road"               # road | sign_chart | other (v1: road or other)
    called: bool = False
    cache_hit: bool = False
    ok: bool = False
    cost_usd: float = 0.0
    issues: list[str] = field(default_factory=list)


def read_reply(data: Any) -> tuple[bool, str | None, list[str]]:
    """(road_scene, place, issues). Anything but an explicit `false` is a road scene."""
    if not isinstance(data, dict) or not isinstance(data.get("road_scene"), bool):
        return True, None, ["the reply has no boolean `road_scene`; read as a road scene"]
    place = data.get("place")
    place = " ".join(place.split())[:MAX_PLACE_CHARS] if isinstance(place, str) and place.strip() else None
    return data["road_scene"], place, []


def read_reply_v2(data: Any) -> tuple[str, str | None, list[str]]:
    """(kind, place, issues). Anything but an explicit `sign_chart` or `other` is a road."""
    kind = data.get("scene_kind") if isinstance(data, dict) else None
    if kind not in KINDS:
        return "road", None, ["the reply has no valid `scene_kind`; read as a road"]
    place = data.get("place")
    place = " ".join(place.split())[:MAX_PLACE_CHARS] if isinstance(place, str) and place.strip() else None
    return kind, place, []


def _read(res: ScopeResult, data: Any, version: str) -> None:
    if version == "v1":
        res.road_scene, res.place, res.issues = read_reply(data)
        res.kind = "road" if res.road_scene else "other"
    else:
        res.kind, res.place, res.issues = read_reply_v2(data)
        res.road_scene = res.kind != "other"


def check(img: PreparedImage, *, model: str, client, cache: SceneCache, use_cache: bool = True,
          version: str = VERSION) -> ScopeResult:
    """Is this photo a road scene? From the cache, else one call (no retry: doubt is a road)."""
    res = ScopeResult()
    pid, effort = prompt_id(version), effort_for(model, version)
    w, h = img.original_size
    box = (0, 0, int(w), int(h))
    if use_cache and (rec := cache.get_region(img.sha256, model, effort, pid, box)) is not None:
        res.cache_hit = True
        try:
            _read(res, parse_json_reply(rec.replies[-1]["raw_text"]), version)
            res.ok = True
        except LLMBadJSON as e:
            res.issues.append(f"cached reply is not JSON: {e}")
        return res
    if client is None:
        res.issues.append("no client: the scope check was not made")
        return res
    cfg = config(version)
    user = [img.content_block(), {"type": "text", "text": cfg["user_text"]}]
    res.called = True
    try:
        reply = client.json_reply(system=system_prompt(version), user=user, max_tokens=cfg["max_tokens"],
                                  effort=effort, purpose="scope check")
    except (LLMRefusal, LLMTruncated, LLMBadJSON) as e:
        res.cost_usd += getattr(e, "cost_usd", 0.0)
        res.issues.append(f"scope check failed ({type(e).__name__}); read as a road scene")
        return res
    res.cost_usd += reply.cost_usd
    _read(res, reply.data, version)
    cache.put_region(RegionRecord(img.sha256, model, effort, pid, box, replies=[{
        "pass": "scope", "raw_text": reply.raw_text, "stop_reason": "end_turn", "usage": reply.usage,
        "cost_usd": reply.cost_usd, "request_id": reply.request_id}]))
    res.ok = True
    return res
