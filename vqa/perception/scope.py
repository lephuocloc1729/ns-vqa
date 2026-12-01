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
PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts" / "scope" / VERSION
MAX_PLACE_CHARS = 40

NOT_ROAD_TEXT = ("Ảnh này là {place} (không phải cảnh đường giao thông). SignCite chỉ hỗ trợ ảnh có "
                 "đường giao thông hoặc biển báo; hãy gửi ảnh khác.")
NOT_ROAD_TEXT_NO_PLACE = ("Ảnh này không phải cảnh đường giao thông. SignCite chỉ hỗ trợ ảnh có "
                          "đường giao thông hoặc biển báo; hãy gửi ảnh khác.")


@lru_cache(maxsize=1)
def config() -> dict[str, Any]:
    return yaml.safe_load((PROMPT_DIR / "config.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def system_prompt() -> str:
    return (PROMPT_DIR / "spec.md").read_text(encoding="utf-8").strip() + "\n"


def prompt_id() -> str:
    h = hashlib.sha256((system_prompt() + "\n--config--\n" + (PROMPT_DIR / "config.yaml")
                        .read_text(encoding="utf-8")).encode("utf-8")).hexdigest()
    return f"scope/{VERSION}@{h[:12]}"


def effort_for(model: str) -> str | None:
    return (config().get("effort") or {}).get(model)


def not_road_text(place: str | None) -> str:
    return NOT_ROAD_TEXT.format(place=place) if place else NOT_ROAD_TEXT_NO_PLACE


@dataclass
class ScopeResult:
    road_scene: bool = True          # the safe default: a failed or doubtful check is a road
    place: str | None = None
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


def check(img: PreparedImage, *, model: str, client, cache: SceneCache, use_cache: bool = True) -> ScopeResult:
    """Is this photo a road scene? From the cache, else one call (no retry: doubt is a road)."""
    res = ScopeResult()
    pid, effort = prompt_id(), effort_for(model)
    w, h = img.original_size
    box = (0, 0, int(w), int(h))
    if use_cache and (rec := cache.get_region(img.sha256, model, effort, pid, box)) is not None:
        res.cache_hit = True
        try:
            res.road_scene, res.place, res.issues = read_reply(parse_json_reply(rec.replies[-1]["raw_text"]))
            res.ok = True
        except LLMBadJSON as e:
            res.issues.append(f"cached reply is not JSON: {e}")
        return res
    if client is None:
        res.issues.append("no client: the scope check was not made")
        return res
    cfg = config()
    user = [img.content_block(), {"type": "text", "text": cfg["user_text"]}]
    res.called = True
    try:
        reply = client.json_reply(system=system_prompt(), user=user, max_tokens=cfg["max_tokens"],
                                  effort=effort, purpose="scope check")
    except (LLMRefusal, LLMTruncated, LLMBadJSON) as e:
        res.cost_usd += getattr(e, "cost_usd", 0.0)
        res.issues.append(f"scope check failed ({type(e).__name__}); read as a road scene")
        return res
    res.cost_usd += reply.cost_usd
    res.road_scene, res.place, res.issues = read_reply(reply.data)
    cache.put_region(RegionRecord(img.sha256, model, effort, pid, box, replies=[{
        "pass": "scope", "raw_text": reply.raw_text, "stop_reason": "end_turn", "usage": reply.usage,
        "cost_usd": reply.cost_usd, "request_id": reply.request_id}]))
    res.ok = True
    return res
