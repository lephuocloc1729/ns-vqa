"""The pipeline configuration the API runs.

PROFILES holds the frozen settings of each profile, copied from its freeze record.
tests/test_api_profile.py checks that they stay equal to the record, so the API runs
exactly the benchmarked system. Only the answer fallback (excluded from the freeze,
which was run with it off) and the run-specific fields (cache, spend) are set here.
"""

from __future__ import annotations

from typing import Any

from vqa.pipeline import PipelineConfig

from app.api.settings import Settings

PROFILES: dict[str, dict[str, Any]] = {
    # phase52: the system benchmarked on the private test (tag v1.0-benchmark).
    "phase52": {
        "perception_model": "claude-haiku-5-5",
        "scene_version": "v5",
        "scene_fallback": True,
        "parser_model": "claude-sonnet-5-5",
        "parser_effort": "medium",
        "parser_version": "v18",
        "context_year": 2025,
        "writer_version": "v3",
        "answer_fallback_version": "v2",
        "guide_reading": True,
        "reading_policy": "higher_confidence",
        "scene_rerun": False,
    },
}
# phase53 (owner, 2026-12-01; docs/plans/committee-review-3.md part 1): phase52 plus the scope
# check for photos with no sign, board or signal, and the direct "no signs" answer (no fallback).
# Perception, parser and writer are phase52's, so a photo with signs is answered as before.
PROFILES["phase53"] = {**PROFILES["phase52"], "scope_check": True, "no_signs_direct": True}
# system_b (owner, 2026-12-01; docs/plans/committee-review-3.md parts 2-4): the committee's comparison
# system. Same rules, parser prompt, writer prompt and switches as phase53; YOLO26 perception with a
# local vision model reading numbers, and self-hosted models for every other call (VQA_LOCAL_*).
# No Claude call is made. There's no guide-board reading (YOLO reads no boards) and no scene fallback.
PROFILES["system_b"] = {**PROFILES["phase53"], "perception_backend": "yolo", "vision_model": "local",
                        "parser_model": "local", "parser_effort": None, "writer_model": "local",
                        "answer_fallback_model": "local", "guide_reading": False, "scene_fallback": False}


def pipeline_config(settings: Settings) -> PipelineConfig:
    if settings.profile not in PROFILES:
        raise ValueError(f"unknown profile {settings.profile!r}; one of {sorted(PROFILES)}")
    return PipelineConfig(**PROFILES[settings.profile],
                          answer_fallback=settings.answer_fallback != "off",
                          cache_dir=settings.scene_cache, cache_only=False, max_spend=settings.max_spend)
