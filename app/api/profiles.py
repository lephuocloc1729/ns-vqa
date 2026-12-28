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
# phase54 (owner, 2026-12-04; docs/plans/committee-review-3.md part 6; live server only): phase53 with the
# road check on every photo (prompt v2: road, sign_chart or other). A sign chart's driving questions get
# a fixed reply; its sign questions are answered by the rules.
PROFILES["phase54"] = {**PROFILES["phase53"], "scope_always": True, "scope_version": "v6",
                       "sign_meaning_template": True,   # owner, 2026-12-04: "biển gì?" with its plates
                       "unread_plates": True,           # owner, 2026-12-04: an unusable plate -> unknown
                       "ask_missing_fact": True,        # owner, 2026-12-08: ask for the missing fact, no RAG
                       "missing_slot_guard": True,      # owner, 2026-12-08: the parser's missing_slots
                       "complete_time_windows": True,   # owner, 2026-12-08: windows cut off on a plate
                       "suspected_copies": True}        # owner, 2026-12-19: one sign listed twice
# system_b (owner, 2026-12-01; docs/plans/committee-review-3.md parts 2-4): the committee's comparison
# system. Same rules, parser prompt, writer prompt and switches as phase53; YOLO26 perception with a
# local vision model reading numbers, and self-hosted models for every other call (VQA_LOCAL_*).
# No Claude call is made. There's no guide-board reading (YOLO reads no boards) and no scene fallback.
PROFILES["system_b"] = {**PROFILES["phase53"], "perception_backend": "yolo", "vision_model": "local",
                        "parser_model": "local", "parser_effort": None, "writer_model": "local",
                        "answer_fallback_model": "local", "guide_reading": False, "scene_fallback": False}
# system_b2 (owner, 2026-12-01; docs/status.md): system_b with "VLM first, YOLO backup". The local
# vision model reads every photo with the scene prompt and reads its guide boards; YOLO (with the sign
# reader) runs only when that read fails or finds no sign, board or signal. With Qwen3.5-27B for every
# call this scored 62.6% on train_dev against YOLO first's 58.0% (blind ChatGPT grades); YOLO's own
# scenes mislabelled signs and missed boards on VLSP's close-up photos. The earlier steps
# (vlm_when_empty, vlm_when_undecided) stay as switches for the comparison.
PROFILES["system_b2"] = {**PROFILES["system_b"], "vlm_first": True, "guide_reading": True}
# The perception comparison on train_dev (owner, 2026-12-02; docs/plans/committee-review-3.md part 5).
# Only the perception differs; both are run with Qwen3.5-27B for every role. Not frozen, no private run.
# system_b_yolo (B-YOLO): YOLO decides every code; the reader (v2) reads only numbers and plate text.
PROFILES["system_b_yolo"] = {**PROFILES["system_b"], "read_plates": True}
# system_b_qwen (B-Qwen): the vision model reads the whole photo and its boards; no YOLO backup.
PROFILES["system_b_qwen"] = {**PROFILES["system_b2"], "yolo_backup": False}
# system_b_ft (owner, 2026-12-27/28; docs/plans/finetune-parser.md): B-Qwen with the fine-tuned Qwen3.5-9B
# as its question parser, and the short prompt it was trained with. Perception and the writer stay on the
# 27B, so only the parser differs. The parser has its own server (VQA_LOCAL_PARSER_BASE_URL), started with
# the adapter and this alias: the client refuses a server that lists another id, so an untuned 9B or the
# 27B can't take its place. Not frozen, no private run.
FINETUNED_PARSER = "local:qwen3.5-9b-parser-ft"
PROFILES["system_b_ft"] = {**PROFILES["system_b_qwen"], "parser_model": FINETUNED_PARSER,
                           "parser_version": "v18-mini"}


def pipeline_config(settings: Settings, profile: str | None = None,
                    answer_fallback: bool | None = None) -> PipelineConfig:
    """The API's pipeline (settings.profile), or another profile's (the system switch, app/api/compare.py:
    its systems run with no answer fallback, as in the ablation)."""
    profile = profile or settings.profile
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; one of {sorted(PROFILES)}")
    fallback = settings.answer_fallback != "off" if answer_fallback is None else answer_fallback
    return PipelineConfig(**PROFILES[profile], answer_fallback=fallback,
                          cache_dir=settings.scene_cache, cache_only=False, max_spend=settings.max_spend)
