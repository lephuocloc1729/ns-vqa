"""The end-to-end pipeline (docs/plans/phase-4.md, item 3).

    answer(image_path, question) -> PipelineAnswer

Stages:
1. perception: Haiku 5.5, prompt v4, plus the two-pass fallback, through the scene
   cache;
2. the parser: Sonnet 5.5, prompt v6. It sees the question only (D7);
3. the rule engine;
4. the answer writer and the faithfulness guard (prompt answer/v3);
5. the answer-level fallback (Sonnet 5.5), when one of its triggers fires (D3).

`answer()` takes an image path and a question string, nothing else. The run's
settings (models, prompt versions, the scene cache directory, cache-only mode, the
spend guard) are fixed when the Pipeline is built, never per question.

**Cache-only mode** is for development runs on a warmed cache: an image with no
pass-1 record is an error (`CacheMissError`), and no perception call is ever made.
A missing re-run or region record is treated like a refused call (the reading
stands, the region is skipped), exactly as the warm step's rebuild check does.

When the fallback itself fails, the engine's own answer ships through the writer
(P3); with no engine answer (the parse failed, or there was no scene), the writer
gets an `unknown` answer that says so.

**Guide reading** (`guide_reading=True`, phase 4.5 B6; default off, the frozen behaviour):
after perception, an image whose scene lists a guide board gets the guide-board call
(`vqa/perception/guide.py`, cached like a fallback region); its boards go into the scene
(schema 1.3) and its speed discs become P.127 / R.306 signs. In cache-only mode a missing
record is a refused call: the scene stays as it was.

**Fallback off** (`answer_fallback=False`, phase 4.5): a question that would go to the
fallback is not decided. No fallback or writer call is made; the answer is the
deterministic template of the engine's answer (or of an `unknown` that says why), and
`answered_by` is `not_decided`. Decided answers are exactly as with the fallback on, so
rules-only figures are the same either way; the switch only saves the calls.

**Parallel calls (latency only; answers unchanged).** The parser sees the question only (D7),
so it runs on the calling thread while perception runs in a worker thread; Prolog (the
parser's dry run, the engine) stays on the calling thread. Inside perception the uncached
tile and crop replies are fetched in parallel (`vqa/perception/fallback.py`, `REGION_WORKERS`).
When perception fails, the parse it no longer needs was already paid: its cost is counted
and its trace is kept with `"used": false`, and the answer is the same as before.
"""

from __future__ import annotations

import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vqa.answer.asked import prune_unasked
from vqa.answer.digest import build as build_digest
from vqa.answer.fallback import AnswerFallback, trigger
from vqa.perception import copies as scene_copies
from vqa.perception import time_text
from vqa.answer.template import missing_fact_question, missing_slot_question, template_answer
from vqa.answer.writer import AnswerWriter
from vqa.llm.client import LLMClient, LLMRefusal
from vqa.llm.local_client import LocalLLMClient, client_for
from vqa.llm.spend import SpendGuard
from vqa.parsing.claude_parser import ClaudeParser
from vqa.perception import prompt as scene_prompt
from vqa.perception.cache import SceneCache
from vqa.perception.fallback import FallbackConfig, config_for as fallback_config_for
from vqa.perception.guide import apply as apply_boards, needs_boards, prompt_id as guide_prompt_id, read_boards
from vqa.perception.image import prepare_file
from vqa.perception.scene import PerceptionResult, perceive
from vqa.perception import scope as scope_check
from vqa.reasoning.engine import Engine, EngineError
from vqa.schemas import Answer, Verdict


_NO_ANSWER = {"perception_failed": "the scene could not be read",
              "out_of_scope": "the question is outside what the rules model",
              "parse_failed": "the question could not be parsed",
              "program_cannot_run": "the question could not be checked on this scene"}


# owner, 2026-12-04: with the fallback off (the live server), a question the rules can't express, or
# couldn't parse, gets a reply that says so, not "it depends on conditions not seen in the photo"
OUT_OF_SCOPE_TEXT = ("Câu hỏi này nằm ngoài phạm vi SignCite: hệ thống trả lời câu hỏi về biển báo, làn đường, "
                     "tốc độ và quy tắc giao thông trong ảnh, theo QCVN 41:2024/BGTVT và Luật 36/2024/QH15. "
                     "Hệ thống chưa trả lời về mức xử phạt hay các câu hỏi không liên quan đến giao thông.")
PARSE_FAILED_TEXT = ("Hệ thống chưa hiểu câu hỏi này. Hãy hỏi lại ngắn gọn hơn, ví dụ: "
                     "«Xe ô tô có được rẽ trái ở đây không?»")
_NOT_DECIDED_TEXT = {"out_of_scope": OUT_OF_SCOPE_TEXT, "parse_failed": PARSE_FAILED_TEXT}
_SLOTS_MISSING = "missing_slot"

def _multiple_choice(query: Any) -> bool:
    """Whether a parsed question compares options (a `choose` program, also inside `explain`)."""
    def walk(x: Any) -> bool:
        if isinstance(x, dict):
            return x.get("intent") == "choose" or any(walk(v) for v in x.values())
        if isinstance(x, list):
            return any(walk(v) for v in x)
        return False
    return walk(query.model_dump(mode="json")) if query is not None else False


def _asked_action(query: Any) -> str | None:
    """The first action a parsed question names (permitted, forbidden, ...), for the undecided reply."""
    def walk(x: Any) -> str | None:
        if isinstance(x, dict):
            if isinstance(x.get("action"), str):
                return x["action"]
            return next((a for v in x.values() if (a := walk(v))), None)
        if isinstance(x, list):
            return next((a for v in x if (a := walk(v))), None)
        return None
    return walk(query.model_dump(mode="json")) if query is not None else None


NO_SIGNS_TEXT = ("Không thấy biển báo giao thông nào trong ảnh, nên không thể kết luận theo biển báo. "
                 "Hãy gửi ảnh có biển báo rõ hơn.")


class CacheMissError(RuntimeError):
    """Cache-only mode: the image has no pass-1 record in the scene cache."""


@dataclass(frozen=True)
class PipelineConfig:
    perception_model: str = "claude-haiku-5-5"
    scene_version: str = "v4"
    scene_fallback: bool = True                 # the two-pass fallback (phase 3, policy (d))
    cache_dir: Path | None = None               # None: the default scene cache
    cache_only: bool = False
    parser_model: str = "claude-sonnet-5-5"
    parser_effort: str | None = "medium"
    parser_version: str = "v6"
    context_year: int | None = 2025             # the dataset's questions are from 2025
    writer_version: str = "v3"
    answer_fallback_version: str = "v2"
    answer_fallback: bool = True                # False: non-decided questions get no fallback (phase 4.5)
    guide_reading: bool = False                 # phase 4.5 B6: the guide-board call (vqa/perception/guide.py)
    reading_policy: str = "all"                 # phase 4.6 D1: "higher_confidence" = policy A (Engine)
    scene_rerun: bool = True                    # the low-confidence re-run (docs/plans/rerun-removal.md)
    max_spend: float | None = None              # None: the spend guard's default
    # committee Review 3 (owner, 2026-12-01; docs/plans/committee-review-3.md part 1), profile phase53
    scope_check: bool = False                   # a photo with no sign / board / signal: is it a road at all?
    no_signs_direct: bool = False               # "no signs in the photo" ships as is: no fallback, no writer
    # System B (docs/plans/committee-review-3.md, parts 2-3): YOLO26 perception and self-hosted models.
    # A model named "local" / "local:<id>" goes to the OpenAI-compatible server (vqa/llm/local_client.py).
    perception_backend: str = "claude"          # "yolo": YoloDetector + the local sign reader
    vision_model: str = "local"                 # yolo backend: the sign reader and the scope check
    writer_model: str = "claude-haiku-5-5"
    answer_fallback_model: str = "claude-sonnet-5-5"
    # System B v2 (owner, 2026-12-01): when YOLO detects nothing, the local vision model reads the
    # photo with the scene prompt (`scene_version`), as System A's perception does
    vlm_when_empty: bool = False
    # fix 2 (owner, 2026-12-01): also when YOLO found signs but the rules leave the question open; the
    # rules then run on the vision model's scene, which is kept only if it decides the question
    vlm_when_undecided: bool = False
    # VLM first (owner, 2026-12-01): the local vision model reads every photo; YOLO runs only when that
    # read fails or finds no sign, board or signal. Replaces the two switches above when on.
    vlm_first: bool = False
    # perception comparison (owner, 2026-12-02; docs/plans/committee-review-3.md part 5).
    # read_plates: B-YOLO. YOLO's class is the sign's code; the local vision model (reader v2) reads only
    # the number on each sign and the plates below it, never a code.
    read_plates: bool = False
    # yolo_backup=False: B-Qwen. Under vlm_first, YOLO never runs; a failed or empty read stays empty.
    yolo_backup: bool = True
    # phase54 (owner, 2026-12-04; docs/plans/committee-review-3.md part 6; live server only): the road
    # check on every photo, beside perception and the parser, with prompt `scope_version` (v2 adds the
    # `sign_chart` outcome). On a sign chart every question gets scope.CHART_TEXT (owner, 2026-12-04).
    scope_always: bool = False
    scope_version: str = "v1"
    # owner, 2026-12-04: a "biển gì?" answer (meaning, aspect name) is written from the rules' answer and the
    # scene, each sign with its plates, instead of by the writer model, which left plates out
    sign_meaning_template: bool = False
    # owner, 2026-12-04: a plate the rules can't use makes the answer its sign decides unknown (Engine)
    unread_plates: bool = False
    # owner, 2026-12-08 (dress rehearsal): when the rules are undecided only because the question left out
    # a fact the user can give (the time, the day, the lane, the vehicle's weight or kind), the rules'
    # answer ships with the template's question for that fact, instead of going to the fallback
    ask_missing_fact: bool = False
    # owner, 2026-12-08 (photo B, "6:00- 8:30 16:00-20:" read as one window): time windows a plate's own
    # text shows but the reading left out are added before the rules run; a cut-off end is the whole
    # hour (vqa/perception/time_text.py), and an answer resting on that sign gets basis completed_time_window
    complete_time_windows: bool = False
    # owner, 2026-12-08: the parser's `missing_slots` (e.g. "làn giữa" with no lane count) mean the program
    # leaves out part of the question, so the rules' verdict isn't shipped: the question goes to the
    # fallback (trigger `missing_slot`); with the fallback off, the user is asked for the slot
    missing_slot_guard: bool = False
    # owner, 2026-12-19: a low-confidence sign whose box overlaps a more confident sign of the same code is
    # probably that sign listed twice (vqa/perception/copies.py). The question is answered without it, and
    # an answer it would have changed gets basis suspected_copy
    suspected_copies: bool = False


@dataclass
class PipelineAnswer:
    text: str
    verdict: str | None
    answered_by: str                            # rules | fallback | not_decided (fallback off) | scope_check
    basis: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    proof: dict[str, Any] | None = None         # the engine's answer, when it ran
    trace: dict[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0
    seconds: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class _RefuseCalls:
    """Cache-only perception: any call is refused (a missing re-run or region record
    behaves like a refused call). Counts the refusals for the trace."""

    def __init__(self, model: str):
        self.model, self.last_usage, self.refused = model, None, 0
        self._lock = threading.Lock()

    def json_reply(self, **kw):
        with self._lock:
            self.refused += 1
        raise LLMRefusal("cache-only mode: no perception call is made")


class Pipeline:
    def __init__(self, config: PipelineConfig | None = None, *, sdk: Any = None,
                 engine: Engine | None = None, guard: SpendGuard | None = None) -> None:
        self.config = c = config or PipelineConfig()
        self.guard = guard or SpendGuard(c.max_spend)
        self.engine = engine or Engine(reading_policy=c.reading_policy, unread_plates=c.unread_plates)
        self.cache = SceneCache(c.cache_dir)

        if c.perception_backend not in ("claude", "yolo"):
            raise ValueError(f"perception_backend must be claude or yolo, not {c.perception_backend!r}")

        def client(model: str, role: str | None = None) -> LLMClient | LocalLLMClient:
            return client_for(model, role=role, guard=self.guard, sdk=sdk)

        self.yolo = c.perception_backend == "yolo"
        self._perception_client = None if c.cache_only or self.yolo else client(c.perception_model)
        # the model and client of the vision calls besides the scene: the scope check (and, with
        # YOLO, the sign reader)
        self._vision_model = c.vision_model if self.yolo else c.perception_model
        self._vision_client = client(c.vision_model, role="vision") if self.yolo else self._perception_client
        self._detector: Any = None
        self._detector_lock = threading.Lock()
        self.parser = ClaudeParser(llm=client(c.parser_model, role="parser"), effort=c.parser_effort,
                                   prompt_version=c.parser_version, context_year=c.context_year,
                                   engine=self.engine)
        self.writer = AnswerWriter(llm=client(c.writer_model, role="writer"), version=c.writer_version,
                                   catalog=self.engine.catalog)
        self.fallback = AnswerFallback(llm=client(c.answer_fallback_model, role="vision"),
                                       version=c.answer_fallback_version)

    # ------------------------------------------------------------------ perception
    def fallback_config(self) -> FallbackConfig | None:
        """The scene fallback for this run's scene version (v4: the frozen FallbackConfig())."""
        return fallback_config_for(self.config.scene_version) if self.config.scene_fallback else None

    def _require_pass1(self, image_path: Path) -> None:
        """Cache-only mode: raise CacheMissError when the image has no pass-1 record."""
        c = self.config
        sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        pid = scene_prompt.prompt_id(c.scene_version)
        if self.cache.get(sha, c.perception_model, scene_prompt.effort_for(c.perception_model,
                                                                          c.scene_version), pid) is None:
            raise CacheMissError(f"no pass-1 record for {image_path.name} in {self.cache.root}")

    def detector(self) -> Any:
        """System B's YOLO detector, loaded once (the weights are checked against the manifest)."""
        with self._detector_lock:
            if self._detector is None:
                from vqa.perception.yolo import YoloDetector
                self._detector = YoloDetector()
            return self._detector

    def _perceive_yolo(self, image_path: Path) -> tuple[PerceptionResult, dict[str, Any]]:
        """System B: YOLO boxes and codes; the local vision model reads speed numbers and
        unnamed prohibitory signs. No scene cache: the detector is deterministic, and the
        reader runs only on the few boxes that need it."""
        from vqa.perception import yolo
        from vqa.perception.yolo_reader import (TEXT_VERSION, LocalSignReader, LocalTextReader,
                                                prompt_id as reader_prompt_id)

        det = self.detector()
        if self.config.read_plates:                 # B-YOLO: YOLO's class is the code; numbers and plates read
            reader = LocalTextReader(self._vision_client, catalog=self.engine.catalog)
            ys = yolo.perceive(image_path, det, text_reader=reader, crop_cfg=reader.crop_cfg())
            pid = reader_prompt_id(TEXT_VERSION)
        else:
            reader = LocalSignReader(self._vision_client, catalog=self.engine.catalog)
            ys = yolo.perceive(image_path, det, reader=reader)
            pid = reader_prompt_id()
        sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        res = PerceptionResult(scene=ys.scene, image_sha256=sha, model=det.model_id, effort=None,
                               prompt_id=pid)
        info = {"ok": True, "error": None, "cache_hit": False, "image_sha256": sha, "prompt_id": res.prompt_id,
                "scene_id": ys.scene.scene_id, "cost_usd": 0.0, "backend": "yolo", "detector": det.model_id,
                "detections": [{"sign_id": r.sign_id, "label": r.label, "score": round(r.score, 3),
                                "status": r.status, "read": r.read, "to_read": r.to_read} for r in ys.records],
                "reader": {"model": self._vision_model, "calls": reader.calls, "issues": reader.issues},
                "plates": sum(len(sg.plates) for sg in ys.scene.signs)}
        if self.config.vlm_when_empty and not ys.records:
            res, info["vlm"] = self._perceive_vlm(image_path, res)
            info["scene_id"] = res.scene.scene_id if res.scene else info["scene_id"]
        self._read_boards_local(image_path, res, info)
        return res, info

    def _read_boards_local(self, image_path: Path, res: PerceptionResult, info: dict[str, Any]) -> None:
        """System B: when the scene has a guide board, the local vision model reads the boards with
        System A's guide prompt (YOLO has no board class, so the scene came from the vision model)."""
        if not (self.config.guide_reading and res.scene is not None
                and needs_boards(res.scene, self.engine.catalog)):
            return
        model = getattr(self._vision_client, "model", self._vision_model)
        g = read_boards(prepare_file(image_path), model=model, client=self._vision_client, cache=self.cache,
                        use_cache=True)
        if g.ok:
            res.scene = apply_boards(res.scene, g.boards)
        info["guide"] = {"prompt_id": guide_prompt_id(), "called": g.called, "cache_hit": g.cache_hit,
                         "ok": g.ok, "boards": len(g.boards), "model": model, "issues": g.issues}

    # the fallback triggers a second look can change: the scene left the question open
    SECOND_LOOK_TRIGGERS = ("unknown", "program_cannot_run", "unreadable_sign")

    def _second_look(self, image_path: Path, res: PerceptionResult, pr, question: str,
                     trace: dict[str, Any]) -> tuple[Any, Any] | None:
        """System B v2, fix 2 (owner, 2026-12-01): YOLO found signs but the rules can't answer, so
        the local vision model reads the whole photo (and its boards) and the rules run again on
        that scene. Its answer is kept only when the rules then decide; otherwise None."""
        res2, info = self._perceive_vlm(image_path, res)
        trace["second_look"] = info
        if res2 is res or res2.scene is None:
            return None
        self._read_boards_local(image_path, res2, info)
        try:
            ans = prune_unasked(self.engine.answer(res2.scene, pr.query), question)
        except EngineError as e:
            info["engine_error"] = str(e)
            return None
        why = trigger(scene_ok=True, parse_status=pr.status, answer=ans, engine_error=False)
        info.update(verdict=ans.verdict.value, trigger=why, used=why is None)
        return (res2.scene, ans) if why is None else None

    def _perceive_vlm_first(self, image_path: Path) -> tuple[PerceptionResult, dict[str, Any]]:
        """System B, VLM first (owner, 2026-12-01): the local vision model reads the photo with the
        scene prompt, then its boards. YOLO (with the sign reader) is the backup, run only when that
        read failed or found no sign, board or signal."""
        c = self.config
        model = getattr(self._vision_client, "model", self._vision_model)
        vlm: dict[str, Any] = {"called": True, "model": model}
        res = None
        try:
            res = perceive(image_path, model=model, version=c.scene_version, client=self._vision_client,
                           cache=self.cache, use_cache=True, rerun=c.scene_rerun, fallback=None)
            vlm.update(ok=res.ok, error=res.error, cache_hit=res.cache_hit, prompt_id=res.prompt_id,
                       signs=len(res.scene.signs) if res.scene else 0)
        except Exception as e:                    # a failed call: YOLO's turn
            vlm.update(ok=False, error=f"{type(e).__name__}: {e}")
        if res is not None and res.ok and res.scene is not None:
            info: dict[str, Any] = {"ok": True, "error": None, "cache_hit": res.cache_hit,
                                    "image_sha256": res.image_sha256, "prompt_id": res.prompt_id,
                                    "scene_id": res.scene.scene_id, "cost_usd": 0.0, "backend": "vlm_first",
                                    "vlm": vlm, "detections": [], "reader": {"model": self._vision_model,
                                                                             "calls": 0, "issues": []}}
            self._read_boards_local(image_path, res, info)
            if Engine.has_traffic_control(res.scene) or not c.yolo_backup:
                return res, info
        if not c.yolo_backup:                                   # B-Qwen: the read failed, no backup
            if res is None:
                res = PerceptionResult(scene=None, image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                                       model=model, effort=None, prompt_id="", error=vlm.get("error"))
            return res, {"ok": False, "error": vlm.get("error") or res.error, "cache_hit": False, "cost_usd": 0.0,
                         "image_sha256": res.image_sha256, "prompt_id": res.prompt_id, "backend": "vlm_first",
                         "vlm": vlm, "detections": [], "yolo_backup": False}
        yres, yinfo = self._perceive_yolo(image_path)          # the backup
        yinfo.update(backend="vlm_first", vlm=vlm, yolo_backup=True)
        if not yres.scene.signs and res is not None and res.ok and res.scene is not None:
            return res, {**yinfo, "scene_id": res.scene.scene_id}   # both empty: the vision model's scene
        return yres, yinfo

    def _perceive_vlm(self, image_path: Path, yolo_res: PerceptionResult) -> tuple[PerceptionResult, dict[str, Any]]:
        """System B v2: YOLO found nothing, so the local vision model reads the whole photo with
        the scene prompt. Its scene replaces YOLO's empty one only when the call succeeded; the
        scene cache keys it on the resolved local model id. No scene fallback (tiles, crops)."""
        c = self.config
        model = getattr(self._vision_client, "model", self._vision_model)
        try:
            res = perceive(image_path, model=model, version=c.scene_version, client=self._vision_client,
                           cache=self.cache, use_cache=True, rerun=c.scene_rerun, fallback=None)
        except Exception as e:                    # a failed call keeps YOLO's empty scene
            return yolo_res, {"called": True, "ok": False, "error": f"{type(e).__name__}: {e}"}
        info = {"called": True, "ok": res.ok, "error": res.error, "cache_hit": res.cache_hit, "model": model,
                "prompt_id": res.prompt_id, "signs": len(res.scene.signs) if res.scene else 0}
        if not res.ok or res.scene is None:
            return yolo_res, info
        return res, info

    def _perceive(self, image_path: Path, *, rerun: bool | None = None) -> tuple[Any, dict[str, Any]]:
        """Perception for one image. `rerun` overrides `config.scene_rerun` (the paired holdout check)."""
        c = self.config
        if self.yolo:
            return self._perceive_vlm_first(image_path) if c.vlm_first else self._perceive_yolo(image_path)
        client = self._perception_client
        info: dict[str, Any] = {}
        if c.cache_only:
            self._require_pass1(image_path)
            client = _RefuseCalls(c.perception_model)
        res = perceive(image_path, model=c.perception_model, version=c.scene_version, client=client,
                       cache=self.cache, use_cache=True, rerun=c.scene_rerun if rerun is None else rerun,
                       fallback=self.fallback_config())
        info = {"ok": res.ok, "error": res.error, "cache_hit": res.cache_hit,
                "image_sha256": res.image_sha256, "prompt_id": res.prompt_id,
                "scene_id": res.scene.scene_id if res.scene else None,
                "cost_usd": res.cost_usd}
        if res.fallback is not None:
            info["scene_fallback"] = {"tiled": res.fallback.tiled, "tiles_added": res.fallback.tiles_added,
                                      "crops": res.fallback.crops, "codes_changed": res.fallback.codes_changed}
        if c.guide_reading and res.ok and res.scene is not None and needs_boards(res.scene, self.engine.catalog):
            g = read_boards(res.image if res.image is not None else prepare_file(image_path),
                            model=c.perception_model, client=client, cache=self.cache, use_cache=True)
            res.cost_usd += g.cost_usd
            if g.ok:
                res.scene = apply_boards(res.scene, g.boards)
            info["guide"] = {"prompt_id": guide_prompt_id(), "called": g.called, "cache_hit": g.cache_hit,
                             "ok": g.ok, "boards": len(g.boards), "cost_usd": g.cost_usd, "issues": g.issues}
            info["cost_usd"] = res.cost_usd
        if isinstance(client, _RefuseCalls):
            info["refused_calls"] = client.refused
        return res, info

    def _scope(self, image_path: Path):
        """phase54: the road check on this photo (cached per image)."""
        return scope_check.check(prepare_file(image_path),
                                 model=self._vision_client.model if self._vision_client is not None
                                 else self._vision_model,
                                 client=_RefuseCalls(self._vision_model) if self.config.cache_only
                                 else self._vision_client,
                                 cache=self.cache, use_cache=True, version=self.config.scope_version)

    def _scope_trace(self, sc) -> dict[str, Any]:
        return {"prompt_id": scope_check.prompt_id(self.config.scope_version), "kind": sc.kind,
                "road_scene": sc.road_scene, "place": sc.place, "called": sc.called, "cache_hit": sc.cache_hit,
                "ok": sc.ok, "cost_usd": sc.cost_usd, "issues": sc.issues}

    # ------------------------------------------------------------------ entry point
    def answer(self, image_path: str | Path, question: str) -> PipelineAnswer:
        t0 = time.monotonic()
        image_path = Path(image_path)
        trace: dict[str, Any] = {}
        cost = 0.0

        if self.config.cache_only and not self.yolo:
            self._require_pass1(image_path)            # before the parser spends anything
        c = self.config
        # perception and (phase54) the road check beside the parser; the parser stays on this thread (the
        # API's progress events follow the answer's own thread)
        ex = ThreadPoolExecutor(max_workers=2)
        try:
            seen = ex.submit(self._perceive, image_path)
            kind = ex.submit(self._scope, image_path) if c.scope_check and c.scope_always else None
            pr = self.parser.parse(question)
            sc = kind.result() if kind is not None else None
            # phase54 early returns (owner, 2026-12-04): a photo that isn't a road, and a driving question
            # on a sign chart, get their fixed reply as soon as the parse and the road check are done (about
            # 2 s), without waiting for the scene read (about 14 s on a road photo, about 60 s on a chart).
            # That call was already sent, so it finishes in the background and is paid
            # (logs/api_calls.jsonl), but its cost isn't in this answer's cost_usd.
            early = None
            if sc is not None and sc.kind == "other":
                early = (scope_check.not_road_text(sc.place), "not_road_image")
            elif sc is not None and sc.kind == "sign_chart":
                # owner, 2026-12-04, after two live tests: perception can't read a dense chart of small
                # signs reliably, and even a general-law question was answered from the chart's signs,
                # so every question on a chart asks for the one sign on its own
                early = (scope_check.CHART_TEXT, "sign_chart_image")
                trace["parser"] = {"status": pr.status, "attempts": pr.attempts, "errors": pr.errors,
                                   "cost_usd": pr.cost_usd}
                if pr.query is not None:
                    trace["parser"]["program"] = pr.query.model_dump(mode="json", by_alias=True, exclude_none=True)
            if early is not None:
                trace["scope"] = self._scope_trace(sc)
                trace["unfinished"] = ["perception"] if not seen.done() else []
                self._background = ex
                return PipelineAnswer(text=early[0], verdict=None, answered_by="scope_check", basis=[early[1]],
                                      citations=[], proof=None, trace=trace, cost_usd=sc.cost_usd + pr.cost_usd,
                                      seconds=time.monotonic() - t0)
            res, trace["perception"] = seen.result()
        finally:
            ex.shutdown(wait=False)
        cost += res.cost_usd
        scene = res.scene if res.ok else None
        completed: set[str] = set()
        if scene is not None and self.config.complete_time_windows:
            scene, added = time_text.complete(scene)
            if added:
                trace["perception"]["completed_windows"] = added
                completed = {a["sign"] for a in added}
        copies: list[str] = []
        if scene is not None and self.config.suspected_copies:
            copies = scene_copies.suspected(scene, self.engine.catalog)
            if copies:
                trace["perception"]["suspected_copies"] = copies
        if sc is not None:                              # phase54: every photo
            cost += sc.cost_usd
            trace["scope"] = self._scope_trace(sc)

        parse_status, program, engine_answer, engine_error = None, None, None, None
        if scene is None:
            cost += pr.cost_usd
            trace["parser"] = {"status": pr.status, "attempts": pr.attempts, "errors": pr.errors,
                               "cost_usd": pr.cost_usd, "used": False}
        else:
            cost += pr.cost_usd
            parse_status = pr.status
            trace["parser"] = {"status": pr.status, "attempts": pr.attempts, "errors": pr.errors,
                               "cost_usd": pr.cost_usd}
            if pr.query is not None:
                program = pr.query.model_dump(mode="json", by_alias=True, exclude_none=True)
                trace["parser"]["program"] = program
            if self.config.scope_check and not self.config.scope_always and not Engine.has_traffic_control(scene):
                sc = scope_check.check(res.image if res.image is not None else prepare_file(image_path),
                                       model=self._vision_client.model if self._vision_client is not None
                                       else self._vision_model,
                                       client=_RefuseCalls(self._vision_model)
                                       if self.config.cache_only else self._vision_client,
                                       cache=self.cache, use_cache=True)
                cost += sc.cost_usd
                trace["scope"] = {"prompt_id": scope_check.prompt_id(), "road_scene": sc.road_scene,
                                  "place": sc.place, "called": sc.called, "cache_hit": sc.cache_hit,
                                  "ok": sc.ok, "cost_usd": sc.cost_usd, "issues": sc.issues}
                if not sc.road_scene:
                    return PipelineAnswer(text=scope_check.not_road_text(sc.place), verdict=None,
                                          answered_by="scope_check", basis=["not_road_image"], citations=[],
                                          proof=None, trace=trace, cost_usd=cost,
                                          seconds=time.monotonic() - t0)
            if pr.status == "ok":
                try:
                    # phase54: on a photo the road check calls a sign chart, the engine's >N-signs
                    # backstop is skipped (driving questions already got the chart reply)
                    chart = sc is not None and sc.kind == "sign_chart"
                    engine_answer = prune_unasked(self.engine.answer(scene, pr.query, chart_guard=not chart,
                                                                     **({"copies": copies} if copies else {})),
                                                  question)  # 4.8c B2
                except EngineError as e:
                    engine_error = str(e)
                if engine_answer is not None and completed & {r.sign_id for r in engine_answer.reasons}:
                    engine_answer = engine_answer.model_copy(
                        update={"basis": [*engine_answer.basis, time_text.BASIS]})
                trace["engine"] = {"verdict": engine_answer.verdict.value if engine_answer else None,
                                   "error": engine_error}

        if copies:                                      # the writer, template and fallback don't see the copy
            scene = scene_copies.without(scene, copies)

        if (self.config.no_signs_direct and engine_answer is not None
                and "no_signs_in_image" in engine_answer.basis):
            # owner decision A (2026-12-01): no fallback and no writer for a photo without signs
            trace["fallback"] = {"trigger": None, "status": "skipped: no_signs_in_image"}
            return PipelineAnswer(text=NO_SIGNS_TEXT, verdict=engine_answer.verdict.value, answered_by="rules",
                                  basis=["rules", *engine_answer.basis], citations=[],
                                  proof=engine_answer.model_dump(mode="json"), trace=trace, cost_usd=cost,
                                  seconds=time.monotonic() - t0)
        why = trigger(scene_ok=scene is not None, parse_status=parse_status, answer=engine_answer,
                      engine_error=engine_error is not None)
        if (self.yolo and self.config.vlm_when_undecided and why in self.SECOND_LOOK_TRIGGERS
                and pr.query is not None and trace["perception"].get("detections")
                and "vlm" not in trace["perception"]):
            looked = self._second_look(image_path, res, pr, question, trace)
            if looked is not None:
                scene, engine_answer = looked
                why = None
                trace["engine"] = {"verdict": engine_answer.verdict.value, "error": None, "scene": "second_look"}
        slots = list(getattr(pr.query, "missing_slots", None) or []) if pr.query is not None else []
        # the parser may also call such a question out of scope ("no DSL intent fits" when "làn giữa" can't
        # be numbered; live check, 2026-12-08): the missing slot is the reason, so it's asked for too
        if (self.config.missing_slot_guard and slots and why != "unreadable_sign"
                and (engine_answer is not None or why == "out_of_scope")):
            why = _SLOTS_MISSING
            trace.setdefault("engine", {})["missing_slots"] = slots
        trace["fallback"] = {"trigger": why}

        # owner, 2026-12-08 (train_dev replay): a missing slot goes to the fallback, which answers these
        # questions better than a question back; the slot is asked for only when the fallback is off (below).
        # Asking for a missing fact is kept to single-claim questions: a multiple-choice question
        # ("xe nào bị phạt?", "nhận định nào sai?") isn't about the user's own trip
        if (why == "unknown" and self.config.ask_missing_fact and engine_answer is not None
                and not _multiple_choice(pr.query)):
            digest = build_digest(engine_answer, scene, self.engine.catalog, with_open_checks=True,
                                  action=_asked_action(pr.query), parents=self.engine.vehicle_parents())
            if (ask := missing_fact_question(digest)) and template_answer(digest, question) == ask:
                trace["fallback"]["status"] = "skipped: missing_fact"
                return PipelineAnswer(text=ask, verdict=engine_answer.verdict.value, answered_by="rules",
                                      basis=["rules", "missing_fact", *engine_answer.basis],
                                      citations=digest["citations"], proof=engine_answer.model_dump(mode="json"),
                                      trace=trace, cost_usd=cost, seconds=time.monotonic() - t0)

        if why is not None and not self.config.answer_fallback:
            trace["fallback"]["status"] = "off"
            if engine_answer is None:
                engine_answer = Answer(verdict=Verdict.unknown, note=_NO_ANSWER.get(why or "") or None)
            digest = build_digest(engine_answer, scene, self.engine.catalog, with_open_checks=True,
                                  action=_asked_action(pr.query), parents=self.engine.vehicle_parents())
            text = (missing_slot_question(slots) if why == _SLOTS_MISSING
                    else _NOT_DECIDED_TEXT.get(why or "") or template_answer(digest, question))
            return PipelineAnswer(text=text, verdict=engine_answer.verdict.value,
                                  answered_by="not_decided", basis=["not_decided"], citations=[],
                                  proof=engine_answer.model_dump(mode="json"), trace=trace, cost_usd=cost,
                                  seconds=time.monotonic() - t0)

        if why is not None:
            fa = self.fallback.answer(image_path, question, scene)
            cost += fa.cost_usd
            trace["fallback"].update(status=fa.status, attempts=fa.attempts, errors=fa.errors,
                                     cost_usd=fa.cost_usd, prompt_id=fa.prompt_id, raw=fa.raw)
            if fa.status == "ok":
                return PipelineAnswer(text=fa.text, verdict=fa.verdict, answered_by="fallback",
                                      basis=["fallback"], citations=[],
                                      proof=engine_answer.model_dump(mode="json") if engine_answer else None,
                                      trace=trace, cost_usd=cost, seconds=time.monotonic() - t0)

        # the rules' answer (or, after a failed fallback, P3: the engine's own answer)
        if engine_answer is None:
            engine_answer = Answer(verdict=Verdict.unknown, note=_NO_ANSWER.get(why or "") or None)
        if (self.config.sign_meaning_template and engine_answer.verdict is Verdict.value and pr.query is not None
                and getattr(pr.query.program, "intent", None) == "meaning"
                and getattr(pr.query.program, "aspect", "name") == "name" and isinstance(engine_answer.value, list)):
            from vqa.answer.template import sign_meaning_answer
            trace["writer"] = {"status": "skipped: sign meaning template"}
            digest = build_digest(engine_answer, scene, self.engine.catalog)
            return PipelineAnswer(text=sign_meaning_answer(engine_answer.value, scene), verdict=engine_answer.verdict.value,
                                  answered_by="rules", basis=["rules", *engine_answer.basis],
                                  citations=digest["citations"], proof=engine_answer.model_dump(mode="json"),
                                  trace=trace, cost_usd=cost, seconds=time.monotonic() - t0)
        w = self.writer.write(question, engine_answer, scene)
        cost += w.cost_usd
        trace["writer"] = {"status": w.status, "attempts": w.attempts, "errors": w.errors,
                           "cost_usd": w.cost_usd, "prompt_id": w.prompt_id,
                           "cited_signs": w.cited_signs, "cited_rules": w.cited_rules,
                           "raw": w.raw}                    # T1: every attempt's reply text
        digest = build_digest(engine_answer, scene, self.engine.catalog)
        return PipelineAnswer(text=w.text, verdict=w.verdict, answered_by="rules",
                              basis=["rules", *engine_answer.basis],
                              citations=digest["citations"],
                              proof=engine_answer.model_dump(mode="json"),
                              trace=trace, cost_usd=cost, seconds=time.monotonic() - t0)


_DEFAULT: Pipeline | None = None


def answer(image_path: str | Path, question: str) -> PipelineAnswer:
    """The default pipeline's answer for one image and one question."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Pipeline()
    return _DEFAULT.answer(image_path, question)
