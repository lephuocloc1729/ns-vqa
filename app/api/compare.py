"""The system switch (docs/plans/committee-review-3.md part 10): ask the same photo with the
ablation's self-hosted systems, for the committee to compare live.

- GET  /v1/systems                    the systems a visitor may pick, and whether each is available now
- GET  /v1/admin/compare              the switch (admin login)
- PUT  /v1/admin/compare              turn comparison mode on or off  {"enabled": true}

The choices reuse the ablation's profiles unchanged (Chapter 4, Tables 4.9-4.10), so what a visitor
sees is the system that was measured: B-Qwen (`system_b_qwen`) and B-YOLO (`system_b_yolo`), rules
only, with no fallback and none of phase54's live additions. SignCite is the API's own profile.

The B systems call the self-hosted Qwen3.5-27B through the RAG service's pass-through route
(`/llm/v1`, services/rag), the same warm server the RAG answers with, reached through the GPU tunnel;
`VQA_LOCAL_BASE_URL` and `VQA_LOCAL_MODEL` say where (vqa/llm/local_client.py). B-YOLO also runs the
YOLO26 detector in this process, on the CPU (the `yolo` extra and the weights, models/README.md).
A demonstration, not a measurement: the comparison's figures stay the ablation's.

The switch lives in the settings table outside live.KEYS, so "Reset settings" keeps it.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.admin import admin_guard
from app.api.settings import Settings
from app.api.storage import Store

COMPARE_KEY = "compare_systems"     # "on": visitors may pick a system; anything else (or none): off
DEFAULT_SYSTEM = "signcite"


@dataclass(frozen=True)
class System:
    id: str
    label: str
    profile: str | None             # None: the API's own profile
    note: str
    needs_local: bool = False       # needs the self-hosted model (the GPU)
    needs_yolo: bool = False


SYSTEMS: dict[str, System] = {s.id: s for s in (
    System("signcite", "SignCite (Claude)", None, "Claude đọc ảnh và câu hỏi; hệ luật kết luận; RAG trả lời phần còn lại."),
    System("b_qwen", "B-Qwen", "system_b_qwen", "Qwen3.5-27B tự host đọc cả ảnh và câu hỏi; chỉ hệ luật, không RAG.",
           needs_local=True),
    System("b_yolo", "B-YOLO", "system_b_yolo",
           "YOLO26 nhận biển, Qwen3.5-27B đọc số và biển phụ; chỉ hệ luật, không RAG.",
           needs_local=True, needs_yolo=True),
)}


class CompareSwitchIn(BaseModel):
    enabled: bool


def compare_enabled(store: Store) -> bool:
    return store.settings_overrides().get(COMPARE_KEY) == "on"


def yolo_available() -> bool:
    """The detector's extra is installed and its weights file is in place (checked by sha on use)."""
    try:
        import importlib.util
        if importlib.util.find_spec("ultralytics") is None:
            return False
        from vqa.perception.yolo import load_manifest, weights_path
        return weights_path(load_manifest()).is_file()
    except Exception:
        return False


class LocalProbe:
    """Whether the self-hosted model answers at VQA_LOCAL_BASE_URL (GET /models), cached briefly."""

    def __init__(self, ttl_s: float = 15.0, timeout_s: float = 3.0,
                 get: Callable[[str, float], Any] | None = None) -> None:
        self.ttl_s, self.timeout_s = ttl_s, timeout_s
        self._get = get or self._http_get
        self._lock = threading.Lock()
        self._at = 0.0
        self._value: tuple[bool, str] = (False, "chưa kiểm tra")

    @staticmethod
    def _http_get(url: str, timeout: float) -> Any:
        import httpx
        return httpx.get(url, timeout=timeout)

    def __call__(self) -> tuple[bool, str]:
        with self._lock:
            if time.monotonic() - self._at < self.ttl_s:
                return self._value
            self._value = self._check()
            self._at = time.monotonic()
            return self._value

    def _check(self) -> tuple[bool, str]:
        base = (os.environ.get("VQA_LOCAL_BASE_URL") or "").rstrip("/")
        model = os.environ.get("VQA_LOCAL_MODEL") or ""
        if not base or not model:
            return False, "máy chủ chưa cấu hình mô hình tự host (VQA_LOCAL_BASE_URL, VQA_LOCAL_MODEL)"
        try:
            r = self._get(base + "/models", self.timeout_s)
            if r.status_code != 200:
                return False, f"mô hình tự host trả lời HTTP {r.status_code}"
            ids = [m.get("id") for m in (r.json().get("data") or []) if isinstance(m, dict)]
            if model not in ids:
                return False, f"mô hình {model} không có trên máy chủ GPU"
            return True, "sẵn sàng"
        except Exception as e:                       # down, tunnel closed, bad JSON
            return False, f"chưa kết nối GPU ({type(e).__name__})"


def availability(system: System, enabled: bool, local: Callable[[], tuple[bool, str]],
                 yolo: Callable[[], bool]) -> tuple[bool, str]:
    if system.profile is None:
        return True, "sẵn sàng"
    if not enabled:
        return False, "chế độ so sánh đang tắt"
    if system.needs_yolo and not yolo():
        return False, "máy chủ chưa cài YOLO hoặc chưa có trọng số"
    if system.needs_local:
        return local()
    return True, "sẵn sàng"


def compare_router(settings: Settings, store: Store, local: Callable[[], tuple[bool, str]],
                   yolo: Callable[[], bool] = yolo_available) -> APIRouter:
    r = APIRouter(tags=["compare"])
    deps = [Depends(admin_guard(settings))]

    def view() -> dict[str, Any]:
        enabled = compare_enabled(store)
        items = []
        for s in SYSTEMS.values():
            ok, why = availability(s, enabled, local, yolo)
            items.append({"id": s.id, "label": s.label, "note": s.note, "available": ok, "reason": why,
                          "default": s.id == DEFAULT_SYSTEM})
        return {"enabled": enabled, "items": items}

    @r.get("/v1/systems")
    def systems() -> dict[str, Any]:
        return view()

    @r.get("/v1/admin/compare", dependencies=deps)
    def get_switch() -> dict[str, Any]:
        return view()

    @r.put("/v1/admin/compare", dependencies=deps)
    def put_switch(body: CompareSwitchIn) -> dict[str, Any]:
        store.set_overrides({COMPARE_KEY: "on" if body.enabled else None})
        return view()

    return r
