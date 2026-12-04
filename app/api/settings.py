"""API settings, read from environment variables once at start-up.

| Variable | Default | Meaning |
|---|---|---|
| VQA_DATABASE_URL | sqlite:///var/app.db | SQLAlchemy URL; postgresql+psycopg://... in Docker |
| VQA_UPLOAD_DIR | var/uploads | where uploaded images are kept, named by sha256 |
| VQA_PROFILE | phase54 | the pipeline profile the API runs (phase52: the benchmarked one; phase53: phase52 plus the scope check; phase54: the road check on every photo, with sign charts) |
| VQA_ANSWER_FALLBACK | off | off: undecided questions get the rules' "not decided" answer; claude: the Sonnet answer fallback; rag: the RAG service (V2) |
| VQA_RAG_URL | http://127.0.0.1:8100 | the RAG service, for VQA_ANSWER_FALLBACK=rag |
| VQA_RAG_TIMEOUT_S | 180 | seconds before a RAG answer counts as failed (the engine's answer then ships) |
| VQA_SCENE_CACHE | (pipeline default) | scene cache directory |
| VQA_SPEND_LIMIT | (spend guard default) | Claude API spend limit in USD for this process |
| VQA_MAX_IMAGE_MB | 10 | largest accepted upload |
| VQA_CORS_ORIGINS | * | comma-separated origins allowed to call the API |
| VQA_HEARTBEAT_S | 15 | seconds between keep-alive comments on a quiet stream |
| VQA_RAG_CACHE | on | off disables it. on: repeated RAG questions (same photo, same question, same RAG version) are answered from the RAG's own earlier answer (app/api/rag_cache.py) |
| VQA_FOLLOWUP | on | off: follow-up questions ("Còn xe khách thì sao?") are not rewritten into complete questions (app/api/followup.py) |
| VQA_RAG_CACHE_DIR | var/rag_cache | where those answers are kept |
| VQA_RAG_CACHE_MAX_DAYS | 0 | ignore cached answers older than this (0: no limit) |
| VQA_ANSWER_SLOTS | 1 | questions answered at the same time (threads sharing the pipeline; docs/plans/concurrent-answers.md) |
| VQA_ADMIN_USER | admin | the admin site's login name (docs/plans/admin-page.md) |
| VQA_ADMIN_PASSWORD | (none) | the admin site's password; without it the /v1/admin endpoints answer 404 |
| VQA_SITE_USERS_FILE | (none) | the web server's password file, written by the API from the site accounts |
| VQA_SITE_SHARED_USER, VQA_SITE_SHARED_PASSWORD | (none) | the shared site login from .env (BASIC_AUTH_USER/PASSWORD), kept in that file |
| VQA_GPU_DIR | (none) | the GPU tunnel's folder (target from the API, state from rag-tunnel; app/api/gpu.py); none: no GPU control |
| VQA_GPU_RAG_URL | http://rag-tunnel:8100 | where the RAG answers once the tunnel is up |

The answer fallback, the RAG URL, the RAG cache switch and the spend limit are only the defaults:
the admin site and `python -m app.api.live` can override them while the API runs (app/api/live.py).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FALLBACK_MODES = ("off", "claude", "rag")


@dataclass(frozen=True)
class Settings:
    database_url: str = f"sqlite:///{ROOT / 'var' / 'app.db'}"
    upload_dir: Path = ROOT / "var" / "uploads"
    profile: str = "phase54"
    answer_fallback: str = "off"
    rag_url: str = "http://127.0.0.1:8100"
    rag_timeout_s: float = 180.0
    scene_cache: Path | None = None
    max_spend: float | None = None
    max_image_bytes: int = 10 * 1024 * 1024
    cors_origins: tuple[str, ...] = ("*",)
    heartbeat_s: float = 15.0
    max_question_chars: int = 500
    answer_slots: int = 1
    rag_cache: bool = True
    followup: bool = True
    rag_cache_dir: Path = ROOT / "var" / "rag_cache"
    rag_cache_max_days: float = 0.0
    admin_user: str = "admin"
    admin_password: str = field(default="", repr=False)
    site_users_file: Path | None = None
    site_shared_user: str = ""
    site_shared_password: str = field(default="", repr=False)
    gpu_dir: Path | None = None
    gpu_rag_url: str = "http://rag-tunnel:8100"
    extra: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.answer_fallback not in FALLBACK_MODES:
            raise ValueError(f"VQA_ANSWER_FALLBACK must be one of {FALLBACK_MODES}, not {self.answer_fallback!r}")
        if not 1 <= self.answer_slots <= 64:
            raise ValueError(f"VQA_ANSWER_SLOTS must be between 1 and 64, not {self.answer_slots}")

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        spend = env.get("VQA_SPEND_LIMIT")
        cache = env.get("VQA_SCENE_CACHE")
        return cls(
            database_url=env.get("VQA_DATABASE_URL", cls.database_url),
            upload_dir=Path(env.get("VQA_UPLOAD_DIR", str(cls.upload_dir))),
            profile=env.get("VQA_PROFILE", cls.profile),
            answer_fallback=env.get("VQA_ANSWER_FALLBACK", cls.answer_fallback),
            rag_url=env.get("VQA_RAG_URL", cls.rag_url),
            rag_timeout_s=float(env.get("VQA_RAG_TIMEOUT_S", "180")),
            scene_cache=Path(cache) if cache else None,
            max_spend=float(spend) if spend else None,
            max_image_bytes=int(float(env.get("VQA_MAX_IMAGE_MB", "10")) * 1024 * 1024),
            cors_origins=tuple(o.strip() for o in env.get("VQA_CORS_ORIGINS", "*").split(",") if o.strip()),
            heartbeat_s=float(env.get("VQA_HEARTBEAT_S", "15")),
            answer_slots=int(env.get("VQA_ANSWER_SLOTS", "1")),
            rag_cache=env.get("VQA_RAG_CACHE", "on").strip().lower() not in ("off", "0", "false", "no"),
            followup=env.get("VQA_FOLLOWUP", "on").strip().lower() not in ("off", "0", "false", "no"),
            rag_cache_dir=Path(env.get("VQA_RAG_CACHE_DIR", str(cls.rag_cache_dir))),
            rag_cache_max_days=float(env.get("VQA_RAG_CACHE_MAX_DAYS", "0")),
            admin_user=env.get("VQA_ADMIN_USER", "admin").strip() or "admin",
            admin_password=env.get("VQA_ADMIN_PASSWORD", ""),
            site_users_file=Path(env["VQA_SITE_USERS_FILE"]) if env.get("VQA_SITE_USERS_FILE") else None,
            site_shared_user=env.get("VQA_SITE_SHARED_USER", "").strip(),
            site_shared_password=env.get("VQA_SITE_SHARED_PASSWORD", ""),
            gpu_dir=Path(env["VQA_GPU_DIR"]) if env.get("VQA_GPU_DIR") else None,
            gpu_rag_url=env.get("VQA_GPU_RAG_URL", "http://rag-tunnel:8100"),
        )
