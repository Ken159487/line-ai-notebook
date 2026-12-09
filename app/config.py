from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from uuid import UUID

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    line_channel_secret: str
    line_channel_access_token: str

    telegram_bot_token: str
    telegram_storage_chat_id: str

    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    cloudflare_api_token_file: Path = Path("./app/.cloudflare-api-token")
    cloudflare_model: str = "@cf/mistralai/mistral-small-3.1-24b-instruct"
    cloudflare_embedding_model: str = "@cf/baai/bge-m3"
    cloudflare_vision_model: str = "@cf/moondream/moondream3.1-9B-A2B"

    # Optional: when set, becomes the primary image analyzer (Cloudflare
    # becomes its fallback instead of Cloudflare's own Gemini fallback) —
    # added 2026-08-18 because Cloudflare's format errors and Gemini's
    # slow/exhausted responses were making image saves take 16-95s.
    groq_api_key: str = ""
    # Groq deprecated qwen3.6-27b on 2026-09-14; qwen3.8-27b is its
    # documented multimodal successor. Keep this as the fallback default;
    # an explicit GROQ_VISION_MODEL environment value still takes precedence.
    groq_vision_model: str = "qwen/qwen3.8-27b"
    groq_text_model: str = "openai/gpt-oss-20b"

    firecrawl_api_key: str = ""
    firecrawl_api_url: str = "https://api.firecrawl.dev"

    gemini_api_key: str
    gemini_model: str = "gemini-3.6-flash"
    gemini_embedding_model: str = "gemini-embedding-2"
    # r138: Gemini reads a text message the local rules are not sure of
    # (app/understanding.py); "off" sends it to the small model as before.
    # What it may spend: the key is prepaid and the user asked that it never
    # run up their card. Prices are set above Google's (3.6 Flash was listed
    # at $0.75/$3.75 per million tokens in 2026, $1.50/$7.50 from 2027) so
    # the estimate runs high and the cap bites early.
    understanding_mode: Literal["off", "decide"] = "decide"
    # r148: "cloud_first" -- the model reads every message but the few the
    # rules are sure of (an answer to Nota's own question, a number, a link,
    # a sum), and the rules take what it cannot read. "rules_first" is r138:
    # the rules first, the model for what none of them takes.
    routing_mode: Literal["rules_first", "cloud_first"] = "rules_first"
    # r173: the reader may look things up before it answers (app/lookups.py).
    # Off until a live round with the real model shows it reads the usual
    # messages as before (the user, 11/29: the fixes go out tonight, this
    # after the round). LOOKUPS=true in .env turns it on.
    lookups: bool = False
    # Groq's free gpt-oss-120b until the user tops up Gemini (「…
    # 」, 2026-10-18); its prices count as 0 -- only the daily cap applies.
    understanding_provider: Literal["groq", "gemini"] = "groq"
    groq_understanding_model: str = "openai/gpt-oss-120b"
    # r160: reads the message when the model above is busy (429) or fails --
    # its own per-minute limit, same free tier. "" turns it off.
    groq_understanding_fallback_model: str = "openai/gpt-oss-20b"
    gemini_daily_call_cap: int = Field(default=100, ge=0, le=5000)
    gemini_monthly_budget_usd: float = Field(default=2.0, ge=0, le=100)
    gemini_input_usd_per_mtok: float = Field(default=2.0, gt=0)
    gemini_output_usd_per_mtok: float = Field(default=10.0, gt=0)
    embedding_dimensions: int = Field(default=1024, ge=128, le=3072)
    embedding_provider: Literal["cloudflare", "local"] = "cloudflare"
    local_embedding_base_url: str = ""
    local_embedding_model: str = "multilingual-e5-small"
    local_embedding_dimensions: int = Field(default=384, ge=128, le=3072)
    embedding_reindex_batch_size: int = Field(default=16, ge=1, le=128)
    embedding_reindex_pause_seconds: float = Field(default=1.0, ge=0, le=3600)
    embedding_reindex_max_temperature_celsius: float = Field(default=75.0, ge=40, le=95)
    # Disabled by default.  When explicitly set to 5-10, the production
    # Cloudflare result remains authoritative while a sampled local search is
    # run asynchronously for comparison and latency logging.
    embedding_shadow_percent: int = Field(default=0, ge=0, le=100)

    public_base_url: str = ""
    download_signing_key: str

    # SQLite remains available only for local development and the existing test
    # suite while the production data is migrated.  A production process must
    # be configured with PostgreSQL explicitly; it must never silently create
    # a local SQLite database because DATABASE_URL was omitted.
    app_environment: Literal["development", "test", "production"] = "development"
    database_url: str = ""
    database_connect_timeout_seconds: int = Field(default=10, ge=1, le=120)
    database_pool_min_size: int = Field(default=1, ge=1, le=20)
    database_pool_max_size: int = Field(default=8, ge=1, le=100)
    tenant_namespace_uuid: UUID | None = None

    data_dir: Path = Path("./data")
    max_file_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    max_webhook_body_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)
    webhook_rate_limit_per_minute: int = Field(default=120, ge=1, le=10_000)
    # A leaked or repeatedly-clicked signed link cannot be forged (HMAC +
    # a long signing key), but it stays valid for the full TTL below and
    # /preview does real per-request work (Telegram fetch, decode, resize,
    # re-encode). Keyed by the token itself, not by IP, since the threat is
    # "one link replayed a lot", not "one source hitting the endpoint" —
    # the webhook limiter's threat model doesn't fit here (r30).
    download_rate_limit_per_minute: int = Field(default=30, ge=1, le=10_000)
    download_link_ttl_seconds: int = Field(default=600, ge=60, le=86_400)
    worker_poll_seconds: float = Field(default=0.2, ge=0.1, le=60)
    # Each worker mostly waits on remote AI/LINE API responses rather than
    # using CPU, so raising this is a queue-contention fix, not a resource
    # trade-off, on hardware with room to spare (confirmed 4 CPU cores /
    # ~6GB free RAM on the current deployment target). More in-flight
    # messages can be processed concurrently instead of queuing behind
    # whichever earlier message is still mid-pipeline.
    worker_concurrency: int = Field(default=4, ge=1, le=8)
    max_job_attempts: int = Field(default=2, ge=1, le=20)
    # PostgreSQL only: workers claim jobs/storage deletions immediately on
    # LISTEN/NOTIFY instead of polling every worker_poll_seconds, so this only
    # bounds the worst case (a missed/undelivered notify, or a delayed
    # retry's available_at coming due) rather than the normal wake-up
    # latency. Shared across every NOTIFY-driven loop -- SQLite has no
    # LISTEN/NOTIFY and keeps using worker_poll_seconds unchanged regardless.
    notify_wake_fallback_poll_seconds: float = Field(default=5.0, ge=0.2, le=60)
    job_notify_channel: str = "ai_notebook_new_job"
    storage_cleanup_notify_channel: str = "ai_notebook_storage_cleanup"
    # r60: the reminder delivery loop polled claim_next_delivery() every
    # reminder_poll_seconds (default 1s) forever, even with nothing scheduled
    # for hours -- the one background loop r55 (LISTEN/NOTIFY) never reached.
    # Unlike the job queue, "work exists" here is a due_at clock passing, not
    # only a new row appearing, so this NOTIFY cannot replace the poll the
    # way r55 did for jobs; it only wakes the loop promptly when a
    # create/reschedule adds work, while notify_wake_fallback_poll_seconds
    # (5s, shared with the other NOTIFY loops) still catches a due_at that
    # simply arrives -- a straightforward 5x reduction in steady-state polls
    # versus the current 1s interval, not a claim of zero polling.
    reminder_notify_channel: str = "ai_notebook_reminder_ready"
    # When work outlasts this, the "…" notice goes out on the inbound
    # reply token -- which is the one FREE send this message gets. Spending it
    # on a placeholder forces the real answer onto the metered push channel,
    # so with the monthly push quota exhausted the user is left looking at
    # "…" and never receives the answer at all (observed repeatedly
    # through 2026-08-25). The notice only genuinely helps when the token
    # would have expired unused anyway, so it must fire as close to
    # Processor.REPLY_TOKEN_MAX_AGE_SECONDS (55s, this app's own working
    # estimate of LINE's cutoff -- LINE does not publish an exact figure) as
    # is safe, not early. It cannot equal that ceiling: the token's own
    # eligibility was already decided once at job start from the *original*
    # LINE event timestamp, not from this notice's local clock, so a few
    # hundred ms of queue/scheduling jitter between those two clocks is
    # normal even with LISTEN/NOTIFY (r55) making pickup near-instant. 2s
    # covers that jitter plus the reply_text() call itself without giving
    # back the meaningful slack 40s (r53) or even 50s (r56) wasted for
    # every job finishing in that window.
    slow_response_notice_seconds: float = Field(default=53.0, ge=0.01, le=55)
    reminder_poll_seconds: float = Field(default=1.0, ge=0.2, le=60)
    max_reminder_attempts: int = Field(default=2, ge=1, le=10)
    # r165: group_context_ttl_seconds (7 days) is gone -- nothing read it; a group's
    # cached messages expire after group_handoff_ttl_seconds.
    group_handoff_ttl_seconds: int = Field(default=10 * 60, ge=60, le=86_400)
    group_context_max_bytes: int = Field(default=1024 * 1024 * 1024, ge=1)
    # "Recent conversation" fed to the model as context for the message it is
    # answering right now (Processor._conversation_context_text() /
    # _retrieval_conversation_context()) had no age bound at all -- only a
    # row count -- so a quiet scope's last 12 turns could span weeks. A real
    # 2026-08-30 case: a family group's context included six-to-fourteen-day-
    # old exchanges from unrelated past misfires ("…"/"…"/"…", the
    # exact bug class r56 fixed going forward), and a brand new, genuinely
    # content-free "@mention with nothing else" message inherited that stale
    # noise as its only context, producing a generic, seemingly-random reply
    # even though the same input against a clean context (live-tested against
    # both Cloudflare and Groq) produced an obviously sensible one. Deliberately
    # NOT applied to Processor._conversation_history_hits(), which is a
    # different feature (deliberately searching back through history for
    # content the user is now asking to retrieve) that needs its longer
    # lookback intact.
    conversation_context_ttl_seconds: int = Field(default=24 * 60 * 60, ge=60)
    log_level: str = "INFO"
    json_logs: bool = True
    metrics_enabled: bool = False
    metrics_auth_token: str = ""

    @field_validator("public_base_url")
    @classmethod
    def normalize_public_base_url(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("firecrawl_api_url")
    @classmethod
    def normalize_firecrawl_api_url(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("database_url")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        return value.strip()

    @field_validator("data_dir", "cloudflare_api_token_file", mode="before")
    @classmethod
    def normalize_path(cls, value: str | Path) -> Path:
        return Path(value).expanduser()

    @model_validator(mode="after")
    def validate_production_configuration(self) -> Settings:
        if self.database_url and not self.database_url.startswith(
            ("postgresql://", "postgres://")
        ):
            raise ValueError("DATABASE_URL must be a PostgreSQL connection URL")

        if self.database_pool_min_size > self.database_pool_max_size:
            raise ValueError("DATABASE_POOL_MIN_SIZE must not exceed DATABASE_POOL_MAX_SIZE")

        if self.app_environment != "production":
            return self

        if not self.database_url:
            raise ValueError("DATABASE_URL is required in production")
        if self.tenant_namespace_uuid is None:
            raise ValueError("TENANT_NAMESPACE_UUID is required in production")
        parsed_public_url = urlparse(self.public_base_url)
        if parsed_public_url.scheme != "https" or not parsed_public_url.netloc:
            raise ValueError("PUBLIC_BASE_URL must be an absolute HTTPS URL in production")
        if len(self.download_signing_key.strip()) < 32:
            raise ValueError(
                "DOWNLOAD_SIGNING_KEY must contain at least 32 characters in production"
            )
        for name, value in (
            ("LINE_CHANNEL_SECRET", self.line_channel_secret),
            ("LINE_CHANNEL_ACCESS_TOKEN", self.line_channel_access_token),
            ("TELEGRAM_BOT_TOKEN", self.telegram_bot_token),
            ("TELEGRAM_STORAGE_CHAT_ID", self.telegram_storage_chat_id),
            ("GEMINI_API_KEY", self.gemini_api_key),
        ):
            if not value.strip():
                raise ValueError(f"{name} is required in production")
        if self.metrics_enabled and len(self.metrics_auth_token.strip()) < 32:
            raise ValueError(
                "METRICS_AUTH_TOKEN must contain at least 32 characters when metrics are enabled"
            )
        return self

    @property
    def database_path(self) -> Path:
        return self.data_dir / "notebook.db"

    @property
    def uses_postgres(self) -> bool:
        return bool(self.database_url)

    @property
    def temp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def group_context_dir(self) -> Path:
        return self.data_dir / "group-context"

    @property
    def download_cache_dir(self) -> Path:
        return self.data_dir / "download-cache"

    @property
    def resolved_cloudflare_api_token(self) -> str:
        if self.cloudflare_api_token.strip():
            return self.cloudflare_api_token.strip()
        try:
            token = self.cloudflare_api_token_file.read_text(encoding="utf-8").strip()
        except OSError as error:
            raise ValueError("Cloudflare API Token 尚未設定") from error
        if not token:
            raise ValueError("Cloudflare API Token 尚未設定")
        return token

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.group_context_dir.mkdir(parents=True, exist_ok=True)
        self.download_cache_dir.mkdir(parents=True, exist_ok=True)
