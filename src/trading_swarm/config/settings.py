from __future__ import annotations

import os

from pydantic import BaseModel

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict  # type: ignore[import-not-found]
except ImportError:
    BaseSettings = BaseModel  # type: ignore[assignment,misc]
    SettingsConfigDict = None  # type: ignore[assignment,misc]


class Settings(BaseSettings):
    if SettingsConfigDict is not None:
        model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenRouter
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_app_name: str = "trading-swarm-arena"
    openrouter_max_concurrency: int = 16

    # Groq Free-Tier Fallback (OpenAI-compatible API)
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_fallback_enabled: bool = True
    groq_fallback_models: str = "llama-3.3-70b-versatile,llama-3.1-8b-instant"

    # NSE MCP Data Hub (official NSE Streamable HTTP MCP endpoints)
    market_data_mode: str = "synthetic"  # synthetic | replay | mcp_stdio | mcp_sse | mcp_http
    nse_mcp_url: str = "https://mcp.nseindia.in/cmmkt/mcp"
    nse_cm_market_mcp_url: str = "https://mcp.nseindia.in/cmmkt/mcp"
    nse_bhavcopy_mcp_url: str = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
    nse_mcp_command: str = ""
    nse_mcp_args: str = ""
    nse_mcp_tool_allowlist: str = (
        "get_quote,get_ohlcv,get_indices,get_market_status,get_stock_info"
    )
    mcp_stale_after_seconds: int = 30
    mcp_circuit_failure_threshold: int = 3

    # Execution defaults
    fee_model: str = "REALISTIC_NSE"  # ZERO_FEE | REALISTIC_NSE
    default_slippage_bps: int = 5
    default_round_deadline_seconds: float = 45.0
    max_volume_participation_pct: float = 10.0

    # Dynamic Team Lead Swarm defaults (MVP: 5-10 teams x 4 agents)
    max_active_subagents_per_team: int = 4
    max_spawn_depth: int = 1
    max_spawns_per_tick: int = 6

    # Python analysis sandbox
    sandbox_mode: str = "restricted_local"  # docker | restricted_local
    sandbox_docker_image: str = "trading-swarm-python-sandbox:latest"
    sandbox_timeout_seconds: float = 10.0
    sandbox_memory_mb: int = 256
    sandbox_cpu_limit: float = 0.5
    sandbox_max_concurrent: int = 10
    sandbox_max_output_bytes: int = 65536

    # Persistence
    database_url: str = "postgresql+asyncpg://swarm:swarm_dev_password@localhost:5432/trading_swarm"
    redis_url: str = "redis://localhost:6379/0"

    @property
    def mcp_allowlist(self) -> frozenset[str]:
        return frozenset(
            item.strip() for item in self.nse_mcp_tool_allowlist.split(",") if item.strip()
        )


def get_settings() -> Settings:
    if SettingsConfigDict is not None:
        return Settings()
    overrides = {
        name: os.environ[name.upper()]
        for name in Settings.model_fields
        if name.upper() in os.environ
    }
    return Settings(**overrides)
