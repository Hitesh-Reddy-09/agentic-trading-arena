from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TournamentStatus(str, Enum):
    DRAFT = "DRAFT"
    PROVISIONED = "PROVISIONED"
    WARMUP = "WARMUP"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    SETTLING = "SETTLING"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"


class TeamStatus(str, Enum):
    ACTIVE = "ACTIVE"
    HOLD_ONLY = "HOLD_ONLY"
    DISQUALIFIED = "DISQUALIFIED"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    SL = "SL"
    SLM = "SLM"


class ProductType(str, Enum):
    CNC = "CNC"  # Equity Delivery
    MIS = "MIS"  # Equity Intraday (auto square-off)


class OrderStatus(str, Enum):
    RECEIVED = "RECEIVED"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


class QuoteStatus(str, Enum):
    OK = "OK"
    STALE = "STALE"
    HALTED = "HALTED"


class MarketQuote(BaseModel):
    symbol: str
    ltp_paise: int = Field(gt=0)
    open_paise: int | None = None
    high_paise: int | None = None
    low_paise: int | None = None
    close_paise: int | None = None
    volume: int = Field(default=100_000, ge=0)
    upper_circuit_paise: int | None = None
    lower_circuit_paise: int | None = None
    source_ts: datetime = Field(default_factory=utc_now)
    captured_at: datetime = Field(default_factory=utc_now)
    status: QuoteStatus = QuoteStatus.OK


class MarketSnapshot(BaseModel):
    tournament_id: str
    tick_id: int
    snapshot_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp_utc: datetime = Field(default_factory=utc_now)
    quotes: dict[str, MarketQuote]


class UniverseConfig(BaseModel):
    exchange: str = "NSE"
    symbols: list[str]
    allowed_products: list[ProductType] = Field(
        default_factory=lambda: [ProductType.CNC, ProductType.MIS]
    )
    allow_short: bool = False


class RiskLimits(BaseModel):
    max_position_pct: float = Field(default=25.0, gt=0, le=100)
    max_gross_exposure_pct: float = Field(default=100.0, gt=0, le=500)
    max_orders_per_tick: int = Field(default=5, ge=1)
    max_daily_drawdown_pct: float = Field(default=10.0, gt=0, le=100)


class LLMPolicy(BaseModel):
    lead_model: str = "openrouter/free"
    default_subagent_model: str = "openrouter/free"
    allowed_subagent_models: list[str] = Field(
        default_factory=lambda: [
            "openrouter/free",
            "google/gemini-2.5-flash",
            "openai/gpt-4.1-mini",
            "deepseek/deepseek-chat",
        ]
    )
    fallback_chain: list[str] = Field(
        default_factory=lambda: ["google/gemini-2.5-flash", "openai/gpt-4.1-mini"]
    )
    max_tokens_per_tick: int = Field(default=24000, ge=500)
    max_cost_usd_total: float = Field(default=10.0, gt=0)


class PythonSandboxPolicy(BaseModel):
    enabled: bool = True
    timeout_seconds: float = Field(default=10.0, gt=0, le=30)
    memory_mb: int = Field(default=256, ge=64, le=1024)
    cpu_limit: float = Field(default=0.5, gt=0, le=2.0)


class SwarmPolicy(BaseModel):
    mode: str = "DYNAMIC_LEAD"
    max_active_subagents: int = Field(default=4, ge=0, le=12)
    max_spawn_depth: int = Field(default=1, ge=0, le=2)
    max_spawns_per_tick: int = Field(default=6, ge=0, le=20)
    tick_deadline_seconds: float = Field(default=45.0, gt=0, le=300)
    python_sandbox: PythonSandboxPolicy = Field(default_factory=PythonSandboxPolicy)


class TeamConfig(BaseModel):
    team_id: str
    name: str
    starting_cash_paise: int = Field(gt=0)
    universe: UniverseConfig
    risk_limits: RiskLimits = Field(default_factory=RiskLimits)
    llm_policy: LLMPolicy = Field(default_factory=LLMPolicy)
    swarm_policy: SwarmPolicy = Field(default_factory=SwarmPolicy)


class OrderIntent(BaseModel):
    client_order_id: str = Field(default_factory=lambda: str(uuid4()))
    symbol: str
    side: Side
    order_type: OrderType = OrderType.MARKET
    product: ProductType = ProductType.CNC
    quantity: int = Field(gt=0)
    limit_price_paise: int | None = Field(default=None, gt=0)
    trigger_price_paise: int | None = Field(default=None, gt=0)
    rationale: str = ""


class Order(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    tournament_id: str
    team_id: str
    tick_id: int
    idempotency_key: str
    client_order_id: str
    symbol: str
    side: Side
    order_type: OrderType
    product: ProductType
    quantity: int
    limit_price_paise: int | None = None
    trigger_price_paise: int | None = None
    filled_qty: int = 0
    avg_fill_price_paise: int | None = None
    fees_paise: int = 0
    status: OrderStatus = OrderStatus.RECEIVED
    reject_reason: str | None = None
    rationale: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class Position(BaseModel):
    symbol: str
    product: ProductType
    quantity: int = 0  # positive = long, negative = short (MIS only if allowed)
    avg_cost_paise: int = 0
    total_cost_basis_paise: int = 0
    reserved_sell_qty: int = 0
    realized_pnl_paise: int = 0


class LedgerEntry(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    tournament_id: str
    team_id: str
    order_id: str | None = None
    tick_id: int
    account: str  # CASH_AVAIL | CASH_RESERVED | CLEARING | FEES | REALIZED_PNL
    symbol: str | None = None
    amount_paise: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class EquitySnapshot(BaseModel):
    tournament_id: str
    team_id: str
    tick_id: int
    total_equity_paise: int
    cash_total_paise: int
    holdings_value_paise: int
    realized_pnl_paise: int
    unrealized_pnl_paise: int
    cumulative_fees_paise: int
    drawdown_bps: int = 0


class TeamState(BaseModel):
    config: TeamConfig
    status: TeamStatus = TeamStatus.ACTIVE
    cash_available_paise: int
    cash_reserved_paise: int = 0
    cumulative_fees_paise: int = 0
    peak_equity_paise: int
    llm_spend_usd: float = 0.0
    llm_tokens_used: int = 0
    positions: dict[tuple[str, ProductType], Position] = Field(default_factory=dict)
    memory_notes: list[str] = Field(default_factory=list)
    orders_this_tick: int = 0
    used_fallback_count: int = 0
    timeout_count: int = 0

    def cash_total_paise(self) -> int:
        return self.cash_available_paise + self.cash_reserved_paise
