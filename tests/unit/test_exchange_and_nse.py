from __future__ import annotations

from datetime import datetime, timezone

import pytest

from trading_swarm.config.nse import (
    calculate_nse_fees_paise,
    is_nse_market_open,
    is_valid_nse_tick,
)
from trading_swarm.domain.models import (
    MarketQuote,
    MarketSnapshot,
    OrderIntent,
    OrderStatus,
    OrderType,
    ProductType,
    QuoteStatus,
    RiskLimits,
    Side,
    TeamConfig,
    UniverseConfig,
)
from trading_swarm.exchange.engine import PaperExchangeEngine


def _make_team(
    team_id: str = "t1",
    cash_paise: int = 100_000_000,  # ₹10,00,000
    symbols: list[str] | None = None,
    max_position_pct: float = 50.0,
    max_orders_per_tick: int = 5,
    allow_short: bool = False,
) -> TeamConfig:
    return TeamConfig(
        team_id=team_id,
        name=f"Team {team_id}",
        starting_cash_paise=cash_paise,
        universe=UniverseConfig(
            symbols=symbols or ["RELIANCE", "TCS", "INFY"],
            allowed_products=[ProductType.CNC, ProductType.MIS],
            allow_short=allow_short,
        ),
        risk_limits=RiskLimits(
            max_position_pct=max_position_pct,
            max_gross_exposure_pct=100.0,
            max_orders_per_tick=max_orders_per_tick,
            max_daily_drawdown_pct=10.0,
        ),
    )


def _snap(tick_id: int = 1, prices: dict[str, int] | None = None, **quote_overrides) -> MarketSnapshot:
    prices = prices or {"RELIANCE": 250000, "TCS": 400000, "INFY": 150000}
    quotes = {
        sym: MarketQuote(symbol=sym, ltp_paise=p, volume=100_000, **quote_overrides)
        for sym, p in prices.items()
    }
    return MarketSnapshot(tournament_id="tour-1", tick_id=tick_id, quotes=quotes)


def test_nse_tick_and_market_hours() -> None:
    assert is_valid_nse_tick(250005)
    assert not is_valid_nse_tick(250003)
    assert not is_valid_nse_tick(0)

    # Wednesday 2026-12-30 04:30 UTC == 10:00 IST (open)
    assert is_nse_market_open(datetime(2026, 12, 30, 4, 30, tzinfo=timezone.utc))
    # Wednesday 2026-12-30 11:00 UTC == 16:30 IST (closed)
    assert not is_nse_market_open(datetime(2026, 12, 30, 11, 0, tzinfo=timezone.utc))
    # Sunday 2026-12-27 05:00 UTC == 10:30 IST (closed weekend)
    assert not is_nse_market_open(datetime(2026, 12, 27, 5, 0, tzinfo=timezone.utc))
    # Holiday 2026-01-26 05:00 UTC (Republic Day)
    assert not is_nse_market_open(datetime(2026, 1, 26, 5, 0, tzinfo=timezone.utc))


def test_nse_fee_schedule_zero_vs_realistic() -> None:
    zero = calculate_nse_fees_paise(
        turnover_paise=10_000_000, side="BUY", product="CNC", fee_model="ZERO_FEE"
    )
    assert zero.total_paise == 0

    cnc = calculate_nse_fees_paise(
        turnover_paise=10_000_000, side="BUY", product="CNC", fee_model="REALISTIC_NSE"
    )
    assert cnc.brokerage_paise == 0
    assert cnc.stt_paise == 10_000
    assert cnc.stamp_duty_paise == 1_500
    assert cnc.total_paise > cnc.stt_paise

    mis = calculate_nse_fees_paise(
        turnover_paise=100_000_000, side="SELL", product="MIS", fee_model="REALISTIC_NSE"
    )
    # ₹20 brokerage cap = 2000 paise
    assert mis.brokerage_paise == 2000
    assert mis.stamp_duty_paise == 0
    assert mis.stt_paise == 25_000


def test_buy_sell_roundtrip_and_ledger_invariant() -> None:
    ex = PaperExchangeEngine(tournament_id="tour-1", fee_model="REALISTIC_NSE", slippage_bps=5)
    ex.register_team(_make_team())

    snap1 = _snap(1, {"RELIANCE": 250000})
    buy = ex.submit_order(
        team_id="t1",
        intent=OrderIntent(client_order_id="b1", symbol="RELIANCE", side=Side.BUY, quantity=10),
        snapshot=snap1,
    )
    assert buy.status == OrderStatus.FILLED
    ex.assert_ledger_invariant("t1", snap1)

    snap2 = _snap(2, {"RELIANCE": 260000})
    sell = ex.submit_order(
        team_id="t1",
        intent=OrderIntent(client_order_id="s1", symbol="RELIANCE", side=Side.SELL, quantity=10),
        snapshot=snap2,
    )
    assert sell.status == OrderStatus.FILLED
    eq = ex.compute_equity("t1", snap2)
    assert eq.total_equity_paise > 100_000_000  # profitable after ₹100 move up
    ex.assert_ledger_invariant("t1", snap2)


def test_idempotency_prevents_double_fill() -> None:
    ex = PaperExchangeEngine(tournament_id="tour-1", fee_model="ZERO_FEE", slippage_bps=0)
    ex.register_team(_make_team())
    snap = _snap(1)
    intent = OrderIntent(client_order_id="dup-1", symbol="RELIANCE", side=Side.BUY, quantity=5)

    o1 = ex.submit_order(team_id="t1", intent=intent, snapshot=snap)
    o2 = ex.submit_order(team_id="t1", intent=intent, snapshot=snap)
    assert o1.id == o2.id
    assert ex.teams["t1"].positions[("RELIANCE", ProductType.CNC)].quantity == 5


def test_risk_gate_blocks_violations() -> None:
    ex = PaperExchangeEngine(tournament_id="tour-1", fee_model="ZERO_FEE", slippage_bps=0)
    ex.register_team(_make_team(symbols=["RELIANCE"], max_position_pct=20.0))
    snap = _snap(1, {"RELIANCE": 250000, "ZOMATO": 20000})

    # Out-of-universe symbol
    o_uni = ex.submit_order(
        team_id="t1",
        intent=OrderIntent(symbol="ZOMATO", side=Side.BUY, quantity=1),
        snapshot=snap,
    )
    assert o_uni.status == OrderStatus.REJECTED
    assert "ERR_SYMBOL_NOT_ALLOWED" in (o_uni.reject_reason or "")

    # CNC short selling blocked
    o_short = ex.submit_order(
        team_id="t1",
        intent=OrderIntent(symbol="RELIANCE", side=Side.SELL, quantity=1, product=ProductType.CNC),
        snapshot=snap,
    )
    assert o_short.status == OrderStatus.REJECTED
    assert "ERR_CNC_SHORT_NOT_ALLOWED" in (o_short.reject_reason or "")

    # Invalid ₹0.05 tick size
    o_tick = ex.submit_order(
        team_id="t1",
        intent=OrderIntent(
            symbol="RELIANCE",
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            limit_price_paise=250003,
            quantity=1,
        ),
        snapshot=snap,
    )
    assert o_tick.status == OrderStatus.REJECTED
    assert "ERR_INVALID_TICK_SIZE" in (o_tick.reject_reason or "")

    # Exceeds max_position_pct (20% of ₹10L = ₹2L; 100 * ₹2500 = ₹2.5L)
    o_pos = ex.submit_order(
        team_id="t1",
        intent=OrderIntent(symbol="RELIANCE", side=Side.BUY, quantity=100),
        snapshot=snap,
    )
    assert o_pos.status == OrderStatus.REJECTED
    assert "ERR_MAX_POSITION_PCT" in (o_pos.reject_reason or "")


def test_circuit_lock_and_stale_quote_rejected() -> None:
    ex = PaperExchangeEngine(tournament_id="tour-1")
    ex.register_team(_make_team())

    uc_snap = _snap(1, {"RELIANCE": 250000}, upper_circuit_paise=250000)
    buy_uc = ex.submit_order(
        team_id="t1",
        intent=OrderIntent(symbol="RELIANCE", side=Side.BUY, quantity=1),
        snapshot=uc_snap,
    )
    assert buy_uc.status == OrderStatus.REJECTED
    assert "ERR_UPPER_CIRCUIT_LOCK" in (buy_uc.reject_reason or "")

    stale_snap = _snap(2, {"RELIANCE": 250000}, status=QuoteStatus.STALE)
    buy_stale = ex.submit_order(
        team_id="t1",
        intent=OrderIntent(symbol="RELIANCE", side=Side.BUY, quantity=1),
        snapshot=stale_snap,
    )
    assert buy_stale.status == OrderStatus.REJECTED
    assert "ERR_QUOTE_UNAVAILABLE" in (buy_stale.reject_reason or "")


def test_mis_auto_square_off_at_settlement() -> None:
    ex = PaperExchangeEngine(tournament_id="tour-1", fee_model="ZERO_FEE", slippage_bps=0)
    ex.register_team(_make_team(max_position_pct=100.0))

    snap1 = _snap(1, {"RELIANCE": 250000})
    ex.submit_order(
        team_id="t1",
        intent=OrderIntent(
            symbol="RELIANCE", side=Side.BUY, product=ProductType.MIS, quantity=10
        ),
        snapshot=snap1,
    )
    assert ex.teams["t1"].positions[("RELIANCE", ProductType.MIS)].quantity == 10

    snap2 = _snap(2, {"RELIANCE": 255000})
    ex.square_off_mis(snap2)
    assert ex.teams["t1"].positions[("RELIANCE", ProductType.MIS)].quantity == 0
    ex.assert_ledger_invariant("t1", snap2)
