from __future__ import annotations

from dataclasses import dataclass

from trading_swarm.config.nse import is_valid_nse_tick
from trading_swarm.domain.models import (
    MarketQuote,
    OrderIntent,
    OrderType,
    ProductType,
    QuoteStatus,
    Side,
    TeamState,
    TeamStatus,
)


@dataclass(frozen=True)
class RiskCheckResult:
    allowed: bool
    reason_code: str | None = None
    message: str | None = None


def evaluate_pre_trade_risk(
    *,
    team: TeamState,
    intent: OrderIntent,
    quote: MarketQuote | None,
    current_equity_paise: int,
    current_gross_exposure_paise: int,
) -> RiskCheckResult:
    """Deterministic non-LLM risk gate enforced unconditionally before matching."""
    if team.status != TeamStatus.ACTIVE:
        return RiskCheckResult(False, "ERR_TEAM_NOT_ACTIVE", f"Team status is {team.status.value}")

    cfg = team.config
    symbol = intent.symbol.upper()

    if symbol not in {s.upper() for s in cfg.universe.symbols}:
        return RiskCheckResult(
            False, "ERR_SYMBOL_NOT_ALLOWED", f"{symbol} is outside team trading universe"
        )

    if intent.product not in cfg.universe.allowed_products:
        return RiskCheckResult(
            False,
            "ERR_PRODUCT_NOT_ALLOWED",
            f"Product {intent.product.value} is not enabled for this team",
        )

    if team.orders_this_tick >= cfg.risk_limits.max_orders_per_tick:
        return RiskCheckResult(
            False,
            "ERR_MAX_ORDERS_PER_TICK",
            f"Exceeded max {cfg.risk_limits.max_orders_per_tick} orders this tick",
        )

    if intent.quantity <= 0:
        return RiskCheckResult(False, "ERR_INVALID_QTY", "Quantity must be a positive integer")

    # Tick-size validation for explicit limit/trigger prices
    if intent.order_type in {OrderType.LIMIT, OrderType.SL}:
        if intent.limit_price_paise is None:
            return RiskCheckResult(
                False, "ERR_MISSING_LIMIT_PRICE", "Limit price required for LIMIT/SL order"
            )
        if not is_valid_nse_tick(intent.limit_price_paise):
            return RiskCheckResult(
                False, "ERR_INVALID_TICK_SIZE", "Limit price must be a multiple of ₹0.05 (5 paise)"
            )

    if intent.order_type in {OrderType.SL, OrderType.SLM}:
        if intent.trigger_price_paise is None:
            return RiskCheckResult(
                False, "ERR_MISSING_TRIGGER_PRICE", "Trigger price required for SL/SLM order"
            )
        if not is_valid_nse_tick(intent.trigger_price_paise):
            return RiskCheckResult(
                False,
                "ERR_INVALID_TICK_SIZE",
                "Trigger price must be a multiple of ₹0.05 (5 paise)",
            )

    if quote is None:
        return RiskCheckResult(False, "ERR_UNKNOWN_SYMBOL", f"No market quote for {symbol}")

    if quote.status != QuoteStatus.OK:
        return RiskCheckResult(
            False, "ERR_QUOTE_UNAVAILABLE", f"{symbol} quote status is {quote.status.value}"
        )

    # Circuit limit lock check for market/crossing orders
    if intent.side == Side.BUY and quote.upper_circuit_paise is not None:
        if quote.ltp_paise >= quote.upper_circuit_paise and intent.order_type == OrderType.MARKET:
            return RiskCheckResult(
                False, "ERR_UPPER_CIRCUIT_LOCK", f"{symbol} is locked at upper circuit"
            )
    if intent.side == Side.SELL and quote.lower_circuit_paise is not None:
        if quote.ltp_paise <= quote.lower_circuit_paise and intent.order_type == OrderType.MARKET:
            return RiskCheckResult(
                False, "ERR_LOWER_CIRCUIT_LOCK", f"{symbol} is locked at lower circuit"
            )

    # Drawdown circuit breaker (prevents opening new risk when breached; allows exits)
    pos_key = (symbol, intent.product)
    pos = team.positions.get(pos_key)
    pos_qty = pos.quantity if pos else 0
    is_reducing_position = (
        (intent.side == Side.SELL and pos_qty > 0 and intent.quantity <= pos_qty)
        or (intent.side == Side.BUY and pos_qty < 0 and intent.quantity <= abs(pos_qty))
    )

    if team.peak_equity_paise > 0 and not is_reducing_position:
        dd_pct = ((team.peak_equity_paise - current_equity_paise) / team.peak_equity_paise) * 100
        if dd_pct >= cfg.risk_limits.max_daily_drawdown_pct:
            return RiskCheckResult(
                False,
                "ERR_DRAWDOWN_LIMIT",
                f"Drawdown {dd_pct:.2f}% reached limit {cfg.risk_limits.max_daily_drawdown_pct:.2f}%",
            )

    # Short-selling guard
    if intent.side == Side.SELL:
        available_to_sell = pos_qty - (pos.reserved_sell_qty if pos else 0)
        if intent.product == ProductType.CNC and intent.quantity > available_to_sell:
            return RiskCheckResult(
                False,
                "ERR_CNC_SHORT_NOT_ALLOWED",
                f"Cannot sell {intent.quantity} {symbol} CNC (available: {max(0, available_to_sell)})",
            )
        if intent.product == ProductType.MIS and not cfg.universe.allow_short:
            if intent.quantity > available_to_sell:
                return RiskCheckResult(
                    False,
                    "ERR_SHORT_NOT_ALLOWED",
                    f"Short selling disabled for {symbol} MIS",
                )

    # Position concentration & gross exposure checks (when increasing exposure)
    ref_price = intent.limit_price_paise or quote.ltp_paise
    order_notional = ref_price * intent.quantity
    if not is_reducing_position and current_equity_paise > 0:
        projected_qty = pos_qty + intent.quantity if intent.side == Side.BUY else pos_qty - intent.quantity
        projected_pos_value = abs(projected_qty) * ref_price
        max_pos_value = int(current_equity_paise * (cfg.risk_limits.max_position_pct / 100.0))
        if projected_pos_value > max_pos_value:
            return RiskCheckResult(
                False,
                "ERR_MAX_POSITION_PCT",
                f"Projected position exceeds {cfg.risk_limits.max_position_pct:.1f}% equity limit",
            )

        projected_gross = current_gross_exposure_paise + order_notional
        max_gross = int(current_equity_paise * (cfg.risk_limits.max_gross_exposure_pct / 100.0))
        if projected_gross > max_gross:
            return RiskCheckResult(
                False,
                "ERR_MAX_GROSS_EXPOSURE",
                f"Projected gross exposure exceeds {cfg.risk_limits.max_gross_exposure_pct:.1f}% limit",
            )

    return RiskCheckResult(True)
