from __future__ import annotations

import hashlib
from decimal import ROUND_HALF_UP, Decimal

from trading_swarm.config.nse import calculate_nse_fees_paise
from trading_swarm.domain.models import (
    EquitySnapshot,
    LedgerEntry,
    MarketQuote,
    MarketSnapshot,
    Order,
    OrderIntent,
    OrderStatus,
    OrderType,
    Position,
    ProductType,
    Side,
    TeamConfig,
    TeamState,
)
from trading_swarm.exchange.risk_gate import evaluate_pre_trade_risk


def make_idempotency_key(team_id: str, tick_id: int, client_order_id: str) -> str:
    raw = f"{team_id}:{tick_id}:{client_order_id}".encode()
    return hashlib.sha256(raw).hexdigest()


def _apply_slippage_paise(price_paise: int, side: Side, slippage_bps: int) -> int:
    if slippage_bps <= 0:
        return price_paise
    factor = Decimal(1) + (
        Decimal(slippage_bps) / Decimal(10_000)
        if side == Side.BUY
        else -Decimal(slippage_bps) / Decimal(10_000)
    )
    adjusted = int((Decimal(price_paise) * factor).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return max(1, adjusted)


class PaperExchangeEngine:
    """Deterministic, integer-paise paper-trading exchange and double-entry ledger."""

    def __init__(
        self,
        *,
        tournament_id: str,
        fee_model: str = "REALISTIC_NSE",
        slippage_bps: int = 5,
        max_volume_participation_pct: float = 10.0,
    ) -> None:
        self.tournament_id = tournament_id
        self.fee_model = fee_model
        self.slippage_bps = slippage_bps
        self.max_volume_participation_pct = max_volume_participation_pct

        self.teams: dict[str, TeamState] = {}
        self.orders: dict[str, Order] = {}
        self._idempotency_index: dict[str, str] = {}
        self.ledger: list[LedgerEntry] = []
        self.equity_history: dict[str, list[EquitySnapshot]] = {}
        self.last_valid_prices: dict[str, int] = {}

    def register_team(self, config: TeamConfig) -> TeamState:
        if config.team_id in self.teams:
            raise ValueError(f"Team {config.team_id} already registered")
        state = TeamState(
            config=config,
            cash_available_paise=config.starting_cash_paise,
            peak_equity_paise=config.starting_cash_paise,
        )
        self.teams[config.team_id] = state
        self.equity_history[config.team_id] = []
        self._write_ledger(
            team_id=config.team_id,
            tick_id=0,
            account="CASH_AVAIL",
            amount_paise=config.starting_cash_paise,
            metadata={"event": "INITIAL_FUNDING"},
        )
        return state

    def _write_ledger(
        self,
        *,
        team_id: str,
        tick_id: int,
        account: str,
        amount_paise: int,
        order_id: str | None = None,
        symbol: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.ledger.append(
            LedgerEntry(
                tournament_id=self.tournament_id,
                team_id=team_id,
                order_id=order_id,
                tick_id=tick_id,
                account=account,
                symbol=symbol,
                amount_paise=amount_paise,
                metadata=metadata or {},
            )
        )

    def _mark_prices(self, snapshot: MarketSnapshot) -> None:
        for sym, q in snapshot.quotes.items():
            if q.ltp_paise > 0:
                self.last_valid_prices[sym.upper()] = q.ltp_paise

    def compute_equity(self, team_id: str, snapshot: MarketSnapshot | None = None) -> EquitySnapshot:
        team = self.teams[team_id]
        if snapshot is not None:
            self._mark_prices(snapshot)
        holdings_val = 0
        realized = 0
        unrealized = 0
        for (sym, _prod), pos in team.positions.items():
            realized += pos.realized_pnl_paise
            if pos.quantity == 0:
                continue
            ltp = self.last_valid_prices.get(sym.upper(), pos.avg_cost_paise)
            market_val = pos.quantity * ltp
            holdings_val += market_val
            unrealized += market_val - pos.total_cost_basis_paise

        cash_total = team.cash_total_paise()
        total_equity = cash_total + holdings_val
        if total_equity > team.peak_equity_paise:
            team.peak_equity_paise = total_equity

        dd_bps = 0
        if team.peak_equity_paise > 0:
            dd_bps = max(
                0,
                int(
                    (
                        Decimal(team.peak_equity_paise - total_equity)
                        / Decimal(team.peak_equity_paise)
                    )
                    * Decimal(10_000)
                ),
            )

        return EquitySnapshot(
            tournament_id=self.tournament_id,
            team_id=team_id,
            tick_id=snapshot.tick_id if snapshot else 0,
            total_equity_paise=total_equity,
            cash_total_paise=cash_total,
            holdings_value_paise=holdings_val,
            realized_pnl_paise=realized,
            unrealized_pnl_paise=unrealized,
            cumulative_fees_paise=team.cumulative_fees_paise,
            drawdown_bps=dd_bps,
        )

    def _gross_exposure_paise(self, team: TeamState) -> int:
        total = 0
        for (sym, _prod), pos in team.positions.items():
            if pos.quantity != 0:
                ltp = self.last_valid_prices.get(sym.upper(), pos.avg_cost_paise)
                total += abs(pos.quantity) * ltp
        return total

    def start_tick(self) -> None:
        for team in self.teams.values():
            team.orders_this_tick = 0

    def submit_order(
        self,
        *,
        team_id: str,
        intent: OrderIntent,
        snapshot: MarketSnapshot,
    ) -> Order:
        self._mark_prices(snapshot)
        team = self.teams[team_id]
        idem_key = make_idempotency_key(team_id, snapshot.tick_id, intent.client_order_id)

        # Idempotency check
        if idem_key in self._idempotency_index:
            return self.orders[self._idempotency_index[idem_key]]

        symbol = intent.symbol.upper()
        quote = snapshot.quotes.get(symbol)
        eq_snap = self.compute_equity(team_id, snapshot)
        gross = self._gross_exposure_paise(team)

        order = Order(
            tournament_id=self.tournament_id,
            team_id=team_id,
            tick_id=snapshot.tick_id,
            idempotency_key=idem_key,
            client_order_id=intent.client_order_id,
            symbol=symbol,
            side=intent.side,
            order_type=intent.order_type,
            product=intent.product,
            quantity=intent.quantity,
            limit_price_paise=intent.limit_price_paise,
            trigger_price_paise=intent.trigger_price_paise,
            rationale=intent.rationale,
        )
        self.orders[order.id] = order
        self._idempotency_index[idem_key] = order.id

        # Non-LLM deterministic risk gate
        check = evaluate_pre_trade_risk(
            team=team,
            intent=intent,
            quote=quote,
            current_equity_paise=eq_snap.total_equity_paise,
            current_gross_exposure_paise=gross,
        )
        if not check.allowed:
            order.status = OrderStatus.REJECTED
            order.reject_reason = f"{check.reason_code}: {check.message}"
            return order

        assert quote is not None

        # Reserve funds for BUY (estimate with slippage + fee cushion)
        if order.side == Side.BUY:
            ref_price = order.limit_price_paise or _apply_slippage_paise(
                quote.ltp_paise, Side.BUY, self.slippage_bps
            )
            est_turnover = ref_price * order.quantity
            est_fees = calculate_nse_fees_paise(
                turnover_paise=est_turnover,
                side="BUY",
                product=order.product.value,
                fee_model=self.fee_model,
            ).total_paise
            required = est_turnover + est_fees
            if team.cash_available_paise < required:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"ERR_INSUFFICIENT_CASH: need {required} paise, have {team.cash_available_paise}"
                )
                return order

            team.cash_available_paise -= required
            team.cash_reserved_paise += required
            self._write_ledger(
                team_id=team_id,
                order_id=order.id,
                tick_id=snapshot.tick_id,
                account="CASH_RESERVED",
                symbol=symbol,
                amount_paise=required,
                metadata={"event": "RESERVE_BUY"},
            )
            self._try_match(order, quote, reserved_cash=required)
        else:
            pos_key = (symbol, order.product)
            pos = team.positions.get(pos_key)
            if pos and pos.quantity > 0:
                reserve_qty = min(order.quantity, max(0, pos.quantity - pos.reserved_sell_qty))
                pos.reserved_sell_qty += reserve_qty
            else:
                reserve_qty = 0
            self._try_match(order, quote, reserved_cash=0, reserved_sell_qty=reserve_qty)

        team.orders_this_tick += 1
        return order

    def _can_trigger(self, order: Order, quote: MarketQuote) -> bool:
        if order.order_type == OrderType.MARKET:
            return True
        if order.order_type == OrderType.LIMIT:
            assert order.limit_price_paise is not None
            return (
                quote.ltp_paise <= order.limit_price_paise
                if order.side == Side.BUY
                else quote.ltp_paise >= order.limit_price_paise
            )
        if order.order_type in {OrderType.SL, OrderType.SLM}:
            assert order.trigger_price_paise is not None
            triggered = (
                quote.ltp_paise >= order.trigger_price_paise
                if order.side == Side.BUY
                else quote.ltp_paise <= order.trigger_price_paise
            )
            if not triggered:
                return False
            if order.order_type == OrderType.SL and order.limit_price_paise is not None:
                return (
                    quote.ltp_paise <= order.limit_price_paise
                    if order.side == Side.BUY
                    else quote.ltp_paise >= order.limit_price_paise
                )
            return True
        return False

    def _try_match(
        self,
        order: Order,
        quote: MarketQuote,
        *,
        reserved_cash: int = 0,
        reserved_sell_qty: int = 0,
    ) -> None:
        team = self.teams[order.team_id]
        if not self._can_trigger(order, quote):
            order.status = OrderStatus.OPEN
            return

        # Volume participation cap for realistic liquidity
        max_fill_qty = order.quantity
        if quote.volume > 0 and self.max_volume_participation_pct > 0:
            cap = int(quote.volume * (self.max_volume_participation_pct / 100.0))
            if cap >= 1:
                max_fill_qty = min(order.quantity, cap)
            else:
                order.status = OrderStatus.OPEN
                return
        elif quote.volume == 0:
            order.status = OrderStatus.OPEN
            return

        fill_qty = max_fill_qty
        base_price = quote.ltp_paise
        fill_price = (
            _apply_slippage_paise(base_price, order.side, self.slippage_bps)
            if order.order_type in {OrderType.MARKET, OrderType.SLM}
            else min(base_price, order.limit_price_paise)
            if order.side == Side.BUY and order.limit_price_paise
            else max(base_price, order.limit_price_paise)
            if order.side == Side.SELL and order.limit_price_paise
            else base_price
        )

        # Respect circuit bounds on fill price
        if quote.upper_circuit_paise is not None:
            fill_price = min(fill_price, quote.upper_circuit_paise)
        if quote.lower_circuit_paise is not None:
            fill_price = max(fill_price, quote.lower_circuit_paise)

        turnover = fill_price * fill_qty
        fees = calculate_nse_fees_paise(
            turnover_paise=turnover,
            side=order.side.value,
            product=order.product.value,
            fee_model=self.fee_model,
        ).total_paise

        pos_key = (order.symbol, order.product)
        pos = team.positions.get(pos_key)
        if pos is None:
            pos = Position(symbol=order.symbol, product=order.product)
            team.positions[pos_key] = pos

        if order.side == Side.BUY:
            actual_debit = turnover + fees
            # Release any leftover reservation
            refund = reserved_cash - actual_debit
            team.cash_reserved_paise -= reserved_cash
            team.cash_available_paise += refund
            if team.cash_available_paise < 0:
                # Defensive rollback if slippage pushed cost above reserve
                team.cash_available_paise -= refund
                team.cash_reserved_paise += reserved_cash
                order.status = OrderStatus.REJECTED
                order.reject_reason = "ERR_INSUFFICIENT_CASH_POST_SLIPPAGE"
                team.cash_reserved_paise -= reserved_cash
                team.cash_available_paise += reserved_cash
                return

            # Update exact signed cost basis (handles covering short positions too)
            if pos.quantity >= 0:
                pos.total_cost_basis_paise += fill_qty * fill_price
                pos.quantity += fill_qty
                pos.avg_cost_paise = pos.total_cost_basis_paise // pos.quantity if pos.quantity > 0 else 0
            else:
                cover_qty = min(fill_qty, abs(pos.quantity))
                # Proportion of short basis closed (exact integer arithmetic)
                closed_basis = (pos.total_cost_basis_paise * cover_qty) // pos.quantity
                cover_cost = cover_qty * fill_price
                pnl = (-closed_basis) - cover_cost
                pos.realized_pnl_paise += pnl
                pos.total_cost_basis_paise -= closed_basis
                pos.quantity += fill_qty
                if pos.quantity > 0:
                    pos.total_cost_basis_paise = pos.quantity * fill_price
                    pos.avg_cost_paise = fill_price
                elif pos.quantity == 0:
                    pos.total_cost_basis_paise = 0
                    pos.avg_cost_paise = 0
                else:
                    pos.avg_cost_paise = pos.total_cost_basis_paise // pos.quantity

            self._write_ledger(
                team_id=order.team_id,
                order_id=order.id,
                tick_id=order.tick_id,
                account="CLEARING",
                symbol=order.symbol,
                amount_paise=-turnover,
                metadata={"event": "FILL_BUY", "qty": fill_qty, "price_paise": fill_price},
            )
        else:  # SELL
            pos.reserved_sell_qty = max(0, pos.reserved_sell_qty - reserved_sell_qty)
            proceeds = turnover - fees
            team.cash_available_paise += proceeds

            if pos.quantity > 0:
                sell_long_qty = min(fill_qty, pos.quantity)
                closed_basis = (pos.total_cost_basis_paise * sell_long_qty) // pos.quantity
                sale_proceeds_gross = sell_long_qty * fill_price
                pnl = sale_proceeds_gross - closed_basis
                pos.realized_pnl_paise += pnl
                pos.total_cost_basis_paise -= closed_basis
                pos.quantity -= fill_qty
                if pos.quantity == 0:
                    pos.total_cost_basis_paise = 0
                    pos.avg_cost_paise = 0
                elif pos.quantity < 0:
                    pos.total_cost_basis_paise = pos.quantity * fill_price
                    pos.avg_cost_paise = fill_price
                else:
                    pos.avg_cost_paise = pos.total_cost_basis_paise // pos.quantity
            else:
                pos.total_cost_basis_paise -= fill_qty * fill_price
                pos.quantity -= fill_qty
                pos.avg_cost_paise = (
                    pos.total_cost_basis_paise // pos.quantity if pos.quantity != 0 else 0
                )

            self._write_ledger(
                team_id=order.team_id,
                order_id=order.id,
                tick_id=order.tick_id,
                account="CLEARING",
                symbol=order.symbol,
                amount_paise=turnover,
                metadata={"event": "FILL_SELL", "qty": fill_qty, "price_paise": fill_price},
            )

        team.cumulative_fees_paise += fees
        if fees > 0:
            self._write_ledger(
                team_id=order.team_id,
                order_id=order.id,
                tick_id=order.tick_id,
                account="FEES",
                symbol=order.symbol,
                amount_paise=-fees,
                metadata={"event": "NSE_FEES"},
            )

        order.filled_qty = fill_qty
        order.avg_fill_price_paise = fill_price
        order.fees_paise = fees
        order.status = OrderStatus.FILLED if fill_qty == order.quantity else OrderStatus.PARTIAL

    def square_off_mis(self, snapshot: MarketSnapshot) -> list[Order]:
        """Auto square-off all open MIS intraday positions (e.g. 15:15 IST or settlement)."""
        self._mark_prices(snapshot)
        squared: list[Order] = []
        for team_id, team in self.teams.items():
            for (sym, prod), pos in list(team.positions.items()):
                if prod != ProductType.MIS or pos.quantity == 0:
                    continue
                side = Side.SELL if pos.quantity > 0 else Side.BUY
                qty = abs(pos.quantity)
                intent = OrderIntent(
                    client_order_id=f"auto-sqoff-{sym}-{snapshot.tick_id}",
                    symbol=sym,
                    side=side,
                    order_type=OrderType.MARKET,
                    product=ProductType.MIS,
                    quantity=qty,
                    rationale="AUTO_SQUARE_OFF_MIS",
                )
                # Temporarily allow square-off regardless of max_orders_per_tick
                saved_count = team.orders_this_tick
                team.orders_this_tick = 0
                order = self.submit_order(team_id=team_id, intent=intent, snapshot=snapshot)
                team.orders_this_tick = saved_count
                squared.append(order)
        return squared

    def record_tick_equities(self, snapshot: MarketSnapshot) -> dict[str, EquitySnapshot]:
        out: dict[str, EquitySnapshot] = {}
        for team_id in self.teams:
            eq = self.compute_equity(team_id, snapshot)
            self.equity_history[team_id].append(eq)
            self.assert_ledger_invariant(team_id, snapshot)
            out[team_id] = eq
        return out

    def assert_ledger_invariant(self, team_id: str, snapshot: MarketSnapshot) -> None:
        team = self.teams[team_id]
        eq = self.compute_equity(team_id, snapshot)
        lhs = eq.total_equity_paise - team.config.starting_cash_paise
        rhs = eq.realized_pnl_paise + eq.unrealized_pnl_paise - eq.cumulative_fees_paise
        if lhs != rhs:
            raise AssertionError(
                f"Ledger invariant violated for {team_id}: "
                f"equity_delta={lhs} != realized({eq.realized_pnl_paise}) + "
                f"unrealized({eq.unrealized_pnl_paise}) - fees({eq.cumulative_fees_paise}) = {rhs}"
            )
