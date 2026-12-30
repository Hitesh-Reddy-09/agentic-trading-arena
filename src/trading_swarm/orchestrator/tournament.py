from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from trading_swarm.domain.models import (
    MarketSnapshot,
    Order,
    OrderStatus,
    TeamConfig,
    TournamentStatus,
)
from trading_swarm.exchange.engine import PaperExchangeEngine
from trading_swarm.mcp_hub.hub import CircuitBreakerOpenError, MarketDataError, MarketDataHub
from trading_swarm.scoring.leaderboard import LeaderboardRow, compute_leaderboard
from trading_swarm.swarm.runtime import DynamicTeamLeadRunner, TeamTickResult


@dataclass
class RoundReport:
    tick_id: int
    snapshot_id: str
    team_results: dict[str, TeamTickResult]
    orders: list[Order]
    leaderboard: list[LeaderboardRow]


class TournamentOrchestrator:
    """Manages tournament FSM, lockstep round barriers, pause/resume, and settlement."""

    def __init__(
        self,
        *,
        name: str,
        data_hub: MarketDataHub,
        swarm_runner: DynamicTeamLeadRunner,
        fee_model: str = "REALISTIC_NSE",
        slippage_bps: int = 5,
        tournament_id: str | None = None,
    ) -> None:
        self.tournament_id = tournament_id or str(uuid4())
        self.name = name
        self.status = TournamentStatus.DRAFT
        self.current_tick_id = 0
        self.started_at: datetime | None = None
        self.ended_at: datetime | None = None

        self.data_hub = data_hub
        self.swarm_runner = swarm_runner
        self.exchange = PaperExchangeEngine(
            tournament_id=self.tournament_id,
            fee_model=fee_model,
            slippage_bps=slippage_bps,
        )
        self.rounds: list[RoundReport] = []
        self.events: list[dict[str, Any]] = []
        self._last_snapshot: MarketSnapshot | None = None

    def _emit(self, event_type: str, **payload: Any) -> None:
        self.events.append(
            {
                "event": event_type,
                "tournament_id": self.tournament_id,
                "tick_id": self.current_tick_id,
                "ts": datetime.now(timezone.utc).isoformat(),
                **payload,
            }
        )

    def add_team(self, config: TeamConfig) -> None:
        if self.status != TournamentStatus.DRAFT:
            raise RuntimeError("Teams can only be registered while tournament is in DRAFT state")
        self.exchange.register_team(config)

    def provision(self) -> None:
        if not self.exchange.teams:
            raise RuntimeError("Cannot provision tournament with zero teams")
        self.status = TournamentStatus.PROVISIONED
        self._emit("TOURNAMENT_PROVISIONED", team_count=len(self.exchange.teams))

    def _all_symbols(self) -> list[str]:
        syms: set[str] = set()
        for team in self.exchange.teams.values():
            syms.update(s.upper() for s in team.config.universe.symbols)
        return sorted(syms)

    async def warmup(self) -> MarketSnapshot:
        if self.status not in {TournamentStatus.PROVISIONED, TournamentStatus.DRAFT}:
            raise RuntimeError(f"Cannot warmup from state {self.status.value}")
        if self.status == TournamentStatus.DRAFT:
            self.provision()
        self.status = TournamentStatus.WARMUP
        snap = await self.data_hub.capture_snapshot(
            tournament_id=self.tournament_id,
            tick_id=0,
            symbols=self._all_symbols(),
        )
        self._last_snapshot = snap
        self.exchange.record_tick_equities(snap)
        self.status = TournamentStatus.RUNNING
        self.started_at = datetime.now(timezone.utc)
        self._emit("TOURNAMENT_STARTED", snapshot_id=snap.snapshot_id)
        return snap

    def pause(self, reason: str = "ADMIN_PAUSE") -> None:
        if self.status == TournamentStatus.RUNNING:
            self.status = TournamentStatus.PAUSED
            self._emit("TOURNAMENT_PAUSED", reason=reason)

    def resume(self) -> None:
        if self.status == TournamentStatus.PAUSED:
            self.data_hub.reset_circuit()
            self.status = TournamentStatus.RUNNING
            self._emit("TOURNAMENT_RESUMED")

    def abort(self, reason: str = "KILL_SWITCH") -> None:
        self.status = TournamentStatus.ABORTED
        self.ended_at = datetime.now(timezone.utc)
        self._emit("TOURNAMENT_ABORTED", reason=reason)

    def _portfolio_summary(self, team_id: str, snapshot: MarketSnapshot) -> dict[str, Any]:
        team = self.exchange.teams[team_id]
        eq = self.exchange.compute_equity(team_id, snapshot)
        return {
            "cash_available_paise": team.cash_available_paise,
            "cash_reserved_paise": team.cash_reserved_paise,
            "total_equity_paise": eq.total_equity_paise,
            "drawdown_bps": eq.drawdown_bps,
            "positions": [
                {
                    "symbol": pos.symbol,
                    "product": pos.product.value,
                    "quantity": pos.quantity,
                    "avg_cost_paise": pos.avg_cost_paise,
                }
                for pos in team.positions.values()
                if pos.quantity != 0
            ],
        }

    async def run_round(self) -> RoundReport:
        """Execute one lockstep round with identical snapshot across all N teams."""
        if self.status != TournamentStatus.RUNNING:
            raise RuntimeError(f"Tournament must be RUNNING to execute round (got {self.status.value})")

        next_tick = self.current_tick_id + 1
        try:
            snap = await self.data_hub.capture_snapshot(
                tournament_id=self.tournament_id,
                tick_id=next_tick,
                symbols=self._all_symbols(),
            )
        except (CircuitBreakerOpenError, MarketDataError) as exc:
            if self.data_hub.circuit_open:
                self.pause(reason=f"MCP_CIRCUIT_OPEN: {exc}")
            raise

        self.current_tick_id = next_tick
        self._last_snapshot = snap
        self.exchange.start_tick()
        self._emit("ROUND_STARTED", snapshot_id=snap.snapshot_id)

        # Dispatch all teams concurrently against the exact same immutable snapshot
        team_ids = list(self.exchange.teams.keys())
        tasks = [
            asyncio.create_task(
                self.swarm_runner.run_tick(
                    team=self.exchange.teams[tid],
                    snapshot=snap,
                    portfolio_summary=self._portfolio_summary(tid, snap),
                )
            )
            for tid in team_ids
        ]
        tick_results_list = await asyncio.gather(*tasks)
        team_results = {r.team_id: r for r in tick_results_list}

        # Deterministic execution of all submitted order intents
        round_orders: list[Order] = []
        for tid in team_ids:
            tr = team_results[tid]
            for intent in tr.orders:
                order = self.exchange.submit_order(
                    team_id=tid, intent=intent, snapshot=snap
                )
                round_orders.append(order)

        # Update equities & assert double-entry invariants for every team
        self.exchange.record_tick_equities(snap)
        lb = compute_leaderboard(self.exchange)
        report = RoundReport(
            tick_id=next_tick,
            snapshot_id=snap.snapshot_id,
            team_results=team_results,
            orders=round_orders,
            leaderboard=lb,
        )
        self.rounds.append(report)
        self._emit(
            "ROUND_COMPLETED",
            snapshot_id=snap.snapshot_id,
            orders_submitted=len(round_orders),
            leader=lb[0].team_id if lb else None,
        )
        return report

    def settle(self) -> list[LeaderboardRow]:
        """Cancel open orders, auto square-off MIS intraday positions, lock final leaderboard."""
        if self.status not in {TournamentStatus.RUNNING, TournamentStatus.PAUSED}:
            raise RuntimeError(f"Cannot settle from state {self.status.value}")
        self.status = TournamentStatus.SETTLING

        for order in self.exchange.orders.values():
            if order.status == OrderStatus.OPEN:
                order.status = OrderStatus.CANCELLED

        if self._last_snapshot is not None:
            self.exchange.square_off_mis(self._last_snapshot)
            self.exchange.record_tick_equities(self._last_snapshot)

        lb = compute_leaderboard(self.exchange)
        self.status = TournamentStatus.COMPLETED
        self.ended_at = datetime.now(timezone.utc)
        self._emit("TOURNAMENT_COMPLETED", winner=lb[0].team_id if lb else None)
        return lb

    async def run_tournament(self, total_rounds: int) -> list[LeaderboardRow]:
        if self.status in {TournamentStatus.DRAFT, TournamentStatus.PROVISIONED}:
            await self.warmup()
        for _ in range(total_rounds):
            if self.status != TournamentStatus.RUNNING:
                break
            await self.run_round()
        if self.status in {TournamentStatus.RUNNING, TournamentStatus.PAUSED}:
            return self.settle()
        return compute_leaderboard(self.exchange)
