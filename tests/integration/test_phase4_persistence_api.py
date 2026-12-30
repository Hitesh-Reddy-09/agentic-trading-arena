from __future__ import annotations

import json
import tempfile
from pathlib import Path

from trading_swarm.api.app import app, dashboard
from trading_swarm.db.store import SQLiteCheckpointStore
from trading_swarm.domain.models import (
    LLMPolicy,
    ProductType,
    RiskLimits,
    SwarmPolicy,
    TeamConfig,
    TournamentStatus,
    UniverseConfig,
)
from trading_swarm.llm_gateway.openrouter import LLMRequest, LLMResponse, OpenRouterGateway
from trading_swarm.mcp_hub.hub import MarketDataHub, SyntheticMockProvider
from trading_swarm.observability.metrics import EventBroadcaster, MetricsRegistry
from trading_swarm.orchestrator.tournament import TournamentOrchestrator
from trading_swarm.sandbox.python_runner import PythonAnalysisSandbox
from trading_swarm.swarm.runtime import DynamicTeamLeadRunner


class BuyOnceLeadBackend:
    async def complete(self, request: LLMRequest) -> LLMResponse:
        orders = (
            [
                {
                    "client_order_id": f"{request.team.config.team_id}-t{request.tick_id}",
                    "symbol": "RELIANCE",
                    "side": "BUY",
                    "order_type": "MARKET",
                    "product": "CNC",
                    "quantity": 5,
                }
            ]
            if request.tick_id == 1
            else []
        )
        return LLMResponse(
            content=json.dumps(
                {"action": "finalize_tick", "orders": orders, "thesis_note": "checkpoint test"}
            ),
            model=request.model,
            prompt_tokens=100,
            completion_tokens=40,
            cost_usd=0.02,
        )


def _make_orch(tournament_id: str | None = None) -> TournamentOrchestrator:
    hub = MarketDataHub(provider=SyntheticMockProvider(seed=99), allowlist=frozenset({"get_quote"}))
    gw = OpenRouterGateway(backend=BuyOnceLeadBackend())
    sb = PythonAnalysisSandbox(mode="restricted_local")
    runner = DynamicTeamLeadRunner(gateway=gw, data_hub=hub, sandbox=sb)
    return TournamentOrchestrator(
        name="Recovery Arena",
        data_hub=hub,
        swarm_runner=runner,
        tournament_id=tournament_id,
    )


async def test_sqlite_checkpoint_save_and_crash_recovery() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "swarm.db"
        store = SQLiteCheckpointStore(db_path)
        try:
            orch = _make_orch(tournament_id="tour-recover-1")
            orch.add_team(
                TeamConfig(
                    team_id="team-a",
                    name="Alpha",
                    starting_cash_paise=100_000_000,
                    universe=UniverseConfig(
                        symbols=["RELIANCE", "TCS"],
                        allowed_products=[ProductType.CNC, ProductType.MIS],
                    ),
                    risk_limits=RiskLimits(max_position_pct=80.0),
                    llm_policy=LLMPolicy(),
                    swarm_policy=SwarmPolicy(),
                )
            )
            await orch.warmup()
            await orch.run_round()
            store.save_checkpoint(orch)

            assert len(store.list_tournaments()) == 1
            orig_pos = orch.exchange.teams["team-a"].positions[("RELIANCE", ProductType.CNC)]

            # Simulate process crash -> restore into brand-new orchestrator instance
            restored = _make_orch(tournament_id="tour-recover-1")
            ok = store.restore_into(restored)
            assert ok is True
            assert restored.status == TournamentStatus.RUNNING
            assert restored.current_tick_id == 1
            assert len(restored.exchange.orders) == len(orch.exchange.orders)
            assert len(restored.exchange.ledger) == len(orch.exchange.ledger)

            rest_pos = restored.exchange.teams["team-a"].positions[("RELIANCE", ProductType.CNC)]
            assert rest_pos.quantity == orig_pos.quantity
            assert rest_pos.total_cost_basis_paise == orig_pos.total_cost_basis_paise

            # Continue running round 2 on restored state cleanly
            await restored.run_round()
            assert restored.current_tick_id == 2
        finally:
            store.close()


def test_metrics_registry_and_broadcaster() -> None:
    reg = MetricsRegistry()
    reg.inc("rounds_completed", 3)
    reg.set_gauge("active_tournaments", 2.0)
    rendered = reg.render_prometheus()
    assert "trading_swarm_rounds_completed 3" in rendered
    assert "trading_swarm_active_tournaments 2.0" in rendered

    hub = EventBroadcaster()
    q = hub.subscribe("t1")
    delivered = hub.publish("t1", {"event": "ROUND_COMPLETED", "tick_id": 1})
    assert delivered == 1
    assert q.get_nowait()["tick_id"] == 1
    hub.unsubscribe("t1", q)
    assert hub.publish("t1", {"event": "IGNORED"}) == 0


async def test_dashboard_html_and_api_routes() -> None:
    resp = await dashboard()
    assert resp.status_code == 200
    assert "Agentic Trading Swarm Arena" in resp.body.decode("utf-8")
    route_paths = {r.path for r in app.routes}
    for required in {
        "/",
        "/health",
        "/metrics",
        "/tournaments",
        "/tournaments/{tournament_id}/teams/{team_id}",
        "/tournaments/{tournament_id}/teams/{team_id}/kill",
        "/tournaments/{tournament_id}/audit",
        "/ws/tournaments/{tournament_id}",
    }:
        assert required in route_paths, f"Missing route: {required}"
