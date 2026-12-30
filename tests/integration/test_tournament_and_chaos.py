from __future__ import annotations

import asyncio
import json

import pytest

from trading_swarm.domain.models import (
    LLMPolicy,
    MarketSnapshot,
    ProductType,
    PythonSandboxPolicy,
    RiskLimits,
    SwarmPolicy,
    TeamConfig,
    TeamStatus,
    TournamentStatus,
    UniverseConfig,
)
from trading_swarm.llm_gateway.openrouter import (
    LLMBackendError,
    LLMRequest,
    LLMResponse,
    OpenRouterGateway,
)
from trading_swarm.mcp_hub.hub import (
    CircuitBreakerOpenError,
    MarketDataHub,
    MarketDataProvider,
    SyntheticMockProvider,
)
from trading_swarm.orchestrator.tournament import TournamentOrchestrator
from trading_swarm.sandbox.python_runner import PythonAnalysisSandbox
from trading_swarm.swarm.runtime import DynamicTeamLeadRunner


class StubDynamicLeadBackend:
    """Deterministic stub simulating a Team Lead that spawns sub-agents and runs Python."""

    def __init__(self, *, fail_primary_for_team: str | None = None, cost_per_call: float = 0.01):
        self.fail_primary_for_team = fail_primary_for_team
        self.cost_per_call = cost_per_call
        self.seen_calls: list[tuple[str, str, str]] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        team_id = request.team.config.team_id
        self.seen_calls.append((team_id, request.agent_role, request.model))

        if (
            self.fail_primary_for_team == team_id
            and request.model == request.team.config.llm_policy.lead_model
        ):
            raise LLMBackendError("HTTP 429 rate limited", status_code=429)

        # Sub-agents return concise memo
        if request.agent_role.startswith("subagent:"):
            return LLMResponse(
                content=f"Memo from {request.agent_role}: RELIANCE momentum positive.",
                model=request.model,
                prompt_tokens=100,
                completion_tokens=40,
                cost_usd=self.cost_per_call,
            )

        # Team Lead steps
        user_msg = request.messages[-1]["content"]
        if '"step": 1' in user_msg:
            # Attempt to spawn 6 sub-agents to verify runtime caps to max_active_subagents=4
            payload = {
                "action": "spawn_agents",
                "spawns": [
                    {"role": f"analyst_{i}", "goal": "Check momentum"} for i in range(6)
                ],
            }
        elif '"step": 2' in user_msg:
            payload = {
                "action": "run_python",
                "python_code": (
                    "syms = list(SNAPSHOT['quotes'].keys())\n"
                    "emit_json({'top_symbol': syms[0], 'count': len(syms)})\n"
                ),
            }
        else:
            # Alpha buys RELIANCE, Beta holds cash
            orders = (
                [
                    {
                        "client_order_id": f"{team_id}-t{request.tick_id}",
                        "symbol": "RELIANCE",
                        "side": "BUY",
                        "order_type": "MARKET",
                        "product": "CNC",
                        "quantity": 10 if team_id == "team-alpha" else 2,
                    }
                ]
                if team_id in {"team-alpha", "team-gamma"}
                else []
            )
            payload = {
                "action": "finalize_tick",
                "orders": orders,
                "thesis_note": f"Executed plan for {team_id}",
            }

        return LLMResponse(
            content=json.dumps(payload),
            model=request.model,
            prompt_tokens=200,
            completion_tokens=120,
            cost_usd=self.cost_per_call,
        )


def _team_cfg(team_id: str, max_cost: float = 10.0, symbols: list[str] | None = None) -> TeamConfig:
    return TeamConfig(
        team_id=team_id,
        name=team_id.upper(),
        starting_cash_paise=100_000_000,
        universe=UniverseConfig(
            symbols=symbols or ["RELIANCE", "TCS", "INFY"],
            allowed_products=[ProductType.CNC, ProductType.MIS],
        ),
        risk_limits=RiskLimits(max_position_pct=80.0, max_gross_exposure_pct=100.0),
        llm_policy=LLMPolicy(max_cost_usd_total=max_cost),
        swarm_policy=SwarmPolicy(
            max_active_subagents=4,
            max_spawns_per_tick=6,
            tick_deadline_seconds=20.0,
            python_sandbox=PythonSandboxPolicy(enabled=True, timeout_seconds=5.0),
        ),
    )


async def test_full_dynamic_swarm_tournament_and_spawn_caps() -> None:
    provider = SyntheticMockProvider(seed=7, volatility_bps=120)
    hub = MarketDataHub(provider=provider, allowlist=frozenset({"get_quote", "get_market_status"}))
    backend = StubDynamicLeadBackend(fail_primary_for_team="team-gamma")
    gateway = OpenRouterGateway(backend=backend, max_global_concurrency=12)
    sandbox = PythonAnalysisSandbox(mode="restricted_local")
    runner = DynamicTeamLeadRunner(gateway=gateway, data_hub=hub, sandbox=sandbox)

    orch = TournamentOrchestrator(
        name="MVP Arena",
        data_hub=hub,
        swarm_runner=runner,
        fee_model="REALISTIC_NSE",
    )
    for tid in ["team-alpha", "team-beta", "team-gamma", "team-delta", "team-epsilon"]:
        orch.add_team(_team_cfg(tid))

    lb = await orch.run_tournament(total_rounds=2)
    assert orch.status == TournamentStatus.COMPLETED
    assert len(lb) == 5
    assert lb[0].rank == 1

    # Verify dynamic spawning cap enforced (Team Lead requested 6, runtime capped to 4)
    first_round = orch.rounds[0]
    assert len(first_round.team_results["team-alpha"].spawned_agents) == 4
    assert first_round.team_results["team-alpha"].python_runs == 1

    # Verify fallback chain triggered for team-gamma after HTTP 429
    assert orch.exchange.teams["team-gamma"].used_fallback_count >= 1


async def test_single_flight_coalescing_and_mcp_allowlist() -> None:
    provider = SyntheticMockProvider(seed=1)
    hub = MarketDataHub(provider=provider, allowlist=frozenset({"get_quote"}))

    # 20 concurrent snapshot requests for the same tick should trigger exactly 1 upstream fetch
    snaps = await asyncio.gather(
        *[
            hub.capture_snapshot(tournament_id="t1", tick_id=1, symbols=["RELIANCE", "TCS"])
            for _ in range(20)
        ]
    )
    assert hub.upstream_fetch_count == 1
    assert len({s.snapshot_id for s in snaps}) == 1

    # Disallowed tool blocked
    with pytest.raises(PermissionError):
        await hub.call_tool_for_team(
            tool_name="place_real_order",
            arguments={"symbol": "RELIANCE"},
            allowed_symbols={"RELIANCE"},
        )

    # Cross-universe symbol blocked
    with pytest.raises(PermissionError):
        await hub.call_tool_for_team(
            tool_name="get_quote",
            arguments={"symbol": "ADANIENT"},
            allowed_symbols={"RELIANCE"},
        )


class FailingProvider(MarketDataProvider):
    async def fetch_quotes(self, symbols: list[str], tick_id: int):
        raise RuntimeError("NSE MCP upstream timeout")


async def test_mcp_circuit_breaker_pauses_tournament() -> None:
    hub = MarketDataHub(
        provider=FailingProvider(),
        allowlist=frozenset({"get_quote"}),
        failure_threshold=2,
    )
    gateway = OpenRouterGateway(backend=StubDynamicLeadBackend())
    sandbox = PythonAnalysisSandbox(mode="restricted_local")
    runner = DynamicTeamLeadRunner(gateway=gateway, data_hub=hub, sandbox=sandbox)
    orch = TournamentOrchestrator(name="Outage Test", data_hub=hub, swarm_runner=runner)
    orch.add_team(_team_cfg("team-1"))
    orch.status = TournamentStatus.RUNNING

    with pytest.raises(Exception):
        await orch.run_round()
    assert not hub.circuit_open

    with pytest.raises(Exception):
        await orch.run_round()
    assert hub.circuit_open
    assert orch.status == TournamentStatus.PAUSED


async def test_openrouter_budget_cap_transitions_to_hold_only() -> None:
    backend = StubDynamicLeadBackend(cost_per_call=0.50)
    gateway = OpenRouterGateway(backend=backend)
    sandbox = PythonAnalysisSandbox(mode="restricted_local")
    hub = MarketDataHub(provider=SyntheticMockProvider(), allowlist=frozenset({"get_quote"}))
    runner = DynamicTeamLeadRunner(gateway=gateway, data_hub=hub, sandbox=sandbox)
    orch = TournamentOrchestrator(name="Budget Test", data_hub=hub, swarm_runner=runner)
    orch.add_team(_team_cfg("team-cap", max_cost=0.40))

    await orch.run_tournament(total_rounds=1)
    assert orch.exchange.teams["team-cap"].status == TeamStatus.HOLD_ONLY


async def test_python_sandbox_blocks_network_imports_and_timeouts() -> None:
    sandbox = PythonAnalysisSandbox(mode="restricted_local")
    snap = await SyntheticMockProvider().fetch_quotes(["RELIANCE"], 1)
    ms = MarketSnapshot(tournament_id="t1", tick_id=1, quotes=snap)

    blocked = await sandbox.execute(
        code="import socket\nprint('should fail')",
        snapshot=ms,
        policy=PythonSandboxPolicy(timeout_seconds=2.0),
        team_id="team-sec",
    )
    assert not blocked.ok
    assert "Blocked import" in (blocked.error or "")

    timed_out = await sandbox.execute(
        code="while True:\n    pass\n",
        snapshot=ms,
        policy=PythonSandboxPolicy(timeout_seconds=0.5),
        team_id="team-sec",
    )
    assert not timed_out.ok
    assert timed_out.timed_out


class AlwaysLimitOpenRouterBackend:
    async def complete(self, request: LLMRequest) -> LLMResponse:
        raise LLMBackendError("HTTP 429 OpenRouter quota exceeded", status_code=429)


class StubGroqFreeBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request.model)
        return LLMResponse(
            content=json.dumps({"action": "finalize_tick", "orders": [], "thesis_note": "via groq"}),
            model=request.model,
            prompt_tokens=90,
            completion_tokens=30,
            cost_usd=0.0,
            provider="groq",
        )


async def test_groq_free_tier_fallback_on_openrouter_limit() -> None:
    groq_stub = StubGroqFreeBackend()
    gateway = OpenRouterGateway(
        backend=AlwaysLimitOpenRouterBackend(),
        fallback_backend=groq_stub,
        groq_fallback_models=["llama-3.3-70b-versatile"],
    )
    sandbox = PythonAnalysisSandbox(mode="restricted_local")
    hub = MarketDataHub(provider=SyntheticMockProvider(), allowlist=frozenset({"get_quote"}))
    runner = DynamicTeamLeadRunner(gateway=gateway, data_hub=hub, sandbox=sandbox)
    orch = TournamentOrchestrator(name="Groq Fallback Test", data_hub=hub, swarm_runner=runner)
    orch.add_team(_team_cfg("team-groq", max_cost=0.01))

    # Case 1: OpenRouter 429 -> seamlessly falls back to Groq free tier
    lb = await orch.run_tournament(total_rounds=1)
    assert orch.exchange.teams["team-groq"].status == TeamStatus.ACTIVE
    assert orch.exchange.teams["team-groq"].used_fallback_count >= 1
    assert lb[0].llm_spend_usd == 0.0
    assert any(rec.provider == "groq" and rec.status == "OK" for rec in gateway.audit_log)

    # Case 2: Team USD cap already reached -> routes directly to Groq free tier (no HOLD_ONLY)
    orch.exchange.teams["team-groq"].llm_spend_usd = 999.0
    resp = await gateway.complete(
        LLMRequest(
            team=orch.exchange.teams["team-groq"],
            tick_id=2,
            agent_role="team_lead",
            model="anthropic/claude-sonnet-4",
            messages=[{"role": "user", "content": "status?"}],
        )
    )
    assert resp.provider == "groq"
    assert resp.used_fallback is True
    assert resp.cost_usd == 0.0
    assert orch.exchange.teams["team-groq"].status == TeamStatus.ACTIVE
