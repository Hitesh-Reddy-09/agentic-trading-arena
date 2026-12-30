from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from trading_swarm.config.settings import get_settings
from trading_swarm.domain.models import TeamConfig, TeamStatus
from trading_swarm.llm_gateway.openrouter import (
    GroqHTTPBackend,
    LLMBackendError,
    OpenRouterGateway,
    OpenRouterHTTPBackend,
)
from trading_swarm.mcp_hub.hub import (
    DualNseMcpProvider,
    MarketDataHub,
    NseMcpLiveProvider,
    SyntheticMockProvider,
)
from trading_swarm.observability.metrics import EventBroadcaster, MetricsRegistry
from trading_swarm.orchestrator.tournament import TournamentOrchestrator
from trading_swarm.sandbox.python_runner import PythonAnalysisSandbox
from trading_swarm.scoring.leaderboard import compute_leaderboard
from trading_swarm.swarm.runtime import DynamicTeamLeadRunner

app = FastAPI(title="Agentic Trading Swarm Arena", version="0.2.0")

# Runtime registries
_tournaments: dict[str, TournamentOrchestrator] = {}
metrics = MetricsRegistry()
broadcaster = EventBroadcaster()

_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


class CreateTournamentRequest(BaseModel):
    name: str
    fee_model: str = "REALISTIC_NSE"
    slippage_bps: int = 5
    teams: list[TeamConfig] = []


class RunRoundsRequest(BaseModel):
    rounds: int = 1


class KillTeamRequest(BaseModel):
    status: TeamStatus = TeamStatus.HOLD_ONLY


def _build_default_orchestrator(req: CreateTournamentRequest) -> TournamentOrchestrator:
    settings = get_settings()
    if settings.market_data_mode == "mcp_http":
        provider = DualNseMcpProvider(
            cm_market_url=settings.nse_cm_market_mcp_url,
            bhavcopy_url=settings.nse_bhavcopy_mcp_url,
        )
    elif settings.market_data_mode.startswith("mcp_"):
        transport = settings.market_data_mode.replace("mcp_", "")
        provider = NseMcpLiveProvider(
            transport=transport,
            url=settings.nse_mcp_url,
            command=settings.nse_mcp_command,
            args=settings.nse_mcp_args.split() if settings.nse_mcp_args else [],
        )
    else:
        provider = SyntheticMockProvider()

    hub = MarketDataHub(
        provider=provider,
        allowlist=settings.mcp_allowlist,
        failure_threshold=settings.mcp_circuit_failure_threshold,
    )
    fallback_backend = (
        GroqHTTPBackend(
            api_key=settings.groq_api_key,
            base_url=settings.groq_base_url,
        )
        if settings.groq_fallback_enabled and settings.groq_api_key
        else None
    )
    groq_models = [
        m.strip() for m in settings.groq_fallback_models.split(",") if m.strip()
    ]
    gateway = OpenRouterGateway(
        backend=OpenRouterHTTPBackend(
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            app_name=settings.openrouter_app_name,
        ),
        fallback_backend=fallback_backend,
        groq_fallback_models=groq_models,
        max_global_concurrency=settings.openrouter_max_concurrency,
    )
    sandbox = PythonAnalysisSandbox(
        mode=settings.sandbox_mode,
        docker_image=settings.sandbox_docker_image,
        max_concurrent=settings.sandbox_max_concurrent,
        max_output_bytes=settings.sandbox_max_output_bytes,
    )
    runner = DynamicTeamLeadRunner(gateway=gateway, data_hub=hub, sandbox=sandbox)
    orch = TournamentOrchestrator(
        name=req.name,
        data_hub=hub,
        swarm_runner=runner,
        fee_model=req.fee_model,
        slippage_bps=req.slippage_bps,
    )
    for t in req.teams:
        orch.add_team(t)
    return orch


def _get_orch(tournament_id: str) -> TournamentOrchestrator:
    orch = _tournaments.get(tournament_id)
    if orch is None:
        raise HTTPException(status_code=404, detail="Tournament not found")
    return orch


def _publish_state(orch: TournamentOrchestrator, event: str, **extra: Any) -> None:
    payload = {
        "event": event,
        "tournament_id": orch.tournament_id,
        "status": orch.status.value,
        "current_tick_id": orch.current_tick_id,
        "leaderboard": [r.model_dump() for r in compute_leaderboard(orch.exchange)],
        **extra,
    }
    broadcaster.publish(orch.tournament_id, payload)


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    return HTMLResponse(_DASHBOARD_PATH.read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "version": "0.2.0", "tournaments": len(_tournaments)}


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics() -> PlainTextResponse:
    metrics.set_gauge("active_tournaments", float(len(_tournaments)))
    return PlainTextResponse(
        metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4",
    )


@app.get("/mcp/tools")
async def inspect_nse_mcp_tools() -> dict[str, Any]:
    """List tools exposed by both official NSE MCP connectors (cm-market + nse-bhavcopy)."""
    settings = get_settings()
    provider = DualNseMcpProvider(
        cm_market_url=settings.nse_cm_market_mcp_url,
        bhavcopy_url=settings.nse_bhavcopy_mcp_url,
    )
    return await provider.list_all_tools()


@app.get("/tournaments")
async def list_tournaments() -> dict[str, Any]:
    return {
        "tournaments": [
            {
                "tournament_id": orch.tournament_id,
                "name": orch.name,
                "status": orch.status.value,
                "current_tick_id": orch.current_tick_id,
                "team_count": len(orch.exchange.teams),
            }
            for orch in _tournaments.values()
        ]
    }


@app.post("/tournaments")
async def create_tournament(req: CreateTournamentRequest) -> dict[str, Any]:
    orch = _build_default_orchestrator(req)
    _tournaments[orch.tournament_id] = orch
    metrics.inc("tournaments_created")
    return {
        "tournament_id": orch.tournament_id,
        "name": orch.name,
        "status": orch.status.value,
        "teams": list(orch.exchange.teams.keys()),
    }


@app.post("/tournaments/{tournament_id}/teams")
async def add_team(tournament_id: str, config: TeamConfig) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    try:
        orch.add_team(config)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"team_id": config.team_id, "status": "REGISTERED"}


@app.get("/tournaments/{tournament_id}/teams/{team_id}")
async def get_team_detail(tournament_id: str, team_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    team = orch.exchange.teams.get(team_id)
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")
    recent_orders = [
        o.model_dump(mode="json")
        for o in orch.exchange.orders.values()
        if o.team_id == team_id
    ][-20:]
    eq = orch.exchange.compute_equity(team_id)
    return {
        "team_id": team_id,
        "name": team.config.name,
        "status": team.status.value,
        "cash_available_paise": team.cash_available_paise,
        "cash_reserved_paise": team.cash_reserved_paise,
        "equity": eq.model_dump(mode="json"),
        "positions": [p.model_dump(mode="json") for p in team.positions.values() if p.quantity != 0],
        "recent_orders": recent_orders,
        "private_memory": team.memory_notes[-10:],
        "llm_spend_usd": team.llm_spend_usd,
        "llm_tokens_used": team.llm_tokens_used,
        "used_fallback_count": team.used_fallback_count,
        "timeout_count": team.timeout_count,
    }


@app.post("/tournaments/{tournament_id}/teams/{team_id}/kill")
async def kill_team(tournament_id: str, team_id: str, req: KillTeamRequest) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    team = orch.exchange.teams.get(team_id)
    if team is None:
        raise HTTPException(status_code=404, detail="Team not found")
    team.status = req.status
    metrics.inc("team_kill_switches")
    _publish_state(orch, "TEAM_STATUS_CHANGED", team_id=team_id, reason=req.status.value)
    return {"team_id": team_id, "status": team.status.value}


@app.post("/tournaments/{tournament_id}/run")
async def run_rounds(tournament_id: str, req: RunRoundsRequest) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    if orch.status.value in {"DRAFT", "PROVISIONED"}:
        await orch.warmup()
    executed = 0
    for _ in range(req.rounds):
        if orch.status.value != "RUNNING":
            break
        try:
            report = await orch.run_round()
        except LLMBackendError as exc:
            detail = str(exc)
            if "OPENROUTER_API_KEY is not configured" in detail:
                detail = (
                    "OPENROUTER_API_KEY is not configured. Add OPENROUTER_API_KEY "
                    "(and optionally GROQ_API_KEY) in Vercel Project Settings -> "
                    "Environment Variables, then redeploy."
                )
            raise HTTPException(status_code=503, detail=detail) from exc
        executed += 1
        metrics.inc("rounds_completed")
        filled = sum(1 for o in report.orders if o.status.value == "FILLED")
        rejected = sum(1 for o in report.orders if o.status.value == "REJECTED")
        metrics.inc("orders_filled", filled)
        metrics.inc("orders_rejected", rejected)
        _publish_state(
            orch,
            "ROUND_COMPLETED",
            leader=report.leaderboard[0].team_id if report.leaderboard else None,
        )
    return {
        "tournament_id": tournament_id,
        "status": orch.status.value,
        "current_tick_id": orch.current_tick_id,
        "rounds_executed": executed,
        "leaderboard": [r.model_dump() for r in compute_leaderboard(orch.exchange)],
    }


@app.post("/tournaments/{tournament_id}/pause")
async def pause_tournament(tournament_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    orch.pause("ADMIN_API")
    _publish_state(orch, "TOURNAMENT_PAUSED", reason="ADMIN_API")
    return {"status": orch.status.value}


@app.post("/tournaments/{tournament_id}/resume")
async def resume_tournament(tournament_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    orch.resume()
    _publish_state(orch, "TOURNAMENT_RESUMED")
    return {"status": orch.status.value}


@app.post("/tournaments/{tournament_id}/settle")
async def settle_tournament(tournament_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    lb = orch.settle()
    _publish_state(orch, "TOURNAMENT_COMPLETED", leader=lb[0].team_id if lb else None)
    return {
        "status": orch.status.value,
        "leaderboard": [r.model_dump() for r in lb],
    }


@app.get("/tournaments/{tournament_id}/leaderboard")
async def get_leaderboard(tournament_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    return {
        "tournament_id": tournament_id,
        "status": orch.status.value,
        "current_tick_id": orch.current_tick_id,
        "leaderboard": [r.model_dump() for r in compute_leaderboard(orch.exchange)],
    }


@app.get("/tournaments/{tournament_id}/events")
async def get_events(tournament_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    return {"tournament_id": tournament_id, "events": orch.events}


@app.get("/tournaments/{tournament_id}/audit")
async def get_audit_trail(tournament_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    gateway = orch.swarm_runner.gateway
    return {
        "tournament_id": tournament_id,
        "ledger_entries": [e.model_dump(mode="json") for e in orch.exchange.ledger],
        "llm_calls": [
            {
                "id": rec.id,
                "team_id": rec.team_id,
                "tick_id": rec.tick_id,
                "agent_role": rec.agent_role,
                "provider": rec.provider,
                "requested_model": rec.requested_model,
                "actual_model": rec.actual_model,
                "used_fallback": rec.used_fallback,
                "prompt_tokens": rec.prompt_tokens,
                "completion_tokens": rec.completion_tokens,
                "cost_usd": rec.cost_usd,
                "status": rec.status,
            }
            for rec in gateway.audit_log
        ],
    }


@app.websocket("/ws/tournaments/{tournament_id}")
async def ws_tournament(websocket: WebSocket, tournament_id: str) -> None:
    if tournament_id not in _tournaments:
        await websocket.close(code=4404)
        return
    await websocket.accept()
    queue = broadcaster.subscribe(tournament_id)
    try:
        while True:
            event = await queue.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        broadcaster.unsubscribe(tournament_id, queue)
