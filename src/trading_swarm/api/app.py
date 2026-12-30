from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from trading_swarm.config.settings import get_settings
from trading_swarm.domain.models import TeamConfig
from trading_swarm.llm_gateway.openrouter import (
    GroqHTTPBackend,
    OpenRouterGateway,
    OpenRouterHTTPBackend,
)
from trading_swarm.mcp_hub.hub import MarketDataHub, NseMcpLiveProvider, SyntheticMockProvider
from trading_swarm.orchestrator.tournament import TournamentOrchestrator
from trading_swarm.sandbox.python_runner import PythonAnalysisSandbox
from trading_swarm.scoring.leaderboard import compute_leaderboard
from trading_swarm.swarm.runtime import DynamicTeamLeadRunner

app = FastAPI(title="Agentic Trading Swarm Arena", version="0.1.0")

# In-memory tournament registry for MVP/local control plane (swap for Postgres in prod)
_tournaments: dict[str, TournamentOrchestrator] = {}


class CreateTournamentRequest(BaseModel):
    name: str
    fee_model: str = "REALISTIC_NSE"
    slippage_bps: int = 5
    teams: list[TeamConfig] = []


class RunRoundsRequest(BaseModel):
    rounds: int = 1


def _build_default_orchestrator(req: CreateTournamentRequest) -> TournamentOrchestrator:
    settings = get_settings()
    if settings.market_data_mode.startswith("mcp_"):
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


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "tournaments": len(_tournaments)}


@app.post("/tournaments")
async def create_tournament(req: CreateTournamentRequest) -> dict[str, Any]:
    orch = _build_default_orchestrator(req)
    _tournaments[orch.tournament_id] = orch
    return {
        "tournament_id": orch.tournament_id,
        "name": orch.name,
        "status": orch.status.value,
        "teams": list(orch.exchange.teams.keys()),
    }


def _get_orch(tournament_id: str) -> TournamentOrchestrator:
    orch = _tournaments.get(tournament_id)
    if orch is None:
        raise HTTPException(status_code=404, detail="Tournament not found")
    return orch


@app.post("/tournaments/{tournament_id}/teams")
async def add_team(tournament_id: str, config: TeamConfig) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    try:
        orch.add_team(config)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"team_id": config.team_id, "status": "REGISTERED"}


@app.post("/tournaments/{tournament_id}/run")
async def run_rounds(tournament_id: str, req: RunRoundsRequest) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    if orch.status.value in {"DRAFT", "PROVISIONED"}:
        await orch.warmup()
    executed = 0
    for _ in range(req.rounds):
        if orch.status.value != "RUNNING":
            break
        await orch.run_round()
        executed += 1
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
    return {"status": orch.status.value}


@app.post("/tournaments/{tournament_id}/resume")
async def resume_tournament(tournament_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    orch.resume()
    return {"status": orch.status.value}


@app.post("/tournaments/{tournament_id}/settle")
async def settle_tournament(tournament_id: str) -> dict[str, Any]:
    orch = _get_orch(tournament_id)
    lb = orch.settle()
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
