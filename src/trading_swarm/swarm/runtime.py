from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from trading_swarm.domain.models import (
    MarketSnapshot,
    OrderIntent,
    TeamState,
    TeamStatus,
)
from trading_swarm.llm_gateway.openrouter import (
    LLMBudgetExceededError,
    LLMRequest,
    OpenRouterGateway,
    fence_untrusted_data,
)
from trading_swarm.mcp_hub.hub import MarketDataHub
from trading_swarm.sandbox.python_runner import PythonAnalysisSandbox


class SpawnSpec(BaseModel):
    role: str
    goal: str
    allowed_tools: list[str] = Field(default_factory=list)
    model_override: str | None = None
    token_budget: int = Field(default=3000, ge=256, le=12000)


class LeadAction(BaseModel):
    """Structured action emitted by the Team Lead each reasoning step."""

    action: Literal["spawn_agents", "run_python", "finalize_tick"]
    reasoning: str = ""
    spawns: list[SpawnSpec] = Field(default_factory=list)
    python_code: str | None = None
    orders: list[OrderIntent] = Field(default_factory=list)
    thesis_note: str = ""


@dataclass
class SubAgentReport:
    agent_id: str
    role: str
    summary: str
    model_used: str
    tokens_used: int = 0
    error: str | None = None


@dataclass
class TeamTickResult:
    team_id: str
    tick_id: int
    orders: list[OrderIntent] = field(default_factory=list)
    spawned_agents: list[SubAgentReport] = field(default_factory=list)
    python_runs: int = 0
    timed_out: bool = False
    thesis_note: str = ""
    error: str | None = None


class DynamicTeamLeadRunner:
    """Runs an isolated team where the Team Lead dynamically spawns sub-agents at runtime."""

    def __init__(
        self,
        *,
        gateway: OpenRouterGateway,
        data_hub: MarketDataHub,
        sandbox: PythonAnalysisSandbox,
        max_lead_steps: int = 4,
    ) -> None:
        self.gateway = gateway
        self.data_hub = data_hub
        self.sandbox = sandbox
        self.max_lead_steps = max_lead_steps

    async def run_tick(
        self,
        *,
        team: TeamState,
        snapshot: MarketSnapshot,
        portfolio_summary: dict[str, Any],
    ) -> TeamTickResult:
        result = TeamTickResult(team_id=team.config.team_id, tick_id=snapshot.tick_id)
        if team.status != TeamStatus.ACTIVE:
            return result

        policy = team.config.swarm_policy
        deadline = policy.tick_deadline_seconds

        try:
            return await asyncio.wait_for(
                self._execute_lead_loop(
                    team=team,
                    snapshot=snapshot,
                    portfolio_summary=portfolio_summary,
                    result=result,
                ),
                timeout=deadline,
            )
        except asyncio.TimeoutError:
            team.timeout_count += 1
            result.timed_out = True
            result.error = f"Round exceeded deadline of {deadline}s; sub-agents cancelled"
            return result
        except (LLMBudgetExceededError, ValueError) as exc:
            result.error = str(exc)
            return result

    async def _execute_lead_loop(
        self,
        *,
        team: TeamState,
        snapshot: MarketSnapshot,
        portfolio_summary: dict[str, Any],
        result: TeamTickResult,
    ) -> TeamTickResult:
        swarm_pol = team.config.swarm_policy
        llm_pol = team.config.llm_policy
        spawns_used = 0
        observations: list[str] = []

        # Filter snapshot strictly to team's allowed trading universe
        allowed_syms = {s.upper() for s in team.config.universe.symbols}
        scoped_quotes = {
            sym: q.model_dump(mode="json")
            for sym, q in snapshot.quotes.items()
            if sym.upper() in allowed_syms
        }

        system_prompt = (
            f"You are the Team Lead for '{team.config.name}' (team_id={team.config.team_id}). "
            "You compete in isolated NSE Equity Cash paper trading (CNC/MIS). "
            "You may dynamically spawn specialist sub-agents (`spawn_agents`), run custom Python "
            "analysis (`run_python` where `SNAPSHOT` is preloaded and `emit_json(obj)` returns JSON), "
            "or finish the round with `finalize_tick(orders, thesis_note)`. "
            f"Limits: max_active_subagents={swarm_pol.max_active_subagents}, "
            f"max_spawns_per_tick={swarm_pol.max_spawns_per_tick}, max_spawn_depth={swarm_pol.max_spawn_depth}. "
            'Reply with ONLY a valid JSON object matching LeadAction, e.g. '
            '{"action":"finalize_tick","reasoning":"...","orders":[{"symbol":"RELIANCE","side":"BUY","order_type":"MARKET","product":"CNC","quantity":1}],"thesis_note":"..."}'
        )

        for step in range(self.max_lead_steps):
            context_payload = {
                "tick_id": snapshot.tick_id,
                "step": step + 1,
                "portfolio": portfolio_summary,
                "universe": team.config.universe.symbols,
                "private_memory": team.memory_notes[-5:],
                "quotes": scoped_quotes,
                "observations": observations,
            }
            user_prompt = fence_untrusted_data("market_tick", json.dumps(context_payload))
            action_obj = await self.gateway.complete_structured(
                request=LLMRequest(
                    team=team,
                    tick_id=snapshot.tick_id,
                    agent_role="team_lead",
                    model=llm_pol.lead_model,
                    max_tokens=2048,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                ),
                schema=LeadAction,
            )
            assert isinstance(action_obj, LeadAction)

            if action_obj.action == "finalize_tick":
                result.orders = action_obj.orders
                result.thesis_note = action_obj.thesis_note
                if action_obj.thesis_note:
                    team.memory_notes.append(f"[tick {snapshot.tick_id}] {action_obj.thesis_note}")
                return result

            if action_obj.action == "run_python" and action_obj.python_code:
                result.python_runs += 1
                sb = await self.sandbox.execute(
                    code=action_obj.python_code,
                    snapshot=snapshot,
                    policy=swarm_pol.python_sandbox,
                    team_id=team.config.team_id,
                )
                observations.append(
                    json.dumps(
                        {
                            "tool": "run_python",
                            "ok": sb.ok,
                            "stdout": sb.stdout[:2000],
                            "stderr": sb.stderr[:1000],
                            "output_json": sb.output_json,
                            "error": sb.error,
                        }
                    )
                )
                continue

            if action_obj.action == "spawn_agents":
                remaining_quota = max(0, swarm_pol.max_spawns_per_tick - spawns_used)
                batch = action_obj.spawns[: min(swarm_pol.max_active_subagents, remaining_quota)]
                if not batch:
                    observations.append("SPAWN_LIMIT_REACHED: proceed to finalize_tick.")
                    continue
                spawns_used += len(batch)
                tasks = [
                    asyncio.create_task(
                        self._run_subagent(
                            team=team,
                            snapshot=snapshot,
                            spec=spec,
                            scoped_quotes=scoped_quotes,
                        )
                    )
                    for spec in batch
                ]
                try:
                    reports = await asyncio.gather(*tasks)
                except asyncio.CancelledError:
                    for t in tasks:
                        t.cancel()
                    raise
                result.spawned_agents.extend(reports)
                observations.append(
                    json.dumps(
                        [
                            {
                                "role": r.role,
                                "summary": r.summary,
                                "model": r.model_used,
                                "error": r.error,
                            }
                            for r in reports
                        ]
                    )
                )

        # If max_lead_steps exhausted without explicit finalize_tick, hold safely
        return result

    async def _run_subagent(
        self,
        *,
        team: TeamState,
        snapshot: MarketSnapshot,
        spec: SpawnSpec,
        scoped_quotes: dict[str, Any],
    ) -> SubAgentReport:
        """Ephemeral depth-1 specialist sub-agent (cannot spawn nested sub-agents)."""
        agent_id = f"{team.config.team_id}-sub-{uuid4().hex[:6]}"
        llm_pol = team.config.llm_policy
        model = (
            spec.model_override
            if spec.model_override and spec.model_override in llm_pol.allowed_subagent_models
            else llm_pol.default_subagent_model
        )
        prompt = (
            f"You are specialist sub-agent '{spec.role}' for team '{team.config.name}'. "
            f"Goal: {spec.goal}. "
            "You operate at max depth 1 and cannot spawn other agents or place orders directly. "
            "Return a concise actionable research memo."
        )
        data = fence_untrusted_data("scoped_quotes", json.dumps(scoped_quotes))
        try:
            resp = await self.gateway.complete(
                LLMRequest(
                    team=team,
                    tick_id=snapshot.tick_id,
                    agent_role=f"subagent:{spec.role}",
                    model=model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": data},
                    ],
                    max_tokens=min(1024, spec.token_budget),
                )
            )
            return SubAgentReport(
                agent_id=agent_id,
                role=spec.role,
                summary=resp.content,
                model_used=resp.model,
                tokens_used=resp.prompt_tokens + resp.completion_tokens,
            )
        except Exception as exc:
            return SubAgentReport(
                agent_id=agent_id,
                role=spec.role,
                summary="",
                model_used=model,
                error=str(exc),
            )
