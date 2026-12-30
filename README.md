# Agentic Trading Swarm Arena (NSE Paper Trading)

An N-team isolated agentic paper-trading competition platform for **NSE Equity Cash (`CNC` / `MIS`)** powered by **OpenRouter LLMs**, a centralized **NSE MCP Data Hub**, **Dynamic Team Lead Swarms**, and a **hardened Python analysis sandbox**.

## Key Features
- **Strict Team Isolation:** Parallel zero-interference trading universes with scoped symbol allowlists, private team memory, per-team OpenRouter quotas/USD caps, and isolated Python sandboxes.
- **Dynamic Team Lead Swarm:** Each team has a persistent **Team Lead Agent** that dynamically spawns specialist sub-agents at runtime (`spawn_agents`, `run_python`, `finalize_tick`), capped at `max_active_subagents=4`, `max_spawn_depth=1`, `max_spawns_per_tick=6`, and a hard per-round deadline.
- **Deterministic Paper Exchange & Double-Entry Ledger:** Integer-paise (`int`, never `float`) arithmetic, idempotency keys, slippage, volume participation caps, upper/lower circuit locks, NSE ₹0.05 tick validation, realistic Indian statutory fees (brokerage, STT, exchange txn, SEBI, stamp duty, GST), `MIS` auto square-off, and non-LLM Pre-Trade Risk Gate.
- **NSE MCP Data Hub:** Pluggable providers (`synthetic`, `replay`, `mcp_stdio`, `mcp_sse`, `mcp_http`) with read-only tool allowlist, single-flight snapshot coalescing, and circuit breaker auto-pause.
- **OpenRouter LLM Gateway:** Global + per-team concurrency semaphores, fallback chain on `429`/`5xx`, USD budget cap (`HOLD_ONLY` transition), prompt-injection fencing, and bounded structured output auto-repair.

## Quickstart

```bash
cp .env.example .env
# Add your OPENROUTER_API_KEY and NSE MCP server settings

# Local dev / tests
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -v

# Run API server
.venv/bin/uvicorn trading_swarm.api.app:app --reload --port 8000
```

## Production Stack (Docker Compose)

```bash
docker compose up -d postgres redis api
```

Set `SANDBOX_MODE=docker` and build the pinned non-root sandbox image:

```bash
docker compose --profile build-only build sandbox-image
```
