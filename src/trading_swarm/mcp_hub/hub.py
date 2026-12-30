from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from trading_swarm.domain.models import MarketQuote, MarketSnapshot, QuoteStatus


class MarketDataError(RuntimeError):
    """Raised when upstream market data cannot be fetched reliably."""


class CircuitBreakerOpenError(MarketDataError):
    """Raised when the NSE MCP circuit breaker is open."""


class MarketDataProvider(ABC):
    @abstractmethod
    async def fetch_quotes(self, symbols: list[str], tick_id: int) -> dict[str, MarketQuote]:
        """Fetch quotes for the requested symbols at tick_id."""

    async def call_readonly_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        raise NotImplementedError(f"Tool {tool_name} not implemented on this provider")


class SyntheticMockProvider(MarketDataProvider):
    """Deterministic NSE-style equity price generator for tests and local dev."""

    DEFAULT_PRICES_PAISE: dict[str, int] = {
        "RELIANCE": 295000,   # ₹2,950.00
        "TCS": 398000,        # ₹3,980.00
        "HDFCBANK": 172000,   # ₹1,720.00
        "INFY": 186500,       # ₹1,865.00
        "ICICIBANK": 128000,  # ₹1,280.00
        "SBIN": 84500,        # ₹845.00
        "ITC": 48500,         # ₹485.00
    }

    def __init__(self, seed: int = 42, volatility_bps: int = 80) -> None:
        self._rng = random.Random(seed)
        self._volatility_bps = volatility_bps
        self._prices: dict[str, int] = dict(self.DEFAULT_PRICES_PAISE)
        self._tick_cache: dict[int, dict[str, MarketQuote]] = {}

    async def fetch_quotes(self, symbols: list[str], tick_id: int) -> dict[str, MarketQuote]:
        if tick_id not in self._tick_cache:
            tick_quotes: dict[str, MarketQuote] = {}
            now = datetime.now(timezone.utc)
            for sym in sorted({s.upper() for s in symbols}):
                prev = self._prices.get(sym, 100000)
                if tick_id > 1:
                    delta_bps = self._rng.randint(-self._volatility_bps, self._volatility_bps)
                    nxt = max(100, prev + (prev * delta_bps) // 10_000)
                    # Snap to ₹0.05 tick size
                    nxt = max(5, (nxt // 5) * 5)
                else:
                    nxt = prev
                self._prices[sym] = nxt
                tick_quotes[sym] = MarketQuote(
                    symbol=sym,
                    ltp_paise=nxt,
                    open_paise=prev,
                    high_paise=max(prev, nxt),
                    low_paise=min(prev, nxt),
                    close_paise=prev,
                    volume=self._rng.randint(25_000, 250_000),
                    upper_circuit_paise=(prev * 110) // 100,
                    lower_circuit_paise=(prev * 90) // 100,
                    source_ts=now,
                    captured_at=now,
                    status=QuoteStatus.OK,
                )
            self._tick_cache[tick_id] = tick_quotes
        cached = self._tick_cache[tick_id]
        return {s.upper(): cached[s.upper()] for s in symbols if s.upper() in cached}

    async def call_readonly_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name == "get_market_status":
            return {"market": "NSE", "segment": "EQ", "status": "OPEN"}
        if tool_name == "get_quote":
            sym = str(arguments.get("symbol", "")).upper()
            tick_id = int(arguments.get("tick_id", 1))
            quotes = await self.fetch_quotes([sym], tick_id)
            return quotes[sym].model_dump(mode="json") if sym in quotes else {"error": "NOT_FOUND"}
        return {"tool": tool_name, "arguments": arguments, "source": "synthetic"}


class HistoricalReplayProvider(MarketDataProvider):
    """Replays pre-recorded immutable snapshots tick-by-tick without look-ahead bias."""

    def __init__(self, snapshots: list[MarketSnapshot]) -> None:
        self._by_tick: dict[int, MarketSnapshot] = {s.tick_id: s for s in snapshots}

    async def fetch_quotes(self, symbols: list[str], tick_id: int) -> dict[str, MarketQuote]:
        snap = self._by_tick.get(tick_id)
        if snap is None:
            raise MarketDataError(f"No replay snapshot available for tick_id={tick_id}")
        return {s.upper(): snap.quotes[s.upper()] for s in symbols if s.upper() in snap.quotes}


class NseMcpLiveProvider(MarketDataProvider):
    """Adapter for the user-provided NSE MCP server (stdio / SSE / Streamable HTTP).

    Uses the official `mcp` Python SDK when installed. All tool calls pass through
    the hub's read-only allowlist before reaching this adapter.
    """

    def __init__(
        self,
        *,
        transport: str = "http",
        url: str = "",
        command: str = "",
        args: list[str] | None = None,
    ) -> None:
        self.transport = transport
        self.url = url
        self.command = command
        self.args = args or []

    async def fetch_quotes(self, symbols: list[str], tick_id: int) -> dict[str, MarketQuote]:
        results: dict[str, MarketQuote] = {}
        now = datetime.now(timezone.utc)
        for sym in symbols:
            payload = await self.call_readonly_tool("get_quote", {"symbol": sym.upper()})
            if isinstance(payload, dict) and "ltp_paise" in payload:
                ltp_paise = int(payload["ltp_paise"])
            elif isinstance(payload, dict) and "lastPrice" in payload:
                ltp_paise = int(round(float(payload["lastPrice"]) * 100))
            elif isinstance(payload, dict) and "ltp" in payload:
                ltp_paise = int(round(float(payload["ltp"]) * 100))
            else:
                raise MarketDataError(f"Unexpected MCP quote schema for {sym}: {payload!r}")
            results[sym.upper()] = MarketQuote(
                symbol=sym.upper(),
                ltp_paise=ltp_paise,
                volume=int(payload.get("volume", 100_000)),
                source_ts=now,
                captured_at=now,
                status=QuoteStatus.OK,
            )
        return results

    async def call_readonly_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        try:
            from mcp import ClientSession  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MarketDataError(
                "Install optional dependency `pip install .[prod]` to use NseMcpLiveProvider"
            ) from exc

        if self.transport == "stdio":
            from mcp import StdioServerParameters  # type: ignore[import-not-found]
            from mcp.client.stdio import stdio_client  # type: ignore[import-not-found]

            params = StdioServerParameters(command=self.command, args=self.args)
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool(tool_name, arguments)
                    return _extract_mcp_content(res)

        if self.transport in {"sse", "http"}:
            from mcp.client.sse import sse_client  # type: ignore[import-not-found]

            async with sse_client(self.url) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool(tool_name, arguments)
                    return _extract_mcp_content(res)

        raise MarketDataError(f"Unsupported MCP transport: {self.transport}")


def _extract_mcp_content(result: Any) -> Any:
    import json

    content = getattr(result, "content", None) or []
    if not content:
        return {}
    first = content[0]
    text = getattr(first, "text", None)
    if text:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw_text": text}
    return {"raw": str(first)}


class MarketDataHub:
    """Centralized proxy with read-only allowlist, single-flight coalescing, and circuit breaker."""

    def __init__(
        self,
        *,
        provider: MarketDataProvider,
        allowlist: frozenset[str],
        failure_threshold: int = 3,
    ) -> None:
        self.provider = provider
        self.allowlist = allowlist
        self.failure_threshold = failure_threshold

        self._snapshots: dict[tuple[str, int], MarketSnapshot] = {}
        self._inflight: dict[tuple[str, int], asyncio.Task[MarketSnapshot]] = {}
        self._consecutive_failures = 0
        self.circuit_open = False
        self.upstream_fetch_count = 0

    def reset_circuit(self) -> None:
        self._consecutive_failures = 0
        self.circuit_open = False

    async def capture_snapshot(
        self,
        *,
        tournament_id: str,
        tick_id: int,
        symbols: list[str],
    ) -> MarketSnapshot:
        """Capture (or coalesce) a single immutable snapshot shared by all N teams."""
        key = (tournament_id, tick_id)
        if key in self._snapshots:
            return self._snapshots[key]

        if self.circuit_open:
            raise CircuitBreakerOpenError(
                f"NSE MCP circuit breaker open after {self._consecutive_failures} failures"
            )

        if key in self._inflight:
            return await self._inflight[key]

        async def _do_fetch() -> MarketSnapshot:
            try:
                self.upstream_fetch_count += 1
                quotes = await self.provider.fetch_quotes(sorted(set(symbols)), tick_id)
                snap = MarketSnapshot(
                    tournament_id=tournament_id,
                    tick_id=tick_id,
                    quotes=quotes,
                )
                self._snapshots[key] = snap
                self._consecutive_failures = 0
                return snap
            except Exception as exc:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.failure_threshold:
                    self.circuit_open = True
                raise MarketDataError(f"Failed fetching snapshot for tick {tick_id}: {exc}") from exc
            finally:
                self._inflight.pop(key, None)

        task = asyncio.create_task(_do_fetch())
        self._inflight[key] = task
        return await task

    async def call_tool_for_team(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        allowed_symbols: set[str],
    ) -> Any:
        if tool_name not in self.allowlist:
            raise PermissionError(f"MCP tool '{tool_name}' is blocked by read-only allowlist")
        if self.circuit_open:
            raise CircuitBreakerOpenError("NSE MCP circuit breaker is open")
        sym = arguments.get("symbol")
        if sym is not None and str(sym).upper() not in {s.upper() for s in allowed_symbols}:
            raise PermissionError(f"Symbol '{sym}' is outside this team's allowed universe")
        return await self.provider.call_readonly_tool(tool_name, arguments)

    def get_snapshot(self, tournament_id: str, tick_id: int) -> MarketSnapshot | None:
        return self._snapshots.get((tournament_id, tick_id))
