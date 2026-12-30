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


NSE_BHAVCOPY_MCP_URL = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
NSE_CM_MARKET_MCP_URL = "https://mcp.nseindia.in/cmmkt/mcp"


def parse_nse_mcp_quote(symbol: str, payload: Any, now: datetime | None = None) -> MarketQuote:
    """Parse NSE live or Bhavcopy CM quote payloads into an integer-paise MarketQuote."""
    ts = now or datetime.now(timezone.utc)
    if isinstance(payload, list) and payload:
        payload = payload[0]
    if not isinstance(payload, dict):
        raise MarketDataError(f"Unexpected MCP quote schema for {symbol}: {payload!r}")

    def _to_paise(keys: tuple[str, ...], *, already_paise: bool = False) -> int | None:
        for k in keys:
            val = payload.get(k)
            if val is not None and val != "":
                try:
                    num = float(str(val).replace(",", ""))
                    if num > 0:
                        return int(round(num if already_paise else num * 100))
                except ValueError:
                    continue
        return None

    ltp_paise = _to_paise(("ltp_paise",), already_paise=True) or _to_paise(
        ("lastPrice", "ltp", "LTP", "CLOSE", "close", "ClsPric", "LastPric", "PREVCLOSE")
    )
    if ltp_paise is None:
        raise MarketDataError(f"No price field found in MCP quote for {symbol}: {payload!r}")

    open_p = _to_paise(("open_paise",), already_paise=True) or _to_paise(
        ("OPEN", "open", "OpnPric")
    )
    high_p = _to_paise(("high_paise",), already_paise=True) or _to_paise(
        ("HIGH", "high", "HghPric")
    )
    low_p = _to_paise(("low_paise",), already_paise=True) or _to_paise(
        ("LOW", "low", "LwPric")
    )
    close_p = _to_paise(("close_paise",), already_paise=True) or _to_paise(
        ("PREVCLOSE", "prevClose", "PrvsClsgPric", "CLOSE", "close")
    )

    vol = 100_000
    for vk in ("volume", "TOTTRDQTY", "TtlTradgVol", "totalTradedVolume"):
        raw_v = payload.get(vk)
        if raw_v is not None and raw_v != "":
            try:
                vol = max(0, int(float(str(raw_v).replace(",", ""))))
                break
            except ValueError:
                continue

    return MarketQuote(
        symbol=symbol.upper(),
        ltp_paise=ltp_paise,
        open_paise=open_p,
        high_paise=high_p,
        low_paise=low_p,
        close_paise=close_p,
        volume=vol,
        source_ts=ts,
        captured_at=ts,
        status=QuoteStatus.OK,
    )


def _parse_mcp_http_body(body: str) -> dict[str, Any]:
    """Parse either plain JSON or SSE-framed `data: {...}` Streamable HTTP MCP responses."""
    import json

    stripped = body.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    for line in stripped.splitlines():
        if line.startswith("data:"):
            candidate = line[5:].strip()
            if candidate and candidate.startswith("{"):
                return json.loads(candidate)
    raise MarketDataError(f"Unparseable MCP Streamable HTTP response: {stripped[:240]}")


class NseMcpLiveProvider(MarketDataProvider):
    """Adapter for the NSE Bhavcopy / live MCP server (Streamable HTTP, SSE, or stdio).

    Default URL: https://mcp.nseindia.in/bhavcopy/cm/mcp (Streamable HTTP).
    For `transport="http"`, sends standard MCP JSON-RPC 2.0 requests via `httpx`
    so it works on lightweight serverless deployments (Vercel/Render) without requiring
    the full `mcp` SDK package. All tool calls pass through the hub's read-only allowlist.
    """

    def __init__(
        self,
        *,
        transport: str = "http",
        url: str = NSE_BHAVCOPY_MCP_URL,
        command: str = "",
        args: list[str] | None = None,
        quote_tool_name: str = "get_quote",
        timeout_seconds: float = 20.0,
        http_client: Any = None,
    ) -> None:
        self.transport = transport
        self.url = url or NSE_BHAVCOPY_MCP_URL
        self.command = command
        self.args = args or []
        self.quote_tool_name = quote_tool_name
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client
        self._session_id: str | None = None
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _post_jsonrpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        if self._http_client is not None:
            resp = await self._http_client.post(self.url, headers=headers, json=payload)
        else:
            try:
                import httpx  # type: ignore[import-not-found]
            except ImportError as exc:
                raise MarketDataError("Install `httpx` to call NSE MCP Streamable HTTP") from exc
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(self.url, headers=headers, json=payload)

        if resp.status_code >= 400:
            raise MarketDataError(
                f"NSE MCP HTTP {resp.status_code}: {resp.text[:240]}"
            )

        sid = resp.headers.get("mcp-session-id") or resp.headers.get("Mcp-Session-Id")
        if sid:
            self._session_id = sid

        data = _parse_mcp_http_body(resp.text)
        if "error" in data:
            raise MarketDataError(f"NSE MCP RPC error: {data['error']}")
        return data.get("result", {})

    async def ensure_initialized(self) -> None:
        if self._session_id is not None or self.transport != "http":
            return
        await self._post_jsonrpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "agentic-trading-arena", "version": "0.2.0"},
            },
        )

    async def list_tools(self) -> list[dict[str, Any]]:
        """Discover available tools exposed by the NSE MCP server."""
        if self.transport == "http":
            await self.ensure_initialized()
            result = await self._post_jsonrpc("tools/list", {})
            return list(result.get("tools") or [])
        raise MarketDataError(f"list_tools over HTTP only implemented for transport='http' (got {self.transport})")

    async def fetch_quotes(self, symbols: list[str], tick_id: int) -> dict[str, MarketQuote]:
        results: dict[str, MarketQuote] = {}
        now = datetime.now(timezone.utc)
        for sym in symbols:
            payload = await self.call_readonly_tool(self.quote_tool_name, {"symbol": sym.upper()})
            results[sym.upper()] = parse_nse_mcp_quote(sym.upper(), payload, now=now)
        return results

    async def call_readonly_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if self.transport == "http":
            await self.ensure_initialized()
            result = await self._post_jsonrpc(
                "tools/call",
                {"name": tool_name, "arguments": arguments},
            )
            return _extract_mcp_dict_content(result)

        try:
            from mcp import ClientSession  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MarketDataError(
                "Install optional dependency `pip install .[prod]` to use stdio/sse MCP transport"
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

        if self.transport == "sse":
            from mcp.client.sse import sse_client  # type: ignore[import-not-found]

            async with sse_client(self.url) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.call_tool(tool_name, arguments)
                    return _extract_mcp_content(res)

        raise MarketDataError(f"Unsupported MCP transport: {self.transport}")


class DualNseMcpProvider(MarketDataProvider):
    """Combines both official NSE Streamable HTTP MCP connectors:
      - cm-market:    https://mcp.nseindia.in/cmmkt/mcp (live intraday capital market data)
      - nse-bhavcopy: https://mcp.nseindia.in/bhavcopy/cm/mcp (EOD / historical Bhavcopy data)

    Fetches quotes from `cm-market` first and falls back to `nse-bhavcopy` when
    live quotes are unavailable (e.g. after market hours or holidays).
    """

    def __init__(
        self,
        *,
        cm_market_url: str = NSE_CM_MARKET_MCP_URL,
        bhavcopy_url: str = NSE_BHAVCOPY_MCP_URL,
        timeout_seconds: float = 20.0,
        cm_http_client: Any = None,
        bhavcopy_http_client: Any = None,
    ) -> None:
        self.cm_market = NseMcpLiveProvider(
            transport="http",
            url=cm_market_url,
            timeout_seconds=timeout_seconds,
            http_client=cm_http_client,
        )
        self.bhavcopy = NseMcpLiveProvider(
            transport="http",
            url=bhavcopy_url,
            timeout_seconds=timeout_seconds,
            http_client=bhavcopy_http_client,
        )

    async def list_all_tools(self) -> dict[str, list[dict[str, Any]]]:
        """Discover tools exposed by both NSE MCP connectors."""
        cm_tools: list[dict[str, Any]] = []
        bhav_tools: list[dict[str, Any]] = []
        errors: dict[str, str] = {}
        try:
            cm_tools = await self.cm_market.list_tools()
        except Exception as exc:
            errors["cm-market"] = str(exc)
        try:
            bhav_tools = await self.bhavcopy.list_tools()
        except Exception as exc:
            errors["nse-bhavcopy"] = str(exc)
        result: dict[str, Any] = {
            "cm-market": cm_tools,
            "nse-bhavcopy": bhav_tools,
        }
        if errors:
            result["errors"] = errors
        return result

    async def fetch_quotes(self, symbols: list[str], tick_id: int) -> dict[str, MarketQuote]:
        try:
            return await self.cm_market.fetch_quotes(symbols, tick_id)
        except Exception:
            return await self.bhavcopy.fetch_quotes(symbols, tick_id)

    async def call_readonly_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        target = self.bhavcopy if "bhav" in tool_name.lower() else self.cm_market
        return await target.call_readonly_tool(tool_name, arguments)


def _extract_mcp_dict_content(result: dict[str, Any]) -> Any:
    import json

    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    content = result.get("content") or []
    if not content:
        return result
    first = content[0]
    text = first.get("text") if isinstance(first, dict) else getattr(first, "text", None)
    if text:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw_text": text}
    return first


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
