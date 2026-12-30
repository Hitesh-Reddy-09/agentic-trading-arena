from __future__ import annotations

import json
from dataclasses import dataclass

from trading_swarm.mcp_hub.hub import (
    NSE_BHAVCOPY_MCP_URL,
    NseMcpLiveProvider,
    _parse_mcp_http_body,
    parse_nse_mcp_quote,
)


@dataclass
class _StubResponse:
    text: str
    status_code: int = 200
    headers: dict[str, str] | None = None

    def __post_init__(self) -> None:
        self.headers = self.headers or {}


class _StubMcpHttpClient:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict, dict]] = []

    async def post(self, url: str, headers: dict, json: dict) -> _StubResponse:
        self.requests.append((url, headers, json))
        method = json["method"]
        if method == "initialize":
            return _StubResponse(
                text='{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26"}}',
                headers={"mcp-session-id": "sess-nse-123"},
            )
        if method == "tools/list":
            return _StubResponse(
                text=(
                    "event: message\n"
                    'data: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"get_bhavcopy"}]}}\n\n'
                )
            )
        if method == "tools/call":
            return _StubResponse(
                text=json_dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": json["id"],
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json_dumps(
                                        {
                                            "OpnPric": "2940.50",
                                            "HghPric": "2965.00",
                                            "LwPric": "2935.10",
                                            "ClsPric": "2955.25",
                                            "PrvsClsgPric": "2942.00",
                                            "TtlTradgVol": "4512300",
                                        }
                                    ),
                                }
                            ]
                        },
                    }
                )
            )
        raise AssertionError(f"Unexpected RPC method: {method}")


def json_dumps(obj: object) -> str:
    return json.dumps(obj)


def test_parse_nse_bhavcopy_and_live_quote_schemas() -> None:
    q1 = parse_nse_mcp_quote(
        "RELIANCE",
        {"ClsPric": "2,955.25", "OpnPric": "2,940.50", "TtlTradgVol": "12345"},
    )
    assert q1.symbol == "RELIANCE"
    assert q1.ltp_paise == 295525
    assert q1.open_paise == 294050
    assert q1.volume == 12345

    q2 = parse_nse_mcp_quote("TCS", {"CLOSE": 3980.0, "TOTTRDQTY": 50000})
    assert q2.ltp_paise == 398000
    assert q2.volume == 50000

    q3 = parse_nse_mcp_quote("INFY", {"lastPrice": 1865.75})
    assert q3.ltp_paise == 186575

    q4 = parse_nse_mcp_quote("SBIN", {"ltp_paise": 84500})
    assert q4.ltp_paise == 84500


def test_parse_mcp_http_body_json_and_sse() -> None:
    assert _parse_mcp_http_body('{"jsonrpc":"2.0","result":{"ok":true}}')["result"]["ok"] is True
    sse = 'event: message\ndata: {"jsonrpc":"2.0","result":{"sse":true}}\n\n'
    assert _parse_mcp_http_body(sse)["result"]["sse"] is True


async def test_nse_mcp_streamable_http_initialize_and_fetch_quotes() -> None:
    client = _StubMcpHttpClient()
    provider = NseMcpLiveProvider(
        transport="http",
        url=NSE_BHAVCOPY_MCP_URL,
        http_client=client,
    )
    # Note: httpx is imported lazily in _post_jsonrpc; inject a tiny stub only if missing
    import sys
    import types

    if "httpx" not in sys.modules:
        sys.modules["httpx"] = types.ModuleType("httpx")  # type: ignore[assignment]

    tools = await provider.list_tools()
    assert tools == [{"name": "get_bhavcopy"}]
    quotes = await provider.fetch_quotes(["RELIANCE"], tick_id=1)
    assert quotes["RELIANCE"].ltp_paise == 295525
    assert quotes["RELIANCE"].volume == 4512300

    # Ensure session ID was captured and sent on subsequent RPC calls
    assert client.requests[0][2]["method"] == "initialize"
    assert client.requests[1][1].get("Mcp-Session-Id") == "sess-nse-123"
    assert client.requests[2][1].get("Mcp-Session-Id") == "sess-nse-123"


class _FailingMcpHttpClient:
    async def post(self, url: str, headers: dict, json: dict) -> _StubResponse:
        return _StubResponse(text="market closed", status_code=503)


async def test_dual_nse_mcp_provider_fallback_and_tool_discovery() -> None:
    from trading_swarm.mcp_hub.hub import DualNseMcpProvider, NSE_CM_MARKET_MCP_URL

    dual = DualNseMcpProvider(
        cm_market_url=NSE_CM_MARKET_MCP_URL,
        bhavcopy_url=NSE_BHAVCOPY_MCP_URL,
        cm_http_client=_FailingMcpHttpClient(),
        bhavcopy_http_client=_StubMcpHttpClient(),
    )

    # cm-market fails with 503 -> falls back cleanly to nse-bhavcopy
    quotes = await dual.fetch_quotes(["RELIANCE"], tick_id=1)
    assert quotes["RELIANCE"].ltp_paise == 295525

    discovered = await dual.list_all_tools()
    assert discovered["nse-bhavcopy"] == [{"name": "get_bhavcopy"}]
    assert "cm-market" in discovered["errors"]
