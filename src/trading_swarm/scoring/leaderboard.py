from __future__ import annotations

import math
from decimal import Decimal

from pydantic import BaseModel

from trading_swarm.exchange.engine import PaperExchangeEngine


class LeaderboardRow(BaseModel):
    rank: int
    team_id: str
    name: str
    starting_cash_paise: int
    final_equity_paise: int
    net_profit_paise: int
    net_return_pct: float
    realized_pnl_paise: int
    unrealized_pnl_paise: int
    cumulative_fees_paise: int
    max_drawdown_pct: float
    sharpe_ratio: float
    llm_spend_usd: float
    llm_tokens_used: int
    used_fallback_count: int
    timeout_count: int
    status: str


def _sharpe_ratio(equity_points: list[int]) -> float:
    if len(equity_points) < 3:
        return 0.0
    returns = [
        (equity_points[i] - equity_points[i - 1]) / equity_points[i - 1]
        for i in range(1, len(equity_points))
        if equity_points[i - 1] > 0
    ]
    if len(returns) < 2:
        return 0.0
    mean_r = sum(returns) / len(returns)
    var = sum((r - mean_r) ** 2 for r in returns) / (len(returns) - 1)
    std = math.sqrt(var)
    if std == 0:
        return 0.0
    return round((mean_r / std) * math.sqrt(len(returns)), 4)


def compute_leaderboard(exchange: PaperExchangeEngine) -> list[LeaderboardRow]:
    rows: list[LeaderboardRow] = []
    for team_id, team in exchange.teams.items():
        history = exchange.equity_history.get(team_id, [])
        eq = history[-1] if history else exchange.compute_equity(team_id)
        start = team.config.starting_cash_paise
        profit = eq.total_equity_paise - start
        ret_pct = float(
            (Decimal(profit) / Decimal(start) * Decimal(100)).quantize(Decimal("0.0001"))
        )
        max_dd_bps = max((h.drawdown_bps for h in history), default=eq.drawdown_bps)
        sharpe = _sharpe_ratio([start] + [h.total_equity_paise for h in history])

        rows.append(
            LeaderboardRow(
                rank=0,
                team_id=team_id,
                name=team.config.name,
                starting_cash_paise=start,
                final_equity_paise=eq.total_equity_paise,
                net_profit_paise=profit,
                net_return_pct=ret_pct,
                realized_pnl_paise=eq.realized_pnl_paise,
                unrealized_pnl_paise=eq.unrealized_pnl_paise,
                cumulative_fees_paise=eq.cumulative_fees_paise,
                max_drawdown_pct=round(max_dd_bps / 100.0, 2),
                sharpe_ratio=sharpe,
                llm_spend_usd=round(team.llm_spend_usd, 6),
                llm_tokens_used=team.llm_tokens_used,
                used_fallback_count=team.used_fallback_count,
                timeout_count=team.timeout_count,
                status=team.status.value,
            )
        )

    # Deterministic tie-breaker:
    # 1. Higher Net Return %
    # 2. Lower Max Drawdown %
    # 3. Higher Sharpe Ratio
    # 4. Lower OpenRouter USD spend
    rows.sort(
        key=lambda r: (
            -r.net_return_pct,
            r.max_drawdown_pct,
            -r.sharpe_ratio,
            r.llm_spend_usd,
            r.team_id,
        )
    )
    for idx, row in enumerate(rows, start=1):
        row.rank = idx
    return rows
