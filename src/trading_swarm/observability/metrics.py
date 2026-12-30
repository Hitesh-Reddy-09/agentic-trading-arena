from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MetricsRegistry:
    """Zero-dependency Prometheus-compatible counters and gauges."""

    counters: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    gauges: dict[str, float] = field(default_factory=dict)

    def inc(self, name: str, value: int = 1) -> None:
        self.counters[name] += value

    def set_gauge(self, name: str, value: float) -> None:
        self.gauges[name] = value

    def render_prometheus(self) -> str:
        lines: list[str] = []
        for k in sorted(self.counters):
            lines.append(f"# TYPE trading_swarm_{k} counter")
            lines.append(f"trading_swarm_{k} {self.counters[k]}")
        for k in sorted(self.gauges):
            lines.append(f"# TYPE trading_swarm_{k} gauge")
            lines.append(f"trading_swarm_{k} {self.gauges[k]}")
        return "\n".join(lines) + ("\n" if lines else "")


class EventBroadcaster:
    """Fan-out hub streaming live tournament events to connected WebSocket clients."""

    def __init__(self) -> None:
        self._channels: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)

    def subscribe(self, tournament_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._channels[tournament_id].add(q)
        return q

    def unsubscribe(self, tournament_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._channels.get(tournament_id)
        if subs:
            subs.discard(q)
            if not subs:
                self._channels.pop(tournament_id, None)

    def publish(self, tournament_id: str, event: dict[str, Any]) -> int:
        subs = list(self._channels.get(tournament_id, ()))
        delivered = 0
        for q in subs:
            try:
                q.put_nowait(event)
                delivered += 1
            except asyncio.QueueFull:
                # Drop oldest event to keep real-time consumers fresh
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                    delivered += 1
                except asyncio.QueueEmpty:
                    pass
        return delivered
