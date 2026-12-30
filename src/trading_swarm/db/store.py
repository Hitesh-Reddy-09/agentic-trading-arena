from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from trading_swarm.domain.models import (
    EquitySnapshot,
    LedgerEntry,
    Order,
    Position,
    ProductType,
    TeamState,
    TournamentStatus,
)
from trading_swarm.orchestrator.tournament import TournamentOrchestrator


class SQLiteCheckpointStore:
    """Zero-dependency durable checkpoint store for crash recovery and local persistence.

    Stores tournament state, teams, positions, orders, ledger entries, equity curves,
    and events atomically in SQLite (WAL mode). Mirrors the Postgres schema in schema.sql.
    """

    def __init__(self, db_path: str | Path = "trading_swarm.db") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tournament_checkpoints (
                tournament_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                status TEXT NOT NULL,
                fee_model TEXT NOT NULL,
                slippage_bps INTEGER NOT NULL,
                current_tick_id INTEGER NOT NULL,
                started_at TEXT,
                ended_at TEXT,
                last_prices_json TEXT NOT NULL,
                events_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS team_checkpoints (
                tournament_id TEXT NOT NULL,
                team_id TEXT NOT NULL,
                state_json TEXT NOT NULL,
                equity_history_json TEXT NOT NULL,
                PRIMARY KEY (tournament_id, team_id),
                FOREIGN KEY (tournament_id) REFERENCES tournament_checkpoints(tournament_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS order_checkpoints (
                order_id TEXT PRIMARY KEY,
                tournament_id TEXT NOT NULL,
                team_id TEXT NOT NULL,
                tick_id INTEGER NOT NULL,
                order_json TEXT NOT NULL,
                FOREIGN KEY (tournament_id) REFERENCES tournament_checkpoints(tournament_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ledger_checkpoints (
                entry_id TEXT PRIMARY KEY,
                tournament_id TEXT NOT NULL,
                team_id TEXT NOT NULL,
                tick_id INTEGER NOT NULL,
                entry_json TEXT NOT NULL,
                FOREIGN KEY (tournament_id) REFERENCES tournament_checkpoints(tournament_id) ON DELETE CASCADE
            );
            """
        )
        self._conn.commit()

    def save_checkpoint(self, orch: TournamentOrchestrator) -> None:
        """Atomically persist the full state of a tournament after each tick or transition."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tournament_checkpoints (
                    tournament_id, name, status, fee_model, slippage_bps, current_tick_id,
                    started_at, ended_at, last_prices_json, events_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tournament_id) DO UPDATE SET
                    status=excluded.status,
                    current_tick_id=excluded.current_tick_id,
                    started_at=excluded.started_at,
                    ended_at=excluded.ended_at,
                    last_prices_json=excluded.last_prices_json,
                    events_json=excluded.events_json,
                    updated_at=excluded.updated_at
                """,
                (
                    orch.tournament_id,
                    orch.name,
                    orch.status.value,
                    orch.exchange.fee_model,
                    orch.exchange.slippage_bps,
                    orch.current_tick_id,
                    orch.started_at.isoformat() if orch.started_at else None,
                    orch.ended_at.isoformat() if orch.ended_at else None,
                    json.dumps(orch.exchange.last_valid_prices),
                    json.dumps(orch.events),
                    now,
                ),
            )

            for team_id, team in orch.exchange.teams.items():
                payload = team.model_dump(mode="json")
                # Tuple keys (symbol, product) serialize cleanly as list of records
                payload["positions"] = [
                    pos.model_dump(mode="json") for pos in team.positions.values()
                ]
                eq_hist = [
                    e.model_dump(mode="json") for e in orch.exchange.equity_history.get(team_id, [])
                ]
                self._conn.execute(
                    """
                    INSERT INTO team_checkpoints (tournament_id, team_id, state_json, equity_history_json)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(tournament_id, team_id) DO UPDATE SET
                        state_json=excluded.state_json,
                        equity_history_json=excluded.equity_history_json
                    """,
                    (orch.tournament_id, team_id, json.dumps(payload), json.dumps(eq_hist)),
                )

            for order in orch.exchange.orders.values():
                self._conn.execute(
                    """
                    INSERT INTO order_checkpoints (order_id, tournament_id, team_id, tick_id, order_json)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(order_id) DO UPDATE SET
                        order_json=excluded.order_json
                    """,
                    (
                        order.id,
                        orch.tournament_id,
                        order.team_id,
                        order.tick_id,
                        order.model_dump_json(),
                    ),
                )

            for entry in orch.exchange.ledger:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO ledger_checkpoints (entry_id, tournament_id, team_id, tick_id, entry_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        entry.id,
                        orch.tournament_id,
                        entry.team_id,
                        entry.tick_id,
                        entry.model_dump_json(),
                    ),
                )

    def restore_into(self, orch: TournamentOrchestrator) -> bool:
        """Restore a previously checkpointed tournament into an orchestrator instance."""
        row = self._conn.execute(
            """
            SELECT name, status, fee_model, slippage_bps, current_tick_id,
                   started_at, ended_at, last_prices_json, events_json
            FROM tournament_checkpoints WHERE tournament_id = ?
            """,
            (orch.tournament_id,),
        ).fetchone()
        if row is None:
            return False

        name, status, fee_model, slippage_bps, tick_id, started_at, ended_at, prices_j, events_j = row
        orch.name = name
        orch.status = TournamentStatus(status)
        orch.exchange.fee_model = fee_model
        orch.exchange.slippage_bps = int(slippage_bps)
        orch.current_tick_id = int(tick_id)
        orch.started_at = datetime.fromisoformat(started_at) if started_at else None
        orch.ended_at = datetime.fromisoformat(ended_at) if ended_at else None
        orch.exchange.last_valid_prices = json.loads(prices_j)
        orch.events = json.loads(events_j)

        orch.exchange.teams.clear()
        orch.exchange.equity_history.clear()
        team_rows = self._conn.execute(
            "SELECT team_id, state_json, equity_history_json FROM team_checkpoints WHERE tournament_id = ?",
            (orch.tournament_id,),
        ).fetchall()
        for team_id, state_j, eq_j in team_rows:
            data = json.loads(state_j)
            raw_positions = data.pop("positions", [])
            state = TeamState.model_validate(data)
            state.positions = {
                (p["symbol"], ProductType(p["product"])): Position.model_validate(p)
                for p in raw_positions
            }
            orch.exchange.teams[team_id] = state
            orch.exchange.equity_history[team_id] = [
                EquitySnapshot.model_validate(e) for e in json.loads(eq_j)
            ]

        orch.exchange.orders.clear()
        orch.exchange._idempotency_index.clear()
        order_rows = self._conn.execute(
            "SELECT order_json FROM order_checkpoints WHERE tournament_id = ? ORDER BY tick_id ASC",
            (orch.tournament_id,),
        ).fetchall()
        for (order_j,) in order_rows:
            order = Order.model_validate_json(order_j)
            orch.exchange.orders[order.id] = order
            orch.exchange._idempotency_index[order.idempotency_key] = order.id

        orch.exchange.ledger.clear()
        ledger_rows = self._conn.execute(
            "SELECT entry_json FROM ledger_checkpoints WHERE tournament_id = ? ORDER BY tick_id ASC",
            (orch.tournament_id,),
        ).fetchall()
        for (entry_j,) in ledger_rows:
            orch.exchange.ledger.append(LedgerEntry.model_validate_json(entry_j))

        return True

    def list_tournaments(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT tournament_id, name, status, current_tick_id, updated_at FROM tournament_checkpoints ORDER BY updated_at DESC"
        ).fetchall()
        return [
            {
                "tournament_id": r[0],
                "name": r[1],
                "status": r[2],
                "current_tick_id": r[3],
                "updated_at": r[4],
            }
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()
