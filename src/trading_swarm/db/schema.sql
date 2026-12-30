-- Production PostgreSQL 16 schema for Agentic Trading Swarm Arena
-- All monetary amounts are BIGINT in integer paise (1 INR = 100 paise)

CREATE TABLE IF NOT EXISTS tournaments (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    status TEXT NOT NULL,
    fee_model TEXT NOT NULL,
    slippage_bps INT NOT NULL DEFAULT 5,
    current_tick_id BIGINT NOT NULL DEFAULT 0,
    config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ,
    ended_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS teams (
    id TEXT NOT NULL,
    tournament_id UUID NOT NULL REFERENCES tournaments(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    starting_cash_paise BIGINT NOT NULL,
    cash_available_paise BIGINT NOT NULL,
    cash_reserved_paise BIGINT NOT NULL DEFAULT 0,
    cumulative_fees_paise BIGINT NOT NULL DEFAULT 0,
    peak_equity_paise BIGINT NOT NULL,
    universe_json JSONB NOT NULL,
    risk_limits_json JSONB NOT NULL,
    llm_policy_json JSONB NOT NULL,
    swarm_policy_json JSONB NOT NULL,
    llm_spend_usd NUMERIC(12,6) NOT NULL DEFAULT 0,
    llm_tokens_used BIGINT NOT NULL DEFAULT 0,
    used_fallback_count INT NOT NULL DEFAULT 0,
    timeout_count INT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    PRIMARY KEY (tournament_id, id)
);

CREATE TABLE IF NOT EXISTS market_snapshots (
    tournament_id UUID NOT NULL REFERENCES tournaments(id) ON DELETE CASCADE,
    tick_id BIGINT NOT NULL,
    symbol TEXT NOT NULL,
    ltp_paise BIGINT NOT NULL,
    open_paise BIGINT,
    high_paise BIGINT,
    low_paise BIGINT,
    close_paise BIGINT,
    volume BIGINT NOT NULL DEFAULT 0,
    upper_circuit_paise BIGINT,
    lower_circuit_paise BIGINT,
    source_ts TIMESTAMPTZ NOT NULL,
    captured_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL,
    PRIMARY KEY (tournament_id, tick_id, symbol)
);

CREATE TABLE IF NOT EXISTS orders (
    id UUID PRIMARY KEY,
    tournament_id UUID NOT NULL REFERENCES tournaments(id) ON DELETE CASCADE,
    team_id TEXT NOT NULL,
    tick_id BIGINT NOT NULL,
    idempotency_key TEXT UNIQUE NOT NULL,
    client_order_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    order_type TEXT NOT NULL,
    product TEXT NOT NULL,
    quantity INT NOT NULL CHECK (quantity > 0),
    limit_price_paise BIGINT,
    trigger_price_paise BIGINT,
    filled_qty INT NOT NULL DEFAULT 0,
    avg_fill_price_paise BIGINT,
    fees_paise BIGINT NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    reject_reason TEXT,
    rationale TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger_entries (
    id BIGSERIAL PRIMARY KEY,
    tournament_id UUID NOT NULL REFERENCES tournaments(id) ON DELETE CASCADE,
    team_id TEXT NOT NULL,
    order_id UUID,
    tick_id BIGINT NOT NULL,
    account TEXT NOT NULL,
    symbol TEXT,
    amount_paise BIGINT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS positions (
    tournament_id UUID NOT NULL REFERENCES tournaments(id) ON DELETE CASCADE,
    team_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    product TEXT NOT NULL,
    quantity INT NOT NULL,
    avg_cost_paise BIGINT NOT NULL,
    total_cost_basis_paise BIGINT NOT NULL,
    reserved_sell_qty INT NOT NULL DEFAULT 0,
    realized_pnl_paise BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY (tournament_id, team_id, symbol, product)
);

CREATE TABLE IF NOT EXISTS equity_curve (
    tournament_id UUID NOT NULL REFERENCES tournaments(id) ON DELETE CASCADE,
    team_id TEXT NOT NULL,
    tick_id BIGINT NOT NULL,
    total_equity_paise BIGINT NOT NULL,
    cash_total_paise BIGINT NOT NULL,
    holdings_value_paise BIGINT NOT NULL,
    realized_pnl_paise BIGINT NOT NULL,
    unrealized_pnl_paise BIGINT NOT NULL,
    cumulative_fees_paise BIGINT NOT NULL,
    drawdown_bps INT NOT NULL,
    PRIMARY KEY (tournament_id, team_id, tick_id)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id UUID PRIMARY KEY,
    tournament_id UUID NOT NULL REFERENCES tournaments(id) ON DELETE CASCADE,
    team_id TEXT NOT NULL,
    tick_id BIGINT NOT NULL,
    agent_role TEXT NOT NULL,
    provider TEXT NOT NULL,           -- openrouter | groq
    requested_model TEXT NOT NULL,
    actual_model TEXT NOT NULL,
    used_fallback BOOLEAN NOT NULL DEFAULT FALSE,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    cost_usd NUMERIC(12,6) NOT NULL DEFAULT 0,
    latency_ms INT NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    payload_hash TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Tenant isolation via Row-Level Security (RLS)
-- Worker connections set: SET app.current_team_id = 'team-alpha';
ALTER TABLE teams ENABLE ROW LEVEL SECURITY;
ALTER TABLE orders ENABLE ROW LEVEL SECURITY;
ALTER TABLE ledger_entries ENABLE ROW LEVEL SECURITY;
ALTER TABLE positions ENABLE ROW LEVEL SECURITY;
ALTER TABLE equity_curve ENABLE ROW LEVEL SECURITY;
ALTER TABLE llm_calls ENABLE ROW LEVEL SECURITY;

CREATE POLICY teams_isolation ON teams
    USING (id = current_setting('app.current_team_id', true));
CREATE POLICY orders_isolation ON orders
    USING (team_id = current_setting('app.current_team_id', true));
CREATE POLICY ledger_isolation ON ledger_entries
    USING (team_id = current_setting('app.current_team_id', true));
CREATE POLICY positions_isolation ON positions
    USING (team_id = current_setting('app.current_team_id', true));
CREATE POLICY equity_isolation ON equity_curve
    USING (team_id = current_setting('app.current_team_id', true));
CREATE POLICY llm_calls_isolation ON llm_calls
    USING (team_id = current_setting('app.current_team_id', true));

CREATE INDEX IF NOT EXISTS idx_orders_team_tick ON orders (tournament_id, team_id, tick_id);
CREATE INDEX IF NOT EXISTS idx_ledger_team_tick ON ledger_entries (tournament_id, team_id, tick_id);
CREATE INDEX IF NOT EXISTS idx_llm_calls_team_tick ON llm_calls (tournament_id, team_id, tick_id);
