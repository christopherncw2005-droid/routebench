-- RouteBench results store (SQLite).

CREATE TABLE IF NOT EXISTS prompts (
    id           TEXT PRIMARY KEY,
    split        TEXT NOT NULL,          -- train | test
    category     TEXT NOT NULL,
    difficulty   TEXT NOT NULL,
    answer_type  TEXT NOT NULL,
    prompt       TEXT NOT NULL,
    reference    TEXT NOT NULL           -- JSON-encoded reference answer
);

-- One row per (run, model tier, prompt): what each model replied in the offline run.
CREATE TABLE IF NOT EXISTS responses (
    run_id        TEXT NOT NULL,
    tier          TEXT NOT NULL,         -- small | large
    model         TEXT NOT NULL,
    prompt_id     TEXT NOT NULL REFERENCES prompts(id),
    text          TEXT,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    latency_ms    REAL NOT NULL,
    cost_usd      REAL NOT NULL,
    error         TEXT,
    outcome       TEXT NOT NULL,         -- correct | wrong_answer | invalid_format | provider_error
    valid_format  INTEGER NOT NULL,
    PRIMARY KEY (run_id, tier, prompt_id)
);

-- One row per (run, strategy, test prompt): what the user would have received.
CREATE TABLE IF NOT EXISTS strategy_results (
    run_id        TEXT NOT NULL,
    strategy      TEXT NOT NULL,
    prompt_id     TEXT NOT NULL REFERENCES prompts(id),
    route         TEXT NOT NULL,         -- small | large | small>large
    final_tier    TEXT NOT NULL,
    outcome       TEXT NOT NULL,
    correct       INTEGER NOT NULL,
    latency_ms    REAL NOT NULL,
    cost_usd      REAL NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    PRIMARY KEY (run_id, strategy, prompt_id)
);

CREATE TABLE IF NOT EXISTS run_info (
    run_id     TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    info_json  TEXT NOT NULL             -- models, seed, router threshold and diagnostics
);

-- Simulated online traffic: one row per request.
CREATE TABLE IF NOT EXISTS ab_requests (
    experiment    TEXT NOT NULL,
    request_id    INTEGER NOT NULL,
    user_id       TEXT NOT NULL,
    arm           TEXT NOT NULL,         -- control | treatment
    strategy      TEXT NOT NULL,
    prompt_id     TEXT NOT NULL REFERENCES prompts(id),
    route         TEXT NOT NULL,
    outcome       TEXT NOT NULL,
    correct       INTEGER NOT NULL,
    latency_ms    REAL NOT NULL,
    cost_usd      REAL NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    PRIMARY KEY (experiment, request_id)
);

CREATE TABLE IF NOT EXISTS ab_results (
    experiment  TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    result_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_strategy_results_run ON strategy_results (run_id, strategy);
CREATE INDEX IF NOT EXISTS idx_ab_requests_arm ON ab_requests (experiment, arm);
