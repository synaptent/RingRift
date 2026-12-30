"""Move storage shared by GameReplayDB and the legacy inline migration."""

MOVE_LOOKUP_INDEX_SQL = "CREATE INDEX IF NOT EXISTS idx_moves_lookup ON game_moves(game_id, move_number)"

GAME_MOVES_TABLE_SQL = """CREATE TABLE IF NOT EXISTS game_moves (
    game_id TEXT NOT NULL,
    move_number INTEGER NOT NULL,
    turn_number INTEGER NOT NULL,
    player INTEGER NOT NULL,
    phase TEXT NOT NULL,
    move_type TEXT NOT NULL,
    move_json TEXT NOT NULL,
    timestamp TEXT,
    think_time_ms INTEGER,
    -- v2 additions: time remaining and engine evaluation
    time_remaining_ms INTEGER,
    engine_eval REAL,
    engine_eval_type TEXT,
    engine_depth INTEGER,
    engine_nodes INTEGER,
    engine_pv TEXT,
    engine_time_ms INTEGER,
    -- v10 additions: soft policy targets from MCTS search
    move_probs TEXT,
    -- v11 additions: rich search statistics for auxiliary training
    search_stats_json TEXT,
    -- v18 additions: pre-computed heuristic features for v5 training
    heuristic_features BLOB,
    PRIMARY KEY (game_id, move_number),
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);"""
