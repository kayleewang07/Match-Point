-- Match Point: core relational schema.
-- Rerunnable: drops and recreates everything inside the ingestion transaction.

DROP TABLE IF EXISTS model_rows CASCADE;
DROP TABLE IF EXISTS elo_pre_match CASCADE;
DROP TABLE IF EXISTS h2h_features CASCADE;
DROP TABLE IF EXISTS player_match_features CASCADE;
DROP TABLE IF EXISTS match_participants CASCADE;
DROP TABLE IF EXISTS matches CASCADE;
DROP TABLE IF EXISTS players CASCADE;
DROP TABLE IF EXISTS tournaments CASCADE;

-- One row per tournament *edition* (the source reuses names across years).
CREATE TABLE tournaments (
    tournament_id     text PRIMARY KEY,         -- 'bwf-<index id>' when matched to index.json, else 'tmp-<hash>'
    source_index_id   integer,                  -- id from the source's index.json (nullable)
    name              text NOT NULL,            -- original tournament name as published
    tier              text NOT NULL,
    host_location     text,
    first_match_date  date NOT NULL,
    last_match_date   date NOT NULL,
    season            integer NOT NULL,         -- calendar year of first_match_date
    CHECK (last_match_date >= first_match_date)
);

-- One row per player per discipline (separate MS / WS identity pools).
CREATE TABLE players (
    player_id      text PRIMARY KEY,            -- deterministic hash of (discipline, identity key)
    discipline     char(2) NOT NULL CHECK (discipline IN ('MS', 'WS')),
    display_name   text NOT NULL,               -- most frequent original spelling
    identity_key   text NOT NULL,               -- casefolded, whitespace-collapsed name (+ source [id] suffix)
    source_bwf_id  integer,                     -- the source's [player-id] disambiguation suffix, when present
    n_name_variants integer NOT NULL,
    UNIQUE (discipline, identity_key)
);

CREATE TABLE matches (
    match_id          text PRIMARY KEY,         -- deterministic hash of the natural key below
    tournament_id     text NOT NULL REFERENCES tournaments (tournament_id),
    discipline        char(2) NOT NULL CHECK (discipline IN ('MS', 'WS')),
    match_date        date NOT NULL,
    round_raw         text,                     -- original label, may be blank
    round_stage       text NOT NULL,            -- normalized: Qualification, R64 ... Final, Group, Bronze, Unknown
    round_rank        smallint,                 -- ordinal stage (Qualification 0 ... Final 6); NULL when Unknown
    is_qualification  boolean NOT NULL,
    winner_side       smallint NOT NULL CHECK (winner_side IN (1, 2)),
    score_raw         text NOT NULL,
    n_games           smallint NOT NULL,
    scoring_format    text NOT NULL,            -- '21x3' or '11x5' (the 2014 best-of-five trial)
    incomplete_score  boolean NOT NULL,         -- winner did not reach the games needed: retirement or partial record
    source_file       text NOT NULL,
    source_row        integer NOT NULL,
    natural_key       text NOT NULL UNIQUE      -- discipline|tournament_id|date|round|team1|team2
);

CREATE TABLE match_participants (
    match_id     text NOT NULL REFERENCES matches (match_id),
    side         smallint NOT NULL CHECK (side IN (1, 2)),
    player_id    text NOT NULL REFERENCES players (player_id),
    source_name  text NOT NULL,                 -- name exactly as it appears in the source row
    at_home      boolean NOT NULL,
    is_winner    boolean NOT NULL,
    games_won    smallint NOT NULL,
    points_won   integer NOT NULL,
    points_lost  integer NOT NULL,
    PRIMARY KEY (match_id, side),
    UNIQUE (match_id, player_id)
);

CREATE INDEX ON matches (discipline, match_date);
CREATE INDEX ON matches (tournament_id, match_date);
CREATE INDEX ON match_participants (player_id);
