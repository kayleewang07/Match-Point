-- Data-integrity checks. Each statement returns (check_name, violations).
-- Ingestion fails (and rolls back) if any check reports violations > 0.
-- Statements are separated by a line containing only "-- @check".

-- @check
SELECT 'duplicate_natural_keys' AS check_name, count(*) AS violations
FROM (SELECT natural_key FROM matches GROUP BY natural_key HAVING count(*) > 1) d;

-- @check
SELECT 'invalid_winner_side', count(*) FROM matches WHERE winner_side NOT IN (1, 2);

-- @check
SELECT 'participants_missing_match', count(*)
FROM match_participants mp LEFT JOIN matches m USING (match_id)
WHERE m.match_id IS NULL;

-- @check
SELECT 'participants_missing_player', count(*)
FROM match_participants mp LEFT JOIN players p USING (player_id)
WHERE p.player_id IS NULL;

-- @check
SELECT 'matches_missing_tournament', count(*)
FROM matches m LEFT JOIN tournaments t USING (tournament_id)
WHERE t.tournament_id IS NULL;

-- @check
-- every match must have exactly two participant rows and two distinct players
SELECT 'matches_without_two_distinct_players', count(*)
FROM matches m
LEFT JOIN (
    SELECT match_id, count(*) AS n_rows, count(DISTINCT player_id) AS n_players
    FROM match_participants GROUP BY match_id
) c USING (match_id)
WHERE coalesce(c.n_rows, 0) <> 2 OR coalesce(c.n_players, 0) <> 2;

-- @check
-- exactly one winner per match, consistent with matches.winner_side
SELECT 'winner_flag_inconsistent', count(*)
FROM matches m
JOIN (
    SELECT match_id,
           sum(is_winner::int) AS n_winners,
           max(CASE WHEN is_winner THEN side END) AS win_side
    FROM match_participants GROUP BY match_id
) w USING (match_id)
WHERE w.n_winners <> 1 OR w.win_side <> m.winner_side;

-- @check
-- player discipline must match the match discipline (separate rating pools)
SELECT 'player_discipline_mismatch', count(*)
FROM match_participants mp
JOIN matches m USING (match_id)
JOIN players p USING (player_id)
WHERE p.discipline <> m.discipline;

-- @check
-- a join that should be 1:2 must not change the row count
SELECT 'join_rowcount_matches_x_participants',
       abs((SELECT count(*) FROM matches m JOIN match_participants mp USING (match_id))
           - 2 * (SELECT count(*) FROM matches));

-- @check
SELECT 'match_outside_tournament_dates', count(*)
FROM matches m JOIN tournaments t USING (tournament_id)
WHERE m.match_date NOT BETWEEN t.first_match_date AND t.last_match_date;
