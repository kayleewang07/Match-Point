-- Pre-match player features.
--
-- PREDICTION CUTOFF: features for a match on day D use only matches dated
-- strictly before D. Within-day order is not recorded in the source, so every
-- match on day D sees the same frozen history (start of day D). This is
-- enforced by aggregating to player-day first and using window frames that
-- end at "1 PRECEDING" day row, or RANGE frames ending one day before D.
--
-- Output: player_match_features (one row per match participant)
--         h2h_features          (one row per match)

DROP TABLE IF EXISTS player_match_features;
DROP TABLE IF EXISTS h2h_features;

CREATE TABLE player_match_features AS
WITH pm AS (                       -- one row per player per match
    SELECT mp.match_id,
           mp.player_id,
           m.tournament_id,
           m.match_date,
           m.is_qualification,
           mp.is_winner::int                         AS win,
           mp.points_won,
           mp.points_won + mp.points_lost            AS points_total,
           CASE WHEN mp.points_won + mp.points_lost > 0
                THEN mp.points_won::numeric / (mp.points_won + mp.points_lost)
           END                                       AS point_share
    FROM match_participants mp
    JOIN matches m USING (match_id)
),
player_day AS (                    -- collapse to player-day so same-day results cannot leak
    SELECT player_id, match_date,
           count(*)          AS n,
           sum(win)          AS wins,
           sum(points_won)   AS pw,
           sum(points_total) AS pt
    FROM pm
    GROUP BY player_id, match_date
),
day_windows AS (
    SELECT player_id, match_date,
           coalesce(sum(n)    OVER w_before, 0)  AS prior_matches,
           coalesce(sum(wins) OVER w_before, 0)  AS prior_wins,
           lag(match_date)    OVER w_order       AS last_match_date,
           coalesce(sum(n)    OVER w_365, 0)     AS matches_365d,
           coalesce(sum(wins) OVER w_365, 0)     AS wins_365d,
           sum(pw)            OVER w_365         AS points_won_365d,
           sum(pt)            OVER w_365         AS points_total_365d
    FROM player_day
    WINDOW w_order  AS (PARTITION BY player_id ORDER BY match_date),
           w_before AS (PARTITION BY player_id ORDER BY match_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
           w_365    AS (PARTITION BY player_id ORDER BY match_date
                        RANGE BETWEEN INTERVAL '365 days' PRECEDING AND INTERVAL '1 day' PRECEDING)
),
pm_seq AS (                        -- running totals by match sequence, for "last 10 matches"
    SELECT player_id, match_id, match_date,
           row_number()       OVER w_seq AS seq,
           sum(win)           OVER w_seq AS cum_wins,
           sum(point_share)   OVER w_seq AS cum_point_share
    FROM pm
    WINDOW w_seq AS (PARTITION BY player_id ORDER BY match_date, match_id
                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
),
tournament_day AS (                -- earlier days of the *same* tournament
    SELECT player_id, tournament_id, match_date,
           coalesce(sum(n) OVER w_tour, 0)               AS tournament_matches_before,
           coalesce(bool_or(q) OVER w_tour, false)       AS came_through_qualifying
    FROM (
        SELECT player_id, tournament_id, match_date, count(*) AS n, bool_or(is_qualification) AS q
        FROM pm GROUP BY player_id, tournament_id, match_date
    ) x
    WINDOW w_tour AS (PARTITION BY player_id, tournament_id ORDER BY match_date
                      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
)
SELECT pm.match_id,
       pm.player_id,
       pm.match_date,
       dw.prior_matches::int                                   AS prior_matches,
       dw.prior_wins::int                                      AS prior_wins,
       (pm.match_date - dw.last_match_date)                    AS days_since_last,
       dw.matches_365d::int                                    AS matches_365d,
       CASE WHEN dw.matches_365d > 0
            THEN dw.wins_365d::numeric / dw.matches_365d END   AS win_rate_365d,
       CASE WHEN dw.points_total_365d > 0
            THEN dw.points_won_365d::numeric / dw.points_total_365d END AS point_share_365d,
       -- last-10: all matches before today have seq <= prior_matches because seq is ordered by date
       least(dw.prior_matches, 10)::int                        AS last10_n,
       CASE WHEN dw.prior_matches > 0
            THEN (s_now.cum_wins - coalesce(s_old.cum_wins, 0))::numeric
                 / least(dw.prior_matches, 10) END             AS win_rate_last10,
       CASE WHEN dw.prior_matches > 0
            THEN (s_now.cum_point_share - coalesce(s_old.cum_point_share, 0))
                 / least(dw.prior_matches, 10) - 0.5 END       AS point_margin_last10,
       td.tournament_matches_before::int                       AS tournament_matches_before,
       td.came_through_qualifying                              AS came_through_qualifying
FROM pm
JOIN day_windows dw
  ON dw.player_id = pm.player_id AND dw.match_date = pm.match_date
JOIN tournament_day td
  ON td.player_id = pm.player_id AND td.tournament_id = pm.tournament_id AND td.match_date = pm.match_date
LEFT JOIN pm_seq s_now
  ON s_now.player_id = pm.player_id AND s_now.seq = dw.prior_matches
LEFT JOIN pm_seq s_old
  ON s_old.player_id = pm.player_id AND s_old.seq = dw.prior_matches - 10;

ALTER TABLE player_match_features ADD PRIMARY KEY (match_id, player_id);


CREATE TABLE h2h_features AS
WITH pairs AS (                    -- unordered pair key per match
    SELECT m.match_id, m.match_date,
           least(a.player_id, b.player_id)    AS player_lo,
           greatest(a.player_id, b.player_id) AS player_hi,
           CASE WHEN a.is_winner THEN a.player_id ELSE b.player_id END AS winner_id
    FROM matches m
    JOIN match_participants a ON a.match_id = m.match_id AND a.side = 1
    JOIN match_participants b ON b.match_id = m.match_id AND b.side = 2
),
pair_day AS (
    SELECT player_lo, player_hi, match_date,
           count(*)                                 AS n,
           sum((winner_id = player_lo)::int)        AS lo_wins
    FROM pairs GROUP BY player_lo, player_hi, match_date
),
pair_windows AS (
    SELECT player_lo, player_hi, match_date,
           coalesce(sum(n)       OVER w, 0) AS h2h_prior_matches,
           coalesce(sum(lo_wins) OVER w, 0) AS h2h_prior_lo_wins
    FROM pair_day
    WINDOW w AS (PARTITION BY player_lo, player_hi ORDER BY match_date
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
)
SELECT p.match_id, p.player_lo, p.player_hi,
       pw.h2h_prior_matches::int AS h2h_prior_matches,
       pw.h2h_prior_lo_wins::int AS h2h_prior_lo_wins
FROM pairs p
JOIN pair_windows pw USING (player_lo, player_hi, match_date);

ALTER TABLE h2h_features ADD PRIMARY KEY (match_id);
