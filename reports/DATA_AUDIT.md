# Data audit and identity rules

Source: [SahilMotyar/bwf-match-data](https://github.com/SahilMotyar/bwf-match-data), pinned at commit
`0a6899162bf4b9639b76dcdbc0dca4c5d4800664` (2026-07-14). Files used: `ms.csv`, `ws.csv`, `index.json`.
Checksums are in [`data/SHA256SUMS`](../data/SHA256SUMS). The machine-readable audit is
`results/ingest_audit.json`.

## What the source contains

| Item | Finding |
|---|---|
| Rows | MS 28,270 · WS 21,372 (matches the source README) |
| Date range | 2007-01-16 → 2026-07-05 |
| Columns | `date, discipline, tournament, tier, round, host_location, team1, team2, winner, score, team1_at_home, team2_at_home` |
| Match IDs | **None.** I build a deterministic `match_id` from the natural key `discipline · tournament edition · date · round · team1 · team2` |
| Player IDs | **None**, only normalized display names. 14 names carry a source `[player-id]` suffix to separate namesakes |
| Tournament IDs | None in the CSVs. Names are **reused across years** (e.g. "OUE Singapore Open" spans 2014–2017), so I split editions and link them to `index.json` |
| Winner labels | All `1` or `2` (0 invalid) |
| Missing values | `round` blank for 96 matches (Yonex Dutch Open 2014 and 2 others); `host_location` blank for 4.7%; all other columns complete |
| Walkovers | Excluded by the source |

### Are dates match dates or tournament dates?
They are **match dates**. Within an edition the rounds move forward one day at a time (for example, Dutch Open
2019: qualifying and R64 on Oct 8, R32 Oct 9, R16 Oct 10, QF Oct 11, SF Oct 12, Final Oct 13). A typical
edition has about 6 distinct dates. The source does **not** record the order of matches within a day, so the
prediction cutoff is the start of the match day (see the README).

## Cleaning decisions

| Issue | Count | Decision |
|---|---:|---|
| Exact duplicate rows (mostly Tokyo 2020 / Paris 2024 Olympic group matches published twice) | 112 | Dropped (keep first) |
| Same natural key with different content | 0 | (check in place) |
| Same player on both sides | 0 | (check in place) |
| Tournament name reused across years | 577 editions | New edition when a name's dates have a gap > 20 days; all 577 editions matched to an `index.json` id (`bwf-<id>`) |
| Round labels | 15 variants | Normalized to Qualification / R64 / R32 / R16 / QF / SF / Final / Group / Bronze / Unknown. **`QF` is a main-draw quarterfinal, not a qualifier**: only `Q` or `Q …` labels are qualifying (an early bug in this project, now covered by a test) |
| 2014 trial of 11-point × 5 games | 362 matches | Scoring format detected per tournament (any 4+ game match) and used when counting completed games |
| Retirements and partial score records | 904 | Kept, and the recorded winner stands (they advanced). Flagged `incomplete_score`. A game counts toward games won only if it was completed (target reached with a 2-point lead or the cap) |
| Score disagrees with winner label | 41 | All are incomplete scores (retirement while leading). The label is kept |

## Player identity rules
1. Separate identity pools for MS and WS. A player's ratings never cross disciplines.
2. Identity key = the name casefolded with whitespace collapsed (`"Chico  Aura DWI WARDOYO"` → `"chico aura dwi wardoyo"`).
   This merges 2 case-only variants (e.g. `Ankit MALIK` / `Ankit Malik`). The source already normalizes spellings
   across years, and I do no fuzzy matching beyond this.
3. A source `[player-id]` suffix stays part of the key, so namesakes stay separate. It is also stored as `source_bwf_id`.
4. `player_id` = `<discipline>-<md5(discipline|identity key)[:10]>`: stable across reruns. The original spelling
   is kept on every `match_participants.source_name`, and `players.display_name` is the most frequent spelling.

Known residual risk: two different players with an identical name and no source suffix would be merged, and
one player whose name the source spelled two materially different ways would be split. The source's own
normalization makes both rare, but they cannot be ruled out without official player IDs.

## Integrity checks (run on every load; any violation rolls back the transaction)
`sql/02_checks.sql`: duplicate natural keys, invalid winner side, participants without a match or player,
matches without a tournament, matches without exactly two distinct players, winner flag inconsistent
with `winner_side`, player/match discipline mismatch, row count change on the matches × participants join,
and matches outside their tournament's dates. Feature builds also assert that participant and match row
counts are unchanged.
