ChessPredictor v4: Progress and Checklist

Rules:
- Codex updates this file after every WP, gate or incident.
- History is append-only: never delete it, and add new entries to the logs.
- Keep "Current state" accurate. Timestamps are in CST (America/Chicago) with UTC in
brackets.

Current state (updated 2026-12-02 16:53 CST)

- v3: code intact and idle at the orientation check. The wrapper limits production
  predictions to rounds 1–7. Windows reports a zero AC sleep timeout.
- Match: Game 7 was drawn. Sindarov leads 4.5–2.5 before Game 8. The source PGN
  and the standings are verified and recorded in `configs/v4/match_state.json`.
- Next game: G8, Thu Dec 3, 08:00 CST (14:00 UTC), round ID K9grUNXr. Confirmed
  against the FIDE schedule and Lichess Game 8 board.
- v4: WP-00 through WP-02 complete. The original v3 source is tagged
  `v3-live-pre0A`. The rollback copy and its verification report are in
  `backups/v3_2026-12-02/`.
- Research verification:
  - Matilda's versions are reconciled (RESEARCH §3).
  - HumanFish has no URL (RESEARCH §8).
  - DSC links are verified from the installed package metadata.
- Owner action items:
  a. Keep the machine on AC for G8.
  b. Optional: get TWIC permission (only needed to use TWIC-only games).
  c. Optional: supply the HumanFish URL.
  d. Decide how tiebreak rounds are handled (by Dec 12).
  e. Optional: choose an external timestamp for model freeze hashes.

Work-package checklist

┌─────┬────────────────────────────┬────────────┬─────────────────┬─────────────┐
│ WP  │           Title            │ Depends on │     Status      │ Artifacts / │
│     │                            │            │                 │    notes    │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 00  │ Orientation & code map     │ —          │ Done            │ Code map    │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 01  │ Backups, manifest, git     │ 00         │ Done            │ 33,784 files│
│     │ baseline                   │            │                 │ verified    │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 02  │ Game 7 result,             │ 01         │ Done            │ 2.5–4.5     │
│     │ match_state.json           │            │                 │ before G8   │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 03  │ Phase 0A v3 patch +        │ 01, 02     │ ☐               │             │
│     │ acceptance                 │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│     │ Game-day runbook (per      │            │ ☐ G8 ☐ G9 ☐ G10 │             │
│ 04  │ game)                      │ 03         │  ☐ G11 ☐ G12 ☐  │             │
│     │                            │            │ G13 ☐ G14 ☐ TB  │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│     │ cp4 skeleton, common       │            │                 │             │
│ 05  │ utilities, schedule, pin   │ 01         │ ☐               │             │
│     │ checker                    │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 06  │ E0 reproduction,           │ 05         │ ☐               │             │
│     │ V1-CACHED, V1-DET          │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 07  │ E-ENC ablation             │ 06         │ ☐               │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 08  │ Data ingest, splits        │ 05         │ ☐               │             │
│     │ manifest, ledger           │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 09  │ B0 benchmark, chosen       │ 05 (08     │ ☐               │             │
│     │ configs                    │ optional)  │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│     │ Sampling & feature         │            │ ☐ S1 ☐ B2 ☐     │             │
│ 10  │ extraction (S1, then       │ 08, 09     │ TEST-A ☐ TEST-B │             │
│     │ blocks)                    │            │  ☐ B3 ☐ B4 ☐ B5 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 11  │ E2 precision, E1           │ 08, 10     │ ☐               │             │
│     │ memorisation               │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 12  │ Tensor assembly,           │ 10         │ ☐               │             │
│     │ repertoire                 │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 13  │ Models, training,          │ 12         │ ☐               │             │
│     │ evaluation code            │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 14  │ S1 experiments → G1        │ 13, 06, 11 │ ☐               │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 15  │ Scaling, HP search,        │ G1         │ ☐               │             │
│     │ E3/E5/E6b/E7               │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│     │ Prospective freeze/score;  │            │                 │             │
│ 16  │ v3 strict scoring;         │ 13 / 03    │ ☐               │             │
│     │ WCC-RETRO                  │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 17  │ Personalization &          │ 15         │ ☐               │             │
│     │ repertoire (E9/E10)        │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 18  │ Pre-registration,          │ 15/17      │ ☐               │             │
│     │ confirmatory tooling → G3  │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 19  │ Live v4 runner             │ G3         │ ☐               │             │
│     │ (conditional)              │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 20  │ Promotion / rollback       │ G4         │ ☐               │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 21  │ Post-match research        │ —          │ ☐               │             │
└─────┴────────────────────────────┴────────────┴─────────────────┴─────────────┘

Gates

┌───────────────────────────┬───────────────┬────────┬──────────┬────────────────┐
│           Gate            │  Target date  │ Status │ Decision │   Evidence     │
│                           │               │        │          │ (report path)  │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G0 baseline integrity     │ Dec 2         │ ☐      │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G-B0 feasibility          │ Dec 3 07:15   │ ☐      │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G1 small-scale signal     │ Dec 4 07:15   │ ☐      │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G2 scaling (per block)    │ rolling       │ ☐      │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G3 confirmatory A         │ Dec 5         │ ☐      │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G3b confirmatory B (new   │ Dec 9         │ ☐      │          │                │
│ lineage only)             │               │        │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G4 live promotion         │ Dec 5 / Dec 9 │ ☐      │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G5 personalization claim  │ Dec 9 /       │ ☐      │          │                │
│                           │ post-match    │        │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G6 prospective monitor    │ rolling       │ ☐      │          │                │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G7 post-match escalation  │ from Dec 13   │ ☐      │          │                │
└───────────────────────────┴───────────────┴────────┴──────────┴────────────────┘

Model versions

Version: V1 (legacy)
Stage: frozen v3
Frozen at (UTC): pre-match
Weights sha256: (pinned)
Feature cfg hash: SF19 50k MPV5 T4 H256
Train manifest: HIST
Labelled claims: RECENT 64.30% (inspected); WCC G1–6 62.56/64.13% (inspected)

Prospective log (one row per version per round; never pooled across versions)

┌───────┬─────────┬──────────────┬───────┬─────┬─────────────────────────┬───────┐
│ Round │ Version │      n       │ Top-1 │ LL  │  V3-LIVE strict top-1   │ Notes │
│       │         │ (non-forced) │       │     │    (same positions)     │       │
├───────┼─────────┼──────────────┼───────┼─────┼─────────────────────────┼───────┤
└───────┴─────────┴──────────────┴───────┴─────┴─────────────────────────┴───────┘

Results log (append-only)

- 2026-12-02 15:16 CST, Claude: final planning handoff written (six documents).
  - Environment verified.
  - Matilda arXiv 2606.25176 v1–v3 reconciled.
  - No implementation started.
- 2026-12-02 16:44 CST [22:44 UTC], WP-00 completed. Read all six handoff
  documents and inspected the referenced code and installed DSC batch API.
- 2026-12-02 16:50 CST [22:50 UTC], WP-01 completed. The backup copied and
  rehashed 33,784 files (8,151,690,295 source bytes), including 134 live/recovery
  artifacts. The backup includes root Python, all legacy data, the engines, DSC
  cache, and the project virtual environment. The preflight required
  9,180,904,448 bytes including allocation and staging overhead, plus a
  21,474,836,480-byte reserve. C: had 173,925,974,016 bytes free after the copy.
  - `backups/v3_2026-12-02/manifest.json` SHA-256
    `1e90d5fb70e7f053c24e0de1651c84bf8dda43276a1ea3e6fccc3d9698215ae9`.
  - `backups/v3_2026-12-02/verify.json` SHA-256
    `3a0e738f5357619928d9ea991a43f81c496955fdf7c0cb73ce09d8fd14002103`.
  - `data/v4/archive/journals_manifest_2026-12-02.json` SHA-256
    `456e94ce3c30ddbc18d3589628520015ed77c81b089ca356a31dcb89a5d2eb76`.
  - `v3-live-pre0A` resolves to `f9f5acae51ba869a72cfd3053f18c42c7424f2e7`.
    All 36 original root Python blobs match the backup byte for byte. Git also
    captured the two safety-tool files in the baseline commit. The manifest
    hashes are tracked in `configs/v4/legacy_baseline.json`.
  - Disk-reserve rejection, staged-copy reuse, and tamper detection passed
    on temporary fixtures. The full rehash found zero mismatches.
- 2026-12-02 16:53 CST [22:53 UTC], WP-02 completed. Lichess returned 200 for
  `OZYNuhhF` and one valid board `7.1` with Sindarov (White, 14205483), Gukesh
  (Black, 46616543), 96 plies and a draw. The six-game archive and FIDE schedule
  agree on the pre-G7 scores, Gukesh 2 and Sindarov 4. The pre-G8 scores sum to 7.
  - `data/v4/raw/wcc/round07_OZYNuhhF_20261202T225241_213713Z.pgn` SHA-256
    `88ba8bbaa1b6a57dde9a2831e58077a4efc54f243f7d6cc6cd0d9ce2b9cf55ff`.
  - `configs/v4/match_state.json` SHA-256
    `f93a9b194cfb5654a860d92b8a3ee81c51a3b268d04a88ddd67354a04b5e616a`.
  - Source checks: [Lichess Game 7](https://lichess.org/broadcast/fide-world-chess-championship-2026/game-7/OZYNuhhF),
    [FIDE schedule](https://worldchampionship.fide.com/schedule),
    [Lichess Game 8](https://lichess.org/broadcast/fide-world-chess-championship-2026/game-8/K9grUNXr).
  - Re-read the archived PGN and checked the sidecar digest. Wrong FIDE ID,
    wrong round and duplicate target board were rejected. Re-recording the draw
    was idempotent. Tested decisive-result color mapping and HTTP 429 backoff.

### WP-00 code map

- `live_spectator_unified.py` wraps the `live_spectator.py` runner, then restores
  its monkey patches. `live.fetch` retries connection errors, 429s and 5xx
  internally. `live.snapshot` validates the board and FIDE IDs before `Runner`
  processes moves. The actual `live.main` CLI makes `--live` and `--check-feed`
  mutually exclusive. WP-03 must support the documented read-only preflight
  command without starting prediction.
- `analyze_match_pressure.before_round` returns Gukesh half-points, Sindarov
  half-points and remaining games including the current one. `chess_dashboard_v3`
  gets run order from the server's `events.jsonl` glob and selects the first entry
  by default. `adaptive_predictor.Journal` appends and fsyncs each UTC-stamped row.
- The wrapper pins `data/models/clock_context_v2/weights.json` and
  `data/models/outcome_v1/weights.json`. Their metadata pins
  `train_clock_context_v2.py`, `train_clock_context.py` and
  `train_outcome_model.py`. `live_spectator.py` separately pins V1 weights,
  `adaptive_predictor.py`, V1 training code, Stockfish and DSC weights. Its
  `v1.ROOT` actually points to `data/prepared/v2_review`, so it pins that split's
  three JSONL inputs. The v3 identity recovery data is protected too.
- `test_stockfish.locate` resolves the executable and `analyze` returns ordered
  MultiPV lines. `test_human_model` supplies DSC inputs and a legal-move policy.
  `train_personalizer_v1` writes the historical and RECENT feature caches and
  fits game-weighted L-BFGS. `backtest_personalizer_v1` persists WCC top-five
  forecasts and played-move ranks/probabilities. Assess cache completeness in
  WP-06 before constructing full-policy tables.
- `collect_broadcast_archive` parses published checksums and verifies downloads.
  `collect_lichess.PLAYERS` confirms FIDE IDs 46616543 and 14205483.
  `prepare_dataset_v2` contains stricter ID and provisional format rules.
  `audit_games` fingerprints `start_fen + "|" + " ".join(moves)`.
- `recover_live_session.inspect` audits the v3 journal against snapshot hashes
  and event order. Its CLI writes into the legacy models directory, so reuse the
  read-only API. `train_clock_context_v2.WCC` specifies the 40-move boundary
  and the 30-second increment from move 41, matching FIDE's published rules.
- Installed `DSC.predict_batch` consumes ordered `PositionInput` objects and
  returns one prediction per input in that order. Keep full board stacks for
  history. Its WDL head takes logits in loss/draw/win order and returns a named
  `WDL(win, draw, loss)` object.

Decisions needing owner review

- (none yet)

Incidents

- 2026-12-02: the Game 7 live run lost plies 1–22, because the laptop slept and
caused an unjournaled 8 h 38 min polling gap. To be fixed by WP-03 (keep-awake + gap
journaling).

Verification debts (must be cleared or explicitly accepted)

- Confirm that the Lichess stream endpoint works unauthenticated (WP-19 only).
- Supply the HumanFish primary source (owner), or keep it marked unverified.
