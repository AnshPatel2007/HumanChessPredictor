ChessPredictor v4: Progress and Checklist

Rules:
- Codex updates this file after every WP, gate or incident.
- History is append-only: never delete it, and add new entries to the logs.
- Keep "Current state" accurate. Timestamps are in CST (America/Chicago) with UTC in
brackets.

Current state (championship handoff and WP-15, 2026-12-03)

- v3: Game 8 preflight passed. The committed `v3-live-0A` freeze, release
  code, model and engine assets, runtime versions, score and freeze ledger
  verified. Windows reports a zero AC sleep timeout. The production watcher
  was idle at the review snapshot.
- Match: Game 8 was drawn. Sindarov leads 5–3. The verified source PGN and
  standings are recorded in `configs/v4/match_state.json`.
- Next game: G9, Fri Dec 4, 08:00 CST (14:00 UTC), round ID gBI5kKDi. The
  public Lichess schedule agrees with the FIDE date and start time.
- v4: The overnight campaign completed at 05:43 CST and G1 passed. S1 used
  20,000 unique training positions and 60,240 extracted positions across all
  splits. The full MLP led the S1 family comparison. Its three-seed mean was
  67.39% on POP-VAL and 67.54% on TGT-DEV-C. These are inspected results.
  G-B0 compute feasibility passed and engine-reference fidelity failed.
  E2 selected FP32 and E1 retained the reserve seal. The archived S1 search
  budget remains pinned to cheap for reproducibility. WP-15 starts with deep
  under the corrected pilot rule and compares deep, medium and cheap in
  matched cohorts. Resume at WP-15 off-hours admission, strict CUDA resume
  verification, then the independent feature-fidelity replay for the new
  budgets. All sealed split outcomes remain unused.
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
│ 03  │ Phase 0A v3 patch +        │ 01, 02     │ Done            │ v3-live-0A  │
│     │ acceptance                 │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│     │ Game-day runbook (per      │            │ ☐ G8 ☐ G9 ☐ G10 │ Runbook     │
│ 04  │ game)                      │ 03         │  ☐ G11 ☐ G12 ☐  │ ready       │
│     │                            │            │ G13 ☐ G14 ☐ TB  │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│     │ cp4 skeleton, common       │            │                 │             │
│ 05  │ utilities, schedule, pin   │ 01         │ Done            │ 23 tests    │
│     │ checker                    │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 06  │ E0 reproduction,           │ 05         │ Done            │ Cache exact │
│     │ V1-CACHED, V1-DET          │            │                 │ DET ×2      │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 07  │ E-ENC ablation             │ 06         │ Done            │ E-ENC report│
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 08  │ Data ingest, splits        │ 05         │ Done            │ 109,626     │
│     │ manifest, ledger           │            │                 │ unique games│
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 09  │ B0 benchmark, chosen       │ 05 (08     │ Done            │ G-B0 pass   │
│     │ configs                    │ optional)  │                 │ Fidelity low│
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│     │ Sampling & feature         │            │ ☑ S1 ☐ B2 ☐     │ 60,240      │
│ 10  │ extraction (S1, then       │ 08, 09     │ TEST-A ☐ TEST-B │             │
│     │ blocks)                    │            │  ☐ B3 ☐ B4 ☐ B5 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 11  │ E2 precision, E1           │ 08, 10     │ Done            │ FP32        │
│     │ memorisation               │            │                 │ Seal kept   │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 12  │ Tensor assembly,           │ 10         │ S1 done         │ Verified    │
│     │ repertoire                 │            │                 │ open splits │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 13  │ Models, training,          │ 12         │ S1 done         │ 51 models   │
│     │ evaluation code            │            │                 │ SET caveat  │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 14  │ S1 experiments → G1        │ 13, 06, 11 │ G1 done         │ G1 pass     │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│ 15  │ Scaling, HP search,        │ G1         │ ☐               │             │
│     │ E3/E5/E6b/E7               │            │                 │             │
├─────┼────────────────────────────┼────────────┼─────────────────┼─────────────┤
│     │ Prospective freeze/score;  │            │                 │             │
│ 16  │ v3 strict scoring;         │ 13 / 03    │ v3 ready        │ G8 freeze   │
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
│ G0 baseline integrity     │ Dec 2         │ Pass   │ Proceed  │ E0 report      │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G-B0 feasibility          │ Dec 3 07:15   │ Pass   │ Pilot    │ B0 report      │
├───────────────────────────┼───────────────┼────────┼──────────┼────────────────┤
│ G1 small-scale signal     │ Dec 4 07:15   │ Pass   │ WP-15    │ S1 report      │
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
- 2026-12-02 17:01 CST [23:01 UTC], WP-03 accepted. The pin checker verified
  23,907 baseline source, runtime and data files and found differences only in
  the two allowed legacy files. It skips 9,877 generated `.pyc` files whose
  original bytes remain in the backup. The original wrappers were independently
  rehashed in the rollback copy before recording the new pins.
  - `live_spectator_unified.py` SHA-256 changed from
    `2db2385248093ae7c495971b665ff73cec329938fd11bda32db864ed92e3dc44` to
    `aed63a168ee40d4c7e5fc30b884ec1a0c91bd276f551996abf796d5d2078323a`.
  - `chess_dashboard_v3.py` SHA-256 changed from
    `8c2ff480eb87aac342bced4294e2b9b433bc0dddea6282389a4d1c4a68addcb6` to
    `9a6ba611efdbc862d9d2ec428b24e6d8c3ea40271352af45a0c6375ea661a24c`.
  - `backups/v3_2026-12-02/post0A_hashes.json` SHA-256
    `3f0a9eae16f31f51fd562bb3e144958c5d72757eac9933f3cd813006b84d0f8f`.
    It also pins `cp4/common/winpower.py`, used by the wrapper.
  - Wrapper and dashboard self-tests passed. All 14 patch tests passed.
    Dashboard HTTP integration verified live-first run order, simulation
    selection by URL, and the `--journal` override.
  - The documented `--live ... --check-feed` invocation now delegates to the
    legacy read-only mode with `--live` removed. It returned 683 bytes, the
    FIDE-confirmed Gukesh/White and Sindarov/Black board, zero plies and `*`.
    Archiving the Game 8 placeholder separately confirmed `Round "8.1"`.
    `--round-id` is required for new rounds, avoiding the legacy Game 7 default.
  - The isolated Game 1 simulation verified 76 received, 1 skipped, 75 scored,
    opening gate at ply 10, 66 context forecasts and zero extension failures.
    Exact replay of the archived predictions reproduced all stored metrics.
    Fresh V1 had 54/75 top-1 again, with top-3 68/75 versus 70/75 and LL
    0.801387 versus 0.798239. V1 uses four Stockfish threads and a persistent
    hash, so exact acceptance applies to the archived predictions only. The
    fresh run checked behavior and sample accounting. DSC metrics were identical.
    The comparison is in
    `data/v4/runs/wp03_v3_smoke/20261202T225846_460894Z/comparison.json`
    (SHA-256 `15c01b5f46ec29e18f769c3f760105fcd84c0cf85b27b726a4963df75b58728a`).
  - A hidden background Game 8 smoke run outside the production journal tree
    obtained the first forecast and fsynced `fetch_ok` and `observation` events.
    Native `SetThreadExecutionState` verified `0x80000001` while active and
    `0x80000000` after controlled shutdown. `powercfg /requests` was attempted
    and requires administrator privileges on this host. Native API verification
    substituted for that listing. Logs and hashes are in
    `data/v4/runs/wp03_v3_smoke/20261202T230031_347509Z/run.json`.
- 2026-12-02 17:04 CST [23:04 UTC], WP-04 preparation complete. Added
  `docs/v4/V3_RUNBOOK.md` (SHA-256
  `98c18e9172f99bf1a59390b8e8949cd0756b9726366de71a4f9d47b82e68d36c`) using FIDE's schedule and the Lichess broadcast round
  list, which agree on the seven remaining classical dates and start times.
  Both PowerShell blocks parsed, and the read-only Game 8 preflight passed.
  Actual game-day operation and postgame scoring remain future events.
- 2026-12-02 17:08 CST [23:08 UTC], WP-05 completed. Added the `cp4.common`
  utility layer, reusing the backup/fetch logging and Windows sleep request from
  the safety work. Tested atomic writes, chain tamper and partial-tail detection,
  competing writers and the compute blackout. The full CP4 suite passed 23 tests.
  - `configs/v4/schedule.json` SHA-256
    `06c187035ca7ab6d2e3ebfcc7cbf655bbbdc6be36f6e25b79f6d9b0c72de3510`.
    Checked all round IDs and dates against Lichess and FIDE. The tiebreak
    start remains TBD. A verified classical final and its matching v3 final
    report close a day's blackout. Clinching cancels later scheduled days.
  - The current guard returned no blackout and the next stop deadline of
    Dec 3 at 07:15 Central. Direct invocation of the existing backup, fetch
    and pin-check entry points still works through the shared utilities.
- 2026-12-02 17:14 CST [23:14 UTC], WP-06 cached checks passed. On inspected
  RECENT, the preserved features reproduced Stockfish 2,978/5,334, DSC 3,277/5,334
  and V1 3,430/5,334. On WCC G1–6, the archived V1 forecasts yielded 279/446.
  Excluding forced and the three known Armageddon games gives V1 3,327/5,190
  on RECENT. The corrected format denominator remains subject to WP-08.
  - `data/v4/reports/E0_20261202T231405_412346Z.json` SHA-256
    `366f9d1e6f50b0f105fc6cead3f318b6beabde409c1f15b8b15553573683d5bd`.
    Exported three RECENT prediction tables and V1's archived WCC table.
  - WCC's backtest retained only V1 top-five probabilities and the played-move
    rank and probability. The exact DSC and Stockfish WCC results are still in
    the aggregate report. The per-game expanded cache has no WCC feature files.
    The sparse WCC table flags incomplete distributions. Fresh deterministic
    results will carry a separate identity.
  - The original frozen V1 training cache covers 141 games and 6,400 target
    positions in `v2_review`, as verified against its metadata and cache hash.
    The 308-game audit cohort is a later expanded history. WP-07 must refit
    ENC-0 on the original 141-game cache to reproduce the pinned coefficients.
  - The full CP4 suite passed 27 tests, including exact predictions on 20
    cached positions against the legacy scorer. G0 remains open for V1-DET.
- 2026-12-02 17:16 CST [23:16 UTC], WP-06 first V1-DET attempt stopped at ply
  zero. The installed DSC API rejects `use_history=True` for an empty move
  stack. The cited smoke test only ran at ply ≥16. The frozen V1 extractor
  passes `use_history=None`, which still uses the available full history in
  history mode. Adopted that value for V1-DET and for future v4 call sites.
  The failed run and its settings are retained. No completed checkpoints were
  written by that attempt.
- 2026-12-02 17:24 CST [23:24 UTC], WP-08 source and pilot checkpoint. Verified
  all 83 monthly archives (789,812,091 bytes) against Lichess's published
  SHA-256 listing. The November 2026 archive was downloaded into its new raw
  directory. Its SHA-256 is
  `b6803dbb689344ada45fd0562a4f921a0b344596918774a1dddc09503977812d`.
  `data/v4/manifests/sources.json` SHA-256 is
  `b9d52461a9ac853489429d927c0148e3786c2a82affd19844ecac5e5e9b48cbb`.
  Lichess's broadcast section confirms CC BY-SA 4.0. [Lichess database](https://database.lichess.org/#broadcasts)
  The November pilot read all 36,537 PGNs, retained 2,348 after filtering and
  counted 16 invalid eligible games. It took 14.0 s on one worker while the
  V1-DET run was active. No sealed metrics were computed.
- 2026-12-02 17:25 CST [23:25 UTC], WP-06 completed and G0 passed. Both
  independent V1-DET repeats matched on raw feature hashes, canonical hashes
  and Top-1 prediction hashes over all 5,780 positions. The successful run
  used four one-thread engine processes and took 8 min 16 s.
  - Non-forced RECENT V1-DET hit 3,456/5,320 versus 3,416/5,320 V1-CACHED.
    Paired difference +0.75 pp, 95% game-cluster CI [−0.10, +1.59].
  - Non-forced WCC G1–6 V1-DET hit 276/444 versus 277/444 V1-CACHED.
    Paired difference −0.23 pp, CI [−1.46, +1.57]. Both sets are inspected.
  - `data/v4/reports/E0_20261202T231636_444637Z.json` SHA-256
    `d85b0314f127bc3e5afa957dbfa3caea84409ca37e57270022c5a8e79b1f96e1`.
    It records repeat hashes and per-position prediction table hashes. The
    game checkpoint namespace is `1d6106e54e863148ee735229d77db16f7d2315bc5cd3393c5ad447b0f2e3355e`.
- 2026-12-02 17:27 CST [23:27 UTC], WP-07 completed. Refitting the original
  141-game cache reproduced ENC-0 coefficients within 3.66e−15 and all 3,430
  legacy RECENT hits. On non-forced RECENT, ENC-1 gained 0.41 pp (95% game
  CI [0.15, 0.67]) and reduced LL by 0.0095. ENC-2 gained 0.36 pp (CI
  [0.10, 0.60]) and reduced LL by 0.0087. These are inspected results.
  - On non-forced WCC Games 1–6 both alternatives hit 278/444 compared to
    276/444 for ENC-0. All three used the same V1-DET features because the
    original WCC feature matrix is absent. The original gap uses a 1,000-cp
    cap, so the variants apply the adjustment within that representation.
  - `data/v4/reports/E-ENC_20261202T232712_870950Z.json` SHA-256
    `a8217a419ce075bec4134fd006bf0773ef3086bae6fe0a889ef153584f5889dc`.
    The experiment produced no v3 deployment change.
- 2026-12-02 17:31 CST [23:31 UTC], WP-08 regression fixture found that
  python-chess calls `end_variation` even after a visitor skips that variation.
  The inherited method popped the only stack entry and failed on the next
  mainline move. The visitor now closes skipped variations without touching the
  mainline stack. Earlier monthly stages remain in their original recipe directory.
  Re-stage under the corrected recipe before committing any split.
- 2026-12-02 17:43 CST [23:43 UTC], WP-08 completed. Verified the frozen
  membership and all 17 game files. 109,626 unique game IDs are assigned once.
  Matched all 308 HIST games, all 107 RECENT games and all six earlier WCC
  games. The verified Game 7 makes seven WCC-RETRO games. The 35-test suite
  passed after correcting the variation visitor. No move comments are stored.
  - `configs/v4/splits_v1.sha256` anchors `data/v4/manifests/splits_v1.json`
    at `57a7764ec062b1453272af6fbcc594e758f6b4c50a8c7c868d435e8149833591`.
    Membership parquet SHA-256
    `8b4ed43b3af7ee667680c06f2645cca74c2b6891cee32f616d1e018db74dfce4`.
  - `data/v4/reports/data_audit_20261202T233507_616603Z.json` SHA-256
    `27862763166d28c5e54ca6b89de6ccb13b91a05b29453b6ba87b216780fa2d7f`.
    Post-window event shares were 21.0%, 21.5%, 29.2%, 28.3%, within the
    prescribed tolerance. Lichess supplied dates for 2,105 round records.
    Three event lookups fell back to the archived PGN chronology. TWIC was
    used only for existing date cross-check metadata. The 95 TWIC-only
    audited games are outside the dataset.
  - TGT-DEV-C now contains 103 games and 5,176 non-forced target positions.
    Three known Armageddon games are inspected TGT-DEV. A fourth RECENT game
    had an exact-copy target identity conflict in a mixed rapid/blitz event
    and was quarantined. A broadcast URL used as the PGN Site was treated as
    unknown venue unless separate online evidence existed.
  - TGT-TEST contains zero eligible games under the frozen rules. It remains
    sealed. It cannot support an independent target accuracy claim on this
    snapshot. POP-TEST-A and B remain sealed, and later target evidence will
    require a genuinely new set or frozen-before-game evaluation.
  - Ordinary sealed-split access exposes metadata only and logs the access.
    The confirmatory label path remains reserved for WP-18. The audit read
    file metadata and membership, with no sealed move outcomes.
  - S1 extraction has at most 7,220 POSTWIN-DEV positions under the ten-per-game
    classical cap. The measured inventory gives 14,520 TGT-TRAIN, 2,791 TGT-VAL,
    5,176 TGT-DEV-C and 540 WCC-RETRO non-forced positions. With 10,000 POP-VAL
    and 20,000 POP-TRAIN, the full planning workload is up to 60,247 positions.
- 2026-12-02 17:49 CST [23:49 UTC], WP-09 pilot passed. The workload sample
  contains 2,000 non-forced positions, including 400 POP-VAL. Sample SHA-256
  `051704d4ee14205f183b778788d3cc4de6ba0c6aaf090c879390e363f06021f0`.
  Smoke measurements exercised all benchmark stages. The 10-position engine
  pilot measured 0.84 positions/s at one worker and 1.46 at two. The
  initial FP32 policy pass measured 272.1 positions/s. These small runs
  verify the harness. Worker, engine and precision decisions await the full
  benchmark. The suite passed 39 tests.
  - Two pilot processes obtained the same Windows timestamp and one could
    not create its run directory. Run records now reserve the directory and
    append a unique suffix only if a collision occurs. The regression test
    forces identical timestamps, and the affected pilot was rerun successfully.
- 2026-12-02 17:53 CST [23:53 UTC], the v3 portion of WP-16 is ready. The
  Game 8 freeze was force-added despite `data/` being ignored and committed in
  `d7244d1a83dba155a9ae3e64660275d2bb1d5a6f`. It records the release sources,
  preprocessing and opening-history inputs, model weights, engine settings,
  runtime and the verified pre-game score. Its Git timestamp is before the
  07:30 Central deadline. The on-disk bytes match the committed blob and
  the freeze ledger verifies.
  - `data/v4/prospective/v3_freezes/round08.json` SHA-256
    `469b13be1276b5a2828540c846d2696f3e125acd16537a792c719c71ddc6651d`.
  - The v3 receipt scorer has strict timing and legal-move fixture coverage.
    It verified every archived Game 7 reveal against the final PGN and
    reported the session as legacy-unverified. The archive has seven
    forecasts scored, six active, and one active Top-1 hit. The correct
    `Qxf5` position had 34 legal moves. This corrects the handoff's forced
    recapture claim. Game 8 strict scoring awaits the actual game.
  - WP-16's v4 version freeze and prospective-offline scorer depend on the
    trained model and feature pipeline, and remain pending.
- 2026-12-02 17:57 CST [23:57 UTC], implemented and tested the independent
  review's calibration and seal corrections. At T = 0.5, bucket-first scaling
  flipped the winner of the fixture `[0.42, 0.406, 0.174]`. Expanding OTHER
  into its legal logits before scaling preserves the full ranking, restores
  exact DSC probabilities at T = 1 with zero residuals, and handles an empty
  OTHER bucket and forced moves. The WP-13 model will use this primitive.
  - Updated the approved specifications where they conflicted with the final
    review. The ledger's reservation fixture rejects a second attempt at the
    same TGT-TEST even when the model lineage changes. The failed joint claim
    leaves the untouched POP-TEST-B available. No real sealed split was
    consumed. Confirmatory label reading still awaits WP-18.
  - The full CP4 suite passed 46 tests. B0's first planned measurement has
    completed (one engine, 300 positions, 0.79 positions/s). Further workers,
    the sustained run and the benchmark grid remain in progress.
- 2026-12-02 18:00 CST [2026-12-03 00:00 UTC], B0 checkpoint. Full
  `scripts/v4_benchmark.py full --resume` campaign active as process 8684.
  One- and two-worker 300-position sections completed at 0.79 and 1.36
  positions/s. The active stdout is `data/v4/diagnostics/wp09_b0_full.out`.
  The guard's next stop deadline is Dec 3 at 07:15 Central. WP-10 awaits
  B0 feasibility. Re-running the Game 8 freeze command returned the same
  already committed blob without adding a new freeze record.

- 2026-12-02 22:35 CST [2026-12-03 04:35 UTC], WP-09 complete. The B0 reports
  finished at 19:19 CST. Their SHA-256 digests are in `configs/v4/b0_results.sha256`.
  G-B0 computational feasibility passed. The 14-worker sustained run measured
  4.90 positions/s over 30 minutes. The complete 60,247-position S1 upper
  bound, including validation and all target workloads, was estimated at
  1.54 hours of serial feature extraction for the cheap recipe. Estimated
  storage was 1.99 GB per 500,000 positions and the one-worker live p95 under
  simulated v3 load was 0.91 seconds. Neither B0 nor this review launched a
  production v3 or v4 spectator process.

  B0 fidelity failed. The cheap recipe returned median Spearman 0.9166 and
  mean absolute expected-score error 0.0213. Its exact best-move agreement was
  62.5% against the 1M-node-per-candidate reference on 200 positions, below
  the 85% threshold. The best agreement across all 120 recipes was 68.5%.
  This statistic compares the engine's two winners within each candidate set,
  breaking ties by centipawns and UCI. It gives no partial credit for near
  misses. The per-position grid retains aggregate errors and cannot identify
  how many disagreements came from near ties. Candidate coverage at the cheap
  setting was 99.6% on the B0 mixture. Full S1 coverage remains to be measured.

  | B0 recipe | Root nodes / MultiPV | Nodes/candidate | Median ρ | Best agreement | Mean absolute ES error | Jaccard within 25 cp | Projected S1 extraction |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Cheap | 50k / 1 | 30k | 0.9166 | 62.5% | 0.0213 | 0.7706 | 1.54 h |
  | Medium | 250k / 5 | 60k | 0.9329 | 67.0% | 0.0175 | 0.7808 | 3.52 h |
  | Deep | 500k / 5 | 200k | 0.9505 | 66.5% | 0.0122 | 0.8028 | 10.46 h |

  Medium and deep estimates use the measured B0 mean node counts and 14-worker
  throughput, plus DSC for all 60,247 positions. Real throughput may differ.
  The fidelity compromise for WP-10 is to carry the cheap B0 configuration as
  a control, and test it with engine-free, medium and deep arms before any full
  engine extraction. Each arm uses identical data, legal moves and a shared
  DSC-only candidate set. This isolates the search-budget comparison and keeps
  engine candidates out of the engine-free model. MultiPV is part of the recipe
  being compared. The selected engine recipe will also be tested with the
  architecture's candidate union at S1. The pilot protocol is committed in
  `configs/v4/pilot_engine_budget_v1.json`. A deep full extraction can span
  multiple eligible windows if the measured Top-1 benefit warrants it.
  `configs/v4/engine_budget.json` records the B0 control. The DSC precision is
  provisional pending the 10,000-position E2 test. No independent split was
  scored. The next checkpoint deadline is Dec 3 at 07:15 Central.

- 2026-12-02 23:02 CST [2026-12-03 05:02 UTC], WP-10 open sampling and E2
  verified. The committed index hash in `configs/v4/samples_v1.sha256`
  identifies 550,240 positions across the nested development blocks and
  target splits. The full S1 block counts total 60,240. POSTWIN-DEV has 7,213
  eligible positions because the ten-per-game cap must also honor the
  non-forced filter. The E1 post-window comparison uses these 7,213.
  The loader rejects sealed move access. The real access ledger still has
  only the manifest registration.

  The E2 report `E2_dsc_precision_20261203T044308_454217Z.json` compared
  7,500 POP-VAL and 2,500 TGT-VAL positions with batch 512. BF16 agreed on
  9,964 Top-1 moves and had 0.010818 mean top-12 absolute log-probability
  drift, crossing the 0.01 limit. FP16 agreed on 9,996 and drifted by
  0.001362. WP-11 specifies FP32 when BF16 fails, with FP16 retained as an
  exploratory measurement. The report hash is recorded in `configs/v4/dsc.json`.

  Pilot extraction completed the engine-free arm over 11,291 positions with
  zero failures, 99.825% training coverage and 99.667% comparison coverage.
  The cheap arm has begun. Parquet progress is committed every 100 engine
  positions and every full 1,000-position shard. One isolated UCI subprocess
  per worker owns its search state. Python coordinates the children using
  threads to avoid duplicating Python state on this Windows host. An entire
  position task has a time budget. Timeout closes the subprocess before one
  retry. Each search keeps its board history and starts with `ucinewgame`.

  WP-12 assembled the four engine-free pilot groups. The first attempt
  rejected the Lichess broadcast license after incorrectly checking for the
  CC0 license of Lichess standard games. The retry uses the existing approved
  broadcast license, CC BY-SA 4.0, and stores it and the Lichess attribution
  with the index. The index contains 2,726,241 dated opening positions from
  the training games and completed WCC rounds. WCC entries only contribute
  after their actual game date. Population and target development moves are
  excluded from the index so that the pilot cannot borrow their outcomes.
  Elite repertoire uses the 2650 rating threshold from sampling. Repertoire
  fixtures verify strict pre-date counts and the 30-day uncertainty rule.

  The raw UCI reports have a PV and a single expected-score estimate for
  the full candidate search. An evaluation swing across PV plies cannot be
  derived from this information. The tensors include the reply capture and
  check features. A measured reply-swing feature would require a separate
  search and is deferred for a later ablation. Clock features are computed
  only from clocks received before the candidate move. The ten new feature
  and population model fixtures passed, including full-legal calibration,
  zero-init DSC equivalence and exact CPU loss-curve reproduction on resume.

  The dashboard serves only on `127.0.0.1:8766`. It reads status files and
  polls host counters at most once per 15 seconds, with no trainer dependency.
  The local page and status route were exercised. A write request was rejected.

- 2026-12-02 23:12 CST [2026-12-03 05:12 UTC], WP-11 complete. E1 aligned
  10,000 POP-VAL, 10,000 2025-H2 and 7,213 POSTWIN-DEV classical positions by
  mover Elo and ply to the post-window population. Top-1 was 62.12%, 63.73%
  and 61.93%, respectively. The pooled in-window gap was +0.95 pp (95% event
  bootstrap CI −0.48 to +2.15 pp). This falls short of the pre-registered
  trigger. POSTWIN-RESERVE remains sealed and the normal training weights
  apply. `E1_dsc_window_20261203T050210_451848Z.json` hashes to
  `659102d49ea4143ec1a2397b49f846a294357f843da795b687e49bed5f1121a3`.

  WP-13 produced three engine-free population pilot models and wrote their
  fixed predictions for both development comparisons. The matched-budget
  report awaits the engine arms. The full CP4 suite passed 56 tests. Browser
  verification showed checkpointed position counts, epoch metrics and the
  next stop deadline with no console errors. S1's 60,240 DSC policies can
  be cached independently of the engine choice. The running extraction
  reuses E1, E2 and pilot shards only where their verified configuration
  and ordered position identities match.

- 2026-12-02 23:15 CST [2026-12-03 05:15 UTC], additional B0 fidelity
  review using the existing 200 reference rows. The cheap recipe matched the
  exact reference winner in 48 of 85 cases with mean absolute expected-score
  error at or below 0.01. Medium matched 62 of 96 and deep matched 80 of 112.
  Among the 43 opening positions, exact winner agreement was 27, 29 and 25
  for cheap, medium and deep. Over the other 157 it was 98, 105 and 108.
  Low numeric error and high rank correlation on this mixed workload do not
  guarantee a stable first choice. This is reference-engine agreement only.
  The controlled human move comparison remains the engine-budget decision.

  S1 now has all 60,240 verified FP32 policies, with exact cached shards
  reused where possible. TGT-DEV-C legacy alignment matched 5,176 of 5,176
  positions for both V1-CACHED (3,315 hits) and V1-DET (3,355 hits).
  WCC-RETRO matched 444 of 540 for each baseline (277 and 276 hits). Those
  baselines cover Games 1–6. Game 7 has no archived V1 policy, and the WCC
  subset is reported with its actual paired denominator. The cheap pilot arm
  has completed extraction and assembly, and the medium arm is checkpointing.
  A guarded continuation is waiting on the existing primary extraction and
  uses its saved shards before making any engine-budget decision.

- 2026-12-02 23:20 CST [2026-12-03 05:20 UTC], all three cheap pilot seeds
  completed training, with the comparison predictions available for the
  planned four-arm analysis. Audited all 11,291 engine-free and cheap
  tensor rows. Position IDs, full legal priors, candidate slots and human
  labels match exactly. Independently produced E1 and E2 FP32 checkpoints
  also match byte for byte on 7,000 shared POP-VAL positions. The complete
  WP-10 1,000-position engine determinism check remains scheduled against
  the eventual S1 budget. The latest CP4 suite passed 57 tests, including
  a worker timeout and retry fixture. Legacy pin verification passed for
  23,907 files against the original rollback plus the approved 0A hashes.

- 2026-12-02 23:24 CST [2026-12-03 05:24 UTC], two completed pilot arms
  provide an interim development comparison. On the same 3,000 POP-VAL
  comparison positions (69 event clusters), DSC scored 62.93%, the
  engine-free model averaged 63.38% and the cheap engine model averaged
  67.52%. The paired cheap gain over engine-free was +4.14 pp (95% CI
  +3.20 to +5.08). On 2,791 TGT-VAL positions (11 clusters) the scores were
  61.52%, 61.88% and 68.37%, with a paired gain of +6.50 pp (CI +5.30 to
  +8.45). Cheap's mean calibrated log loss declined from 1.0613 to 0.9406
  on the population slice. ECE was 2.40%, above the T1 limit of 2.00%.
  The cheap feature signal warrants the full comparison. Medium and deep
  results and any T4 calibration work determine the search-budget decision.

- 2026-12-02 23:32 CST [2026-12-03 05:32 UTC], the interim TGT-VAL cheap
  gain also holds using the approved 56-game bootstrap. The paired gain
  remains +6.50 pp with a 95% CI of +5.00 to +8.07 pp. It was +6.51 pp
  for Gukesh (1,510 positions) and +6.48 pp for Sindarov (1,281 positions).
  The pilot retains its preregistered event-cluster sensitivity estimate.
  S1 uses event clusters for population splits and game clusters for target
  and WCC splits. The S1 error report averages legal logits across seeds
  and fits a single positive ensemble temperature on POP-VAL.

  T4 tried three positive phase-specific temperatures, fitted on the
  1,500 tuning positions with shrinkage toward the pooled temperature.
  Every legal ranking stayed identical. Comparison ECE went from 2.40%
  to 2.57% and target ECE from 2.50% to 3.09%. Calibrated log loss also
  rose on both slices. The pooled calibrator stays in the pilot. The
  failed alternative is in `T4_pilot_cheap_primary_20261203T053101_132437Z.json`,
  SHA-256 `c93e1e0ceba015e65b5f22b3518cabd60f2c66e55112628fc7171355c93ed03c`.

- 2026-12-02 23:35 CST [2026-12-03 05:35 UTC], the complete CP4 suite
  passed 59 tests, including G1's transfer and calibration requirements.
  On 11,291 cheap-arm positions, finalized raw shards took 6.70 MB, the
  retained partial checkpoints took 9.59 MB, and tensor arrays took
  42.36 MB. That is about 5.2 kB per position before tensor metadata and
  shared DSC policies. The cheap-arm pilot measurements project about
  0.31 GB across the 60,240 S1 positions for those three components.

- 2026-12-02 23:53 CST [2026-12-03 05:53 UTC], medium extraction,
  assembly and all three training seeds finished. There were zero
  extraction failures on 11,291 positions. CPU feature extraction took
  36.54 minutes for medium, versus 24.48 minutes for cheap, over the
  same workload in the same invocation. At these observed pilot rates,
  S1's 60,240 positions would take about 3.25 hours of engine extraction
  at medium and 2.18 hours at cheap. The DSC work is already cached.

  Medium averaged 67.72% on the 3,000-position population development
  comparison and 68.57% on the 2,791-position target transfer split.
  The paired medium-minus-cheap differences were +0.20 pp (95% event
  CI −0.52 to +0.88) and +0.19 pp (95% game CI −0.60 to +0.98).
  Medium reduced calibrated log loss by 0.00487 and 0.00501, respectively.
  Its ECE was 2.26% and 2.47%. The Top-1 gains are within sampling
  uncertainty. The deep arm began at 23:48 CST and is running at about
  two positions per second on the initial training shard. The S1 budget
  decision remains pending until the planned deep comparison.

- 2026-12-03 00:22 CST [06:22 UTC], deep completed the 4,000-position
  training group with 99.825% candidate coverage and zero failures. The
  four 1,000-position shards took between 8.17 and 8.33 minutes each.
  Tuning, population comparison and target transfer extraction remain in
  progress. The largest completed unit can resume from its verified hash,
  and each unfinished shard retains its verified 100-position parts.

  FIDE confirms Game 7 was drawn and Sindarov leads 4.5–2.5. Game 8 is on
  Dec 3 at 08:00 CST. The compute guard reports its 07:15 CST stop deadline.
  [FIDE Game 7 report](https://www.fide.com/?aid=4501047&cat=0&option=com_fidetitles&per=12&view=appsdt)
  [FIDE Game 8](https://worldchampionship.fide.com/game8)

  The localhost dashboard server used a 14.1 MiB working set and about
  1.1 CPU-seconds over a 71-second sample with the page open during deep
  extraction. The server reports held metrics from the completed training
  arms while the deep feature worker continues publishing checkpoints.

- 2026-12-03 00:38 CST [06:38 UTC], deep finished the tuning group with
  zero failures and 99.667% candidate coverage. The training and tuning
  tensors were verified before fitting all three deep seeds. The fit-only
  run completed successfully without opening the comparison or transfer
  tensors. Selected model IDs are `mlp-full-s0-9ba6eb3ffd24fe`,
  `mlp-full-s1-d6a4e7c1140954` and `mlp-full-s2-2f0f8c0284f603`.
  The remaining deep policy comparisons will use these checkpoints.

  The budget-independent S1 DSC baselines were scored from verified
  FP32 policy shards. Top-1 was 6,211/10,000 on POP-VAL, 4,467/7,213
  on POSTWIN-DEV, 3,170/5,176 on TGT-DEV-C and 315/540 on WCC-RETRO.
  One temperature was fitted on POP-VAL. The raw probabilities and
  the calibrated distribution have the same legal-move order. Report
  `S1_dsc_baseline_20261203T063525_344441Z.json` has SHA-256
  `f0e911931edc614f996b67a788d622a574efd958c986f718455737f0170009db`.
  These measurements use open or inspected data.

- 2026-12-03 00:56 CST [06:56 UTC], the Game 8 guard was exercised with
  simulated local times using the current schedule and match state. A new
  140-second engine batch was admitted at 07:12 CST. The same batch was
  refused at 07:13, and heavy entry was refused at both 07:15 and 07:30.
  Telemetry now retries on a later update if Windows reports a sharing
  violation on the dashboard status file. Failed status writes cannot
  interrupt model or feature checkpoints. The CP4 suite passed 60 tests.

- 2026-12-03 01:02 CST [07:02 UTC], deep finished the population
  comparison feature group with zero failures and 99.667% candidate
  coverage. The three fixed deep checkpoints averaged 67.82% Top-1 and
  0.92991 calibrated log loss across 3,000 positions. Deep minus cheap
  was +0.30 pp (95% event CI −0.46 to +0.93) and deep minus medium was
  +0.10 pp (CI −0.53 to +0.66). Log loss improved over medium and cheap.
  The Top-1 contrasts leave material gains unresolved. The population
  checkpoint includes the three selected weight hashes, with results in
  `E3_pilot_primary_deep_population_checkpoint.json`, SHA-256
  `431e8b8d162179d834a72c9a4b63bd86ec495319de1f1853a2a3b4ab556d853a`.
  The deep target transfer group is still extracting. The final primary
  report and the budget selection will use the preregistered sequence.

- 2026-12-03 07:30 CST [13:30 UTC], one-time overnight review. The guarded
  campaign exited `ok` at 05:43:09 CST, before the 07:15 cutoff. The last
  displayed run, `settf-full-s2-1cb5b9d1155db5`, was SET seed 2 on the 10k
  learning-curve prefix. It stopped by six-epoch patience after completing
  epoch 17 at 05:42:55 CST. Epoch 11 was selected with 66.78% POP-VAL Top-1
  and 0.96301 calibrated LL, within 0.005 of the epoch-10 minimum of
  0.96163. Epoch 17 had 65.28% Top-1, 0.99460 calibrated LL and 0.81932
  training LL. Its 170,000/400,000 counter represents 17 passes over
  10,000 distinct positions against a 40-epoch cap.

  Pilot extraction covered the same positions per arm within each phase.
  The primary run used 4,000 training and 3,000 comparison positions. The
  extension used 8,000 nested training and 8,450 comparison positions.
  Each had 1,500 tuning and 2,791 target transfer positions. The engine-free
  stage after the shared DSC pass took about 3.1 s and 2.3 s respectively.
  Cheap, medium and deep took 24.5, 36.5 and 90.4 min in the primary run,
  then 16.6, 28.6 and 73.2 min in the extension with verified prefix reuse.
  The extended phase added 9,450 positions per arm. All engine arms had zero
  extraction failures. Both reports include shared candidate and legal-prior
  checks, hashes for the seed checkpoints and predictions, and paired CIs.

  | Extended pilot | POP-VAL Top-1 / Top-3 / Top-5 | POP-VAL LL | TGT-VAL Top-1 / Top-3 / Top-5 | TGT-VAL LL |
  | --- | --- | ---: | --- | ---: |
  | Engine-free | 62.93 / 88.73 / 95.59% | 1.0632 | 61.82 / 89.51 / 95.59% | 1.0537 |
  | Cheap | 67.02 / 91.17 / 96.72% | 0.9435 | 68.88 / 92.68 / 97.09% | 0.8748 |
  | Medium | 67.25 / 91.25 / 96.78% | 0.9419 | 68.94 / 93.07 / 97.22% | 0.8713 |
  | Deep | 67.23 / 91.41 / 96.84% | 0.9391 | 68.30 / 92.97 / 97.32% | 0.8734 |

  Cheap versus engine-free cleared the extended pilot's accuracy and
  calibration criteria, with +4.08 pp in population Top-1 and +7.06 pp on
  target transfer (game CI +5.71 to +8.49 pp). Medium and deep versus cheap
  missed the primary Top-1 criterion. Population contrasts were +0.23 pp
  (CI −0.37 to +0.87) and +0.21 pp (CI −0.38 to +0.78). Deep's target
  point estimate was −0.57 pp (game CI −1.39 to +0.22). Commit `ea6b8a4`
  archived cheap at root 50k nodes, MultiPV 1, 30k nodes per candidate and
  depth-6 shallow MultiPV 5, with 14 single-thread workers. The S1 candidate
  union uses DSC top-12, a 1% DSC inclusion threshold and a 24-candidate
  maximum.

  **Decision defect.** The extended T2 fallback applied a strict sign check
  to the target event-cluster CI. Deep versus cheap had a stored upper
  bound of `−1.606124373582428e−18`. Repeating only the stored bootstrap
  arithmetic with integer hit-count differences and the same 10,000 draws
  gives exactly 0.0. The artifact made the code veto deep. With exact zero,
  deep would qualify under the preset LL tie-break (−0.00447 LL, with Top-1
  inside its equivalence margin). Medium's −0.00163 LL improvement was
  below the 0.003 tie-break threshold. The target Top-1 point estimate
  still favors cheap over deep. Preserve the historical pilot decision
  and cheap S1 run, and correct and replay the budget decision before further
  extraction. The primary and extended report hashes are
  `990997e17c0e2b1abf57c154576210457b2daec5960a6abaf82461cb3f0f0023` and
  `6c16749cc570b89ce0871169a09d25e00757cb5417ca3ee4e93f1ddf53beaf2e`.

  WP-10 S1 passed the 1,000-position independent determinism check, hash
  `78908efb8cacadda5435ff1b8676fd343f57d2d3228e48baa721eca49e806ae3`,
  and extracted 60,240 positions with zero failures in 1 h 48 min. Coverage
  was 99.76% on POP-VAL and 99.79% on TGT-DEV-C. WP-12 assembled the verified
  S1 tensors and repertoire. WP-13 population fitting and evaluation and
  WP-14's measured S1 grid and G1 report completed. The narrower S1 error
  report includes category metrics, rank counts and the switch oracle.
  The remaining auxiliary oracles and full lever ranking remain open, as
  does the v4 prospective freeze in WP-16. PyTorch warned that CUDA SET
  attention backward can be nondeterministic. The exact-resume test used
  CPU, and the feature determinism claim concerns the extraction pipeline.

  All models used seeds 0, 1 and 2. S1 completed 51 fits and 949 epochs
  over nested prefixes of the 20,000 unique training positions. The 24 MLP
  pilot fits added 231 epochs on overlapping prefixes. S1 used LIN (62
  epochs), MLP (484) and SET (403). For the 20k full-feature families,
  completed epochs / selected epochs by seed were LIN `16,28,18 / 10,22,12`,
  MLP `16,16,18 / 10,10,12` and SET `16,14,14 / 10,8,8`. The S1 MLP winner
  seed IDs are `mlp-full-s0-738c7ca2fe69f0`, `mlp-full-s1-c157e3a0144843`
  and `mlp-full-s2-3e167ac8d43bda`. Their weight and result hashes are in the
  S1 report `S1_20261203T112800_026333Z.json`, SHA-256
  `8baf111bbbaa63d5950144bacc103735d13159c78807adceaaabf18eb8537d1a`.

  G1 passed against DSC on paired positions. POP-VAL MLP was 67.39% versus
  62.11%, +5.28 pp (95% event CI +4.66 to +6.00), with calibrated LL 0.9404
  versus 1.0829 and ECE 1.49%. TGT-DEV-C MLP was 67.54% versus 61.24%,
  +6.30 pp (95% game CI +4.81 to +7.80). On those same 5,176 positions it
  gained +3.50 pp over V1-CACHED (64.05%) and +2.72 pp over V1-DET (64.82%).
  POP-VAL gained +2.61 pp over V1-SHARED (64.78%) across the same 10,000.
  On the 444 WCC G1–6 positions shared with both V1 archives, MLP was 67.04%,
  DSC 59.91%, V1-CACHED 62.39% and V1-DET 62.16%. Across all 540 WCC G1–7
  positions, MLP was 66.23% and DSC 58.33%. These are inspected or retrospective
  results. The access ledger has only its manifest registration. G2 has no
  recorded decision. G3 through G7 have not run.

  Storage was 4.18 GB under `data/v4`, including 2.39 GB for models and
  checkpoints, 1.20 GB for tensors and 0.29 GB for features. The rollback
  backup uses 8.16 GB. C: had 168.81 GB free. At the observed S1 POP-TRAIN
  rate of 9.28 positions/s, the incremental cheap engine passes are about
  54 min to 50k, 1 h 30 min to 100k, 4 h 29 min to 250k and 7 h 29 min to
  500k. Add 2, 3, 8 and 14 min for DSC respectively. One three-seed MLP or
  SET fit adds an estimated 3–6, 5–11, 13–28 or 27–56 min at those total
  sizes, at the 40-epoch cap. These estimates reuse S1 evaluation caches.
  Another 10k POP-VAL positions adds roughly 19 min where required. Extra
  budget comparisons and hyperparameter runs are separate.

  **Resume point.** WP-15 starts with the saved-results budget replay and
  formal G2 admission. The 10k-to-20k last doubling was +0.16 pp for MLP
  and +0.52 pp for SET. The approved curve form projects about +0.05 pp and
  +0.57 pp respectively for 50k. SET clears the signal side of G2. Before
  spending the next block, verify the corrected engine choice and the
  available compute window. The next dataset is POP-TRAIN block 2, adding
  30,000 positions to the verified 20,000. No epoch or feature shard is
  partially in flight. Keep the reviewed artifacts and the recorded
  `0ed6c5798f100a29e60b97e5c1fdff75f94e9f9bf0fbec68b9a2d91356d3f96f`
  S1 configuration as the comparison reference. Heavy work awaits owner
  authorization and the end of the game-day blackout. Future execution uses
  checkpointed local sequencing that saves results and exits at a decision,
  failure, completion or cutoff. Verify launch once and return control.

  Game 8 V3 preflight matched all 18 frozen source files, nine assets and
  six runtime versions. The Git blob and chained freeze record match
  `d7244d1a83dba155a9ae3e64660275d2bb1d5a6f`, committed Dec 2 at 17:53 CST.
  The schedule digest, Game 7 PGN hash, 2.5–4.5 pre-game score and AC sleep
  timeout verified. The only Python job in the 07:26 snapshot was the
  localhost dashboard. No prediction engine was launched by this review.
  [FIDE Game 8](https://worldchampionship.fide.com/game8)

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
- 2026-12-03 Game 8 [16:13 UTC, 10:13 CST]. The frozen V3 release and
  schedule were verified before the 08:00 CST start, but no predictor
  process was launched. The owner started the session at 10:13 CST.
  Plies 1–50 had already been revealed. Keep them as historical coverage
  only and score subsequent forecasts by the strict public-receipt rule.
  The championship supervisor now owns the actual pre-game launch,
  process and forecast checks, safe restarts, postgame archive and
  scoring, and the V4 release after report publication.
- 2026-12-03. Added local championship supervision without changing the
  frozen V3 entry point or model. The 07:15 CST V4 cutoff preserves epoch
  and feature checkpoints. The turnaround receipt binds the official PGN
  and strict accuracy report before V4 resumes. The end-to-end local
  fixture exercises preflight, worker exit, launch before the start,
  dashboard routing, a crash and restart, cross-session reveal exclusion,
  final archiving and resumed compute admission.
  The existing WP-15 coordinator archived the Game 8 draw and then rejected
  its old source pin before the CUDA or extraction phase. The supervisor
  can replace that coordinator under the verified code without re-running
  or discarding prior work. A limited-user Windows logon task owns service
  startup and failure retries.

Verification debts (must be cleared or explicitly accepted)

- Confirm that the Lichess stream endpoint works unauthenticated (WP-19 only).
- Supply the HumanFish primary source (owner), or keep it marked unverified.

WP-15 scaling log

- 2026-12-03 07:43 CST [13:43 UTC]. Replayed E3 on the archived, paired
  per-position predictions. Averaging per-position hit deltas before summing
  introduced floating-point error at an exactly zero cluster-bootstrap
  endpoint. The corrected bootstrap sums integer hit differences over the
  three seeds by cluster and divides after resampling. The deep-versus-cheap
  target upper endpoint is exactly zero. A reliable Top-1 advantage was
  not established. The preregistered T2 tie-break selected deep, with
  population log loss lower by 0.00447 and Top-1 higher by 0.21 percentage
  points. Target Top-1 was lower by 0.57 points. The committed
  `configs/v4/engine_wp15.json` pins the report and the 500,000-node root,
  MultiPV 5, 200,000-node candidate recipe. S1 evidence stays reproducible.
- 2026-12-03. G1 passed overnight. The S1 Set Transformer gained 0.5167
  percentage points over the last matched doubling, exceeding the G2
  0.20-point requirement for admission to 50,000. The preregistered WP-15
  ladder uses 50,000, 100,000 and 200,000 distinct game-and-ply IDs. The last
  count is a prefix of the frozen 250,000-position block. The ladder uses the
  leading S1 MLP and the Set Transformer with the strongest measured growth.
  Calibrate and tune on POP-VAL, check transfer on TGT-VAL, and report
  TGT-DEV-C and POSTWIN-DEV as inspected evidence. Evaluate E3, E5, E6b, E7, and E-ERR at
  each block. Take the next block only if matched growth or the fitted
  projection clears G2 and local resources permit it. The exact stage report,
  selected seed checkpoints and calibration are anchored in Git.
- Resume at the background queue. The Game 8 blackout holds extraction and
  training until the final public result and the production V3 final report
  agree. The first off-hours worker checks the CUDA interrupted-resume
  fixture and verifies feature reproducibility on 1,000 shared positions
  per budget before its first full-budget cohort. It uses the E2 FP32 policy
  recipe. Verified feature shards, tensor packs, metrics and completed epochs
  are reusable after a cutoff. The storage guard reserves 40 GiB free on
  the system and workspace volumes.
- At the measured rates of 2.08, 5.15 and 9.282 positions/s for deep, medium
  and cheap, respectively, the first block requires roughly 17 hours of
  combined engine time before cache reuse. This includes the validation and
  target development packs and the repeated determinism fixture. It excludes
  extra format experiments and training. Use the measured progress across
  verified off-hours windows for scheduling.

Training console

- 2026-12-03. Added the localhost Training Control console at
  `http://127.0.0.1:8768/`. The existing extraction worker retains the
  approved source pin and runs to its normal checkpoint boundary. The
  next dispatched worker checks the same scientific input hashes and
  separately verifies the managed runtime's interrupted CUDA resume
  before applying saved settings. The console stores operator intent
  and profiles under `data/v4/training_control/`.
- CPU worker limits control Stockfish concurrency. GPU duty cycle paces
  CUDA batches. A custom position cap meters starts during feature
  extraction and training, with training averaged over each unchanged
  optimizer batch. Safe pause and stop keep completed feature rows and
  save optimizer state, shuffle position and RNG state within the epoch.
  The training cohort, batch size, weights, engine nodes, acceptance
  gates and game-day deadlines retain their existing recipes.
- The Training Control task starts the local console at Windows logon.
  The existing championship task owns automatic WP-15 dispatch and resume.
  Desktop and phone-width browser checks displayed real progress from the
  same running extraction worker. The GPU temperature sensor reported
  data. The CPU package sensor was unavailable in Windows. The CPU test
  suite passed 74 tests and left the two CUDA checks for off-hours workers.

Analysis Studio

- 2026-12-03. Added `http://127.0.0.1:8769/` for the interactive live
  and sandbox workspace. The supervised live journal and verified
  strict reports supply recorded forecasts and accuracy. Sandbox
  requests use the actual frozen V1 and DSC policy and the pinned
  Stockfish binary. Legal move history and request identity bind each
  result to its position. Variations and annotations are stored in
  the browser and PGN export retains alternative lines and comments.
- The Studio uses one Stockfish thread. It runs the human policy in a
  short-lived process and admits optional CUDA use only with verified
  availability outside the protected compute window. GPU resources
  release on process exit. The existing V3 watcher, championship
  dashboard and WP-15 console retain their ports and processes.
- Verified Game 8 replay displayed the recorded V1 forecast Bd5 at
  45.1%, Stockfish Bb5, the observed move Bg8, and the strict 6/21
  accuracy record. A separate real sandbox test returned V1 and
  Stockfish analysis after 1.d4 e5. Browser validation covered
  legal clicks and drags, alternate branches, redo, left and right
  annotations, overlay toggles, flips, PGN export, stale result
  removal, light theme, and phone width. Windows Task Scheduler
  starts the Studio at logon.

- 2026-12-03. Reproduced both evaluation bars clearing on a Game 8
  refresh with analysis temporarily absent for the same position. The
  Studio now retains verified results through incomplete snapshots and
  disconnects when the round, frozen release, player context, clocks,
  position and move history agree. A change in those inputs invalidates
  the relevant results. Sandbox Stockfish evaluations load independently
  of the human forecast. Both responses are checked against the board
  and its full move history before rendering.
- Reworked the workspace around the board and clearly separated the
  predicted, recommended and played moves. Added recorded clocks,
  named variations, a saved study picker, PGN arrow and square-mark
  round trips, and navigation between model–engine disagreements.
  Browser tests verified both bars stay mounted with no layout jump,
  delayed forecasts cannot replace the selected position, and native
  frozen V1 and Stockfish responses match the sandbox display. Tested
  board interaction, replay, notes, import/export, theme and keyboard
  navigation at widths from 320 to 1440 pixels. The CPU suite passed 83
  tests with two CUDA checks skipped. The browser state suite passed
  four tests. Desktop and phone screenshots are in
  `data/v4/diagnostics/studio_redesign/`.

- 2026-12-03. Added a clearly labeled 2,000-node Stockfish score and
  W/D/L estimate ahead of the configured Sandbox search. The same
  one-thread Stockfish instance serves both stages. It can evaluate a
  new board while DSC is running in its own process. Both bars retain
  their shape during the wait and ease toward the next verified value.
  Percentages and scores belong to the active position. Active Live
  view checks the local journal every second. In the browser sample,
  the first estimate arrived after 95 ms and the CPU human forecast
  after 4.53 seconds. Verified the transition, provenance, out-of-date
  value removal, and reduced-motion behavior.

- Removed the full-bar pending overlay so both colored fills remain
  visible through move changes. The bars hold their on-screen levels
  when a move arrives mid-transition and ease to the next verified
  values. Pending labels distinguish held fills from current numbers.
  A browser test held back real analysis across two legal moves and
  checked continuity of both bars and reduced-motion behavior.

### Game 9 readiness, December 3

- The verified round `gBI5kKDi` is scheduled for December 4 at 08:00
  CST. Sindarov has White and leads 5–3. The local supervisor plans
  preflight at 06:40, the V4 checkpoint cutoff at 07:15, launch at 07:25,
  and the blackout from 07:30. [FIDE schedule](https://worldchampionship.fide.com/games)
  · [Public round](https://lichess.org/broadcast/fide-world-chess-championship-2026/game-9/gBI5kKDi).
- Froze `v3-live-0A` for Game 9 in `9ff10a94fbb730ace90277b69485412f19e7adc8`.
  The verified pipeline hash is
  `bb33b042b90ae16b7438ad12115ac8acfa21fd47c8fc322e109b5369a222eb52`.
  The freeze is prospective and matches the last release across code,
  weights, preprocessing, engine, repertoire inputs, data, and runtime.
- Verified 23,099 distinct position IDs across the 20,000 S1 cheap and
  23,099 WP-15 deep extraction passes. The saved operator intent is paused.
  The 50,000-position admission exists, and the corresponding evaluated
  checkpoint and G2 decision remain pending. The independent target
  manifest has zero eligible games. Retain frozen V3 for Game 9.
- On 5,176 matched inspected development positions, S1 MLP averaged
  67.54% Top-1 across three seeds. Cached V1 scored 64.05%, deterministic
  V1 64.82%, DSC 61.24%, and Stockfish 55.74%. S1 was 64.98% for Gukesh and
  70.03% for Sindarov. Gukesh's calibration error was higher than DSC's.
  These results support continued development. A controlled individual
  versus shared model comparison remains open.
- Game 8 strict scoring reproduced 21 eligible forecasts, all endgame,
  with Top-1 counts of 6 for V1, 9 for DSC, and 7 for Stockfish. The Studio
  scorecard now exports the exact bound policies and displays matched
  rankings, loss and calibration, grouped by player or phase. The player
  panel reads the existing inspected reports and attributed historical
  classical sample. [Lichess broadcast archive](https://database.lichess.org/#broadcasts).
- The saved held-out Game 1 replay used the same V1 weights with an older
  wrapper. Its audit verified 76 legal plies, 75 pre-reveal predictions,
  and one unscored skip. For the current Studio, Playwright replayed all
  81 Game 8 plies from public prefixes, tested two genuine personalized
  Sandbox forecasts on successive boards, and exercised the scorecard,
  player data, board layers, 320-pixel layout, and feed recovery. Manual
  SAN entry forks a local unscored study from the last verified position.
  The CP4 suite passed 90 tests with two CUDA checks skipped.
- Shortlisted practical analysis controls from Chess.com and Lichess.
  Studio now has a distraction-free board, independently controlled
  secondary forecast arrows, animated moves, and a piece-style setting.
  [Chess.com analysis guide](https://support.chess.com/en/articles/8583825-how-do-i-use-the-analysis-board)
  · [Lichess accessibility guide](https://lichess.org/page/blind-mode-tutorial).

- 2026-12-03. Reworked the local spectator workspace around a central
  tournament board, player clocks, position evaluation and ranked human
  moves. The board uses locally served Cburnett pieces with the BSD notice
  embedded in the sprite. Outcome percentages and search depth come from
  the selected position. Existing board preferences and saved studies carry
  forward.
- Played-move comparisons now use the selected policy. At Game 8 ply 80
  the verified receipt ranks Bg8 second for V1 and first for DSC. At ply
  81 the journal contains another forecast and the public game ends in a
  draw. The final-position view identifies that forecast as unscored.
- Verification passed 14 Studio Python tests and 6 JavaScript regressions.
  Chromium checks covered recorded predictions, both policy ranks, the
  6/21 V1 scorecard, real inference on a new Sandbox branch, touch moves,
  layer toggles, theme and focus controls. Layouts were checked from 320
  through 1440 pixels. A first-load feed outage permitted PGN import and
  independent study. Verified production assets on loopback port 8769.

- 2026-12-03 14:01 CST. The active WP-15 worker had started before the
  controls shipped. It continued extraction after the operator's saved
  Safe Stop request at 13:42 CST. Verified the active deep-engine
  feature checkpoint against the frozen input manifest and stopped the
  identified legacy queue and worker. The verified classical prefix
  reached 22,100 positions. The handoff receipt is under
  `data/v4/training_control/`. The replacement queue honors the stored
  stop intent and leaves feature extraction idle until Start. The
  dashboard now shows Pausing or Stopping until the worker exits and
  retains the saved progress while idle.

- 2026-12-03 10:34 CST WP-15. The worker stopped on ValueError. See `data/v4/runs/v4_scale_population/20261203T163456_888597Z` for the error and retained resume state. <!-- wp15-7fbfa45141d3a7ac -->

- 2026-12-03 10:34 CST WP-15. The queue stopped on RuntimeError. See `data/v4/runs/v4_scale_population/20261203T140454_482955Z` for the error and retained resume state. <!-- wp15-78a907a1b22857e4 -->

- 2026-12-03 10:38 CST. Game 8 completed 1/2-1/2. 6/21 strict Top-1. See `data/v4/reports/v3_live_round08.json`. V4 admission released.

- 2026-12-04. The dashboard paused the original deep worker at 36,848
  saved positions. The requested exploratory extension uses the first
  36,700 verified deep positions and 13,300 medium positions from the
  same frozen classical prefix. The extra 148 deep rows remain saved.
  The exact split is recorded in `configs/v4/wp15_mixed_budget.json`.
  The queue resumes with medium feature reproducibility, then extracts
  the tail and medium features for the open evaluation sets. Compare both
  cohorts with the same MLP and Set Transformer settings, three seeds,
  and identical evaluation positions. Review the paired Top-1 and log-loss
  changes at 50,000. The separate report is inspected development evidence
  and the formal G2 decision remains pending. The independent sets stay sealed.

- 2026-12-04 02:35 CST WP-15. Completed the exploratory 36,700-deep plus 13,300-medium study. Result `exploratory_review` in `data/v4/wp15/mixed-bd88e25703e5/stage_050000/report.json`. The formal G2 decision is still pending. <!-- wp15-b3caaca9a2af67a4 -->

- 2026-12-04 12:05 CST. Game 9 completed 1/2-1/2. 28/63 strict Top-1. See `data/v4/reports/v3_live_round09.json`. V4 admission released.
