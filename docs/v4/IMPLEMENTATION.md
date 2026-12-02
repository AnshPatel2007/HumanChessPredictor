ChessPredictor v4: Implementation Instructions for Codex

This document holds the execution steps. Specifications live in ARCHITECTURE.md
(algorithms, schemas) and EXPERIMENTS.md (protocols, gates). Record status in
PROGRESS.md.

0. Ground rules (read every session)

0.1 Session start.
1. Read MASTER_PLAN §1–§9 and PROGRESS.md.
2. Run Get-Date (the owner's timezone is America/Chicago).
3. Run Get-Process python* -ErrorAction SilentlyContinue and check whether a v3 live
run is active.
4. Check configs/v4/schedule.json (created in WP-05) for blackout status.
5. Continue with the first unchecked WP in PROGRESS.md whose dependencies are done.

0.2 Update PROGRESS.md after every WP, gate or incident. Record status, artifacts
(path + sha256), metrics, decisions and open issues. The results log is append-only.

0.3 Never edit these files. They are hash-pinned or legacy, and editing a pinned file
makes the v3 runner refuse to start.
- Pinned by live_spectator.py:120-125:
  - adaptive_predictor.py
  - train_personalizer_v1.py
  - test_stockfish.py
  - test_human_model.py
  - data/prepared/v3_identity_recovery/*.jsonl
  - the Stockfish binary under engines/
  - the DSC weights in the chessds_dsc cache
- Pinned by live_spectator_unified.py:24-29: the clock/outcome model weights and
their training scripts. Read those lines to get the exact list.
- Also treat as read-only:
  - every other existing root *.py, including live_spectator.py,
live_spectator_plus.py, analyze_match_pressure.py, recover_live_session.py;
  - data/prepared/**;
  - data/models/** (v3 writes its own runs there);
  - data/raw/**, except new download folders.
- The only existing files you may modify are live_spectator_unified.py and
chess_dashboard_v3.py, and only within WP-03.

0.4 Write locations.
- cp4/ (Python package)
- scripts/v4_*.py
- tests/cp4/
- configs/v4/*.json
- docs/v4/
- data/v4/**
- backups/**
- data/raw/broadcasts/2026-11/ (new raw download only)

0.5 Compute windows.
- A heavy job uses more than 2 CPU threads or more than 2 GB of GPU memory.
- Game days: Dec 3, 4, 6, 7, 8, 10, 11, 12, plus any tiebreak day.
- On game days, heavy jobs are forbidden from 07:30 CST until the game is over and v3
has written its final report.
- Every heavy script calls cp4.common.guard.require_heavy_window(). It refuses to run
inside the blackout unless --override-window "<reason>" is given, and that override
is logged.
- Long jobs must be resumable and must stop cleanly by 07:15 CST on game days (the
guard computes stop_deadline()).

0.6 Sealed data.
- Sealed splits: POP-TEST-A, POP-TEST-B, TGT-TEST, POSTWIN-RESERVE.
- Extracting features for them is allowed.
- Metrics may be computed only through scripts/v4_confirmatory.py, with a
pre-registration (WP-18).
- Never print, plot or summarise their labels or accuracies anywhere else.
- An accidental inspection is recorded in the ledger as a breach (§4).

0.7 Dependencies. Use installed packages only:
- torch 2.11.0+cu128
- numpy 2.5.5
- pandas 3.1.2
- pyarrow 26.0.1
- chess 1.11.2 (import chess)
- scipy 1.18.1
- scikit-learn 1.9.1
- zstandard 0.25.0
- requests 2.34.2
- pytest 9.2.0
- chessds-dsc 0.1.0

Not installed: psutil, lightgbm, matplotlib, PyYAML. Do not install them without the
owner's approval. Instead use:
- JSON configs;
- typeperf, nvidia-smi and ctypes for monitoring;
- markdown and CSV reports.

0.8 Windows specifics.
- Run Python as .\.venv\Scripts\python.exe.
- multiprocessing uses spawn, so guard entry points with if __name__ == "__main__":.
- Use pathlib and open files with encoding="utf-8".
- PowerShell 5.1 has no &&; use ; with if ($?) {…}.
- Start long jobs with Start-Process … -RedirectStandardOutput …
-RedirectStandardError ….

0.9 Reproducibility.
- Every script writes data/v4/runs/<script>/<UTCts>/run.json, containing:
  - argv and config;
  - git commit;
  - input/output sha256;
  - start/end times and exit status;
  - host info.
- Every script also writes a log.
- Seed with cp4.common.seed.set_all(seed).
- All writes are atomic: write a temp file in the same directory, flush, os.fsync,
then os.replace.

0.10 Use boundary.
- Public broadcast data only.
- HTTP User-Agent ChessPredictor-research/0.1. No personal data in any request.
- No redistribution. Nothing is sent to players or their teams.

0.11 Git.
- Commit after each WP with the message cp4: WP-xx <summary>.
- Tag milestones: v3-live-pre0A, v3-live-0A, v4.0.0-dev, v4.0.0-rc, …
- If no git identity is configured, set a repo-local one: git config user.name
"ChessPredictor local" and git config user.email "chesspredictor@localhost".

0.12 When a decision is not covered here, pick the most conservative option: protect
v3, do not touch sealed data, do not add dependencies. Then log it in PROGRESS.md
under "Decisions needing owner review".

1. Environment facts (verified 2026-12-02)

Host:
- Windows 11 Home 10.0.26300.
- AMD Ryzen 7 8845HS (8C/16T).
- RTX 4070 Laptop, 8 GB, driver 610.91.
- Python 3.12.10.
- Free disk ≈ 184 GB (re-check with Get-PSDrive C).

Top-level layout:
- .venv/
- engines/stockfish/… (Stockfish 19; the exact executable path is in
test_stockfish.py)
- data/, with these subfolders:
  - audit/
  - engine/ (dsc-150m_smoke.json)
  - models/ (all v3 model folders and runs)
  - prepared/{v1_review, v2_review, v3_event_recovery, v3_identity_recovery (PINNED),
v3_inventory}
  - raw/broadcasts/{2020-01_2025-11_archive, 2025-12_2026-10_archive, 2026_priority}
  - raw/lichess/03e83b60448d1e648f84186c08a2763bac628cdd (HF copy of the broadcast
DB)
  - raw/twic/1617-1673 (QUARANTINED: metadata cross-checks only)
- Root scripts, which include the v3 system and earlier phases: live_spectator*.py,
train_*.py, collect_*.py, prepare_dataset*.py, recover_*.py, audit_games.py,
backtest_personalizer_v1.py, analyze_*.py, chess_dashboard*.py,
adaptive_predictor.py, test_human_model.py, test_stockfish.py,
test_persistent_learning.py, repair_context_weights.py.

v3 runs:
- data/models/live_spectator_unified/live_20261202T063242_931610Z (the Game 7 run)
- …/simulation_20261202T050334_859385Z
- data/models/session_recovery_v1/audit_20261202T153426_035582Z

DSC:
- Package chessds_dsc 0.1.0, from https://github.com/ChessDS/chessds-dsc.
- Weights are fetched from https://huggingface.co/ChessDS/<repo>/resolve/v1/ and
sha256-verified (see .venv/Lib/site-packages/chessds_dsc/registry.py).
- Model id dsc-150m, history mode.
- The v3 call pattern is in test_human_model.py:58-70.

2. Directory layout to create (WP-05)

cp4/                      common/ data/ features/ models/ train/ eval/ legacy/ bench/
live/
scripts/                  v4_*.py entry points
tests/cp4/                unit tests (fast) + @pytest.mark.slow tests
configs/v4/               schedule.json, match_state.json, engine_budget.json,
dsc.json, features.json, splits.json, live.json
docs/v4/                  these six documents
data/v4/                  raw/wcc/, archive/, games/, manifests/, ledger/, prereg/,
bench/, features/, tensors/,
                          baselines/, models/, prospective/, replay/, live/,
live_v3_feed/, reports/, runs/, logs/
backups/v3_2026-12-02/    code/, models/, prepared/, manifest.json, verify.json

3. Work packages (execute in order; dependencies in brackets)

WP-00 Orientation [none] (15 min, light)

Read these files to confirm the audit's line references. If a reference has drifted,
follow the logic, not the line number.
- live_spectator_unified.py (whole file)
- live_spectator.py:30-160
- analyze_match_pressure.py:55-80
- chess_dashboard_v3.py:150-220
- adaptive_predictor.py:70-95
- test_stockfish.py
- test_human_model.py
- train_personalizer_v1.py
- backtest_personalizer_v1.py
- collect_broadcast_archive.py
- collect_lichess.py:1-60
- prepare_dataset_v2.py
- audit_games.py:80-95
- recover_live_session.py
- train_clock_context_v2.py

Write a short "code map" into PROGRESS.md.

WP-01 Safety baseline [WP-00] (30–60 min; do this BEFORE any edit)

Steps:
1. Write scripts/v4_backup.py (standard library only). It must:
   a. Copy every root *.py, the whole of data/models/ and the whole of data/prepared/
into backups/v3_2026-12-02/{code,models,prepared}/.
   b. Write manifest.json, a list of {path, size, sha256, mtime} covering:
      - the sources of those copies;
      - data/engine/**;
      - data/raw/broadcasts/2026_priority/**;
      - the Stockfish executable;
      - the DSC weight files (found via the chessds_dsc cache).
   c. Re-hash the copies and write verify.json.
   d. Check free space first and abort if it is under 20 GB.
2. Write data/v4/archive/journals_manifest_2026-12-02.json: sha256 of every file
under data/models/live_spectator*/ and data/models/session_recovery_v1/.
3. Set up git:
   a. Run git init.
   b. Write .gitignore with: data/, backups/, .venv/, engines/, __pycache__/, .idea/,
*.log, *.pyc.
   c. Commit all root code as "v3 baseline (pre-0A)".
   d. Tag v3-live-pre0A.

Acceptance:
- verify.json shows every hash equal.
- The tag exists.
- PROGRESS.md records the backup size and the manifest sha256.

On failure: do not proceed to WP-03.

WP-02 Game 7 result and the pre-Game-8 score [WP-01] (15 min, light)

1. Write scripts/v4_fetch_round.py --round N --round-id ID. It must:
   - GET https://lichess.org/api/broadcast/round/{ID}.pgn, with a 30 s timeout;
   - on HTTP 429, wait 60 s and retry at most 5 times;
   - save the response to data/v4/raw/wcc/round{NN}_{ID}_{UTCts}.pgn, plus a .sha256
file.
2. Find the Gukesh–Sindarov game by FIDE ID. Use the IDs in collect_lichess.py:19-42
(Gukesh 46616543, Sindarov 14205483); verify them against that file.
3. Check the Result header:
   - If it is *, the game is still running. Re-fetch every 10 min until it finishes.
   - If v3 is not running while the game is live, it can be started for round 7
without any code change (--round 7 is already allowed). Note this in PROGRESS.md.
4. Write configs/v4/match_state.json:
{"before_round": {"7": {"gukesh": 2.0, "sindarov": 4.0}, "8": {"gukesh": 0.0,
"sindarov": 0.0}},
 "results": {"7": {"white": "", "black": "", "result": ""}},
 "sources": {"7": {"pgn": "data/v4/raw/wcc/...", "sha256": ""}}}
   - Fill in the real values.
   - Map the result to players through White/Black.
   - Check: before_round[8].gukesh + before_round[8].sindarov == 7.

WP-03 Phase 0A: minimal v3 patch [WP-01, WP-02] (2–3 h)

Edit only live_spectator_unified.py and chess_dashboard_v3.py. Record their sha256
before and after.

a. Arguments and round range (live_spectator_unified.py, around lines 119-128 and
127):
1. Add a pre-parser that runs before anything else:
pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--score-gukesh", type=float)
pre.add_argument("--score-sindarov", type=float)
known, rest = pre.parse_known_args()
sys.argv = [sys.argv[0]] + rest
   The stripping is required because live_spectator.py:107 uses a strict parse_args()
and would reject unknown flags.
2. Relax the round check to 1 <= round <= 14. Rounds ≥ 15 (tiebreaks) are refused,
unless --allow-tiebreak is also stripped and passed. Tiebreaks are rapid, so v3
predictions there are out-of-scope and must be labelled that way. The owner decides
on Dec 12.
3. Validate scores for rounds above 7:
   - both scores are required;
   - each is a multiple of 0.5 and lies in [0, round−1];
   - g + s == round − 1;
   - otherwise exit with code 2 and a clear message.
4. When explicit scores are given, build the tuple directly instead of calling
match.before_round(holdout_rows(), …): half-point units (2g, 2s, 15 − round).
   - Check the element order and units against analyze_match_pressure.py:64-72 (draw
= 1 each, win = 2).
   - Test (mandatory): for round 7 with g = 2, s = 4, the explicit path returns
exactly what before_round(holdout_rows(), 7) returns.
   - analyze_match_pressure.py stays untouched.

b. Keep-awake (in the wrapper's existing monkey-patch section):
- At start: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
(ES_CONTINUOUS | ES_SYSTEM_REQUIRED), called from the main thread.
- Restore with SetThreadExecutionState(0x80000000) via atexit and the signal
handlers.

c. Feed journaling sidecar.
1. Wrap live.fetch (confirm its name and signature at live_spectator.py:33-63). The
wrapper calls the original and preserves its return value and exceptions exactly.
2. It appends records to data/v4/live_v3_feed/round{NN}_{UTCts}_feed_events.jsonl.
This is a separate file, never v3's own journal, so v3's recovery tools are
unaffected.
3. Record kinds:
   - fetch_ok: http_status, bytes, duration_s.
   - fetch_error: error, truncated to 500 characters.
   - gap: written when the wall time between fetch starts exceeds 3 × the poll
interval (45 s); carries gap_s.
   - observation: written only when the target game's ply count or FEN changes;
carries ply, last_san, fen_sha1, clk_white, clk_black (from %clk).
4. Every record also has seq, ts_utc (local receipt time, labelled receipt) and
mono_s.
5. Each write appends, flushes and fsyncs.
6. Every sidecar operation sits inside try/except and only prints a warning on
failure. v3 must never fail because of the sidecar.

d. Dashboard default (chess_dashboard_v3.py:~164, 195, 211):
- Default to the newest live_* run directory, judged by the timestamp in its name.
Fall back to simulation_* only if no live run exists.
- Keep any explicit CLI or URL override working.

Acceptance (record every output in PROGRESS.md):
1. scripts/v4_check_pins.py reports that only the two allowed files changed.
2. .\.venv\Scripts\python.exe live_spectator_unified.py --self-test passes.
3. .\.venv\Scripts\python.exe live_spectator_unified.py --live --round 8 --round-id
K9grUNXr --score-sindarov <s> --score-gukesh <g> --check-feed resolves the round.
Once the game exists, it also resolves both players by FIDE ID and the Round "8.1"
header (live_spectator.py:43). Before the game exists, record what it prints.
4. Recompute the exact Game 1 metrics from the archived predictions in
simulation_20261202T050334_859385Z. Re-run the simulation to verify accounting,
ordering and behavior. Record the observed fresh metrics separately because the live
Stockfish search is nondeterministic.
5. tests/cp4/test_v3_patch.py passes. It covers:
   - score-tuple equivalence for round 7;
   - rejection of invalid scores;
   - argv stripping;
   - the sidecar surviving injected exceptions;
   - gap detection with a fake clock.
6. Run a short background start, then powercfg /requests: python must be listed under
SYSTEM. Stop the run afterwards.
7. Commit and tag v3-live-0A. Write backups/v3_2026-12-02/post0A_hashes.json.

Rollback:
1. Copy both files back from backups/v3_2026-12-02/code/.
2. Verify their sha256 against the manifest.
3. Commit "revert 0A".

WP-04 Game-day runbook for v3 [WP-03] (every game day)

┌───────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┬─────────┐
│ Round │    8    │    9    │   10    │   11    │   12    │   13    │   14    │
├───────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┤
│ Date  │ Dec 3   │ Dec 4   │ Dec 6   │ Dec 7   │ Dec 8   │ Dec 10  │ Dec 11  │
├───────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┼─────────┤
│ Round │ K9grUNX │ gBI5kKD │ NhfhTSe │ bAU22Ap │ vRbnvNE │ S4C6oJ1 │ MDkKXuQ │
│  id   │ r       │ i       │ p       │ j       │ i       │ k       │ D       │
└───────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┘

Pre-game (finish by 07:30 CST; the game starts at 08:00 CST):
1. Owner: AC power connected, Windows set to never sleep on AC. Codex does not change
system power settings.
2. Stop heavy jobs. They should already have stopped at 07:15.
3. Take the score before this round from configs/v4/match_state.json.
4. Run the checks:
.\.venv\Scripts\python.exe scripts\v4_check_pins.py
.\.venv\Scripts\python.exe live_spectator_unified.py --self-test
.\.venv\Scripts\python.exe live_spectator_unified.py --live --round N --round-id ID
--score-sindarov S --score-gukesh G --check-feed
5. Start v3:
$ts=(Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
Start-Process -FilePath ".\.venv\Scripts\python.exe" -ArgumentList
@("live_spectator_unified.py","--live","--round","N","--round-id","ID","--score-sinda
rov","S","--score-gukesh","G") -RedirectStandardOutput
"data\v4\logs\v3_r$($N)_$ts.out" -RedirectStandardError
"data\v4\logs\v3_r$($N)_$ts.err" -WindowStyle Minimized
powercfg /requests
.\.venv\Scripts\python.exe chess_dashboard_v3.py
   Confirm the dashboard shows the new live_* run.
6. Freeze the v4 versions that will be evaluated prospectively, before 13:30 UTC
(WP-16).

During the game:
- Watch the sidecar: Get-Content <feed file> -Tail 5 -Wait.
- If the v3 process dies, restart the same command at once and log the incident with
its time.
- Do only light work.

Post-game:
1. Confirm v3's final report exists.
2. Run scripts/v4_fetch_round.py --round N --round-id ID.
3. Update match_state.json (both the result and before_round[N+1]).
4. Run scripts/v4_score_v3_live.py --round N.
5. Run scripts/v4_score_prospective.py --round N.
6. Update PROGRESS.md.

WP-05 cp4 skeleton and common utilities [WP-01] (2 h, light; allowed during games)

Create the following.

┌──────────────────────────┬──────────────────────────────────────────────────────┐
│           File           │                       Contents                       │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│ cp4/__init__.py          │ CP4_VERSION = "0.1.0"                                │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│ cp4/common/paths.py      │ Canonical paths                                      │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│ cp4/common/io.py         │ atomic_write_bytes/text/json/parquet,                │
│                          │ append_jsonl_fsync, read_jsonl                       │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│                          │ sha256_file, sha256_bytes, canonical_json (sorted    │
│ cp4/common/hashing.py    │ keys, separators (",", ":"), floats via repr after   │
│                          │ rounding to 6 dp where specified), sha256_obj        │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│                          │ HashChainedJournal(path): append(rec) adds seq,      │
│ cp4/common/journal.py    │ prev_sha256 and sha256 = sha256(canonical_json(rec   │
│                          │ without sha256)). verify(path) returns (ok,          │
│                          │ first_bad_seq)                                       │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│                          │ require_heavy_window(now=None),                      │
│ cp4/common/guard.py      │ stop_deadline(now=None), is_game_day(); reads        │
│                          │ configs/v4/schedule.json                             │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│ cp4/common/runrec.py     │ RunRecord context manager (run.json + log file)      │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│                          │ set_all(seed, deterministic=True):                   │
│ cp4/common/seed.py       │ python/numpy/torch seeds,                            │
│                          │ torch.use_deterministic_algorithms(True,             │
│                          │ warn_only=True), CUBLAS_WORKSPACE_CONFIG=:4096:8     │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│ cp4/common/winpower.py   │ keep_awake() context manager                         │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│                          │ timezone; game days with round, round_id, start      │
│ configs/v4/schedule.json │ "08:00"; rest days; blackout_start "07:30";          │
│                          │ stop_jobs_by "07:15"                                 │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│                          │ Compares current sha256 with the backup manifest     │
│ scripts/v4_check_pins.py │ plus post0A_hashes.json. Non-zero exit if anything   │
│                          │ else changed                                         │
├──────────────────────────┼──────────────────────────────────────────────────────┤
│ tests/cp4/test_common.py │ Atomic write, hash-chain tamper detection, canonical │
│                          │  JSON stability, guard logic with fixed datetimes    │
└──────────────────────────┴──────────────────────────────────────────────────────┘

Acceptance: .\.venv\Scripts\python.exe -m pytest tests/cp4 -q passes.

WP-06 Baselines: E0, V1-CACHED, V1-DET [WP-05] (2–4 h)

Files:
- cp4/legacy/v1_cache.py: locates and loads the cached RECENT and WCC features and
predictions. Search data/models/personalizer_v1/backtest/,
data/models/personalizer_expanded_v1/game_features/ and the inputs of
backtest_personalizer_v1.py.
- cp4/legacy/v1_model.py: V1 scoring from the pinned weights. Import from
train_personalizer_v1 only if importing has no side effects; otherwise re-implement
it.
- cp4/legacy/v1_det.py: deterministic V1 features. SF19 at 50k nodes, MultiPV 5,
Threads 1, Hash 256, ucinewgame before every position. DSC in fp32, called exactly as
test_human_model.py:58-70.
- scripts/v4_reproduce_v3.py
- tests/cp4/test_v1_repro.py: 20 cached positions must give identical predictions.

Steps:
1. Compute hits on RECENT (denominator 5,334): SF = 2,978, DSC = 3,277, V1 = 3,430,
exactly. Also report the corrected denominators (EXPERIMENTS §2.1).
2. Get V1 on WCC G1–6 from the backtest file: 279/446.
3. Store per-position prediction tables (schema in ARCHITECTURE §5.6):
data/v4/baselines/{sf50k_cached,dsc_fp32,v1_cached}_{recent,wcc16}.parquet.
4. Run V1-DET twice on RECENT and on WCC G1–6. The canonical-hash outputs must be
identical.
5. Report V1-DET hits and the paired Δ against V1-CACHED.
6. Write data/v4/reports/E0_<ts>.md.

Gate G0: see EXPERIMENTS §6.

WP-07 E-ENC: unlisted-move encoding ablation [WP-06] (1–2 h, CPU-light)

Files: cp4/legacy/v1_ablation.py, scripts/v4_exp_enc.py.

Variants:

┌─────────┬──────────────────────────────────────────────────────────────┐
│ Variant │                 Encoding of an unlisted move                 │
├─────────┼──────────────────────────────────────────────────────────────┤
│ ENC-0   │ Original: rank 0, gap 0                                      │
├─────────┼──────────────────────────────────────────────────────────────┤
│ ENC-1   │ Flag = 1, rank = 6, gap = gap of the 5th listed move + 50 cp │
├─────────┼──────────────────────────────────────────────────────────────┤
│ ENC-2   │ Flag = 1, rank = 6, gap = gap of the 5th listed move         │
└─────────┴──────────────────────────────────────────────────────────────┘

Steps:
1. Refit each variant with V1's exact procedure (same HIST training data, weighting,
L-BFGS, L2 = 0.03).
2. Sanity check: the ENC-0 refit must reproduce the pinned V1 weights (max |Δ| ≤
1e-6) and 3,430 hits. If it does not, stop and document the discrepancy.
3. Evaluate on RECENT: Δ top-1 and Δ LL against ENC-0, with a paired game-cluster
bootstrap (10,000 resamples).
4. Evaluate on WCC G1–6 (report only).

Output: data/v4/reports/E-ENC_<ts>.md. The result is informational. It never changes
v3.

WP-08 Data ingest and splits (Phase 1) [WP-05] (6–10 h of coding; 1–2 h CPU)

Files:
- cp4/data/{sources,pgn_stream,ingest,identity,timecontrol,dates,dedup,splits,ledger,
players}.py
- scripts/v4_build_dataset.py
- tests/cp4/test_data_*.py

Schemas and rules are in ARCHITECTURE §3 and EXPERIMENTS §3.

Steps:
1. Inventory and checksums.
   - List every monthly file in both archive folders.
   - Verify sha256 against Lichess's published sums, reusing the logic in
collect_broadcast_archive.py:14-52, which also gives the URL and naming pattern.
   - Write data/v4/manifests/sources.json.
2. Download the 2026-11 dump into data/raw/broadcasts/2026-11/ and verify it. Never
overwrite existing raw files.
3. Stream and filter.
   - Read with a zstandard stream reader and split games at \n\n[Event ".
   - Parse headers with a regex.
   - Keep a game only if all of these hold:
     - it is a standard game (no FEN or SetUp, and Variant missing or Standard);
     - and either both Elo ≥ 2400, or it is a target-player game (identified by FIDE
ID or a name variant).
   - Parse the movetext of kept games with python-chess.
   - Keep %clk only and drop every other comment. Assert that the stored data
contains no [%eval.
   - Log illegal-move games and skip them.
4. Tag source, license, identity, format, venue, dates, event_key/event_month, dedup
key, in_dsc_window and target flags (ARCHITECTURE §3.1).
5. Deduplicate:
   - exact key;
   - prefix containment;
   - near-duplicate list written to data/v4/reports/near_duplicates.csv. Keep the
longer game, or the one with more clocks, and log every decision.
6. Reconcile with legacy data.
   - Map the HIST, RECENT and WCC games in data/prepared/ (read-only) to the new
game_ids through the dedup key.
   - Reconcile the counts with MASTER_PLAN §3.2 and document every delta.
   - Tag the provenance of every legacy game. Flag any game whose only source is
TWIC.
7. Splits. Build them per EXPERIMENTS §3, then:
   - write data/v4/manifests/splits_v1.json (rules, salt, counts) and
splits_v1.parquet (game_id → split);
   - copy the sha256 to configs/v4/splits_v1.sha256 and commit it;
   - record it in PROGRESS.md.
   - The manifest is frozen. Any later change creates splits_v2 and needs a written
justification; sealed partitions never change.
8. Ledger. Implement cp4/data/ledger.py and load_split() (ARCHITECTURE §3.7).
9. Data audit report. Write data/v4/reports/data_audit_<ts>.md with counts by split,
format, month and source, plus the quarantine and buffer counts.

Acceptance:
- 0 duplicate game_ids across splits.
- 0 [%eval in stored data.
- Every game has all required tags.
- Event-level POSTWIN partition shares are within ±5 pp of 20/20/30/30.
- Unit tests cover: eval stripping, clock parsing, format inference, prefix dedup,
identity rules, deterministic split hashing, event-month assignment, guard band.

Compute: 1–4 worker processes overnight. In a game-day blackout, run with --workers
1.

WP-09 B0 compute benchmark [WP-05; ideally WP-08 for population positions] (2–3 h
heavy; overnight Dec 2→3)

Files:
- cp4/bench/{sample,monitor,sf_bench,dsc_bench,latency,workload}.py
- scripts/v4_benchmark.py (subcommands below)

The engine recipe and the decision rules are in EXPERIMENTS §7 (B0) and ARCHITECTURE
§5.

Subcommands:
1. make-sample --n 2000 --seed 20261202: 40% HIST, 30% RECENT, 10% WCC G1–6, 20%
POP-VAL (or HIST if WP-08 is not finished). Non-forced positions only, stratified by
ply bucket. Writes data/v4/bench/B0_sample.parquet.
2. sf-scaling --workers 1,2,4,6,8,10,12,14,16 --positions 300 (600 for W ≥ 8).
Reports aggregate nodes/s, positions/s, per-worker nps, CPU "% Processor Performance"
and frequency (typeperf "\Processor Information(_Total)\% Processor Performance"
"\Processor Information(_Total)\Processor Frequency" -si 5) and Stockfish RSS
(Get-Process stockfish*).
3. sf-sustained --workers W* --minutes 30. Reports throughput per 5-minute window,
and throttle = 1 − (last window / first window).
4. sf-budget --positions 500. Runs the grid in EXPERIMENTS B0.3 against a reference
of 1M nodes per candidate on 200 positions. Reports cost and fidelity.
5. dsc --batch 32,64,128,256,512 --precision fp32,bf16,fp16 --positions 2000.
Reports:
   - end-to-end and GPU-only positions/s;
   - CPU preprocessing time;
   - peak VRAM (torch.cuda.max_memory_allocated and nvidia-smi);
   - agreement with fp32.
6. storage --positions 1000. Reports bytes per position, raw and tensor.
7. live-latency --positions 200 --workers 1,2,4,6 --with-v3-load. The simulated v3
load is one Stockfish (Threads 4, Hash 256) doing 50k MPV5 every 15 s, plus a 1M-node
all-moves pass. Reports p50/p95/p99 end to end.
8. report. Writes:
   - data/v4/reports/B0_benchmark_<ts>.md/json;
   - configs/v4/engine_budget.json and configs/v4/dsc.json (the chosen values);
   - a workload table T(N) for N ∈ {20k, 50k, 100k, 250k, 500k} plus the evaluation
sets, using the formulas in EXPERIMENTS B0.

Acceptance: every section is present; the configs are written and hashed; the G-B0
decision is recorded.

WP-10 Sampling and feature extraction [WP-08, WP-09] (6–8 h coding; compute per B0)

Files:
- cp4/features/positions.py: game replay → position records; clocks and think times
(ARCHITECTURE §4).
- cp4/features/sampling.py: nested blocks (ARCHITECTURE §3.6). Writes
data/v4/manifests/samples_v1.parquet, which is frozen and hashed.
- cp4/features/dsc_batch.py: batched DSC through chessds_dsc (confirm the
predict_batch API in .venv/Lib/site-packages/chessds_dsc/predictor.py). A missing Elo
raises an error; there is no fallback.
- cp4/features/engine.py: worker pool. One Stockfish per spawn process; Threads 1;
per-task timeout 120 s. On timeout, kill and restart the worker and retry once. If it
fails again, mark the position failed.
- cp4/features/candidates.py: candidate set (ARCHITECTURE §5.3).
- cp4/features/extract.py: shard orchestrator. For each 1,000-position shard:
  a. DSC on GPU;
  b. shallow and root engine searches;
  c. candidate union;
  d. per-candidate searches;
  e. write the raw shard parquet and a .done file holding the sha256.

  --resume skips shards whose .done hash verifies and stops at the guard deadline.
- scripts/v4_extract_features.py --split SPLIT --block B [--workers W] [--resume]
[--determinism-check --n 1000]

Extraction order:
1. S1:
   - POP-TRAIN block 1 (20k classical);
   - POP-VAL block 1 (10k);
   - POSTWIN-DEV block 1 (10k);
   - all target classical positions (HIST/TGT-TRAIN/TGT-VAL ≈ 14.3k, RECENT 5.3k);
   - WCC G1–7.
2. POP-TRAIN block 2.
3. POP-TEST-A block 1 (20k) and POP-TEST-B block 1 (20k). Extraction only; no
inspection.
4. Further blocks only if G2 allows.

Acceptance:
- The determinism check gives identical canonical hashes. Excluded from the hash:
time, nps, hashfull, tbhits and timestamps.
- The played move is in C for ≥ 99% of positions on POP-VAL and TGT-DEV.
- The failure rate is below 0.1%.
- Throughput is logged per shard.

WP-11 E2 (DSC precision) and E1 (DSC memorisation) [WP-08, WP-10's dsc_batch] (≤ 1 h
GPU)

- E2: run DSC on 10k positions (POP-VAL and TGT) in fp32, bf16 and fp16.
  - bf16 is allowed if top-1 agreement ≥ 99.5% and the mean |Δ log p| over the DSC
top-12 ≤ 0.01.
  - Otherwise use fp32.
  - Write the result into configs/v4/dsc.json.
- E1: follow the protocol in EXPERIMENTS §7 (DSC only, cheap). It compares in-window
POP-VAL, an in-window 2025-H2 sample and post-window POSTWIN-DEV, with Elo and ply
reweighting. The pre-registered action is in EXPERIMENTS E1.

WP-12 Tensor assembly and repertoire memory [WP-10] (4–6 h coding; minutes of
compute)

Files:
- cp4/features/{schema,featurize,context,repertoire,assemble}.py
- scripts/v4_assemble.py --cfg <feature_cfg_hash> --split SPLIT

Outputs:
- memmaps in data/v4/tensors/<cfg_hash>/<split>/ (ARCHITECTURE §6.1);
- feature_schema.json;
- norm_stats.json, computed on POP-TRAIN only.

Tests:
- Repertoire counts use only strictly-earlier games (synthetic fixture).
- No feature reads plies after the move.
- Forced positions are flagged.
- The target index is correct.
- other_logmass = log(1 − Σ_C p_DSC), guarding for O = ∅.

WP-13 Models, training, evaluation [WP-12] (8–10 h coding)

Files:
- cp4/models/{base,linear,mlp,settf,personal,calibrate,ensemble}.py
- cp4/train/{data,loop,select}.py
- cp4/eval/{metrics,bootstrap,categories,compare,report}.py
- scripts/v4_train.py --family {linear,mlp,settf} --train SPLIT[:blocks] --val
POP-VAL --seed S --config JSON
- scripts/v4_evaluate.py --model ID --split SPLIT [--baseline
dsc|v1_cached|v1_det|ID]

Mandatory tests:
- A zero-initialised model reproduces DSC: max |ΔP| < 1e-6 over all legal moves.
- Probabilities over legal moves sum to 1 ± 1e-6.
- Temperature fitting never changes the argmax.
- Metric fixtures, computed by hand.
- Bootstrap fixture: a synthetic paired dataset with a known effect has CI coverage
within tolerance.
- Checkpoint and resume reproduce the same loss curve, with the same seed.

WP-14 S1 experiments and gate G1 [WP-13, WP-06, WP-11] (one evening + night)

Run EXPERIMENTS §8 "First batch", items FB-7 to FB-10:
1. Baselines on all S1 evaluation sets: DSC, V1-CACHED, V1-DET and V1-SHARED (on
POP-VAL).
2. The three families × 3 seeds, with default hyper-parameters.
3. E6a engine variants.
4. Learning-curve subsets.

Write data/v4/reports/S1_<ts>.md and record G1 in PROGRESS.md.

Before the start of Game 9 (13:30 UTC Dec 4): freeze the best model as v4.0.0-dev
(WP-16) so it is scored prospectively.

WP-15 Scaling and model development [G1 pass] (Dec 4–5, Dec 6–8 off-hours)

1. Extract blocks according to G2.
2. Run the hyper-parameter search: at most 30 random configurations per family, only
for the best 2 families, at S2 or above.
3. Run E3, E5, E6b and E7, and E-ERR after each block.
4. Build the 3-seed logit ensemble of the best configuration.

WP-16 Prospective protocol and v3 strict scoring [WP-13 for v4 parts; WP-03 for v3
parts]

- scripts/v4_freeze.py --model ID --round N
  - Commits the full freeze record, including preprocessing and code, weights,
    calibration, engine settings, repertoire data and input manifests. Stage the
    record explicitly if its directory is ignored. Record the commit and SHA-256
    in data/v4/prospective/freeze_ledger.jsonl.
  - Refuses if now ≥ round start − 30 min, unless --late, which labels the record
non-prospective.
  - Optional, owner's decision: publish the hash externally for a third-party
timestamp.
- scripts/v4_score_prospective.py --round N
  a. Loads the final PGN (WP-04).
  b. For each version frozen for N, verifies the full committed freeze and predicts
    from each lawful pre-move prefix. Reveal the current move only for scoring.
  c. Appends to data/v4/prospective/scores.jsonl.
  d. Writes data/v4/reports/prospective_round_N.md and the cumulative per-version
report.
- scripts/v4_score_v3_live.py --round N
  - Joins v3's run journal for the round with the sidecar feed events.
  - Applies the strict prospective rule (EXPERIMENTS §2.4).
  - Games 1–7 have no sidecar, so their predictions are labelled legacy-unverified.
  - Writes per-game and cumulative reports.
- WCC-RETRO: v4 predictions for Games 1–7, including plies 1–22 of Game 7. Written to
data/v4/replay/ and labelled retrospective. Never mixed with live or prospective
numbers.

WP-17 Personalization and repertoire [WP-15 at S3 (≥ 100k) or the best available]
(Dec 5–8)

Implement ARCHITECTURE §7 and run E9 and E10 with all controls.

Outputs:
- data/v4/reports/E9_<ts>.md
- data/v4/reports/E10_<ts>.md
- per-player propensity tables (posterior mean ± sd, n positions)

WP-18 Confirmatory tooling and G3 [WP-15/17] (Dec 4 coding; look on Dec 5)

- scripts/v4_preregister.py --model ID --splits POP-TEST-A,TGT-TEST,TGT-POOLED
--criteria EXPERIMENTS§5.3
  - Writes data/v4/prereg/<id>_<ts>.json with the hashes, the analysis plan and the
thresholds.
  - Force-adds the preregistration when necessary and verifies the committed blob
    before any label access.
- scripts/v4_confirmatory.py --prereg FILE
  - Reserves every sealed split in the ledger as a single-use evaluation across
    all lineages, before reading any sealed labels.
  - Computes every criterion.
  - Writes data/v4/reports/gate_G3_<date>.md.
  - Appends to the ledger.
- The gate decision is recorded in PROGRESS.md unchanged, whatever the outcome.

WP-19 Live v4 runner [only after G3 pass, or Dec 6–8 off-hours for a Dec 9 promotion]
(1–2 days)

Files:
- cp4/live/{receiver,predictor,scorer,journal,audit,state}.py
- scripts/v4_live.py
- chess_dashboard_v4.py (new file, separate port, read-only over the v3 and v4
journals)
- tests

Steps:
1. Implement ARCHITECTURE §10.
2. Run the tests:
   - stale-prediction rejection;
   - duplicate prevention;
   - resume from the journal tail;
   - tamper detection;
   - 429 / reconnect handling.
3. Replay soak: replay the snapshots of Games 1–7 twice. Requirements: zero crashes,
a clean journal audit, p95 commit ≤ 5 s.
4. Run at least one live shadow game. Resource caps: ≤ 8 Stockfish threads in total,
DSC in bf16, v3 left untouched.

WP-20 Promotion and rollback [G4]

Promote:
1. Set configs/v4/live.json {"primary": "v4", "version": "<id>"}. The v4 dashboard
then shows v4 as primary.
2. Keep v3 running.
3. Change only on a rest day.

Roll back: set "primary": "v3". Nothing is deleted.

WP-21 Post-match research [from Dec 13]

Follow EXPERIMENTS §9 (Phase 7 list and escalation rules).

4. Recovery and resume procedures

┌─────────────────┬──────────────────────────────────────────────────────────────┐
│    Situation    │                          Procedure                           │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ Extraction      │ Re-run the same command with --resume. Shards with a valid   │
│ interrupted     │ .done hash are skipped. Partial shards (no .done) are        │
│                 │ deleted and recomputed                                       │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ Training        │ Re-run with --resume. Checkpoints are written every epoch    │
│ interrupted     │ with optimizer and RNG state to                              │
│                 │ data/v4/models/<run>/ckpt_*.pt                               │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ Ingest          │ Each month's output has a .done file. Re-run to resume       │
│ interrupted     │                                                              │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ v3 crashes      │ Restart the same command at once and log the time. After the │
│ during a game   │  game, run the existing recover_live_session.py (read-only   │
│                 │ usage) and record the result                                 │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ Power loss or   │ All writes are atomic and journals fsync. Run                │
│ reboot          │ scripts/v4_audit_journal.py on every v4 journal and check    │
│                 │ the hash chains before continuing                            │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ Lichess 429 or  │ Back off for at least 60 s with exponential backoff and      │
│ outage          │ jitter (max 5 min), one request at a time. Journal every     │
│                 │ attempt                                                      │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ Accidental look │ Append a breach record to the ledger. Mark the split         │
│  at sealed data │ consumed for that lineage. Report it in PROGRESS.md and in   │
│                 │ every later report. Never continue silently                  │
├─────────────────┼──────────────────────────────────────────────────────────────┤
│ Pinned-file     │ Stop. Restore the file from the backup and verify. Find out  │
│ hash mismatch   │ what changed it                                              │
└─────────────────┴──────────────────────────────────────────────────────────────┘

5. Troubleshooting

Symptom: Stockfish hangs or produces no bestmove
Likely cause: Bad position or history; engine crash
Action: Per-task timeout, then restart the worker. Log the FEN and move stack;
  validate with python-chess
────────────────────────────────────────
Symptom: Engine output not deterministic
Likely cause: Threads ≠ 1, hash not cleared, nodes not fixed, or history differs
Action: Assert the config. Pass game=object() to python-chess analyse() so every
  search sends ucinewgame. Send the full move stack
────────────────────────────────────────
Symptom: DSC out of memory
Likely cause: Batch too large
Action: Halve the batch (from B0)
────────────────────────────────────────
Symptom: DSC outputs differ between runs
Likely cause: Non-deterministic kernels
Action: seed.set_all(deterministic=True), a fixed batch composition, logp rounded
  to 1e-5 before hashing
────────────────────────────────────────
Symptom: zstd decode error
Likely cause: Corrupt or partial download
Action: Re-verify the sha256 and re-download
────────────────────────────────────────
Symptom: %clk anomalies (increases mid-stage, negative think times)
Likely cause: Transmission errors
Action: Mark clocks_valid=false for the game. Clock features become missing
  (flagged)
────────────────────────────────────────
Symptom: Re-ranker no better than DSC
Likely cause: Bug in target alignment, features or normalisation
Action: Run diagnostics D1–D7 (EXPERIMENTS §6)
────────────────────────────────────────
Symptom: Validation top-1 rises but LL gets much worse
Likely cause: Over-sharpening
Action: Check after temperature calibration (rule T4)

6. Reuse map (existing code → v4; copy logic, never import anything with side
effects)

Existing code: audit_games.py:86-89 dedup key (SHA-256 of start position + moves)
Use in v4: cp4/data/dedup.py
Change needed: As-is; add prefix containment and near-duplicate review
────────────────────────────────────────
Existing code: prepare_dataset_v2.py:28-60 FIDE-ID gate (digits or profile URL)
Use in v4: cp4/data/identity.py
Change needed: As-is
────────────────────────────────────────
Existing code: collect_lichess.py:19-42 (FIDE IDs, name normalisation, identify());
  collect_twic.py:34-47 (suffix stripping, aliases)
Use in v4: cp4/data/identity.py
Change needed: Unify the two matchers; add Elo-trajectory and event corroboration
  for name-only matches
────────────────────────────────────────
Existing code: prepare_dataset_v2.py:63-83 classify();
  recover_event_metadata.py:14-26 event rules
Use in v4: cp4/data/timecontrol.py
Change needed: Add game-URL tokens and first-move-clock inference; separate rapid
  from blitz
────────────────────────────────────────
Existing code: collect_broadcast_archive.py:14-52 official SHA-256 verification
Use in v4: cp4/data/sources.py
Change needed: As-is; also fetch 2026-11
────────────────────────────────────────
Existing code: test_human_model.py:58-70 DSC call (fide / classical / otb, history)
Use in v4: cp4/features/dsc_batch.py
Change needed: Batch it; remove the silent Elo fallback (rating() :40-45) and fail
  loudly
────────────────────────────────────────
Existing code: train_personalizer_v1.py:55-58 probability smoothing; :80-102 board
  replay
Use in v4: cp4/features/dsc_batch.py, positions.py
Change needed: As-is
────────────────────────────────────────
Existing code: test_stockfish.py:36-37,54 analyse wrapper
Use in v4: cp4/features/engine.py
Change needed: Threads 1, fresh hash, fixed nodes, root_moves, WDL
────────────────────────────────────────
Existing code: train_clock_context_v2.py:17,61-112 WCC schedule and deadline budget
Use in v4: cp4/features/context.py
Change needed: As-is for the WCC; other schedules come from verified event data,
  never broadcast headers
────────────────────────────────────────
Existing code: live_spectator.py:33-63,86-88 round fetch, retry, FIDE matching,
  clocks
Use in v4: cp4/live/receiver.py
Change needed: Journal every failure; stream endpoint; gap detection
────────────────────────────────────────
Existing code: adaptive_predictor.py:83-85 exclusive-create, append, fsync journal
Use in v4: cp4/common/journal.py
Change needed: Add hash chain and model/feature hashes
────────────────────────────────────────
Existing code: recover_live_session.py:54-93 reconstruct() invariants
Use in v4: cp4/live/audit.py
Change needed: Adapt to the v4 journal; atomic checkpoints
────────────────────────────────────────
Existing code: Bootstraps: backtest_personalizer_v1.py:28,
  train_expanded_personalizer.py:70 (also near-duplicates in
  train_opening_repertoire.py:82, test_persistent_learning.py:67,
  train_thinking_time.py:106)
Use in v4: cp4/eval/bootstrap.py
Change needed: One generic paired-cluster version: clusters = game or event; 10k
  resamples; works on any two prediction files
────────────────────────────────────────
Existing code: chess_dashboard_v3.py
Use in v4: chess_dashboard_v4.py
Change needed: New file; fixes the default-run and clock-origin bugs

7. End-to-end verification checklist

1. .\.venv\Scripts\python.exe -m pytest tests/cp4 -q passes. It covers:
   - leakage;
   - determinism;
   - metric fixtures;
   - journal tamper detection;
   - rejection of replay records in live journals;
   - zero-init equivalence;
   - normalisation;
   - the v3 patch.
2. scripts\v4_reproduce_v3.py gives exactly 2,978 / 3,277 / 3,430 on RECENT and
279/446 on WCC G1–6.
3. scripts\v4_check_pins.py is clean.
4. Phase 0A acceptance passes (WP-03).
5. The B0 report and the chosen configs exist; feature_cfg_hash is recorded.
6. The determinism check passes on 1,000 positions.
7. The S1 report covers all baselines, with paired CIs.
8. Before any confirmatory look: the pre-registration is committed and the ledger is
clean.
9. Gate reports exist for every gate passed or failed.
10. Live (if built): the replay soak passes, the journal audit is clean, p95 ≤ 5 s.
