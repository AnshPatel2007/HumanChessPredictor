ChessPredictor v4: Master Plan (revised 2026-12-02)

Read order for Codex:
1. This file, §1–§9.
2. IMPLEMENTATION.md, which holds the execution steps.
3. PROGRESS.md, which holds the live state. Update it continuously.
4. ARCHITECTURE.md and EXPERIMENTS.md, which hold the specifications.
5. RESEARCH.md, which holds the evidence and links.

Every fact that must be re-checked comes with the check that verifies it.

1. Situation (as of 2026-12-02 15:16 CST; owner's timezone is America/Chicago)

- Project and environment. The project lives at C:\Users\anshp\ChessPredictor on
Windows 11 Home 10.0.26300, with PowerShell 5.1 and Git Bash. Python 3.12.10 runs in
.venv. The folder is not a git repository yet.
- Hardware (verified). AMD Ryzen 7 8845HS laptop CPU with 8 cores / 16 threads.
NVIDIA RTX 4070 Laptop GPU with 8 GB (8188 MiB, driver 610.91). About 184 GB of free
disk (re-check).
- Purpose. Live, spectator-only prediction of every move by D. Gukesh and J. Sindarov
in the 2026 World Championship match. The match is in Geneva, Nov 24 – Dec 12, over
14 classical games. Games start at 14:00 UTC (08:00 CST).
- Time control. 120 min for 40 moves, then 30 min, with a 30 s increment per move
from move 41.
- Match state. Sindarov led 4–2 after Game 6. Game 7 was played on Dec 2 and its
result must be fetched (WP-02).
- Remaining schedule:

| Date   | Day | Event                 |
|--------|-----|-----------------------|
| Dec 3  | Thu | G8                    |
| Dec 4  | Fri | G9                    |
| Dec 5  | Sat | Rest                  |
| Dec 6  | Sun | G10                   |
| Dec 7  | Mon | G11                   |
| Dec 8  | Tue | G12                   |
| Dec 9  | Wed | Rest                  |
| Dec 10 | Thu | G13                   |
| Dec 11 | Fri | G14                   |
| Dec 12 | Sat | Tiebreaks (if needed) |

- Broadcast round IDs: G7 OZYNuhhF, G8 K9grUNXr, G9 gBI5kKDi, G10 NhfhTSep, G11
bAU22Apj, G12 vRbnvNEi, G13 S4C6oJ1k, G14 MDkKXuQD. These come from the GameURL
headers in data/raw/broadcasts/2026_priority/world_championship.pgn. Tiebreak rounds
are resolved from the broadcast API on Dec 12.
- The existing system ("v3"). It was built in about 30 phases. Its predictor, "V1",
is the DSC-150M human-move transformer plus a linear correction from shallow
Stockfish features.
  - It works, but it currently refuses rounds above 7.
  - Game 7's live run lost plies 1–22 to an unjournaled 8 h 38 min polling gap,
because the laptop slept.
  - At 15:16 CST on Dec 2 no predictor process was running.
- Owner decisions:
  a. v3 runs Games 8–14 with a minimal patch. v4 is built in parallel. v4 can become
primary only on a rest day (Dec 5 or Dec 9), and only after pre-registered gates
pass.
  b. Heavy compute runs only overnight and on rest days. It never runs from 07:30 CST
until the end of the game on a game day. The laptop stays plugged in with sleep
disabled.
  c. TWIC games are not used for training until permission is clarified (§4.9).
  d. Chess.com data is excluded, because its terms restrict automated collection for
AI.

2. Objective, metrics, non-goals

- Primary objective. Maximise top-1 exact-move accuracy for Gukesh and Sindarov on
unseen classical games. Forced (one-legal-move) positions are excluded. The
measurement is defined in EXPERIMENTS §1–§2.
- Mandatory constraints. Log loss (LL, in nats per position over the full legal-move
distribution) and calibration (ECE) may not degrade beyond the explicit tolerances in
EXPERIMENTS §5.
- Central secondary objective. Show, or refute, that the system learns individual
decision preferences beyond playing strength (EXPERIMENTS E9).
- Non-goals.
  - Claims about players' private thoughts.
  - Any contact with players or teams.
  - Any use beyond spectating.
  - Redistributing data.

3. Verified audit facts (2026-12-02; every number recomputed from project files)

3.1 Deployed v3 (as run for Game 7)

Layer: Runner
Implementation: live_spectator_unified.py wraps live_spectator.py +
  live_spectator_plus.py
Notes: Polls GET
  https://lichess.org/api/broadcast/round/{id}.pgn?clocks=true&comments=true every
  15 s
────────────────────────────────────────
Layer: Primary model
Implementation: Frozen V1 (train_personalizer_v1.py): 28 features, linear residual
  on DSC log-probs, L-BFGS, L2 = 0.03
Notes: Weights are hash-pinned
────────────────────────────────────────
Layer: Human prior
Implementation: DSC-150M in history mode, with real Elo, classical / FIDE / OTB
Notes: Inputs verified correct
────────────────────────────────────────
Layer: Engine
Implementation: Stockfish 19, 50k nodes, MultiPV 5, Threads 4, Hash 256, never
  cleared
Notes: Non-deterministic
────────────────────────────────────────
Layer: Adaptive layer
Implementation: Per-player V1/DSC mixture weight (η 0.25, retention 0.98)
Notes: No measurable gain
────────────────────────────────────────
Layer: Extensions (display only)
Implementation: Risk (all legal moves, 1M nodes), clock-context v2 (≤ 0.1 pp),
  outcome model, match scenarios
Notes:
────────────────────────────────────────
Layer: Dashboard
Implementation: chess_dashboard_v3.py
Notes: Defaults to the simulation run. Running clock starts at receipt time and
  overstates by 4–28 s
────────────────────────────────────────
Layer: Not integrated
Implementation: thinking_time_v1, elapsed_move_v1, persistent_learning_v1,
  opening_repertoire_v1, opponent_style_v1, personalizer_v2/expanded/positional
Notes:

3.2 Data

Split: HIST "classical"
Games: 308 (G 178, S 131)
Target positions: 14,345 (8,233 G / 6,112 S)
Dates: 2022-05-21 → 2025-11-13
Problems: 10 rapid tiebreaks (539 S positions); 3 Menorca games with corrupted
  clocks
────────────────────────────────────────
Split: RECENT (dev)
Games: 107 (53 / 55)
Target positions: 5,334 (2,687 / 2,647)
Dates: 2026-01-15 → 2026-09-27
Problems: 3 Armageddon games (131 G positions); reused for ≥ 13 comparisons
────────────────────────────────────────
Split: WCC G1–6
Games: 6
Target positions: 446 (223 / 223)
Dates: Nov 24–30 (headers wrongly say 2026.11.11)
Problems: Already inspected
────────────────────────────────────────
Split: WCC G7
Games: Live snapshots only
Target positions: 6 scored (plies 23–30)
Dates: Dec 2
Problems: Plies 1–22 lost
────────────────────────────────────────
Split: Unused, player-confirmed
Games: 574 rapid/blitz; 163 unknown time control (79 look classical)
Target positions: —
Dates: 2022–26
Problems:
────────────────────────────────────────
Split: Unused, name-only identity
Games: 741 groups (≈ 311 classical-looking, ≈ 416 rapid/blitz)
Target positions: —
Dates: Mostly 2020–23
Problems: Explains why HIST starts in 2022

Other data facts:
- There are no pre-2020 games anywhere.
- The "4,520 records" are rows from five collectors over overlapping sources.
- data/raw/lichess/03e83b… is the complete Lichess broadcast DB from Hugging Face:
931,021 games, 2020-01..2025-11.
- No game is duplicated across splits.
- %clk covers 98.9% of target moves in HIST and 99.96% in RECENT. TWIC has no clocks.
- Monthly broadcast dumps for 2020-01..2026-10 are in
data/raw/broadcasts/2020-01_2025-11_archive/ and
data/raw/broadcasts/2025-12_2026-10_archive/.
- The 2026-11 dump (published 2026-12-01) must still be downloaded and
checksum-verified.
- Population density, from a scan of three months:
  - 1,443–2,356 games per month with both players ≥ 2400.
  - 203–563 games per month with both ≥ 2650.
  - At least 98.5% of these games carry %clk.

3.3 Model results (RECENT = 5,334 positions including 14 forced positions, unless
stated)

Model: Stockfish 50k MPV5
Top-1: 55.83
Top-3: 84.18
Top-5: 92.14 (capped)
LL: —
Paired Δ top-1 (95% game-cluster CI):
────────────────────────────────────────
Model: DSC-150M
Top-1: 61.44 (G 59.96 / S 62.94)
Top-3: 88.40
Top-5: 95.59
LL: 1.0931
Paired Δ top-1 (95% game-cluster CI):
────────────────────────────────────────
Model: V1
Top-1: 64.30 [62.90, 65.70] (G 62.97 / S 65.66)
Top-3: 90.40
Top-5: 96.49
LL: 1.0106
Paired Δ top-1 (95% game-cluster CI): +2.87 [1.77, 3.96] vs DSC
────────────────────────────────────────
Model: V2
Top-1: 64.27
Top-3: 90.42
Top-5: 96.53
LL: 1.0108
Paired Δ top-1 (95% game-cluster CI): worse than V1
────────────────────────────────────────
Model: Expanded (308 games)
Top-1: 64.27
Top-3: 90.40
Top-5: 96.55
LL: 1.0085
Paired Δ top-1 (95% game-cluster CI): −0.04 [−0.29, +0.21]
────────────────────────────────────────
Model: Positional
Top-1: 64.32
Top-3: 90.44
Top-5: 96.57
LL: 1.0086
Paired Δ top-1 (95% game-cluster CI): +0.06 [−0.15, +0.25]
────────────────────────────────────────
Model: Opening repertoire (book covers 7%)
Top-1: 64.40
Top-3: 90.44
Top-5: 96.49
LL: 1.0089
Paired Δ top-1 (95% game-cluster CI): +0.09 [−0.13, +0.32]
────────────────────────────────────────
Model: Opponent style
Top-1: 64.27
Top-3: 90.40
Top-5: 96.55
LL: 1.0083
Paired Δ top-1 (95% game-cluster CI): 0 [0, 0] (optimizer stopped after 2
  iterations)
────────────────────────────────────────
Model: Persistent adaptive
Top-1: 64.40
Top-3: —
Top-5: —
LL: 1.0144
Paired Δ top-1 (95% game-cluster CI): LL worse than frozen V1
────────────────────────────────────────
Model: Clock-context v2
Top-1: 64.36
Top-3: —
Top-5: —
LL: 1.0098
Paired Δ top-1 (95% game-cluster CI): +0.06
────────────────────────────────────────
Model: Elapsed-time model
Top-1: −0.08 to −0.84 pp
Top-3:
Top-5:
LL: −0.008 to −0.050
Paired Δ top-1 (95% game-cluster CI): LL only

Exact hit counts on RECENT (used for reproduction): SF 2,978 · DSC 3,277 · V1 3,430.

WCC G1–6 (446 positions):
- Top-1: SF 55.61; DSC 60.09.
- V1 has two results from the same weights: 62.56% (279/446, backtest file) and
64.13% (286/446, another run). The two runs used different Stockfish searches.
- LL: DSC 1.0835; V1 1.0097. V1 Wilson CI [58.0, 66.9].

Oracle and coverage figures:
- "DSC #1 or SF #1" is correct 75.97% of the time.
- The played move is in DSC's top 2 80.33% of the time.
- DSC top-k coverage of the played move:

| k        | 8      | 10     | 12     | 16     |
|----------|--------|--------|--------|--------|
| Coverage | 98.86% | 99.34% | 99.68% | 99.89% |

- Candidate set C = DSC top-12 ∪ SF top-5 ∪ {p_DSC ≥ 1%}: mean |C| = 11.95, coverage
99.85%.
- Cheaper top-8 variant: mean |C| = 8.84, coverage 99.55%.

Confidence:
- DSC: mean max-prob 62.83% against 61.44% accuracy (slightly over-confident).
- V1: mean max-prob ≈ 67.9% against 64.3% accuracy (over-confident).

3.4 Where accuracy is lost (RECENT slices)

┌─────────────────────┬───────────┬───────┬───────┬───────┬─────────────────────┐
│        Slice        │     n     │  DSC  │  V1   │   Δ   │ Mean max-prob DSC / │
│                     │           │       │       │       │          V1         │
├─────────────────────┼───────────┼───────┼───────┼───────┼─────────────────────┤
│ DSC#1 = SF#1        │ 2,786     │ 79.07 │ 79.07 │ 0.00  │ 71.7 / 82.3         │
│                     │ (52%)     │       │       │       │                     │
├─────────────────────┼───────────┼───────┼───────┼───────┼─────────────────────┤
│ DSC#1 ≠ SF#1        │ 2,548     │ 42.15 │ 48.16 │ +6.00 │ 53.1 / 52.1         │
│                     │ (48%)     │       │       │       │                     │
├─────────────────────┼───────────┼───────┼───────┼───────┼─────────────────────┤
│ Opening (ply < 20)  │ 1,080     │ 66.11 │ 64.91 │ −1.20 │ 69.8 / 73.1         │
├─────────────────────┼───────────┼───────┼───────┼───────┼─────────────────────┤
│ Middlegame (ply     │ 2,100     │ 59.52 │ 63.71 │ +4.19 │                     │
│ 20–59)              │           │       │       │       │                     │
├─────────────────────┼───────────┼───────┼───────┼───────┼─────────────────────┤
│ Late (ply ≥ 60)     │ 2,154     │ 60.96 │ 64.58 │ +3.62 │                     │
├─────────────────────┼───────────┼───────┼───────┼───────┼─────────────────────┤
│ DSC max-p < 0.50    │ 1,869     │ 37.9  │ 44.2  │ +6.3  │                     │
├─────────────────────┼───────────┼───────┼───────┼───────┼─────────────────────┤
│ DSC max-p ≥ 0.90    │ 961       │ 96.05 │ 96.05 │ 0.00  │                     │
└─────────────────────┴───────────┴───────┴───────┴───────┴─────────────────────┘

- Disagreement positions. Where DSC and Stockfish disagree, the played move is DSC#1
42% of the time, SF#1 about 30%, and neither about 27%. A perfect switch between them
would score about 72.6% on these positions; V1 scores 48.2%. Predicting when a
player follows intuition and when they follow calculation is the main known headroom.
- V1's engine correction costs 1.2 pp in the opening. Engine influence must therefore
be gated.

3.5 Other measured facts

- Game 7 misses:
  - Qd7, Kb1 and h4 were all in DSC's and V1's top 3.
  - Rde1 was rank 8 for V1 (1.29%, against 70.61% for Rhe1). At 1M nodes, Rhe1 is +20
cp and Rde1 is +8 cp. This was an open choice that V1 sharpened from DSC's 49% to
71%.
  - Qd7 (Gukesh, trailing 2–4, declining a queen trade) is a match-context decision
that no model represents.
  - Over the six scored live predictions, total LL was DSC 1.88 and V1 1.99.
- The one correct active forecast was Qxf5. The final PGN gives 34 legal moves at
  that position. Its timing remains legacy-unverified under EXPERIMENTS §2.4.
- Preliminary DSC memorisation check. DSC top-1 was 61.59% on 2023–25 games, 61.44%
on 2026 dev and 60.09% on the post-window WCC games (±4.5 pp). There is no detectable
inflation at this resolution.
- Repeated-position self-consistency. Measured on 2022–26 classical games, with 1,580
repeat visits, mostly at plies < 20. The players repeat their own most frequent
earlier move:
  - plies 0–9: 65.0% (G) / 73.5% (S);
  - plies 10–19: 54.8% (G) / 72.0% (S).

3.6 Defects (ranked)

#: 1
Severity: Critical (ops)
Defect: Runner limited to rounds ≤ 7
Evidence: live_spectator_unified.py:127, analyze_match_pressure.py:66
Fixed in: WP-03
────────────────────────────────────────
#: 2
Severity: Critical (ops)
Defect: No sleep prevention. An unjournaled 8 h 38 min polling gap lost plies 1–22.
  The process died without a report
Evidence: Journal L10→L11; live_spectator.py:57-62,147-150
Fixed in: WP-03
────────────────────────────────────────
#: 3
Severity: High
Defect: V1 is non-deterministic (Threads 4, shared hash)
Evidence: 62.56% vs 64.13% on the same positions
Fixed in: v4 (v3 unchanged mid-match)
────────────────────────────────────────
#: 4
Severity: High
Defect: Unlisted moves encoded as "rank 0, gap 0", so unlisted moves outscore
  listed-but-bad ones in 18.4% of positions
Evidence: train_personalizer_v1.py:62
Fixed in: Measured by E-ENC; v4 design avoids it
────────────────────────────────────────
#: 5
Severity: High
Defect: Engine far too shallow (depth 5–9; 50k nodes shared by 5 lines; top-5
  capped at 92.14%)
Evidence: test_stockfish.py:37
Fixed in: v4
────────────────────────────────────────
#: 6
Severity: High
Defect: 13 rapid/Armageddon games (670 positions) labelled classical; the game URL
  is never read
Evidence: prepare_dataset_v2.py:66-71
Fixed in: WP-08
────────────────────────────────────────
#: 7
Severity: Medium
Defect: Dev set reused for 13 variants; no multiplicity control; equal_theta
  selected on dev
Evidence: train_expanded_personalizer.py:128-130
Fixed in: EXPERIMENTS protocol
────────────────────────────────────────
#: 8
Severity: Medium
Defect: L2 not scale-aware (log_dsc/10 gets about a 100× penalty); game-weighted
  training vs position-weighted evaluation
Evidence: train_personalizer_v1.py:69,123-132
Fixed in: v4
────────────────────────────────────────
#: 9
Severity: Medium
Defect: Dates are broadcast-creation dates. All WCC games say 2026.11.11, and 55 of
  104 dev games differ from TWIC by 4–36 days
Evidence: Data audit
Fixed in: WP-08
────────────────────────────────────────
#: 10
Severity: Medium
Defect: Dashboard defaults to simulation; clock from receipt time; non-atomic
  checkpoints and reports; fetch errors not journaled; commit times self-attested
Evidence: chess_dashboard_v3.py:164,195,211; recover_live_session.py:146-149
Fixed in: WP-03 (minimal) / v4
────────────────────────────────────────
#: 11
Severity: Medium
Defect: WCC G7–14 header TimeControl 40/7200:20/3600:900+30 contradicts the real
  control
Evidence: WCC PGN
Fixed in: v4 uses the verified schedule
────────────────────────────────────────
#: 12
Severity: Low
Defect: 14 forced positions scored; silent Elo fallback to 2578; HF downloads not
  checksum-verified; counts and hashes hard-coded
Evidence: Audits
Fixed in: v4
────────────────────────────────────────
#: 13
Severity: Hazard
Defect: Source PGNs carry Lichess [%eval] and "Best move was…" comments
Evidence: Raw movetext
Fixed in: WP-08 strips them

4. Response to the independent review (all 12 points)

4.1 Computational feasibility: accepted.
- The earlier throughput estimate (14 workers, 15–25 positions/s) is withdrawn.
  - Stockfish is compute-bound on 8 physical cores, so SMT usually adds only about
10–30% aggregate throughput.
  - Laptop all-core clocks are well below single-core boost.
  - Working assumption until measured: about 6–7× single-worker throughput at 8–12
workers.
- Benchmark B0 (EXPERIMENTS §7, B0.1–B0.6) runs on 2,000 representative positions. It
covers:
  - workers {1, 2, 4, 6, 8, 10, 12, 14, 16};
  - root and per-candidate node budgets;
  - candidate counts {8, 12, 16};
  - DSC batch sizes {32…512} × precision {fp32, bf16, fp16};
  - a 30-minute sustained/thermal run;
  - bytes per position;
  - live latency under a simulated v3 load.
- All workloads are computed from measured throughput only.
- Extraction is progressive, in nested blocks of 20k → 50k → 100k → 250k → 500k
POP-TRAIN positions. A learning-curve gate (G2) sits between blocks.

4.2 Top-1 is the primary objective: accepted, with two technical qualifications.
- Selection, checkpointing, hyper-parameter search and gates rank by top-1, with
forced moves excluded.
- LL and ECE are constraints. They are checked after temperature calibration.
Temperature scaling never changes the argmax, so calibration costs no top-1.
- Rules T1–T4 (EXPERIMENTS §5): a model worse on top-1 by more than the equivalence
margin is never chosen for its better LL.
- Qualification (a): training still minimises listwise cross-entropy, a proper
scoring rule that also maximises expected top-1 at the population optimum. A
top-1-margin objective is tested (E4c), not assumed.
- Qualification (b): for effects of about 0.2–0.5 pp (personalization), LL is the
statistically stronger detection statistic, so it is reported alongside top-1.
Deployment remains top-1-first.

4.3 No accuracy ceiling: accepted.
- About 66% is the expected first result and 70% an ambitious target. Neither is a
cap.
- After every milestone, the error analysis (E-ERR) and learning curves choose the
next lever. Escalation paths are listed in EXPERIMENTS §9: a stronger or fine-tuned
base policy, DSC internal representations, a larger population, more engine budget,
and better personalization.
- I agree with the reviewer on two points:
  - Repeated-position self-consistency bounds only a context-free predictor at those
positions.
  - A calibrated E[max p] describes a model, not the players.
- Both are now reported as diagnostics only.

4.4 Strict independent evaluation: accepted.
- Results are reported in three separate groups: inspected development sets, sealed
independent tests, and prospective championship results (per model version).
- Change: the post-DSC-window months (2026-09..11) are partitioned now, before any
inspection, by an event-level hash:

| Partition       | Share |
|-----------------|-------|
| POSTWIN-DEV     | 20%   |
| POSTWIN-RESERVE | 20%   |
| POP-TEST-A      | 30%   |
| POP-TEST-B      | 30%   |

- The old rule ("shrink POP-TEST-CLEAN if E1 finds memorisation") is withdrawn.
- Each sealed evaluation set supports one confirmatory use across all model lineages,
  enforced by a committed preregistration and an access ledger.
- A refit after a pass is a new version and does not carry the parent's claim (§10).
- EXPERIMENTS §2–§4 specify the rest:
  - event-level clustering;
  - DSC-window tagging;
  - chronology guard bands;
  - Holm correction over the confirmatory family;
  - per-version prospective reporting.

4.5 Fair comparisons: accepted. Three V1 references are kept apart:

┌───────────┬─────────────────────────────────────────────────────────────────────┐
│ Reference │                             What it is                              │
├───────────┼─────────────────────────────────────────────────────────────────────┤
│ V1-CACHED │ Historical cached features (SF19, 50k MPV5, 4 threads, persistent   │
│           │ hash). Reproduces 3,430/5,334 and 279/446                           │
├───────────┼─────────────────────────────────────────────────────────────────────┤
│           │ The same frozen weights with features recomputed deterministically  │
│ V1-DET    │ (1 thread, hash cleared per position, 50k nodes, MPV5). The         │
│           │ canonical V1 for all new data                                       │
├───────────┼─────────────────────────────────────────────────────────────────────┤
│ V3-LIVE   │ What the deployed system actually committed, scored under the       │
│           │ strict prospective rule                                             │
└───────────┴─────────────────────────────────────────────────────────────────────┘

- Comparisons use identical position sets and the same forced-move exclusion.
- Skipped and fallback positions are counted explicitly, and candidate coverage is
reported (EXPERIMENTS §2).

4.6 Engine feature design: accepted.
- Engine influence is learned, not assumed.
- E6 compares five variants per category: engine-free, shallow-only, deep-only,
shallow+deep, and gated. The categories are quiet, opening/preparation, tactical,
endgame, and several-reasonable-moves.
- The unlisted-move bug is measured by a controlled ablation inside V1's own
framework (E-ENC) before anything depends on its fix.

4.7 Complete legal-move distributions: accepted.
- The "other" bucket is shared out over the excluded legal moves in proportion to
DSC's probabilities. The output is therefore a normalised distribution over all legal
moves (ARCHITECTURE §6.4).
- Coverage and the top-1 limit imposed by pruning are reported.
- Mistake/blunder risk is reported as two quantities, evaluated risk and unknown
mass. Unknown mass is never counted as safe. An optional residual engine pass
evaluates the excluded moves.

4.8 Individual player intelligence: accepted as a central objective.
- Approach. Hierarchical personalization, made of:
  - population-trained player embeddings with shrinkage;
  - player-conditioned FiLM layers;
  - interpretable per-player style propensities with context interactions;
  - embedding-only adaptation;
  - later, LoRA on DSC.
- Controls (EXPERIMENTS E9):
  - shared population model;
  - zeroed embeddings;
  - swapped embeddings;
  - Elo-matched random identity;
  - shuffled-identity training;
  - rating-only model.
- Honest expectation. Published elite personalization gains are +0.2 to +0.5 pp
top-1, so the strongest evidence will be LL-based specificity tests. Top-1 is
reported for every control.

4.9 Licensing: accepted.
- Training data:
  - Lichess broadcast database (CC BY-SA 4.0);
  - standard Lichess games (CC0).
- TWIC is quarantined. No TWIC-only game is used for training or headline evaluation
until the owner obtains explicit permission. TWIC may only be used to cross-check
dates and event metadata (facts, not moves).
- Every game and every artifact carries source and license.
- Any future TWIC-trained model is a separately named artifact (…+twic).
- Consequence: TGT-TEST is built from Lichess sources only and may be small.

4.10 Research verification: done for every claim the architecture relies on.
- RESEARCH.md lists links, versions, peer-review status and benchmark definitions.
- Matilda (arXiv 2606.25176) was re-checked today:
  - It has three versions, and v1 is a different paper.
  - The band figures quoted in the old plan come from v3 Table 2,
"Matilda++personal", measured on online Lichess blitz+rapid games, not OTB classical.
  - v3 cut the claimed benefit of a deeper engine at 2800–4000 from +1.5 pp (v2) to
+0.2 pp.
- HumanFish could not be re-located by web search on 2026-12-02. It is labelled
developer-reported and unverified, and no gate depends on it.

4.11 Live system safety: accepted.
- v3 gets only the minimal patch:
  - rounds 8–14;
  - explicit match score;
  - sleep prevention;
  - fetch / gap / observation journaling in a sidecar file;
  - dashboard default fixed.
- Strict prospective scoring is applied to v3 journals afterwards.
- v4 live (only if promoted) has:
  - a receiver process decoupled from inference;
  - latest-wins bounded queues;
  - stale-prediction rejection and cancellation;
  - reconnect with backoff;
  - atomic checkpoints;
  - hash-chained journals;
  - duplicate prevention;
  - %clk-based timing, never local receipt time used as board time;
  - the spectator-only boundary (ARCHITECTURE §10).

4.12 Implementation strategy: accepted, with one ordering caveat.
- A small layer of evaluation infrastructure must come before modelling:
  - split manifest;
  - sealed-set ledger;
  - deterministic features;
  - reproduction harness.
- Without it, no later number is verifiable. It takes less than one day.
- Live v4 infrastructure is deferred until a model earns it (G3).
- Prospective evaluation of v4 during the match needs no live infrastructure:
  a. each version is frozen, with its hash journaled, before a game starts;
  b. it is scored on the final PGN afterwards (EXPERIMENTS §4.3).

5. Strategy

Three tracks, in strict priority order:

Track A: v3 operations (highest priority on game days).
- Minimal patch, runbook, backups, and strict re-scoring.
- Nothing else touches v3.

Track B: core prediction research (most of the effort). Steps, in order:
1. Reproduce the baselines.
2. Correct the data.
3. Run the benchmark.
4. Train a small population re-ranker.
5. Run the engine ablations.
6. Scale along the learning curve.
7. Add personalization.
8. Run the confirmatory test.
9. Promote, if earned.

Re-assess after every gate.

Track C: live v4 (conditional).
- Built only after G3 passes, or when a Dec 9 promotion is realistic.

Architecture (details in ARCHITECTURE.md), as a pipeline:
1. DSC-150M produces a prior over all legal moves.
2. Deterministic multi-budget Stockfish analysis runs for each candidate.
3. A population-trained candidate re-ranker adds a zero-initialised residual on DSC
log-probs. Families: set transformer, MLP, linear.
4. Hierarchical personalization.
5. Temperature calibration.
6. A full legal-move distribution.

Live-only think-time conditioning and Bayesian online updates are post-match
research.

6. Expectations (estimates, not ceilings)

Two players, unseen classical games, forced moves excluded.

┌──────────────┬─────────────┬──────────────────────────────────────────────────┐
│   Scenario   │    Top-1    │                      Basis                       │
├──────────────┼─────────────┼──────────────────────────────────────────────────┤
│ Conservative │ 64.5–65.5%  │ Re-ranker transfers only partly to 2700+         │
│              │             │ players; personalization ≈ 0                     │
├──────────────┼─────────────┼──────────────────────────────────────────────────┤
│              │             │ +3.5–4.5 pp over DSC from re-ranking             │
│ Expected     │ ≈ 66%       │ (developer-reported by two external systems)     │
│              │ (65.5–67)   │ plus 0.3–0.8 pp from personalization, repertoire │
│              │             │  and context                                     │
├──────────────┼─────────────┼──────────────────────────────────────────────────┤
│ Optimistic   │ 68–69%      │ Engine weight grows with strength (Matilda,      │
│              │             │ online data); personalization ≈ +1 pp            │
├──────────────┼─────────────┼──────────────────────────────────────────────────┤
│ Ambitious    │ 70%         │ Also needs a stronger base policy                │
│ target       │             │                                                  │
├──────────────┼─────────────┼──────────────────────────────────────────────────┤
│ Beyond       │ ≥ 72%       │ No current evidence. Pursue it if learning       │
│              │             │ curves or error analysis show headroom (§4.3)    │
└──────────────┴─────────────┴──────────────────────────────────────────────────┘

- Per player. Gukesh is consistently about 3 pp harder (DSC 59.96 vs 62.94; V1 62.97
vs 65.66). Expected ranges: Gukesh ≈ 64.5–66%, Sindarov ≈ 67–68.5%.
- WCC games. Expect them to run 1–2 pp below tournament play, because of preparation
and novelties.
- The WCC alone cannot confirm any difference. About 220 positions per player per six
games gives a CI of about ±6.5 pp.

7. Roadmap and timeline

- Heavy compute means more than 2 CPU threads or more than 2 GB of GPU memory.
- Blackout on game days runs from 07:30 CST until the game has ended and v3 has
written its final report.

┌────────────┬──────────────────────┬─────────────────────────────┬─────────────┐
│ When (CST) │       Track A        │           Track B           │    Gate     │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│            │ WP-01 backups+git;   │                             │             │
│ Wed Dec 2, │ WP-02 G7 result;     │ WP-05 skeleton; WP-06       │ G0          │
│  evening   │ WP-03 0A patch and   │ reproduction                │             │
│            │ acceptance           │                             │             │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│ Night Dec  │                      │ WP-08 ingest (+ 2026-11     │             │
│ 2→3 (stop  │ —                    │ download); WP-07 E-ENC;     │ G-B0        │
│ by 07:15)  │                      │ WP-09 B0; WP-11 E2          │             │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│ Thu Dec 3, │                      │ Light coding only:          │             │
│  G8        │ v3 live (WP-04)      │ WP-10/12/13 code + unit     │             │
│            │                      │ tests (≤ 2 threads)         │             │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│ Dec 3      │                      │ WP-10 S1 extraction; WP-11  │             │
│ after game │ Post-game ingest; v3 │ E1; WP-14 S1 training;      │ G1          │
│  → Dec 4   │  strict scoring      │ block-2 extraction          │             │
│ 07:15      │                      │ afterwards                  │             │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│ Fri Dec 4, │                      │ Freeze the best S1 model    │             │
│  G9        │ v3 live              │ before 13:30 UTC            │             │
│            │                      │ (prospective v4.0.0-dev)    │             │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│ Dec 4      │ Post-game scoring    │ WP-15 scaling + E6/E4 at    │             │
│ after game │ (v3 strict + frozen  │ S2; WP-17 first pass;       │ G2          │
│  → Dec 5   │ v4)                  │ extract POP-TEST-A/B blocks │             │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│            │                      │ Freeze v4.0.0-rc;           │ G3 (G4 if   │
│ Sat Dec 5  │ —                    │ confirmatory look A;        │ the live    │
│ (rest)     │                      │ decision                    │ runner      │
│            │                      │                             │ exists)     │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│            │                      │ Post-game prospective       │             │
│ Dec 6–8,   │ v3 live (or v4 if    │ scoring. Off-hours:         │             │
│ G10–G12    │ promoted)            │ personalization; live       │             │
│            │                      │ runner if G3 passed         │             │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│            │                      │ Last change window:         │             │
│ Wed Dec 9  │ —                    │ v4.1.0-rc look B, only if   │ G3b / G4    │
│ (rest)     │                      │ materially changed;         │             │
│            │                      │ promotion decision          │             │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│ Dec 10–12  │ G13, G14, tiebreaks  │ Monitoring only             │ G6          │
├────────────┼──────────────────────┼─────────────────────────────┼─────────────┤
│ From Dec   │ —                    │ Phase 7 research            │ G7          │
│ 13         │                      │ (EXPERIMENTS §9)            │             │
└────────────┴──────────────────────┴─────────────────────────────┴─────────────┘

If the schedule slips, sacrifice in this order:
1. the live runner (Track C);
2. personalization depth;
3. scaling beyond S3.

Track A is never sacrificed.

8. Phases (summary; execution steps in IMPLEMENTATION.md)

Phase: 0A v3 maintenance
WPs: 02, 03, 04
Objective: v3 runs G8–14 unattended
Key deliverables: Patched wrapper, runbook, sidecar feed journal
────────────────────────────────────────
Phase: 0B Safety & baselines
WPs: 01, 05, 06, 07
Objective: Backups, git, reproduction, V1-DET, E-ENC
Key deliverables: backups/v3_2026-12-02/manifest.json, data/v4/reports/E0_*.md,
  E-ENC_*.md
────────────────────────────────────────
Phase: 1 Data
WPs: 08
Objective: Unified, provenance-tagged games; frozen split manifest; ledger
Key deliverables: data/v4/games/, data/v4/manifests/splits_v1.json, data audit
────────────────────────────────────────
Phase: 2 Benchmark & features
WPs: 09, 10, 11, 12
Objective: Measured throughput; deterministic features; S1 tensors
Key deliverables: B0_benchmark.md/json, configs/v4/engine_budget.json, feature
  shards
────────────────────────────────────────
Phase: 3 Population re-ranker
WPs: 13, 14, 15
Objective: Top-1 gain at small scale, then learning-curve scaling
Key deliverables: S1/S2 reports, learning curve, G1/G2 decisions
────────────────────────────────────────
Phase: 4 Prospective & confirmatory
WPs: 16, 18
Objective: Full-pipeline frozen-before-game scoring and one confirmatory use per sealed split
Key deliverables: Freeze ledger, prospective scores, gate report
────────────────────────────────────────
Phase: 5 Personalization
WPs: 17
Objective: Individual preferences vs controls
Key deliverables: E9/E10 reports
────────────────────────────────────────
Phase: 6 Live v4 (conditional)
WPs: 19, 20
Objective: Decoupled, safe live runner; promotion/rollback
Key deliverables: Shadow journals, ops report
────────────────────────────────────────
Phase: 7 Research
WPs: 21
Objective: Escalate along the evidence
Key deliverables: Per-experiment reports

9. Decision gates (full decision trees in EXPERIMENTS §6)

- G0 Baseline integrity.
  - Pass: exact reproduction of 2,978 / 3,277 / 3,430 on RECENT and 279/446 on the
WCC G1–6 backtest.
  - Fail: time-box the fix to 3 h. If it still fails, use the stored per-position
predictions as V1-CACHED and label the reproduction failure in every report.
- G-B0 Feasibility.
  - Worker count, engine budget and candidate count are chosen from measured
throughput.
  - S1 must fit in one overnight window. If it does not, apply the reduction ladder
(EXPERIMENTS B0).
- G1 Small-scale signal (S1, 20k POP-TRAIN positions).
  - Pass: the best family gives Δ top-1 vs DSC ≥ +1.5 pp on POP-VAL (CI lower bound
> 0) and ≥ +1.0 pp on TGT-DEV.
  - Weak (+0.5 to +1.5): run diagnostics D1–D7, then retry once.
  - Fail (< +0.5): stop scaling and debug.
- G2 Scaling. Extract the next block only if both hold:
  - the last doubling gave ≥ +0.2 pp top-1 (seed mean), or the fitted curve projects
≥ +0.3 pp for the next step;
  - the block fits before the next decision date.
- G3 Confirmatory. Look A on Dec 5. Look B on Dec 9, for a new lineage only. All
criteria in EXPERIMENTS §5.3 must hold.
- G4 Live promotion. Requires all of:
  - G3 pass;
  - the operational criteria;
  - at least one incident-free live shadow game;
  - a rest day.
- G5 Personalization claim. OWN beats ZERO, SWAP and RANDOM-ID on LL (CI < 0), with
top-1 non-inferior.
- G6 Prospective monitor. If v4 trails v3 by more than 5 pp after at least 150 scored
positions, investigate. Never retune mid-match.
- G7 Post-match escalation. Pick the next lever by measured headroom per compute-hour
(E-ERR).

10. Versions and claims policy

- Version id: v4.<major>.<minor>-<stage>. Stages:

| Stage | Meaning                                   |
|-------|-------------------------------------------|
| dev   | Exploratory                               |
| rc    | Frozen for a sealed look                  |
| refit | Retrained after a look; inherits no claim |
| live  | Promoted                                  |

- Model card. Every version has data/v4/models/<id>/model_card.json, containing:
  - code commit;
  - data-manifest hash;
  - feature-config hash;
  - weights hash.
- Metric labels. Every metric on the card carries one label:
  - inspected(split);
  - confirmatory(split, look#);
  - prospective(games).
- Prospective results are reported per version. They are never pooled across versions
unless the pooling is explicitly labelled.
- Refits. A refit, for example a model trained on all data ≤ 2026-11 for live use,
must state: "derived from <parent>; parent scored X on <split>; this version has not
been independently evaluated except prospectively".

11. Risks

┌───────────────────────────────────┬────────────────────────────────────────────┐
│               Risk                │                 Mitigation                 │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Personalization effect below      │ LL specificity tests; pooled               │
│ detection power                   │ pre-registered sets; honest "not detected" │
│                                   │  reporting                                 │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ DSC pretraining overlap gives     │ E1 on POSTWIN-DEV; pre-registered response │
│ over-confident DSC inputs         │  (in-window feature + POSTWIN-RESERVE      │
│                                   │ training)                                  │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Compute shortfall or thermal      │ B0 measurement; progressive blocks;        │
│ throttling                        │ reduction ladder                           │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Train/serve skew                  │ Identical engine config hashed into every  │
│                                   │ record; parity test                        │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Sleep or power loss               │ SetThreadExecutionState; owner sets "never │
│                                   │  sleep on AC"; gap journaling              │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Contention with v3 on game days   │ Blackout window; caps for v4 live (≤ 8 SF  │
│                                   │ threads, DSC bf16)                         │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Data errors (dates, formats,      │ Provenance tags, guard bands, quarantine,  │
│ identity)                         │ audits                                     │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Licensing                         │ Lichess-only training; TWIC quarantined;   │
│                                   │ no redistribution                          │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Temptation to tune on the WCC or  │ Ledger; rest-day-only changes; per-version │
│ sealed sets                       │  reporting                                 │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Explanations read as intentions   │ Template labels "plausible reasons";       │
│                                   │ faithfulness audit post-match              │
├───────────────────────────────────┼────────────────────────────────────────────┤
│ Ceiling may be unreachable        │ Report honestly; keep the escalation       │
│ (preparation/novelties are        │ research open                              │
│ unknowable)                       │                                            │
└───────────────────────────────────┴────────────────────────────────────────────┘

12. Safety, backup, rollback

- Before any change: a full backup, a SHA-256 manifest, and the git tag v3-live-pre0A
(WP-01).
- Pinned files are never edited. The list is in IMPLEMENTATION §0.3.
scripts/v4_check_pins.py verifies them.
- Where v4 may write:
  - cp4/
  - scripts/v4_*
  - tests/cp4/
  - configs/v4/
  - docs/v4/
  - data/v4/
  - backups/
  - the new raw-download folder data/raw/broadcasts/2026-11/
- v3 rollback: restore the two patched files from the backup (hash-verified).
- v4 promotion rollback: set configs/v4/live.json "primary": "v3". v3 keeps running
throughout.

13. Measurable deliverables

┌────────┬─────────────────┬────────────────────────────────────────────────────┐
│  Due   │   Deliverable   │                     Acceptance                     │
├────────┼─────────────────┼────────────────────────────────────────────────────┤
│ Dec 2, │ Backups, git    │ Manifest re-hash OK; --self-test and round-8       │
│  23:59 │ tag, 0A patch,  │ --check-feed pass; pre-G8 score recorded           │
│        │ G7 result       │                                                    │
├────────┼─────────────────┼────────────────────────────────────────────────────┤
│ Dec 3, │ E0, E-ENC, B0,  │ Exact hits; ablation table with CIs; benchmark     │
│  07:15 │ data v1         │ report with chosen budget and workload table;      │
│        │                 │ split manifest hash                                │
├────────┼─────────────────┼────────────────────────────────────────────────────┤
│ Dec 4, │ S1 features +   │ Determinism hash equality; S1 report (DSC,         │
│  07:15 │ first models    │ V1-CACHED, V1-DET, 3 families); G1 decision        │
│        │                 │ recorded                                           │
├────────┼─────────────────┼────────────────────────────────────────────────────┤
│ Dec 5  │ v4.0.0-rc +     │ data/v4/reports/gate_G3_2026-12-05.md with every   │
│        │ gate report     │ §5.3 criterion and its CI                          │
├────────┼─────────────────┼────────────────────────────────────────────────────┤
│        │ Optional        │                                                    │
│ Dec 9  │ v4.1.0-rc;      │ Gate report B; ops report if promoted              │
│        │ promotion       │                                                    │
│        │ decision        │                                                    │
├────────┼─────────────────┼────────────────────────────────────────────────────┤
│ Dec    │ Prospective     │ Per-game and cumulative top-1/LL with Wilson CIs;  │
│ 12+    │ report per      │ V3-LIVE strict scores                              │
│        │ version         │                                                    │
└────────┴─────────────────┴────────────────────────────────────────────────────┘
