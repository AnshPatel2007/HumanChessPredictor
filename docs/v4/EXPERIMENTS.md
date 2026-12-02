ChessPredictor v4: Experiments, Evaluation Protocol and Model Selection

1. Metrics

All metrics are computed over the full legal-move distribution P. Forced positions
are excluded unless stated otherwise.

┌──────────────────┬─────────────────────────────────────────────────────────────┐
│      Metric      │                         Definition                          │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ Top-k (k = 1, 3, │ 1[played move ∈ the k most probable moves]                  │
│  5, 10)          │                                                             │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ MRR              │ Mean of 1/rank(played)                                      │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ LL               │ Mean of −ln P(played), in nats                              │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ Brier            │ Mean of Σ_{m∈L} (P(m) − 1[m = y])²                          │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ ECE              │ 15 equal-mass bins on max-prob: Σ_b (n_b/n)·|acc_b −        │
│                  │ conf_b|. The reliability table is reported too              │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ Coverage         │ P(y ∈ C); also reports the number of positions where argmax │
│                  │  ∈ O                                                        │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ Fallback / skip  │ Positions where v4 fell back to DSC, or produced nothing    │
│ rate             │                                                             │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ Slices           │ Per player, per format, per category (§1.1), per split, per │
│                  │  in_dsc_window                                              │
├──────────────────┼─────────────────────────────────────────────────────────────┤
│ Live only        │ Latency p50/p95/p99, stale rate, memory                     │
└──────────────────┴─────────────────────────────────────────────────────────────┘

1.1 Pre-registered categories

All categories use only information available before the move.

┌───────────┬───────────────────┬────────────────────────────────────────────────┐
│    ID     │     Category      │                   Definition                   │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-FAM     │ Familiar opening  │ Mover reached this epd_key before (repertoire  │
│           │                   │ count_pos ≥ 1)                                 │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-BOOK    │ Elite book, first │ elite_count_pos ≥ 5 and player count_pos = 0   │
│           │  time             │                                                │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-UNSEEN  │ Unseen opening    │ Ply ≤ 30 and elite_count_pos < 5               │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-TACT    │ Tactical          │ Deep best − second best ≥ 150 cp, or es gap ≥  │
│           │                   │ 0.15                                           │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-QUIET   │ Quiet             │ ≥ 3 candidates within 25 cp, and none of the   │
│           │                   │ deep top-3 is a capture or check               │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│           │ Several           │                                                │
│ K-MULTI   │ reasonable        │ ≥ 2 candidates within 15 cp                    │
│           │ choices           │                                                │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-OPEN    │ Opening phase     │ Ply < 20                                       │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-MID     │ Middlegame        │ Ply 20–59                                      │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-LATE    │ Late              │ Ply ≥ 60                                       │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-END     │ Endgame           │ Non-pawn material ≤ 26                         │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-TIME    │ Time pressure     │ Mover clock ≤ 300 s and moves_to_control ≥ 5   │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-DSCHI   │ DSC confident     │ DSC max-p ≥ 0.9                                │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-DSCLO   │ DSC uncertain     │ DSC max-p < 0.5                                │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-AGREE   │ DSC#1 = deep SF#1 │                                                │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-DISAG   │ DSC#1 ≠ deep SF#1 │                                                │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-MUSTWIN │ Must win          │ Target only: trailing in the match             │
├───────────┼───────────────────┼────────────────────────────────────────────────┤
│ K-FORCED  │ Forced (one legal │ Excluded; count reported                       │
│           │  move)            │                                                │
└───────────┴───────────────────┴────────────────────────────────────────────────┘

2. Denominators, model identities, comparison rules

2.1 Denominators

- Headline: non-forced positions of the stated split and format.
- Legacy reproduction: RECENT with denominator 5,334. This includes 14 forced
positions and 131 Armageddon positions.
- TGT-DEV-C, the standard corrected target dev set: RECENT minus the 3 Armageddon
games, minus forced positions, minus any other non-classical game found in WP-08.
Report its n.
- Every table states n, the number of clusters and the exclusions.

2.2 Model identities

Each model is named together with its engine configuration.

┌───────────────┬─────────────────────────────────────────────────────────────────┐
│     Name      │                           Definition                            │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ DSC           │ DSC-150M, history mode, precision from E2                       │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ SF-50k-cached │ Cached v3 Stockfish rank-1 move                                 │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ V1-CACHED     │ Frozen V1 on the cached features (SF19 50k MPV5, Threads 4,     │
│               │ Hash 256 persistent)                                            │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ V1-DET        │ Frozen V1 on deterministic features (SF19 50k MPV5, Threads 1,  │
│               │ Hash 256, cleared per position)                                 │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ V1-SHARED     │ V1-DET without player-specific terms; the only V1 definable on  │
│               │ population data                                                 │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ V3-LIVE       │ The deployed system's committed live predictions, under the     │
│               │ strict rule (§2.4)                                              │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ v4.x.y-stage  │ Per its model card (feature_cfg_hash)                           │
└───────────────┴─────────────────────────────────────────────────────────────────┘

2.3 Pairing and missing data

- Comparisons use identical positions, the intersection of positions where both
models have status ok (available-case).
- If either model has missing or fallback positions, also report
intention-to-predict: a missing prediction counts as a miss, and its LL is the
fallback model's LL (DSC), as in live use.
- Never compare numbers computed on different position sets.

2.4 Strict prospective rule

A live prediction for ply k of game g is prospective only if all three hold:
1. Its committed_at precedes the observed_at of ply k+1.
2. No position newer than k had been observed at commit time.
3. Its model version was frozen before the game started.

Everything else is stale: excluded from scoring and counted.

Per source:
- v3, Games 8–14: (1) and (2) come from the sidecar observation records and v3's
journal commit timestamps.
- v3, Games 1–7: labelled legacy-unverified. Reported separately and never pooled
with strict results.
- Frozen-before-game offline scoring (§4.3): eligible positions use only each
  pre-move prefix with the complete pipeline committed before the game. It is
  labelled prospective-offline and reported separately from live commits.

2.5 Candidate coverage

Every v4 report states:
- coverage;
- misses caused by y ∉ C;
- the pruning bound (§ARCHITECTURE 6.4).

3. Datasets and splits (manifest splits_v1, frozen in WP-08)

Population sets (both players ≥ 2400, OTB or unknown venue, standard; excluding G&S
and WCC games):

┌─────────────────┬─────────────────────────┬─────────────────────────┬──────────┐
│      Split      │       Definition        │         Status          │ Cluster  │
│                 │                         │                         │   unit   │
├─────────────────┼─────────────────────────┼─────────────────────────┼──────────┤
│ POP-TRAIN       │ event_month             │ Open                    │ Event    │
│                 │ 2020-01..2026-06        │                         │          │
├─────────────────┼─────────────────────────┼─────────────────────────┼──────────┤
│ POP-VAL         │ event_month             │ Open (selection, early  │ Event    │
│                 │ 2026-07..2026-08        │ stopping, calibration)  │          │
├─────────────────┼─────────────────────────┼─────────────────────────┼──────────┤
│                 │ event_month             │                         │          │
│ POSTWIN-DEV     │ 2026-09..2026-11, h <   │ Open (E1, development)  │ Event    │
│                 │ 20                      │                         │          │
├─────────────────┼─────────────────────────┼─────────────────────────┼──────────┤
│ POSTWIN-RESERVE │ Same months, 20 ≤ h <   │ Sealed; used only if    │ Event    │
│                 │ 40                      │ the E1 action triggers  │          │
├─────────────────┼─────────────────────────┼─────────────────────────┼──────────┤
│ POP-TEST-A      │ Same months, 40 ≤ h <   │ Sealed; one look per    │ Event    │
│                 │ 70                      │ lineage                 │          │
├─────────────────┼─────────────────────────┼─────────────────────────┼──────────┤
│ POP-TEST-B      │ Same months, 70 ≤ h <   │ Sealed; reserved for a  │ Event    │
│                 │ 100                     │ second lineage          │          │
└─────────────────┴─────────────────────────┴─────────────────────────┴──────────┘

Target sets (G&S games, Lichess sources only, identity fide_id or name_strict):

┌───────────────┬─────────────────────────────┬───────────────────────┬─────────┐
│     Split     │         Definition          │        Status         │ Cluster │
│               │                             │                       │   unit  │
├───────────────┼─────────────────────────────┼───────────────────────┼─────────┤
│ TGT-TRAIN     │ date ≤ 2025-06-30, all      │ Open                  │ Game    │
│               │ formats (format token)      │                       │         │
├───────────────┼─────────────────────────────┼───────────────────────┼─────────┤
│               │ Classical,                  │ Open (personalization │         │
│ TGT-VAL       │ 2025-07-01..2025-12-31      │  HPs, target          │ Game    │
│               │                             │ temperature)          │         │
├───────────────┼─────────────────────────────┼───────────────────────┼─────────┤
│ TGT-DEV /     │ The 107 RECENT games,       │ Inspected; secondary; │         │
│ TGT-DEV-C     │ corrected                   │  ≤ 3 pre-registered   │ Game    │
│               │                             │ looks                 │         │
├───────────────┼─────────────────────────────┼───────────────────────┼─────────┤
│               │ Classical,                  │ Sealed. If < 20       │         │
│ TGT-TEST      │ 2026-01-01..2026-11-23, not │ games: "underpowered, │ Game    │
│               │  in RECENT                  │  report only"         │         │
├───────────────┼─────────────────────────────┼───────────────────────┼─────────┤
│ TGT-OTHERFMT  │ Rapid/blitz                 │ Exploratory (E16)     │ Game    │
│               │ 2025-07..2026-11            │                       │         │
└───────────────┴─────────────────────────────┴───────────────────────┴─────────┘

Match and excluded sets:

┌─────────────────┬──────────────────────────────────┬───────────────────────────┐
│      Split      │            Definition            │          Status           │
├─────────────────┼──────────────────────────────────┼───────────────────────────┤
│ WCC-RETRO       │ WCC Games 1–7                    │ Inspected; report only    │
├─────────────────┼──────────────────────────────────┼───────────────────────────┤
│ WCC-PROSPECTIVE │ Games 8–14 + tiebreaks           │ Per version; monitoring   │
│                 │                                  │ only                      │
├─────────────────┼──────────────────────────────────┼───────────────────────────┤
│ QUARANTINE-TWIC │ Games found only in TWIC         │ Unused until permission   │
├─────────────────┼──────────────────────────────────┼───────────────────────────┤
│ BUFFER          │ Date-uncertain games near a      │ Excluded                  │
│                 │ boundary                         │                           │
└─────────────────┴──────────────────────────────────┴───────────────────────────┘

Rules:
- POSTWIN partition: h = int(sha256("cp4-split-v1|" + event_key).hexdigest()[:8], 16)
mod 100.
- Population guard: a game whose |PGN date − dump month| > 31 days goes to BUFFER
when event_month ≥ 2026-07.
- Target guard: a date_uncertain game within ±14 days of a split boundary goes to
BUFFER.
- Expected sizes. Population sets are large in games. Engine compute limits the
sampled positions:
  - POP-VAL: 10k (+10k)
  - POSTWIN-DEV: 10k
  - each TEST: 20k
- TGT-TEST may be small, because TWIC is excluded. That is acceptable.

4. Statistical protocol

4.1 Bootstrap

- Paired cluster bootstrap with percentile 95% CIs.
- Resamples: B = 10,000 for reported results, 2,000 for quick development checks.
- Clusters: games for target sets, events for population sets. A game-cluster
sensitivity analysis is reported too.
- Implementation: resample clusters with replacement, then recompute the metric
difference over the pooled positions.

4.2 Seeds and ensembles

- Every configuration runs 3 seeds and is reported as mean ± sd.
- The frozen model is the 3-seed logit ensemble (pre-registered).

4.3 Prospective evaluation without live infrastructure

1. Before each game, commit the complete prediction-pipeline freeze and record its
   commit and hash in the chained ledger. Include source and preprocessing, model
   weights, calibration, engine and DSC configurations, and all repertoire and data
   inputs with their hashes.
2. After the game, run v4_score_prospective.py on the final PGN.
3. Report per version and per game, plus a cumulative figure with a Wilson CI.
4. Report Δ vs V3-LIVE (strict) and vs V1-DET on identical positions.

Versions are never pooled.

4.4 Multiplicity

- The confirmatory family per look:
  - C1: POP-TEST top-1 vs DSC;
  - C2: target-pooled top-1 vs V1-CACHED;
  - C3: personalization specificity (OWN − SWAP LL), if pre-registered.
- The family is Holm-corrected at α = 0.05.
- Everything else is exploratory and labelled as such.

4.5 Sequential looks and lineages

- A lineage is a set of models with the same architecture family and training-data
definition, differing only by hyper-parameters.
- Each sealed evaluation split allows one confirmatory use across all lineages.
  A second lineage may use an untouched split. A new lineage alone cannot reopen
  TGT-TEST or any other consumed split.
- POP-TEST-B is reserved for a materially changed second lineage. Its change log must
be written before the look, and the person writing it may only have seen the
aggregate gate report of look A.
- Once A and B are consumed:
  a. The 2026-12 dump (available about 2027-01-01) is split by the same rules into
POP-TEST-C.
  b. That split is defined in splits_v2 before any data from it is read.
- Never redefine, shrink or re-partition a sealed set after any of its results has
been seen.
- Report inspected, independent and prospective measurements separately. A pooled
  number that includes inspected games has a mixed designation. An empty target
  test set cannot support an independent target claim.

4.6 DSC pretraining overlap

- Every population metric is also reported split by in_dsc_window.
- E1 decides the pre-registered mitigation.

4.7 Chronology

- Guard bands apply as in §3.
- A sensitivity analysis excludes date_uncertain games.
- Repertoire features use only strictly earlier dates (ARCHITECTURE §7.6).

4.8 Power guide

- The paired SE of Δ top-1 ≈ √(d/n)·1.2, where d is the discordance rate and 1.2 is
the cluster inflation.
- For n = 20k and d = 0.15, SE ≈ 0.33 pp.
- For TGT-DEV-C (n ≈ 5.2k, d ≈ 0.10), SE ≈ 0.53 pp, so a 95% CI of about ±1 pp.
Target-only differences under about 1 pp are not resolvable on TGT-DEV alone.

5. Selection rules (top-1 primary; LL and ECE are constraints)

5.1 Development comparisons between A and B

The equivalence margin is ε = max(0.15 pp, sd across seeds). LL is always measured
after temperature calibration.

┌──────┬──────────────────────────┬──────────────────────────────────────────────┐
│ Rule │        Condition         │                   Decision                   │
├──────┼──────────────────────────┼──────────────────────────────────────────────┤
│      │ mean Δtop-1(A−B) ≥ ε,    │                                              │
│ T1   │ LL_cal(A) ≤ LL_cal(B) +  │ Prefer A                                     │
│      │ 0.005, ECE_cal(A) ≤ 0.02 │                                              │
├──────┼──────────────────────────┼──────────────────────────────────────────────┤
│      │                          │ Prefer the one with lower LL_cal, if the gap │
│ T2   │ |Δtop-1| < ε             │  is ≥ 0.003. Otherwise prefer the simpler /  │
│      │                          │ cheaper one                                  │
├──────┼──────────────────────────┼──────────────────────────────────────────────┤
│ T3   │ Δtop-1(A−B) ≤ −ε         │ Never prefer A, whatever its LL              │
├──────┼──────────────────────────┼──────────────────────────────────────────────┤
│      │ A wins top-1 but         │ Investigate over-sharpening (per-category    │
│ T4   │ LL_cal(A) > LL_cal(B) +  │ reliability). A may be chosen only after the │
│      │ 0.005                    │  constraint holds, e.g. via the calibration  │
│      │                          │ fix or regularisation                        │
└──────┴──────────────────────────┴──────────────────────────────────────────────┘

Fit temperature after expanding OTHER into legal-move logits. Positive scaling
then preserves the full legal-move argmax under T1–T4.

5.2 Checkpoint and hyper-parameter selection

- Choose the highest POP-VAL top-1 subject to LL_cal ≤ min LL_cal + 0.005.
- Search at most 30 random configurations per family, and log all of them.

5.3 Confirmatory criteria (gate G3)

All must hold, on the pre-registered sets.

┌──────────────────────────────┬─────────────────────────────────────────────────┐
│              #               │                    Criterion                    │
├──────────────────────────────┼─────────────────────────────────────────────────┤
│                              │ Leakage, determinism and journal tests pass.    │
│ K1 Integrity                 │ The model is rebuildable from the manifests and │
│                              │  hashes. The prereg was committed before the    │
│                              │ look; the ledger is clean                       │
├──────────────────────────────┼─────────────────────────────────────────────────┤
│ K2 Population (POP-TEST-A,   │ Δtop-1 vs DSC ≥ +2.5 pp (point estimate), and   │
│ or B for lineage 2;          │ Holm-adjusted 95% CI lower bound ≥ +1.0 pp. LL  │
│ classical, non-forced)       │ non-inferior: ΔLL CI upper < +0.005             │
├──────────────────────────────┼─────────────────────────────────────────────────┤
│ K3 Target (pooled TGT-DEV-C  │ Δtop-1 vs V1-CACHED ≥ +0.5 pp (point), CI lower │
│ ∪ TGT-TEST ∪ WCC-RETRO; the  │  ≥ −0.5 pp. Each player Δ ≥ −1.0 pp. ΔLL ≤ 0.   │
│ inspected parts are flagged) │ Results vs V1-DET and TGT-TEST alone are also   │
│                              │ reported                                        │
├──────────────────────────────┼─────────────────────────────────────────────────┤
│                              │ ECE ≤ 0.02 on population and ≤ 0.04 on target.  │
│ K4 Calibration               │ No reliability bin with ≥ 200 samples is off by │
│                              │  more than 5 pp                                 │
├──────────────────────────────┼─────────────────────────────────────────────────┤
│                              │ No §1.1 category is worse than V1-CACHED        │
│ K5 Category guard            │ (target pooled) by more than 2 pp with a CI     │
│                              │ excluding 0. None is worse than DSC             │
│                              │ (population) by more than 2 pp                  │
├──────────────────────────────┼─────────────────────────────────────────────────┤
│                              │ Replay soak: 2 replays of G1–7, zero crashes,   │
│ K6 Operational (live         │ p95 commit ≤ 5 s, clean journal audit. Plus ≥ 1 │
│ promotion only)              │  incident-free live shadow game. Stale rate     │
│                              │ reported                                        │
└──────────────────────────────┴─────────────────────────────────────────────────┘

Outcomes:
- PASS: K1–K5 hold, plus K6 for live use.
- CHALLENGER: K1 (and K6) hold, but accuracy is inconclusive. The model stays in
shadow / prospective scoring.
- DISCARD: integrity fails, or the model is significantly worse (CI upper < 0) on K2
or K3.

6. Gates and decision trees

G0 Baseline integrity.
- Pass: exact hits on RECENT (2,978 / 3,277 / 3,430) and 279/446 on WCC G1–6, and
V1-DET's two runs are identical.
- On a reproduction failure:
  a. Diff the per-position predictions against the stored files.
  b. Check the cache version, the denominator and the forced-position handling.
  c. If unresolved after 3 h, use the stored per-position predictions as V1-CACHED
and label everything "reproduction not exact".
- On a determinism failure, check: Threads, ucinewgame, nodes, the move history, DSC
precision.

G-B0 Feasibility. The decision rules are in §7 (B0). S1 must fit in one ≈ 9 h window.
If it does not, apply the reduction ladder in order, re-checking after each step:
1. per-candidate nodes 60k → 30k;
2. dsc_topk 12 → 8;
3. root nodes 250k → 100k;
4. S1 POP-TRAIN 20k → 15k.

Never drop POP-VAL below 8k, and always keep full target coverage.

G1 Small-scale signal. Measured on S1, with the best family's 3-seed mean, on POP-VAL
classical.

Outcome: PASS
Condition: Δtop-1 vs DSC ≥ +1.5 pp (CI lower > 0) and TGT-DEV-C Δ vs DSC ≥ +1.0 pp
Next step: WP-15
────────────────────────────────────────
Outcome: WEAK
Condition: +0.5 ≤ Δ < +1.5
Next step: Run D1–D7, fix, retrain once. If still weak, scale only if the E-LC
  slope ≥ +0.3 pp per doubling. Otherwise do an architecture review (LIN with deep
  features as a robust fallback; inspect the feature groups)
────────────────────────────────────────
Outcome: FAIL
Condition: Δ < +0.5
Next step: Stop scaling. Run D1–D7. Assume a bug until shown otherwise

Diagnostics D1–D7:
- D1: coverage ≥ 99%?
- D2: target alignment. Is the played move at the stored index, and is OTHER handled
correctly?
- D3: train/serve parity. Recompute 100 positions from scratch and compare.
- D4: the zero-init model equals DSC exactly.
- D5: leakage tests.
- D6: per-group ablations. NOENG should be about DSC + small.
- D7: the LIN model on the same features. If LIN beats the NN, the problem is
optimisation or capacity, not signal.

G2 Scaling (before each block). Continue only if both hold:
1. The last doubling gained ≥ +0.2 pp top-1 (seed mean), or the fitted curve acc(n) =
a − b·n^(−c) projects ≥ +0.3 pp for the next block.
2. Projected extraction time (B0 throughput × block size) + training fits before the
next decision date.

If not, stop scaling and move compute to the best lever in the E-ERR ranking.

G3 Confirmatory. The criteria are in §5.3.

┌─────────────────────┬──────────────────────────────────────────────────────────┐
│       Result        │                          Action                          │
├─────────────────────┼──────────────────────────────────────────────────────────┤
│ PASS                │ Eligible for G4                                          │
├─────────────────────┼──────────────────────────────────────────────────────────┤
│ Population pass,    │ Stays in shadow. Investigate on TGT-VAL/TGT-DEV only. A  │
│ target fail         │ new lineage may use POP-TEST-B on Dec 9                  │
├─────────────────────┼──────────────────────────────────────────────────────────┤
│ Population fail     │ No promotion this match. Research continues. TEST-B is   │
│                     │ reserved for a materially changed lineage                │
├─────────────────────┼──────────────────────────────────────────────────────────┤
│ Integrity fail      │ Discard and fix                                          │
└─────────────────────┴──────────────────────────────────────────────────────────┘

G4 Live promotion. All must hold:
- G3 PASS;
- K6;
- the rest day (Dec 5 or Dec 9);
- the owner is informed.

Rollback is by flag. v3 keeps running.

G5 Personalization claim. For at least one player, on TGT-DEV-C ∪ TGT-TEST,
pre-registered:
- OWN beats ZERO, SWAP and RANDOM-ID on LL, with Holm-adjusted CI < 0;
- top-1 is non-inferior (Δ ≥ −0.2 pp).

Also report SHUFFLED-TRAIN and RATING-ONLY. If G5 fails, report "individual
preferences not detected at this power", together with the minimum detectable effect.

G6 Prospective monitor. If v4 trails V3-LIVE (strict) by more than 5 pp after at
least 150 positions:
- write an investigation note (features, parity, drift);
- never retune mid-match.

A CUSUM on rolling LL against the model's expected LL (its own entropy) also raises
alarms. Alarms trigger notes only.

G7 Post-match. Pick the next lever by its expected Δtop-1 per cost from E-ERR (§9).

7. Experiment matrix

Priorities:
- P0: first batch, Dec 2–4.
- P1: Dec 4–9.
- P2 / P3: post-match, or if time allows.

Benchmark B0 (P0)

ID: B0.1
What: Engine worker scaling W ∈ {1, 2, 4, 6, 8, 10, 12, 14, 16} with the default
  recipe
Decision rule: W* = argmax sustained positions/s with W ≤ 14. If two values are
  within 5%, take the smaller
────────────────────────────────────────
ID: B0.2
What: 30-min sustained run at W*
Decision rule: Report θ = throttle loss. If θ > 15%, also test W* − 2 and use the
  better sustained rate
────────────────────────────────────────
ID: B0.3
What: Budget grid: root {50k, 100k, 250k, 500k, 1M} × MPV {1, 5}; per-candidate
  {30k, 60k, 100k, 200k}; dsc_topk {8, 12, 16}
Decision rule: Reference: 1M nodes per candidate on 200 positions. Fidelity: median
  Spearman ρ of candidate es, best-move agreement, mean |Δes|, Jaccard of the
  within-25cp sets. Choose the cheapest recipe with ρ ≥ 0.85, agreement ≥ 85%, mean
  |Δes| ≤ 0.03. If none qualifies, take the best fidelity per cost that fits G-B0.
  dsc_topk 12 is the default unless 12 costs > 40% more than 8 for < 0.3 pp
  coverage gain
────────────────────────────────────────
ID: B0.4
What: DSC batch {32…512} × {fp32, bf16, fp16}
Decision rule: Largest batch with peak VRAM ≤ 3 GB. Precision from E2
────────────────────────────────────────
ID: B0.5
What: Storage (bytes per position, raw and tensors)
Decision rule: Project disk use. Must be < 30 GB at 500k
────────────────────────────────────────
ID: B0.6
What: Live latency with a simulated v3 load, W_live ∈ {1, 2, 4, 6}
Decision rule: Smallest W_live with p95 ≤ 3 s, keeping 2 s of headroom against the
  5 s K6 limit

Workload formula. For a block of N positions:

T(N) = N · c̄/ (R(W*)·(1 − θ))

- c̄= mean nodes per position for the chosen recipe;
- R = measured aggregate nodes/s.

Report T for 20k, 50k, 100k, 250k and 500k, and for each evaluation set.

Experiments

Baselines and checks:

ID: E0
Pri: P0
Hypothesis / experiment: Harness reproduces v3
Baseline: Reported hits
Data: RECENT, WCC G1–6
Primary metric: Hits
Decision rule: Exact (G0)
────────────────────────────────────────
ID: E0b
Pri: P0
Hypothesis / experiment: Category breakdown of current errors (dev done; add WCC
  G1–7 and engine-gap categories)
Baseline: —
Data: RECENT, WCC
Primary metric: Top-1 by slice
Decision rule: Informs priorities
────────────────────────────────────────
ID: E0c
Pri: P0
Hypothesis / experiment: V1-DET is deterministic; quantify V1-DET vs V1-CACHED
Baseline: V1-CACHED
Data: RECENT, WCC
Primary metric: Hits, Δ CI
Decision rule: Identical hashes
────────────────────────────────────────
ID: E-ENC
Pri: P0
Hypothesis / experiment: The unlisted-move encoding hurts V1
Baseline: ENC-0
Data: Train HIST; eval RECENT (+ WCC report)
Primary metric: Δtop-1, ΔLL
Decision rule: Informational; documents the size of defect #4
────────────────────────────────────────
ID: E1
Pri: P0
Hypothesis / experiment: DSC is inflated on in-window positions
Baseline: —
Data: DSC only: POP-VAL (in), 2025-H2 POP sample (in), POSTWIN-DEV (post); 10k
  each, reweighted to common Elo bins (2400/2500/2600/2700+) × ply buckets
Primary metric: Top-1, LL
Decision rule: Gap (in − post) > 1.0 pp with CI excluding 0 → pre-registered
  action: add in_dsc_window (already a context feature) and unseal POSTWIN-RESERVE
  for training (weight 3). Validate on POSTWIN-DEV only. Otherwise no action
────────────────────────────────────────
ID: E2
Pri: P0
Hypothesis / experiment: bf16 / fp16 DSC matches fp32
Baseline: fp32
Data: 10k
Primary metric: Agreement
Decision rule: ≥ 99.5% top-1 agreement and mean |Δlogp|(top-12) ≤ 0.01
────────────────────────────────────────
ID: E3
Pri: P1
Hypothesis / experiment: More engine budget increases re-ranker top-1
Baseline: B0 choice
Data: S2, 2–3 budgets on the same positions
Primary metric: Top-1
Decision rule: Knee of top-1 per CPU-hour (T rules)

Re-ranker design:

ID: E4a
Pri: P0
Hypothesis / experiment: Family: LIN vs MLP vs SET
Baseline: DSC, V1-SHARED
Data: S1 → POP-VAL
Primary metric: Top-1 (LL/ECE constraints)
Decision rule: T rules
────────────────────────────────────────
ID: E4b
Pri: P2
Hypothesis / experiment: DSC final-layer from/to vectors as candidate inputs
Baseline: E4a best
Data: ≥ S2
Primary metric: Top-1
Decision rule: ≥ +0.3 pp
────────────────────────────────────────
ID: E4c
Pri: P2
Hypothesis / experiment: Objective: CE vs CE + 0.2·top-1 margin hinge vs
  game-weighted CE
Baseline: E4a best
Data: ≥ S2
Primary metric: Top-1
Decision rule: Hinge kept only if top-1 rises and ECE_cal ≤ 0.02
────────────────────────────────────────
ID: E5
Pri: P1
Hypothesis / experiment: Training population: Elo ≥ 2400 / 2550 / 2650;
  classical-only vs + rapid/blitz (format token)
Baseline: E4a best
Data: POP-VAL 2700+ slice and overall
Primary metric: Top-1
Decision rule: T rules, on the 2700+ slice first
────────────────────────────────────────
ID: E6a
Pri: P0
Hypothesis / experiment: Engine influence: NOENG / SHALLOW / DEEP / FULL / GATED
  (below)
Baseline: DSC
Data: S1
Primary metric: Top-1 overall and per category
Decision rule: T rules overall. Category guard: if FULL < NOENG by > 1 pp (CI ≠ 0)
  in a category, prefer GATED and re-check
────────────────────────────────────────
ID: E6b
Pri: P1
Hypothesis / experiment: E6a at scale, per category (quiet, opening/prep, tactical,
  endgame, multi-choice)
Baseline: E6a
Data: S2/S3
Primary metric: Top-1 by category, engine influence
Decision rule: Choose the per-slice best through gating
────────────────────────────────────────
ID: E7
Pri: P1
Hypothesis / experiment: Context features: Elo×engine, clock budget, eval state,
  match situation
Baseline: E4 best
Data: POP-VAL
Primary metric: Δtop-1 (LL secondary)
Decision rule: Keep a group if Δtop-1 ≥ 0 and ΔLL CI < 0, or if Δtop-1 ≥ ε
────────────────────────────────────────
ID: E8
Pri: P2
Hypothesis / experiment: DSC ensemble (150M + 150M-FEN + 79M) and mirror TTA
Baseline: DSC
Data: POP-VAL
Primary metric: Top-1
Decision rule: ≥ +0.2 pp

Personalization and context:

ID: E9
Pri: P1
Hypothesis / experiment: Individual preferences: embeddings (8/16/32) + FiLM +
  style β/δ; shrinkage sweep; recency half-life 1/2/4 years
Baseline: SHARED + all §ARCH 7.5 controls
Data: Select on TGT-VAL; report on TGT-DEV-C (+ TGT-TEST at G3)
Primary metric: Top-1 and LL per player; specificity
Decision rule: G5
────────────────────────────────────────
ID: E10
Pri: P1
Hypothesis / experiment: Repertoire memory (player / elite / match book)
Baseline: E9
Data: TGT-VAL, WCC-RETRO
Primary metric: Top-1 in K-FAM/K-BOOK
Decision rule: Δ ≥ 0 overall, with a gain in-book
────────────────────────────────────────
ID: E11
Pri: P2
Hypothesis / experiment: Must-win × simplification interaction
Baseline: E7
Data: POP matches with standings, WCC
Primary metric: LL in must-win slices
Decision rule: CI < 0
────────────────────────────────────────
ID: E12
Pri: P2
Hypothesis / experiment: Think-time conditioning
Baseline: E4
Data: POP classical with clocks
Primary metric: LL@t, top-1@t
Decision rule: LL CI < 0 at t ≥ 60 s; display-only
────────────────────────────────────────
ID: E13
Pri: P2
Hypothesis / experiment: Online Bayesian updates (prequential G&S 2025–26 replay)
Baseline: Frozen
Data: TGT
Primary metric: ΔLL, Δtop-1
Decision rule: ΔLL CI < 0 and Δtop-1 ≥ 0
────────────────────────────────────────
ID: E14
Pri: P3
Hypothesis / experiment: DSC LoRA + player conditioning
Baseline: Best Phase-5 model
Data: TGT-VAL/TEST, POP
Primary metric: Top-1
Decision rule: ≥ +0.5 pp, CI > 0
────────────────────────────────────────
ID: E15
Pri: P3
Hypothesis / experiment: kNN retrieval on DSC embeddings
Baseline: E10
Data: TGT-VAL
Primary metric: Top-1
Decision rule: CI > 0
────────────────────────────────────────
ID: E16
Pri: P2
Hypothesis / experiment: Rapid/blitz transfer to classical
Baseline: E9
Data: TGT-VAL
Primary metric: Top-1, LL
Decision rule: LL CI < 0 and top-1 ≥ 0

Diagnostics and research:

ID: E17
Pri: P1
Hypothesis / experiment: Diagnostics (not ceilings): repeated-position consistency;
  calibrated E[max p]; oracle headrooms (§9)
Baseline: —
Data: All open sets
Primary metric: —
Decision rule: Reported
────────────────────────────────────────
ID: E18
Pri: P3
Hypothesis / experiment: External sanity baseline (HumanFish), only if its source
  is located; isolated folder; untrusted code
Baseline: Ours
Data: POSTWIN-DEV
Primary metric: Top-1
Decision rule: If ours is worse, investigate
────────────────────────────────────────
ID: E19
Pri: P3
Hypothesis / experiment: Lc0 features (new dependency; licence check)
Baseline: E-best
Data: POP-VAL
Primary metric: Top-1
Decision rule: ≥ +0.2 pp
────────────────────────────────────────
ID: E20
Pri: P3
Hypothesis / experiment: Stronger base policy: DSC elite-OTB fine-tune (LoRA or
  partial), or ensemble with Maia-3
Baseline: DSC
Data: POP-VAL
Primary metric: Top-1
Decision rule: ≥ +0.5 pp over DSC as a base, then re-ranker on top
────────────────────────────────────────
ID: E-LC
Pri: P0
Hypothesis / experiment: Learning curves {2.5k, 5k, 10k, 20k, …} per family
Baseline: —
Data: POP-VAL
Primary metric: Top-1
Decision rule: Feeds G2
────────────────────────────────────────
ID: E-ERR
Pri: P0
Hypothesis / experiment: Error analysis after each milestone
Baseline: —
Data: POP-VAL, TGT-DEV-C
Primary metric: —
Decision rule: Ranked lever list
────────────────────────────────────────
ID: E-EXPL
Pri: P3
Hypothesis / experiment: Explanation faithfulness: removing the cited group moves
  the logit as stated
Baseline: —
Data: POP-VAL
Primary metric: Agreement
Decision rule: Quality

E6a variants (feature groups as in ARCHITECTURE §6.2):

┌─────────┬───────────────────────────────────────────────────────────────────────┐
│ Variant │                            Feature groups                             │
├─────────┼───────────────────────────────────────────────────────────────────────┤
│ NOENG   │ H, M, R and the non-engine context (engine-derived context removed)   │
├─────────┼───────────────────────────────────────────────────────────────────────┤
│ SHALLOW │ Adds ES and the shallow-only context                                  │
├─────────┼───────────────────────────────────────────────────────────────────────┤
│ DEEP    │ Adds ED, ER, EX (no ES)                                               │
├─────────┼───────────────────────────────────────────────────────────────────────┤
│ FULL    │ All groups                                                            │
├─────────┼───────────────────────────────────────────────────────────────────────┤
│ GATED   │ FULL, with every engine-group embedding multiplied by g(c) = σ(w_gᵀc) │
└─────────┴───────────────────────────────────────────────────────────────────────┘

Engine influence is reported as the mean KL(P_variant ‖ P_NOENG) per category.

8. First batch (exact sequence; deliverables)

#: FB-1
Step: E0 reproduction
WP: 06
Command (sketch): scripts\v4_reproduce_v3.py
Deliverable / expected: E0_*.md: exact hits
────────────────────────────────────────
#: FB-2
Step: E0c V1-DET ×2
WP: 06
Command (sketch): scripts\v4_reproduce_v3.py --v1-det --repeat 2
Deliverable / expected: Identical hashes; Δ vs cached with CI
────────────────────────────────────────
#: FB-3
Step: E-ENC
WP: 07
Command (sketch): scripts\v4_exp_enc.py
Deliverable / expected: ENC-0 reproduces V1; ENC-1/2 Δ with CIs
────────────────────────────────────────
#: FB-4
Step: B0
WP: 09
Command (sketch): scripts\v4_benchmark.py make-sample; sf-scaling; sf-sustained;
  sf-budget; dsc; storage; live-latency; report
Deliverable / expected: B0_benchmark_*.md, chosen configs, workload table
────────────────────────────────────────
#: FB-5
Step: E2
WP: 11
Command (sketch): scripts\v4_exp_dsc_precision.py --n 10000
Deliverable / expected: Precision decision
────────────────────────────────────────
#: FB-6
Step: E1
WP: 11
Command (sketch): scripts\v4_exp_e1.py
Deliverable / expected: Gap with CI; action yes/no
────────────────────────────────────────
#: FB-7
Step: S1 extraction + assembly
WP: 10, 12
Command (sketch): scripts\v4_extract_features.py --plan S1 --resume, then
  scripts\v4_assemble.py
Deliverable / expected: Determinism OK; coverage ≥ 99%
────────────────────────────────────────
#: FB-8
Step: S1 baselines
WP: 14
Command (sketch): scripts\v4_evaluate.py --model dsc/v1_cached/v1_det/v1_shared
  --split POP-VAL,POSTWIN-DEV,TGT-DEV-C,WCC-RETRO
Deliverable / expected: Baseline table
────────────────────────────────────────
#: FB-9
Step: E4a + E6a + E-LC
WP: 14
Command (sketch): scripts\v4_train.py grid: 3 families × 3 seeds; 5 engine variants
  × {MLP, SET} × 3 seeds; LC subsets × {MLP, SET}
Deliverable / expected: S1_*.md with T-rule decisions, per-category tables, curve
  fit
────────────────────────────────────────
#: FB-10
Step: E0b-ext + E-ERR(S1) + G1
WP: 14
Command (sketch): scripts\v4_error_analysis.py --model <best>
Deliverable / expected: G1 decision in PROGRESS.md

Pre-registered expectations. These are hypotheses, not targets:
- The S1 best gains +2 to +4 pp over DSC on POP-VAL.
- The variant order is FULL ≥ GATED > DEEP > SHALLOW > NOENG ≈ DSC + 0.3–1 pp.
- In K-OPEN, NOENG may tie or beat FULL; this is why GATED exists.
- TGT-DEV-C vs V1-CACHED at S1: −1 to +1 pp, i.e. inconclusive.

9. Error analysis, diagnostics, escalation

9.1 E-ERR (after S1, each block, G3 and post-match)

1. Top-1 by category, for the model and all baselines.
2. Miss decomposition:
   - y ∉ C;
   - y = DSC#1;
   - y = deep SF#1;
   - y = both;
   - neither.
3. Rank distribution of y.
4. Calibration by category.
5. Learning-curve fits per family (bootstrap over seeds), with projected gains at 2×
and 10× data.
6. Oracle headrooms. These are diagnostics only and are never reported as
performance:
   - oracle switch: per position, the best of the model / DSC / deep SF;
   - oracle gate: the best per-category variant;
   - oracle think-time: the true think time as a feature;
   - oracle identity: a player model fitted on the evaluation set.
7. A ranked lever table: expected Δtop-1, cost (CPU-h, GPU-h, engineering-h),
confidence.

Rule: do the highest expected gain per cost that fits the time window.

9.2 Ceiling policy

- Self-consistency and calibrated E[max p] are reported as diagnostics. Neither caps
targets.
- Continue escalating while any lever's projected gain is ≥ 0.3 pp at an affordable
cost.

9.3 Escalation ladder

┌───────────────────────────┬───────────────────────────────────┬───────────────┐
│           Lever           │          When it applies          │     Notes     │
├───────────────────────────┼───────────────────────────────────┼───────────────┤
│ L1 More data              │ Curve slope ≥ 0.2 pp per doubling │               │
├───────────────────────────┼───────────────────────────────────┼───────────────┤
│ L2 More engine budget     │ Misses concentrated in K-TACT or  │               │
│ (E3)                      │ only-move                         │               │
├───────────────────────────┼───────────────────────────────────┼───────────────┤
│                           │ Misses concentrated in K-QUIET /  │               │
│ L3 Representations (E4b)  │ K-MULTI with a small NOENG→FULL   │               │
│                           │ gap                               │               │
├───────────────────────────┼───────────────────────────────────┼───────────────┤
│ L4 Stronger base (E20,    │ y is often DSC#2–#5 with low      │               │
│ E8)                       │ regret                            │               │
├───────────────────────────┼───────────────────────────────────┼───────────────┤
│ L5 Personalization depth  │ Specificity is positive           │               │
│ (E9 variants, E14)        │                                   │               │
├───────────────────────────┼───────────────────────────────────┼───────────────┤
│ L6 Cloud compute (100–500 │                                   │ Owner         │
│  GPU-h)                   │ Larger or elite-tuned human model │ approval      │
│                           │                                   │ required      │
└───────────────────────────┴───────────────────────────────────┴───────────────┘

9.4 Phase 7 list (post-match)

- 7a: full name-only recovery, plus TWIC back issues only with permission. Retrain;
gate on TGT-VAL.
- 7b: think time (E12).
- 7c: online learning (E13).
- 7d: LoRA (E14).
- 7e: kNN retrieval (E15).
- 7f: ensemble and TTA (E8).
- 7g: explanation audit (E-EXPL).
- 7h: Lc0 features (E19).

10. Report template (every experiment)

Header:
- experiment ID, UTC date;
- model ids and stages;
- code commit;
- split manifest sha;
- sample manifest sha;
- feature_cfg_hash;
- seeds;
- inspection status of every split used.

Body:
1. A metrics table with CIs, n and number of clusters.
2. Paired comparisons.
3. Per-player and per-category tables.
4. Coverage.
5. The decision under the pre-registered rule, quoting the rule.
6. Deviations from the plan.
7. Next action.

Files:
- data/v4/reports/<ID>_<UTCts>.md and .json.
- A one-line entry in the PROGRESS.md results log.
