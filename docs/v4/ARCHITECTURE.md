ChessPredictor v4: Architecture and Technical Specification

1. Overview

Lichess broadcast (final PGN offline / stream live)
   └─► Position builder (full move stack, %clk only; all other comments stripped)
         ├─► DSC-150M (history mode, real Elo, classical|rapid|blitz, FIDE, OTB) ─►
p_DSC(m) for all legal m, WDL
         ├─► Stockfish 19, deterministic (1 thread, hash cleared per search, fixed
budgets)
         │     A: depth-6 MultiPV-5 (shallow) · B: root N_root nodes MultiPV-5 · C:
per-candidate N_c nodes searchmoves m
         └─► Context: Elo pair, format, ply, material/phase, eval state, clocks,
budget to control, last think times,
               match situation, repertoire memory (strictly pre-game)
   ▼
Candidate set C = DSC top-K ∪ shallow top-5 ∪ root top-5 ∪ {p_DSC ≥ 0.01} (cap 24) +
OTHER bucket (O = L \ C)
   ▼
Re-ranker (zero-initialised residual on log p_DSC; families LIN / MLP / SET) + player
embedding e_p (0 = population)
   ▼
Expand OTHER with the DSC prior ─► temperature (per format) over all legal moves
─► commit / score
   ▼ (post-match research) think-time conditioning; Bayesian online updates of e_p

2. Configuration and hashing

- Config files. All configs are JSON in configs/v4/:
  - engine_budget.json
  - dsc.json
  - features.json
  - splits.json
  - schedule.json
  - match_state.json
  - live.json
- feature_cfg_hash is the sha256 of the canonical JSON of:
  - engine_budget.json, dsc.json and features.json;
  - the Stockfish binary sha256;
  - the DSC weights sha256;
  - the string cp4.features + CP4_VERSION.
- Every feature shard, tensor folder, model and journal record carries the
feature_cfg_hash it was produced with. Live inference refuses to run if the model's
feature_cfg_hash differs from the live config.
- Default engine_budget.json (B0 may change these values; the schema stays fixed):
{"stockfish_path": "<from test_stockfish.py>", "threads": 1, "hash_mb": 64,
"uci_show_wdl": true,
 "shallow": {"depth": 6, "multipv": 5}, "root": {"nodes": 250000, "multipv": 5},
 "candidate": {"nodes": 60000}, "residual_pass": {"enabled": false, "nodes": 200000},
 "candidate_set": {"dsc_topk": 12, "sf_shallow": 5, "sf_root": 5, "dsc_min_p": 0.01,
"k_max": 24},
 "task_timeout_s": 120}

3. Data layer

3.1 games table (data/v4/games/part-*.parquet; one row per unique game)

Identity and source

┌───────────────────────┬───────┬───────────────────────────────────────────────┐
│        Column         │ Type  │                     Rule                      │
├───────────────────────┼───────┼───────────────────────────────────────────────┤
│ game_id               │ str   │ sha256(start FEN + " " + UCI movetext), as in │
│                       │       │  audit_games.py:86-89                         │
├───────────────────────┼───────┼───────────────────────────────────────────────┤
│                       │       │ lichess_broadcast_dump /                      │
│ source                │ str   │ lichess_broadcast_api / hf_broadcast_db /     │
│                       │       │ legacy_prepared / twic                        │
├───────────────────────┼───────┼───────────────────────────────────────────────┤
│ source_file,          │ str,  │ Provenance                                    │
│ source_index          │ int   │                                               │
├───────────────────────┼───────┼───────────────────────────────────────────────┤
│ license               │ str   │ CC-BY-SA-4.0 (broadcast) / CC0 (standard      │
│                       │       │ Lichess) / TWIC-personal (quarantined)        │
├───────────────────────┼───────┼───────────────────────────────────────────────┤
│ tour_id, round_id,    │ str   │ Parsed from GameURL / BroadcastURL / Site     │
│ lichess_game_id       │       │                                               │
├───────────────────────┼───────┼───────────────────────────────────────────────┤
│ event, round, board   │ str   │ Headers                                       │
└───────────────────────┴───────┴───────────────────────────────────────────────┘

Players

┌───────────────────────────┬──────┬─────────────────────────────────────────────┐
│          Column           │ Type │                    Rule                     │
├───────────────────────────┼──────┼─────────────────────────────────────────────┤
│ white_name, black_name,   │ str  │ Headers (WhiteFideId / BlackFideId)         │
│ white_fide, black_fide    │      │                                             │
├───────────────────────────┼──────┼─────────────────────────────────────────────┤
│                           │      │ Headers. A missing value excludes the game  │
│ white_elo, black_elo      │ int  │ from POP; target games use the rating table │
│                           │      │  §3.3                                       │
├───────────────────────────┼──────┼─────────────────────────────────────────────┤
│ white_key, black_key      │ str  │ fide:<id>, else name:<normalised>           │
├───────────────────────────┼──────┼─────────────────────────────────────────────┤
│ white_identity,           │ str  │ fide_id / fide_url / name_strict /          │
│ black_identity            │      │ name_loose / none                           │
└───────────────────────────┴──────┴─────────────────────────────────────────────┘

Format and venue

┌────────────────────────────────────────┬──────┬─────────────────────────────────┐
│                 Column                 │ Type │              Rule               │
├────────────────────────────────────────┼──────┼─────────────────────────────────┤
│ format, format_evidence                │ str  │ §3.4                            │
├────────────────────────────────────────┼──────┼─────────────────────────────────┤
│ venue                                  │ str  │ otb / online / unknown (§3.4)   │
├────────────────────────────────────────┼──────┼─────────────────────────────────┤
│ tc_raw, tc_initial_s, tc_increment_s,  │      │ Parsed; the WCC uses the        │
│ tc_schedule                            │      │ verified schedule               │
└────────────────────────────────────────┴──────┴─────────────────────────────────┘

Dates and splits

┌─────────────────────────────┬────────────┬─────────────────────────────────────┐
│           Column            │    Type    │                Rule                 │
├─────────────────────────────┼────────────┼─────────────────────────────────────┤
│ date_best, date_source,     │ date, str, │ §3.5                                │
│ date_uncertain              │  bool      │                                     │
├─────────────────────────────┼────────────┼─────────────────────────────────────┤
│ dump_month, event_key,      │ str        │ §3.5                                │
│ event_month                 │            │                                     │
├─────────────────────────────┼────────────┼─────────────────────────────────────┤
│ in_dsc_window               │ bool       │ date_best < 2026-09-01              │
│                             │            │ (conservative end of DSC training)  │
├─────────────────────────────┼────────────┼─────────────────────────────────────┤
│ split                       │ str        │ EXPERIMENTS §3                      │
├─────────────────────────────┼────────────┼─────────────────────────────────────┤
│ quarantine_reason           │ str        │ null if clean                       │
└─────────────────────────────┴────────────┴─────────────────────────────────────┘

Game content

┌───────────────┬────────────────────┬────────────────────────────────────────────┐
│    Column     │        Type        │                    Rule                    │
├───────────────┼────────────────────┼────────────────────────────────────────────┤
│ result        │ str                │ 1-0, 0-1, 1/2-1/2, *                       │
├───────────────┼────────────────────┼────────────────────────────────────────────┤
│ n_plies       │ int                │                                            │
├───────────────┼────────────────────┼────────────────────────────────────────────┤
│ moves_uci     │ list<str>          │                                            │
├───────────────┼────────────────────┼────────────────────────────────────────────┤
│ clocks_s      │ list<float | null> │ Remaining time after each ply, from [%clk] │
├───────────────┼────────────────────┼────────────────────────────────────────────┤
│ clocks_valid  │ bool               │ §4                                         │
├───────────────┼────────────────────┼────────────────────────────────────────────┤
│ target_player │ str                │ gukesh / sindarov / both / none            │
└───────────────┴────────────────────┴────────────────────────────────────────────┘

Forbidden content: no comments other than clocks are stored. [%eval], [%csl], [%cal]
and text annotations are all dropped.

3.2 positions (data/v4/positions/<split>.parquet; built for sampled positions)

┌──────────────────────────────────────┬─────────────────────────────────────────┐
│                Column                │                  Notes                  │
├──────────────────────────────────────┼─────────────────────────────────────────┤
│ pos_id                               │ <game_id>:<ply>; ply = 0-based index of │
│                                      │  the move to predict                    │
├──────────────────────────────────────┼─────────────────────────────────────────┤
│ game_id, ply, mover_color,           │                                         │
│ mover_key, mover_elo, opp_key,       │                                         │
│ opp_elo, format, split,              │                                         │
│ in_dsc_window, event_key             │                                         │
├──────────────────────────────────────┼─────────────────────────────────────────┤
│                                      │ FEN before the move. epd_key = sha1 of  │
│ fen, epd_key                         │ board.epd(), whose default              │
│                                      │ en_passant="legal", truncated to 16 hex │
│                                      │  characters                             │
├──────────────────────────────────────┼─────────────────────────────────────────┤
│ legal_count, forced                  │ forced = (legal_count == 1)             │
├──────────────────────────────────────┼─────────────────────────────────────────┤
│ played_uci, played_san               │ Label; never used as a feature          │
├──────────────────────────────────────┼─────────────────────────────────────────┤
│ clock_mover_s, clock_opp_s,          │                                         │
│ last_own_think_s, last_opp_think_s,  │ §4                                      │
│ moves_to_control, budget_per_move_s, │                                         │
│  clock_missing                       │                                         │
├──────────────────────────────────────┼─────────────────────────────────────────┤
│                                      │ Phase: opening = ply < 20 and not       │
│ phase, nonpawn_material,             │ endgame; endgame = total non-pawn       │
│ material_balance                     │ material ≤ 26 (Q = 9, R = 5, B = N =    │
│                                      │ 3); otherwise middlegame                │
├──────────────────────────────────────┼─────────────────────────────────────────┤
│ block, order, sample_weight          │ §3.6                                    │
└──────────────────────────────────────┴─────────────────────────────────────────┘

3.3 Identity

- Target players. FIDE IDs come from collect_lichess.py:19-42. Name aliases come from
collect_lichess.py and collect_twic.py:34-47 (unify the two).
- Order of evidence:
  a. A FIDE ID header, or a FIDE profile URL.
  b. name_strict, accepted only if all of these hold:
     - the normalised full name matches exactly;
     - the Elo is within ±150 of the player's FIDE-ID-confirmed rating trajectory
(linear interpolation over the dated FIDE-ID games; ±60 days nearest neighbour at the
ends);
     - the event is corroborated: another FIDE-ID-confirmed game of the player in the
same event, or a verified participant list.
- Rejected: consultation games, simuls, and games against engines.
- name_loose matches are excluded both from target sets and from POP.
- Rating table data/v4/meta/target_ratings.csv (date, player, Elo) is built from
FIDE-ID games. Lookups use the nearest earlier date. A missing rating raises an
error; there is no silent fallback.
- Population players. Keyed by FIDE ID when present, otherwise by normalised name.
Only FIDE-keyed players can get embeddings (§7.1).

3.4 Format and venue

Format inference. Rules are applied in order, and the first decisive rule wins:
1. Tokens in the GameURL, round name or event name: tiebreak, armageddon, rapid,
blitz, bullet.
2. The first %clk of each side:
   - ≥ 3600 s → classical;
   - 600–3599 s → rapid;
   - < 600 s → blitz.
3. The TimeControl header.
4. Event rules from recover_event_metadata.py:14-26.

If rules 1 and 2 conflict, the game goes to QUARANTINE (format_conflict). Armageddon
is its own format and is never classical.

Venue.
- online if the event or site matches online|chess\.com|titled tuesday|lichess
titled|bullet|cct online (case-insensitive) or the site is not a physical location.
- Otherwise otb if a physical site is present, otherwise unknown.
- POP uses only otb and unknown.

3.5 Dates and chronology

date_best, in priority order:
1. A verified schedule (data/v4/meta/event_schedules.json, which includes the WCC).
2. The Lichess round startsAt (API; G&S games only; cached in
data/v4/meta/rounds/*.json).
3. The PGN UTCDate or Date.
4. The dump month (mid-month).

TWIC dates may only be used as a cross-check flag (date_conflict_twic), never as
date_best.

date_uncertain is set when any of these holds:
- every round of the event shares one Date (a creation date);
- the PGN date differs from the dump month by more than 31 days;
- a TWIC cross-check disagrees by more than 3 days.

Event keys:
- event_key is the tour id, or failing that normalised(Event) + "|" + year.
- event_month is the dump month of the event's first game. Every game of the event
follows it, so an event never straddles splits.

3.6 Sampling (nested blocks, frozen)

1. For each split, list the eligible positions:
   - not forced;
   - format allowed;
   - for POP: mover Elo ≥ 2400 and opponent ≥ 2400.
2. Per game, draw at most cap = 10 positions, stratified over ply buckets [0–19,
20–39, 40–59, 60–79, 80+] with seed 20261202.
3. POP only: inclusion probability ×2 for games in which a mover is ≥ 2650.
4. Shuffle games with the seed, and concatenate their positions in that order.
5. Blocks are prefixes of this order:

| Split         | Block boundaries                                              |
|---------------|---------------------------------------------------------------|
| POP-TRAIN     | 20k, 50k, 100k, 250k, 500k (any prefix is a nested subsample) |
| POP-VAL       | 10k, 20k                                                      |
| POSTWIN-DEV   | 10k                                                           |
| POP-TEST-A    | 20k                                                           |
| POP-TEST-B    | 20k                                                           |
| Target splits | all positions (no cap)                                        |

6. Store everything in data/v4/manifests/samples_v1.parquet. Its sha256 is frozen.

3.7 Split loader and access ledger

- API: load_split(name, purpose, *, confirmatory=False, prereg=None) -> DataFrame.
- Sealed splits: POP-TEST-A, POP-TEST-B, TGT-TEST, POSTWIN-RESERVE.
  - confirmatory=False returns features but raises if label or metric access is
requested. The label column is removed by the loader.
  - Only the dedicated confirmatory runner can request sealed labels. It verifies
    the committed preregistration, model and split hashes before reserving access.
- The ledger data/v4/ledger/access_ledger.jsonl is hash-chained. Each entry holds:
ts, split, purpose, model_id, prereg sha, look number, and breach (boolean).
- Each sealed evaluation split has one confirmatory use across all lineages. A
  combined evaluation reserves every sealed input in one ledger transaction.

4. Position builder and clocks

- Replay. Games are replayed with python-chess from the standard start position. The
engine receives the full move stack (repetition and 50-move rules), and DSC receives
its 7-ply history.
- %clk convention. %clk is the time remaining after the annotated move.
- Think time. For move k by player P, let k' be P's previous move:

  t_k = clk(k') − clk(k) + inc_k + bonus_k

  - inc_k is the increment applied at move k. For the WCC it is 30 s from move 41
onwards.
  - bonus_k is any time added at a control. For the WCC this is +1800 s after
move 40.
- Pre-move context for the position before move k:
  - clock_mover = clk(k'), the remaining time when the player starts thinking;
  - clock_opp = the opponent's latest clk.
- Moves to control:
  - multi-stage controls (40/7200:1800+30 or a verified schedule): 40 − (fullmove −
1) until move 40, then the next stage;
  - sudden death: NaN plus a flag;
  - budget_per_move_s = clock_mover / max(1, moves_to_control).
- Validity. clocks_valid = false if any of these holds:
  - more than 3 increases that no increment or control explains;
  - a negative think time below −5 s;
  - more than 5% of plies without a clock.

  In that case the clock features are set to missing (0 plus the clock_missing flag).
- The WCC uses configs/v4/schedule.json, never the broadcast TimeControl header
(defect #11).

5. Feature extraction

5.1 DSC

- Model. dsc-150m, history mode, real Elos, rating system FIDE, venue OTB, time
control equal to the game's format.
- The call follows test_human_model.py:58-70, batched through the chessds_dsc
predictor API.
- Output:
  - log-probabilities for all legal moves, renormalised over L after flooring p at
1e-8, as in train_personalizer_v1.py:55-58;
  - DSC's WDL head.
- Precision is set by E2 (bf16 or fp32). Store log-probs as float32 rounded to 1e-5.

5.2 Engine analysis (deterministic)

Each worker process owns one Stockfish:
- options: Threads = 1, Hash = 64 MB, UCI_ShowWDL = true (configure it only if
python-chess does not manage that option itself);
- every analyse() call passes game=object(), so python-chess sends ucinewgame, which
clears the hash and history tables.

A  shallow = analyse(board, Limit(depth=6), multipv=5)
B  root    = analyse(board, Limit(nodes=N_root), multipv=5)
C  cand    = candidate_set(dsc, A, B)                      # §5.3, sorted by UCI for
determinism
D  for m in cand: r_m = analyse(board, Limit(nodes=N_c), multipv=1, root_moves=[m])
E  (optional) residual pass over O: analyse(board, Limit(nodes=N_res), multipv=|O|,
root_moves=O)
Values recorded per line:
- cp from the mover's point of view, with mate_score = 100000, then clipped to ±1500;
- the mate distance, signed;
- WDL from the mover's point of view, per mille, and es = (W + D/2)/1000;
- depth, seldepth, nodes;
- the first 6 PV moves.

Excluded from all hashes: time, nps, hashfull, tbhits.

Determinism holds because of single-threaded search, fixed nodes, the hash cleared on
every search, and the identical full move history.

5.3 Candidate set

- C = DSC top-dsc_topk ∪ A's top-5 ∪ B's top-5 ∪ {m : p_DSC(m) ≥ dsc_min_p}.
- If |C| > k_max, keep moves by DSC rank first, then by B's rank.
- O = L \ C.
- If |L| ≤ k_max, then C = L and O = ∅.

5.4 Raw shard schema (data/v4/features/<cfg>/<split>/block<b>/shard_<k>.parquet)

- Per position:
  - pos_id
  - dsc_moves (list<str>), dsc_logp (list<float32>), dsc_wdl (3)
  - shallow (list of line structs), root (list of line structs)
  - cand_moves (list<str>), cand (list of line structs)
  - residual (optional)
  - failed, error
- Line struct: {move, cp, mate, w, d, l, es, depth, seldepth, nodes, pv[≤ 6]}.

5.5 Prediction table (common to every model;
data/v4/predictions/<model>/<split>.parquet)

┌──────────────────┬────────────────────────────┐
│      Column      │           Notes            │
├──────────────────┼────────────────────────────┤
│ pos_id           │                            │
├──────────────────┼────────────────────────────┤
│ model_id         │                            │
├──────────────────┼────────────────────────────┤
│ feature_cfg_hash │                            │
├──────────────────┼────────────────────────────┤
│ moves            │ list<str>: all legal moves │
├──────────────────┼────────────────────────────┤
│ probs            │ list<float32>: sums to 1   │
├──────────────────┼────────────────────────────┤
│ top1             │                            │
├──────────────────┼────────────────────────────┤
│ p_top1           │                            │
├──────────────────┼────────────────────────────┤
│ rank_played      │                            │
├──────────────────┼────────────────────────────┤
│ hit              │                            │
├──────────────────┼────────────────────────────┤
│ logp_played      │                            │
├──────────────────┼────────────────────────────┤
│ in_candidates    │                            │
├──────────────────┼────────────────────────────┤
│ other_mass       │                            │
├──────────────────┼────────────────────────────┤
│ status           │ ok / fallback / skipped    │
├──────────────────┼────────────────────────────┤
│ committed_at     │ live only                  │
└──────────────────┴────────────────────────────┘

Baseline models (DSC, SF-50k, V1-*) use the same table, so compare.py can pair any
two.

6. Re-ranker

6.1 Tensors (data/v4/tensors/<cfg>/<split>/, memmaps)

┌───────────────┬─────────────────────────────────────────────────────────────────┐
│     Array     │                         Dtype and shape                         │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ X             │ float16 [N, K_max, F_x]                                         │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ mask          │ uint8 [N, K_max]                                                │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ dsc_logp      │ float32 [N, K_max]                                              │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ other_logmass │ float32 [N]                                                     │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ U             │ float16 [N, F_o]                                                │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ Cx            │ float16 [N, F_c]                                                │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ y             │ int16 [N]: candidate index; K_max for OTHER; −1 if forced or    │
│               │ excluded                                                        │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ w             │ float32 [N]                                                     │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ player        │ int32 [N]: embedding row; 0 = population                        │
├───────────────┼─────────────────────────────────────────────────────────────────┤
│ meta.parquet  │ pos_id, game_id, event_key, split, categories, format, mover    │
└───────────────┴─────────────────────────────────────────────────────────────────┘

feature_schema.json lists every feature: its name, group, and how it is normalised.
Normalisation statistics come from POP-TRAIN only.

6.2 Candidate features x_m (≈ 60)

H. Human prior
- dsc_logp
- dsc_p
- log1p(dsc_rank)
- dsc_gap_to_top = ℓ_max − ℓ_m
- is_dsc_top1

ED. Deep (per-candidate searches C)
- es_deep
- regret_es = max_C es − es_m
- regret_cp = clip(max_C cp − cp_m, 0, 1000)/100
- cp_deep/100 (clipped)
- deep_rank (log1p)
- is_deep_best
- within_10cp, within_25cp, within_50cp (each relative to the best in C)
- mate_for
- mate_against

ER. Root (B)
- root_listed
- root_rank (1–5; 6 if unlisted)
- root_regret_cp. If unlisted: the value of the 5th listed move + 50, plus the flag.
- is_root_best

ES. Shallow (A)
- sh_listed
- sh_rank (1–5; 6 if unlisted)
- sh_regret_cp, imputed with the same rule as root
- is_sh_best
- sh_minus_deep = sh_regret_cp − regret_cp

EX. Derived
- hidden_good: regret_es ≤ 0.02 and (unlisted at shallow, or sh_regret ≥ 100 cp)
- tempting_bad: sh_rank ≤ 2 and regret_es ≥ 0.10
- only_move: the only candidate with regret_es ≤ 0.05 while all others are ≥ 0.15
- refutation_is_capture: the reply PV[1] is a capture
- refutation_is_check: the reply PV[1] gives check
- eval_swing_after_reply

M. Move semantics
- is_capture
- captured_value/9 (P1 N3 B3 R5 Q9)
- is_recapture: captures on the destination square of the opponent's last move
- gives_check
- is_promotion
- is_castle
- piece one-hot (6)
- same_piece_as_last_own_move
- is_retreat: moves toward the mover's own back rank
- move_distance/7
- to_square_centrality
- pawn_advance_rank/7
- pawn_storm: a pawn move on the wing of the enemy king, when the kings are on
opposite wings or within ±1 file of the enemy king
- king_move_noncastle
- queen_trade_offer: after m, the opponent can play QxQ and our queen is defended
- queen_trade_accept: m is QxQ
- equal_exchange: captures a piece of equal value that can be recaptured
- creates_threat: the moved piece attacks an undefended piece or one of higher value
- rook_to_open_file, rook_to_semi_open_file
- loses_castling_rights
- repeats_position: the resulting position occurred earlier in the game
- reverses_last_own_move

R. Repertoire (§7.6; strictly before the game's date)
- log1p(player_count_m)
- player_freq_m: smoothed (count_m + 2·p_DSC)/(count_pos + 2)
- log1p(player_count_pos)
- log1p(elite_count_m)
- elite_freq_m
- log1p(elite_count_pos)
- log1p(match_book_count_m): earlier games of the same event or match

6.3 Context c (≈ 35) and OTHER features u_O

c:
- mover_elo_z, opp_elo_z, elo_diff/100
- format one-hot (3)
- ply/100
- phase one-hot (3)
- nonpawn_material/62
- material_balance/10
- es_root_best
- eval_state one-hot:

| State   | es_root_best |
|---------|--------------|
| losing  | < 0.30       |
| equal   | 0.30–0.70    |
| winning | > 0.70       |

- dsc_entropy, dsc_maxp
- n_legal/50, in_check
- n_within_25cp
- sh_deep_best_disagree, dsc_sf_top1_agree
- log1p(clock_mover_min), log1p(clock_opp_min)
- moves_to_control/40, log budget_per_move
- log1p(last_own_think_s), log1p(last_opp_think_s)
- clock_missing
- is_match, score_diff/2 (mover − opponent, in points), games_left/14, must_win
(trailing by ≥ 1 with ≤ 4 games left)
- in_dsc_window
- has_player_embedding

For population games without match information, the match fields are 0 and is_match =
0.

u_O:
- |O|/50
- log π_O
- max_O p_DSC
- n captures in O
- n checks in O

6.4 Probability model (exact)

Definitions.
- L = the legal moves; C = the candidates; O = L \ C.
- p(m) = DSC's probability, renormalised over L.
- ℓ_m = log p(m) and π_O = Σ_{o∈O} p(o).

Base logits.
- b_m = ℓ_m for m ∈ C.
- b_⊥ = log π_O if O ≠ ∅, otherwise −∞.

Residuals.
- Δ_m = f_θ(x_m, c, e, {x_j}_{j∈C}).
- Δ_⊥ = g_θ(u_O, c, e).

Scores.
- s_m = b_m + Δ_m.
- s_⊥ = b_⊥ + Δ_⊥.

Expand over L before calibration.
- a_m = s_m for m ∈ C.
- a_o = s_⊥ + ℓ_o − log π_O for o ∈ O.
- P_T(m) = exp(a_m/T) / Σ_{j∈L} exp(a_j/T) for T > 0.
- Assert |Σ P_T − 1| < 1e-6. A positive temperature preserves the ordering of
  the expanded legal logits. The predictor uses that order for Top-1.

Prediction.
- argmax over all of L.
- Ties are broken by higher p_DSC, then by UCI string.

Pruning bound.
- The top-1 ceiling imposed by pruning equals coverage = P(y ∈ C), unless an O move
is the argmax.
- Both coverage and "argmax ∈ O" counts are reported.

Loss for a position with played move y.
- For training, T = 1 and q is the softmax of the C ∪ {⊥} scores.
- −log P(y) = −log q_y if y ∈ C.
- −log P(y) = −log q_⊥ − log(p(y)/π_O) if y ∈ O. The second term does not depend on
θ.
- Training therefore uses cross-entropy over C ∪ {⊥}, with target ⊥ when y ∈ O.
Reported LL always includes the constant term.

Objective.
- J(θ) = Σ_i w_i·CE_i / Σ_i w_i, plus decoupled weight decay, plus the
personalization penalties (§7).
- Format weights w: classical 1.0, rapid 0.5, blitz 0.25.

Zero initialisation.
- The last layers of f and g start at 0.
- So the untrained model equals DSC exactly at T = 1. This is a unit test.

6.5 Families

LIN: conditional logit with gated interactions.
- Δ_m = wᵀx_m + Σ_{g∈G} Σ_{k∈S} v_{g,k}·x_{m,k}·1[c ∈ g].
- G is the set of context bins, 12 in total:

| Bin family                                             | Bins |
|--------------------------------------------------------|------|
| eval_state                                             | 3    |
| phase                                                  | 3    |
| time pressure (clock ≤ 300 s and moves_to_control ≥ 5) | 2    |
| complexity (n_within_25cp ≥ 3)                         | 2    |
| mover Elo ≥ 2700                                       | 2    |

- S is 12 key features:
  - dsc_logp
  - regret_es
  - regret_cp
  - is_deep_best
  - is_root_best
  - is_sh_best
  - sh_minus_deep
  - hidden_good
  - tempting_bad
  - is_capture
  - gives_check
  - player_freq_m
- Δ_⊥ = w_⊥ᵀ u_O.
- Optimiser: L-BFGS on the full batch, or AdamW with lr 3e-3; L2 = 1e-3 on
standardised features.

MLP: per candidate.
- Input: [x_m, c, pool, e]. pool = the mean and max over C of (regret_es, dsc_p,
sh_rank).
- Layers: LayerNorm → 256 → GELU → dropout 0.1 → 128 → GELU → Linear(128→1),
zero-initialised.
- OTHER head: [u_O, c, e] → 64 → GELU → Linear(64→1), zero-initialised.
- Size: about 70k parameters. Learning rate 1e-3.

SET: set transformer.
- Tokens:
  - tok_m = Linear(F_x→128) → GELU → Linear(128→128);
  - tok_ctx = MLP_c(c) + W_e·e, with W_e (16→128) zero-initialised;
  - tok_⊥ = MLP_o(u_O).
- Three learned type embeddings are added. There is no positional encoding, and
padding is masked.
- Encoder: 2 × pre-LN TransformerEncoderLayer (d = 128, 4 heads, FFN 256, GELU,
dropout 0.1, batch_first).
- FiLM after layer 1, on candidate tokens: [γ, β] = Linear([ctx_out; e] → 256),
zero-initialised; h ← h ⊙ (1 + γ) + β.
- Heads: Linear(LN(h_m) → 1) and Linear(LN(h_⊥) → 1), both zero-initialised.
- Size: about 0.45M parameters. Learning rate 3e-4.
- Optional (E4b): a 64-dimensional projection of DSC's final-layer from-square and
to-square token vectors for move m, concatenated into tok_m.

6.6 Training procedure

Fixed settings:
- Batch: 512 positions.
- Optimiser: AdamW, betas (0.9, 0.98), weight decay 0.01.
- Schedule: warmup 300 steps, then cosine decay to 0.1×.
- Gradient clipping: 1.0.
- Epochs: at most 40. Early-stopping patience: 6.
- Precision: fp32. bf16 autocast is allowed for SET at ≥ 250k positions.
- Seeds: {0, 1, 2}.

Each epoch:
1. Evaluate on POP-VAL.
2. Fit a temperature on POP-VAL (scalar, bounded in [0.5, 3]).
3. Compute the calibrated LL.

Checkpoint selection (top-1 primary): choose the epoch with the highest POP-VAL top-1
among epochs whose calibrated LL ≤ (minimum calibrated LL + 0.005).

Checkpoints: saved every epoch with optimizer and RNG state.

6.7 Calibration and ensembling

- Final model: a 3-seed ensemble. Average the score vectors s, then fit one T per
format on POP-VAL. The objective is NLL, and the argmax is unchanged.
- Target-player check:
  - check ECE on TGT-VAL;
  - if it exceeds 0.04, fit T_tgt on TGT-VAL only and record it.
- Never calibrate on DEV, TEST or the WCC.

6.8 Inference API (cp4/models/predictor.py)

- Predictor.load(model_dir)
- .predict(position_record, raw_features) -> PredictionRecord (table §5.5)
- .explain(...)

The predictor checks that feature_cfg_hash matches the loaded model.

7. Personalization (individual decision intelligence)

7.1 Player vocabulary

- Players with a FIDE key and ≥ 200 sampled positions in the current training data
get an embedding row. G and S always get rows.
- Row 0 is the population embedding, a fixed zero vector.
- With fewer than 300 players qualifying, lower the threshold to 100 and note it.

7.2 Embeddings and conditioning

- Embedding: e_p ∈ R^16. E9 sweeps the dimension over {8, 16, 32}.
- Where it enters:
  - SET: the context token, through W_e, and the FiLM layer;
  - MLP: the input concatenation;
  - LIN: interactions with the 12 key features, as a low-rank factor U·e_p.
- Training:
  - embedding dropout 0.2, replacing e_p with 0 (the population);
  - L2 shrinkage λ_e·‖e_p‖², with λ_e chosen from {1e-4, 1e-3, 1e-2} on TGT-VAL.

7.3 Style propensities (interpretable residual, empirical-Bayes shrinkage)

Residual term:
- Δ^style_m = Σ_k s_k(m)·(β_{p,k} + δ_{p,k,κ(c)}).
- κ(c) ∈ {eval_state (3)} × {match need: must_win / draw_ok / neutral (3)}, so 9
contexts.

The 15 style indicators s_k (each built from §6.2 features):
1. queen_trade_offer
2. queen_trade_accept
3. equal_exchange
4. pawn_sacrifice: regret_es < 0.05 and loses material ≥ 1
5. pawn_storm
6. king_move_noncastle (king walk)
7. prophylactic king move: a king move in a quiet position
8. forcing move (check or capture)
9. simplification when ahead (eval_state = winning and a capture that reduces
material)
10. risk = regret_es
11. keeps tension: a non-capture when a capture with regret_es ≤ 0.05 exists
12. retreat
13. same_piece_again
14. hidden_good
15. tempting_bad

Priors:
- β_{p,k} ~ N(0, τ_k²) and δ_{p,k,κ} ~ N(0, (τ_k/2)²), implemented as L2 penalties.
- τ_k is chosen from {0.05, 0.1, 0.2, 0.5} on TGT-VAL. This is empirical Bayes by
validation.

Reporting:
- per player and propensity: posterior mean ± sd (Laplace approximation) and the
number of supporting positions;
- dashboard labels say "inferred tendencies". They are never claims about thoughts or
preparation.

7.4 Training stages

┌──────────┬───────────────────────────────────┬───────────────────┬────────────┐
│  Stage   │               What                │       Data        │   Result   │
├──────────┼───────────────────────────────────┼───────────────────┼────────────┤
│ S1       │ Population re-ranker, no player   │ POP-TRAIN         │ SHARED     │
│ (SHARED) │ terms                             │                   │            │
├──────────┼───────────────────────────────────┼───────────────────┼────────────┤
│ S2       │ Initialise from SHARED; add the   │ POP-TRAIN ∪       │            │
│ (JOINT)  │ embedding table, W_e, FiLM and    │ TGT-TRAIN,        │ PERS       │
│          │ β/δ; θ learning rate ×0.3         │ dropout 0.2       │            │
├──────────┼───────────────────────────────────┼───────────────────┼────────────┤
│ S3       │ Freeze θ; fit only e_G, e_S and   │ TGT-TRAIN; early  │            │
│ (ADAPT)  │ their β/δ                         │ stopping on       │ PERS-ADAPT │
│          │                                   │ TGT-VAL           │            │
└──────────┴───────────────────────────────────┴───────────────────┴────────────┘

Pre-registered refit procedure (for evaluating TGT-DEV and TGT-TEST):
1. Select hyper-parameters on TGT-VAL.
2. Refit S3 on TGT-TRAIN ∪ TGT-VAL.
3. Evaluate.

7.5 Controls (implemented as evaluation options of the same model)

┌────────────────┬────────────────────────────────────┬──────────────────────────┐
│    Control     │             Mechanism              │          Tests           │
├────────────────┼────────────────────────────────────┼──────────────────────────┤
│ SHARED         │ Stage-1 model                      │ Whether personalization  │
│                │                                    │ adds anything            │
├────────────────┼────────────────────────────────────┼──────────────────────────┤
│                │ PERS model with e_p = 0 and β/δ =  │ Effect of the training   │
│ ZERO           │ 0 for G and S                      │ changes vs the identity  │
│                │                                    │ itself                   │
├────────────────┼────────────────────────────────────┼──────────────────────────┤
│ SWAP           │ G's positions scored with S's      │ Specificity              │
│                │ parameters, and vice versa         │                          │
├────────────────┼────────────────────────────────────┼──────────────────────────┤
│                │ Embedding and β of 20 random       │                          │
│ RANDOM-ID      │ vocabulary players whose median    │ Strength vs identity     │
│                │ Elo is within ±50 of the target's; │                          │
│                │  metrics averaged                  │                          │
├────────────────┼────────────────────────────────────┼──────────────────────────┤
│                │ Retrain S2/S3 with player ids      │                          │
│ SHUFFLED-TRAIN │ permuted across games within Elo   │ Capacity/noise fitting   │
│                │ bins                               │                          │
├────────────────┼────────────────────────────────────┼──────────────────────────┤
│                │ SHARED plus Elo-bin embeddings     │ Whether "embeddings"     │
│ RATING-ONLY    │ (bins of 50 Elo) instead of player │ just encode strength     │
│                │  ids                               │                          │
├────────────────┼────────────────────────────────────┼──────────────────────────┤
│ OWN            │ Full PERS-ADAPT                    │ —                        │
└────────────────┴────────────────────────────────────┴──────────────────────────┘

7.6 Repertoire memory

Index (data/v4/meta/repertoire_index.parquet):
- rows: (epd_key, date_best, player_key, move_uci, format, elite_flag, event_key),
for plies ≤ 40 of all allowed games;
- TWIC-only games are excluded.

Query for position (epd_key, mover, game date D):
- Use only rows with date_best < D.
- For rows with date_uncertain, use only those with date_best ≤ D − 30 days.

Counts:
- player counts: the mover, classical and rapid formats, weights 1 and 0.5;
- elite counts: any elite player;
- match book: the same event_key, earlier rounds.

Smoothing:
- freq = (count_m + α·p_DSC(m)) / (count_pos + α), with α = 2.

Test: a synthetic fixture checks that no same-day or future game leaks in.

8. Derived analytics

Risk. Per position, three thresholds τ ∈ {0.10, 0.20, 0.30}:
- risk_known(τ) = Σ_{m∈C, regret_es(m) ≥ τ} P(m);
- unknown_mass = Σ_{o∈O} P(o);
- display [risk_known, risk_known + unknown_mass].

Unknown mass is never counted as safe. If residual_pass.enabled, O moves get
low-budget evaluations, are flagged low_budget, and are added to the known part.
Until v4 is primary, v3's 1M-node all-legal risk pass remains the displayed risk.

Explanations.
- Group ablation: replace a feature group (H, ED, ER, ES, EX, M, R, context, player)
by its POP-TRAIN mean and recompute Δ_m. Groups with |ΔΔ| ≥ 0.25 logits are cited.
- Templates name the group, e.g. "Plausible reasons: strong engine support at depth
(hidden at shallow depth); played 3× before by this player".
- Never claim intentions.
- Faithfulness audit post-match (EXPERIMENTS E-EXPL).

9. Post-match modules

Think-time conditioning (E12).
- Model: log T | m, x ~ N(μ(x_m, c), σ²(c)), a small MLP trained on population played
moves with valid clocks.
- Live update: P_t(m) ∝ P0(m)·S(t | m), where S = 1 − Φ((log t − μ)/σ).
- Evaluated only on positions still unplayed at t ∈ {60, 300, 600, 1200} s.
- Display-only, and journaled separately.

Online Bayesian updates (E13).
- Order: commit first, then learn.
- After each revealed move, take a Laplace/diagonal-Fisher step on e_p and a per-game
offset δ_g ~ N(0, σ_g²I) (reset each game):
  - Λ_t = Λ_{t−1} + diag(F_i);
  - μ_t = μ_{t−1} + Λ_t⁻¹·∇_e log P_i(y).
- Gate: the E13 prequential replay.

DSC LoRA with player conditioning (E14).
- LoRA r = 16 on the attention and MLP projections of the last 8 blocks.
- A player embedding is added to the global or context token.
- Loss: CE + 0.1·KL(p_base ‖ p_tuned).
- Data: POP-TRAIN plus TGT-TRAIN, in bf16 with gradient checkpointing (≈ 3–5 GB
VRAM). Learning rate 1e-4, 1–2 epochs.
- It must beat the Phase 5 model by ≥ 0.5 pp top-1 with CI > 0.

10. Live v4 system (built only per WP-19)

Receiver (R):
1. Opens GET https://lichess.org/api/stream/broadcast/round/{id}.pgn, a streamed PGN.
Verify unauthenticated access on a finished round first.
2. If streaming is unavailable, falls back to 15 s polling of
/api/broadcast/round/{id}.pgn?clocks=true, one request at a time, honouring 429 with
≥ 60 s backoff.
3. Reconnects with exponential backoff (1 → 60 s, with jitter).
4. Finds the target game by FIDE IDs.
5. For each new position (ply or FEN changed), appends an observation record (receipt
time observed_at, ply, fen_sha1, clocks) to the hash-chained observations.jsonl,
then updates the per-game latest slot, an atomic JSON file (bounded: one slot per
game, latest wins).
6. Writes a heartbeat every 30 s, plus gap, error, connect and disconnect records.

Predictor (P):
1. Watches the latest slots.
2. For a position not yet predicted (key: round, game, ply, fen_sha1, model_id),
computes features with the training-identical config (hash-checked) on ≤ 6 engine
processes, with DSC in bf16 and a GPU memory cap of 1.5 GB.
3. Polls the slot every 100 ms. If a newer observation arrives, it cancels: engine
stop, then restarts on the newest position.
4. Before committing, re-reads the slot:
   - a newer position seen → commit with status = stale (audit only);
   - otherwise → status = prospective.
5. Writes to the hash-chained predictions.jsonl. Each record carries:
   - model_id, weights_sha, feature_cfg_hash;
   - pos key;
   - observed_at, committed_at;
   - the top-10 moves and probabilities, other_mass, risk;
   - prev_sha256, sha256.
6. Duplicate keys are rejected.

Scorer (S):
- Pairs each prospective prediction with the next observation of the same game.
- Writes scores.jsonl (hit, logp, n).
- Never reads uncommitted data.

Resume:
- On start, every process verifies the hash chain, rebuilds its state from the
journal tail, and never re-commits an existing key.
- Checkpoints are atomic.
- Keep-awake is on.

Time labels:
- observed_at is local receipt time and is labelled as such.
- Board time is estimated as game start (from the schedule) + Σ think times from
%clk, and is labelled as an estimate.
- Local receipt time is never used as board time or as a model input.

Replay mode:
- --replay DIR writes only to data/v4/replay/, and every record carries "mode":
"replay".
- The live journal class rejects any record whose mode is not live.

Dashboard v4 (chess_dashboard_v4.py, new port, read-only) shows:
- v3 and v4 side by side;
- the feed-lag indicator;
- a stale-feed warning (> 90 s without a successful fetch);
- live / retrospective badges;
- per-player running accuracy with a Wilson CI;
- "plausible reasons".

Promotion flag: configs/v4/live.json {"primary": "v3"|"v4", "version": "..."}.

11. Model artifacts

data/v4/models/<version>/ contains:
- weights.pt
- config.json
- feature_schema.json
- norm_stats.json
- temperature.json
- vocab.json (players)
- train_log.csv
- model_card.json, holding:
  - version and stage;
  - parent;
  - code commit;
  - the train/val manifest hashes;
  - feature_cfg_hash;
  - weights sha256;
  - the metrics table with labels (MASTER_PLAN §10);
  - the prereg links.
