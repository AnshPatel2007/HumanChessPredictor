ChessPredictor v4: Research Findings, Sources and Justification

All sources were checked on 2026-12-02 unless marked otherwise. External numbers set
priors only. Only numbers measured by this project on its own frozen splits ([OURS])
enter gates.

1. Evidence legend

┌────────┬───────────────────────────────────────────────────────────┐
│  Tag   │                          Meaning                          │
├────────┼───────────────────────────────────────────────────────────┤
│ [PR]   │ Peer-reviewed (venue named)                               │
├────────┼───────────────────────────────────────────────────────────┤
│ [PP]   │ Preprint, not peer-reviewed                               │
├────────┼───────────────────────────────────────────────────────────┤
│ [DEV]  │ Developer-reported: model card, README, or self-published │
├────────┼───────────────────────────────────────────────────────────┤
│ [OURS] │ Measured in this project (MASTER_PLAN §3)                 │
├────────┼───────────────────────────────────────────────────────────┤
│ [UNV]  │ Not verified in this handoff. See §8                      │
└────────┴───────────────────────────────────────────────────────────┘

2. Sources

Work: DSC-150M (ChessDS), released 2026-10-20
Primary source(s): Model card: https://huggingface.co/ChessDS/dsc-150m (revision
  tag v1; the repo name equals the model id per chessds_dsc/registry.py; verify the
  150M entry). Code: https://github.com/ChessDS/chessds-dsc (GPL-3.0). Release
  manifest: docs/dsc_release/release_v1/manifest.json in the code repo
Status: [DEV] + [OURS]
Benchmark definition: eval91: 81,939 games (classical OTB 2400+, held out) [exact
  definition UNV]. F0b: games from Sep 1 to Oct 5, 2026, after all training
Key reported result: eval91: 62.74 / 89.63 / LL 1.038. F0b: 62.00 / 89.04 / 1.063.
  [OURS]: 61.44% on RECENT (G&S 2026); 60.09% on WCC G1–6; smoke peak VRAM 588 MiB
Use in v4: Base policy
────────────────────────────────────────
Work: ChessDS full predictor
Primary source(s): ChessDS documentation (same card/README) [location UNV]
Status: [DEV], not public
Benchmark definition: Population, GM
Key reported result: 62.19% → 66.13% after adding DSC
Use in v4: Prior for the re-ranker gain
────────────────────────────────────────
Work: HumanFish (self-published, Nov 2026)
Primary source(s): URL not recorded; a web search on 2026-12-02 found nothing [UNV]
Status: [DEV]
Benchmark definition: Dev-Test 2026-09/10: 18,445 positions after move 6.
  Prospective Nov 2026: 2,698 positions
Key reported result: Top-1 62.2 → 66.6%, CE 1.0017 → 0.8910. Prospective 62.5 →
  65.9%. Raw DSC over-predicts tempting blunders (26.5% vs 14.0%) and
  under-predicts hidden only-moves (13.8% vs 45.5%). DSC overlap check: 63.9% (in
  window) vs 63.0 / 64.1% (after)
Use in v4: Design template only. No gate depends on it (E18 is optional)
────────────────────────────────────────
Work: Matilda (J. Carlson)
Primary source(s): https://arxiv.org/abs/2606.25176, v3 of 2026-07-29
Status: [PP]; no venue listed (a v3 data-bucket name suggests an AAAI-2027
  submission [UNV])
Benchmark definition: Lichess online rated blitz+rapid, 2025-06..2026-05. 3000+
  tranche from 2023-01..2025-05. Bots/TOS accounts excluded. Player-stratified
  bootstrap
Key reported result: See §3
Use in v4: Architecture template. Shows engine gains growing with strength
  (qualitative)
────────────────────────────────────────
Work: Chessformer / Maia-3 (Monroe et al.)
Primary source(s): https://arxiv.org/abs/2605.19091
Status: [PR] ICLR 2026 (per the previous audit; confirm on OpenReview [UNV]). arXiv
  licence CC BY 4.0
Benchmark definition: Lichess blitz
Key reported result: 79M model 57.1% vs Allie 55.9% vs Maia-2 52.0%. History n =
  0→7: +1.4 pp; n = 7→31: no gain. On GM classical, about 57.6% vs DSC's 62.7% (per
  audit). Code AGPL-3.0
Use in v4: Supports a 7-ply history. Rejected as base
────────────────────────────────────────
Work: Allie (Zhang et al.)
Primary source(s): https://arxiv.org/abs/2410.03893
Status: [PR] ICLR 2025
Benchmark definition: Lichess blitz
Key reported result: Policy 55.7%; 55.9% with search. Think-time r = 0.697. MIT
Use in v4: No MCTS; think-time idea for later
────────────────────────────────────────
Work: Maia-1 (McIlroy-Young et al.)
Primary source(s): https://arxiv.org/abs/2006.01855
Status: [PR] KDD 2020
Benchmark definition: Lichess, rating bands 1100–1900, 6-position history
Key reported result: ≈ 51.6% at matched rating ("Maia⋆" on the Allie test set)
Use in v4: Rejected
────────────────────────────────────────
Work: Maia-2 (Tang et al.)
Primary source(s): https://arxiv.org/abs/2409.20553 (v1, v2)
Status: [PR] NeurIPS 2024
Benchmark definition: Lichess rapid/blitz
Key reported result: 53.9% for ≥ 2000 rapid. "Modeling the very best players
  remains difficult". MIT
Use in v4: Rejected
────────────────────────────────────────
Work: Maia-Individual (McIlroy-Young et al.)
Primary source(s): https://arxiv.org/abs/2008.10086
Status: [PR] KDD 2022
Benchmark definition: Per-player Lichess
Key reported result: About +4–5 pp, but needs about 5,000 games; about 1,000 games
  did worse than the base
Use in v4: Per-player fine-tuning rejected
────────────────────────────────────────
Work: Maia4All (Tang et al.)
Primary source(s): https://arxiv.org/abs/2507.21488
Status: [PP]
Benchmark definition: About 1,100 players
Key reported result: +1.9 pp (~20 games), +2.3 (~500), +2.5 (~2,500) over a ~51%
  base
Use in v4: Method: population embeddings, embedding-only adaptation
────────────────────────────────────────
Work: Champions (Sogliuzzo et al.)
Primary source(s): https://arxiv.org/abs/2605.11893
Status: [PP]
Benchmark definition: 16 world champions
Key reported result: 45.0 → 45.5% with a per-champion embedding; adding MCTS drops
  it to 26.3%
Use in v4: Expect small personal gains; no MCTS
────────────────────────────────────────
Work: Stylometry (McIlroy-Young et al.)
Primary source(s): https://arxiv.org/abs/2208.01366
Status: [PR] NeurIPS 2021
Benchmark definition: Lichess
Key reported result: 98% identification from 100 games
Use in v4: Style exists, but that is not the same as a top-1 gain
────────────────────────────────────────
Work: Intrinsic Chess Ratings (Regan & Haworth)
Primary source(s): Proc. AAAI 2011 [link UNV]
Status: [PR]
Benchmark definition: Engine-value choice model
Key reported result: Depth-dependent move-choice framework
Use in v4: Depth-profile (shallow vs deep) features
────────────────────────────────────────
Work: Queen (Bhaskar et al.)
Primary source(s): https://arxiv.org/abs/2610.03695
Status: [PP]
Benchmark definition: LLM move explanations
Key reported result: No human-move accuracy
Use in v4: Explanations stay template-based
────────────────────────────────────────
Work: Found 2026-12-02, not reviewed
Primary source(s): https://zenodo.org/records/19988688 (May 2026);
  https://arxiv.org/abs/2504.05425
Status: [UNV]
Benchmark definition: Elite classical (from a search snippet only)
Key reported result: Zenodo: LightGBM on Stockfish + imitation policy, 61.1% top-1
  / 87.8% top-3 vs engine-best 55.5 / 81.1%. arXiv: "behavior-based representation
  … by 25%"
Use in v4: Review post-match

Engines, libraries and data:
- Stockfish: https://github.com/official-stockfish/Stockfish (GPL-3.0)
- python-chess: https://github.com/niklasf/python-chess (GPL-3.0)
- Lichess API: https://lichess.org/api
- Lichess database: https://database.lichess.org/

3. Matilda (arXiv 2606.25176): version reconciliation

Versions verified on 2026-12-02 from the abstract pages and the full HTML of each
version.

v1, 2026-06-23 (893 KB): a different paper.
- Title: "Elo-Disentangled Player-Style Embeddings for Human Chess via (a)
Rating-Conditioned Residual Move Model".
- Method: a residual MLP over Maia-3 logits with 28 Stockfish-based features
(depth 18). Candidates come from Maia-2 rapid top-k.
- Data: Lichess 2024 rapid.
- Style vector: d = 32, worth +0.005 top-1 on average, within the CI.
- Rating bands go up to 2800+.
- Internal inconsistency: Maia-3's 2800+ figure is 0.568 in Table 1 but 0.583 in the
§4.8 text.

v2, 2026-07-13: the first "Matilda: Engine-Agnostic Search with Human Policy
Guidance".
- Model:
  - Frozen Maia-3 (23M) supplies the top-16 candidates; the played move is never
injected.
  - A 2-layer transformer: d = 128, 8 heads, no positional encoding, 1.7M parameters,
zero-initialised residual head and style projection.
- Engines:
  - Stockfish at depth 14 / 10 s, MultiPV 16, with searchmoves restricted to the
candidates.
  - Lc0 v0.31.2 at 800 nodes as an alternative.
- Data:
  - Lichess rated blitz+rapid, 2025-06..2026-05. The 3000+ tranche uses 24 earlier
months.
  - Excludes 2,892 bot/TOS accounts (21.5% of rows).
  - Evaluation: 1,559,785 rows at 2500+.
  - Metrics: full-vocabulary NLL relative gain and top-1, with a 2,000-resample
player-stratified bootstrap.
- Table 5 top-1 (Maia-3 / Matilda / Matilda+style):

| Band  | Maia-3 | Matilda | Matilda+style |
|-------|--------|---------|---------------|
| 2500+ | 0.620  | 0.628   | 0.628         |
| 2800+ | 0.606  | 0.630   | 0.632         |
| 3000+ | 0.611  | 0.682   | 0.684         |

- Engine-depth robustness: +1.5 pp at 2800–4000 (n = 181,315).

v3, 2026-07-29 (current): same title.
- Adds a top-1 column to Table 2 (Maia-3 → Matilda++personal):

| Band      | Maia-3 | Matilda++personal |
|-----------|--------|-------------------|
| 2500–2600 | 62.4   | 62.5              |
| 2600–2700 | 62.8   | 63.0              |
| 2700–2800 | 62.9   | 63.1              |
| 2800–2900 | 60.8   | 62.3              |
| 2900–3000 | 59.8   | 64.1              |
| 3000–4000 | 61.1   | 68.4              |
| 2500+     | 62.0   | 62.8              |

- Engine-depth robustness revised to +0.2 pp at 2800–4000 (n = 89,692 verified-human
rows).
- The no-engine variant improves NLL by only 0.39–0.54%, so the engine drives the
gain.
- Stockfish is identified as Debian 15.1.
- The abstract's "60.1% → 66.1% top-1 on 3000+ blitz" appears in no table [UNV].
- Inconsistency: Maia-3 size is 73M in §4.3 but 79M in Table 10.
- A UCI engine release is claimed, but no URL was found.
- Values unchanged from v2: the Table 2 NLL values and the Table 5/9 top-1 values.

Consequences for this project:
- (a) The old plan's citation was right about the source, but it needs qualifying.
The band figures it quoted (2700–2800: 62.9 → 63.1; 2900–3000: 59.8 → 64.1; 3000+:
61.1 → 68.4) are v3 Table 2 Matilda++personal, which includes the style vector, on
mixed online blitz+rapid. The "+0.2 pp style" figure comes from Table 5/9 (3000+:
0.682 → 0.684).
- (b) Lichess online bands are not FIDE classical bands. The 2900+ bands are small
verified-human subsets left after removing 58–98% bot/TOS rows, and the 2700–2800
band gains only +0.2 pp. So Matilda supports the claim that engine-informed
re-ranking helps most at the very top only qualitatively for OTB classical. No
quantitative transfer is assumed.
- (c) v3 weakens the case that a deeper search adds accuracy. This is consistent with
testing budgets (E3) rather than assuming them.
- (d) The template is stable across v2 and v3: a frozen human policy top-K, a small
set transformer with engine features, a zero-initialised residual, and an optional
style vector. It matches ARCHITECTURE §6.

4. Why benchmark numbers are not comparable across papers

They differ in:
- Data: online Lichess vs OTB broadcast games.
- Time controls: bullet/blitz/rapid vs classical.
- Rating systems and bands: Lichess Glicko vs FIDE.
- Exclusions: first plies (ply < 2, ply ≥ 10 with clock ≥ 30 s, "after move 6"),
forced moves, bots.
- Candidate pruning and "other" handling.
- Time period and training overlap.
- Metrics: relative vs absolute NLL; per-position vs per-game weighting.

The project therefore reports only its own metrics on its own frozen splits
(EXPERIMENTS §1–§3).

5. Evidence → design decisions

Decision: Keep DSC-150M as the base policy
Evidence: [DEV] best published OTB-elite numbers; [OURS] 61.44% on target players;
  Maia-3 about 57.6% on GM classical
Strength: Moderate–strong
Tested by: E8, E20
────────────────────────────────────────
Decision: Population candidate re-ranker with engine features and a
  zero-initialised residual
Evidence: [DEV] HumanFish +4.4 / +3.4 pp; [DEV] ChessDS +3.9 pp; [PP] Matilda
  (online) +0.2 to +7.3 pp by band; [OURS] V1 +2.87 pp with weak features; [OURS]
  72.6% switch oracle in disagreement positions
Strength: Moderate–strong
Tested by: E4a, G1, G3
────────────────────────────────────────
Decision: Shallow and deep engine profiles (hidden / tempting moves)
Evidence: [PR] Regan & Haworth; [DEV] HumanFish blunder / only-move asymmetries
Strength: Moderate
Tested by: E6a, E6b
────────────────────────────────────────
Decision: Deeper search is not assumed to help
Evidence: [PP] Matilda v3 (+0.2 pp)
Strength: Moderate
Tested by: E3
────────────────────────────────────────
Decision: Engine influence is gated, not fixed
Evidence: [OURS] V1 −1.2 pp in openings
Strength: Strong (ours)
Tested by: E6 GATED
────────────────────────────────────────
Decision: 7-ply history is enough
Evidence: [PR] Chessformer
Strength: Moderate
Tested by: —
────────────────────────────────────────
Decision: No MCTS
Evidence: [PR] Allie +0.2 pp; [PP] Champions −18.7 pp
Strength: Moderate
Tested by: —
────────────────────────────────────────
Decision: Population embeddings with shrinkage, not per-player fine-tuning
Evidence: [PR] Maia-Individual needs about 5k games; [PP] Maia4All; [PP] Champions
  +0.5 pp; [PP] Matilda style +0.2 pp; [PR] Stylometry (style is identifiable)
Strength: Moderate
Tested by: E9 with controls
────────────────────────────────────────
Decision: Temperature calibration
Evidence: [OURS] DSC and V1 over-confidence
Strength: Strong
Tested by: K4
────────────────────────────────────────
Decision: Think-time conditioning deferred to post-match
Evidence: [PR] Allie r = 0.697; [OURS] the elapsed-time model hurt top-1
Strength: Weak–moderate
Tested by: E12

6. Alternatives considered

┌─────────────────────┬────────────────────────┬─────────────────────────────────┐
│     Alternative     │        Verdict         │             Reason              │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ Keep extending V1   │ Rejected               │ Saturated: six attempts within  │
│                     │                        │ ±0.1 pp                         │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ LightGBM LambdaRank │ Baseline only, if the  │ Strong on tabular data, but the │
│  / softmax GBM      │ owner approves         │  probabilities need extra       │
│                     │ installing it          │ calibration                     │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ Full DSC fine-tune  │ Rejected               │ About 40k positions per player  │
│ per player          │                        │ vs 150M parameters              │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ DSC + LoRA + player │ Deferred challenger    │ Plausible +0.3–1 pp; needs      │
│  conditioning       │ (E14)                  │ clean data and KL               │
│                     │                        │ regularisation                  │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ MCTS / human-prior  │ Rejected               │ See §5                          │
│ search              │                        │                                 │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ LLM-based           │ Rejected               │ No human-move evidence; GPT-3.5 │
│ predictors          │                        │  scored 53.7% on Lichess blitz  │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ Train our own large │ Rejected locally       │ Would need cloud compute (L6,   │
│  human model        │                        │ owner approval)                 │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ Maia-3 as base      │ Rejected; ensemble     │ Weaker on GM classical; AGPL    │
│                     │ test only (E20)        │                                 │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ Approximate kNN     │ Experiment (E15)       │ Unproven                        │
│ retrieval           │                        │                                 │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ A separate model    │ Rejected               │ Too little data                 │
│ per player          │                        │                                 │
├─────────────────────┼────────────────────────┼─────────────────────────────────┤
│ Reinforcement       │                        │ This is supervised prediction;  │
│ learning            │ Rejected               │ Bayesian online updates are     │
│                     │                        │ used instead                    │
└─────────────────────┴────────────────────────┴─────────────────────────────────┘

7. Licensing and data terms (owner decisions applied)

- Lichess broadcast database: CC BY-SA 4.0. Lichess standard games: CC0. These are
the primary training sources.
  - Used locally and never redistributed.
  - Attribution goes in the model cards.
- DSC: weights CC BY 4.0 (attribution in model cards); code GPL-3.0, used locally as
a library.
- Stockfish: GPL-3.0, run as an external process.
- python-chess: GPL-3.0.
- TWIC:
  - Its personal-use statement does not explicitly permit ML training. TWIC-only
games are quarantined: not used for training or headline evaluation until the owner
obtains written permission.
  - TWIC may be used only to cross-check dates and event facts. No moves are used.
  - Any future TWIC-trained artifact is named …+twic and kept separate.
- Chess.com: its User Agreement restricts automated collection for AI development, so
it is excluded.
- Matilda / HumanFish code: not used. E18 would run HumanFish only in an isolated
folder, as untrusted code.

8. Open verification items

- HumanFish primary source (owner to supply). Until then it stays [DEV][UNV].
- Exact eval91 / F0b definitions from the DSC model card. Copy them here when the
card is next read (Codex may fetch https://huggingface.co/ChessDS/dsc-150m
read-only).
- Peer-review status: confirm ICLR 2026 acceptance of Chessformer on OpenReview.
Maia4All and Champions are still preprints.
- A stable link for Regan & Haworth (AAAI 2011).
- Review Zenodo 19988688 and arXiv 2504.05425.
- Re-confirm the licence statement on https://database.lichess.org/ for the broadcast
DB.
- Test unauthenticated access to the Lichess broadcast stream endpoint (WP-19).
