# Championship v3 runbook

Use the [supervised live dashboard](http://127.0.0.1:8767/) during the
championship. It follows the verified game and session after a restart. The
[V4 training dashboard](http://127.0.0.1:8766/) shows the worker's checkpoints
and blackout wait. The supervisor logs failures under
`data/v4/championship/logs/` and exposes its current status at
`/api/supervisor` on the live dashboard.

The supervisor preflights the game 80 minutes before the scheduled start. It
matches the published Lichess start and round ID to the committed FIDE
calendar, verifies both players by FIDE ID, and reconstructs the standings
from checksummed public PGNs. It verifies or commits the frozen pipeline
record before the deadline and launches the spectator 35 minutes before the
game, after the V4 worker has exited at the 07:15 Central checkpoint cutoff.
It adopts an already running, matching spectator session. Forecasts are
checked against the current legal board and feed receipts.

At the end, the supervisor verifies and archives the public PGN, then
publishes `data/v4/reports/v3_live_roundNN.json` and the cumulative report.
The strict score uses receipt times across sessions and excludes moves
already revealed. V4 can resume when the final PGN and report verify
against the supervisor's completion record. Rest days and classical rounds
cancelled by a clinch require no action. A 7–7 tiebreak remains on hold
pending a verified rapid-play schedule and release.

When restoring the service manually, run this command once from the repo.
An OS lock prevents a second supervisor from managing the same match.
Windows Task Scheduler also starts `ChessPredictor Championship Supervisor`
at user logon and retries process failures.

```powershell
Start-Process .\.venv\Scripts\python.exe -ArgumentList '-B scripts/v4_championship.py' -WindowStyle Hidden
```

## Official schedule

The classical games start at 08:00 Central (14:00 UTC). Use the public Lichess
board and the official FIDE schedule to verify each game before launch. FIDE
lists Dec 12 as conditional, with the tiebreak start time still TBD as of
Dec 2. [FIDE schedule](https://worldchampionship.fide.com/schedule)

| Round | Date in Chicago | Lichess round ID |
|---|---|---|
| 8 | Thu Dec 3 | `K9grUNXr` |
| 9 | Fri Dec 4 | `gBI5kKDi` |
| 10 | Sun Dec 6 | `NhfhTSep` |
| 11 | Mon Dec 7 | `bAU22Apj` |
| 12 | Tue Dec 8 | `vRbnvNEi` |
| 13 | Thu Dec 10 | `S4C6oJ1k` |
| 14 | Fri Dec 11 | `MDkKXuQD` |

Dec 5 and 9 are rest days. Later games are conditional on the match continuing.
The round IDs were checked against Lichess's round list. [Lichess broadcast](https://lichess.org/broadcast/fide-world-chess-championship-2026/game-8/K9grUNXr)

## Manual fallback before the game

Use this section when restoring the supervised service is unavailable.
An existing Game 8 spectator session can be adopted on restart.

Keep the laptop on AC. The Dec 2 preflight found Windows' current AC sleep
timeout set to zero. Long research jobs checkpoint and exit by 07:15 Central.
The compute blackout begins at 07:30 and runs through the verified result and
the v3 final report. Confirm that there is no existing v3 live process before
starting a session.

Run from the repository root. Set the verified round and round ID from the table
and use the recorded score in `configs/v4/match_state.json`. The launch block is
for game-day use after checking the public schedule.

```powershell
$chessRound = 8
$chessRoundId = 'K9grUNXr'
$chessKey = [string]$chessRound
$chessScore = (Get-Content -LiteralPath 'configs/v4/match_state.json' -Raw | ConvertFrom-Json).before_round.$chessKey
if ($null -eq $chessScore -or ($chessScore.gukesh + $chessScore.sindarov) -ne ($chessRound - 1)) {
    throw 'Verified pre-game standings are unavailable. Archive the previous final result first.'
}
if ($chessScore.gukesh -ge 7.5 -or $chessScore.sindarov -ge 7.5) {
    throw 'The classical match has already been decided.'
}
$chessCulture = [Globalization.CultureInfo]::InvariantCulture
$chessGukesh = ([double]$chessScore.gukesh).ToString($chessCulture)
$chessSindarov = ([double]$chessScore.sindarov).ToString($chessCulture)
$chessArgs = @('--live', '--round', $chessKey, '--round-id', $chessRoundId,
               '--score-gukesh', $chessGukesh, '--score-sindarov', $chessSindarov)
& .\.venv\Scripts\python.exe -B scripts/v4_freeze.py --model v3-live-0A --round $chessKey
if ($LASTEXITCODE -ne 0) { throw 'v3 pre-game freeze did not verify.' }
& .\.venv\Scripts\python.exe -B scripts/v4_check_pins.py
if ($LASTEXITCODE -ne 0) { throw 'v3 pin check failed' }
& .\.venv\Scripts\python.exe -B live_spectator_unified.py --self-test
if ($LASTEXITCODE -ne 0) { throw 'v3 self-test failed' }
& .\.venv\Scripts\python.exe -B live_spectator_unified.py @chessArgs --check-feed
if ($LASTEXITCODE -ne 0) { throw 'Lichess feed check failed' }
```

Confirm the round and players. The Game 8 preflight found Gukesh as White and
Sindarov as Black. On game day, launch after the checks and before the start.

```powershell
$chessStamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
$chessLog = "data/v4/logs/v3_r${chessRound}_${chessStamp}"
New-Item -ItemType Directory -Path 'data/v4/logs' -Force | Out-Null
$chessRun = Start-Process -FilePath (Resolve-Path '.venv/Scripts/python.exe').Path `
    -ArgumentList (@('-B', '-u', 'live_spectator_unified.py') + $chessArgs) `
    -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "$chessLog.out" -RedirectStandardError "$chessLog.err"
$chessRun.Id
& .\.venv\Scripts\python.exe -B chess_dashboard_v3.py
```

The dashboard lists the newest live journal first. Verify the round, players and
score in its header. The live wrapper logs when the Windows awake request is
active. `powercfg /requests` can show it from an elevated session. The WP-03
smoke run verified activation and release using the Windows API.

When a v4 model qualifies for prospective scoring, freeze its complete pipeline
through WP-16 by 07:30 Central and record its immutable freeze reference.

## Manual fallback during and after the game

- Watch the run log and the linked feed journal under `data/v4/live_v3_feed/`.
  Feed timestamps represent local receipt. Keep game-day research within the
  light-compute limit.
- If the predictor exits before the result, record the incident and restart
  the same verified launch command. The new session records positions already
  present on the feed as historical.
- Confirm `live_report.json` for the finished session. Archive the final public
  PGN with `scripts/v4_fetch_round.py --round N --round-id ID`. The fetch tool
  updates the next score once it confirms a final result by FIDE ID.
- Run `scripts/v4_score_v3_live.py --round N` with the project Python to score
  the matching journal and sidecar. Score any pre-game frozen v4 version
  separately when its tooling is available. Record the result and incident
  history in `PROGRESS.md`.

## Rollback

Use `v3-live-pre0A` and `backups/v3_2026-12-02/` as the rollback references.
Verify each backup copy's SHA-256 against `post0A_hashes.json` under `before`,
then restore `live_spectator_unified.py` and `chess_dashboard_v3.py` from the
backup's `code/` directory. Run `scripts/v4_check_pins.py --baseline` with the
project Python and commit the restoration as `revert 0A`. Keep the journals.
