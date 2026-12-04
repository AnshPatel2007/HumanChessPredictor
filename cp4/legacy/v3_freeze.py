"""Immutable pre-game records for the deployed v3 prediction pipeline."""

from datetime import date, datetime, time, timedelta, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

from cp4.common.hashing import sha256_bytes, sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, exclusive_file_lock, read_jsonl
from cp4.common.journal import HashChainedJournal
from cp4.common.paths import CONFIGS, DATA, ROOT, display_path
from cp4.common.runrec import utc_now


VERSION = "v3-live-0A"
FREEZES = DATA / "prospective/v3_freezes"
LEDGER = DATA / "prospective/freeze_ledger.jsonl"
PIPELINE_CODE = (
    "live_spectator_unified.py", "live_spectator.py", "live_spectator_plus.py", "adaptive_predictor.py",
    "train_personalizer_v1.py", "backtest_personalizer_v1.py", "test_stockfish.py", "test_human_model.py",
    "collect_lichess.py", "analyze_prediction_risk.py", "analyze_match_pressure.py", "train_clock_context.py",
    "train_clock_context_v2.py", "train_outcome_model.py", "train_personalizer_v2.py", "cp4/common/winpower.py",
)
BOOTSTRAP_CODE = ("cp4/__init__.py", "cp4/common/__init__.py")


def _git(*args, check=True):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=check,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return result.stdout if result.returncode == 0 else None


def freeze_path(round_number):
    return FREEZES / f"round{round_number:02}.json"


def scheduled_round(round_number):
    schedule = json.loads((CONFIGS / "schedule.json").read_bytes())
    games = schedule["game_days"]
    entry = next((row for row in games if row["round"] == round_number), None)
    if entry is None:
        raise ValueError(f"No verified game start for remaining classical round {round_number}")
    start = datetime.combine(date.fromisoformat(entry["date"]), time.fromisoformat(entry["start"]),
                             ZoneInfo(schedule["timezone"])).astimezone(timezone.utc)
    return entry, start


def immutable_record(round_number):
    path = freeze_path(round_number)
    relative = display_path(path)
    commit = _git("log", "-1", "--format=%H", "HEAD", "--", relative).decode().strip()
    if not commit:
        raise ValueError(f"No committed freeze for round {round_number}")
    data = _git("show", f"{commit}:{relative}")
    expected = sha256_bytes(data)
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError("Working freeze record differs from the committed blob")
    committed = datetime.fromisoformat(_git("show", "-s", "--format=%cI", commit).decode().strip())
    return json.loads(data), commit, committed, expected


def _pipeline(run):
    baseline_path = CONFIGS / "legacy_baseline.json"
    baseline = json.loads(baseline_path.read_bytes())
    run.artifact(baseline_path, input=True)
    manifest = ROOT / baseline["manifest"]
    if sha256_file(manifest) != baseline["manifest_sha256"]:
        raise ValueError("Baseline rollback manifest hash mismatch")
    run.artifact(manifest, input=True, digest=baseline["manifest_sha256"])
    entries = {row["path"]: row["sha256"] for row in json.loads(manifest.read_bytes())}
    release = _git("rev-parse", VERSION).decode().strip()
    bootstrap = _git("log", "-1", "--format=%H", "HEAD", "--", *BOOTSTRAP_CODE).decode().strip()
    code = {}
    for name in PIPELINE_CODE + BOOTSTRAP_CODE:
        digest = sha256_file(ROOT / name)
        commit = bootstrap if name in BOOTSTRAP_CODE else release
        if digest != sha256_bytes(_git("show", f"{commit}:{name}")):
            raise ValueError(f"Current source differs from the v3 live release: {name}")
        code[name] = digest
        run.artifact(ROOT / name, input=True, digest=digest)

    weight_path = ROOT / "data/models/personalizer_v1/weights.json"
    v1 = json.loads(weight_path.read_bytes())
    required = {"data/models/personalizer_v1/weights.json", "data/models/clock_context_v2/weights.json",
                "data/models/outcome_v1/weights.json"}
    required.update(f"data/prepared/v2_review/{name}" for name in v1["config"]["input_sha256"])
    assets = {}
    for name, expected in entries.items():
        if (name in required
                or Path(name).name in {"dsc-150m-v1.safetensors", "dsc-150m-v1.json"}
                or expected == v1["config"]["stockfish_sha256"]):
            path = ROOT / name
            if sha256_file(path) != expected:
                raise ValueError(f"Frozen v3 prediction asset has changed: {name}")
            assets[name] = expected
            run.artifact(path, input=True, digest=expected)
    if (not required <= assets.keys() or v1["config"]["stockfish_sha256"] not in assets.values()
            or not {"dsc-150m-v1.safetensors", "dsc-150m-v1.json"} <= {Path(name).name for name in assets}):
        raise ValueError("The baseline is missing a required v3 prediction artifact")
    outcome = json.loads((ROOT / "data/models/outcome_v1/weights.json").read_bytes())
    return {
        "release_commit": release, "bootstrap_commit": bootstrap, "code": code, "assets": assets,
        "legacy_manifest_sha256": baseline["manifest_sha256"],
        "weights_sha256": assets["data/models/personalizer_v1/weights.json"],
        "preprocessing": {"policy": "DSC-150M history", "precision": "fp32", "venue": "otb",
                          "rating_system": "fide", "format": "classical", "use_history": None,
                          "board_and_clocks": "public feed prefix only"},
        "engine": {"binary_sha256": v1["config"]["stockfish_sha256"], "nodes": v1["config"]["nodes"],
                   "threads": 4, "hash_mb": 256, "multipv": 5, "clear_hash_each_position": False},
        "display_engines": {"threads": 1, "hash_mb": 256, "risk_nodes": 1_000_000,
                            "outcome_nodes": outcome["config"]["nodes"]},
        "repertoire_inputs": {"opening_index": "data/prepared/v2_review/classical_historical.jsonl",
                              "sha256": assets["data/prepared/v2_review/classical_historical.jsonl"]},
        "legacy_data_sha256": v1["config"]["input_sha256"],
        "runtime": {name: importlib.metadata.version(name) for name in ("torch", "chess", "numpy", "scipy", "requests", "chessds-dsc")},
    }


def _record(round_number, run, *, late):
    entry, start = scheduled_round(round_number)
    now = utc_now()
    deadline = start - timedelta(minutes=30)
    if now >= deadline and not late:
        raise ValueError("The pre-game freeze deadline has passed")
    state_path = CONFIGS / "match_state.json"
    schedule_path = CONFIGS / "schedule.json"
    match = json.loads(state_path.read_bytes())
    score = match["before_round"].get(str(round_number))
    if score is None or sum(score.values()) != round_number - 1 or max(score.values()) >= 7.5:
        raise ValueError("Verified pre-game scores for an active match are required")
    for path in (state_path, schedule_path):
        run.artifact(path, input=True)
    pipeline = _pipeline(run)
    preceding = {key: value for key, value in match["results"].items() if int(key) < round_number}
    sources = {key: value for key, value in match["sources"].items() if int(key) < round_number}
    return {"model_id": VERSION, "round": round_number, "round_id": entry["round_id"],
            "recorded_at_utc": now.isoformat(), "game_start_utc": start.isoformat(),
            "deadline_utc": deadline.isoformat(), "score_before": score, "preceding_rounds": preceding,
            "preceding_sources": sources, "schedule_sha256": sha256_file(schedule_path),
            "pipeline": pipeline, "pipeline_sha256": sha256_obj(pipeline), "prospective": now < deadline and not late}


def freeze(round_number, run, *, late=False):
    path = freeze_path(round_number)
    relative = display_path(path)
    with exclusive_file_lock(FREEZES / "publish.lock"):
        committed = bool(_git("cat-file", "-e", f"HEAD:{relative}", check=False) is not None)
        if not committed:
            record = _record(round_number, run, late=late)
            atomic_write_json(path, record)
            _git("add", "-f", "--", relative)
            _git("commit", "-m", f"cp4: freeze v3 pipeline for Game {round_number}", "--only", "--", relative)
        record, commit, time_committed, checksum = immutable_record(round_number)
        deadline = datetime.fromisoformat(record["deadline_utc"])
        prospective = record["prospective"] and time_committed < deadline
        journal = HashChainedJournal(LEDGER)
        if not LEDGER.exists() or not any(row.get("freeze_sha256") == checksum for row in read_jsonl(LEDGER)):
            journal.append({"model_id": VERSION, "round": round_number, "ts": utc_now().isoformat(),
                            "freeze_sha256": checksum, "freeze_commit": commit, "prospective": prospective})
        run.artifact(path, digest=checksum)
        run.artifact(LEDGER)
        run.log(f"Game {round_number} v3 pipeline committed at {commit}. Prospective: {prospective}")
        return record, commit, prospective
