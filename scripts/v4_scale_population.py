"""Queue independent, checkpointed WP-15 windows through 200,000 positions."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp4.common import guard
from cp4.common.guard import HeavyWindowClosed
from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import append_jsonl_fsync, atomic_write_json, exclusive_file_lock
from cp4.common.paths import CONFIGS, DATA, ROOT
from cp4.common.runrec import RunRecord, utc_now
from cp4.features.runtime import ComputeWindow, Progress
from scripts.v4_training_runtime import WorkControl, controlled_runtime
from scripts.v4_training_settings import OperatorHold, Settings


PLAN = CONFIGS / "wp15_scale.json"
BUDGET = CONFIGS / "engine_wp15.json"
MIXED_PLAN = CONFIGS / "wp15_mixed_budget.json"
BASE = DATA / "wp15"
ADMISSION_INTERVAL = 120
RUN_AGAIN = 75
GATE_HALT = 3
PRE_CONTROL_LAUNCHER = "d73fb30c47957f2469d70245e469c38b2f8fb8d63fa53763ff6765c3742b3689"
PRE_MIXED_LAUNCHER = "38db7d05f6606f1b175c3adc26fc4c31f4d091faa0a5c1057182fe6a306ea8e0"
PRE_QUIET_GIT_LAUNCHER = "fead53f4f624c2a3c9396b1a48f128d819a02dea238b6f8509537786e68645fe"
PRE_QUIET_GIT_FREEZE = "9d7d5b3e14e16fe9ebc0f113cd1a471b7370d04999ca42878691233ccf9f63f2"
CST = ZoneInfo("America/Chicago")


class StorageLimit(RuntimeError):
    pass


def read(path):
    return json.loads(path.read_bytes())


def committed(path):
    relative = path.relative_to(ROOT).as_posix()
    saved = subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=ROOT)
    if json.loads(saved) != read(path):
        raise ValueError(f"Working file differs from the committed decision: {relative}")
    return json.loads(saved)


def pin(overrides=None):
    paths = sorted((ROOT / "cp4").rglob("*.py"))
    paths += [Path(__file__).resolve(), ROOT / "scripts/v4_fetch_round.py", ROOT / "tests/cp4/test_wp15.py",
              ROOT / "tests/cp4/test_population.py",
              CONFIGS / "dsc.json", CONFIGS / "samples_v1.sha256", CONFIGS / "splits_v1.sha256",
              CONFIGS / "pilot_engine_budget_v1.json", CONFIGS / "engine_budget.json", PLAN, BUDGET]
    overrides = overrides or {}
    return sha256_obj({path.relative_to(ROOT).as_posix():
                       overrides[path] if path in overrides else sha256_file(path) for path in paths})


def compatible_pins():
    # The legacy freeze helper only changed how Windows launches Git.
    launcher = Path(__file__).resolve()
    freeze = ROOT / "cp4/legacy/v3_freeze.py"
    predecessors = (PRE_CONTROL_LAUNCHER, PRE_MIXED_LAUNCHER, PRE_QUIET_GIT_LAUNCHER)
    return {pin()} | {pin({launcher: previous, freeze: PRE_QUIET_GIT_FREEZE}) for previous in predecessors}


def pinned_campaign(campaign_id):
    receipt = BASE / campaign_id[:16] / "cuda_reproducibility.json"
    if not receipt.exists():
        return pin()
    snapshot = read(receipt)["pin"]
    if snapshot not in compatible_pins():
        raise ValueError("This campaign's verified training inputs have changed")
    return snapshot


def preflight():
    config, budget = committed(PLAN), committed(BUDGET)
    evidence = (ROOT / budget["pilot_report"]).resolve()
    s1 = (ROOT / config["s1_report"]).resolve()
    for report, digest in ((evidence, budget["pilot_report_sha256"]), (s1, config["s1_report_sha256"])):
        if not report.is_relative_to(DATA / "reports") or sha256_file(report) != digest:
            raise ValueError(f"Frozen development report verification failed: {report}")
    if read(evidence)["decision"] != budget["decision"] or budget["decision"].get("status") != "selected":
        raise ValueError("Engine budget lacks a matching completed selection")
    if read(CONFIGS / "pilot_engine_budget_v1.json")["arms"][budget["arm"]] != budget["recipe"]:
        raise ValueError("WP-15 budget parameters do not match the measured recipe")
    if (read(s1)["gate"] != "PASS" or config["stages"] != [50_000, 100_000, 200_000]
            or config["tuning_split"] != "POP-VAL" or config["accuracy_guard_split"] != "TGT-VAL"
            or config["inspected_target_split"] != "TGT-DEV-C" or config["post_window_development"] != "POSTWIN-DEV"):
        raise ValueError("WP-15 requires the G1 pass and the frozen open scaling sequence")
    if config["minimum_free_gib"] < 40 or config["workers"] > 14 or config["initial_hpo_trials_per_family"] > 30:
        raise ValueError("WP-15 resource bounds exceed the approved limits")
    row = read(s1)["E-LC"]["settf"]
    gain = (sum(row["top1_by_seed"][-1]) - sum(row["top1_by_seed"][-2])) / 3
    if gain < config["g2"]["minimum_doubling_gain"]:
        raise ValueError("S1 measured signal does not admit the first scaling block")
    return config, budget, sha256_obj([config, budget]), gain


def volumes():
    system = os.environ.get("SystemDrive", ROOT.drive) if os.name == "nt" else "/"
    return tuple(dict.fromkeys((ROOT.anchor, str(Path(system + "/")))))


def disk_floor(config, extra=0):
    minimum = int(config["minimum_free_gib"] * 2**30) + extra
    for path in volumes():
        free = shutil.disk_usage(path).free
        if free < minimum:
            raise StorageLimit(f"{path} has {free / 2**30:.2f} GiB free. The next write needs {minimum / 2**30:.2f} GiB free.")


def unfinished_game(now=None):
    schedule, local, state = guard._inputs(now)
    cutoff = schedule["stop_jobs_by"]
    for day in guard._eligible_days(schedule, state):
        date = local.date().isoformat()
        if day["date"] < date or (day["date"] == date and local.strftime("%H:%M") >= cutoff):
            if not guard._finished(day, state):
                return day
    return None


class ScaleWindow(ComputeWindow):
    def __init__(self, config, control=None):
        self.config = config
        self.control = control
        self.last_disk = -10.0
        day = unfinished_game()
        if day is not None:
            raise HeavyWindowClosed(f"Waiting for Game {day['round']} final result and V3 final report")
        super().__init__()

    def check(self, reserve_s=0):
        super().check(reserve_s)
        if self.control is not None:
            self.control.check()
        now = monotonic()
        if now - self.last_disk >= 1 or reserve_s >= 100:
            disk_floor(self.config, extra=512 * 2**20)
            self.last_disk = now


def archive_finished_round(day, run):
    """Use the existing public-PGN verifier after a production V3 final observation."""
    round_id, number = day.get("round_id"), day["round"]
    _, _, state = guard._inputs(None)
    if not round_id or number > 14 or state.get("results", {}).get(str(number)):
        return False
    for path in guard.LIVE_RUNS.glob("live_*/live_report.json"):
        try:
            with path.with_name("events.jsonl").open(encoding="utf-8") as stream:
                context = json.loads(stream.readline())
            result = read(path)
        except (OSError, ValueError):
            continue
        if (context.get("mode") != "live" or context.get("round") != number or context.get("round_id") != round_id
                or result.get("status") != "finished"
                or result.get("context_extension", {}).get("observed_final_result") not in guard.FINAL_RESULTS):
            continue
        run.log(f"Archiving the final public PGN after the completed V3 report for Game {number}")
        try:
            return subprocess.run([sys.executable, "-B", "scripts/v4_fetch_round.py", "--round", str(number),
                                   "--round-id", round_id], cwd=ROOT, timeout=90).returncode == 0
        except subprocess.TimeoutExpired:
            run.log("The post-game PGN verifier timed out. Admission remains closed.")
            return False
    return False


def anchor(report, path, snapshot, campaign_id, run):
    """Commit the measured stage decision and exact checkpoint references."""
    target = CONFIGS / "wp15_artifacts" / f"{campaign_id[:12]}-{report['n']}.json"
    leader = report["leader"]
    norm = leader["norm"]
    if sha256_file(Path(norm["path"])) != norm["sha256"]:
        raise ValueError("Selected WP-15 normalization no longer matches the recorded study")
    for model in leader["models"]:
        weights = DATA / "models/population" / model["model_id"] / model["weight_file"]
        if sha256_file(weights) != model["weight_sha256"]:
            raise ValueError(f"Selected WP-15 checkpoint digest differs at {weights}")
    artifact = {"positions": report["n"], "gate": report["gate"], "engine_arm": report["arm"],
                "code_and_input_pin": snapshot, "report": path.relative_to(ROOT).as_posix(), "report_sha256": sha256_file(path),
                "models": leader["models"], "normalization": leader["norm"],
                "ensemble_temperature": leader["ensemble_temperature"], "study": leader["identity"],
                "feature_determinism": report["determinism"]}
    if target.exists() and read(target) != artifact:
        raise ValueError("A prior immutable scaling-stage record differs")
    if not target.exists():
        atomic_write_json(target, artifact)
    position = target.relative_to(ROOT).as_posix()
    existing = subprocess.run(["git", "show", f"HEAD:{position}"], cwd=ROOT, capture_output=True, check=False)
    if existing.returncode == 0:
        if json.loads(existing.stdout) != artifact:
            raise ValueError("Committed WP-15 stage record differs")
    else:
        subprocess.run(["git", "add", "--", position], check=True, cwd=ROOT)
        subprocess.run(["git", "commit", "--only", "-m", f"Record verified WP-15 result at {report['n']:,} positions", "--", position],
                       check=True, cwd=ROOT)
    run.artifact(target)


def progress_entry(campaign_id, message):
    """Record stage and terminal decisions once in the project journal."""
    journal = ROOT / "docs/v4/PROGRESS.md"
    key = sha256_obj([campaign_id, message])[:16]
    with exclusive_file_lock(BASE / "progress.lock"):
        with journal.open("a+", encoding="utf-8") as stream:
            stream.seek(0)
            if f"<!-- wp15-{key} -->" in stream.read():
                return
            stamp = datetime.now(CST).strftime("%Y-%m-%d %H:%M %Z")
            stream.write(f"\n- {stamp} WP-15. {message} <!-- wp15-{key} -->\n")
            stream.flush()
            os.fsync(stream.fileno())


def estimate_features(config, positions, previous):
    extra = 0 if previous else sum(config["open_validation_positions"].values()) + 2_000
    return {arm: round((positions - previous + extra) / rate / 3_600, 2)
            for arm, rate in config["positions_per_second"].items()}


def mixed_study(plan, config, campaign_id, snapshot, runtime_sha, window, progress, run):
    from scripts import v4_wp15_mixed

    deep, total = plan["deep_positions"], plan["total_positions"]
    if (type(deep) is not int or not 0 < deep < total or total != config["stages"][0]
            or plan["classification"] != "inspected development" or plan["validation_budget"] != "medium"):
        raise ValueError("The mixed-budget plan must stop at the first stage and use open medium-budget evaluation")
    source = Path(v4_wp15_mixed.__file__).relative_to(ROOT).as_posix()
    committed_source = subprocess.check_output(["git", "rev-parse", f"HEAD:{source}"], cwd=ROOT).strip()
    working_source = subprocess.check_output(["git", "hash-object", source], cwd=ROOT).strip()
    if working_source != committed_source:
        raise ValueError("Commit the mixed-budget implementation before feature access")
    study_id = sha256_obj([campaign_id, plan])
    directory = BASE / f"mixed-{study_id[:12]}" / f"stage_{total:06d}"
    report_path = directory / "report.json"
    study_pin = sha256_obj([snapshot, runtime_sha, working_source.decode(), plan])
    admission = directory / "admission.json"
    provenance = {"code_and_input_pin": study_pin, "original_campaign": campaign_id, "plan": plan}
    if admission.exists() and read(admission) != provenance:
        raise ValueError("Mixed-budget training inputs changed after admission")
    if not admission.exists():
        disk_floor(config, extra=8 * 2**30)
        atomic_write_json(admission, provenance)
    if not report_path.exists():
        progress.write(force=True, stage="WP-15 mixed-budget study", dataset=f"{deep:,} deep + {total - deep:,} medium",
                       total=total, processed=deep, checkpointed=deep)
        report = v4_wp15_mixed.experiment(directory, plan, config, window, progress, run)
        atomic_write_json(report_path, {**report, **provenance})
    report = read(report_path)
    if report["code_and_input_pin"] != study_pin:
        raise ValueError("Saved mixed-budget report belongs to different inputs")
    run.artifact(report_path)
    anchor(report, report_path, study_pin, study_id, run)
    progress_entry(study_id, f"Completed the exploratory {deep:,}-deep plus {total - deep:,}-medium study. "
                   f"Result `{report['gate']}` in `{report_path.relative_to(ROOT).as_posix()}`. "
                   "The formal G2 decision is still pending.")
    progress.write(force=True, stage="WP-15 mixed-budget evaluation saved",
                   dataset="50,000 unique positions · review", total=total, processed=total, checkpointed=total)
    return GATE_HALT


def worker(config, budget, campaign_id, snapshot, gain, run, progress):
    if snapshot not in compatible_pins():
        raise ValueError("Queued feature, training or manifest inputs changed. The saved checkpoints were retained.")
    control = WorkControl(Settings(), progress)
    control.read()
    window = ScaleWindow(config, control)
    window.check(150)
    # Set CUBLAS before the worker imports Torch or initializes CUDA.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    from cp4.common.winpower import keep_awake
    from cp4.wp15 import Stage

    if not torch.cuda.is_available():
        raise RuntimeError("The approved population experiment requires the laptop CUDA device")
    torch.backends.mha.set_fastpath_enabled(False)
    root = BASE / campaign_id[:16]
    check = root / "cuda_reproducibility.json"
    previous = None
    controls = [Path(__file__).with_name(name) for name in
                ("v4_scale_population.py", "v4_training_settings.py", "v4_training_runtime.py", "v4_training_fit.py")]
    fixture = ROOT / "tests/cp4/test_training_control.py"
    runtime_sha = sha256_obj({path.name: sha256_file(path) for path in [*controls, fixture]})
    managed = root / f"managed_cuda_{runtime_sha[:16]}.json"
    with keep_awake(), controlled_runtime(control, window):
        if not check.exists():
            window.check(180)
            progress.write(force=True, stage="WP-15 CUDA resume verification")
            subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "tests/cp4/test_wp15.py", "-k", "cuda_resume"],
                           cwd=ROOT, check=True, timeout=90, env={**os.environ, "CP4_WP15_VERIFY_CUDA": "1"})
            atomic_write_json(check, {"status": "passed", "pin": snapshot, "torch": str(torch.__version__),
                                      "fixture": "strict SET CUDA train and interrupted resume"})
            run.artifact(check)
        elif read(check) != {"status": "passed", "pin": snapshot, "torch": str(torch.__version__),
                            "fixture": "strict SET CUDA train and interrupted resume"}:
            raise ValueError("CUDA reproducibility receipt differs from the campaign")
        if not managed.exists():
            window.check(180)
            progress.write(force=True, stage="WP-15 managed CUDA resume verification")
            subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "tests/cp4/test_training_control.py", "-k", "cuda"],
                           cwd=ROOT, check=True, timeout=90, env={**os.environ, "CP4_WP15_VERIFY_CUDA": "1"})
            atomic_write_json(managed, {"status": "passed", "pin": snapshot, "runtime_sha256": runtime_sha,
                                        "torch": str(torch.__version__)})
        if read(managed) != {"status": "passed", "pin": snapshot, "runtime_sha256": runtime_sha, "torch": str(torch.__version__)}:
            raise ValueError("Managed CUDA reproducibility receipt differs from the campaign")
        run.artifact(managed)
        if MIXED_PLAN.exists():
            return mixed_study(committed(MIXED_PLAN), config, campaign_id, snapshot, runtime_sha, window, progress, run)
        for i, n in enumerate(config["stages"]):
            window.check(150)
            following = config["stages"][i + 1] if i + 1 < len(config["stages"]) else None
            directory = root / f"stage_{n:06}"
            report_file = directory / "report.json"
            if previous and previous["gate"] != "pass":
                raise ValueError("The prior stage did not admit further extraction")
            if not report_file.exists():
                # Leave the disk floor plus capacity for retained feature, tensor and model checkpoints.
                disk_floor(config, extra=8 * 2**30)
                prior_count = previous["n"] if previous else 0
                estimate = {"positions": n, "missing_population_positions_per_budget": n - prior_count,
                            "new_open_validation_positions": {} if previous else config["open_validation_positions"],
                            "projected_extraction_hours_by_budget_before_reuse_or_mixed": estimate_features(config, n, prior_count),
                            "off_hours": "checkpointed across verified windows", "measured_s1_set_doubling_gain": gain,
                            "population_evidence": previous.get("growth") if previous else None}
                admission = directory / "admission.json"
                if admission.exists() and read(admission) != estimate:
                    raise ValueError("The recorded G2 stage admission differs")
                if not admission.exists():
                    atomic_write_json(admission, estimate)
                progress.write(force=True, stage=f"WP-15 stage {n:,}", total=n, processed=0, checkpointed=0)
                report = Stage(directory, n, following, config, budget, window, progress, run, previous).run()
                report.update(code_and_input_pin=snapshot, reproducibility=read(check), stage=n)
                atomic_write_json(report_file, report)
                run.artifact(report_file)
            report = read(report_file)
            if report["code_and_input_pin"] != snapshot or report["n"] != n:
                raise ValueError("Saved WP-15 stage belongs to a different campaign")
            anchor(report, report_file, snapshot, campaign_id, run)
            run.log(f"WP-15 {n:,} positions: {report['gate']}. Report {report_file}")
            step = (f"Resume with the {following:,}-position block." if report["gate"] == "pass"
                    else "The 200,000-position objective completed." if report["gate"] == "complete"
                    else "The gate halted scaling and retained the completed studies.")
            progress_entry(campaign_id, f"The {n:,}-position block returned `{report['gate']}` with "
                           f"the `{report['arm']}` budget. {step} "
                           f"Report `{report_file.relative_to(ROOT).as_posix()}`.")
            previous = report
            if report["gate"] != "pass" and report["gate"] != "complete":
                return GATE_HALT
    return 0


def queue(config, campaign_id, snapshot, run, progress):
    recent_archives = {}
    controls = Settings()
    registration = {"campaign": campaign_id, "pin": snapshot, "goal": config["stages"][-1],
                    "pid": os.getpid(), "run": str(run.path.relative_to(ROOT)), "registered_utc": utc_now().isoformat()}
    progress.write(force=True, state="waiting", dataset="Verified off-hours admission", total=config["stages"][-1],
                   control_supported=True)
    atomic_write_json(run.path / "launch.json", registration)
    run.log(f"WP-15 independent queue registered for {registration['goal']:,} positions")

    def wait_for_command(revision):
        for _ in range(ADMISSION_INTERVAL):
            sleep(1)
            if controls.read()["revision"] != revision:
                break

    while True:
        settings = controls.read()
        control = {"control_supported": True, "control_revision": settings["revision"],
                   "control_intent": settings["intent"]}
        if settings["intent"] != "run":
            progress.write(state=settings["intent"], dataset="Checkpoint retained", error=None, **control)
            sleep(1)
            continue
        day = unfinished_game()
        if day is not None:
            if not guard.championship_managed() and monotonic() - recent_archives.get(day["round"], -900) >= 600:
                recent_archives[day["round"]] = monotonic()
                if archive_finished_round(day, run):
                    continue
            progress.write(force=True, state="waiting", dataset=f"Game {day['round']} compute blackout",
                           error="Waiting for the verified public result and final accuracy report", **control)
            wait_for_command(settings["revision"])
            continue
        try:
            ScaleWindow(config).check(180)
        except HeavyWindowClosed as error:
            progress.write(force=True, state="waiting", dataset="Game-day cutoff", error=str(error), **control)
            wait_for_command(settings["revision"])
            continue
        progress.write(force=True, state="dispatched", dataset="Independent extraction and training worker", error=None, **control)
        code = subprocess.run([sys.executable, "-B", __file__, "--worker-pin", snapshot], cwd=ROOT).returncode
        if code == RUN_AGAIN:
            run.log("The worker exited at a checkpoint")
            sleep(1)
            continue
        if code not in (0, GATE_HALT):
            raise RuntimeError(f"WP-15 worker exited with code {code}; inspect its saved run record")
        return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--worker-pin", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config, budget, campaign_id, gain = preflight()
    disk_floor(config, extra=512 * 2**20)
    if args.preflight:
        day = unfinished_game()
        print(json.dumps({"campaign": campaign_id, "arm": budget["arm"], "stages": config["stages"],
                          "waiting_for_round": day["round"] if day else None, "g2_seed_mean_gain": gain}))
        return 0
    with RunRecord(Path(__file__), {"campaign": campaign_id, "mode": "worker" if args.worker_pin else "queue"}) as run:
        progress = Progress(run, "WP-15 scaling campaign")
        try:
            if args.worker_pin:
                exit_code = worker(config, budget, campaign_id, args.worker_pin, gain, run, progress)
            else:
                with exclusive_file_lock(BASE / "queue.lock"):
                    exit_code = queue(config, campaign_id, pinned_campaign(campaign_id), run, progress)
            state = "complete" if exit_code == 0 else "gate review"
            progress.write(force=True, state=state, eta_s=0, positions_per_s=None)
            append_jsonl_fsync(BASE / "history.jsonl", {"utc": utc_now().isoformat(), "campaign": campaign_id,
                                                         "run": str(run.path.relative_to(ROOT)), "state": state})
            return exit_code
        except OperatorHold as error:
            progress.write(force=True, state=error.intent, error=str(error), positions_per_s=None, eta_s=None, pacing_wait=False)
            run.log(str(error))
            return RUN_AGAIN
        except HeavyWindowClosed as error:
            progress.write(force=True, state="paused", error=str(error), positions_per_s=None, eta_s=None)
            run.log(str(error))
            return RUN_AGAIN
        except Exception as error:
            progress.write(force=True, state="failed", error=str(error), positions_per_s=None, eta_s=None)
            progress_entry(campaign_id, f"The {run.value['config']['mode']} stopped on {type(error).__name__}. "
                           f"See `{run.path.relative_to(ROOT).as_posix()}` for the error and retained resume state.")
            raise


if __name__ == "__main__":
    sys.exit(main())
