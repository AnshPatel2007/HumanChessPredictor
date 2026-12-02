"""Publish the frozen split manifest and audited, provenance-tagged game tables."""

from collections import Counter
import csv
import json

import pyarrow as pa

from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_path, atomic_write_json, atomic_write_parquet, atomic_write_text, read_jsonl
from cp4.common.journal import HashChainedJournal
from cp4.common.paths import DATA, LEGACY_PREPARED, display_path
from cp4.common.runrec import utc_now, utc_stamp

from . import dates, identity
from .dedup import canonical_game_id, reduce_games
from .ingest import STAGE_SCHEMA, archive_wcc, extraction_digest, verified_staged
from .ledger import ACCESS_LOG, ANCHOR, MANIFEST, RESTRICTED, read_manifest
from .sources import MANIFEST as SOURCES
from .splits import CLASSIFIED_SPLITS, POP_POSTWIN, SALT, SEALED, assign_split


GAME_SCHEMA = pa.schema(list(STAGE_SCHEMA) + [
    ("tour_id", pa.string()), ("event_month", pa.string()), ("date_best", pa.date32()), ("date_source", pa.string()),
    ("date_uncertain", pa.bool_()), ("in_dsc_window", pa.bool_()), ("twic_date_conflict", pa.bool_()),
    ("target_player", pa.string()), ("split", pa.string()),
])
GAME_SPLITS = MANIFEST.with_suffix(".parquet")
LEGACY_BASIS = LEGACY_PREPARED / "v3_identity_recovery"


def _read_legacy(aliases, rows, run):
    legacy = {}
    for label, name in (("HIST", "classical_historical"), ("RECENT", "classical_recent_validation"), ("WCC_1_6", "wcc_holdout")):
        path = LEGACY_BASIS / f"{name}.jsonl"
        run.artifact(path, input=True)
        ids = {g.get("game_id") or g["move_fingerprint"] for g in read_jsonl(path)}
        resolved = {canonical_game_id(gid, aliases) for gid in ids}
        legacy[label] = {"original_games": len(ids), "matched_games": len(resolved & rows.keys()),
                         "missing_games": len(resolved - rows.keys()), "resolved_ids": resolved}
    return legacy


def _write_csv(path, fields, records):
    with atomic_path(path) as temp, temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def _partition_audit(grouped):
    counts = {split: len({row["event_key"] for row in grouped[split]}) for split in POP_POSTWIN}
    total = sum(counts.values())
    shares = {split: counts[split] / total if total else 0.0 for split in POP_POSTWIN}
    return counts, shares, all(abs(shares[name] - goal) <= 0.05 for name, goal in zip(POP_POSTWIN, (0.2, 0.2, 0.3, 0.3), strict=True))


def _write_audit(run, audit):
    path = DATA / "reports" / f"data_audit_{utc_stamp(run.start)}"
    atomic_write_json(path.with_suffix(".json"), audit)
    run.artifact(path.with_suffix(".json"))
    lines = ["# Broadcast dataset audit", "", f"Git commit `{run.value['git_commit']}`.", "",
             "This audit lists game counts and provenance. No sealed move labels or metrics are included.", "",
             "| Split | Games | Event clusters |", "|---|---:|---:|"]
    for name, spec in audit["splits"].items():
        lines.append(f"| {name} | {spec['games']:,} | {spec['events']:,} |")
    lines += ["", "## Post-window event partition", ""]
    for name, share in audit["postwin_event_shares"].items():
        lines.append(f"- {name} {share:.1%}")
    lines += ["", "## Legacy reconciliation", ""]
    for name, record in audit["legacy_reconciliation"].items():
        lines.append(f"- {name} matched {record['matched_games']}/{record['original_games']} games.")
    lines += ["", f"TWIC-only records quarantined from use {audit['twic_only_games']:,}.",
              f"Deduplication decisions {audit['dedup_decisions']}.",
              f"The original event-level share check {'passed' if audit['partition_acceptance'] else 'failed'}."]
    result = path.with_suffix(".md")
    atomic_write_text(result, "\n".join(lines) + "\n")
    run.artifact(result)
    run.log(f"Data audit: {result}")


def finalize(run):
    if ANCHOR.exists():
        read_manifest()
        run.log("The existing split manifest matches its frozen hash")
        return
    run.artifact(SOURCES, input=True)
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))["archives"]
    recipe = extraction_digest()
    rows = []
    for source in sources:
        rows.extend(verified_staged(source, recipe, run))
    rows.extend(archive_wcc(run))
    run.log(f"Loaded {len(rows):,} staged game rows")
    published = dates.wcc_dates(run)
    crosscheck, twic_only = dates.twic_dates(run)
    starts, tours = dates.fetch_target_rounds(rows, run)
    dates.assign(rows, published, starts, crosscheck, tours=tours)
    ratings = identity.corroborate_targets(rows)
    unique, decisions, aliases = reduce_games(rows)
    by_id = {row["game_id"]: row for row in unique}
    legacy = _read_legacy(aliases, by_id, run)
    grouped = {split: [] for split in sorted(CLASSIFIED_SPLITS)}
    for row in sorted(unique, key=lambda row: row["game_id"]):
        targets = {row[f"{side}_target"] for side in ("white", "black")} - {None}
        row["target_player"] = "both" if len(targets) == 2 else next(iter(targets), "none")
        row["split"] = assign_split(row, legacy["RECENT"]["resolved_ids"])
        if row["split"] == "QUARANTINE" and not row["quarantine_reason"]:
            row["quarantine_reason"] = "unverified_target_identity"
        grouped[row["split"]].append(row)
    observed_wcc = {row["round_number"] for row in grouped["WCC-RETRO"]}
    if observed_wcc != set(range(1, 8)):
        raise ValueError(f"Expected official WCC Games 1–7, found rounds {sorted(observed_wcc)}")
    if sum(len(part) for part in grouped.values()) != len(by_id):
        raise ValueError("A game may be assigned only once")
    if legacy["RECENT"]["resolved_ids"] & {row["game_id"] for row in grouped["TGT-TEST"]}:
        raise ValueError("Inspected RECENT game reached the sealed target split")

    audit = {"splits": {name: {"games": len(part), "events": len({row["event_key"] for row in part}),
                               "formats": dict(Counter(row["format"] for row in part)),
                               "event_months": dict(Counter(row["event_month"] for row in part)),
                               "sources": dict(Counter(row["source"] for row in part))}
                        for name, part in grouped.items()},
             "legacy_reconciliation": {name: {k: v for k, v in rec.items() if k != "resolved_ids"} for name, rec in legacy.items()},
             "twic_only_games": twic_only, "dedup_decisions": dict(Counter(x["action"] for x in decisions))}
    counts, shares, passed = _partition_audit(grouped)
    audit.update(postwin_event_counts=counts, postwin_event_shares=shares, partition_acceptance=passed)
    _write_audit(run, audit)
    if not passed:
        raise ValueError("Post-window event shares exceeded the prespecified ±5 pp tolerance. Split manifest remains unfrozen.")

    candidates = DATA / "reports/near_duplicates.csv"
    fields = ("action", "kept_id", "other_id", "kept_file", "kept_index", "other_file", "other_index")
    _write_csv(candidates, fields, decisions)
    run.artifact(candidates)
    rating_path = DATA / "meta/target_ratings.csv"
    _write_csv(rating_path, ("date", "player", "elo"), ({"date": day, "player": player, "elo": elo}
                                                      for player, timeline in sorted(ratings.items()) for day, elo in timeline))
    run.artifact(rating_path)
    merge_rows = []
    manifest = {"schema_version": 1, "salt": SALT, "source_manifest_sha256": sha256_file(SOURCES),
                "extractor_sha256": recipe, "date_boundaries": ["2025-07-01", "2026-01-01", "2026-11-24"],
                "sealed": sorted(SEALED), "wcc_prospective_separate": True, "splits": {}}
    for name, part in grouped.items():
        bucket = "sealed_games" if name in RESTRICTED else "games"
        path = DATA / bucket / name / "part-000.parquet"
        atomic_write_parquet(path, pa.Table.from_pylist(part, schema=GAME_SCHEMA), compression="zstd")
        digest = sha256_file(path)
        run.artifact(path, digest=digest)
        manifest["splits"][name] = {"path": display_path(path), "sha256": digest, **audit["splits"][name]}
        merge_rows.extend({"game_id": row["game_id"], "split": name} for row in part)
    atomic_write_parquet(GAME_SPLITS, pa.Table.from_pylist(merge_rows), compression="zstd")
    run.artifact(GAME_SPLITS)
    manifest["membership_sha256"] = sha256_file(GAME_SPLITS)
    atomic_write_json(MANIFEST, manifest)
    run.artifact(MANIFEST)
    digest = sha256_file(MANIFEST)
    HashChainedJournal(ACCESS_LOG).append({"ts": utc_now().isoformat(), "split": None,
                                          "purpose": "register_manifest", "manifest_sha256": digest, "breach": False})
    atomic_write_text(ANCHOR, digest + "\n")
    run.artifact(ANCHOR)
    run.log(f"Split manifest frozen at {digest}; Git must record {display_path(ANCHOR)} before later use")
