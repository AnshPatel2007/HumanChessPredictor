"""Snapshot and verify the existing ChessPredictor installation before v4 edits."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

from v4_run_record import ROOT, RunRecord, atomic_write_json, display_path, sha256_file, utc_now


BACKUP = ROOT / "backups/v3_2026-12-02"
JOURNALS = ROOT / "data/v4/archive/journals_manifest_2026-12-02.json"
RESERVE_BYTES = 20 * 2**30
ALLOCATION_BYTES = 4096


@dataclass(frozen=True)
class Source:
    path: Path
    backup_path: Path
    size: int
    mtime_ns: int


def source_file(path, destination):
    if path.is_symlink() or path.is_junction() or not path.is_file():
        raise ValueError(f"Expected a regular backup source: {path}")
    stat = path.stat()
    return Source(path, destination, stat.st_size, stat.st_mtime_ns)


def source_tree(root, destination):
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        raise ValueError(f"Expected a regular backup source directory: {root}")
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Unexpected link in backup sources: {path}")
        if not path.is_dir():
            yield source_file(path, destination / path.relative_to(root))


def inventory(root):
    sources = [source_file(path, Path("code") / path.name) for path in sorted(root.glob("*.py"))]
    for folder in sorted((root / "data").iterdir()):
        if folder.name == "v4":
            continue
        destination = Path(folder.name) if folder.name in {"models", "prepared"} else Path("data") / folder.name
        if folder.is_dir():
            sources.extend(source_tree(folder, destination))
        else:
            sources.append(source_file(folder, destination))
    sources.extend(source_tree(root / "engines", Path("engines")))
    sources.extend(source_tree(root / ".venv", Path(".venv")))
    cache = Path.home() / ".cache/chessds-dsc"
    sources.extend(source_tree(cache, Path("dsc_cache")))
    override = os.environ.get("CHESSDS_DSC_CACHE")
    if override and Path(override).resolve() != cache.resolve():
        sources.extend(source_tree(Path(override).resolve(), Path("dsc_cache_override")))
    return sources


def preflight(parent, sources, *, reserve=RESERVE_BYTES):
    size = sum(source.size for source in sources)
    allocated = sum(-(-source.size // ALLOCATION_BYTES) * ALLOCATION_BYTES for source in sources)
    # Allow for records, filesystem metadata and the extra file during atomic replacement.
    required = allocated + len(sources) * ALLOCATION_BYTES + max(source.size for source in sources)
    free = shutil.disk_usage(parent).free
    if free < required + reserve:
        raise OSError(f"Backup needs {required:,} bytes plus {reserve:,} bytes of reserve; {free:,} bytes free")
    return size, required, free


def copy_source(source, staging):
    path = source.path
    destination = staging / source.backup_path
    digest = sha256_file(path)
    if not destination.is_file() or sha256_file(destination) != digest:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".cp4-copy")
        with path.open("rb") as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=2**20)
            dst.flush()
            os.fsync(dst.fileno())
        shutil.copystat(path, temporary)
        os.replace(temporary, destination)
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (source.size, source.mtime_ns):
        raise OSError(f"Source changed during backup: {path}")
    return {
        "path": display_path(path),
        "backup_path": source.backup_path.as_posix(),
        "size": source.size,
        "sha256": digest,
        "mtime": datetime.fromtimestamp(source.mtime_ns / 10**9, timezone.utc).isoformat(),
        "mtime_ns": source.mtime_ns,
    }


def verify(directory, manifest, log):
    mismatches = []
    for i, entry in enumerate(manifest, 1):
        path = directory / entry["backup_path"]
        if not path.is_file() or path.stat().st_size != entry["size"] or sha256_file(path) != entry["sha256"]:
            mismatches.append(entry["backup_path"])
        if i % 5000 == 0:
            log(f"Rehashed {i:,}/{len(manifest):,} backup files")
    return mismatches


def capture(run):
    if BACKUP.exists():
        raise FileExistsError(f"Backup already exists: {BACKUP}. Use --verify-existing to rehash it.")
    sources = inventory(ROOT)
    size, required, free_before = preflight(ROOT, sources)
    run.log(f"{len(sources):,} files, {size:,} source bytes, {required:,} required bytes, {free_before:,} free bytes")
    staging = BACKUP.with_name(BACKUP.name + ".staging")
    staging.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, source in enumerate(sources, 1):
        manifest.append(copy_source(source, staging))
        if i % 5000 == 0:
            run.log(f"Copied or validated {i:,}/{len(sources):,} files")
    expected_paths = {item["backup_path"] for item in manifest}
    extra_paths = {
        file.relative_to(staging).as_posix() for file in staging.rglob("*") if file.is_file()
    } - expected_paths - {"manifest.json", "verify.json"}
    if extra_paths:
        raise OSError(f"Unexpected files in staging: {sorted(extra_paths)}")
    atomic_write_json(staging / "manifest.json", manifest)
    mismatches = verify(staging, manifest, run.log)
    if inventory(ROOT) != sources:
        raise OSError("The source inventory changed during backup")
    free_after = shutil.disk_usage(staging).free
    verification = {
        "verified_utc": utc_now().isoformat(),
        "manifest_sha256": sha256_file(staging / "manifest.json"),
        "files": len(manifest),
        "source_bytes": size,
        "required_bytes": required,
        "reserve_bytes": RESERVE_BYTES,
        "free_bytes_before": free_before,
        "free_bytes_after_copy": free_after,
        "all_hashes_equal": not mismatches,
        "mismatches": mismatches,
    }
    atomic_write_json(staging / "verify.json", verification)
    if mismatches or free_after < RESERVE_BYTES:
        raise OSError("Backup verification or remaining disk space check failed. Staging retained.")
    staging.rename(BACKUP)
    return manifest


def journal_manifest(manifest):
    return [
        {key: entry[key] for key in ("path", "size", "sha256", "mtime")}
        for entry in manifest
        if entry["path"].startswith(("data/models/live_spectator", "data/models/session_recovery_v1/"))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    with RunRecord(Path(__file__), vars(args)) as run:
        manifest_path = BACKUP / "manifest.json"
        verification_path = BACKUP / "verify.json"
        if args.verify_existing:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            verification = json.loads(verification_path.read_text(encoding="utf-8"))
            if sha256_file(manifest_path) != verification["manifest_sha256"]:
                raise OSError("Backup manifest SHA-256 does not match the original verification")
            mismatches = verify(BACKUP, manifest, run.log)
            if mismatches:
                raise OSError(f"Backup hash mismatch: {mismatches}")
        else:
            manifest = capture(run)
        journals = journal_manifest(manifest)
        if JOURNALS.exists():
            if json.loads(JOURNALS.read_text(encoding="utf-8")) != journals:
                raise OSError(f"Existing journals manifest does not match {manifest_path}")
        else:
            atomic_write_json(JOURNALS, journals)
        run.artifact(manifest_path, input=args.verify_existing)
        run.artifact(verification_path, input=args.verify_existing)
        run.artifact(JOURNALS)
        run.log(f"Verified {len(manifest):,} files and recorded {len(journals):,} live/recovery artifacts")


if __name__ == "__main__":
    main()
