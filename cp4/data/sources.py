from datetime import date
import hashlib
import re
import time

import requests

from collect_broadcast_archive import parse_checksums
from cp4.common.hashing import sha256_file
from cp4.common.io import atomic_path, atomic_write_bytes, atomic_write_json
from cp4.common.paths import DATA, ROOT, display_path


BASE = "https://database.lichess.org/broadcast/"
LICENCE = "CC BY-SA 4.0"
LICENCE_URL = "https://database.lichess.org/#broadcasts"
USER_AGENT = "ChessPredictor-research/0.1"
ARCHIVE = ROOT / "data/raw/broadcasts"
ARCHIVE_DIRS = (ARCHIVE / "2020-01_2025-11_archive", ARCHIVE / "2025-12_2026-10_archive")
NOVEMBER = ARCHIVE / "2026-11" / "lichess_db_broadcast_2026-11.pgn.zst"
MANIFEST = DATA / "manifests/sources.json"
CHECKSUMS_COPY = DATA / "archive/lichess_broadcast_sha256sums.txt"


def months():
    first, last = date(2020, 1, 1), date(2026, 11, 1)
    current = first
    while current <= last:
        yield current.strftime("%Y-%m")
        year, month = current.year, current.month
        current = date(year + (month == 12), month % 12 + 1, 1)


def public_get(session, url, run, **kwargs):
    for retry in range(6):
        response = session.get(url, timeout=(15, 90), **kwargs)
        if response.status_code != 429 or retry == 5:
            return response
        retry_after = response.headers.get("Retry-After", "")
        response.close()
        seconds = max(60, int(retry_after)) if retry_after.isdigit() else 60
        run.log(f"Lichess rate limited a request. Retrying after {seconds} s")
        time.sleep(seconds)


def _download_november(session, expected, run):
    if NOVEMBER.exists():
        if sha256_file(NOVEMBER) != expected:
            raise ValueError(f"Existing November archive has the wrong SHA-256: {NOVEMBER}")
        return
    url = BASE + NOVEMBER.name
    with public_get(session, url, run, stream=True) as response:
        response.raise_for_status()
        digest = hashlib.sha256()
        with atomic_path(NOVEMBER) as temporary:
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=2**20):
                    if chunk:
                        digest.update(chunk)
                        stream.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("November download does not match Lichess's published SHA-256")
    run.log(f"Downloaded and verified November archive ({NOVEMBER.stat().st_size:,} bytes)")


def inventory(run):
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        with public_get(session, BASE + "sha256sums.txt", run) as response:
            response.raise_for_status()
            raw = response.content
        current = parse_checksums(raw.decode("utf-8-sig"))
        if not current.get(NOVEMBER.name):
            raise ValueError("Lichess checksum listing does not include November 2026")
        atomic_write_bytes(CHECKSUMS_COPY, raw)
        run.artifact(CHECKSUMS_COPY)
        _download_november(session, current[NOVEMBER.name], run)

    archives = {}
    for directory in ARCHIVE_DIRS:
        checksum_path = directory / "sha256sums.txt"
        archived_checksums = parse_checksums(checksum_path.read_text(encoding="utf-8-sig"))
        run.artifact(checksum_path, input=True)
        for path in directory.glob("*.pgn.zst"):
            match = re.fullmatch(r"lichess_db_broadcast_(\d{4}-\d{2})\.pgn\.zst", path.name)
            if match is None or match[1] in archives:
                raise ValueError(f"Unexpected or duplicate monthly archive: {path}")
            archives[match[1]] = (path, archived_checksums.get(path.name), checksum_path)
    archives["2026-11"] = (NOVEMBER, None, None)
    if set(archives) != set(months()):
        raise ValueError(f"Missing or unexpected archive months: {sorted(set(archives) ^ set(months()))}")

    sources = []
    for month in months():
        path, archived, checksum_path = archives[month]
        digest = sha256_file(path)
        published = current.get(path.name)
        if digest == published:
            reference = CHECKSUMS_COPY
        elif digest == archived:
            # Revised upstream archives must never replace the original local inputs.
            reference = checksum_path
            run.log(f"{month}: kept the archived revision matching its saved official checksum")
        else:
            raise ValueError(f"No matching official checksum for {path}: {digest}")
        run.artifact(path, input=True, digest=digest)
        sources.append({"month": month, "path": display_path(path), "sha256": digest,
                        "size": path.stat().st_size, "url": BASE + path.name, "license": LICENCE,
                        "license_url": LICENCE_URL, "checksum_file": display_path(reference),
                        "current_published_sha256": published})
    result = {"source": "lichess_broadcast_dump", "checksums_url": BASE + "sha256sums.txt", "archives": sources}
    atomic_write_json(MANIFEST, result)
    run.artifact(MANIFEST)
    run.log(f"Verified {len(sources)} source archives ({sum(s['size'] for s in sources):,} bytes)")
    return result
