"""Open-split access and metadata-only inspection of sealed splits."""

import json

import pyarrow.parquet as pq

from cp4.common.hashing import sha256_file
from cp4.common.io import exclusive_file_lock, read_jsonl
from cp4.common.journal import HashChainedJournal
from cp4.common.paths import CONFIGS, DATA, ROOT
from cp4.common.runrec import utc_now

from .splits import CLASSIFIED_SPLITS, SEALED


MANIFEST = DATA / "manifests/splits_v1.json"
ANCHOR = CONFIGS / "splits_v1.sha256"
ACCESS_LOG = DATA / "ledger/access_ledger.jsonl"
RESTRICTED = SEALED | {"WCC-PROSPECTIVE"}
SEALED_METADATA = ["game_id", "event_key", "dump_month", "format", "venue", "date_best", "date_uncertain", "split"]


class SealedSplitAccess(PermissionError):
    pass


def read_manifest():
    expected = ANCHOR.read_text(encoding="utf-8").strip()
    if sha256_file(MANIFEST) != expected:
        raise ValueError("Split manifest no longer matches its frozen hash")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def load_split(name, purpose, *, confirmatory=False, prereg=None):
    if name not in CLASSIFIED_SPLITS:
        raise ValueError(f"Unknown split: {name}")
    if name in RESTRICTED and (purpose != "features" or confirmatory or prereg is not None):
        # The dedicated WP-18 runner will reserve an unused split before reading labels.
        raise SealedSplitAccess(f"{name} permits only feature metadata through this loader")
    path = _verified_shard(name)
    if name in RESTRICTED:
        HashChainedJournal(ACCESS_LOG).append({"ts": utc_now().isoformat(), "split": name,
                                              "purpose": "feature_metadata", "breach": False,
                                              "model_id": None, "prereg_sha": None, "look": None})
    return pq.read_table(path, columns=SEALED_METADATA if name in RESTRICTED else None).to_pandas()


def _verified_shard(name):
    spec = read_manifest()["splits"][name]
    path = ROOT / spec["path"]
    if sha256_file(path) != spec["sha256"]:
        raise ValueError(f"Dataset shard hash mismatch for {name}")
    return path


def open_batches(name, columns=None, *, batch_size=2048):
    if name not in CLASSIFIED_SPLITS or name in RESTRICTED:
        raise SealedSplitAccess(f"{name} is outside open development")
    yield from pq.ParquetFile(_verified_shard(name)).iter_batches(batch_size=batch_size, columns=columns)


def reserve_sealed_usage(names, *, model_id, lineage, prereg_sha):
    """Reserve splits after the dedicated runner has verified the committed preregistration."""
    requested = set(names)
    if not requested or not requested <= SEALED:
        raise ValueError("A confirmatory reservation must identify sealed evaluation splits")
    manifest = read_manifest()
    specs = {name: manifest["splits"][name] for name in requested}
    if any(spec["games"] == 0 for spec in specs.values()):
        raise SealedSplitAccess("An empty split has no confirmatory labels to reserve")
    split_hashes = {name: spec["sha256"] for name, spec in specs.items()}
    with exclusive_file_lock(ACCESS_LOG.with_name("confirmatory_reservation.lock")):
        journal = HashChainedJournal(ACCESS_LOG)
        ok, bad = journal.verify(ACCESS_LOG)
        if not ok:
            raise SealedSplitAccess(f"Sealed access ledger failed verification at row {bad}")
        if ACCESS_LOG.exists():
            for row in read_jsonl(ACCESS_LOG):
                if row.get("purpose") == "confirmatory_access" or row.get("breach"):
                    prior = row.get("split_sha256s", {})
                    if requested & (prior.keys() | {row.get("split")}) or set(split_hashes.values()) & set(prior.values()):
                        raise SealedSplitAccess("A requested split already has a reservation or breach")
        return journal.append({"ts": utc_now().isoformat(), "split": None, "model_id": model_id,
                               "lineage": lineage, "prereg_sha": prereg_sha, "look": 1, "breach": False,
                               "purpose": "confirmatory_access", "split_sha256s": split_hashes})
