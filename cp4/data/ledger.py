"""Open-split access and metadata-only inspection of sealed splits."""

import json

import pyarrow.parquet as pq

from cp4.common.hashing import sha256_file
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
    manifest = read_manifest()
    spec = manifest["splits"][name]
    path = ROOT / spec["path"]
    if sha256_file(path) != spec["sha256"]:
        raise ValueError(f"Dataset shard hash mismatch for {name}")
    if name in RESTRICTED:
        HashChainedJournal(ACCESS_LOG).append({"ts": utc_now().isoformat(), "split": name,
                                              "purpose": "feature_metadata", "breach": False,
                                              "model_id": None, "prereg_sha": None, "look": None})
    return pq.read_table(path, columns=SEALED_METADATA if name in RESTRICTED else None).to_pandas()
