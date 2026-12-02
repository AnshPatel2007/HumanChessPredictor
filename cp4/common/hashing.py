import hashlib
import json


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_bytes(content):
    return hashlib.sha256(content).hexdigest()


def canonical_json(value):
    """Encode stable JSON. Callers apply any experiment-specific rounding first."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256_obj(value):
    return sha256_bytes(canonical_json(value))
