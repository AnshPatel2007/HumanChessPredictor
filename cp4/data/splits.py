from datetime import date
import hashlib

from .dates import month_mid
from .timecontrol import WCC_SLUG


SALT = "cp4-split-v1"
SEALED = frozenset({"POP-TEST-A", "POP-TEST-B", "TGT-TEST", "POSTWIN-RESERVE"})
POP_POSTWIN = ("POSTWIN-DEV", "POSTWIN-RESERVE", "POP-TEST-A", "POP-TEST-B")
TARGET_FORMATS = {"classical", "rapid", "blitz"}
IDENTITY_CONFIRMED = {"fide_id", "fide_url", "name_strict"}
CLASSIFIED_SPLITS = frozenset({
    "POP-TRAIN", "POP-VAL", "POSTWIN-DEV", "TGT-TRAIN", "TGT-VAL", "TGT-DEV", "TGT-DEV-C",
    "TGT-OTHERFMT", "WCC-RETRO", "WCC-PROSPECTIVE", "BUFFER", "QUARANTINE", "EXCLUDED", *SEALED,
})


def hash_bucket(event_key):
    return int(hashlib.sha256(f"{SALT}|{event_key}".encode("utf-8")).hexdigest()[:8], 16) % 100


def _population_split(row):
    if (row["venue"] not in {"otb", "unknown"} or row["format"] not in TARGET_FORMATS
            or any(row[f"{side}_elo"] is None or row[f"{side}_elo"] < 2400 for side in ("white", "black"))):
        return "EXCLUDED"
    month = row["event_month"]
    if month <= "2026-06":
        return "POP-TRAIN"
    pgn_day = row["pgn_date"]
    if pgn_day is None or abs((pgn_day - month_mid(row["dump_month"])).days) > 31:
        return "BUFFER"
    if month <= "2026-08":
        return "POP-VAL"
    if month <= "2026-11":
        bucket = hash_bucket(row["event_key"])
        return POP_POSTWIN[(bucket >= 20) + (bucket >= 40) + (bucket >= 70)]
    return "EXCLUDED"


def _target_split(row, recent):
    fmt = row["format"]
    if row["game_id"] in recent:
        return "TGT-DEV-C" if fmt == "classical" else "TGT-DEV"
    if fmt not in TARGET_FORMATS:
        return "EXCLUDED"
    day = row["date_best"]
    boundaries = (date(2025, 7, 1), date(2026, 1, 1), date(2026, 11, 24))
    if row["date_uncertain"] and any(abs((day - boundary).days) <= 14 for boundary in boundaries):
        return "BUFFER"
    if day < boundaries[0]:
        return "TGT-TRAIN"
    if day < date(2026, 12, 1) and fmt in {"rapid", "blitz"}:
        return "TGT-OTHERFMT"
    if fmt == "classical":
        if day < boundaries[1]:
            return "TGT-VAL"
        if day < boundaries[2]:
            return "TGT-TEST"
    return "EXCLUDED"


def assign_split(row, recent):
    if row["quarantine_reason"]:
        return "QUARANTINE"
    if row["result"] not in {"1-0", "0-1", "1/2-1/2"}:
        return "EXCLUDED"
    candidates = [side for side in ("white", "black") if row[f"{side}_target"]]
    if any(row[f"{side}_identity"] not in IDENTITY_CONFIRMED for side in candidates):
        return "QUARANTINE"
    if row["broadcast_slug"] == WCC_SLUG:
        return "WCC-RETRO" if row["round_number"] in range(1, 8) else "WCC-PROSPECTIVE"
    if candidates:
        return _target_split(row, recent)
    return _population_split(row)
