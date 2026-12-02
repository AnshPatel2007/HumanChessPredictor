"""Run records for v4 entry points, including the pre-Git safety backup."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]


def utc_now():
    return datetime.now(timezone.utc)


def utc_stamp(now):
    return now.strftime("%Y%m%dT%H%M%S_%fZ")


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path, obj):
    atomic_write_bytes(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def display_path(path, root=ROOT):
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()


@contextmanager
def exclusive_file_lock(path):
    """Serialize updates while allowing the OS to release the lock after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class RunRecord:
    def __init__(self, script, config, *, root=ROOT):
        self.root = root
        self.start = utc_now()
        self.path = root / "data/v4/runs" / script.stem / utc_stamp(self.start)
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=root, capture_output=True, text=True,
        )
        self.value = {
            "argv": sys.argv,
            "config": config,
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "script_sha256": sha256_file(script),
            "host": {"platform": platform.platform(), "python": platform.python_version()},
            "start_utc": self.start.isoformat(),
            "end_utc": None,
            "status": "running",
            "input_sha256": {},
            "output_sha256": {},
        }

    def __enter__(self):
        self.path.mkdir(parents=True)
        atomic_write_json(self.path / "run.json", self.value)
        self.log_file = (self.path / "run.log").open("x", encoding="utf-8")
        return self

    def log(self, message):
        self.log_file.write(f"{utc_now().isoformat()} {message}\n")
        self.log_file.flush()
        encoding = sys.stdout.encoding or "utf-8"
        print(message.encode(encoding, errors="backslashreplace").decode(encoding), flush=True)

    def artifact(self, path, *, input=False, digest=None):
        field = "input_sha256" if input else "output_sha256"
        self.value[field][display_path(path, self.root)] = digest or sha256_file(path)

    def __exit__(self, exc_type, exc, traceback):
        self.value.update(end_utc=utc_now().isoformat(), status="ok" if exc is None else "failed")
        if exc is not None:
            self.value["error"] = f"{exc_type.__name__}: {exc}"
            self.log(self.value["error"])
        self.log_file.close()
        atomic_write_json(self.path / "run.json", self.value)
