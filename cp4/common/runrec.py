from datetime import datetime, timezone
import platform
import subprocess
import sys
from uuid import uuid4

from .hashing import sha256_file
from .io import atomic_write_json
from .paths import ROOT, display_path


def utc_now():
    return datetime.now(timezone.utc)


def utc_stamp(now):
    return now.strftime("%Y%m%dT%H%M%S_%fZ")


def _git(root, *args):
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


class RunRecord:
    def __init__(self, script, config, *, root=ROOT):
        self.root = root
        self.start = utc_now()
        self.path = root / "data/v4/runs" / script.stem / utc_stamp(self.start)
        commit = _git(root, "rev-parse", "--verify", "HEAD")
        self.value = {
            "argv": sys.argv.copy(),
            "config": config,
            "git_commit": commit,
            "git_dirty": bool(_git(root, "status", "--porcelain")) if commit else None,
            "script_sha256": sha256_file(script),
            "host": {"platform": platform.platform(), "python": platform.python_version()},
            "start_utc": self.start.isoformat(),
            "end_utc": None,
            "status": "running",
            "input_sha256": {},
            "output_sha256": {},
        }

    def __enter__(self):
        try:
            self.path.mkdir(parents=True)
        except FileExistsError:
            self.path = self.path.with_name(f"{self.path.name}_{uuid4().hex[:12]}")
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
