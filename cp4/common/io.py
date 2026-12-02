from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .hashing import canonical_json


@contextmanager
def atomic_path(path):
    """Publish a fully written temporary file on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_bytes(path, content):
    with atomic_path(path) as temporary:
        temporary.write_bytes(content)


def atomic_write_text(path, content):
    atomic_write_bytes(path, content.encode("utf-8"))


def atomic_write_json(path, value):
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def atomic_write_parquet(path, table, **options):
    import pyarrow.parquet as parquet

    with atomic_path(path) as temporary:
        parquet.write_table(table, temporary, **options)


def append_jsonl_fsync(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(record) + b"\n"
    with path.open("ab") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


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
