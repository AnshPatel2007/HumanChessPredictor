"""Host monitoring using the installed Windows counters and Nvidia CLI."""

from contextlib import contextmanager
import csv
import json
import subprocess


NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CPU_COUNTERS = (r"\Processor Information(_Total)\% Processor Performance",
                r"\Processor Information(_Total)\Processor Frequency")


@contextmanager
def cpu_counters(path):
    with path.open("wb") as stream:
        try:
            proc = subprocess.Popen(["typeperf", *CPU_COUNTERS, "-si", "5"], stdout=stream,
                                    stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        except FileNotFoundError:
            yield
            return
        try:
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)


def read_cpu_counters(path):
    samples = []
    with path.open(encoding="utf-8", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) != 3:
                continue
            try:
                samples.append({"stamp": row[0], "performance_pct": float(row[1]), "frequency_mhz": float(row[2])})
            except ValueError:
                continue
    return samples


def stockfish_memory():
    command = ('Get-Process stockfish* -ErrorAction SilentlyContinue | '
               'Select-Object Id,WorkingSet64 | ConvertTo-Json -Compress')
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, creationflags=NO_WINDOW, check=False, timeout=10)
    if not result.stdout.strip():
        return []
    memory = json.loads(result.stdout)
    return memory if isinstance(memory, list) else [memory]


def gpu_snapshot():
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,temperature.gpu",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True,
                            creationflags=NO_WINDOW, check=False, timeout=10)
    rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    if result.returncode != 0 or not rows or len(rows[0]) != 4:
        return None
    name, total, used, temperature = rows[0]
    return {"gpu": name, "total_mib": int(total), "used_mib": int(used), "temperature_c": int(temperature)}
