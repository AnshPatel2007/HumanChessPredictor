"""Pace the verified WP-15 operations at their natural work boundaries."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from queue import SimpleQueue
from time import monotonic, sleep

from cp4.common.guard import HeavyWindowClosed
from scripts.v4_training_settings import OperatorHold


class WorkControl:
    def __init__(self, settings, progress, *, clock=monotonic, wait=sleep):
        self.settings, self.progress, self.clock, self.sleep = settings, progress, clock, wait
        self.last_read = -float("inf")
        self.last = None
        self.position_start = -float("inf")
        self.position_count = 0
        self.gpu_end = -float("inf")
        self.gpu_duration = 0

    def read(self):
        now = self.clock()
        if now - self.last_read >= .2:
            value = self.settings.read()
            if self.last is None or value["revision"] != self.last["revision"]:
                self.progress.write(force=True, control_supported=True, control_revision=value["revision"],
                                    control_intent=value["intent"],
                                    applied_mode=value["mode"], cpu_workers=value["cpu_workers"],
                                    gpu_duty=value["gpu_duty"], position_rate_limit=value["position_rate"])
            if self.last is not None and value["position_rate"] != self.last["position_rate"]:
                self.position_count = 0
                self.position_start = -float("inf")
            self.last, self.last_read = value, now
        return self.last

    def check(self):
        intent = self.read()["intent"]
        if intent != "run":
            raise OperatorHold(intent)

    def delay(self, *, gpu=False, paced=True):
        settings = self.read()
        now = self.clock()
        due = self.position_start + self.position_count / settings["position_rate"] if paced and settings["position_rate"] else now
        if gpu:
            due = max(due, self.gpu_end + self.gpu_duration * (100 / settings["gpu_duty"] - 1))
        return max(0, due - now)

    def mark(self, count):
        self.position_start, self.position_count = self.clock(), count

    def begin(self, count, window, *, gpu=False, paced=True):
        while True:
            window.check(15)
            delay = self.delay(gpu=gpu, paced=paced)
            if delay <= 0:
                break
            self.progress.write(pacing_wait=True)
            self.sleep(min(.25, delay))
        self.progress.write(pacing_wait=False)
        if paced:
            self.mark(count)
        return self.clock()

    def finish_gpu(self, start):
        self.gpu_end = self.clock()
        self.gpu_duration = max(0, self.gpu_end - start)


@contextmanager
def paced_engines(count, path, settings, control, window, factory):
    available = SimpleQueue()
    workers = [factory(path, settings) for _ in range(count)]
    for engine in workers:
        available.put(engine)

    def analyze(item):
        engine = available.get()
        try:
            return engine.analyze(*item)
        finally:
            available.put(engine)

    def schedule(items):
        source = iter(items)
        active, ready = {}, {}
        submitted = emitted = 0
        remaining = True
        halted = None
        buffer_limit = 2 * count
        while remaining or active or ready:
            for future in tuple(active):
                if future.done():
                    ready[active.pop(future)] = future
            while (remaining and len(active) < min(count, control.read()["cpu_workers"])
                   and submitted - emitted < buffer_limit):
                try:
                    window.check(8)
                except HeavyWindowClosed as error:
                    halted, remaining = error, False
                    break
                if control.delay() > 0:
                    break
                item = next(source, None)
                if item is None:
                    remaining = False
                    break
                control.mark(1)
                active[executor.submit(analyze, item)] = submitted
                submitted += 1
            if emitted in ready:
                future = ready.pop(emitted)
                emitted += 1
                yield future.result()
                continue
            if remaining or active:
                delay = control.delay()
                control.progress.write(pacing_wait=bool(delay))
                timeout = min(.075, delay) if delay > 0 else .075
                if active:
                    wait(tuple(active), timeout=timeout, return_when=FIRST_COMPLETED)
                else:
                    control.sleep(timeout)
        if halted is not None:
            raise halted

    try:
        with ThreadPoolExecutor(max_workers=count) as executor:
            yield schedule
    finally:
        for engine in workers:
            engine.close()


class GPUValidation:
    def __init__(self, native, control, window):
        self.native, self.control, self.window = native, control, window

    def __getattr__(self, name):
        return getattr(self.native, name)

    def batches(self, count, order=None):
        source = iter(self.native.batches(count, order))
        n = len(self.native) if order is None else len(order)
        for _ in range(0, n, count):
            start = self.control.begin(0, self.window, gpu=True, paced=False)
            yield next(source)
            self.control.finish_gpu(start)


@contextmanager
def controlled_runtime(control, window):
    from cp4.features import engine, extract
    from cp4.features.store import read_rows, write_rows
    from cp4.train import loop
    from scripts.v4_training_fit import fit_checkpointed

    materialize, predict, native_workers, native_fit = extract._materialize_shards, loop.predict, engine.workers, loop.fit

    def feature_parts(records, out, spec, schema, compute, check, progress, run, **kwargs):
        policy_batch = spec.get("batch_size") if "policy" not in spec else None

        def compute_resumable(batch, offset):
            temporary = out / "control_parts" / f"part_{offset:07}.parquet"
            inputs = extract._inputs(spec, batch)
            rows = extract._prefix_checkpoint(temporary, inputs) or []
            if [row["pos_id"] for row in rows] != [row["pos_id"] for row in batch[:len(rows)]] or len(rows) > len(batch):
                raise ValueError("Managed feature checkpoint does not match the frozen position order")
            before = len(rows)
            try:
                if policy_batch:
                    if before != len(batch) and before % policy_batch:
                        raise ValueError("Saved policy prefix ends inside a frozen DSC batch")
                    for first in range(before, len(batch), policy_batch):
                        selection = batch[first:first + policy_batch]
                        start = control.begin(len(selection), window, gpu=True)
                        rows.extend(compute(selection, offset + first))
                        control.finish_gpu(start)
                elif before < len(batch):
                    rows.extend(compute(batch[before:], offset + before))
            except HeavyWindowClosed:
                if len(rows) > before:
                    saved = write_rows(temporary, rows, schema, inputs)
                    if len(read_rows(temporary, inputs)) != len(rows):
                        raise ValueError("Managed feature checkpoint did not verify")
                    run.artifact(temporary, digest=saved["sha256"])
                progress.write(force=True, processed=offset + len(rows), checkpointed=offset + len(rows))
                raise
            return rows

        return materialize(records, out, spec, schema, compute_resumable, check, progress, run, **kwargs)

    def workers(count, path, settings):
        return paced_engines(count, path, settings, control, window, engine.Worker)

    def fit(train, val, norm, settings, device, window, progress, run):
        return fit_checkpointed(train, val, norm, settings, device, window, progress, run, control)

    def scheduled_prediction(model, dataset, batch_size, window):
        return predict(model, GPUValidation(dataset, control, window), batch_size, window)

    extract._materialize_shards, engine.workers, loop.fit, loop.predict = feature_parts, workers, fit, scheduled_prediction
    try:
        yield
    finally:
        extract._materialize_shards, engine.workers, loop.fit, loop.predict = materialize, native_workers, native_fit, predict
