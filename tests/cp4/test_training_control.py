import json
import os
from threading import Lock, Thread
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pyarrow as pa
import pytest
import torch

from cp4.common.io import atomic_write_json
from cp4.features import extract
from cp4.train import loop
from scripts import v4_training_console as console_module
from scripts.v4_training_console import Console, serve
from scripts.v4_training_fit import fit_checkpointed
from scripts.v4_training_runtime import WorkControl, controlled_runtime, paced_engines
from scripts.v4_training_settings import OperatorHold, RevisionConflict, Settings
from test_population import Dataset, Silent, Window


def test_saved_settings_restart_and_reject_stale_or_nonfinite_updates(tmp_path):
    settings = Settings(tmp_path)
    assert settings.update({"revision": 0, "mode": "eco"})["position_rate"] == 1
    stopped = settings.update({"revision": 1, "action": "stop"})
    restarted = Settings(tmp_path)
    assert restarted.read() == stopped
    with pytest.raises(OperatorHold):
        restarted.check()
    with pytest.raises(RevisionConflict):
        restarted.update({"revision": 1, "action": "start"})
    with pytest.raises(ValueError):
        restarted.update({"revision": 2, "mode": "custom", "cpu_workers": 1, "gpu_duty": 50, "position_rate": float("nan")})
    restarted.update({"revision": 2, "action": "start"})
    restarted.check()


def test_custom_cadence_and_gpu_duty_are_live(tmp_path):
    now = [100.0]

    def wait(seconds):
        now[0] += seconds

    settings = Settings(tmp_path)
    settings.update({"revision": 0, "mode": "custom", "cpu_workers": 3, "gpu_duty": 25, "position_rate": 1})
    control = WorkControl(settings, Silent(), clock=lambda: now[0], wait=wait)
    window = Window()
    assert control.begin(1, window) == 100
    assert control.begin(1, window) == 101
    start = control.begin(3, window, gpu=True)
    now[0] += 2
    control.finish_gpu(start)
    assert control.begin(1, window, gpu=True) == 110
    settings.update({"revision": 1, "mode": "maximum"})
    now[0] += .3
    assert control.begin(1, window, gpu=True) == pytest.approx(110.3)


def test_engine_limit_keeps_position_order_and_inflight_cap(tmp_path):
    settings = Settings(tmp_path)
    settings.update({"revision": 0, "mode": "custom", "cpu_workers": 2, "gpu_duty": 100, "position_rate": None})
    control = WorkControl(settings, Silent())
    used, peak = 0, 0
    lock = Lock()

    class Engine:
        def __init__(self, *_):
            pass

        def analyze(self, index):
            nonlocal used, peak
            with lock:
                used += 1
                peak = max(peak, used)
            sleep(.02)
            with lock:
                used -= 1
            return index

        def close(self):
            pass

    with paced_engines(6, None, None, control, Window(), Engine) as process:
        assert list(process((i,) for i in range(10))) == list(range(10))
    assert peak == 2


def test_feature_control_preserves_the_interrupted_part(tmp_path):
    settings = Settings(tmp_path / "settings")
    class Telemetry(Silent):
        def artifact(self, *_args, **_kwargs):
            pass

    telemetry = Telemetry()
    window = Window()
    control = WorkControl(settings, telemetry)
    schema = pa.schema([("pos_id", pa.string())])
    records = [dict(pos_id=str(i), history=[], white_elo=2700, black_elo=2700, format="classical") for i in range(5)]
    destinations = tmp_path / "features"

    def interrupt(batch, _offset):
        yield {"pos_id": batch[0]["pos_id"]}
        yield {"pos_id": batch[1]["pos_id"]}
        raise OperatorHold("paused")

    with controlled_runtime(control, window), pytest.raises(OperatorHold):
        extract._materialize_shards(records, destinations, {}, schema, interrupt, window.check, telemetry, telemetry, resume=True)
    assert (destinations / "control_parts/part_0000000.done").is_file()

    def resume(batch, offset):
        assert offset == 2 and len(batch) == 3
        return ({"pos_id": row["pos_id"]} for row in batch)

    with controlled_runtime(control, window):
        output = extract._materialize_shards(records, destinations, {}, schema, resume, window.check, telemetry, telemetry, resume=True)
    assert output == [{"pos_id": str(i)} for i in range(5)]


def compare_optimizer_resume(tmp_path, monkeypatch, device, family):
    train, silent, window = Dataset(tmp_path), Silent(), Window()
    if device == "cuda":
        assert torch.cuda.is_available()
        torch.backends.mha.set_fastpath_enabled(False)
        train.full = {key: value.to(device) for key, value in train.full.items()}
    norm = tmp_path / "norm.json"
    norm.write_text("{}", encoding="utf-8")
    config = loop.Settings(family, 0, batch_size=2, max_epochs=3, warmup_steps=2, strict=True)
    settings = Settings(tmp_path / "controls")
    monkeypatch.setattr(loop, "MODELS", tmp_path / "native")
    direct, expected = loop.fit(train, train, norm, config, device, window, silent, silent)

    class Interrupt(WorkControl):
        units = 0

        def begin(self, *args, **kwargs):
            self.units += 1
            if self.units == 2:
                raise OperatorHold("paused")
            return super().begin(*args, **kwargs)

    monkeypatch.setattr(loop, "MODELS", tmp_path / "managed")
    with pytest.raises(OperatorHold):
        fit_checkpointed(train, train, norm, config, device, window, silent, silent, Interrupt(settings, silent))
    marker = loop.MODELS / direct.name / "managed_latest.json"
    assert json.loads(marker.read_bytes())["step"] == 1
    recovered, actual = fit_checkpointed(train, train, norm, config, device, window, silent, silent, WorkControl(settings, silent))
    assert actual["history"] == expected["history"]
    reference, expected_temp = loop.load_model(direct, device)
    model, actual_temp = loop.load_model(recovered, device)
    assert actual_temp == expected_temp
    for name, parameter in reference.state_dict().items():
        assert torch.equal(parameter, model.state_dict()[name])


@pytest.mark.parametrize("family", ["mlp", "settf"])
def test_mid_epoch_resume_matches_frozen_population_fit(tmp_path, monkeypatch, family):
    compare_optimizer_resume(tmp_path, monkeypatch, "cpu", family)


@pytest.mark.skipif(os.environ.get("CP4_WP15_VERIFY_CUDA") != "1", reason="Runs in a verified off-hours CUDA worker")
def test_cuda_resume_matches_frozen_population_fit(tmp_path, monkeypatch):
    compare_optimizer_resume(tmp_path, monkeypatch, "cuda", "settf")


def test_http_controls_and_checkpoint_status_are_isolated(tmp_path):
    queue = tmp_path / "runs/v4_scale_population/20261203T100000Z"
    atomic_write_json(queue / "run.json", {"config": {"mode": "queue"}})
    atomic_write_json(queue / "status.json", {"pid": 419, "state": "waiting", "stage": "Population model training",
                                              "processed": 512, "checkpointed": 512, "total": 2000})
    settings = Settings(tmp_path / "controls")
    hardware = type("MemoryTelemetry", (), {"snapshot": lambda _: {}})()
    with serve(0, Console(tmp_path, settings=settings, hardware=hardware, health=lambda pid: pid == 419)) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"

        def receive(request):
            with urlopen(request, timeout=5) as response:
                return json.load(response)

        try:
            status = receive(origin + "/api/status")
            assert status["task"]["checkpointed"] == 512 and status["queue_active"]
            headers = {"Origin": origin, "Content-Type": "application/json", "X-Training-Control": status["control_token"]}

            def send(body, **extra):
                return receive(Request(origin + "/api/control", json.dumps(body).encode(), headers | extra))

            with pytest.raises(HTTPError) as problem:
                send({"revision": 0, "action": "pause"}, Origin="https://example.invalid")
            assert problem.value.code == 403
            assert send({"revision": 0, "action": "pause"})["intent"] == "paused"
            assert send({"revision": 1, "action": "resume"})["intent"] == "run"
            assert send({"revision": 2, "action": "stop"})["intent"] == "stopped"
            assert send({"revision": 3, "action": "start"})["intent"] == "run"
            assert send({"revision": 4, "mode": "balanced"})["cpu_workers"] == 8
            assert send({"revision": 5, "mode": "custom", "cpu_workers": 2, "gpu_duty": 40, "position_rate": 1})["position_rate"] == 1
            assert Settings(settings.path.parent).read()["revision"] == 6
            assert json.loads((queue / "status.json").read_bytes())["checkpointed"] == 512
        finally:
            server.shutdown()
            thread.join(timeout=5)
def test_start_dispatches_the_existing_wp15_launcher_once(tmp_path, monkeypatch):
    settings = Settings(tmp_path / "controls")
    launches = []

    class Child:
        def poll(self):
            return None

    def launch(arguments, **_):
        launches.append(arguments)
        return Child()

    monkeypatch.setattr(console_module.subprocess, "Popen", launch)
    monkeypatch.setattr(console_module.scaling, "preflight", lambda: ({}, {}, "verified", .005))
    monkeypatch.setattr(console_module.scaling, "pinned_campaign", lambda _: "verified")
    monkeypatch.setattr(console_module.scaling, "disk_floor", lambda *args, **kwargs: None)
    app = Console(tmp_path, settings=settings)
    app.update({"revision": 0, "action": "start"})
    app.update({"revision": 1, "action": "start"})
    assert len(launches) == 1 and launches[0][-1].endswith("v4_scale_population.py")
