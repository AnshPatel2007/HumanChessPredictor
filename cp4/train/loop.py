from dataclasses import asdict, dataclass
from contextlib import nullcontext
from math import ceil, cos, pi
import random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_path, atomic_write_json, exclusive_file_lock
from cp4.common.paths import DATA, ROOT
from cp4.common.seed import set_all
from cp4.eval.metrics import fit_padded_temperature, per_position, summarize
from cp4.features.extract import configuration
from cp4.models.base import legal_logits, make_model
from .select import checkpoint_index


MODELS = DATA / "models/population"
BASE_LR = {"linear": .003, "mlp": .001, "settf": .0003}


@dataclass(frozen=True)
class Settings:
    family: str
    seed: int
    variant: str = "full"
    batch_size: int = 512
    max_epochs: int = 40
    warmup_steps: int = 300
    patience: int = 6
    count: int | None = None
    learning_rate: float | None = None
    weight_decay: float | None = None
    strict: bool = False


def identity(train, val, norm_path, settings, device):
    tracked = ["cp4/train/data.py", "cp4/train/loop.py", "cp4/train/select.py", "cp4/eval/metrics.py",
               "cp4/models/base.py", "cp4/models/linear.py", "cp4/models/mlp.py", "cp4/models/settf.py"]
    if settings.strict:
        tracked.append("cp4/train/scaling_data.py")
    return {"settings": asdict(settings), "train_sha256": train.digest, "validation_sha256": val.digest,
            "norm_sha256": sha256_file(norm_path), "device": str(device), "torch": str(torch.__version__),
            "source_sha256": {name: sha256_file(ROOT / name) for name in tracked}}


def _rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else []}


def _restore(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _save(path, payload):
    with atomic_path(path) as temporary:
        torch.save(payload, temporary)
    return sha256_file(path)


def _load_verified(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Checkpoint digest changed for {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def _lr(base, step, total_steps, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    fraction = (step - warmup) / max(1, total_steps - warmup - 1)
    return base * (.1 + .9 * (1 + cos(pi * fraction)) / 2)


def _loss(model, batch):
    residual = model(batch)
    bases = torch.cat((batch["dsc_logp"], batch["other_logmass"].unsqueeze(1)), dim=1)
    loss = F.cross_entropy(bases + residual, batch["y"], ignore_index=-1, reduction="none")
    selected = batch["legal_logp"].gather(1, batch["y_legal"].unsqueeze(1)).squeeze(1)
    offset = torch.where(batch["y"] == bases.shape[1] - 1, batch["other_logmass"] - selected, 0)
    return (loss * batch["w"]).sum() / batch["w"].sum().clamp_min(1), ((loss + offset) * batch["w"]).sum().detach()


@torch.inference_mode()
def predict(model, dataset, batch_size, window):
    if model is not None:
        model.eval()
    output = []
    for batch in dataset.batches(batch_size):
        window.check(10)
        scores = batch["legal_logp"] if model is None else legal_logits(batch, model(batch))
        output.append(scores.cpu().numpy())
    return np.concatenate(output).astype(np.float64)


def assess(model, dataset, batch_size, window, temperature=None):
    prior, targets = dataset.arrays["legal_logp"], dataset.arrays["y_legal"]
    logits = predict(model, dataset, batch_size, window)
    if temperature is None:
        temperature = fit_padded_temperature(logits, targets)
    details = per_position(logits, prior, targets, temperature)
    return summarize(details), details, float(temperature), logits


def attention_context(strict):
    return torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH) if strict else nullcontext()


def fit(train, val, norm_path, settings, device, window, progress, run):
    with attention_context(settings.strict):
        return _fit(train, val, norm_path, settings, device, window, progress, run)


def _fit(train, val, norm_path, settings, device, window, progress, run):
    spec = identity(train, val, norm_path, settings, device)
    model_id = f"{settings.family}-{settings.variant}-s{settings.seed}-{sha256_obj(spec)[:14]}"
    directory = MODELS / model_id
    n = settings.count if settings.count is not None else len(train)
    if not 1 <= n <= len(train) or settings.max_epochs < 1:
        raise ValueError("Training position count or epoch limit is outside the available range")
    total_steps = ceil(n / settings.batch_size) * settings.max_epochs
    warmup = settings.warmup_steps if total_steps > settings.warmup_steps else max(1, total_steps // 3)
    learning_rate = settings.learning_rate if settings.learning_rate is not None else BASE_LR[settings.family]
    decay = settings.weight_decay if settings.weight_decay is not None else (.001 if settings.family == "linear" else .01)
    progress.write(force=True, stage="Population model training", dataset=train.directory.name, family=settings.family,
                   seed=settings.seed, total=n * settings.max_epochs, processed=0, checkpointed=0, epoch=0,
                   epochs=settings.max_epochs, positions_per_s=None, eta_s=None, metrics=None)
    with exclusive_file_lock(directory / "train.lock"):
        result_path = directory / "result.json"
        if result_path.exists():
            report = configuration(result_path)
            if report["spec"] != spec:
                raise ValueError(f"Model identity collision at {directory}")
            run.log(f"Resuming with completed model {model_id}")
            return directory, report
        torch.set_num_threads(1)
        set_all(settings.seed)
        if settings.strict:
            torch.use_deterministic_algorithms(True, warn_only=False)
        torch.set_float32_matmul_precision("highest")
        model = make_model(settings.family, gated=settings.variant == "gated").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(.9, .98), weight_decay=decay)
        marker = directory / "latest.json"
        step, history = 0, []
        if marker.exists():
            latest = configuration(marker)
            if latest["spec"] != spec:
                raise ValueError(f"Cannot resume a changed training recipe at {directory}")
            state = _load_verified(directory / latest["file"], latest["sha256"])
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            _restore(state["rng"])
            step, history = state["step"], state["history"]
        start_time = monotonic()
        start_count = len(history) * n
        for epoch in range(len(history), settings.max_epochs):
            if history and epoch - 1 - checkpoint_index(history) >= settings.patience:
                break
            window.check(25)
            model.train()
            order = np.random.default_rng(np.random.SeedSequence([settings.seed, epoch])).permutation(n)
            weighted_total, weights, processed = 0.0, 0.0, 0
            for batch in train.batches(settings.batch_size, order):
                window.check(15)
                optimizer.param_groups[0]["lr"] = _lr(learning_rate, step, total_steps, warmup)
                optimizer.zero_grad(set_to_none=True)
                objective, reported = _loss(model, batch)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                step += 1
                weighted_total += float(reported.item())
                weights += float(batch["w"].sum().item())
                processed += len(batch["y"])
                count = epoch * n + processed
                rate = (count - start_count) / max(.001, monotonic() - start_time)
                progress.write(epoch=epoch + 1, processed=count, checkpointed=epoch * n, positions_per_s=rate,
                               eta_s=(n * settings.max_epochs - count) / rate)
            measured, _, temperature, _ = assess(model, val, settings.batch_size, window)
            row = {**measured, "epoch": epoch + 1, "temperature": temperature, "train_loss": weighted_total / weights}
            history.append(row)
            path = directory / f"epoch_{epoch + 1:03}.pt"
            if path.exists():
                digest = sha256_file(path)
                saved = _load_verified(path, digest)
                if not settings.strict or saved["spec"] != spec or saved["history"] != history or saved["step"] != step or any(
                        not torch.equal(saved["model"][name], value.detach().cpu()) for name, value in model.state_dict().items()):
                    raise ValueError(f"Unpublished checkpoint differs from the replay at {path}")
            else:
                digest = _save(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                      "rng": _rng(), "step": step, "history": history, "spec": spec})
            atomic_write_json(marker, {"file": path.name, "sha256": digest, "spec": spec})
            run.log(f"{model_id} epoch {epoch + 1}: Top-1 {row['top1']:.3%}, calibrated LL {row['log_loss']:.5f}, "
                    f"train LL {row['train_loss']:.5f}")
            progress.write(force=True, metrics=row, checkpointed=(epoch + 1) * n)
        best = history[checkpoint_index(history)]
        chosen = directory / f"epoch_{best['epoch']:03}.pt"
        report = {"model_id": model_id, "spec": spec, "epochs": len(history), "selected": best, "history": history,
                  "weights": chosen.name, "weights_sha256": sha256_file(chosen), "training_positions": n,
                  "actual_warmup_steps": warmup}
        atomic_write_json(result_path, report)
        run.artifact(result_path)
        return directory, report


def load_model(directory, device):
    report = configuration(directory / "result.json")
    spec = report["spec"]["settings"]
    state = _load_verified(directory / report["weights"], report["weights_sha256"])
    if state["spec"] != report["spec"]:
        raise ValueError("Selected epoch checkpoint does not match its model record")
    model = make_model(spec["family"], gated=spec["variant"] == "gated").to(device)
    model.load_state_dict(state["model"])
    return model, report["selected"]["temperature"]
