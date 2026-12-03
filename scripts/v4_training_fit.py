"""Add work pacing and mid-epoch recovery to the pinned population fit."""

from math import ceil
from time import monotonic

from cp4.common.guard import HeavyWindowClosed
from cp4.common.hashing import sha256_file, sha256_obj
from cp4.common.io import atomic_write_json, exclusive_file_lock
from cp4.train import loop


def fit_checkpointed(train, val, norm_path, settings, device, window, progress, run, control):
    """Use the pinned fit's optimizer, shuffle, checkpoints and legal-move scoring."""
    with loop.attention_context(settings.strict):
        return _fit(train, val, norm_path, settings, device, window, progress, run, control)


def _fit(train, val, norm_path, settings, device, window, progress, run, control):
    torch, np = loop.torch, loop.np
    spec = loop.identity(train, val, norm_path, settings, device)
    model_id = f"{settings.family}-{settings.variant}-s{settings.seed}-{sha256_obj(spec)[:14]}"
    directory = loop.MODELS / model_id
    n = len(train) if settings.count is None else settings.count
    if not 1 <= n <= len(train) or settings.max_epochs < 1:
        raise ValueError("Training position count or epoch limit is outside the available range")
    per_epoch = ceil(n / settings.batch_size)
    total_steps = per_epoch * settings.max_epochs
    warmup = settings.warmup_steps if total_steps > settings.warmup_steps else max(1, total_steps // 3)
    rate = settings.learning_rate if settings.learning_rate is not None else loop.BASE_LR[settings.family]
    decay = settings.weight_decay if settings.weight_decay is not None else (.001 if settings.family == "linear" else .01)
    latest, partial, result = (directory / name for name in ("latest.json", "managed_latest.json", "result.json"))
    with exclusive_file_lock(directory / "train.lock"):
        if result.is_file():
            report = loop.configuration(result)
            if report["spec"] != spec:
                raise ValueError(f"Model identity collision at {directory}")
            return directory, report
        torch.set_num_threads(1)
        loop.set_all(settings.seed)
        if settings.strict:
            torch.use_deterministic_algorithms(True, warn_only=False)
        torch.set_float32_matmul_precision("highest")
        model = loop.make_model(settings.family, gated=settings.variant == "gated").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, betas=(.9, .98), weight_decay=decay)
        step, history, inside = 0, [], (0, 0.0, 0.0)
        state = loop.configuration(latest) if latest.is_file() else None
        if state is not None:
            if state["spec"] != spec:
                raise ValueError("The epoch checkpoint is for a different training recipe")
            state = loop._load_verified(directory / state["file"], state["sha256"])
            step, history = state["step"], state["history"]
        if partial.is_file():
            resume = loop.configuration(partial)
            if resume["spec"] != spec:
                raise ValueError("The optimizer checkpoint is for a different training recipe")
            if resume["step"] > step:
                previous = loop._load_verified(directory / resume["file"], resume["sha256"])
                if (previous["history"] != history or previous["step"] != resume["step"]
                        or not 0 < previous["inside"][0] <= n
                        or step + ceil(previous["inside"][0] / settings.batch_size) != previous["step"]):
                    raise ValueError("The mid-epoch checkpoint does not extend the verified epoch")
                state, step, inside = previous, previous["step"], tuple(previous["inside"])
        if state is not None:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            loop._restore(state["rng"])

        started, initial = monotonic(), len(history) * n + inside[0]
        saved_step = step
        save_time = started
        progress.write(force=True, stage="Population model training", dataset=train.directory.name, family=settings.family,
                       seed=settings.seed, model_id=model_id, total=n * settings.max_epochs, processed=initial,
                       checkpointed=initial, epoch=len(history) + bool(inside[0]), epochs=settings.max_epochs,
                       positions_per_s=None, eta_s=None, metrics=history[-1] if history else None)

        def publish_metrics():
            try:
                atomic_write_json(directory / "managed_metrics.json", {"model_id": model_id, "history": history})
            except OSError:
                # A dashboard reader can temporarily hold a file open on Windows.
                pass

        publish_metrics()

        def payload(**fields):
            return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": loop._rng(),
                    "step": step, "history": history, "spec": spec, **fields}

        def save_inside(epoch, processed, cumulative, weight_sum):
            nonlocal saved_step, save_time
            if step <= saved_step:
                return
            path = directory / f"managed_step_{step:09}.pt"
            if path.is_file():
                digest = sha256_file(path)
                previous = loop._load_verified(path, digest)
                if previous["spec"] != spec or previous["inside"] != (processed, cumulative, weight_sum) or any(
                        not torch.equal(previous["model"][name], value.detach().cpu()) for name, value in model.state_dict().items()):
                    raise ValueError("Unpublished optimizer checkpoint differs")
            else:
                digest = loop._save(path, payload(inside=(processed, cumulative, weight_sum)))
            atomic_write_json(partial, {"file": path.name, "sha256": digest, "spec": spec, "step": step})
            saved_step, save_time = step, monotonic()
            progress.write(force=True, checkpointed=epoch * n + processed)
            run.log(f"{model_id} saved optimizer step {step:,} in epoch {epoch + 1}")

        for epoch in range(len(history), settings.max_epochs):
            if history and epoch - 1 - loop.checkpoint_index(history) >= settings.patience:
                break
            processed, cumulative, weight_sum = inside
            inside = (0, 0.0, 0.0)
            try:
                window.check(25)
                model.train()
                order = np.random.default_rng(np.random.SeedSequence([settings.seed, epoch])).permutation(n)
                for offset in range(processed, n, settings.batch_size):
                    count = min(settings.batch_size, n - offset)
                    start = control.begin(count, window, gpu=device == "cuda")
                    batch = next(iter(train.batches(settings.batch_size, order[offset:offset + count])))
                    optimizer.param_groups[0]["lr"] = loop._lr(rate, step, total_steps, warmup)
                    optimizer.zero_grad(set_to_none=True)
                    objective, reported = loop._loss(model, batch)
                    objective.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                    optimizer.step()
                    step += 1
                    cumulative += float(reported.item())
                    weight_sum += float(batch["w"].sum().item())
                    processed += len(batch["y"])
                    if device == "cuda":
                        control.finish_gpu(start)
                    total = epoch * n + processed
                    actual_rate = (total - initial) / max(.001, monotonic() - started)
                    progress.write(epoch=epoch + 1, processed=total, positions_per_s=actual_rate,
                                   eta_s=(n * settings.max_epochs - total) / actual_rate)
                    if monotonic() - save_time >= 1_200:
                        save_inside(epoch, processed, cumulative, weight_sum)
                measured, _, temperature, _ = loop.assess(model, val, settings.batch_size, window)
            except HeavyWindowClosed:
                save_inside(epoch, processed, cumulative, weight_sum)
                raise
            row = {**measured, "epoch": epoch + 1, "temperature": temperature, "train_loss": cumulative / weight_sum}
            history.append(row)
            path = directory / f"epoch_{epoch + 1:03}.pt"
            if path.exists():
                digest = sha256_file(path)
                saved = loop._load_verified(path, digest)
                if saved["spec"] != spec or saved["history"] != history or saved["step"] != step or any(
                        not torch.equal(saved["model"][name], value.detach().cpu()) for name, value in model.state_dict().items()):
                    raise ValueError(f"Unpublished checkpoint differs from the replay at {path}")
            else:
                digest = loop._save(path, payload())
            atomic_write_json(latest, {"file": path.name, "sha256": digest, "spec": spec})
            saved_step, save_time = step, monotonic()
            run.log(f"{model_id} epoch {epoch + 1}: Top-1 {row['top1']:.3%}, calibrated LL {row['log_loss']:.5f}, "
                    f"train LL {row['train_loss']:.5f}")
            publish_metrics()
            progress.write(force=True, metrics=row, checkpointed=(epoch + 1) * n)
        best = history[loop.checkpoint_index(history)]
        path = directory / f"epoch_{best['epoch']:03}.pt"
        report = {"model_id": model_id, "spec": spec, "epochs": len(history), "selected": best, "history": history,
                  "weights": path.name, "weights_sha256": sha256_file(path), "training_positions": n,
                  "actual_warmup_steps": warmup}
        atomic_write_json(result, report)
        run.artifact(result)
        return directory, report
