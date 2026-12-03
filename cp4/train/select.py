def checkpoint_index(history):
    if not history:
        raise ValueError("Validation is required before selecting a checkpoint")
    floor = min(row["log_loss"] for row in history) + .005
    return min((i for i, row in enumerate(history) if row["log_loss"] <= floor),
               key=lambda i: (-history[i]["top1"], history[i]["log_loss"], i))
