from math import log


def candidate_moves(policy, settings, shallow=(), root=()):
    ordered = sorted(zip(policy["moves"], policy["logp"], strict=True), key=lambda pair: (-pair[1], pair[0]))
    maximum = settings["k_max"]
    if len(ordered) <= maximum:
        return sorted(policy["moves"])
    threshold = log(settings["dsc_min_p"])
    nominated = {row["move"] for row in (*shallow, *root)}
    picked = [move for index, (move, prob) in enumerate(ordered)
              if index < settings["dsc_topk"] or prob >= threshold or move in nominated]
    return sorted(picked[:maximum])
