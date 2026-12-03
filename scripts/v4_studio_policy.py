"""Emit one frozen DSC policy in a short-lived sandbox process."""

import json
import sys

import chess

from cp4.common.hashing import sha256_file
from cp4.features.dsc_batch import LOCAL_WEIGHT


def main():
    data = json.load(sys.stdin)
    path, device = LOCAL_WEIGHT, data["device"]
    if device not in {"cpu", "cuda"} or sha256_file(path) != data["weights_sha256"]:
        raise ValueError("The verified sandbox weights or device could not be loaded.")

    from chessds_dsc import DSC
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if device == "cuda":
        from chessds_dsc.checkpoint import read_config
        from chessds_dsc.model import DSCConfig, DSCModel
        from safetensors.torch import load_file

        config = read_config(path)
        if config["weights_sha256"] != data["weights_sha256"]:
            raise ValueError("The DSC configuration does not match its verified weights.")
        with torch.device("cuda"):
            model = DSCModel(DSCConfig.from_dict(config["architecture"]))
        model.load_state_dict(load_file(str(path), device="cuda:0"), strict=True)
        torch.cuda.empty_cache()
        policy = DSC(model.eval(), config, torch.device("cuda"))
    else:
        policy = DSC.load(checkpoint_path=path, device="cpu", local_files_only=True)

    board = chess.Board(data["root"])
    for move in data["moves"]:
        board.push_uci(move)
    prediction = policy.predict(board, rating_system="fide", time_control="classical", venue="otb",
                                use_history=None, **data["ratings"])
    print(json.dumps({"fen": board.fen(), "moves": prediction.moves}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
