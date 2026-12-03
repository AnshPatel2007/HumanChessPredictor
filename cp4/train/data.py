import numpy as np
import torch

from cp4.common.hashing import sha256_file
from cp4.features.assemble import open_tensors
from cp4.features.extract import configuration


class TensorDataset:
    def __init__(self, directory, norm_path, device):
        self.directory = directory
        self.digest = sha256_file(directory / "complete.json")
        self.arrays, self.metadata = open_tensors(directory)
        self.device = device
        norm = configuration(norm_path)
        source = norm_path.parent / norm["fit_group"] / "complete.json"
        if norm["input"] != sha256_file(source):
            raise ValueError("Normalization no longer matches its POP-TRAIN input")
        self.normalization = {}
        for key, stats in norm["stats"].items():
            self.normalization[key] = tuple(torch.tensor(stats[field], dtype=torch.float32, device=device)
                                            for field in ("mean", "std"))

    def __len__(self):
        return len(self.metadata)

    def batch(self, indices):
        values = {}
        for key in ("X", "mask", "dsc_logp", "other_logmass", "U", "Cx", "y", "w", "legal_logp", "legal_cand", "y_legal"):
            dtype = torch.bool if key == "mask" else torch.long if key in {"y", "legal_cand", "y_legal"} else torch.float32
            values[key] = torch.as_tensor(self.arrays[key][indices], dtype=dtype, device=self.device)
        values["raw_cx"] = values["Cx"]
        for key, (mean, std) in self.normalization.items():
            values[key] = ((values[key] - mean) / std).clamp(-12, 12)
        values["X"] *= values["mask"].unsqueeze(-1)
        return values

    def batches(self, count, order=None):
        if order is None:
            order = np.arange(len(self))
        for start in range(0, len(order), count):
            yield self.batch(order[start:start + count])
