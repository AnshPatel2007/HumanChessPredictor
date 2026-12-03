"""Population residual heads share the same exact legal-move distribution."""

import torch
from torch import nn

from cp4.features.schema import CONTEXT_NAMES, MOVE


def zero_head(n):
    layer = nn.Linear(n, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def legal_logits(batch, residual):
    selected = residual.gather(1, batch["legal_cand"].clamp_min(0))
    return (batch["legal_logp"] + selected).masked_fill(batch["legal_cand"] < 0, -torch.inf)


class Gated(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.gate = nn.Linear(len(CONTEXT_NAMES), 4)
        engine = ("ED", "ER", "ES", "EX")
        self.register_buffer("gate_map", torch.tensor([engine.index(group) if group in engine else 4
                                                       for group, names in MOVE.items() for _ in names]))

    def forward(self, batch):
        gates = torch.sigmoid(self.gate(batch["Cx"]))
        gates = torch.cat((gates, torch.ones_like(gates[:, :1])), dim=1)
        return self.model({**batch, "X": batch["X"] * gates[:, self.gate_map].unsqueeze(1)})


def make_model(family, *, gated=False):
    from .linear import Linear
    from .mlp import MLP
    from .settf import SetTransformer

    layer = {"linear": Linear, "mlp": MLP, "settf": SetTransformer}[family]()
    return Gated(layer) if gated else layer
