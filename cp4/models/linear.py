import torch
from torch import nn

from cp4.features.schema import CONTEXT_NAMES, MOVE_NAMES, OTHER
from .base import zero_head


INTERACT = ("dsc_logp", "regret_es", "regret_cp", "is_deep_best", "is_root_best", "is_sh_best", "sh_minus_deep",
            "hidden_good", "tempting_bad", "is_capture", "gives_check", "player_freq_m")


class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = zero_head(len(MOVE_NAMES))
        self.other = zero_head(len(OTHER))
        self.weights = nn.Parameter(torch.zeros((12, len(INTERACT))))
        self.register_buffer("key_features", torch.tensor([MOVE_NAMES.index(name) for name in INTERACT]))
        columns = ("eval_losing", "eval_equal", "eval_winning", "phase_opening", "phase_middle", "phase_end",
                   "time_pressure", "complexity_high", "mover_elo")
        self.register_buffer("key_context", torch.tensor([CONTEXT_NAMES.index(name) for name in columns]))

    def forward(self, batch):
        x = batch["X"]
        raw = batch["raw_cx"][:, self.key_context]
        yes = torch.cat((raw[:, 6:8], (raw[:, 8:9] >= 2700).to(raw.dtype)), dim=1)
        missing_eval = raw[:, :3].sum(dim=1, keepdim=True) == 0
        flags = torch.cat((raw[:, :6], yes[:, :1], 1 - yes[:, :1], yes[:, 1:2],
                           (1 - yes[:, 1:2]) * (~missing_eval), yes[:, 2:3], 1 - yes[:, 2:3]), 1)
        gate_w = flags @ self.weights
        h = self.head(x).squeeze(-1) + (x[:, :, self.key_features] * gate_w.unsqueeze(1)).sum(-1)
        return torch.cat((h, self.other(batch["U"])), dim=1)
