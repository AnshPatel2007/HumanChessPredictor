import torch
from torch import nn

from cp4.features.schema import CONTEXT_NAMES, MOVE_NAMES, OTHER
from .base import zero_head


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("pool_idx", torch.tensor([MOVE_NAMES.index(key) for key in ("regret_es", "dsc_p", "sh_rank")]))
        dim = len(MOVE_NAMES) + len(CONTEXT_NAMES) + 6
        self.cand = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 256), nn.GELU(), nn.Dropout(.1),
                                  nn.Linear(256, 128), nn.GELU(), zero_head(128))
        self.other = nn.Sequential(nn.Linear(len(OTHER) + len(CONTEXT_NAMES), 64), nn.GELU(), zero_head(64))

    def forward(self, batch):
        x, context = batch["X"], batch["Cx"]
        mask = batch["mask"].unsqueeze(-1)
        values = x[:, :, self.pool_idx]
        pooled = torch.cat(((values * mask).sum(1) / mask.sum(1).clamp_min(1),
                            values.masked_fill(~mask, -torch.inf).amax(1)), dim=1)
        shared = torch.cat((context, pooled), dim=1).unsqueeze(1).expand(-1, x.shape[1], -1)
        cand = self.cand(torch.cat((x, shared), dim=2)).squeeze(-1)
        other = self.other(torch.cat((batch["U"], context), dim=1))
        return torch.cat((cand, other), dim=1)
