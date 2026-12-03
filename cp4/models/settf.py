import torch
from torch import nn

from cp4.features.schema import CONTEXT_NAMES, MOVE_NAMES, OTHER
from .base import zero_head


def embed(dim):
    return nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 128))


class SetTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.move = embed(len(MOVE_NAMES))
        self.context = embed(len(CONTEXT_NAMES))
        self.other = embed(len(OTHER))
        self.type_tokens = nn.Parameter(torch.zeros(3, 128))
        self.first = nn.TransformerEncoderLayer(128, 4, 256, .1, activation="gelu", batch_first=True, norm_first=True)
        self.second = nn.TransformerEncoderLayer(128, 4, 256, .1, activation="gelu", batch_first=True, norm_first=True)
        self.film = nn.Linear(128, 256)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.move_score = nn.Sequential(nn.LayerNorm(128), zero_head(128))
        self.other_score = nn.Sequential(nn.LayerNorm(128), zero_head(128))

    def forward(self, batch):
        cand = self.move(batch["X"]) + self.type_tokens[0]
        context = self.context(batch["Cx"]) + self.type_tokens[1]
        other = self.other(batch["U"]) + self.type_tokens[2]
        padding = torch.cat((~batch["mask"], torch.zeros_like(batch["mask"][:, :1]),
                             ~torch.isfinite(batch["other_logmass"]).unsqueeze(1)), dim=1)
        x = self.first(torch.cat((cand, context.unsqueeze(1), other.unsqueeze(1)), dim=1), src_key_padding_mask=padding)
        gamma, beta = self.film(x[:, -2:-1]).chunk(2, dim=-1)
        x = torch.cat((x[:, :-2] * (1 + gamma) + beta, x[:, -2:]), dim=1)
        x = self.second(x, src_key_padding_mask=padding)
        return torch.cat((self.move_score(x[:, :-2]).squeeze(-1), self.other_score(x[:, -1])), dim=1)
