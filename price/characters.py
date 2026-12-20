import re

import torch
from torch import nn

from price.prices import candidates, mask

ALPHABET = " абвгдежзийклмнопрстуфхцчшщъыьэюя#$₽,.:;?!-()/+%_*"
CHARS = {c: i + 2 for i, c in enumerate(ALPHABET)}
LEN = 20


def encode(s):
    s = re.sub(r"_+", "_", s.lower().replace("ё", "е"))
    s = re.sub(r"\s+", " ", s)
    words = [CHARS.get("#" if c.isdecimal() else c, 1) for c in s[:LEN]]
    return words + [0] * (LEN - len(words))


def windows(rows, extended):
    for c in rows:
        for sp, _ in candidates(c, extended=extended):
            j, a, b = sp
            t = mask(c.messages[j][1])
            yield [encode(t[:a][::-1]), encode(t[b:]), encode(t[a:b][::-1])]


class CharConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(ALPHABET) + 2, 8, padding_idx=0)
        self.conv = nn.Linear(8 * 4, 24)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(3 * 48, 32), nn.GELU())

    def forward(self, x):
        emb = self.emb(x)

        h = self.conv(emb.unfold(2, 4, 1).flatten(3)).relu()
        return self.out(torch.cat([h[:, :, 0], h.amax(2)], dim=-1).flatten(1))
