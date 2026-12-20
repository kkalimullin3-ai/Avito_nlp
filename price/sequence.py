import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from price.characters import LEN, CharConv
from price.conversation_features import BUCKETS, PARTS, WIDTH


def groupmax(x, index, size):
    out = x.new_full((size, *x.shape[1:]), -1e4)
    if x.ndim > 1:
        index = index[:, None].expand_as(x)
    return out.scatter_reduce(0, index, x, reduce="amax", include_self=True)


class Encoder(nn.Module):
    def __init__(self, dense, mode, dim=16):
        super().__init__()
        self.mode = mode
        self.nseq = 3 if mode == "local" else 5
        self.emb = nn.EmbeddingBag(BUCKETS + 1, dim, padding_idx=0, mode="sum")
        self.pair = nn.Linear(dim * 2, 24)
        self.text = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.nseq * (dim + 24), 48), nn.GELU())
        if mode == "hybrid":
            self.characters = CharConv()
            dense = dense - 3 * LEN + 32
        self.h = nn.Sequential(
            nn.Linear(dense + 48, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 32), nn.GELU()
        )
        self.out = nn.Linear(32, 1)

    def forward(self, x, d, group, n):
        xs = self.emb(x.reshape(-1, PARTS)).view(x.shape[0], self.nseq, WIDTH, -1) * 0.4
        xs = F.dropout(xs, p=0.2, training=self.training)
        pairs = torch.cat([xs[:, :, :-1], xs[:, :, 1:]], dim=-1)
        conv = F.relu(self.pair(pairs)).amax(2)
        words = self.text(torch.cat((xs[:, :, 0], conv), dim=-1).flatten(1))
        if self.mode == "hybrid":
            chars = self.characters(d[:, -3 * LEN :].long().view(len(d), 3, LEN))
            d = torch.cat([d[:, : -3 * LEN], chars], dim=1)
        h = self.h(torch.cat([words, d], dim=1))
        z = self.out(h)

        return z.squeeze(-1)


def batches(data, ids, bs=128):
    ids = np.asarray(ids, dtype=np.int64)
    ids = ids[data.sizes[ids] > 0]
    for start in range(0, len(ids), bs):
        rows = ids[start : start + bs]
        lengths = data.sizes[rows]
        chat = np.repeat(np.arange(len(rows)), lengths)
        base = np.cumsum(lengths) - lengths
        pos = np.arange(len(chat)) - base[chat]
        idx = torch.from_numpy(data.bounds[rows[chat]] + pos)
        yield rows, idx, torch.from_numpy(chat), torch.from_numpy(pos)


def fit_epoch(model, data, ids, optimizer, rng):
    model.train()
    loss_sum = 0.0
    for rows, idx, group, pos in batches(data, rng.permutation(ids)):
        n = len(rows)
        stride = int(pos.max()) + 1

        column, answer = [], []
        for j in rows:
            keys = data.keys[j]
            mapping = {k: i for i, k in enumerate(keys)}
            column.extend(mapping[k] for k in keys)
            answer.append(mapping.get(data.rows[j].target, stride))
        optimizer.zero_grad(set_to_none=True)
        z = model(data.x[idx], data.d[idx], group, n)
        best = groupmax(z, group * stride + torch.tensor(column), n * stride).view(n, stride)
        loss = F.cross_entropy(F.pad(best, (0, 1)), torch.tensor(answer))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()
        loss_sum += float(loss.detach()) * n
    return loss_sum / len(ids)


@torch.no_grad()
def predict(model, data, ids):
    model.eval()
    out = {data.rows[j].chat_id: {} for j in ids}
    for rows, idx, group, pos in batches(data, ids):
        z = model(data.x[idx], data.d[idx], group, len(rows)).tolist()
        for j, k, s in zip(rows[group.numpy()], pos.numpy(), z):
            scores = out[data.rows[j].chat_id]
            key = data.keys[j][k]
            scores[key] = max(scores.get(key, -1e9), s)
    return out
