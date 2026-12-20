from collections import Counter

import numpy as np
import torch
from scipy.special import logit
from torch import nn

from price.intent_features import WIDTH, design

SEED = 42

BATCH = 384
MIN_COUNT = 8
EMBED = 12
HIDDEN = 96
LR = 0.003
WORD_LR = 0.018


class PriceNet(nn.Module):
    def __init__(self, dims, vocab):
        super().__init__()
        self.embedding = nn.Embedding(vocab + 1, EMBED, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.08)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.head = nn.Sequential(
            nn.Linear(dims + 7 * EMBED, HIDDEN),
            nn.BatchNorm1d(HIDDEN),
            nn.SiLU(),
            nn.Dropout(0.40),
            nn.Linear(HIDDEN, 32),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )
        self.word_dropout = nn.Dropout(0.30)

    def forward(self, x, tokens):
        e = self.embedding(tokens.view(len(x), 5, WIDTH))
        pooled = e.sum(2) / WIDTH**0.5
        text = torch.cat((pooled, e[:, :2, 0]), dim=1).flatten(1)
        return self.head(torch.cat((x, self.word_dropout(text)), dim=1)).squeeze(1)


def vocabulary(words, indices):
    counts = Counter(w for i in indices for w in words[i] if w)
    return {w: j + 1 for j, (w, n) in enumerate(counts.most_common()) if n >= MIN_COUNT}


def encode(words, indices, vocab):
    return torch.tensor([[vocab.get(w, 0) for w in words[i]] for i in indices], dtype=torch.long)


def train_predict(data, idx, labels, out):
    torch.manual_seed(SEED)
    vocab = vocabulary(data.words, idx)
    train_x = torch.from_numpy(data.x[idx])
    scale, mean = torch.std_mean(train_x, dim=0, correction=0)
    scale = scale.clamp_min(0.22)
    x = ((train_x - mean) / scale).clamp(-4, 4)
    z = ((torch.from_numpy(data.x[out]) - mean) / scale).clamp(-4, 4)
    words = encode(data.words, idx, vocab)
    other = encode(data.words, out, vocab)
    y = torch.from_numpy(labels[idx].astype(np.float32))
    net = PriceNet(x.shape[1], len(vocab))
    opt = torch.optim.AdamW(
        [
            dict(params=net.head.parameters(), lr=LR),
            dict(params=net.embedding.parameters(), lr=WORD_LR),
        ],
        weight_decay=0.03,
    )
    loss = nn.BCEWithLogitsLoss()
    for epoch in range(4):
        net.train()
        order = torch.randperm(len(x))

        for batch in order.chunk((len(order) + BATCH - 1) // BATCH):
            opt.zero_grad(set_to_none=True)
            loss(net(x[batch], words[batch]), y[batch]).backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        prob = net(z, other).sigmoid().numpy()
    return logit(np.clip(prob.astype(float), 1e-8, 1 - 1e-8))


def score(train, queries):
    data, keys = design(train + queries)
    n = data.offsets[len(train)]
    labels = []
    for i, chat in enumerate(train):
        for value in keys[i]:
            labels.append(value == chat.target)
    output = np.arange(n, len(data.values))
    values = train_predict(data, np.arange(n), np.array(labels), output)
    cursor = 0
    predictions = {}
    for chat, candidates in zip(queries, keys[len(train) :], strict=True):
        best = {}
        for price in candidates:
            best[price] = max(best.get(price, -1e9), float(values[cursor]))
            cursor += 1
        predictions[chat.chat_id] = best
    return predictions
