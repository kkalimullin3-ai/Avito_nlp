import torch
from torch import nn
from transformers import BertModel

from price.bert_input import batches, make_windows, pack, raw, take


class Ranker(nn.Module):
    def __init__(self, folder):
        super().__init__()
        base = BertModel.from_pretrained(
            folder, add_pooling_layer=False, local_files_only=True, attn_implementation="eager"
        )
        hidden = base.config.hidden_size
        self.embedding = base.embeddings
        self.frozen = base.encoder.layer[:5]
        self.embedding.requires_grad_(False)
        self.frozen.requires_grad_(False)
        self.bert = base.encoder.layer[5:]
        self.dropout = nn.Dropout(0.15)
        self.qa = nn.Linear(hidden, 2)
        self.project = nn.Sequential(nn.Linear(hidden, 128), nn.GELU())
        self.pair = nn.Sequential(
            nn.Linear(256 + 8, 80), nn.GELU(), nn.Dropout(0.15), nn.Linear(80, 1)
        )

    def forward(self, ids, types, starts, ends, features):
        bias = (ids == 0)[:, None, None, :].float() * -10000.0
        self.embedding.eval()
        self.frozen.eval()
        with torch.no_grad():
            h = self.embedding(input_ids=ids, token_type_ids=types)
            for layer in self.frozen:
                h = layer(h, attention_mask=bias)[0]
            h = h.half().float()
        for layer in self.bert:
            h = layer(h, attention_mask=bias)[0]
        h = self.dropout(h)
        qa = self.qa(h)
        reps = self.project(h)
        left = torch.gather(reps, 1, starts.unsqueeze(-1).expand(-1, -1, 128))
        right = torch.gather(reps, 1, ends.unsqueeze(-1).expand(-1, -1, 128))
        pairs = torch.cat([left, right, features], dim=-1)
        rank = self.pair(pairs).squeeze(-1)
        rank = rank + qa[:, :, 0].gather(1, starts) + qa[:, :, 1].gather(1, ends)
        return qa, rank


def trim(scores):
    ordered = sorted(scores, key=scores.get, reverse=True)
    return {price: scores[price] for price in ordered[:24]}


@torch.no_grad()
def score(queries, folder, weights, device):
    predictions = {}
    for chat in queries:
        predictions[chat.chat_id] = {}
    windows = make_windows(queries, folder)
    if not windows:
        return predictions
    groups, _, tensors = pack(queries, windows)
    model = Ranker(folder)
    state = torch.load(weights, weights_only=True, map_location="cpu")
    required = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            required.add(name)
    assert required == set(state)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    indices = set(range(len(windows)))
    for idx, length, width in batches(groups, indices, 80):
        inputs = take(tensors, idx, length, width, device)
        qa, rank = model(*inputs[:5])
        for i, values in zip(idx, rank.cpu().numpy()):
            window = windows[i]
            chat = queries[window.chat]
            scores = predictions[chat.chat_id]
            for j, (a, b, old, gold) in enumerate(window.candidates, 1):
                price = raw(chat, window, a, b)
                score = float(values[j] - values[0])
                scores[price] = max(score, scores.get(price, -1e9))
    for key in predictions:
        predictions[key] = trim(predictions[key])
    return predictions
