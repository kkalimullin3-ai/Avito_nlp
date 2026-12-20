import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from tokenizers import Tokenizer

from price.data import NONE, VERTICALS
from price.prices import MASK, candidates

TOK = re.compile(MASK.pattern + r"|\d+|[а-яёa-zА-ЯЁA-Z]+|[^\s]")
CATEGORY = dict(zip(VERTICALS, ["Товары", "Транспорт", "Недвижимость", "Услуги"]))
SPECIAL = {"₽": "рублей", "тp": "тр", "€": "евро"}
ROLE = ["Покупатель", "Продавец"]


@dataclass
class Window:
    chat: int
    ids: list
    types: list
    offsets: dict
    candidates: list
    answers: list
    covered: bool


@lru_cache(maxsize=150000)
def encode(tok, text):
    pieces = tok.encode(text, add_special_tokens=False).ids
    if not pieces:
        pieces = [tok.token_to_id("[UNK]")]
    return pieces


def make_windows(chats, folder):
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    windows = []
    for i, chat in enumerate(chats):
        windows.extend(split_chat(i, chat, tok))
    return windows


def tokenize_chat(c, tok, sep):
    ids, types, off, first, last = [], [], {}, {}, {}
    for j, (side, t) in enumerate(c.messages):
        ids.extend(encode(tok, ROLE[int(side)] + ":"))
        for m in TOK.finditer(t):
            word = m[0]
            if MASK.fullmatch(word):
                if word.startswith("<"):
                    label = "ссылка"
                    if word == "<IMAGE>":
                        label = "фото"
                    elif "PERSON" in word:
                        label = "имя"
                    ids.extend(encode(tok, label))
                continue
            word = SPECIAL.get(word, word)
            sub = encode(tok, word)
            a, b = m.span()
            first[j, a] = len(ids)
            last[j, b] = len(ids) + len(sub) - 1
            for n in range(len(sub)):
                off[len(ids) + n] = (j, a, b, n == 0, n == len(sub) - 1)
            ids.extend(sub)
        ids.append(sep)
        types.extend([int(side)] * (len(ids) - len(types)))
    return ids, types, off, first, last


def locate(c, opts, first, last):
    spans = []
    for sp, old in opts:
        a = first.get((sp.turn, sp.start))
        b = last.get((sp.turn, sp.end))
        if a is not None and b is not None:
            spans.append((a, b, old, sp.value(c) == c.target))
    gold = []
    if c.target and c.target != NONE:
        for j, (_, t) in enumerate(c.messages):
            for match in re.finditer(re.escape(c.target), t):
                a, b = first.get((j, match.start())), last.get((j, match.end()))
                if a is not None and b is not None:
                    gold.append((a, b))
    return spans, gold


def split_chat(i, c, tok):
    cls = tok.token_to_id("[CLS]")
    sep = tok.token_to_id("[SEP]")
    size = 128
    opts = list(candidates(c))
    if not opts:
        return []
    ids, types, off, first, last = tokenize_chat(c, tok, sep)
    spans, gold = locate(c, opts, first, last)
    pref = [cls] + encode(tok, CATEGORY[c.vertical]) + [sep]
    length = size - len(pref) - 1
    windows = []
    while spans:
        left = spans[0][0]
        cut = len(spans)
        for k, span in enumerate(spans):
            if span[1] >= left + length - 40:
                cut = k
                break
        cut = max(1, cut)
        group, spans = spans[:cut], spans[cut:]
        right = max(q[1] for q in group)
        start = min(max(0, len(ids) - length), max(0, (left + right - length) // 2))
        stop = min(start + length, len(ids))
        d = len(pref) - start
        choices = [(a + d, b + d, old, g) for a, b, old, g in group if start <= a <= b < stop]
        if not choices:
            continue
        targets = [(a + d, b + d) for a, b in gold if start <= a <= b < stop]
        windows.append(
            Window(
                i,
                pref + ids[start:stop] + [sep],
                [0] * len(pref) + types[start:stop] + [0],
                {k + d: off[k] for k in range(start, stop) if k in off},
                choices,
                targets,
                c.target == NONE or any(x[3] for x in group),
            )
        )
    return windows


def raw(c, w, a, b):
    j, start, _, _, _ = w.offsets[a]
    k, _, end, _, _ = w.offsets[b]
    assert j == k
    return c.messages[j][1][start:end]


def price_features(c, w, a, b, old):
    j = w.offsets[a][0]
    text = c.messages[j][1]
    v = raw(c, w, a, b)
    nd = sum(t.isdigit() for t in v)
    return [
        float(old),
        min(nd / 6, 1),
        float(nd > 0),
        float(v.isdigit()),
        min((b - a) / 6, 1),
        j / max(1, len(c.messages) - 1),
        float(text.strip(" .!?\t\n,") == v),
        float("₽" in v),
    ]


def answer_masks(w, mask, positive):
    mask[0, :] = True
    for k, (_, a, b, first, last) in w.offsets.items():
        mask[k] = (first, last)
    for a, b in w.answers:
        positive[a, 0] = positive[b, 1] = True
    positive[0] = ~positive.any(axis=0)


def pack(rows, windows):
    n = len(windows)
    sz = 128
    width = max(len(w.candidates) for w in windows) + 1
    ids, types = np.zeros((2, n, sz), dtype=np.int64)
    starts, ends = np.zeros((2, n, width), dtype=np.int64)
    feats = np.zeros((n, width, 8), dtype=np.float32)
    valid, yes = np.zeros((2, n, width), dtype=bool)
    qa_mask, qa_yes = np.zeros((2, n, sz, 2), dtype=bool)
    weights = np.ones(n, dtype=np.float32)
    covers = set()
    groups = defaultdict(list)
    for i, w in enumerate(windows):
        c = rows[w.chat]
        length = len(w.ids)
        ids[i, :length] = w.ids
        types[i, :length] = w.types
        answer_masks(w, qa_mask[i], qa_yes[i])
        valid[i, 0] = True
        for h, (a, b, old, gold) in enumerate(w.candidates, 1):
            starts[i, h], ends[i, h] = a, b
            valid[i, h], yes[i, h] = True, gold
            feats[i, h] = price_features(c, w, a, b, old)
        yes[i, 0] = not yes[i, 1:].any()
        if not yes[i, 0]:
            covers.add(w.chat)
        if c.vertical == "Services":
            weights[i] *= 1.25
        elif c.vertical == "Realty":
            weights[i] *= 1.1

        groups[
            ((length + 31) // 32 * 32, min(width, max(12, ((len(w.candidates) + 12) // 12) * 12)))
        ].append(i)
    tensors = tuple(
        torch.from_numpy(x)
        for x in (ids, types, starts, ends, feats, valid, yes, qa_mask, qa_yes, weights)
    )

    return groups, covers, tensors


def take(tensors, idx, length, width, device):
    output = []
    indices = torch.tensor(idx, dtype=torch.long)
    for i, tensor in enumerate(tensors):
        if i in (0, 1, 7, 8):
            tensor = tensor[:, :length]
        elif i < 7:
            tensor = tensor[:, :width]
        output.append(tensor.index_select(0, indices).to(device))
    return output


def batches(groups, subset, batch_size, rng=None):
    indices = []
    for (length, width), items in groups.items():
        ids = [i for i in items if i in subset]
        if rng is not None:
            rng.shuffle(ids)
        indices.extend(
            (ids[j : j + batch_size], length, width) for j in range(0, len(ids), batch_size)
        )
    if rng is not None:
        rng.shuffle(indices)
    return indices
