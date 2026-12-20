import math
import re
import zlib
from collections import Counter
from functools import lru_cache

import numpy as np
import torch

from price.data import VERTICALS
from price.prices import GREETING, LEFT, PUNCT, RIGHT, candidates, mask

BUCKETS = 16384
WIDTH = 8
PARTS = 8
TOKEN = re.compile(r"[а-яёa-z]+|\d+|_+|[^\s]", re.I)


def bucket(text):
    return 1 + zlib.crc32(text.encode()) % BUCKETS


@lru_cache(maxsize=60000)
def pieces(token):
    if token.isdecimal():
        token = "#" * min(len(token), 7)
    if token.startswith("_"):
        token = "_"
    framed = "^" + token + "$"
    grams = [framed[i : i + 3] for i in range(len(token))]
    if len(grams) > PARTS - 3:
        grams = grams[:3] + grams[-2:]
    ids = list(map(bucket, ["w" + token, "s" + token[:4], "e" + token[-3:], *grams]))
    return ids + [0] * (PARTS - len(ids))


def tokens(text):
    return TOKEN.findall(text.lower().replace("ё", "е"))


def window(seq):
    return [pieces(w) for w in seq[:WIDTH]] + [[0] * PARTS] * max(0, WIDTH - len(seq))


def flag(pattern, text):
    return bool(re.search(pattern, text))


def number(s):
    return "".join(ch for ch in s if ch.isdecimal())


def log(n):
    return math.log1p(n) / 3


def boundary_flags(chat, spans, span, old):
    j, a, b = span
    longer = [s for s, _ in spans if s.turn == j and s.start <= a and s.end >= b and s != span]
    shorter = [s for s, _ in spans if s.turn == j and s.start >= a and s.end <= b and s != span]
    return [
        *(chat.vertical == vert for vert in VERTICALS),
        old,
        bool(longer),
        bool(shorter),
        any(s.start < a for s in longer),
        any(s.end > b for s in longer),
        any(s.start > a for s in shorter),
    ]


def number_flags(value_text):
    nm = number(value_text)
    n = len(nm)
    return [
        *(n == q for q in range(8)),
        n >= 8,
        log(n),
        log(len(value_text)),
        nm.startswith("0"),
        nm.endswith("0"),
        nm.endswith("00"),
        nm.endswith("000"),
        nm.endswith("5"),
        nm[:1] in ("1", "2"),
        n == 4 and "1900" <= nm <= "2030",
        n > 0 and nm.isascii() and int(nm[:4]) <= 24,
        flag(r"[.,]", value_text),
        flag(r"[.,]\d", value_text),
        flag(r"\s", value_text),
        value_text.endswith("."),
        flag(r"[а-яa-z₽$]", value_text),
        flag(r"руб|р\.?$|₽|\$", value_text),
        flag(r"ты|[ктk]", value_text),
        flag(r"м|лям", value_text),
        flag(r"[-\u2013\u2014/]", value_text),
        flag(r"^\D", value_text),
        flag(r"\d$", value_text),
    ]


def position_flags(text, before_text, after_text, left, right):
    return [
        flag(r"\w$", before_text),
        flag(r"^\w", after_text),
        flag(r"^\s*\?", after_text),
        flag(r"\?", text),
        flag(r"[:/+-]$", before_text),
        flag(r"^[:/+-]", after_text),
        flag(r"^\s*%", after_text),
        flag(r"\d", before_text),
        flag(r"\d", after_text),
        bool(LEFT.search(before_text)),
        bool(RIGHT.search(after_text)),
        bool(GREETING.fullmatch(before_text)),
        bool(PUNCT.fullmatch(after_text)),
        not before_text.strip(),
        not after_text.strip(),
        log(len(before_text)),
        log(len(after_text)),
        log(len(text)),
        log(len(left)),
        log(len(right)),
    ]


def phrase_flags(text, before_text, after_text):
    return [
        flag(r"\b(за|до|по)\s*$", before_text),
        flag(r"\b(на|от|с|в)\s*$", before_text),
        flag(
            r"\b(отда|отде|заб[еи]|куп|прода|беру|предлаг|предлож|готов|дам|даю|могу дать|уступ|возьм|дава|соглас|рассмот|смож|можн|по рукам|реаль|плачу)",
            text,
        ),
        flag(
            r"бюджет|рассчитыва|макс|потолок|на руках|располага|готов.{0,12}плат|не больше|денег|влез|улож|финанс|налич|дорого",
            text,
        ),
        flag(r"цен|стои|сумм|сколько|оплат|платить|руб|тыс|₽|торг", text),
        flag(r"скид|скин|сбро|сниж|уступ|подвин|минус|доплат|дешев|достав", text),
        flag(
            r"^\W*(час|мин|утра|вечер|завтра|числ|дн|день|месяц|год|лет|шт|кв|кг|см|мм|человек|чел|комн|метр|м2|км|этаж|соток|пассаж|спал|дней|тонн|ноч)",
            after_text,
        ),
        flag(
            r"\b(за|до|готов|предл|покуп|цен|бюджет|рассчит|дам|отда|заб[еи]|макс|стои|плат|денег|могу)\w*.{0,14}$",
            before_text,
        ),
        flag(r"\b(скид|скин|сбро|доплат|дешев|достав|минус)\w*.{0,12}$", before_text),
        flag(
            r"\b(за|до|предлож|цен|бюджет|рассчит|дам|отда|заб[еи]|макс|стои|плат|денег|могу)\w*.{0,25}$",
            before_text,
        )
        or bool(RIGHT.search(after_text)),
    ]


def neighbor_flags(msgs, j, value_text):
    before = msgs[j - 1][1] if j else ""
    after = msgs[j + 1][1] if j + 1 < len(msgs) else ""
    return [
        j == 0,
        j + 1 == len(msgs),
        log(j),
        log(len(msgs) - 1 - j),
        j / len(msgs),
        log(len(msgs)),
        bool(j and msgs[j - 1][0]),
        bool(j + 1 < len(msgs) and msgs[j + 1][0]),
        log(len(before)),
        log(len(after)),
        "?" in before,
        "?" in after,
        flag(r"\d", before),
        flag(r"\d", after),
        value_text in before,
        value_text in after,
        flag(
            r"цен|сколько|бюджет|предлаг|предлож|предл[оа]ж|рассчит|ваш|хотел|сумм|готов|денег|даете|дадите|вариант|торг",
            before,
        ),
        flag(
            r"\b(нет|не |да\b|дава|можно|дорого|дешев|мало|заб[еи]|хорошо|соглас|готов|торг|отда|прода|цена|край|извин|увы|смож|ок\b|спасибо)",
            after,
        ),
    ]


def other_offers(chat, msgs, spans, span, freq, per_turn, value):
    j, a, b = span
    n = len(number(value.lower()))
    other = [s for s, _ in spans if s.turn != j or s.end <= a or s.start >= b]
    prev_offer = [s for s in other if s < span]
    next_offer = [s for s in other if s > span]
    return [
        log(len(spans)),
        log(len(freq)),
        log(freq[value]),
        freq[value] > 1,
        log(per_turn[j]),
        not prev_offer,
        not next_offer,
        log(len(prev_offer)),
        log(len(next_offer)),
        any(s.turn == j for s in prev_offer),
        any(s.turn == j for s in next_offer),
        any(s.turn < j for s in prev_offer),
        any(s.turn > j for s in next_offer),
        any(len(number(s.value(chat))) > n for s in other),
        any(len(number(s.value(chat))) < n for s in other),
        any(s and value in t for s, t in msgs),
    ]


def describe(chat, extended):
    spans = list(candidates(chat, extended=extended))
    if not spans:
        return
    msgs = [(s, mask(t).lower().replace("ё", "е")) for s, t in chat.messages]
    vals = [span.value(chat) for span, _ in spans]
    freq = Counter(vals)
    per_turn = Counter(span.turn for span, _ in spans)
    for (span, old), value in zip(spans, vals):
        j, a, b = span
        text = msgs[j][1]
        before_text, after_text, value_text = text[:a], text[b:], text[a:b]
        left, right = tokens(before_text)[::-1], tokens(after_text)
        prev = tokens(msgs[j - 1][1])[::-1] if j else []
        nex = tokens(msgs[j + 1][1]) if j + 1 < len(msgs) else []
        seq = [window(x) for x in (left, right, prev, nex)]
        seq.append(window(tokens(re.sub(r"\d+", "#", value_text))))

        feats = boundary_flags(chat, spans, span, old)
        feats.extend(number_flags(value_text))
        feats.extend(position_flags(text, before_text, after_text, left, right))
        feats.extend(phrase_flags(text, before_text, after_text))
        dialog = neighbor_flags(msgs, j, value_text)
        dialog.extend(other_offers(chat, msgs, spans, span, freq, per_turn, value))
        yield value, seq, feats, dialog


class Data:
    def __init__(self, rows, extended=True):
        self.rows = rows
        self.keys = []
        self.bounds = [0]
        self.local_size = 0
        xs, ds = [], []
        for c in rows:
            keys = []
            for value, seq, feats, dialog in describe(c, extended):
                keys.append(value)
                xs.append(np.asarray(seq, np.int32))
                ds.append(np.asarray(feats + dialog, np.float32))
                self.local_size = len(feats)
            self.keys.append(keys)
            self.bounds.append(len(xs))
        self.x = torch.from_numpy(np.stack(xs))
        self.d = torch.from_numpy(np.stack(ds))
        self.bounds = np.array(self.bounds)
        self.sizes = np.diff(self.bounds)
