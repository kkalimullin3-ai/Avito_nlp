import re
from collections import defaultdict
from typing import NamedTuple

from price.prices import DIGIT, WORD, Span, candidates, mask

W = r"[ \t\u00a0\u202f]*"
B = r"(?![а-яa-zё])"

K = r"(?:тыс[яиа]?[чш]?[аиуе]?|тис[яиа]?[чш]?[аиуе]?|тыщ[аиу]?|ты[рчм]?|т[сч]|ток|т|[kк])"
M = r"(?:м[ .]*л[ .]*н|м[ .]*л|мил{1,2}(?:ион(?:а|ов)?)?|лям(?:а|ов)?|лимон(?:а|ов)?|[кk]{2}|м|л)"
R = r"(?:руб(?:л(?:ей|я|ь|и)?)?|р[тб]?|р[еуэ]|доллар(?:а|ов)?|евро|сом|сум|тенге|[pр])"
SIGN = r"[₽$€£¥₸]"
SCALE = rf"(?:{M}|{K}|десятк[аиу]|сот(?:ни|ен)?|штук|[ҳх]азор)"
MONEY = rf"(?:{SIGN}|{R}{B})"
END = rf"(?:{SCALE}(?:\.?{W}{MONEY}|{B})|{MONEY})"
TERM = (
    r"(?:час(?:а|ов)?|день|сутки|месяц|мес|год|квадрат(?:ный метр)?|кв\.?\s*м|м[²2]|"
    r"метр|куб|км|кг|тонн[ауы]?|литр|человек[а]?|чел|место|комнату|шт(?:ук[ауи]?)?)"
)
EXTRA = (
    r"(?:к\.?\s*у|коммунал\w*|ком\.?\s*услуг\w*|сч[её]тчик\w*|плат[её]ж\w*|"
    r"жкх|ндс|газ|вода|свет|электричеств\w*)"
)
TAIL = re.compile(
    rf"(?:{W}(?:[./]|\s+(?:за|в|на)\s+){W}(?:1\s*)?{TERM}{B}|"
    rf"{W}\.?{W}(?:\+|с\b|плюс\b){W}{EXTRA}{B}|"
    rf"\s+(?:максимум|минимум|потолок|ежемесячн\w*|наличными){B}|{W}(?:\+\-|±))",
    re.I,
)
END_RE = re.compile(rf"{W}(?:[.,]{W})?{END}", re.I)
ABBR = re.compile(r"(?:[ктрмлp]|тр|т\s*\.\s*р|кк|мл|млн|милл?|тыс|руб|мес|шт|кг)$", re.I)
NUM = re.compile(rf"(?<!\d){DIGIT}")
DIGIT_NOISE = re.compile(
    r"(?<!\d)\d+(?:(?:\s*[:/]\s*\d{3}|\s+[.,]\s*\d{1,3}|[.,]\s+\d{1,3}){1,3}|"
    r"\s?[оoОO]{1,3}(?!\w)|\s+\d{1,2}(?![\d:]))"
)
COLLECTIVE = (
    r"(?:пару|пол(?:овин[ау])?\s+цен[ыау]|пят[её]рк[ау]|единичк[ау]|двушк[ау]|"
    r"тр[её]шк[ау]|лимон(?:а|ов)?|полтос|косар(?:ь|я|ей)|пятьсят|писят)"
)
WORD_ATOM = rf"(?:{WORD}|{COLLECTIVE}{B})"
WRITTEN = re.compile(rf"(?<!\w){WORD_ATOM}(?:\s+{WORD_ATOM}){{0,5}}", re.I)
FUSED = re.compile(
    r"(?<!\w)(?:(?:сто|двести|триста|четыреста|[а-я]{3,6}сот)"
    r"(?:двадцать|тридцать|сорок|п[ия]т?ь?с[яе]т|[а-я]{3,6}десят|девяносто)|"
    r"(?:лям|миллион|рубль|тысяч)\s*(?:чик|ка|ку|ик|ов))\b",
    re.I,
)
COMPOUND = re.compile(rf"(?<!\d){DIGIT}{W}{M}\.?{W}{DIGIT}", re.I)
PREFIX = re.compile(
    rf"(?<!\w)(?:{R}|тыс(?:яч[иу]?)?|тыщ[иу]?|миллион|лям)\s+(?:за\s+)?{DIGIT}", re.I
)

RANGE = re.compile(rf"(?<!\d){DIGIT}(?:{W}{END})?{W}(?:[-\u2013\u2014…]|\bдо\b){W}{DIGIT}", re.I)


class Candidate(NamedTuple):
    turn: int
    start: int
    end: int
    text: str
    source: str


def put(options, j, s, t, a, b, tag):
    if 0 < b - a <= 48 and s[a:b] == t[a:b] and s[a:b].strip() == s[a:b]:
        options.setdefault(Span(j, a, b), tag)


def unit(options, j, s, t, a, b, tag):
    put(options, j, s, t, a, b, tag)
    match = END_RE.match(s, b)
    if match:
        if tag == "number":
            tag = "suffix"
        put(options, j, s, t, a, match.end(), tag)


def order(candidate):
    priority = {"g0": 0, "g1": 1}
    return priority.get(candidate.source, 2), candidate[:3]


def generate(chat):
    options = {sp: "g0" if old else "g1" for sp, old in candidates(chat, both=True)}
    turns = defaultdict(list)
    for p in options:
        turns[p.turn].append(p)
    for j, (_, t) in enumerate(chat.messages):
        s = mask(t)
        for m in NUM.finditer(s):
            a, b = m.span()
            unit(options, j, s, t, a, b, "number")

            for sep in re.finditer(r"[.,\s]+", m[0]):
                put(options, j, s, t, a, a + sep.start(), "part")
        for regex, tag in [
            (COMPOUND, "compound"),
            (DIGIT_NOISE, "separators"),
            (PREFIX, "prefix"),
            (RANGE, "range"),
            (WRITTEN, "written"),
            (FUSED, "written"),
        ]:
            for m in regex.finditer(s):
                unit(options, j, s, t, *m.span(), tag)
        if not turns[j] and not any(p.turn == j for p in options):
            continue
        for p in [p for p in options if p.turn == j]:
            a, b = p.start, p.end
            if s[b : b + 1] == "." and (ABBR.search(s[a:b]) or re.fullmatch(r"\d+[.,]\d+", s[a:b])):
                put(options, j, s, t, a, b + 1, "period")
            if re.search(r"\d", s[a:b]):
                tail = TAIL.match(s, b)
                if tail:
                    put(options, j, s, t, a, tail.end(), "terms")
    result = []
    for span, source in options.items():
        if not chat.messages[span.turn][0]:
            result.append(Candidate(*span, span.value(chat), source))
    return sorted(result, key=order)
