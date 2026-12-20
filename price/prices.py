import re
from typing import NamedTuple

MASK = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9A-Fa-f]{4}")
NUMBER = r"\d+(?:[ \u00a0\u202f]\d{3}(?!\d)|[.,]\d+)*"
SCALE = r"(?:тыс(?:яч[аиу]?)?|т\.?[ \u00a0]?р\.?|[ткk]|млн|миллион(?:а|ов)?|мил|лям(?:а|ов)?)"
RUBLE = r"(?:руб(?:л(?:ей|я|ь))?|р|₽)"
AMOUNT = re.compile(
    NUMBER + rf"(?:[ \u00a0]*(?:{SCALE}(?:[ \u00a0]*{RUBLE})?|{RUBLE})(?![а-яa-zё]))?", re.I
)
LEFT = re.compile(
    r"\b(?:за|предлагаю|предложить|даю|дам|давайте|бюджет(?: на услугу)?(?: до)?|максимум|"
    r"на руках|готов(?:а|ы)?(?: купить| дать| отдать| заплатить)?|рассчитыва[юл]а? на)\s*[:≈-]?\s*$",
    re.I,
)
RIGHT = re.compile(
    r"^[\s,!?-]*(?:отда|отд[её]т|заб[еи]|прода|куплю|беру|договор|уступ|сда[дё]|по рукам|"
    r"сможете|край|максимум|рассмотр|предлож|готов|можно)",
    re.I,
)
GREETING = re.compile(
    r"[\s.,!?()_+\-]*(?:(?:здравствуйте|добрый день|добрый вечер)[\s.,!?()_+\-]+)?", re.I
)
PUNCT = re.compile(r"[\s.,!?()_+\-]*")


class Span(NamedTuple):
    turn: int
    start: int
    end: int

    def value(self, chat):
        return chat.messages[self.turn][1][self.start : self.end]


DIGIT = r"\d+(?:(?:[ \u00a0\u202f]+\d{3}(?!\d))|(?:[.,]\d+))*"
RUB = r"(?:₽|\$|руб(?:л(?:ей|я|ь|и|е))?|р|рэ|рб|баксов|дирхам)"
THOU = r"(?:т(?:ыс(?:яч[еиау]?|ч|яча)?|ыщ[аиу]?|сч|ыч)?|[кk]|штук)"
MILL = r"(?:мил?лион(?:а|ов)?|мильон|млн|милл?|мл|лям(?:а|ов|он)?|миль|м)"
SCALE = f"(?:{THOU}|{MILL})"
B = r"(?![a-zа-яё])"
W = r"[ \t\u00a0\u202f]*"
SUFFIX = rf"(?:{SCALE}(?:\.?{W}{RUB})?|{RUB}){B}"
UNITS = (
    r"од(?:ин|на|ну|но)|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|"
    r"восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|"
    r"восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|"
    r"восемьсот|девятьсот|[тч]р[её]хсот|полтора|полторы|полтинник|десятк[ау]|"
    r"сотк[ауи]|сот(?:ню|ня|ен)|штуку|косарь|пятихатк[ау]|полмиллиона|"
    r"тыс(?:яч[иеау]?)?|тыщ[аиу]?|мил?лион(?:а|ов)?|мильон|лям(?:а|ов|он)?"
)
WORD = rf"(?:{UNITS}){B}"
ANCHOR = re.compile(rf"\d|(?<!\w){WORD}", re.I)
PARTS = [
    rf"{DIGIT}{W}{SUFFIX}",
    rf"{DIGIT}[.,]{W}{SUFFIX}",
    rf"{DIGIT}{W}{MILL}\.?{W}\d+(?:{W}{THOU})?(?:\.?{W}{RUB})?{B}",
    rf"(?<!\w){WORD}(?:\s+{WORD}){{0,5}}(?:\s+{RUB}{B})?",
    rf"(?<!\w)(?:тыс[яечауи]*|тыщ[аиу]?|миллион|лям|мил)(?:\s+за)?\s+{DIGIT}(?:{W}{SUFFIX})?",
    rf"{DIGIT}{W}[-\u2013\u2014]{W}{DIGIT}(?:{W}{SUFFIX})?",
    rf"{DIGIT}\s*[.,:]\s+\d+(?:{W}{SUFFIX})?",
    rf"{DIGIT}(?:{W}{SUFFIX})?{W}/\s*(?:час|месяц|мес|сутки|день|год|кв\.?м){B}",
    rf"{DIGIT}(?:-|\s*)(?:ку|ка|к[иу]|нал){B}",
    rf"{DIGIT}",
]
MORE = [re.compile(p, re.I) for p in PARTS]
PERIOD = re.compile(r"(?:[\d\s](?:т|р|руб|тр|млн|тыс|тыс\.р|т\.р))$", re.I)


def mask(text):
    for match in MASK.finditer(text):
        a, b = match.span()
        text = text[:a] + "_" * (b - a) + text[b:]
    return text


def candidates(chat, extended=True, both=False):
    for j, (side, t) in enumerate(chat.messages):
        if side and not both:
            continue
        s = mask(t)
        if not ANCHOR.search(s):
            continue
        old = {m.span() for m in AMOUNT.finditer(s)}
        spans = set(old)
        if extended:
            for p in MORE:
                for m in p.finditer(s):
                    a, b = m.span()
                    if b - a <= 40:
                        spans.add((a, b))
                        if s[b : b + 1] == "." and PERIOD.search(s[a:b]):
                            spans.add((a, b + 1))
        for a, b in sorted(spans):
            yield Span(j, a, b), (a, b) in old
