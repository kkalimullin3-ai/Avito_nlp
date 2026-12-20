import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from price.data import VERTICALS
from price.grammar import generate
from price.prices import GREETING, LEFT, RIGHT, Span, candidates, mask

CUES = {
    "for": r"\bза\b",
    "offer": r"предл[оа]|да[мю]\b|предлаг|дать\b|даете|дадите|предлож|могу дать",
    "take": r"заб[ие]|куп(?!л[ею]н)|возьм|б[еи]р[еуе]|забр|берём|сним|снят",
    "give": r"прода|отда|отд[ае]|сда[мдете]|отпуст|прод[оа]ете",
    "ability": r"мож|мог|готов|получи|возмож|реаль|смог",
    "agree": r"догово|давай|соглас|устро|пойдет|окей|под[оа]йдет|\bпо рукам|устраив|пойдет|подходит|сдела",
    "limit": r"бюдж|бюд[жш]|рассчит|расчит|расчет|улож|влож|ориентир|предел|вписа|потолок|на руках|располага|готов.*платить",
    "limit2": r"макс|больше нет|всего есть|последн|кра[йя]|финал|только|не более|не выше|не больше|не потян|меньше",
    "wish": r"хот|готов|могу|могл|рассматр|интерес|дума[лю]|жел[а]|ищ[уе]|нуж[еан]",
    "cash": r"налич|нал\b|деньг|сразу|запла|оплат|живые|\bнал[ау]\b|рубл",
    "soon": r"сегодня|завтра|прие[хдз]|подъе|сейча|вечером|утром|срочн",
    "discount": r"ски[дн]|уступ|сбро|сниж|сбив|сбрасы|сбав|подвин|подвин|подвиж|снимете|поторг",
    "deal": r"торг|цен[еуаы]|стоим|сумм|дорог|дешев|денег|деньг|цена|за сколько",
    "other": r"обмен|меняете|доплат|разниц|рассроч|кредит|ипотек|аренд|залог|комис|взнос|сдач|аванс|предопл|задат|доставк|пересыл|ремонт",
    "prior": r"объявлен|указа|написа|вчера|взял|брал|покупал|платил|выстав|стоял|просил|предлагал|стоит|стоят|наш[её]л|видел|есть за|продал",
    "howmuch": r"скол[ьк]|поч[её]м|обойдет|счита|будет стоить|выйдет|обойдется|расценк",
    "ask": r"\b(ка[кч][а-я]*|ч[ет]о|где|зачем|когда|кому|куда|кто|откуда)\b",
    "no": r"\bнет\b|не (?:под|готов|буд|интерес|отда|прод|мог|устро|рассмат|торг)|отказ|неа|без торга|мало|низк|дешево|смешно|смешн|извини|к сожален|удач|не получится|не могу|увы|маловато|не меньше|дороже",
    "yes": r"\bда\b|хорош|\bок\b|ладно|приезжа|забирай|соглас|договорил|когда|готов[аы]? заб|устроит|можно",
    "correct": r"ошиб|имел|точнее|опечат|перепут|хотел сказать|извин|вернее|не так|тогда",
    "thanks": r"спасибо|буду дум|подума|понял|ясно|удач",
    "hello": r"добры|доброго|доброе|здрав|привет|драт|салам|салям",
    "time": r"час|сегодня|завтра|минут|утр[ао]|вечера|ночи|врем[яе]|дней|дн[яе]|суток|год[ау]?\b|лет\b|мес",
    "question": r"\?",
    "digit": r"\d",
    "currency": r"₽|руб|тыс|милл|млн|лям|тыщ|\d\s*(?:тр|[рктk])\b",
}
PAT = {k: re.compile(value_text) for k, value_text in CUES.items()}
UNIT = re.compile(
    r"^\s*(?:%|[:×хx*/]|лет|год|г\b|км|см|мм|м[²2]|метр|кв|дн|час|ч\b|утр|вечер|мин|люд|чел|мест|двер|пар|шт|дек|янв|фев|мар|апр|мая|ию|авг|сен|окт|ноя|раз|гб|gb|pro|л\b|сот|этаж|комн|подъ|кг|числ|день|месяц|соток|\-?[ийех]\b)"
)
PRE = {
    k: re.compile(r"(?:^|\W)(?:" + p + r")[\s:,.!\-≈~]*$")
    for k, p in {
        "to": "до|не более|не больше|в пределах|на сумму|около|примерно|районе|порядка|бюджет",
        "from": "от|по|с|из|начиная с",
        "at": "в|во|к|на|после|через|с|время|лет|дней",
        "for": "за",
        "have": "есть|могу|готов[аы]?|дам|даю|мог[у]|только|давайте|рассчитываю|рассмотрю|руках|устроит",
    }.items()
}
CURRENCY = re.compile(r"₽|\$|руб|р\.?$")
THOUSAND = re.compile(r"[кkт]|штук")
MILLION = re.compile(r"м|лям")
NUMBER = re.compile(r"\d+")
LETTER = re.compile("[a-zа-яё]")
SCALE_TAIL = re.compile(r"^[.,]?\s*(?:руб|₽|тыс|млн|мил|лям|тыщ|тр\b|т\b|к\b|р\b)")
GREETING_ONLY = re.compile(
    r"[\W_]*(?:(?:здрав\w*|добры[йе] (?:день|вечер)|доброе утро|привет|доброго дня|салам)[\W_]*)?$"
)
SEPS = re.compile("[^а-яa-z0-9]+")


def number(value_text):
    ds = NUMBER.findall(value_text)
    digits = "".join(ds)
    x = float(digits[:12] or 0)
    if len(ds) > 1 and len(ds[-1]) < 3 and ("." in value_text or "," in value_text):
        x /= 10 ** len(ds[-1])
    mil = bool(MILLION.search(value_text))
    tho = bool(THOUSAND.search(value_text))
    return digits, x, x * (1e6 if mil else 1e3 if tho else 1), mil, tho


def spelling(value_text):
    digits, x, total, mil, tho = number(value_text)
    return dict(
        charlen=len(value_text),
        digits=len(digits),
        alpha=len(LETTER.findall(value_text)),
        num=x,
        total=total,
        zeros=len(digits) - len(digits.rstrip("0")),
        five=digits.endswith("5"),
        round=digits.endswith(("0", "5")),
        year=1950 <= x <= 2030,
        currency=bool(CURRENCY.search(value_text)),
        million=mil,
        thousand=tho,
        space=" " in value_text,
        nbsp="\xa0" in value_text,
        comma="," in value_text,
        dot=value_text.count("."),
        period=value_text.endswith("."),
        dash="-" in value_text,
        blocks=len(NUMBER.findall(value_text)),
        decimal=len(value_text.rsplit(".", 1)[-1]) if "." in value_text else 0,
    )


def surroundings(s, before_text, after_text, value_text):
    return dict(
        before=len(before_text),
        after=len(after_text),
        length=len(s),
        fraction=len(value_text) / len(s),
        lwords=len(before_text.split()),
        rwords=len(after_text.split()),
        lnum=len(NUMBER.findall(before_text)),
        rnum=len(NUMBER.findall(after_text)),
        bare=not SEPS.sub("", before_text + after_text),
        hello=bool(GREETING_ONLY.fullmatch(before_text)),
        simple=bool(GREETING.fullmatch(before_text)) and not SEPS.sub("", after_text),
        left=bool(LEFT.search(before_text)),
        right=bool(RIGHT.search(after_text)),
        unit=bool(UNIT.match(after_text)),
        scale_right=bool(SCALE_TAIL.match(after_text)),
        alpha_r=after_text[:1].isalpha(),
        alpha_l=before_text[-1:].isalpha(),
        more_r=bool(re.match(r"^[.,:\-\u2013\u2014 ]*\d", after_text)),
        more_l=bool(re.search(r"\d[.,:\-\u2013\u2014 ]*$", before_text)),
    )


def punctuation(s, before_text, after_text):
    lstr, rstr = before_text.rstrip(), after_text.lstrip()
    return dict(
        ques=rstr.startswith("?"),
        nextdot=after_text.startswith("."),
        newline="\n" in s,
        voice="<voice>" in s,
        left_dash=lstr.endswith(("-", "\u2013", "\u2014")),
        right_dash=rstr.startswith(("-", "\u2013", "\u2014")),
        rightcolon=rstr.startswith(":"),
        leftcolon=lstr.endswith(":"),
        rightplus=rstr.startswith("+"),
        leftplus=lstr.endswith("+"),
        percent="%" in after_text[:6],
        bracket="(" in s,
    )


def local(chat, span, old, s, mentions):
    i, a, b = span
    value_text = s[a:b]
    before_text, after_text = s[:a], s[b:]
    left, right = before_text[-50:], after_text[:50]
    spans = mentions[i]
    prefix = max((p.end - b for p in spans if p.start == a), default=0)
    suffix = max((a - p.start for p in spans if p.end == b), default=0)
    f = dict(
        side=chat.messages[i][0],
        old=old,
        longer=prefix,
        earlier=suffix,
    )
    f.update(spelling(value_text))
    f.update(surroundings(s, before_text, after_text, value_text))
    f.update(punctuation(s, before_text, after_text))
    f.update({value_text: chat.vertical == value_text for value_text in VERTICALS})
    f.update({"prep_" + k: bool(p.search(left)) for k, p in PRE.items()})
    for k, p in PAT.items():
        f["l_" + k] = bool(p.search(left))
        f["r_" + k] = bool(p.search(right))
    return f


def cue_flags(s):
    return {k: bool(p.search(s)) for k, p in PAT.items()}


def turn_features(f, prefix, flags, texts, index):
    exists = index is not None
    f[prefix + "len"] = len(texts[index]) if exists else -1
    for k in PAT:
        f[prefix + k] = exists and flags[index][k]


def ratios(f, name, x, candidates):
    values = [y for y in candidates if y]
    f[name + "count"] = len(values)
    f[name + "same"] = values.count(x) if x else 0
    f[name + "near"] = min((abs(y - x) / max(y, x) for y in values), default=2)
    f[name + "ratio"] = values[0] / x if x and values else -1
    f[name + "max"] = max(values, default=-1)


def normalized(text):
    return "".join(ch.lower()[0] for ch in mask(text)).replace("ё", "е")


def neighbors(i, sides, texts, flags):
    n = len(sides)
    before, after = range(i - 1, -1, -1), range(i + 1, n)
    context = dict(
        turn=i,
        turns=n,
        left=n - i - 1,
        progress=i / n,
        buyer_before=sides[:i].count(False),
        buyer_after=sides[i + 1 :].count(False),
    )
    for key, order, who in (
        ("prev_", before, True),
        ("reply_", after, True),
        ("self_", before, False),
        ("nextself_", after, False),
    ):
        j = next((t for t in order if sides[t] == who), None)
        context[key + "gap"] = abs(i - j) if j is not None else -1
        turn_features(context, key, flags, texts, j)
    replies = [t for t in after if sides[t]][:3]
    for k in PAT:
        context["later_" + k] = any(flags[j][k] for j in replies)
    return context


def feature_rows(chat, options):
    by_turn = defaultdict(list)
    reps = {}
    for p, _ in candidates(chat, both=True):
        by_turn[p.turn].append(p)
        reps[p.turn, p.start] = p
    values = {p: number(p.value(chat).lower())[2] for p in reps.values()}
    texts = [normalized(raw) for _, raw in chat.messages]
    sides = [seller for seller, _ in chat.messages]
    flags = [cue_flags(t) for t in texts]
    for c, inclusion in options:
        pos = Span(*c[:3])
        i, a, b = pos
        loc = local(chat, pos, c.source == "g0", texts[i], by_turn)
        loc.update(
            in_v2=inclusion[0],
            in_g1=c.source in ("g0", "g1"),
            money_symbol=bool(re.search("[₽$€₸]", c.text)),
            end_rub=bool(re.search(r"(?:р|руб|тр|рублей)\.?$", c.text, re.I)),
            mixed_scale=bool(re.search(r"\d\s*(?:млн|миллион\w*|лям\w*)\s*\d", c.text, re.I)),
        )
        context = neighbors(i, sides, texts, flags)
        prev = [p for p in values if p.turn < i or (p.turn == i and p.end <= a)]
        nxt = [p for p in values if p.turn > i or (p.turn == i and p.start >= b)]
        for key, group, seller in (
            ("prior_", prev[::-1], False),
            ("later_buyer_", nxt, False),
            ("seller_", prev[::-1], True),
            ("counter_", nxt, True),
        ):
            group = [p for p in group if sides[p.turn] == seller]
            ratios(context, key, loc["total"], [values[p] for p in group])
            context[key + "repeat"] = sum(p.value(chat) == c.text for p in group)
            context[key + "gap"] = abs(i - group[0].turn) if group else -1
        yield c, inclusion, loc, context


TOKEN = re.compile(r"[а-яa-z]+|\d+|[?!%₽$+:×/\u2013-]")
WIDTH = 7
SOURCES = (
    "g0",
    "g1",
    "part",
    "period",
    "terms",
    "separators",
    "written",
    "range",
    "suffix",
    "prefix",
    "compound",
)


def pieces(text, reverse=False):
    words = TOKEN.findall(text)
    if reverse:
        words.reverse()
    out = ["0" * min(5, len(w)) if w.isdecimal() else w[:4] for w in words[:WIDTH]]
    return tuple(out + [""] * (WIDTH - len(out)))


def neighbor(chat, texts, i, seller, step):
    end = -1 if step < 0 else len(texts)
    for j in range(i + step, end, step):
        if chat.messages[j][0] == seller:
            if step < 0:
                return pieces(texts[j][-90:], True)
            return pieces(texts[j][:90])
    return ("",) * WIDTH


def windows(chat, texts, c):
    i, a, b = c[:3]
    text = texts[i]
    left = pieces(text[max(0, a - 80) : a], reverse=True)
    right = pieces(text[b : b + 80])

    return (
        left
        + right
        + neighbor(chat, texts, i, True, -1)
        + neighbor(chat, texts, i, True, 1)
        + neighbor(chat, texts, i, False, 1)
    )


def amounts(c, local, context):
    x = local["num"]
    yield from (c.source == s for s in SOURCES)
    yield from (local["digits"] == k for k in range(7))
    yield from (x >= k for k in (2, 6, 10, 25, 50, 100, 500, 1000, 10000, 100000))
    yield from (x > 0 and x % k == 0 for k in (5, 10, 50, 100, 500, 1000))
    yield from (local[k] == 0 for k in ("before", "after", "lnum", "rnum", "longer", "earlier"))
    yield from (context[k] == 0 for k in ("turn", "left", "buyer_before", "buyer_after"))
    for prefix in ("prior_", "later_buyer_", "seller_", "counter_"):
        ratio = context[prefix + "ratio"]

        if ratio > 0:
            ratio = ratio * 1000 if ratio < 0.01 else ratio / 1000 if ratio > 100 else ratio
        yield from (
            0 < ratio < 0.5,
            0.5 <= ratio < 1,
            ratio == 1,
            1 < ratio <= 2,
            ratio > 2,
            context[prefix + "near"] < 0.2,
        )


@dataclass
class Examples:
    offsets: np.ndarray
    x: np.ndarray
    words: list[tuple[str, ...]]
    values: list[str]

    @property
    def owners(self):
        return np.repeat(np.arange(len(self.offsets) - 1), np.diff(self.offsets))


def build(inputs):
    values, words, offsets = [], [], [0]
    blocks, batch = [], []
    for chat in inputs:
        options = generate(chat)

        offsets.append(offsets[-1] + len(options))
        if not options:
            continue
        texts = [normalized(raw) for _, raw in chat.messages]

        for c, _, loc, ctx in feature_rows(chat, [(c, (True,)) for c in options]):
            values.append(c.text)
            words.append(windows(chat, texts, c))
            batch.append([*loc.values(), *ctx.values(), *amounts(c, loc, ctx)])
        if len(batch) >= 1024:
            blocks.append(np.asarray(batch, np.float32))
            batch.clear()
    if batch:
        blocks.append(np.asarray(batch, np.float32))
    assert offsets[-1] == len(values)
    x = np.concatenate(blocks) if blocks else np.empty((0, 0), dtype=np.float32)

    return Examples(np.array(offsets), np.sign(x) * np.log1p(np.abs(x)), words, values)


LEFT_CUES = (
    r"\b(?:бюдж\w*|закладыва\w*|рассчитыва\w*|готов\w* заплатить|плачу|на руках|могу дать)\b",
    r"\b(?:улож\w*|вписа\w*|предел\w*|потолок|рассчит\w*|не (?:более|дороже|выше)|максимум)\b",
    r"\b(?:по|за|до|в пределах|на сумму|в районе|даю|дал бы|предлагаю)\W*$",
    r"\b(?:предлагали|предложили|озвучили|сказали|говорили|насчитали|наш[её]л\w*|просили)\b",
    r"\b(?:у вас|в объявлен\w*|на сайте|написан\w*|указан\w*|по прайсу)\b",
    r"\b(?:платил\w*|брал\w*|купил\w*|отдал\w*|стоил\w*|раньше|уже заплатил\w*)\b",
    r"\b(?:сколько|почем|какая цена|посчита\w*|оцените|во сколько|что по цене)\b",
    r"\b(?:предоплат\w*|аванс\w*|доплат\w*|доставк\w*|задат\w*|залог\w*|комисси\w*|скидк\w*)\b",
    r"\b(?:скин\w*|уступ\w*|сбро\w*|подвин\w*|дешевле)\b.{0,12}\bна\W*$",
    r"\b(?:длина|высота|ширина|вес|объем|размер|площадь|тираж|метраж|время|дата)\b",
)
RIGHT_CUES = (
    r"^\W*(?:сдела\w*|смож\w*|возьмет\w*|соглас\w*|получится|устроит|реально|можно|пойдет|ок\b)",
    r"^\W*(?:готов\w*|забер\w*|забра\w*|возьму|даю|заплачу|рассмотр\w*|приеду|закажу)",
    r"^\W*(?:за|в|на)\s+(?:все|работ\w*|час|день|сутки|смен\w*|месяц|метр\w*|штуку|поездку)\b",
    r"^\W*(?:это|правильно|верно|стоит|будет стоить|обойдется|выйдет|входит|включ\w*)\b",
    r"^\W*(?:мин\w*|ч\b|ч[а.]с\w*|дн\w*|чел\w*|шт\w*|кг|км|метр\w*|см|мм|м[²2]|куб\w*|рейс\w*|тонн\w*)\b",
    r"^\W*(?:предлаг\w*|предлож\w*|прос\w*|сказал\w*|было|стоит|платил\w*)\b",
)
SELLER = (
    r"\b(?:нет|мало|ниже|не (?:поеду|готов|смогу|получится|выгодно|сделаю)|дороже|минимум|дешево)\b",
    r"\b(?:да|хорошо|ладно|давайте|договорились|соглас\w*|устраива\w*|приезжа\w*)\b",
    r"\b(?:сколько (?:готовы|дадите|платите)|бюджет\w*|рассчитыва\w*|предлагайте|ваша цена)\b",
    r"\b(?:стоимость|цена|обычно|зависит|прайс|расчет|за час|за метр|за работу|от \d+)\b",
)
CLAUSE = re.compile(r"[!?;\n]|(?<!\d)[.,]|[.,](?!\d)")


def cues(chat, candidate):
    i, start, end = candidate[:3]
    text = normalized(chat.messages[i][1])
    left = CLAUSE.split(text[:start])[-1][-80:]
    right = CLAUSE.split(text[end:], maxsplit=1)[0][:80]
    previous = next((normalized(s) for side, s in reversed(chat.messages[:i]) if side), "")
    reply = next((normalized(s) for side, s in chat.messages[i + 1 :] if side), "")
    return [
        int(bool(re.search(pattern, region)))
        for region, patterns in (
            (left, LEFT_CUES),
            (right, RIGHT_CUES),
            (previous, SELLER),
            (reply, SELLER),
        )
        for pattern in patterns
    ]


def design(rows):
    data = build(rows)
    extras, keys = [], []
    for c in rows:
        chat = c
        options = generate(chat)
        keys.append([p.text for p in options])
        extras.extend(cues(chat, p) for p in options)
    assert data.values == [s for group in keys for s in group]
    data.x = np.column_stack((data.x, np.asarray(extras, dtype=np.float32)))
    return data, keys
