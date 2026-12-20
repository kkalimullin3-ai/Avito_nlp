from price.conversation_features import flag, log, number
from price.prices import candidates, mask


def similar(a, b):
    if not a or not b:
        return None
    x, y = float("0." + a[:12]), float("0." + b[:12])
    if not min(x, y):
        return None
    ratio = x / y
    if ratio > 4:
        ratio /= 10
    if ratio < 0.25:
        ratio *= 10
    return ratio


def compare_group(group, earlier, j, nm, value_text):
    if not group:
        return [0] * 10
    pos, val, x, h = group[0]
    if earlier:
        pos, val, x, h = group[-1]
    return [
        log(len(group)),
        abs(pos.turn - j) <= 1,
        len(nm) > len(x),
        any(h == 1 for _, _, _, h in group),
        any(0.66 < h < 1 for _, _, _, h in group),
        any(1 < h < 1.5 for _, _, _, h in group),
        any(nm == x for _, _, x, _ in group),
        len(value_text) > len(val),
        0.55 < h < 1.8,
        h > 1,
    ]


def reply_flags(msgs, j):
    prev = next((t for s, t in reversed(msgs[:j]) if s), "")
    nxt = next((t for s, t in msgs[j + 1 :] if s), "")
    follow = next((t for s, t in msgs[j + 1 :] if not s), "")
    conversation = " ".join(t for s, t in msgs if not s)
    return [
        flag(
            r"\b(нет|не |ниже|меньше|миним|низк|ски|торг|последн|дешев|цена|мало|за так|смешн|смеши|извин|увы|край|предлож|отда|прода|отказ|маловат|дорого)",
            nxt,
        ),
        flag(
            r"\b(да|забирай|приезжа|хорош|соглас|догово|давай|устроит|можно|конечно|оки?|ладно|продам|готов)",
            nxt,
        ),
        flag(
            r"\b(сколько|цен|предлож|бюджет|рассчиты|готов|за какую|дадите|сумм|предлаг|вариант|покуп)",
            prev,
        ),
        flag(
            r"\b(когда|сколько|время|какой|модель|где|размер|дата|какая|номер|какого|дней|точно|ширин|высот|длин|марка|площад|этаж|всего)",
            prev,
        ),
        flag(
            r"\b(бюджет|рассчиты|предлага|предлож|соглас|потолок|куплю|заберу|отда|возьму|готов|макс|край|скид|торг|дешев|дорого)",
            conversation,
        ),
        flag(
            r"\b(подума|спасибо|понял|если|хорошо|извин|жаль|ясно|соглас|давай|удач|больше|готов|могу)",
            follow,
        ),
    ]


def offer_flags(text, before_text, after_text):
    return [
        flag(
            r"\b(комисс|предоплат|залог|первый взнос|аванс|ку |коммун|депозит|рассроч|обмен|доплат|скид|скин|сбро|доставк|первонач|дешев)",
            before_text[-24:] + " " + after_text[:17],
        ),
        flag(
            r"\b(сколько|цена|стоит|стоимость|почем|обойдется|посчита|рассчита|скок|оцен|во сколько)",
            text,
        ),
        flag(
            r"\b(нашел|нашла|нашли|купил|продал|покупал|предлагают|брали|брал|договорил|делают|нашёл|обошл|стоила|стоил|предложили|раньше|было|уже за)",
            text,
        ),
        flag(
            r"\b(налич|сегодня|подъед|прие|сразу|сейчас|завтра|вечером|прямо|налом|самовывоз|заб[ие]р|посмотр)",
            text,
        ),
        flag(
            r"\b(даю|могу|готов|дам|устро|отда|заб[ие]р|забра|договор|куплю|прода|уступ|пойд|реаль|предлож|рассмотр|возможно|хочу|смож|можн|если)",
            before_text[-25:] + " " + after_text[:23],
        ),
        flag(
            r"\b(ошиб|ой|точнее|вернее|неправ|хотел|поправ|макс|край|последн|больше|итог|окончат)",
            text,
        ),
    ]


def unit_flags(before_text, after_text):
    return [
        flag(
            r"\b(бюджет|рассчиты|предлож|хотел|сумм|цена|стоим|макс|до|за|по|готов|запла|дорого|отда|заб[ие]р)\w*.{0,14}$",
            before_text,
        ),
        flag(r"\b(от|с)\s*$", before_text),
        flag(r"^\W*до\b", after_text),
        flag(r"^\W*за\b", after_text),
        flag(
            r"\b(лет|чел|метр|кв|размер|ию|ноябр|декабр|мая|март|феврал|апрел|август|сентябр|октябр|январ|этаж|год|у нас|время|дней|месяц|час|гост|раза|мест|штук|дет|семь|нас|ноч|суток|даты|взросл)",
            before_text[-18:] + " " + after_text[:14],
        ),
        flag(r"^\s*(руб|р[ .]|тыс|т[ .]|к\b|₽|млн|мил)", after_text),
        flag(r"^\s*(м\b|м²|км|мм|см|кг|шт|вт|ч\b|л\b|г\b|года|мин|т\.к)", after_text),
        flag(r"\d\s*[-\u2013/:.]\s*$", before_text),
        flag(r"^\s*[-\u2013/:.]\s*\d", after_text),
        flag(r"\b(до|за)\s*$", before_text) and flag(r"\?", after_text),
    ]


def spelling_flags(value_text, after_text, nm):
    return [
        flag(r"^(руб|мил|тыс|тыщ|лям|сот)", value_text),
        flag(r"\b(рублей|тысяч|млн|миллион|миллиона|₽)$", value_text),
        flag(r"\d[\s.]+\d{3}", value_text),
        flag(r"\d[.,]\d{1,2}\b", value_text),
        flag(r"[.,]$", value_text),
        value_text.endswith(".") and not after_text.strip(),
        value_text.endswith(".") and flag(r"^[ ]*[а-я]", after_text),
        flag(r"\d\s*м$", value_text),
        flag(r"\d\s*т$", value_text),
        flag(r"\d\s*к$", value_text),
        n_digits_ambiguous(nm),
        bool(nm and nm.rstrip("0") in ("1", "2", "3", "4", "5", "6", "7", "8", "9")),
    ]


def relational(chat, extended):
    all_spans = list(candidates(chat, extended=extended, both=True))
    msgs = [(s, mask(t).lower().replace("ё", "е")) for s, t in chat.messages]
    primary = [(sp, sp.value(chat), msgs[sp.turn][0]) for sp, old in all_spans if old]
    amounts = [(sp, val, side, number(val)) for sp, val, side in primary]
    for sp, old in all_spans:
        j, a, b = sp
        side, text = msgs[j]
        if side:
            continue
        value_text, before_text, after_text = text[a:b], text[:a], text[b:]
        nm = number(value_text)

        feats = []
        for who in [False, True]:
            for earlier in [True, False]:
                group = []
                for pos, val, seller, digits in amounts:
                    if seller != who or (pos < sp) != earlier:
                        continue
                    if pos.turn == j and pos.end > a and pos.start < b:
                        continue
                    ratio = similar(nm, digits)
                    if ratio:
                        group.append((pos, val, digits, ratio))
                feats.extend(compare_group(group, earlier, j, nm, value_text))
        feats.extend(reply_flags(msgs, j))
        feats.extend(offer_flags(text, before_text, after_text))
        feats.extend(unit_flags(before_text, after_text))
        feats.extend(spelling_flags(value_text, after_text, nm))
        yield feats


def n_digits_ambiguous(nm):
    return len(nm) <= 2 and nm.isascii() and bool(nm) and int(nm) <= 31
