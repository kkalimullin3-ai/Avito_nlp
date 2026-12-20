import re
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from price.characters import windows
from price.conversation_features import Data, log, number
from price.prices import AMOUNT, candidates, mask
from price.relations import relational, similar
from price.sequence import Encoder, fit_epoch, predict

CUES = tuple(
    map(
        re.compile,
        (
            r"\?",
            r"!",
            r"\b(да|ага|хорошо|ладно|ок|хорош|соглас\w*|давайте|конечно|устраива\w*|договорились|устроит)\b",
            r"\b(нет|не|ниже|никак|отказ|увы|вряд|исключено|извин|отказыва|никто|нельзя|неа)\b",
            r"\b(торг|торгу|торга|скид|скин|уступ|сбро|сниж|дешев|подвин|минус|доплат)",
            r"\b(могу|можем|даю|дам|готов|предл[оа]ж|предлаг|предлага|рассмотр|рассматр|давай|соглас)",
            r"\b(заб[ие]р|возьм|покуп|купл|приобр|сним|снять|аренд|плачу|запла|оплач|выкуп)",
            r"\b(отда|отде|прода|продам|продаж|уступ|выстав|сда[мт]|сдает)",
            r"\b(бюджет|рассчиты|располага|налич|на руках|денег|улож|потолок|хватает|столько есть|запас|могу позволить)",
            r"\b(хочу|хотел|планир|искал|ищу|интересу|примерно|около|в районе|ориентир|в пределах|желал|ожидал|думал)",
            r"\b(макс|миним|выше|ниже|больше|меньше|крайн|последн|окончат|край\b|предел|дороже)",
            r"\b(сколько|почем|какая|какую|как[ои]е|предложите|ваша|вашу|назовите|за сколько|скок)",
            r"\b(цена|цену|цене|цены|стоим|стоит|стоил|сумм|прайс|оплат|ценник|ценам|расчет|обойдется)",
            r"\b(дорог|много|жирно|накладно|дороговато|перебор|не потян|не тян|дороже)",
            r"\b(мало|смешно|смешн|дешево|дешевле|копейк|за таки|такие деньги|ниже|никуда|даром|бесплатно)",
            r"\b(сегодня|завтра|сразу|заед|приед|подъед|приезж|сейчас|оформ|сделк|налом|наличк|самовывоз)",
            r"\b(если|вдруг|решит|решил|согласит|надума|передума|подума|готовы ли|можно|реально|возможно)",
            r"\b(спасиб|понял|понятно|ясно|удачи|обращай|всего добр|жаль|благодар|до свидания)",
            r"\b(нашел|нашли|нашла|купил|продал|брали|брал|взял|продали|выкупили|предложили|раньше|видел|другие|других|уже|было|была|был|смотрел)",
            r"\b(но|или|тогда|ладно|давай|итог|хотя бы|даже|так и|по рукам|устроит|решили|согласен)",
            r"\b(точнее|вернее|ошиб|поправ|неправ|ой|опечат|вместо|перепут)|\*",
            r"\b(залог|депозит|комис|квитан|ку\b|коммун|жкх|счетчик|свет|первый взнос|первонач|достав|аванс|предопл|ипотек|доплат|оплатил|отправил)",
            r"\b(ремонт|работ|материал|замен|услуг|сделат|оцен|посчита|рассчита|деталь|запчаст|чистк|вариант|подбор|ремонт)",
            r"\b(врем|час|утр|вечер|числ|дата|дн|день|сут|завтра|сегодня|минут|ноч|приед|вечер|месяц|срок|лет|год|январ|феврал|апрел|июн|июл|август|сентябр|октябр|ноябр|декабр)",
            r"\b(метр|кв|комнат|спаль|этаж|кг|тонн|скольк[ои] человек|чел|взросл|ребен|гост|дет[иес]|семь|размер|площад|ширин|высот|модель|объем|шт|штук|штук|колич|сотк|километр|пробег)",
            r"\b(по|за|до)\s*\d",
            r"\b(на|с|от|в)\s*\d",
            r"\d\s*([ткkр]\b|млн|мил|руб|тыс|тыщ|тр\b|₽)",
            r"\d\s*[-:/\u2013]\s*\d",
            r"\d\s*(ч\b|км|шт|м\b|кг|год|г\b|лет|час|мес|мин|л\b|метр|кв|дн|сот|числ|чел|%)",
            r"\d+\s*(за|в|на)\b",
            r"\b(до|за|по|бюджет)\W*$",
            r"\b(с|от|в|на|нас|сейчас)\W*$",
            r"^\W*(отда|отде|купл|заб[ие]|возьм|устро|дорого|готов|соглас|уступ|предло|реал|можно|пойдет)",
            r"^\W*(час|км|мин|дн|челов|руб|взросл|комн|гост|штук|в месяц|в сутки|за |года|ноч)",
            r"\b(дайте|скиньте|скидка|скинете|сбросите|уступите|подвинетесь|снизите|сделаете скидку|торг уместен)",
            r"\b(за|до|хочу|хотел|хотели|хотела|готов|предлагаю|могу|даю|есть|сделаю|возьму|отдам|заберу)\b.{0,12}\d",
            r"\b(предложите|сколько дадите|ваша цена|сколько готовы|сколько хотите|какой бюджет|сумму|рассчитываете|в какую цену|за какую|назовите|предлагайте|ваше предложение)",
            r"\b(если|за|по)\b.{0,10}\d.{0,15}(отда|заб[ие]|могу|прода|возьм|реал|договор|готов|устро|уступ|купл|соглас|смож)",
            r"\b(за|цена)\b.{0,18}(все|всего|один|штук|сутки|день|метр|час|месяц|смену|работу|поездку)",
        ),
    )
)

STEPS = 5
N_EXTRA = 10
N_REL = 10
D = len(CUES) + N_EXTRA + N_REL
SIZE = 2 * STEPS * D


@lru_cache(maxsize=16000)
def describe(text):
    nums = tuple(number(m[0]) for m in AMOUNT.finditer(text))
    return [int(bool(p.search(text))) for p in CUES], nums


def event(text, side, direction, slot, anchor):
    if not text:
        return [0.0] * D
    cues, nums = describe(text)
    near = 0
    for number_text in nums:
        ratio = similar(anchor, number_text)
        if ratio is not None and (not near or abs(1 - ratio) < abs(1 - near)):
            near = ratio
    return [
        1.0,
        side,
        direction,
        slot == STEPS - 1,
        slot == STEPS - 2,
        log(len(text)),
        len(text) < 12,
        bool(nums),
        log(len(nums)),
        len(nums) > 1,
        anchor in nums,
        near == 1,
        0.75 < near < 1,
        1 < near < 1.34,
        0.4 < near < 1.9,
        0 < near < 0.4,
        near > 1.9,
        any(len(x) == len(anchor) for x in nums),
        any(len(x) > len(anchor) for x in nums),
        any(len(x) < len(anchor) for x in nums),
        *cues,
    ]


def tracks(chat):
    blocks = []
    offsets = []
    for side, raw in chat.messages:
        text = mask(raw).lower().replace("ё", "е")
        if not blocks or blocks[-1][0] != side:
            blocks.append([side, ""])
        prefix = blocks[-1][1]
        offsets.append((len(blocks) - 1, len(prefix)))
        blocks[-1][1] = prefix + text + " "
    for sp, _ in candidates(chat):
        j, a, b = sp
        pivot, offset = offsets[j]
        text = blocks[pivot][1]
        anchor = number(sp.value(chat))
        before, after = text[: offset + a].strip(), text[offset + b :].strip()
        paths = []
        for direction in [-1, 1]:
            path = []
            for slot in range(STEPS - 1):
                k = pivot + direction * (STEPS - 1 - slot)
                if 0 <= k < len(blocks):
                    side, s = blocks[k]
                    path.append(event(s, side, direction, slot, anchor))
                else:
                    path.append([0.0] * D)
            path.append(
                event(before if direction < 0 else after, False, direction, STEPS - 1, anchor)
            )
            paths.append(path)
        yield np.asarray(paths, dtype=np.float32)


def augment(data):
    extra = np.empty((len(data.d), 2, STEPS, D), dtype=np.float32)
    for i, chat in enumerate(data.rows):
        if not data.keys[i]:
            continue
        tracks_i = list(tracks(chat))
        assert len(tracks_i) == data.sizes[i]
        extra[data.bounds[i] : data.bounds[i + 1]] = tracks_i
    describe.cache_clear()
    data.d = torch.cat([data.d, torch.from_numpy(extra).flatten(1)], dim=1)


class Context(Encoder):
    def __init__(self, size):
        super().__init__(size - SIZE, "hybrid")

        self.local = self.out
        self.out = nn.Identity()
        with torch.random.fork_rng(devices=[]):
            self.scan = nn.GRU(D, 20, batch_first=True)
            self.delta = nn.Sequential(nn.Linear(32 + 40, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x, d, group, n):
        h = super().forward(x, d[:, :-SIZE], group, n)
        track = d[:, -SIZE:].reshape(-1, STEPS, D)
        _, last = self.scan(track)
        combined = torch.cat([h, last[0].reshape(len(d), 40)], dim=1)
        return (self.local(h) + self.delta(combined)).squeeze(-1)


def fit(data, indices, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Context(data.d.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.025)
    for epoch in range(1, 8):
        if epoch == 6:
            opt.param_groups[0]["lr"] = 0.002
        fit_epoch(model, data, indices, opt, rng)
    return model


def score(train, queries):
    rows = train + queries
    data = Data(rows)
    relations = []
    for row in rows:
        relations.extend(relational(row, True))
    numbers = torch.tensor(relations, dtype=torch.float32)
    chars = torch.tensor(list(windows(rows, True)), dtype=torch.float32)
    data.d = torch.cat([data.d, numbers, chars.flatten(1)], dim=1)
    augment(data)

    indices = []
    for i, chat in enumerate(train):
        choices = data.keys[i]
        if choices and (chat.target == "NONE" or chat.target in choices):
            indices.append(i)
    model = fit(data, np.array(indices), 842)
    return predict(model, data, np.arange(len(train), len(rows)))
