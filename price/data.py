import csv
import json
from dataclasses import dataclass
from io import TextIOWrapper
from zipfile import ZipFile

NONE = "NONE"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: tuple
    target: str | None = None


def rows(file, labelled=False):
    chats = {}
    conflicts = set()
    for row in csv.DictReader(file):
        key = row["chat_id"]
        messages = []
        for message in json.loads(row["payload"]):
            messages.append((message["side"], message["text"]))
        target = None
        if labelled:
            target = row["target"]
        chat = Chat(key, row["vertical"], tuple(messages), target)
        if key in chats and chats[key] != chat:
            conflicts.add(key)
        chats[key] = chat
    for key in conflicts:
        del chats[key]
    return list(chats.values()), conflicts


def signature(chat):
    result = []
    for side, text in chat.messages:
        result.append((side, " ".join(text.casefold().split())))
    return tuple(result)


def load_data(path):
    with ZipFile(path) as archive:
        with TextIOWrapper(archive.open("train.csv"), encoding="utf-8-sig", newline="") as file:
            train, conflicts = rows(file, True)
        with TextIOWrapper(archive.open("val.csv"), encoding="utf-8-sig", newline="") as file:
            val, invalid = rows(file, True)
    assert not invalid
    held = set()
    gold = {}
    for chat in val:
        held.add(signature(chat))
        gold[chat.chat_id] = chat.target
        chat.target = None
    clean = []
    for chat in train:
        if chat.chat_id not in gold and signature(chat) not in held:
            clean.append(chat)
    print("Обучение", len(clean), "Проверка", len(val), "Конфликтов", len(conflicts))
    return clean, val, gold


def save_predictions(path, predictions):
    with open(path, "x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        for key, price in predictions.items():
            writer.writerow([key, price])
