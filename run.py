import argparse
import json
from pathlib import Path

import torch
from price import conversation, intent, rubert
from price.data import VERTICALS, load_data, rows, save_predictions
from price.prices import candidates

THRESHOLDS = {"Goods": 0.2, "Transport": -0.2, "Realty": -0.6, "Services": -1.6}


def choose(category, estimates):
    scores = {}
    for model in estimates:
        for price, score in model.items():
            if price not in scores:
                scores[price] = []
            scores[price].append(score)

    answer = "NONE"
    best = THRESHOLDS[category]
    for price, values in scores.items():
        average = sum(values) / len(values)
        if average > best or (answer == "NONE" and average == best):
            best = average
            answer = price
    return answer


def predict(train, chats, base, weights, device):
    torch.set_num_threads(1)
    print("1/3 Ход торга", flush=True)
    history = conversation.score(train, chats)
    print("2/3 Формулировка покупателя", flush=True)
    phrase = intent.score(train, chats)
    print("3/3 Локальный RuBERT", flush=True)
    torch.set_num_threads(4)
    context = rubert.score(chats, base, weights, device)

    result = {}
    for chat in chats:
        key = chat.chat_id
        result[key] = choose(chat.vertical, [history[key], phrase[key], context[key]])
    return result


def evaluate(chats, gold, predictions):
    report = {}
    total = 0
    for category in VERTICALS:
        correct = extra = missed = wrong = 0
        for chat in chats:
            if chat.vertical != category:
                continue
            answer = predictions[chat.chat_id]
            target = gold[chat.chat_id]
            if answer == target:
                if target != "NONE":
                    correct += 1
            elif target == "NONE":
                extra += 1
            elif answer == "NONE":
                missed += 1
            else:
                wrong += 1
        predicted = correct + extra + wrong
        expected = correct + missed + wrong
        f1 = 2 * correct / max(1, predicted + expected)
        report[category] = dict(
            P=predicted, T=expected, C=correct, F1=f1, extra=extra, missed=missed, wrong=wrong
        )
        total += f1
    report["macro_f1"] = total / len(VERTICALS)
    return report


def last_price(chats):
    results = {}
    for chat in chats:
        results[chat.chat_id] = "NONE"
        for span, old in candidates(chat, extended=False):
            results[chat.chat_id] = span.value(chat)
    return results


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data.zip"))
    parser.add_argument("--base", type=Path, default=Path("models/convo"))
    parser.add_argument("--weights", type=Path, default=Path("rubert.pt"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--input", type=Path)
    mode.add_argument("--baseline", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    return parser.parse_args()


def main():
    args = arguments()
    if args.input and args.output.exists():
        print("Файл уже есть. Укажи другое имя через --output.")
        return
    train, chats, gold = load_data(args.archive)
    if args.baseline:
        result = evaluate(chats, gold, last_price(chats))
        print(json.dumps(result, indent=2))
        return
    if args.input:
        with args.input.open(encoding="utf-8-sig", newline="") as file:
            chats, conflicts = rows(file)
        assert not conflicts

    if not args.weights.exists():
        from train_bert import train_model

        torch.set_num_threads(4)
        state = train_model(train, args.base, args.device)
        torch.save(state, args.weights)
        del state
    predictions = predict(train, chats, args.base, args.weights, args.device)
    if args.input:
        save_predictions(args.output, predictions)
        print("Записано строк", len(predictions))
    else:
        metrics = evaluate(chats, gold, predictions)
        for category in VERTICALS:
            print(category, round(metrics[category]["F1"], 6))
        print("Macro-F1", round(metrics["macro_f1"], 6))
        Path("metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
