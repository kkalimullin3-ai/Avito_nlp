import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from price.bert_input import batches, make_windows, pack, take
from price.data import load_data, signature
from price.rubert import Ranker


def held_out(train):
    groups = defaultdict(list)
    for i, chat in enumerate(train):
        groups[signature(chat)].append(i)
    blocks = list(groups.values())
    random.Random(42).shuffle(blocks)
    blocks.sort(key=len, reverse=True)

    folds = [[], [], [], [], []]
    counts = [Counter() for i in range(5)]
    for block in blocks:
        kinds = Counter()
        for i in block:
            chat = train[i]
            kinds[chat.vertical, chat.target != "NONE"] += 1
        costs = []
        for j in range(5):
            cost = 0
            for kind, size in kinds.items():
                cost += counts[j][kind] * size
            costs.append((cost, len(folds[j]), j))
        best = min(costs)[2]
        counts[best].update(kinds)
        folds[best].extend(block)
    return set(folds[0])


def loss(scores, allowed, correct):
    all_scores = torch.logsumexp(scores.masked_fill(~allowed, -10000), dim=1)
    right_scores = torch.logsumexp(scores.masked_fill(~correct, -10000), dim=1)
    return all_scores - right_scores


def training_rows(train, windows, covered):
    skip = held_out(train)
    indices = set()
    for i, window in enumerate(windows):
        chat = window.chat
        if chat not in skip and (chat in covered or train[chat].target == "NONE"):
            indices.add(i)
    return indices


def optimizer_for(model):
    encoder = list(model.bert.parameters())
    head = []
    for name, param in model.named_parameters():
        if param.requires_grad and not name.startswith("bert."):
            head.append(param)

    optimizer = torch.optim.AdamW(
        [{"params": encoder}, {"params": head}], weight_decay=0.01, eps=1e-7, foreach=False
    )
    return optimizer, encoder + head


def train_model(train, folder, device):
    windows = make_windows(train, folder)
    groups, covered, tensors = pack(train, windows)
    indices = training_rows(train, windows, covered)
    torch.manual_seed(9621)
    rng = random.Random(9621)
    model = Ranker(folder).to(device)
    optimizer, parameters = optimizer_for(model)
    steps = 3 * len(batches(groups, indices, 40))
    warmup = max(1, steps * 0.08)
    step = 0
    model.train()
    for epoch in range(3):
        for ids, length, width in batches(groups, indices, 40, rng):
            step += 1
            ratio = min(step / warmup, 0.1 + 0.9 * (steps - step) / (steps - warmup))
            optimizer.param_groups[0]["lr"] = 0.00004 * ratio
            optimizer.param_groups[1]["lr"] = 0.0007 * ratio
            batch = take(tensors, ids, length, width, device)
            optimizer.zero_grad(set_to_none=True)
            ends, ranks = model(*batch[:5])
            price_loss = loss(ranks, batch[5], batch[6])
            boundary_loss = loss(ends, batch[7], batch[8]).mean(dim=1)
            total = ((price_loss + 0.55 * boundary_loss) * batch[9]).mean()
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, foreach=False)
            optimizer.step()
            if step == 1 or step % 100 == 0:
                print("Шаг", step, "из", steps, "Ошибка", round(total.item(), 4), flush=True)
    state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            state[name] = param.detach().cpu()
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data.zip"))
    parser.add_argument("--base", type=Path, default=Path("models/convo"))
    parser.add_argument("--output", type=Path, default=Path("rubert.pt"))
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    if args.output.exists():
        print("Файл уже есть. Выбери другое имя через --output.")
        return
    torch.set_num_threads(4)
    train, _, _ = load_data(args.archive)
    state = train_model(train, args.base, args.device)
    torch.save(state, args.output)


if __name__ == "__main__":
    main()
