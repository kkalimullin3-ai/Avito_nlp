import csv
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from price.data import Chat, rows, save_predictions, signature
from price.grammar import generate
from run import choose, evaluate, last_price
from train_bert import held_out


class PriceTests(unittest.TestCase):
    def test_last_price(self):
        chat = Chat("01", "Goods", ((False, "За 1200? Доставка 300?"), (True, "Хочу 1500")))
        self.assertEqual(last_price([chat]), {"01": "300"})

    def test_exact_text(self):
        text = "🙂 За 12,5К или 12 500 руб.?"
        chat = Chat("01", "Goods", ((False, text),))
        prices = generate(chat)
        for price in prices:
            self.assertEqual(text[price.start : price.end], price.text)
        values = [p.text for p in prices]
        self.assertIn("12,5К", values)
        self.assertIn("12 500 руб.", values)

    def test_buyer_and_masks(self):
        messages = ((True, "Только 5000"), (False, r"<PHONE-#456> \u1200 За 4500?"))
        options = generate(Chat("01", "Goods", messages))
        self.assertEqual([p.text for p in options], ["4500"])

    def test_range(self):
        chat = Chat("01", "Goods", ((False, "От 10 до 12 тысяч"),))
        self.assertIn("12 тысяч", [p.text for p in generate(chat)])

    def test_repeated_prices(self):
        chat = Chat("01", "Goods", ((False, "За 2300?"), (False, "Есть 2300")))
        options = generate(chat)
        self.assertEqual([p.turn for p in options if p.text == "2300"], [0, 1])

    def test_related_chats(self):
        first = Chat("01", "Goods", ((False, "Есть ТОРГ?"),))
        second = Chat("02", "Goods", ((False, "есть  торг?"),))
        self.assertEqual(signature(first), signature(second))
        group = held_out([first, second])
        self.assertEqual(0 in group, 1 in group)

    def test_conflicts(self):
        header = "chat_id,vertical,payload,target\n01,Goods,[],NONE\n"
        chats, conflicts = rows(StringIO(header + "01,Goods,[],NONE\n"), True)
        self.assertEqual([chat.chat_id for chat in chats], ["01"])
        chats, conflicts = rows(StringIO(header + "01,Goods,[],100\n"), True)
        self.assertEqual(chats, [])
        self.assertEqual(conflicts, {"01"})

    def test_hidden_target(self):
        source = "chat_id,vertical,payload,target\n01,Goods,[],5000\n"
        chats, conflicts = rows(StringIO(source))
        self.assertIsNone(chats[0].target)

    def test_absence(self):
        self.assertEqual(choose("Goods", [{}, {}, {}]), "NONE")
        self.assertEqual(choose("Goods", [{"300": 0.1}, {}, {}]), "NONE")
        self.assertEqual(choose("Goods", [{"300": 0.2}, {}, {}]), "300")

    def test_mean_of_available_scores(self):
        models = [{"12К": 1.0, "11К": 0.4}, {"12К": -1.0}, {"11К": 0.5}]
        self.assertEqual(choose("Goods", models), "11К")

    def test_price_f1(self):
        chats = [Chat(key, "Goods", ()) for key in "abcde"]
        gold = dict(zip("abcde", ["5К", "8", "NONE", "14", "NONE"]))
        pred = dict(zip("abcde", ["5К", "NONE", "7", "14 р", "NONE"]))
        result = evaluate(chats, gold, pred)
        self.assertEqual(result["Goods"]["F1"], 1 / 3)
        self.assertEqual(result["macro_f1"], 1 / 12)

    def test_csv(self):
        with TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "output.csv"
            save_predictions(path, {"001": "12,5К", "002": "NONE"})
            with path.open(encoding="utf-8", newline="") as file:
                output = list(csv.reader(file))
            self.assertEqual(
                output, [["chat_id", "target_price"], ["001", "12,5К"], ["002", "NONE"]]
            )


if __name__ == "__main__":
    unittest.main()
