import csv
import hashlib
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from model_comparison import KEY, MODELS, PANEL_SIZE, TOPICS, safe_cell, score, split_rows, text_key, write_json
from sample_reviews import END, FIELDS, FIRST, extract


class ComparisonTests(unittest.TestCase):
    def test_window_is_independent_of_sample(self):
        stream, sample, pubg = io.StringIO(), io.StringIO(), io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for i, timestamp in enumerate((FIRST - 1, FIRST, END - 1, END)):
            writer.writerow([578080, i, "english", "my\nlong review", int(timestamp), 0, True])
        stream.seek(0)
        _, _, count, games = extract(stream, csv.writer(sample), csv.writer(pubg))
        self.assertEqual((count, games), (2, {"578080"}))
        pubg.seek(0)
        self.assertEqual([r["review_id"] for r in csv.DictReader(pubg)], ["1", "2"])

    def test_panel_and_test_are_blind_to_labels_and_disjoint(self):
        games = list(range(5))
        rows = [(a, str(i), f"Review {a} {i}") for a in games for i in range(400)]
        rows += [(a, "400", "review!   0 0") for a in games]
        frame = pd.DataFrame(rows, columns=KEY + ["review"]).assign(t_bugs=1)
        train, test, panel, split = split_rows(frame, games, 1500, 90)
        self.assertEqual(split["unique_texts"], 2000)
        self.assertTrue(set(train.appid).isdisjoint(set(test.appid) | set(panel.appid)))
        self.assertTrue(pd.concat([train, test, panel]).review.map(text_key).is_unique)
        self.assertEqual(panel.columns.tolist(), KEY + ["review"])
        shuffled = frame.sample(frac=1, random_state=3).assign(t_bugs=0)
        self.assertEqual(split, split_rows(shuffled, games, 1500, 90)[3])
        self.assertEqual(safe_cell("   =A1"), "'   =A1")
        self.assertEqual(safe_cell("a+b"), "a+b")

    def test_rescore_requires_exact_complete_binary_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels, pred, report = [Path(tmp) / f for f in ("labels.csv", "pred.csv", "run.json")]
            frame = pd.DataFrame({"appid": 1, "review_id": range(PANEL_SIZE)})
            bits = frame.review_id % 2
            frame.assign(**{f"{m}_{t}": bits for t in TOPICS for m in MODELS}).to_csv(pred, index=False)
            write_json(report, {"human_predictions_sha256": hashlib.sha256(pred.read_bytes()).hexdigest()})
            completed = frame.assign(**dict.fromkeys(TOPICS, bits)).iloc[::-1]
            completed.to_csv(labels, index=False)
            result = score(labels, pred, report)
            for name in MODELS:
                self.assertEqual(result[name]["macro"]["f1"], 1.0)
            for bad in (completed.iloc[:-1], completed.assign(bugs=""),
                        completed.assign(balance=2), completed.assign(review_id=1),
                        completed.assign(appid=2), completed.drop(columns="price")):
                bad.to_csv(labels, index=False)
                with self.assertRaises(ValueError):
                    score(labels, pred, report)
            pred.write_text("changed")
            with self.assertRaisesRegex(ValueError, "frozen"):
                score(labels, pred, report)


if __name__ == "__main__":
    unittest.main()
