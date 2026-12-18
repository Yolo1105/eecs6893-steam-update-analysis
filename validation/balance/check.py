"""Rescore the archived balance predictions after excluding the phrase 'co op'."""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from reproduce_results import scores, table

# Freeze the eight terms from weak_label.py with the archived predictions.
TERMS = set("balance nerf buff overpowered op unfair matchmaking rank".split())


def changed_rows(rows, source):
    import pyarrow.parquet as pq

    sample = pq.read_table(source, columns=["appid", "review_id", "review", "t_balance"],
                           filters=[("review_id", "in", [r["review_id"] for r in rows])])
    by_key = {(str(r["appid"]), r["review_id"]): r for r in sample.to_pylist()}
    keys = [(r["appid"], r["review_id"]) for r in rows]
    if len(sample) != len(rows) or set(by_key) != set(keys):
        raise ValueError("Expected one source review per archived test key")
    changed = []
    for i, (key, row) in enumerate(zip(keys, rows), 1):
        record = by_key[key]
        text = re.sub("[^a-z0-9]+", " ", record["review"].lower())
        original = int(bool(TERMS.intersection(text.split())))
        if not original == record["t_balance"] == int(row["t_balance"]):
            raise ValueError(f"Original rule mismatch on test row {i}")
        cleaned = re.sub(r"\bco op\b", " ", text)
        if original and not TERMS.intersection(cleaned.split()):
            changed.append(i)
    return changed


def evaluate(rows, removed):
    positives = {i for i, row in enumerate(rows, 1) if row["t_balance"] == "1"}
    if removed != sorted(set(removed)) or not set(removed) <= positives:
        raise ValueError("Only unique, ordered positive rows can lose a label")
    revised = positives.difference(removed)
    for i, row in enumerate(rows, 1):
        row["revised"] = int(i in revised)
    result = dict(test_reviews=len(rows), original_positives=len(positives),
                  revised_positives=len(revised), removed_rows=removed)
    for model in ("tfidf", "distilbert"):
        result[model] = {}
        for name, field in (("original", "t_balance"), ("revised", "revised")):
            model_score = scores(rows, field, model + "_balance")
            result[model][name] = {k: model_score[k] for k in ("tp", "fp", "fn", "tn", "f1")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Rebuild from the weak-label Parquet directory")
    args = parser.parse_args()
    test = list(table("test_predictions.csv.gz"))
    if args.source:
        print(json.dumps(evaluate(test, changed_rows(test, args.source)), indent=2))
    else:
        saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        if evaluate(test, saved["removed_rows"]) != saved:
            sys.exit("The saved scores differ from the fixed-prediction check.")
        for model in ("tfidf", "distilbert"):
            print(f"{model} balance F1 {saved[model]['original']['f1']:.3f} -> {saved[model]['revised']['f1']:.3f}")
        print(f"Reproduced both scores using {len(saved['removed_rows'])} saved label removals.")
