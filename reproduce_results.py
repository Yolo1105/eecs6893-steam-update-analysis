"""Recompute the report's main results offline from the accompanying frozen tables."""
import csv
import gzip
import hashlib
import io
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median, quantiles

OUTPUTS = Path(__file__).resolve().parent / "outputs"
TOPICS = ("performance", "bugs", "balance", "content", "price")
PRICE_METHODS = ("keyword_rule", "tfidf", "distilbert")

# Pin the archived gzip bytes and the plain-text files with LF line endings.
DIGESTS = {
    "event_impact.csv": "e397fa417f7fd4fd6a103f70bcd5e6340816c2d2ff1a5f15bb741eb236a47ef5",
    "false_alert_rate.csv": "c0409e3f5353d51080433575befb81bf62d28de31f83187f39b3dbfe014487ab",
    "report_sensitivity.json": "4d466bdb0eca615f69e7a5c5c95843742eb389f7601776061ee5e55c964defd7",
    "model_comparison.json": "b8277788646c49435329df520958049a7a8b29ec9453dd70648df5375cb2dc19",
    "test_predictions.csv.gz": "9ca33410b7d26aec222e4ebf8e2dee841c3669ee867f42db2b6ed3cabc4c86d7",
    "external_price.json": "785b7c34d3edcd95308b4d0b8024aaa5259f3b53669bd18b2a31269ab1fc11d7",
    "external_price_decisions.csv": "36fc5f0a74baa41d8bbd03b2a9a6427bc50f515a4d9a72a52686972e76fe2373",
    "external_price_reference.csv": "d66e3b36c714d6874f47ae8fba83eeafc65642beb4cccbc2434b25ac76e3e1ff",
    "scale_replay.csv": "8afd627b0c2e47ddc46242a66412da64e55238860239b886e6d37c50d876eb9f",
}


def frozen_text(name):
    data = (OUTPUTS / name).read_bytes()
    compressed = name.endswith(".gz")
    if not compressed:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"outputs/{name} differs from the published input (SHA-256 mismatch)")
    return (gzip.decompress(data) if compressed else data).decode("utf-8")


def table(name):
    return csv.DictReader(io.StringIO(frozen_text(name), newline=""))


def check(label, actual, expected):
    if isinstance(expected, float):
        matches = math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8)
    else:
        matches = actual == expected
    if not matches:
        raise ValueError(f"{label}: computed {actual!r}, expected {expected!r}")


def announcement_alerts():
    reference = json.loads(frozen_text("report_sensitivity.json"))["announcement_alerts"]["all_games"]
    events = defaultdict(dict)
    for row in table("event_impact.csv"):
        game, day = int(row["appid"]), row["event_date"]
        eligible = min(int(row["before_reviews"]), int(row["after_reviews"])) >= 30
        alert = eligible and any(
            row[f"p_{topic}"] and float(row[f"p_{topic}"]) < 0.05
            and abs(float(row[f"delta_{topic}_pp"])) >= 5
            for topic in ("overall", *TOPICS)
        )
        if day in events[game] or alert != (row["flagged"] == "True"):
            raise ValueError(f"Duplicate or inconsistent announcement for game {game} on {day}")
        events[game][day] = alert
    controls = {int(row["appid"]): (int(row["flagged_days"]), int(row["sampled_days"]))
                for row in table("false_alert_rate.csv")}
    check("Games in event and placebo tables", set(events), set(controls))
    event_count = sum(len(days) for days in events.values())
    event_flags = sum(sum(days.values()) for days in events.values())
    placebo_flags, placebo_count = map(sum, zip(*controls.values()))
    equal_game_gap = 100 * fmean(sum(days.values()) / len(days) - controls[g][0] / controls[g][1]
                                 for g, days in events.items())
    results = dict(games=len(events), event_days=event_count, event_alerts=event_flags,
                   placebo_days=placebo_count, placebo_alerts=placebo_flags,
                   pooled_event_pct=100 * event_flags / event_count,
                   pooled_placebo_pct=100 * placebo_flags / placebo_count, equal_game_gap_pp=equal_game_gap)
    for field, value in results.items():
        check(field, value, reference[field])
    print(f"Announcements flagged {event_flags}/{event_count} ({results['pooled_event_pct']:.2f}%). "
          f"Placebos flagged {placebo_flags}/{placebo_count} ({results['pooled_placebo_pct']:.2f}%).")
    print(f"Equal-game event minus placebo gap {equal_game_gap:+.2f} percentage points ({len(events)} games).")


def scores(rows, target, prediction):
    counts = Counter((int(row[target]), int(row[prediction])) for row in rows)
    tp, fp, fn, tn = (counts[pair] for pair in ((1, 1), (0, 1), (1, 0), (0, 0)))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / (tp + fn) if tp + fn else 0.0,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)


def weak_labels(model):
    rows = list(table("test_predictions.csv.gz"))
    games = {int(row["appid"]) for row in rows}
    split = model["split"]
    check("Held-out review count", len(rows), split["test"]["rows"])
    check("Held-out game count", len(games), split["test"]["games_represented"])
    check("Held-out game membership", games <= set(split["held_out_games"]), True)
    print(f"Five-topic macro-F1 against keyword labels ({len(rows)} reviews, {len(games)} held-out games)")
    for method in ("tfidf", "distilbert"):
        f1s = []
        for topic in TOPICS:
            f1 = scores(rows, f"t_{topic}", f"{method}_{topic}")["f1"]
            check(f"{method} {topic} F1", f1, model[method]["metrics"][topic]["f1"])
            f1s.append(f1)
        average = fmean(f1s)
        check(f"{method} macro-F1", average, model[method]["metrics"]["macro"]["f1"])
        print(f"  {method} {average:.3f}")


def price_interval(groups):
    # One contribution per game. Repeating a game repeats all its reviews for both methods.
    by_game = []
    for game in sorted(groups):
        pair = []
        for method in ("keyword_rule", "tfidf"):
            s = scores(groups[game], "label_price", method)
            pair.extend((2 * s["tp"], 2 * s["tp"] + s["fp"] + s["fn"]))
        by_game.append(pair)
    rng = random.Random(42)
    differences = []
    for _ in range(10_000):
        sample = rng.choices(by_game, k=len(by_game))
        rule_tp2, rule_total, tfidf_tp2, tfidf_total = map(sum, zip(*sample))
        rule_f1 = rule_tp2 / rule_total if rule_total else 0.0
        tfidf_f1 = tfidf_tp2 / tfidf_total if tfidf_total else 0.0
        differences.append(rule_f1 - tfidf_f1)
    cutoffs = quantiles(differences, n=40, method="inclusive")
    return cutoffs[0], cutoffs[-1]


def human_price(model):
    archive = json.loads(frozen_text("external_price.json"))
    selection = archive["selection"]
    positions = set(range(1, selection["published_rows"] + 1))
    combined = {}
    for name in ("external_price_reference.csv", "external_price_decisions.csv"):
        rows = list(table(name))
        indexed = {int(r["srec_test_row"]): r for r in rows}
        if len(indexed) != len(rows) or set(indexed) != positions:
            raise ValueError(f"outputs/{name} must contain each published SRec row exactly once")
        for position, row in indexed.items():
            combined.setdefault(position, {}).update(row)
    all_rows = list(combined.values())
    all_games = {int(r["appid"]) for r in all_rows}
    shared = all_games.intersection(model["split"]["train_games"])
    check("Training games shared with SRec", shared, set(selection["training_games_also_evaluated"]))
    unseen = [r for r in all_rows if int(r["appid"]) not in shared]
    groups = defaultdict(list)
    for row in unseen:
        groups[int(row["appid"])].append(row)
    check("SRec reviews from training games", len(all_rows) - len(unseen), selection["evaluated_rows_from_training_games"])
    unseen_counts = {"keyword_rule": (25, 10, 17), "tfidf": (33, 37, 9), "distilbert": (18, 13, 24)}
    for label, sample in (("All SRec reviews", all_rows), ("Outside training games", unseen)):
        positives = sum(int(r["label_price"]) for r in sample)
        games = len({r["appid"] for r in sample})
        expected = ((selection["evaluated_rows"], selection["evaluated_games"], selection["evaluated_price_positives"])
                    if sample is all_rows else (170, 153, 42))
        check(f"{label} reviews, games and positives", (len(sample), games, positives), expected)
        print(f"{label} ({len(sample)} reviews, {games} games, {positives} human Price mentions)")
        print("  method        flagged   TP   FP   FN   TN   precision  recall     F1")
        for method in PRICE_METHODS:
            s = scores(sample, "label_price", method)
            if sample is all_rows:
                for field, value in s.items():
                    check(f"SRec {method} {field}", value, archive["scores"][method][field])
            else:
                check(f"Outside-training {method} TP/FP/FN", (s["tp"], s["fp"], s["fn"]), unseen_counts[method])
            print(f"  {method:12}  {s['tp'] + s['fp']:6} {s['tp']:4} {s['fp']:4} {s['fn']:4} "
                  f"{s['tn']:4}      {s['precision']:.3f}   {s['recall']:.3f}  {s['f1']:.3f}")
    gap = scores(unseen, "label_price", "keyword_rule")["f1"] - scores(unseen, "label_price", "tfidf")["f1"]
    lower, upper = price_interval(groups)
    check("Published 95% Price interval", (round(lower, 3), round(upper, 3)), (-0.057, 0.176))
    print(f"Outside-training rule minus TF-IDF F1 {gap:+.3f}, 95% paired game interval [{lower:+.3f}, {upper:+.3f}].")
    print("One annotator supplied the Price labels. The team's five-topic human panel is pending.")


def replay_medians():
    runs = defaultdict(list)
    for row in table("scale_replay.csv"):
        if row["ordered_records_match"] != "True" or row["daily_totals_match"] != "True":
            raise ValueError(f"Archived replay {row['sequence']} failed its record or daily count check")
        runs[(int(row["reviews"]), int(row["max_offsets_per_trigger"]))].append(row)
    published = {(2218, 250): 2.312, (4083, 250): 3.631, (4083, 1000): 1.643}
    check("Historical replay settings", set(runs), set(published))
    print("Historical replay, median first send to last save across three measured runs per setting")
    elapsed = {}
    for (size, limit), sample in sorted(runs.items()):
        check("Replay replicates", sorted(int(r["replicate"]) for r in sample), [1, 2, 3])
        batches = {int(r["microbatches"]) for r in sample}
        check("Batches per replay", batches, {math.ceil(size / limit)})
        seconds = median(float(r["elapsed_seconds"]) for r in sample)
        check(f"{size} reviews at cap {limit}, median seconds", round(seconds, 3), published[size, limit])
        elapsed[size, limit] = seconds
        print(f"  {size} reviews at cap {limit} took {seconds:.3f} s, {batches.pop()} batch writes.")
    reduction = 100 * (1 - elapsed[4083, 1000] / elapsed[4083, 250])
    print(f"The same 4083-review backlog took {reduction:.2f}% less time at the larger cap.")


if __name__ == "__main__":
    try:
        announcement_alerts()
        model = json.loads(frozen_text("model_comparison.json"))
        weak_labels(model)
        human_price(model)
        replay_medians()
    except (OSError, EOFError, ValueError) as error:
        sys.exit(f"FAILED: {error}")
    print("VERIFIED  Numerical results reproduced from the archived inputs.")
