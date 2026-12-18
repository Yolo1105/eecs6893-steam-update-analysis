"""Recount external labels and frozen dashboard flags offline. Python 3.11+, stdlib only."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from reproduce_results import check, frozen_text, price_interval, scores, table

SUBJECTS = {"performance": "performance", "bugs": "bugs", "difficulty": "balance", "content": "content"}
MODELS = {
    "vectorizer": "8d532bdd67392e0b2456dec3ad9e6165ba00d2cd4163cd836efd9f0f8ddc488e",
    "balance": "3298ce022e208081da641b008dd4f30d233d16a5c7e3d1f85f7bfbad587cda8f",
    "bugs": "1bee646bb5a02594238d08c1a6f08fce84b2c46ba86133f242982efb539760f4",
    "content": "9a3a52a76785a6e6f7b7fba864c7ef1ee1600bb41df1970a77798e81fb0ca05f",
    "performance": "b79328c88d379be3242e0de9554ca03301269595c9e9eadf8da15093b17e3264",
    "price": "539fb8ca998c8d8b37857a53271e6a1b5080b006502bd3ac50099b305b9a3849",
}
FILES = {
    "counts.json": "7d1089139f41fb0b84f42eb35c7393390098c51ab294a8ea6e4ebceec3a41bb9",
    "decisions.csv": "adb9403f692e624d26c05f82ac9b261e3da4f019ef8cd742883564f92615bd4b",
    "srec.csv": "6e6f0877ca9ef92b121d6b766975d007a54b585867975decf7f2a436e1d26c4a",
    "statements.csv": "0e679a1dfa05c757ac959ae661d6903b83e95576951c672b2b9b63d0c36f69e1",
    "reviews.csv": "9909a317ddede6d52bef077f4241878c47ea6b5cb1485bfca5c8106e985ba766",
    "results.json": "ed582244c59dbd827ee6870de1388fcac6a6042765e9a2df7aca041d7f00c5c9",
}


def verify_models():
    for name, expected in MODELS.items():
        path = ROOT / "models" / "baseline" / (name + ".joblib")
        check(f"{path.name} SHA-256", hashlib.sha256(path.read_bytes()).hexdigest(), expected)


def game_split():
    split = json.loads(frozen_text("model_comparison.json"))["split"]
    train = set(split["train_games"])
    archive = train | set(split["held_out_games"])
    ids = "".join(f"{g}\n" for g in sorted(archive)).encode()
    check("315 eligible game IDs", hashlib.sha256(ids).hexdigest(),
          "225ade23039c821cdbae16898239b7fc5f2b39bafee8b59aa603f498e876165a")
    return train, archive


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def complaint(row):
    return row["recommended"] == "0" or row["any_keyword"] == row["negative_word"] == "1"


def srec_report(train, archive):
    reference = table("external_price_reference.csv")
    compared = table("external_price_decisions.csv")
    reviews = rows("srec.csv")
    for i, (r, ref, other) in enumerate(zip(reviews, reference, compared, strict=True), 1):
        check("SRec source identity and label", {k: r[k] for k in ref}, ref)
        check("SRec order", (r["srec_test_row"], other["srec_test_row"]), (str(i), str(i)))
        r["keyword_rule"] = other["keyword_rule"]
        r["technical"] = int(r["bugs"] == "1" or r["performance"] == "1")
    result = {}
    for name, selection in (
        ("all", reviews),
        ("outside_training", [r for r in reviews if int(r["appid"]) not in train]),
        ("training_games", [r for r in reviews if int(r["appid"]) in train]),
        ("outside_archive", [r for r in reviews if int(r["appid"]) not in archive]),
    ):
        groups = defaultdict(list)
        for r in selection:
            # price_interval compares the keyword rule with the supplied TF-IDF decisions.
            groups[int(r["appid"])].append({**r, "tfidf": r["price"]})
        entry = {"reviews": len(selection), "games": len(groups)}
        for topic in ("price", "technical"):
            label = "label_" + topic
            summary = scores(selection, label, topic)
            gated = [r for r in selection if int(r[topic]) and complaint(r)]
            summary.update(gated_flags=len(gated), gated_mentions=sum(int(r[label]) for r in gated))
            entry[topic] = summary
        if name in ("all", "outside_training"):
            lower, upper = price_interval(groups)
            rule = scores(selection, "label_price", "keyword_rule")["f1"]
            entry["price_f1_minus_rule"] = entry["price"]["f1"] - rule
            entry["paired_game_interval_95"] = [-upper, -lower]
        result[name] = entry
    return result


def gauge_report(train):
    published = rows("decisions.csv")
    kept = [r for r in published if r["eligible"] == "1"]
    original = json.loads((HERE / "counts.json").read_text(encoding="utf-8"))
    check("SteamGauge exclusions", Counter(r["exclusion"] for r in published if r["exclusion"]),
          Counter(original["selection"]["excluded_first_reason"]))
    hits = defaultdict(list)
    target = []
    for r, flags in zip(kept, rows("statements.csv"), strict=True):
        for field in ("app_id", "review_id", "index"):
            check(f"SteamGauge {field}", flags[field], r[field])
        if int(r["app_id"]) in train:
            raise ValueError("Training title in the statement pilot")
        topic = SUBJECTS.get(r["subject"])
        if topic is None:
            continue
        target.append(r)
        for method in ("keyword", "tfidf", "distilbert", "dashboard"):
            decision = flags[topic] if method == "dashboard" else r[f"{method}_{topic}"]
            if decision == "1":
                hits[method].append(r)
    for method in ("keyword", "tfidf", "distilbert"):
        check(f"{method} matched statements", hits[method], hits["dashboard"])

    # A review can repeat one complaint. Count that topic only once for that review.
    negative = [r for r in target if r["polarity"] == "complaint"]
    pairs = {(r["review_id"], SUBJECTS[r["subject"]]) for r in negative}
    full = {r["review_id"]: r for r in rows("reviews.csv")}
    check("Reviews containing known complaints", set(full), {k for k, _ in pairs})
    detected = {(k, t) for k, t in pairs if full[k][t] == "1"}
    gated = {(k, t) for k, t in detected if complaint(full[k])}
    return {
        "published": len(published), "eligible": len(kept),
        "eligible_reviews": len({r["review_id"] for r in kept}),
        "eligible_games": len({r["app_id"] for r in kept}),
        "target_statements": len(target), "target_reviews": len({r["review_id"] for r in target}),
        "target_games": len({r["app_id"] for r in target}),
        "target_by_subject": dict(Counter(r["subject"] for r in target)),
        "same_matches_all_four": len(hits["dashboard"]),
        "matches_by_subject": dict(Counter(r["subject"] for r in hits["dashboard"])),
        "complaint_statements": len(negative),
        "matched_complaint_statements": sum(r in negative for r in hits["dashboard"]),
        "complaint_reviews": len(full), "known_review_topic_pairs": len(pairs),
        "topic_only_matches": len(detected), "gated_matches": len(gated),
        "reviews_with_gated_matches": len({k for k, _ in gated}),
    }


def report():
    train, archive = game_split()
    return {"srec": srec_report(train, archive), "steamgauge": gauge_report(train)}


if __name__ == "__main__":
    try:
        verify_models()
        for name, expected in FILES.items():
            data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
            check(f"{name} SHA-256", hashlib.sha256(data).hexdigest(), expected)
        result = report()
        check("External evaluation", result, json.loads((HERE / "results.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"FAILED: {error}")
    for name, sample in result["srec"].items():
        s = sample["price"]
        print(f"SRec {name} ({sample['reviews']} reviews, {sample['games']} games): "
              f"Price {s['tp']}/{s['tp'] + s['fn']} mentions, {s['tp'] + s['fp']} flags, F1 {s['f1']:.3f}")
        if "paired_game_interval_95" in sample:
            lo, hi = sample["paired_game_interval_95"]
            print(f"  Dashboard minus rule {sample['price_f1_minus_rule']:+.3f}, 95% [{lo:+.3f}, {hi:+.3f}]")
    g = result["steamgauge"]
    print(f"SteamGauge: {g['same_matches_all_four']}/{g['target_statements']} primary subjects. "
          f"Whole-review complaint flags: {g['gated_matches']}/{g['known_review_topic_pairs']} known pairs.")
    print("VERIFIED  Six model checksums and frozen external results. Use check.py for fresh inference.")
