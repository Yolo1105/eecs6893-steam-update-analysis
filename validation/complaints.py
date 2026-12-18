"""Compare three filters on known SteamGauge complaints and, separately, SRec mentions."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import FILES, HERE, MODELS, ROOT, SUBJECTS, check, complaint, game_split, rows, verify_models

MAPPING = {**SUBJECTS, "price": "price", "monetisation": "price"}
MISSING = "149018409"  # Only an 81-byte span survived. Keep the published sample fixed.
PRICE_SHA = "974cb29fa02c67381b8d2958545be4b9a131bcdf4ed5a10c240428084cbb497d"
FILTERS = {"model": lambda r: True, "downvote": lambda r: r["recommended"] == "0", "chart": complaint}


def rebuild(folder, price_ids):
    import joblib
    import sklearn
    from check import REVIEWS_SHA, check_split, flags, gate_inputs, gauge, read_source

    check("Dashboard scikit-learn", sklearn.__version__, "1.9.1")
    check_split()
    pilot = json.loads((HERE / "counts.json").read_text(encoding="utf-8"))
    read_source(folder / "gold.jsonl", pilot["gold_sha256"])
    models = {name: joblib.load(ROOT / "models/baseline" / f"{name}.joblib") for name in MODELS}
    # Reproduce the original four subjects and validate all 200 human annotations.
    for name, records in gauge(folder, models).items():
        if [{k: str(v) for k, v in r.items()} for r in records] != rows(name):
            raise ValueError(f"Fresh decisions differ from {name}")

    spans = read_source(folder / "gold-text.jsonl", pilot["recovered_file_sha256"])
    claims = [json.loads(line) for line in spans.splitlines()]
    facts = map(json.loads, read_source(folder / "reviews.jsonl", REVIEWS_SHA).splitlines())
    by_id = {r["review_id"]: r for r in facts if r["review_id"] in price_ids}
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, lineterminator="\n", fieldnames=[
        "app_id", "review_id", "text_sha256", "text_bytes", "recommended", "any_keyword", "negative_word", "price"])
    writer.writeheader()
    for rid in sorted(price_ids):
        fact = by_id[rid]
        row = {k: fact[k] for k in ("app_id", "review_id", "text_sha256", "text_bytes")}
        row["recommended"] = int(fact["voted_up"])
        if rid != MISSING:
            text = read_source(folder / "full" / f"{rid}.txt", fact["text_sha256"])
            raw = text.encode()
            check(f"Review {rid} bytes", len(raw), fact["text_bytes"])
            for c in claims:
                if c["review_id"] == rid:
                    check("Review app ID", fact["app_id"], c["app_id"])
                    if raw[c["start"]:c["end"]] != c["text"].encode():
                        raise ValueError(f"Statement does not belong to review {rid}")
            row.update(gate_inputs(text, fact["voted_up"]))
            row.update(flags([text], models, ("price",))[0])
        writer.writerow(row)
    return output.getvalue().encode()


def report(target, criticisms, pairs, train):
    reviews = {r["review_id"]: r for r in rows("reviews.csv") + rows("complaints.csv")}
    ids = {rid for rid, _ in pairs}
    check("Reviews with known complaints", set(reviews), ids)
    missing = {(rid, topic) for rid, topic in pairs if not reviews[rid][topic]}
    check("Unavailable pair", missing, {(MISSING, "price")})
    observed = pairs - missing
    complete = {rid for rid, _ in observed}
    strict = {(r["review_id"], MAPPING[r["subject"]]) for r in criticisms if r["subject"] != "monetisation"}
    print(f"SteamGauge: {len(target)} mapped statements in {len({r['review_id'] for r in target})} reviews "
          f"of {len({r['app_id'] for r in target})} games. {len(criticisms)} criticisms, {len(pairs)} pairs "
          f"in {len(ids)} reviews of {len({r['app_id'] for r in criticisms})} games.")
    print(f"Complete texts: {len(complete)}/{len(ids)} reviews, {len(observed)}/{len(pairs)} pairs. "
          f"Missing {MISSING} (price, recommended).")
    detected = {(rid, topic) for rid, topic in observed if reviews[rid][topic] == "1"}
    hits = {name: {(rid, topic) for rid, topic in detected if keep(reviews[rid])}
            for name, keep in FILTERS.items()}
    print("Topic         Known  Scored  Model  Downvote  Chart")
    for topic in (*SUBJECTS.values(), "price"):
        counts = [sum(t == topic for _, t in group) for group in (pairs, observed, *hits.values())]
        print(f"{topic:12} {counts[0]:6} {counts[1]:7} {counts[2]:6} {counts[3]:9} {counts[4]:6}")
    for name, found in hits.items():
        # An upvote rules out the downvote filter even without a full text.
        ruled_out = name == "downvote" and reviews[MISSING]["recommended"] == "1"
        bounds = str(len(found)) if ruled_out else f"{len(found)}–{len(found) + len(missing)}"
        leave_out = []
        for omit in complete:
            n = sum(rid != omit for rid, _ in observed)
            k = sum(rid != omit for rid, _ in found)
            leave_out.append((k / n, f"{k}/{n}"))
        print(f"{name}: {len(found)}/{len(observed)} in {len({rid for rid, _ in found})} reviews, "
              f"bounds {bounds}/{len(pairs)}, strict price {len(found & strict)}/{len(strict)}, "
              f"leave one complete review out {min(leave_out)[1]} to {max(leave_out)[1]}")

    sample = [r for r in rows("srec.csv") if int(r["appid"]) not in train]
    print(f"SRec outside training: {len(sample)} reviews, {sum(int(r['label_price']) for r in sample)} "
          "human Price mentions (including praise).")
    for name, keep in FILTERS.items():
        flagged = [r for r in sample if r["price"] == "1" and keep(r)]
        print(f"{name}: {sum(int(r['label_price']) for r in flagged)} mentions in {len(flagged)} flags")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", type=Path, help="Recheck the eight complete texts in a prepared private folder")
    parser.add_argument("--write", action="store_true", help="Rebuild complaints.csv from --gauge")
    args = parser.parse_args()
    if args.write and not args.gauge:
        parser.error("--write requires --gauge")
    verify_models()
    for name in ("counts.json", "decisions.csv", "statements.csv", "reviews.csv", "srec.csv"):
        data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        check(f"{name} SHA-256", hashlib.sha256(data).hexdigest(), FILES[name])
    train, _ = game_split()
    target = [r for r in rows("decisions.csv") if r["eligible"] == "1" and r["subject"] in MAPPING]
    criticisms = [r for r in target if r["polarity"] == "complaint"]
    pairs = {(r["review_id"], MAPPING[r["subject"]]) for r in criticisms}
    path = HERE / "complaints.csv"
    if args.gauge:
        fresh = rebuild(args.gauge, {rid for rid, topic in pairs if topic == "price"})
        check("Rebuilt complaints.csv SHA-256", hashlib.sha256(fresh).hexdigest(), PRICE_SHA)
        if args.write:
            path.write_bytes(fresh)
    data = path.read_bytes().replace(b"\r\n", b"\n")
    check("complaints.csv SHA-256", hashlib.sha256(data).hexdigest(), PRICE_SHA)
    print("VERIFIED  Eight complete reviews and fresh dashboard decisions." if args.gauge else
          "VERIFIED  Frozen human labels, dashboard decisions and model hashes.")
    report(target, criticisms, pairs, train)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as error:
        sys.exit(f"FAILED: {error}")
