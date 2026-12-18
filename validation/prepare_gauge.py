"""Optional online retrieval. Run only with the pinned publisher files in a private folder."""
import argparse
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

from verify import HERE, check, rows


def recover(text, fact):
    """Accept only the publisher's exact UTF-8 bytes, including Steam's two redactions."""
    raw = text.encode()
    redactions = {"118195822": (496, 6), "138641143": (18, 4)}
    rid = fact["review_id"]
    if hashlib.sha256(raw).hexdigest() != fact["text_sha256"] and rid in redactions:
        start, n = redactions[rid]
        raw = raw[:start] + ("♥" * n).encode() + raw[start + n:]
    check(f"Review {rid} SHA-256", hashlib.sha256(raw).hexdigest(), fact["text_sha256"])
    return raw.decode()


def prepare(folder):
    if (folder / "full").exists() or (folder / "gold-text.jsonl").exists():
        raise ValueError("Use a new folder containing only the three original publisher files")
    source = folder / "fetch_text.py"
    expected = {
        "fetch_text.py": "e68be00ab7d351918148a39175340c252c9a3d0691895e7d77ed095088e3a3ef",
        "gold.jsonl": "d3d93d3fe47682e6fb25848a099feb9e25d624a2bff71320e6650c06317b6d60",
        "reviews.jsonl": "f9045b952df46ebb224ca8c1b166be0835631afd1f6889e9d18b99ea9f578969",
    }
    for name, digest in expected.items():
        check(f"{name} SHA-256", hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest)
    spec = importlib.util.spec_from_file_location("fetch_text", source)
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    publisher.PATIENCE = 0
    gold = publisher.rows(folder / "gold.jsonl")
    facts = publisher.rows(folder / "reviews.jsonl")
    wanted = {r["review_id"] for r in gold}
    by_id = {r["review_id"]: r for r in facts if r["review_id"] in wanted}
    games = defaultdict(dict)
    for rid, fact in by_id.items():
        games[fact["app_id"]][rid] = fact["created"]
    texts = {}
    for app, times in sorted(games.items()):
        try:
            batch = publisher.fetch(app, times)
        except SystemExit:
            raise ValueError(f"Steam request failed for game {app}. Use the offline verifier.") from None
        for rid, text in batch.items():
            texts[rid] = recover(text, by_id[rid])
    joined, missing = publisher.joined(gold, facts, texts)
    if len(joined) != len(gold):
        raise ValueError(f"Reviews changed or unavailable ({missing}). Use the offline verifier.")
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in joined).encode()
    pilot = json.loads((HERE / "counts.json").read_text(encoding="utf-8"))
    check("Recovered claims", hashlib.sha256(data).hexdigest(), pilot["recovered_file_sha256"])
    (folder / "full").mkdir()
    for r in rows("reviews.csv") + rows("complaints.csv"):
        if r.get("price") == "":  # No complete text in the published five-topic pilot.
            continue
        rid = r["review_id"]
        (folder / "full" / f"{rid}.txt").write_bytes(texts[rid].encode())
    (folder / "gold-text.jsonl").write_bytes(data)
    print("Matched all 200 statements. Keep the recovered review text private.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    try:
        prepare(parser.parse_args().folder)
    except (OSError, ValueError) as error:
        raise SystemExit(f"FAILED: {error}") from error
