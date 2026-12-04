"""Build a small, reproducible top-50 metadata cache for fast dashboard startup."""
import csv
from pathlib import Path


def main():
    ids = [int(x) for x in Path("outputs/top50_appids.txt").read_text().split()]
    found = {}
    with Path("data/meta/games.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            appid = row.get("AppID", "")
            if appid.isdigit() and int(appid) in ids:
                found[int(appid)] = {"appid": appid, "name": row.get("Name", ""),
                                     "tags": row.get("Tags", ""), "genres": row.get("Genres", ""),
                                     "price": row.get("Price", "")}
    if len(found) != len(ids):
        raise ValueError(f"Metadata found for {len(found)} of {len(ids)} games")
    target = Path("outputs/top50_games.csv")
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["appid", "name", "tags", "genres", "price"])
        writer.writeheader()
        writer.writerows(found[i] for i in ids)
    print(f"Wrote {target}: {len(ids)} games")


if __name__ == "__main__":
    main()
