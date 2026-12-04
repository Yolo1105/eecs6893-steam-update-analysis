"""Download the proposal's fixed review dataset and game metadata."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

REVIEWS = "najzeko/steam-reviews-2021"
METADATA = "FronkonGames/steam-games-dataset"


def kaggle(*args, capture=False):
    return subprocess.run(["kaggle", "datasets", *args], check=True, text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def byte_count(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def download_reviews(raw):
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / REVIEWS.split("/")[1]
    target.mkdir(exist_ok=True)
    kaggle("download", REVIEWS, "-p", str(target), "--unzip")
    csv_files = sorted(target.rglob("*.csv"))
    if not csv_files and not any(target.rglob("*.parquet")):
        raise ValueError(f"No CSV or Parquet extracted to {target}")
    if csv_files and not any(target.rglob("*.parquet")):
        with csv_files[0].open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        text_fields = {"review", "reviewtext", "text", "content"}
        normalized_header = {"".join(c for c in name.lower() if c.isalnum()) for name in header}
        if not normalized_header.intersection(text_fields):
            raise ValueError(f"{REVIEWS} CSV has no review text field")
    manifest = {"dataset": REVIEWS, "input": str(target), "raw_disk_bytes": byte_count(target)}
    (raw / "source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def download_metadata(target):
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.dataset_info(METADATA)
    files = api.list_repo_files(METADATA, repo_type="dataset", revision=info.sha)
    revision = info.sha if any(name.endswith((".parquet", ".csv")) for name in files) else "refs/convert/parquet"
    snapshot_download(repo_id=METADATA, repo_type="dataset", revision=revision, local_dir=target,
                      allow_patterns=["*.parquet", "*.csv", "README.md"])
    if not any(p.is_file() for pattern in ("*.parquet", "*.csv") for p in target.rglob(pattern)):
        raise RuntimeError(f"No metadata table downloaded to {target}")
    print(f"Metadata directory: {target} ({byte_count(target):,} bytes on disk)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("reviews", "meta"))
    args = parser.parse_args()
    if args.part == "reviews":
        download_reviews(Path("data/raw"))
    else:
        download_metadata(Path("data/meta"))


if __name__ == "__main__":
    main()
