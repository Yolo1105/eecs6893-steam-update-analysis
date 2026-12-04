"""Fetch Steam news for the supplied app IDs, up to 50 by default."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

URL = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"
ANNOUNCEMENT_FEEDS = ("steam_community_announcements", "steam_updates")


def fetch(appid, end_date=None):
    params = {"appid": appid, "count": 500, "format": "json",
              "feeds": ",".join(ANNOUNCEMENT_FEEDS), "maxlength": 0}
    if end_date:
        params["enddate"] = int(datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc).timestamp()) + 86400
    query = urlencode(params)
    request = Request(f"{URL}?{query}", headers={"User-Agent": "EECS6893-SteamResearch/1.0"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                return json.load(response)["appnews"]["newsitems"]
        except (URLError, TimeoutError) as exc:
            if attempt == 3 or (isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}):
                raise
            retry_after = exc.headers.get("Retry-After", "") if isinstance(exc, HTTPError) else ""
            time.sleep(min(int(retry_after), 120) if retry_after.isdigit() else 2 ** attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("appids", nargs="*", type=int)
    parser.add_argument("--appids-file", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/news"))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--end-date", help="Latest publication day to request, in UTC (YYYY-MM-DD).")
    args = parser.parse_args()
    if args.end_date:
        try:
            args.end_date = datetime.strptime(args.end_date, "%Y-%m-%d").date().isoformat()
        except ValueError:
            parser.error("--end-date must be a valid date in YYYY-MM-DD format.")
    ids = args.appids
    if args.appids_file:
        ids.extend(map(int, re.findall(r"[^,\s]+", args.appids_file.read_text(encoding="utf-8"))))
    if not ids or min(ids) <= 0 or args.limit <= 0:
        parser.error("Supply positive app IDs and a positive --limit.")

    args.output.mkdir(parents=True, exist_ok=True)
    failures = []
    for appid in list(dict.fromkeys(ids))[:args.limit]:
        path = args.output / f"{appid}.json"
        if path.exists() and not args.refresh:
            continue
        try:
            records = [
                {"gid": str(item["gid"]), "title": item["title"],
                 "date": datetime.fromtimestamp(item["date"], timezone.utc).date().isoformat(),
                 "timestamp": item["date"], "content": item.get("contents", ""),
                 "feed": item.get("feedname"), "is_external": item.get("is_external_url", item.get("is_external")),
                 "tags": item.get("tags", []), "url": item.get("url")}
                for item in fetch(appid, args.end_date)
            ]
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            temp.replace(path)
            print(f"{appid}: {len(records)} news items", flush=True)
        except (OSError, KeyError, ValueError) as exc:
            failures.append(f"{appid}: {exc}")
        time.sleep(0.5)
    if failures:
        parser.exit(1, "\n".join(failures) + "\n")


if __name__ == "__main__":
    main()
