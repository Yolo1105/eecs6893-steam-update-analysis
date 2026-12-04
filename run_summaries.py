"""Generate the two PUBG summaries, then the first ten flagged event summaries."""
import csv
import json
from pathlib import Path
import subprocess
import sys


def main():
    rows = list(csv.DictReader(Path("outputs/event_impact.csv").open(encoding="utf-8")))
    flagged = [(int(r["appid"]), r["event_date"]) for r in rows if r["flagged"] == "True"][:10]
    targets = list(dict.fromkeys([(578080, "2020-11-25"), (578080, "2020-12-11")] + flagged))
    failures = []
    for appid, day in targets:
        command = [sys.executable, "summarize_event.py", "--appid", str(appid),
                   "--event-date", day, "--provider", "openai"]
        result = subprocess.run(command, text=True, capture_output=True)
        print(result.stdout.strip() or f"{appid} {day}: no output", flush=True)
        if result.returncode:
            detail = result.stderr[-1500:]
            print(f"FAILED {appid} {day}: {detail}", flush=True)
            failures.append({"appid": appid, "event_date": day, "error": detail})
    if failures:
        Path("outputs/summaries").mkdir(parents=True, exist_ok=True)
        Path("outputs/summaries/failures.json").write_text(json.dumps(failures, indent=2) + "\n")
        raise SystemExit(1)
    print(f"Summary targets completed: {len(targets)}", flush=True)


if __name__ == "__main__":
    main()
