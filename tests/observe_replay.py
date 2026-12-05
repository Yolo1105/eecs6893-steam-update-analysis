"""Time a fresh local replay through its rendered Streamlit chart. Start this first."""
import argparse
import csv
import json
import math
from pathlib import Path
import time


RUNS = Path(__file__).resolve().parents[1] / "data/replays"
NEW_CHART = """previous => {
    for (const plot of document.querySelectorAll('.js-plotly-plot')) {
        const tag = [...plot.querySelectorAll('.annotation-text')]
                    .find(node => /^Run [a-f0-9]{32}$/.test(node.textContent));
        if (!tag) continue;
        const topic = 'steam-replay-' + tag.textContent.slice(4);
        if (previous.includes(topic)) continue;
        const points = plot.querySelectorAll('.scatterlayer path.point[d]');
        const bars = plot.querySelectorAll('.barlayer path[d]');
        const curve = plot.querySelector('.scatterlayer path.js-line[d]');
        if (!points.length || bars.length !== points.length) continue;
        if (points.length > 1 && !(curve?.getTotalLength() > 0)) continue;
        const visible = node => {
            const b = node.getBoundingClientRect();
            return b.width && b.height && b.top >= 0 && b.bottom <= innerHeight
                   && node.checkVisibility({checkOpacity: true, checkVisibilityCSS: true});
        };
        if (visible(tag) && visible(points[0]) && visible(bars[0]))
            return {topic, days: points.length};
    }
    return false;
}"""


def receipt(chart, ready, seen):
    folder = RUNS / chart["topic"]
    metrics = json.loads((folder / "metrics.json").read_text())
    if (metrics["topic"] != chart["topic"] or metrics["utc_days"] != chart["days"]
            or metrics["ordered_review_parity"] is not True or metrics["daily_parity"] is not True):
        raise ValueError("Rendered chart does not match a verified run")
    delays = []
    with (folder / "timings.csv").open(newline="") as file:
        for i, row in enumerate(csv.DictReader(file)):
            start, done = int(row["send_ns"]), int(row["parquet_done_ns"])
            if int(row["offset"]) != i or not ready < start <= done <= seen:
                raise ValueError("Start a fresh replay on the same host after READY")
            delays.append(seen - start)
    if not delays or len(delays) != metrics["reviews"]:
        raise ValueError("Incomplete review timings")
    return {
        "topic": chart["topic"], "reviews": len(delays), "utc_days": chart["days"],
        "observer_ready_ns": ready, "chart_seen_ns": seen,
        "p95_send_to_chart_upper_bound_ms": sorted(delays)[math.ceil(.95 * len(delays)) - 1] / 1e6,
        "timing": "Nearest-rank p95 from each Kafka send to one matching daily chart observed "
                  "in the local browser. Includes verification, dashboard polling and observation delay.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default="chrome", help="installed Chromium browser channel")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--timeout", type=int, default=300, help="seconds to wait after READY")
    parser.add_argument("--screenshot", type=Path, help="optional new PNG file")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.timeout <= 0:
        parser.error("Invalid port or timeout")

    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        page = browser.new_page(viewport={"width": 1360, "height": 1060})
        origin = f"http://127.0.0.1:{args.port}/"
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(origin) else r.abort())
        page.goto(origin + "Historical_replay")
        page.get_by_role("heading", name="Historical replay").wait_for()
        previous = [p.name for p in RUNS.glob("steam-replay-*")]
        ready = time.monotonic_ns()
        print("READY — start replay.py on this host.", flush=True)
        chart = page.wait_for_function(NEW_CHART, arg=previous, timeout=args.timeout * 1000).json_value()
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
        if page.evaluate(NEW_CHART, previous) != chart:
            raise ValueError("Rendered chart changed during observation")
        result = receipt(chart, ready, time.monotonic_ns())
        if args.screenshot:
            with args.screenshot.open("xb") as image:
                image.write(page.screenshot(type="png"))
        browser.close()
    summary = json.dumps(result, indent=2)
    with (RUNS / chart["topic"] / "dashboard_latency.json").open("x") as file:
        file.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
