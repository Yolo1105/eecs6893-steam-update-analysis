"""Read completed Kafka replays without starting Kafka or Spark."""
import json
from pathlib import Path
import re

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "outputs/replay_metrics.json"
ANNOUNCEMENTS = {"2020-11-25": "Black Friday promotion and Season 9 rewards",
                 "2020-12-11": "Developer letter on game audio"}


def reports():
    paths = (ROOT / "data/replays").glob("steam-replay-*/metrics.json")
    return sorted(((p.stat().st_mtime_ns, p) for p in paths), reverse=True)


@st.fragment(run_every="1s")
def watch(previous):
    if reports() != previous:
        st.rerun()


def load(path):
    m = json.loads(path.read_text(encoding="utf-8"))
    if (m["ordered_review_parity"] is not True or m["daily_parity"] is not True
            or not re.fullmatch(r"steam-replay-[0-9a-f]{32}", m["topic"])
            or (path != SAVED and m["topic"] != path.parent.name)):
        raise ValueError("Unverified replay")
    d = (pd.read_csv(path.with_name("replay_daily.csv")) if path == SAVED
         else pd.read_parquet(path.parent / "daily"))
    d["date"] = pd.to_datetime(d.date).dt.strftime("%Y-%m-%d")
    d = d.sort_values("date")
    if (d.empty or d.date.nunique() != len(d) or len(d) != m["utc_days"]
            or d.date.iloc[0] != m["first_utc_date"] or d.date.iloc[-1] != m["last_utc_date"]
            or not d.appid.eq(m["appid"]).all() or not d.review_count.gt(0).all()
            or not d.recommended_count.between(0, d.review_count).all()
            or d.review_count.sum() != m["reviews"] or d.recommended_count.sum() != m["recommended"]
            or not (d.recommended_count / d.review_count - d.recommendation_rate).abs().lt(1e-9).all()
            or not (m["reviews_per_second"] > 0 and m["p95_latency_ms"] >= 0)):
        raise ValueError("Daily table and report disagree")
    return m, d


def chart(d, events, tag):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.68, .32],
                        vertical_spacing=.09)
    fig.add_trace(go.Scatter(x=d.date, y=d.recommendation_rate, mode="lines+markers",
                             line=dict(color="#176AA2", width=2), marker_size=6,
                             customdata=d[["recommended_count", "review_count"]],
                             hovertemplate="%{x|%b %d, %Y}<br>%{y:.1%} recommended"
                                           "<br>%{customdata[0]:,} of %{customdata[1]:,} reviews<extra></extra>"))
    fig.add_trace(go.Bar(x=d.date, y=d.review_count, marker_color="#78ACCF",
                         hovertemplate="%{x|%b %d, %Y}<br>%{y:,} reviews<extra></extra>"), row=2, col=1)
    for day, label in events.items():
        fig.add_vline(x=day, line_color="#BD5520", line_dash="dot", line_width=1.5)
        fig.add_annotation(x=day, y=1, yref="paper", yshift=14, showarrow=False,
                           text=pd.Timestamp(day).strftime("%b %d"), hovertext=label,
                           font=dict(color="#913B14", size=14))
    fig.add_annotation(x=1, y=0, xref="paper", yref="paper", xanchor="right", yshift=-53,
                       text=tag, showarrow=False, font=dict(size=11, color="#53697B"))
    fig.update_yaxes(row=1, title_text="Recommended", tickformat=".0%", range=[-.03, 1.03])
    fig.update_yaxes(row=2, title_text="Reviews", rangemode="tozero")
    axis = dict(tickfont_color="#203C52", title_font_color="#203C52", gridcolor="#DEEBF3")
    fig.update_xaxes(type="date", **axis)
    fig.update_yaxes(**axis)
    fig.update_layout(height=390, template="plotly_white", showlegend=False,
                      plot_bgcolor="white", paper_bgcolor="white", font_color="#203C52",
                      margin=dict(t=42, r=34, l=78, b=72))
    return fig


st.set_page_config(page_title="Historical replay · Steam", layout="wide")
st.title("Historical replay")
local = reports()
watch(local)
for path in [p for _, p in local] + [SAVED]:
    try:
        metrics, daily = load(path)
        break
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        continue
else:
    st.info("No verified replay available. Run replay.py or restore the saved pilot in outputs/.")
    st.stop()

game = "PUBG" if metrics["appid"] == 578080 else f"Steam game {int(metrics['appid'])}"
first, last = metrics["first_utc_date"], metrics["last_utc_date"]
events = {day: label for day, label in ANNOUNCEMENTS.items() if game == "PUBG" and first <= day <= last}
status = "Saved pilot" if path == SAVED else "Latest verified local run"
st.markdown(f"**{game}** · {first} to {last} UTC · **{status}**")
st.caption("Checks every second for a completed replay. Review records and daily totals must match the input.")
count, rate, speed, delay = st.columns(4)
count.metric("Reviews replayed", f"{metrics['reviews']:,}")
rate.metric("Recommended", f"{metrics['recommended'] / metrics['reviews']:.1%}")
speed.metric("Reviews per second", f"{metrics['reviews_per_second']:,.1f}")
delay.metric("95% saved within", f"{metrics['p95_latency_ms'] / 1000:.2f} s")
st.caption("Replay timing runs from sending reviews to Kafka until Spark saves each batch. "
           "The chart updates later, after verification.")
tag = ("Saved " if path == SAVED else "Run ") + metrics["topic"].removeprefix("steam-replay-")
st.plotly_chart(chart(daily, events, tag), key=tag, theme=None, config={"displayModeBar": False})
if events:
    st.markdown(" · ".join(f"**{pd.Timestamp(day):%b %d}** {label}" for day, label in events.items()))
st.caption("Hover for daily counts. Changes around announcements do not establish cause and effect.")
