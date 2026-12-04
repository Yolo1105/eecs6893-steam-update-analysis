"""Cached, read-only access to offline Steam demo artifacts."""
from datetime import date
import json
from pathlib import Path
import re

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent


def _parquet(path, filters=None, columns=None):
    path = ROOT / path
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path, filters=filters, columns=columns)
    except (FileNotFoundError, OSError):
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def games():
    path = ROOT / "outputs/top50_games.csv"
    if not path.exists():
        return pd.DataFrame(columns=["appid", "name", "tags", "genres", "price"])
    return pd.read_csv(path).sort_values("appid")


@st.cache_data(show_spinner=False)
def daily(appid):
    base = _parquet("data/parquet/daily", [("appid", "=", int(appid))])
    topics = _parquet("data/parquet/daily_topics", [("appid", "=", int(appid))])
    if base.empty:
        return pd.DataFrame()
    if topics.empty:
        result = base
    else:
        result = base.merge(topics.drop(columns=["appid", "review_count"], errors="ignore"),
                            on="date", how="left")
    result["date"] = pd.to_datetime(result["date"])
    return result.sort_values("date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def events(appid):
    result = _parquet("data/parquet/events", [("appid", "=", int(appid))])
    if not result.empty:
        result["event_date"] = pd.to_datetime(result["event_date"])
    return result.sort_values("event_date") if not result.empty else result


@st.cache_data(show_spinner=False)
def impact(appid):
    result = _parquet("data/parquet/event_impact", [("appid", "=", int(appid))])
    if not result.empty:
        result["event_date"] = pd.to_datetime(result["event_date"])
    return result


@st.cache_data(show_spinner=False, ttl=30)
def summary(appid, event_date):
    day = event_date.isoformat() if hasattr(event_date, "isoformat") else str(event_date)
    path = ROOT / f"outputs/summaries/{int(appid)}_{day}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data(show_spinner=False)
def reviews(appid, start, end, complaint_only=True):
    start = date.fromisoformat(str(start)[:10])
    end = date.fromisoformat(str(end)[:10])
    source = _parquet("data/parquet/reviews_clean",
                      [("appid", "=", int(appid)), ("review_date", ">=", start), ("review_date", "<=", end)],
                      ["review_id", "review_date", "recommended", "review"])
    scores = _parquet("data/parquet/topic_scores",
                      [("appid", "=", int(appid)), ("date", ">=", start), ("date", "<=", end)],
                      ["review_id", "complaint"] + [f"p_{t}" for t in ("performance", "bugs", "balance", "content", "price")])
    if source.empty or scores.empty:
        return pd.DataFrame()
    result = source.merge(scores, on="review_id", how="inner", validate="one_to_one")
    if complaint_only:
        result = result[result["complaint"]]
    result["review_date"] = pd.to_datetime(result["review_date"])
    return result.sort_values("review_date", ascending=False).head(200).reset_index(drop=True)


@st.cache_data(show_spinner=False, ttl=30)
def similar(appid):
    path = ROOT / "outputs/similar_games.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path).query("appid == @appid")


@st.cache_data(show_spinner=False)
def version():
    path = ROOT / "outputs/stats.md"
    if not path.exists():
        return "Data version unavailable"
    text = path.read_text(encoding="utf-8")
    clean = re.search(r"清洗后评论数\s+([\d,]+)", text)
    events = re.search(r"事件数\s+([\d,]+)", text)
    generated = re.search(r"仪表盘数据生成时间\s+(.+)", text)
    return f"Clean reviews: {clean.group(1) if clean else 'N/A'} · Events: {events.group(1) if events else 'N/A'} · Generated: {generated.group(1) if generated else 'N/A'}"
