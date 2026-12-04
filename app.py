"""Offline Streamlit demo for Steam review and announcement impact."""
from datetime import timedelta
from time import perf_counter

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import data_access as data

RENDER_STARTED = perf_counter()

BLUE = "#176AA2"
DARK_BLUE = "#12456B"
PALE_BLUE = "#AFD0E6"
ORANGE = "#E87528"
TOPICS = ("performance", "bugs", "balance", "content", "price")


def timeline_chart(daily, events, impact):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.06,
                        row_heights=[.7, .3])
    fig.add_trace(go.Scatter(x=daily.date, y=daily.recommendation_rate, name="Recommended",
                             mode="lines", line=dict(color=BLUE, width=2),
                             hovertemplate="%{x|%Y-%m-%d}<br>Recommended: %{y:.1%}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=daily.date, y=daily.review_count, name="Reviews",
                         marker_color=PALE_BLUE,
                         hovertemplate="%{x|%Y-%m-%d}<br>Reviews: %{y:,}<extra></extra>"), row=2, col=1)
    flagged = set(impact.loc[impact.flagged == True, "event_date"].dt.date) if not impact.empty else set()
    for is_flagged, color, label in ((False, PALE_BLUE, "Announcement"), (True, ORANGE, "Flagged announcement")):
        xs, ys, titles = [], [], []
        for event in events.itertuples(index=False):
            if (event.event_date.date() in flagged) != is_flagged:
                continue
            xs.extend([event.event_date, event.event_date, None])
            ys.extend([0, 1, None])
            titles.extend([event.title, event.title, None])
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, customdata=titles, mode="lines", name=label,
                                     line=dict(color=color, width=1.5 if is_flagged else 1),
                                     opacity=.7 if is_flagged else .55,
                                     hovertemplate="%{x|%Y-%m-%d}<br>%{customdata}<extra></extra>"), row=1, col=1)
    fig.update_yaxes(title_text="Recommended", tickformat=".0%", range=[0, 1.02], row=1, col=1)
    fig.update_yaxes(title_text="Reviews", row=2, col=1)
    fig.update_layout(height=500, margin=dict(l=75, r=20, t=25, b=35),
                      font=dict(color=DARK_BLUE),
                      plot_bgcolor="white", paper_bgcolor="white", hovermode="closest",
                      legend=dict(orientation="h", y=1.08))
    return fig


def topic_chart(row):
    before = [100 * row[f"before_{t}"] if pd.notna(row[f"before_{t}"]) else 0 for t in TOPICS]
    after = [100 * row[f"after_{t}"] if pd.notna(row[f"after_{t}"]) else 0 for t in TOPICS]
    deltas = [row[f"delta_{t}_pp"] for t in TOPICS]
    fig = go.Figure()
    fig.add_bar(x=TOPICS, y=before, name="Before", marker_color=PALE_BLUE)
    fig.add_bar(x=TOPICS, y=after, name="After", marker_color=BLUE,
                text=[f"{v:+.1f}pp" if pd.notna(v) else "N/A" for v in deltas],
                textposition="outside", textfont=dict(color=ORANGE))
    fig.update_layout(barmode="group", height=350, margin=dict(l=75, r=20, t=40, b=35),
                      font=dict(color=DARK_BLUE),
                      yaxis_title="Complaint rate (%)", plot_bgcolor="white", paper_bgcolor="white",
                      legend=dict(orientation="h", y=1.12))
    return fig


st.set_page_config(page_title="Steam update impact", layout="wide")
left, right = st.columns([3, 2], vertical_alignment="bottom")
left.title("Steam update impact")
right.caption(data.version())

games = data.games()
if games.empty:
    st.warning("Game metadata unavailable")
    st.stop()
game_ids = games.appid.astype(int).tolist()
game_names = dict(zip(games.appid.astype(int), games.name))
default = game_ids.index(578080) if 578080 in game_ids else 0
appid = st.sidebar.selectbox("Game", game_ids, index=default,
                             format_func=lambda value: f"{game_names.get(value, value)} ({value})")
daily = data.daily(appid)
events = data.events(appid)
impact = data.impact(appid)
st.sidebar.caption("UTC dates · offline data")
if not daily.empty:
    first, last = daily.date.min().date(), daily.date.max().date()
    selected_range = st.sidebar.slider("Date range", min_value=first, max_value=last,
                                       value=(first, last)) if first < last else (first, last)
    shown_daily = daily[(daily.date.dt.date >= selected_range[0]) & (daily.date.dt.date <= selected_range[1])]
    shown_events = events[(events.event_date.dt.date >= selected_range[0]) &
                          (events.event_date.dt.date <= selected_range[1])] if not events.empty else events
else:
    shown_daily, shown_events = daily, events

st.subheader("Recommendation timeline")
if shown_daily.empty:
    st.info("Daily review data unavailable")
else:
    st.plotly_chart(timeline_chart(shown_daily, shown_events, impact), width="stretch", theme=None,
                    config={"displayModeBar": False})

st.subheader("Update events")
if impact.empty:
    st.info("Event impact data unavailable")
    selected = None
else:
    table = impact.copy()
    table["_magnitude"] = table.delta_overall_pp.abs()
    table = table.sort_values("_magnitude", ascending=False).reset_index(drop=True)
    visible = pd.DataFrame({"Date": table.event_date.dt.date.astype(str), "Title": table.title,
                            "Overall Δ (pp)": table.delta_overall_pp.round(1),
                            "Flagged": table.flagged,
                            "Reviews before": table.before_reviews, "Reviews after": table.after_reviews})
    selection = st.dataframe(visible, hide_index=True, width="stretch", height=275,
                             on_select="rerun", selection_mode="single-row")
    picked = selection.selection.rows
    if picked:
        selected = table.iloc[picked[0]]
    elif appid == 578080 and (table.event_date.dt.date.astype(str) == "2020-11-25").any():
        selected = table[table.event_date.dt.date.astype(str) == "2020-11-25"].iloc[0]
    else:
        selected = table.iloc[0]

if selected is not None:
    day = selected.event_date.date()
    st.subheader(f"Selected event · {day.isoformat()}")
    st.caption(selected.title)
    st.plotly_chart(topic_chart(selected), width="stretch", theme=None, config={"displayModeBar": False})
    st.subheader("Why")
    cached = data.summary(appid, day)
    if not cached or not cached.get("themes"):
        st.info("Summary not generated")
    else:
        for theme in cached["themes"][:3]:
            with st.container(border=True):
                st.markdown(f"**{theme['theme']}**")
                st.caption(f"{theme['size']} reviews · {theme['topic_hint']}")
                for evidence in theme.get("evidence", [])[:2]:
                    st.markdown(f"> {evidence['quote']}")
                    st.caption(f"Review ID: {evidence['review_id']}")
    st.subheader("Source reviews · following 7 days")
    topic_filter = st.selectbox("Theme filter", ["All themes"] + list(TOPICS))
    source = data.reviews(appid, day + timedelta(days=1), day + timedelta(days=7), True)
    if topic_filter != "All themes" and not source.empty:
        source = source[source[f"p_{topic_filter}"] > .5]
    if source.empty:
        st.info("No source reviews available for this selection")
    else:
        columns = ["review_date", "recommended"] + [f"p_{t}" for t in TOPICS]
        shown = source[columns].copy()
        shown["review"] = source.review.astype(str).str.slice(0, 200)
        st.dataframe(shown, hide_index=True, width="stretch", height=330)

st.subheader("Similar games")
similar = data.similar(appid)
if similar.empty:
    st.info("Similar games not generated")
else:
    cards = st.columns(min(5, len(similar)))
    for column, row in zip(cards, similar.head(5).itertuples(index=False)):
        with column.container(border=True):
            st.markdown(f"**{row.similar_name}**")
            st.caption(f"Similarity {row.sim:.3f}")
            st.caption(f"{row.shared_tags} shared tags")

print(f"dashboard_render_seconds={perf_counter() - RENDER_STARTED:.3f}", flush=True)
