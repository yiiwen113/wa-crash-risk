"""WA Road | Streamlit dashboard for reported crashes in Western Australia."""
from datetime import date, time
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st
import road_metrics as rm
import lab
import playground

st.set_page_config(page_title="WA Road · Crash analytics", layout="wide")
TEAL, NAVY, ORANGE = "#237666", "#193942", "#C85827"
PAGES = ["Overview", "Crash trends", "Hotspot map", "Severity prediction",
         "Model performance", "Data quality", "Model comparison",
         "Explain a prediction", "Hotspot backtest", "ML Playground"]


@st.cache_resource
def snapshot():
    return rm.load()


data, rows, tests, grid, polygons = snapshot()
threshold = data["threshold"]
with st.sidebar:
    st.title("WA Road")
    st.caption("WESTERN AUSTRALIA   /   CRASH ANALYTICS")
    page = st.radio("Explore", [PAGES[-1], *PAGES[:-1]])
    st.divider()
    st.markdown("**2021–2025**  \nReported crashes")
    st.caption("F/H combines Fatal and Hospital labels. PDO means property damage only.")
    st.caption("Snapshot · " + data["snapshot"])
st.caption("WA ROAD    /    LIVE MODEL COMPARISON" if page == "ML Playground" else "WA ROAD    /    " + page.upper())
st.title("Crash overview" if page == PAGES[0] else page)


def chart(fig, height=350):
    fig.update_layout(height=height, margin=dict(l=5, r=15, b=15, t=18),
                      font=dict(color=NAVY), hoverlabel=dict(bgcolor="white"))
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def filters():
    a, b = st.columns(2)
    year = a.selectbox("Year", ["All years", *range(2021, 2026)])
    loc = b.selectbox("Location type", ["All locations", *data["locations"]])
    frame = rows
    if year != "All years":
        frame = frame[frame.year == year]
    if loc != "All locations":
        frame = frame[frame.location == data["locations"].index(loc)]
    if frame.empty:
        st.info("No records match this selection.")
        st.stop()
    return frame, year


def trends():
    frame, year = filters()
    fh = int(frame.fh.sum())
    metrics([("Reported crashes", f"{len(frame):,}"), ("Fatal or hospital", f"{fh:,}"),
             ("F/H share", rm.ratio(fh, len(frame))), ("Fatal crashes", f"{(frame.severity == 0).sum():,}")])
    st.caption("Each record counts one crash. A fatal crash can involve multiple deaths.")
    only = st.toggle("Show only F/H crashes in charts and export")
    selected = frame[frame.fh] if only else frame
    months = pd.date_range("2021-01-01", periods=60, freq="MS")
    monthly = pd.DataFrame({"Month": months,
                            "Crashes": selected.month.value_counts().reindex(range(60), fill_value=0).to_numpy()})
    if year != "All years":
        monthly = monthly[monthly.Month.dt.year == year]
    st.subheader("Monthly trend")
    chart(go.Figure(go.Scatter(x=monthly.Month, y=monthly.Crashes, mode="lines+markers",
                               fill="tozeroy", fillcolor="#E1F1EA", line=dict(color=TEAL),
                               hovertemplate="%{x|%b %Y} · %{y:,} crashes<extra></extra>")))
    st.download_button("Export monthly counts", monthly.to_csv(index=False), "monthly_counts.csv", "text/csv")
    if page == "Overview":
        st.subheader("Severity breakdown")
        counts = selected.severity.value_counts().reindex(range(5), fill_value=0)
        chart(go.Figure(go.Bar(y=data["severity"], x=counts.to_list(), orientation="h",
                               marker_color=[ORANGE, "#DA8845", NAVY, TEAL, "#74AC99"],
                               texttemplate="%{x:,}", textposition="auto")).update_yaxes(autorange="reversed"))
    else:
        st.subheader("Crashes by weekday and hour")
        known = selected[selected.hour < 24]
        st.caption(f"Local time · {len(selected)-len(known):,} records with unknown times excluded here.")
        matrix = pd.crosstab(known.weekday, known.hour).reindex(index=range(7), columns=range(24), fill_value=0)
        chart(go.Figure(go.Heatmap(z=matrix.to_numpy(), x=[f"{h:02}:00" for h in range(24)],
                y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], xgap=2, ygap=2,
                colorscale=["#EDF6F2", "#7BB9A6", TEAL, NAVY],
                hovertemplate="%{y} · %{x} · %{z:,} crashes<extra></extra>")).update_yaxes(autorange="reversed"))


def hotspot():
    st.write("2027 planning scenario · Cells ranked by average annual crash counts in 2024–2025.")
    st.caption("Each polygon covers 1 km². Road names identify the most frequently recorded road within each cell. Counts include every road in the cell.")
    top = grid.head(100)
    selected = st.selectbox("Find a top 100 cell", list(range(1, 101)),
                            format_func=lambda n: f"#{n} · {grid.iloc[n - 1].Road}")
    cell = grid.iloc[selected - 1]
    metrics([("Rank", f"{selected} / {len(grid):,}"), ("2024 crashes", int(cell["2024"])),
             ("2025 crashes", int(cell["2025"])), ("Annual mean", f"{cell['Annual mean']:.1f}")])
    a, b = st.columns(2)
    focus = a.toggle("Zoom to selection")
    basemap = b.toggle("Load street tiles from CARTO (requires internet)", value=False)
    items = []
    for rank, coords in polygons.items():
        row = grid.iloc[rank - 1]
        fill = [222, 102, 40, 235] if rank == selected else [20, 102, 90, 220 - rank]
        items.append(dict(polygon=coords, rank=rank, road=row.Road, mean=float(row["Annual mean"]), fill=fill))
    layer = pdk.Layer("PolygonLayer", items, get_polygon="polygon", get_fill_color="fill",
                      pickable=True, stroked=True, get_line_color=[251, 254, 253], line_width_min_pixels=1)
    view = pdk.ViewState(latitude=float(cell.Latitude) if focus else -32.145,
                         longitude=float(cell.Longitude) if focus else 115.85, zoom=13 if focus else 8.1)
    deck = pdk.Deck(layers=[layer], initial_view_state=view, map_style=pdk.map_styles.LIGHT if basemap else None,
                    tooltip={"text": "#{rank} · {road}\nAnnual mean · {mean}"})
    st.pydeck_chart(deck, width="stretch", key=f"map_{selected}_{focus}_{basemap}")
    st.caption("Orange marks the selection. Darker green indicates a higher rank. The ranking has no traffic volume adjustment or verified 2027 outcomes.")
    st.dataframe(top.drop(columns=["GX", "GY"]), hide_index=True, width="stretch")
    st.download_button("Export all ranked cells", grid.to_csv(index=False), "ranked_cells.csv", "text/csv")
    st.download_button("Export top 100 polygons", rm.GEO.read_bytes(), rm.GEO.name, "application/geo+json")


def scenario():
    st.caption("Original boosting model · Open ML Playground to score the same inputs with both models.")
    st.write("Given a reported crash, how strongly does the model score the Fatal or Hospital outcome?")
    rank = st.selectbox("Location preset", range(101), index=1, format_func=lambda n:
                        f"#{n} · {grid.iloc[n - 1].Road}" if n else "Custom coordinates")
    a, b = st.columns(2)
    if rank:
        row = grid.iloc[rank - 1]
        lat, lon = float(row.Latitude), float(row.Longitude)
        st.caption(f"Grid centre · {lat:.5f}, {lon:.5f}")
    else:
        lat = a.number_input("Latitude", -35.1, -10.4, -31.953, format="%.6f")
        lon = b.number_input("Longitude", 105.6, 129.1, 115.857, format="%.6f")
    unknown = st.checkbox("Time unknown")
    day = a.date_input("Crash date", date(2025, 6, 20), min_value=date(2021, 1, 1), max_value=date(2027, 12, 31))
    clock = b.time_input("Local time", time(16), step=60, disabled=unknown)
    result = rm.score(data["models"], day, None if unknown else clock, lat, lon)
    metrics([("F/H score", f"{result:.2%}"), ("Saved threshold", f"{threshold:.2%}"),
             ("Review flag", "Yes" if result >= threshold else "No")])
    if unknown:
        st.warning("The seven-feature fallback flagged only 13 of 62 F/H crashes with missing times in the 2025 test.")
    if day.year > 2025:
        st.warning("This date falls outside the evaluated period.")
    st.info("The score is uncalibrated. It cannot predict whether a crash will occur. Coordinate limits do not verify a road location. For portfolio demonstration only.")


def performance():
    st.caption("Original boosting model · Use Model comparison to compare the random forest.")
    st.write("2021–2023 training · 2024 validation · 2025 retrospective test")
    saved = st.toggle("Use the threshold selected on validation data", value=True)
    cut = threshold if saved else st.slider("Explore a threshold", 0., 1., round(threshold, 4), 0.0001, format="%.4f")
    tp, fp, fn, tn = rm.confusion(tests, cut)
    st.caption(f"Threshold {cut:.5%} · {len(tests):,} records · {tp+fp:,} flagged · Average precision 0.1380")
    metrics([("Precision", rm.ratio(tp, tp+fp)), ("Recall", rm.ratio(tp, tp+fn)),
             ("F1", f"{2*tp/(2*tp+fp+fn):.4f}"), ("Accuracy", rm.ratio(tp+tn, len(tests)))])
    chart(go.Figure(go.Bar(y=["Detected", "Missed", "False alarms", "Correct negatives"],
                           x=[tp, fn, fp, tn], orientation="h", texttemplate="%{x:,}",
                           marker_color=[TEAL, ORANGE, "#DF944F", NAVY])).update_yaxes(autorange="reversed"), 260)
    st.subheader("Performance by group")
    table = []
    for name, mask in [("Intersection", tests.junction == 1), ("Other locations", tests.junction == 0),
                       ("Time recorded", tests.known == 1), ("Time unknown", tests.known == 0)]:
        a, b, c, d = rm.confusion(tests[mask], cut)
        table.append([name, int(mask.sum()), a+c, a, rm.ratio(a, a+b), rm.ratio(a, a+c)])
    st.dataframe(pd.DataFrame(table, columns=["Group", "Rows", "F/H", "Detected", "Precision", "Recall"]),
                 hide_index=True, width="stretch")
    st.caption("Group dimensions overlap. Explore thresholds here only for diagnostics. Always predicting a negative label yields 94.77% accuracy and zero recall.")


def quality():
    frame, _ = filters()
    summary = rm.quality(frame)
    st.write(f"{len(frame):,} crashes in this selection. Checks can overlap.")
    chart(go.Figure(go.Bar(y=summary.Check, x=summary.Rows, orientation="h", marker_color=TEAL,
                           texttemplate="%{x:,}")).update_yaxes(autorange="reversed"))
    st.dataframe(summary, hide_index=True, width="stretch")
    st.download_button("Export checks", summary.to_csv(index=False), "data_quality.csv", "text/csv")
    st.info("Midblock crashes commonly lack intersection IDs. A blank event field may mean no category applied. Truck counts are kept separate. Two points outside projection bounds were excluded from the grid analysis only.")


if page == "ML Playground":
    playground.show(data, grid)
elif page in PAGES[:6]:
    [trends, trends, hotspot, scenario, performance, quality][PAGES.index(page)]()
else:
    [lab.ranking, lab.explain, lab.hotspots][PAGES.index(page)-6](chart, metrics)
st.divider()
with st.expander("Methods and attribution"):
    st.write("The analysis standardises fields, groups reports, fits severity classifiers and ranks grid cells.")
    st.markdown("[Main Roads WA · Crash Information](https://catalogue.data.wa.gov.au/dataset/mrwa-crash-information-last-5-years-) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")
    st.write("The Commissioner of Main Roads is the creator and owner of the data and licensed material, which is accessed pursuant to a Creative Commons Attribution Licence, which has a disclaimer of warranties and limitation of liability.")
