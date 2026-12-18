"""Interactive model comparison with a local, click-to-select location map."""
from datetime import date, time
import json
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from inference import Engine, RF, GB, HERE

picker = components.declare_component("wa_position",path=str(HERE/"location_picker"))
COLOURS = {RF:"#087565",GB:"#345E9B"}
ORANGE, INK = "#C05327","#193942"


@st.cache_resource
def load_engine(_data):
    return Engine(_data)


def select_site(grid):
    s = st.session_state
    if s.pg_site:
        row = grid.iloc[s.pg_site-1]
        s.pg_lat,s.pg_lon = float(row.Latitude),float(row.Longitude)


def manual():
    st.session_state.pg_site = 0


def score_panel(result, saved):
    name, score, cut = result["model"],result["score"],result["cutoff"]
    hue = COLOURS[name]
    flag = "Review flag" if score >= cut else "Below cutoff"
    width = max(0.02,min(100,100*score))
    note = "2022–24 · Including prior reports" if name==RF else "2021–23 · Calendar and coordinates"
    difference = ""
    if saved:
        previous = saved["scores"][name]
        difference = (f'<div style="margin-top:8px;font-size:13px;font-weight:600;color:{hue}">'
                      f'{(score-previous)*100:+.2f} pp from saved score ({previous:.2%})</div>')
    st.markdown(f"""
    <div style="border:1px solid #D8E4E0;border-radius:14px;padding:16px 19px;background:white;color:{INK}">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;flex-wrap:wrap">
        <span style="color:{hue};font-size:16px;font-weight:650">{name}</span>
        <span style="font-size:12px;background:#ECF3F1;padding:3px 9px;border-radius:12px">{flag}</span>
      </div>
      <div style="font-size:33px;font-weight:680;letter-spacing:-1px">{score:.2%}
      <span style="font-size:13px;font-weight:500;letter-spacing:0;color:#49606A">F/H score</span></div>
      <div style="height:7px;position:relative;background:#E9EFED;border-radius:5px;margin:7px 0 9px">
        <div style="background:{hue};width:{width}%;height:100%;border-radius:5px"></div>
        <div style="position:absolute;left:{100*cut}%;height:15px;width:2px;top:-4px;background:{INK}"></div>
      </div>
      <div style="font-size:12px;color:#48616A">Cutoff {cut:.2%} · Trained {note}</div>
    {difference}
    </div>""",unsafe_allow_html=True)


def explanation(result,span):
    changes = result["parts"]
    ref = result["reference"]
    score = result["score"]
    st.markdown(f"**{result['model']}**")
    st.caption(f"Reference {ref:.2%}   →   model score {score:.2%}   ({(score-ref)*100:+.2f} pp)")
    values = [v*100 for v in changes.values()]
    fig = go.Figure(go.Bar(y=list(changes),x=values,orientation="h",
        marker_color=["#087565" if x>=0 else ORANGE for x in values],
        text=[f"{x:+.2f}" for x in values],textposition="outside",cliponaxis=False,
        hovertemplate="%{y} · %{x:+.3f} pp<extra></extra>"))
    fig.update_xaxes(zeroline=True,zerolinecolor=INK,range=[-span,span],ticksuffix=" pp",nticks=5)
    fig.update_yaxes(autorange="reversed",tickfont_size=12)
    fig.update_layout(height=204,margin=dict(t=5,b=15,l=0,r=5),font_color=INK)
    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False},key="explain"+result["model"])


def show(data,grid):
    engine = load_engine(data)
    s = st.session_state
    if "pg_site" not in s:
        s.pg_site = 1
        select_site(grid)
    if "pg_pending" in s:
        s.pg_lat,s.pg_lon = s.pop("pg_pending")
        s.pg_site = 0
    st.write("If a crash were reported here, how would each model score a fatal or hospital (F/H) outcome?")
    a,b = st.columns([1,1.32],gap="large")
    with a:
        mode=st.radio("Model",["Compare both",RF,GB],horizontal=True,key="pg_model")
        st.selectbox("Grid centre or custom pin",range(0,101),key="pg_site",on_change=select_site,args=(grid,),
                     format_func=lambda i:f"#{i} · {grid.iloc[i-1].Road}" if i else "Custom pin")
        left,right = st.columns(2)
        lat=left.number_input("Latitude",-35.1,-10.4,step=.001,format="%.6f",key="pg_lat",on_change=manual)
        lon=right.number_input("Longitude",105.6,129.1,step=.001,format="%.6f",key="pg_lon",on_change=manual)
        unknown = st.checkbox("Time unknown",key="pg_unknown")
        left,right = st.columns(2)
        day = left.date_input("Crash date",date(2025,6,20),min_value=date(2025,1,1),
                              max_value=date(2026,12,31),key="pg_date")
        clock = right.time_input("Local time",time(16),step=60,disabled=unknown,key="pg_clock")
        if not day or (not unknown and not clock):
            st.info("Choose a date and time or select Time unknown.")
            st.stop()
        minute = None if unknown else clock.hour*60+clock.minute
    with b:
        yr=day.year-1
        points = np.degrees(engine.points[yr][:,:2]).round(6).tolist()
        roads = [[r.Latitude,r.Longitude,str(r.Road)] for r in grid.head(100).itertuples()]
        event = picker(lat=lat,lon=lon,year=yr,points=points,roads=roads,key="pg_map",default=None)
        if isinstance(event,dict) and event.get("id")!=s.get("pg_last"):
            s.pg_last = event.get("id")
            if -35.1<=event["lat"]<=-10.4 and 105.6<=event["lon"]<=129.1:
                s.pg_pending = (round(event["lat"],6),round(event["lon"],6))
                st.rerun()
        st.caption("Dots show earlier reports. Labels identify the most reported road in a grid cell. A pin can fall off the road network.")
    if day.year==2026:
        st.warning("2026 is outside the evaluation period. This scenario uses January–September 2025 history.")
    if unknown:
        st.caption("The fallback excludes clock features. Only 224 test records had an unknown time.")
    choices = [RF,GB] if mode=="Compare both" else [mode]
    results = [engine.run(name,day,minute,lat,lon) for name in choices]
    tools = st.container(horizontal=True, vertical_alignment="center")
    if tools.button("Save for comparison",help="Keep this scenario in this tab and change any input to see the difference."):
        scores = {r["model"]:r["score"] for r in results}
        for other in (RF,GB):
            if other not in scores:
                scores[other] = engine.run(other,day,minute,lat,lon)["score"]
        s.pg_saved = dict(date=day.isoformat(), time=None if unknown else clock.strftime("%H:%M"),
                          latitude=lat, longitude=lon, scores=scores)
    if "pg_saved" in s and tools.button("Clear comparison"):
        del s.pg_saved
        st.rerun()
    saved = s.get("pg_saved")
    if saved:
        st.caption(f"Saved · {saved['date']} · {saved['time'] or 'Unknown time'} · "
                   f"{saved['latitude']:.5f}, {saved['longitude']:.5f} · Change one input to compare.")
    else:
        tools.caption("Save this scenario, then change the time or move the pin.")
    for col,res in zip(st.columns(len(results)),results):
        with col:
            score_panel(res,saved)
    if RF in choices:
        near,dist,n250,n1000 = results[0]["history"]
        closest = f"{dist:,.1f} m" if dist<2000 else "at least 2 km"
        st.caption(f"Forest inputs · Jan–Sep {yr} · {n250:,} report{'s' if n250!=1 else ''} within 250 m · {n1000:,} within 1 km · Nearest prior intersection report {closest}.")
        if not n1000:
            st.warning("No earlier reports within 1 km. Verify the pin location before interpreting the score.")
    st.caption("Scores are uncalibrated and conditional on a reported crash. They do not measure the chance of crashing on a trip. Each model uses its own 2024 validation cutoff.")
    st.subheader("What moved the score?")
    st.caption("Green raises the score and orange lowers it. Contributions are in percentage points (pp) relative to each model’s own reference.")
    span=max(0.6,160*max(abs(x) for r in results for x in r["parts"].values()))
    for col,res in zip(st.columns(len(results)),results):
        with col:
            explanation(res,span)
    st.subheader("Same location across 24 hours")
    st.caption("Each point uses the known-time model at the start of that hour. The entered time is marked separately when known.")
    fig=go.Figure()
    for r in results:
        model=r["model"]
        fig.add_scatter(x=list(range(24)),y=r["hours"],mode="lines+markers",name=model,
                        line=dict(width=2.5,color=COLOURS[model]),
                        hovertemplate="%{x}:00 · %{y:.2%}<extra>"+model+"</extra>")
        if minute is not None:
            fig.add_scatter(x=[minute/60],y=[r["score"]],mode="markers",name=model,
                            marker=dict(size=13,color=COLOURS[model],line=dict(width=2,color="white")),
                            showlegend=False,hovertemplate=clock.strftime("%H:%M")+" · %{y:.2%}<extra>"+model+"</extra>")
    fig.update_layout(height=300,margin=dict(l=0,r=12,b=4,t=42),legend=dict(orientation="h",y=1.2),
                      yaxis=dict(tickformat=".1%",rangemode="tozero"),xaxis=dict(tickmode="array",
                      tickvals=list(range(0,24,2)),ticktext=[f"{h:02}:00" for h in range(0,24,2)]))
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False})
    with st.expander("How the live explanation works"):
        st.write("Each explanation evaluates every combination of feature groups against 64 training records. The weighted average of each group's marginal changes gives its grouped Shapley contribution. The reference and contributions add up to the displayed score. These associations cannot establish causes.")
        st.write("Place and history keeps coordinates together with prior crash counts and proximity to prior intersection reports. Gradient boosting uses coordinates alone for place. Case dates are limited to the two years with prior history after the forest training window.")
        st.write("The map uses a local coordinate projection. Grid labels use the 2024–25 shortlist for navigation only. Distances use the original coordinates. These demonstrations are unsuitable for routing or emergency decisions.")
    export=dict(date=day.isoformat(),time=None if unknown else clock.strftime("%H:%M"),latitude=lat,longitude=lon,
                saved_comparison=saved,history_year=yr,history_order=["prior_junction_50m","junction_distance_metres_capped_2000",
                "reports_250m","reports_1km"],hour_order="00:00 through 23:00 local time",
                outcome="Fatal or Hospital conditional on a reported crash",results=results)
    st.download_button("Export scenario as JSON",json.dumps(export,indent=2,allow_nan=False),
                       "wa_road_scenario.json","application/json")
