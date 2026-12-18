"""Interactive diagnostics for Notebooks 11 to 13. All inputs are local."""
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1] / "data" / "processed"
GREEN, NAVY, RUST, GREY = "#087564", "#183541", "#BA542A", "#67808B"


def data(name, area="severity_lab"):
    return pd.read_csv(ROOT / area / (name + ".csv"))


def ranking(chart, metrics):
    st.write("Would the random forest find more serious outcomes at the same review workload?")
    measures = data("backtest").set_index("Model")
    gap = data("intervals").iloc[0]
    st.caption("2025 retrospective comparison · F/H means Fatal or Hospital · AP means average precision")
    curves = data("review_curve").set_index("Reviewed")
    k = st.select_slider("Reports reviewed", options=[250,500,1000,1500,2000,2736,3500,5000,7500,10000],
                         value=2736,format_func=lambda x:f"{x:,}")
    totals = int(measures.loc["Selected", "TP"] + measures.loc["Selected", "FN"])
    a, b = int(curves.at[k, "Saved 06"]), int(curves.at[k, "Selected"])
    metrics([("Original detections",f"{a:,}"),("RF detections",f"{b:,}"),
             ("Net change",f"{b-a:+,}"),("RF recall",f"{b/totals:.1%}")])
    st.caption(f"The forest misses {totals-b:,} of {totals:,} F/H crashes and flags {k-b:,} other reports at this budget.")
    fig = go.Figure()
    for label, name, colour in [("Saved 06","Original boosting",GREY),("Selected","Random forest",GREEN)]:
        x = curves.index
        fig.add_scatter(x=x,y=curves[label],mode="lines",name=name,line=dict(color=colour,width=3))
        fig.add_scatter(x=[k],y=[curves.at[k, label]],mode="markers",marker=dict(size=10,color=colour),
                        showlegend=False,name=name)
    fig.add_vline(x=k,line_dash="dot",line_color=NAVY)
    fig.update_layout(xaxis_title="Reports reviewed in descending score order",yaxis_title="F/H cases detected",
                      legend=dict(orientation="h",y=1.13),hovermode="x unified")
    chart(fig,350)
    st.subheader("What changed at the original workload?")
    st.caption("Fixed comparison · 2,736 reviews in each row. The slider above changes only the chart and headline results.")
    measures.index=["Original boosting","Updated training window","Boosting + spatial history","Random forest + spatial history"]
    st.dataframe(measures[["AP","ROC_AUC","TP","FP","FN","Precision","Recall"]].round(4),width="stretch")
    st.info(f"The forest's AP change versus the original is {gap.AP_change:+.4f}. The paired week bootstrap interval "
            f"({gap.Lower_95:+.5f} to {gap.Upper_95:+.5f}) includes zero. The evidence for a persistent gain is inconclusive.")
    st.dataframe(data("subgroups")[["Group","FH","Old_TP","New_TP","Gained","Lost","Net"]],hide_index=True,width="stretch")
    st.caption("Intersection detections fell by three. Time and location groups overlap. ML Playground runs both models with custom inputs.")
    with st.expander("How the forest was chosen"):
        st.write("Two forward validation years, 2023 and 2024, each receive half the weight. The selected RF-30 has 120 trees and at least 30 training rows per leaf. All candidates use spatial history.")
        st.dataframe(data("validation").round(5), hide_index=True,width="stretch")
        st.caption("The 2024 threshold and the fixed review budget are separate decision rules.")
        st.dataframe(data("policy").round(4), hide_index=True,width="stretch")


def explain(chart,metrics):
    st.write("Inspect how a real 2025 report moved from a reference score to the random forest's score.")
    st.caption("96 precomputed examples · Model selected in Notebook 11 · Review list of 2,736 reports")
    examples = data("explanations")
    a,b,c = st.columns(3)
    route = a.selectbox("Time availability",["Recorded","Unknown"])
    result = b.selectbox("Review outcome",["Detected","Missed","False alarm","Correct negative"])
    subset = examples[(examples.Time==route)&(examples.Outcome==result)]
    names = list(subset.Example)
    middle = (subset.Score-subset.Score.median()).abs().idxmin()
    pick = c.selectbox("Example", names, index=names.index(subset.loc[middle,"Example"]))
    row = subset.set_index("Example").loc[pick]
    metrics([("Reference score",f"{row.Reference:.2%}"),("Model score",f"{row.Score:.2%}"),
             ("Actual F/H","Yes" if result in ["Detected","Missed"] else "No"),
             ("Flagged","Yes" if result in ["Detected","False alarm"] else "No")])
    parts = row[["Place and history","Time of day","Weekday","Season"]].dropna().astype(float)*100
    fig = go.Figure(go.Bar(x=parts.to_numpy(),y=list(parts.index),orientation="h",
        marker_color=[GREEN if v >=0 else RUST for v in parts],
        text=[f"{v:+.2f} pp" for v in parts],textposition="outside",cliponaxis=False,
        hovertemplate="%{y} · %{x:+.3f} pp<extra></extra>"))
    span = max(abs(parts).max(),1)*1.42
    fig.update_xaxes(range=[-span,span],zeroline=True,zerolinecolor=NAVY,title="Change in score (percentage points)")
    fig.update_yaxes(autorange="reversed")
    chart(fig,270)
    st.caption("Green raises the score and orange lowers it. Each contribution averages all orders of adding groups, using 64 training reports as the background. Unknown times use a separate model without clock features.")
    st.info("Each category has 12 examples per time route. The gallery is deliberately balanced. Use Model comparison for population metrics. A contribution cannot establish the cause of an injury.")
    st.subheader("Which inputs affect the overall ranking?")
    perm = data("permutation")
    st.dataframe(perm.round(5),hide_index=True,width="stretch")
    st.caption("Mean AP loss over five shuffles. Place and history move together. A negative value means the shuffled ranking performed better on average.")


def hotspots(chart,metrics):
    st.write("Did a Poisson count model improve the hotspot shortlist?")
    st.caption("2025 replay · Same 27,918 projected crashes for each method · One full year skipped")
    tab = data("capture","hotspot_lab")
    budget=st.select_slider("Cells reviewed",options=sorted(tab.Cells.unique().tolist()),value=100)
    vals=tab[tab.Cells==budget].set_index("Method")
    metrics([("Two-year mean",f"{int(vals.loc['Two-year mean','Captured']):,}"),
             ("Poisson",f"{int(vals.loc['Poisson','Captured']):,}"),
             ("Difference",f"{int(vals.loc['Poisson','Difference']):+,}")])
    fig=go.Figure()
    for method,colour in [("Poisson",RUST),("Latest",GREY)]:
        part=tab[tab.Method==method]
        fig.add_scatter(x=part.Cells,y=part.Difference,name=method,mode="lines+markers",line=dict(color=colour,width=3))
    fig.add_hline(y=0,line_color=NAVY)
    fig.add_vline(x=budget,line_dash="dot",line_color=GREEN)
    fig.update_layout(xaxis_title="Cells reviewed",yaxis_title="Crashes captured above or below the two-year mean",
                      hovermode="x unified",legend=dict(orientation="h",y=1.12))
    chart(fig,320)
    st.info("The two-year mean captured more reports at all seven budgets. Only one learned replay was feasible. The main map retains the two-year mean.")
    st.subheader("2027 planning lists · Top 100")
    st.caption("80 shared cells and 20 unique to each list. The 2027 outcomes remain unknown. A blank Poisson rank indicates no 2025 reports for that cell.")
    comp=data("hotspot_comparison_2027","hotspot_lab")
    choice=st.radio("Show cells",["Mean only","Poisson only","Both"],horizontal=True)
    chosen=comp[comp.Status==choice].sort_values("Poisson_rank" if choice=="Poisson only" else "RANK")
    view=chosen[["CELL_ID","MOST_RECORDED_ROAD","RANK","Poisson_rank","MEAN_ANNUAL_COUNT","Poisson"]].copy()
    view.columns=["Cell","Road label","Mean rank","Poisson rank","Annual mean","Poisson estimate"]
    view["Poisson rank"]=view["Poisson rank"].astype("Int64")
    st.dataframe(view.round(2),hide_index=True,width="stretch")
    st.download_button("Export current shortlist",view.to_csv(index=False),"shortlist.csv","text/csv")
