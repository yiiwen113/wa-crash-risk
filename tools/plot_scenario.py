"""Generate the README figure from the same model exports as the dashboard."""
from datetime import date
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard_ml"))
from inference import Engine, RF, GB


def main():
    snapshot = json.loads((ROOT / "dashboard_ml/dashboard_data.json").read_text())
    engine = Engine(snapshot)
    lon, lat = snapshot["grid"][0][5:7]
    models = [(RF, "#077862"), (GB, "#385CAC")]
    scores = {m: np.array(engine.run(m, date(2025,6,20), 960, lat, lon)["hours"]) for m, _ in models}
    ink, muted = "#102F3B", "#4D6875"
    fig, ax = plt.subplots(figsize=(11,4.8), facecolor="#F5F9F9")
    fig.subplots_adjust(left=.065,right=.945,top=.72,bottom=.18)
    fig.text(.035,.905,"WA ROAD    /    SEVERITY MODELLING                                          PERTH     •     20 JUN 2025",
             size=10, weight="bold",color="#087565")
    fig.text(.035,.79,"How does the score change when only the hour changes?",
             color=ink, size=17,weight="bold")
    ax.set_facecolor("#F5F9F9")
    for h in (3,16):
        ax.axvline(h,color="#B1C4CA",ls="--",lw=1)
    for name,colour in models:
        vals=scores[name]
        ax.plot(range(24), vals, color=colour, lw=2.3, marker="o", ms=3, label=name)
        for h in (3,16):
            ax.scatter(h,vals[h],color=colour,s=64,ec="white",lw=1.4,zorder=4)
            above = name==RF
            ax.annotate(f"{vals[h]:.2%}", (h,vals[h]), xytext=(0,10 if above else -17),
                        textcoords="offset points", color=colour,weight="bold",ha="center",size=10)
    ax.set(ylim=(0,.101),xlim=(-.25,23.25),yticks=np.arange(0,.11,.025),
           xticks=[0,3,6,9,12,16,19,23],xticklabels=[f"{h:02}:00" for h in [0,3,6,9,12,16,19,23]])
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    ax.tick_params(colors=muted,length=0,labelsize=9,pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color="#D9E5E5")
    ax.legend(loc="upper right",frameon=False,ncol=2,labelcolor=ink,fontsize=10)
    fig.text(.035,.04,"William St grid centre   /   Uncalibrated Fatal or Hospital scores conditional on a reported crash.",color=muted,size=10)
    fig.savefig(ROOT/"docs/hourly-scores.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
