import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SRC = "results/mscc/closed_loop_cell20_capacity_comparison/capacity_gap_comparison_summary.json"
OUT = "results/mscc/closed_loop_cell20_capacity_comparison/cell_20_rolling_capacity_comparison_redraw.png"

INK  = "#0b0b0b"   # measured dots
GRID = "#d8d4cc"
RED  = "#d62728"   # sim lines (user-requested red)

d = json.load(open(SRC))

# real measured aging trajectory (RPT 100..500)
real = d["real_trajectory"]
rpt_real = [100, 200, 300, 400, 500]
cap_real = [real[str(k)]["capacity_ah"] for k in rpt_real]

# sim rolling runs
runs = sorted(d["runs"], key=lambda r: r["start_rpt_cycle"])
linestyles = {100: "-", 200: (0, (6, 3)), 300: (0, (4, 2, 1, 2)), 400: (0, (1, 2))}

fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=150)

# --- real data: dot plot + faint aging connector ---
ax.plot(rpt_real, cap_real, color=INK, lw=1.0, ls=(0, (3, 3)), alpha=0.35, zorder=2)
ax.scatter(rpt_real, cap_real, s=58, c=INK, marker="o", zorder=4,
           linewidths=0.8, edgecolors="white", label="Measured (RPT capacity)")

# --- sim: red lines, one per rolling start point ---
for run in runs:
    st = run["start_rpt_cycle"]
    xs = [p["rpt_cycle"] for p in run["points"]]
    ys = [p["sim_twin_capacity_ah"] for p in run["points"]]
    ax.plot(xs, ys, color=RED, lw=1.8, ls=linestyles[st], zorder=3)
    # label the start point
    ax.annotate(f"RPT{st}",
                xy=(xs[0], ys[0]), xytext=(-3, 7), textcoords="offset points",
                fontsize=8, color=RED, fontweight="bold", ha="right", va="bottom")

ax.set_xlabel("RPT cycle")
ax.set_ylabel("Discharge capacity (Ah)")
ax.set_title("Cell 20 (DMHMD) — rolling closed-loop capacity comparison",
             loc="left", fontsize=12, pad=10)
ax.set_xticks([100, 200, 300, 400, 500])
ax.set_xlim(90, 510)
ax.grid(color=GRID, lw=0.6, alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#52514e")

# legend: measured + the four sim start points
handles = [Line2D([], [], color=INK, marker="o", ms=7, lw=0, mfc=INK,
                  mec="white", label="Measured capacity")]
for run in runs:
    st = run["start_rpt_cycle"]
    handles.append(Line2D([], [], color=RED, lw=1.8, ls=linestyles[st],
                          label=f"Twin sim from RPT{st}"))
ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5, ncol=2)

fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("saved", OUT)
