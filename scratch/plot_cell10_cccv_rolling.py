import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = "results/mscc/joule_mj1_stage_a_closed_loop/cell_10_rolling_cccv"
OUT  = f"{BASE}/cell_10_cccv_rolling_capacity.png"

INK, MUT, RED, GRID = "#0b0b0b", "#52514e", "#d62728", "#d8d4cc"

# --- real measured dots (RPT100-500) ---
real = {}
for rpt in [100, 200, 300, 400, 500]:
    d = json.load(open(f"data/LG_MJ1/observations/cell_10/rpt_{rpt}/report.json"))
    real[rpt] = d["endpoint_capacity_ah"]

# --- interval reports (M1/M2/M3) ---
segs = []
for d in sorted(glob.glob(f"{BASE}/cell_10_rpt_*")):
    r = json.load(open(os.path.join(d, "cccv_interval_report.json")))
    m1, m2, m3 = r["m1_gate"], r["m2_probes"], r["m3_terminal"]
    x = np.linspace(r["start_rpt_cycle"], r["end_rpt_cycle"], len(m2["capacities_ah"]))
    segs.append(dict(
        start=r["start_rpt_cycle"], end=r["end_rpt_cycle"], code=r["protocol_history"],
        qs0=m1["q_sim_ah"], qo0=m1["q_obs_ah"], e0=m1["e0_mAh"],
        x=x, cap=np.array(m2["capacities_ah"]),
        qs1=m3["q_sim_ah"], qo1=m3["q_obs_ah"], e100=m3["e100_mAh"],
    ))
segs.sort(key=lambda s: s["start"])

fig, ax = plt.subplots(figsize=(9.8, 6.2), dpi=150)

# real dots
rpts = sorted(real)
ax.plot(rpts, [real[k] for k in rpts], color=INK, lw=1.0, ls=(0, (3, 3)), alpha=0.35, zorder=2)
ax.scatter(rpts, [real[k] for k in rpts], s=62, c=INK, marker="o", zorder=4,
           linewidths=0.8, edgecolors="white", label="Measured (RPT capacity)")

# sim red segments: M1 anchor -> M2 101 probes -> M3 endpoint
for s in segs:
    xs = [s["start"]] + list(s["x"]) + [s["end"]]
    ys = [s["qs0"]] + list(s["cap"]) + [s["qs1"]]
    ax.plot(xs, ys, color=RED, lw=1.9, zorder=3, solid_capstyle="round")
    ax.annotate(f"RPT{s['start']}", xy=(s["start"], s["qs0"]), xytext=(-4, 8),
                textcoords="offset points", fontsize=8, color=RED, fontweight="bold",
                ha="right", va="bottom")
    ax.annotate(f"M3 {s['e100']:+.1f} mAh", xy=(s["end"], s["qs1"]), xytext=(5, -10),
                textcoords="offset points", fontsize=8, color=RED, ha="left", va="top")

ax.set_xlabel("RPT cycle")
ax.set_ylabel("Discharge capacity (Ah)")
ax.set_title("Cell 10 (DMDMM) — CCCV Stage A closed loop: M1 anchor → M2 100-cycle forward → M3 endpoint check",
             loc="left", fontsize=11.5, pad=24)
ax.set_xticks([100, 200, 300, 400, 500])
ax.set_xlim(90, 515)
ax.grid(color=GRID, lw=0.6, alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color(MUT)

handles = [Line2D([], [], color=INK, marker="o", ms=7, lw=0, mfc=INK, mec="white",
                  label="Measured capacity (RPT100–500)"),
           Line2D([], [], color=RED, lw=1.9, label="CCCV twin forward (M1 anchor + M2 probes + M3 endpoint)")]
ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5)

# result banner
e0s = [s["e0"] for s in segs]; e100s = [s["e100"] for s in segs]
banner = (f"M1 anchor 3/3 within ±5 mAh (e0 {min(e0s):+.2f}…{max(e0s):+.2f})   ·   "
          f"M2 3/3 strict monotonic   ·   M3 3/3 OUTSIDE ±5 mAh (e100 {min(e100s):+.1f}…{max(e100s):+.1f}, "
          f"systematic over-prediction)   ·   RPT100 start unsupported by contract")
fig.text(0.125, 0.965, banner, fontsize=8.5, color=MUT, ha="left", va="top")

fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT, dpi=150)
print("saved", OUT)
