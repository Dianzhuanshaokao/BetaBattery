import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.lines import Line2D

BASE = "results/mscc/joule_mj1_stage_a_closed_loop/intervals"
OUT  = "results/mscc/joule_mj1_stage_a_closed_loop/cccv_closed_loop_verification.png"

# ---- palette (validated dataviz reference, light mode) ----
INK      = "#0b0b0b"   # measured ground truth
MUT      = "#52514e"   # secondary text
BLUE     = "#2a78d6"   # twin forward sim (categorical slot 1)
GOOD     = "#0ca30c"   # pass (status good)
CRIT     = "#d03b3b"   # fail (status critical)
BAND     = "#e9e6e0"   # gate band fill
GRID     = "#d8d4cc"   # gridline

rows = []
for d in sorted(glob.glob(os.path.join(BASE, "*"))):
    if not os.path.isdir(d):
        continue
    rp = os.path.join(d, "cccv_interval_report.json")
    if not os.path.exists(rp):
        continue
    with open(rp) as f:
        r = json.load(f)
    m2 = r["m2_probes"]
    cap = np.array(m2["capacities_ah"])          # 101 probes, cycle 0..100
    x = np.linspace(r["start_rpt_cycle"], r["end_rpt_cycle"], len(cap))
    rows.append(dict(
        name=os.path.basename(d),
        cohort=r["roster_groups"][0],
        cell_id=r["cell_id"],
        start=r["start_rpt_cycle"],
        end=r["end_rpt_cycle"],
        code=r.get("protocol_code_by_cycle", {}).get(str(r["start_rpt_cycle"] + 1)),
        e0=r["m1_gate"]["e0_mAh"],
        qo0=r["m1_gate"]["q_obs_ah"],
        qs0=r["m1_gate"]["q_sim_ah"],
        e100=r["m3_terminal"]["e100_mAh"],
        qo1=r["m3_terminal"]["q_obs_ah"],
        qs1=r["m3_terminal"]["q_sim_ah"],
        joint=r["joint_m1_m2_m3_pass"],
        x=x, cap=cap,
    ))
rows.sort(key=lambda r: (r["start"], r["cell_id"]))
n = len(rows)
npass = sum(r["joint"] for r in rows)

# ---- figure ----
fig = plt.figure(figsize=(12.0, 12.0), dpi=150)
gs = gridspec.GridSpec(2, 1, height_ratios=[1.15, 0.85], hspace=0.13,
                       left=0.075, right=0.965, top=0.935, bottom=0.055)
axA = fig.add_subplot(gs[0])
axB = fig.add_subplot(gs[1])

# ================= Panel A: forward propagation =================
for r in rows:
    qo0, qo1 = r["qo0"]*1000, r["qo1"]*1000
    qs0, qs1 = r["qs0"]*1000, r["qs1"]*1000
    # measured ground-truth segment (start -> end RPT)
    axA.plot([r["start"], r["end"]], [qo0, qo1], color=INK, lw=1.1,
             ls=(0, (4, 3)), alpha=0.55, zorder=2)
    axA.plot([r["start"], r["end"]], [qo0, qo1], marker="s", ms=4.0,
             color=INK, lw=0, zorder=3)
    # twin forward trajectory (M2, 100 cycles)
    col = BLUE if r["joint"] else CRIT
    axA.plot(r["x"], r["cap"]*1000, color=col, lw=1.5, alpha=0.95, zorder=4)
    axA.plot([r["end"]], [qs1], marker="o", ms=5.0, mfc="white", mec=col,
             mew=1.4, lw=0, zorder=5)
    # label the fail cases only
    if not r["joint"]:
        axA.annotate(f"c{r['cell_id']:02d} {r['code']}  {r['e100']:+.1f} mAh",
                     xy=(r["end"], qs1), xytext=(6, 0), textcoords="offset points",
                     fontsize=8, color=CRIT, va="center", fontweight="bold")

axA.set_ylabel("Discharge capacity (mAh)")
axA.set_title("(a)  Closed-loop forward propagation — measured anchor vs twin trajectory",
              loc="left", fontsize=11, pad=8)
axA.set_xticks([200, 300, 400, 500])
axA.set_xlim(185, 515)
axA.xaxis.set_major_formatter(lambda v, p: f"{int(v)}")
axA.grid(axis="y", color=GRID, lw=0.6, alpha=0.7)
axA.grid(axis="x", color=GRID, lw=0.6, alpha=0.7, ls=(0, (1, 3)))
axA.spines[["top", "right"]].set_visible(False)
for s in ["left", "bottom"]:
    axA.spines[s].set_color(MUT)

handlesA = [
    Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 3)), marker="s", ms=4.5,
           label="Measured (RPT anchor + endpoint)"),
    Line2D([], [], color=BLUE, lw=1.5, label="Twin forward sim (M2, 100 cycles)"),
    Line2D([], [], color=BLUE, lw=0, marker="o", ms=6, mfc="white", mec=BLUE, mew=1.4,
           label="Sim endpoint (M3)"),
]
axA.legend(handles=handlesA, loc="upper right", frameon=False, fontsize=8.5,
           ncol=1)

# ================= Panel B: endpoint verification error =================
xpos = np.arange(n)
e100 = np.array([r["e100"] for r in rows])
cols = [GOOD if r["joint"] else CRIT for r in rows]
labels = [f"c{r['cell_id']:02d}\n{r['start']}–{r['end']}\n{r['code']}" for r in rows]

axB.axhspan(-5, 5, color=BAND, zorder=0)
axB.axhline(0, color=INK, lw=0.8, zorder=1)
axB.axhline(5, color=MUT, lw=0.6, ls=(0, (3, 3)), zorder=1)
axB.axhline(-5, color=MUT, lw=0.6, ls=(0, (3, 3)), zorder=1)

for i, (r, c, e) in enumerate(zip(rows, cols, e100)):
    axB.plot([xpos[i], xpos[i]], [0, e], color=c, lw=1.0, zorder=2)
    mk = "o" if r["joint"] else "X"
    axB.plot([xpos[i]], [e], marker=mk, ms=7 if r["joint"] else 9,
             mfc=c if r["joint"] else "white", mec=c, mew=1.5, lw=0, zorder=3)

axB.set_xticks(xpos)
axB.set_xticklabels(labels, fontsize=7.6)
axB.tick_params(axis="x", length=0)
axB.set_ylabel("Endpoint error  e$_{100}$  (sim − measured, mAh)")
axB.set_title(f"(b)  M3 endpoint verification — {npass}/{n} intervals inside ±5 mAh",
              loc="left", fontsize=11, pad=8)
axB.grid(axis="y", color=GRID, lw=0.6, alpha=0.7)
axB.spines[["top", "right"]].set_visible(False)
for s in ["left", "bottom"]:
    axB.spines[s].set_color(MUT)

axB.text(0.995, 0.955, "shaded = ±5 mAh M3 gate", transform=axB.transAxes,
         ha="right", va="top", fontsize=8, color=MUT, style="italic")

# pass/fail key (icon + label, so color is never the only cue)
pkey = [Line2D([], [], color=GOOD, marker="o", ms=7, lw=0, label="joint PASS"),
        Line2D([], [], color=CRIT, marker="X", ms=9, mec=CRIT, mfc="white", lw=0,
               label="joint FAIL")]
axB.legend(handles=pkey, loc="upper left", frameon=False, fontsize=8.5)

# ---- suptitle ----
fig.suptitle(
    "CCCV engine — Stage A closed-loop verification (Phase 3, 12 intervals, nominal two-stage CCCV)",
    fontsize=13, x=0.075, ha="left", fontweight="bold", y=0.975)
fig.text(0.075, 0.945,
         "M1 start anchoring (|e$_0$| < 5 mAh)  →  M2 100-cycle forward  →  M3 endpoint check (|e$_{100}$| < 5 mAh)   ·   "
         f"9/12 joint PASS, 3/12 FAIL (c12, c26, c60)",
         fontsize=9, color=MUT, ha="left")

fig.savefig(OUT, dpi=150, bbox_inches="tight")
print("saved", OUT)
print(f"intervals={n} pass={npass} fail={n-npass}")
for r in rows:
    print(f"  c{r['cell_id']:02d} {r['start']}->{r['end']} {r['code']} e0={r['e0']:+6.2f} e100={r['e100']:+7.2f} {'PASS' if r['joint'] else 'FAIL'}")
