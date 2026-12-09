#!/usr/bin/env python3
"""Generate Figure: compression-baselines.pdf (1:1 IEEEtran two-column 7.14 x 2.42 in)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "docs/experiments"
DOC = ROOT / "figures"

p5 = json.loads((EXP / "tmc-phase5-compression-baselines.json").read_text())
p5b = json.loads((EXP / "tmc-phase5b-extended-baselines.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.3,
    "axes.titlesize": 7.7,
    "axes.labelsize": 7.3,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.6,
    "legend.fontsize": 6.1,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(1, 3, figsize=(7.14, 2.42), layout="constrained")

# =========================================================================
# Panel (a): Fire-64 100 kbit/s Latency vs. Wire Bytes Pareto Frontier
# =========================================================================
ax = axes[0]
f5_100 = p5["fire_64"]["regimes"]["rate_100000"]
f5b_100 = p5b["fire_64_ext"]["regimes"]["rate_100000"]

# (name, rec, color, marker, size, xytext_pts, label, use_arrow)
points = [
    ("TileNIC-JPEG-Q75", f5_100["TileNIC-JPEG-Q75"], "#1b7837", "*", 95, (7, -11), "TileNIC-JPEG (32/1)", False),
    ("Saliency-SR-JPEG", f5b_100["Saliency-SR-JPEG-Q75"], "#e19943", "^", 44, (7, -9), "Saliency-JPEG\n(32/1)", False),
    ("Std-WebP-Q75", f5b_100["Std-WebP-Q75"], "#24689c", "s", 40, (7, -3), "WebP (31/1)", False),
    ("Prog-JPEG-Q75", f5_100["Prog-JPEG-Q75"], "#7c6fb0", "D", 38, (-4, 15), "Prog-JPEG\n(30/1)", True),
    ("DDS-2Round-40ms", f5b_100["DDS-2Round-40ms"], "#c0392b", "v", 44, (-16, 29), "DDS-2R (30/1)", True),
    ("Std-JPEG-Q75", f5_100["Std-JPEG-Q75"], "#555555", "X", 44, (-20, 42), "Std-JPEG (30/0)", True),
    ("AccMPEG-ROI-64", f5_100["AccMPEG-ROI-K64"], "#8c564b", "P", 42, (6, 15), "AccMPEG\n(30/0)", True),
    ("Raw-TileNIC", f5_100["Raw-TileNIC"], "#d95f02", "o", 42, (6, -15), "Raw-TileNIC\n(32/1)", False),
    ("Saliency-SR-Raw", f5b_100["Saliency-SR-Raw"], "#bcbd22", "<", 42, (6, -15), "Saliency-Raw\n(31/0)", False),
    ("Raw-Full", f5_100["Raw-Full"], "#333333", "h", 40, (-48, -14), "Raw-Full\n(30/0)", False),
]

traj_x = [
    f5_100["Raw-Full"]["pos_wire_bytes_mean"] / 1000.0,
    f5_100["Raw-TileNIC"]["pos_wire_bytes_mean"] / 1000.0,
    f5_100["TileNIC-JPEG-Q75"]["pos_wire_bytes_mean"] / 1000.0,
]
traj_y = [
    f5_100["Raw-Full"]["j20_mean_ms"],
    f5_100["Raw-TileNIC"]["j20_mean_ms"],
    f5_100["TileNIC-JPEG-Q75"]["j20_mean_ms"],
]
ax.plot(traj_x, traj_y, linestyle="--", linewidth=1.0, color="#1b7837", alpha=0.55, zorder=1)

for name, rec, col, mk, sz, (dx, dy), lbl, use_arrow in points:
    x = rec["pos_wire_bytes_mean"] / 1000.0
    y = rec["j20_mean_ms"]
    ax.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="#111111", linewidths=0.5, zorder=4)
    weight = "bold" if name == "TileNIC-JPEG-Q75" else "normal"
    ap = dict(arrowstyle="-", color="#777777", lw=0.45, shrinkA=1, shrinkB=2.5) if use_arrow else None
    ax.annotate(
        lbl,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=5.45,
        fontweight=weight,
        color="#111111" if name != "TileNIC-JPEG-Q75" else "#125c28",
        linespacing=0.95,
        arrowprops=ap,
        zorder=5,
    )

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1.75, 290)
ax.set_ylim(145, 31000)
ax.set_xlabel("Positive-frame wire bytes (kB, log)")
ax.set_ylabel(r"$J(20\,\mathrm{s})$ latency (ms, log)")
ax.set_title("(a) Fire-64 Pareto at 100 kbit/s", fontweight="bold", pad=4)
ax.grid(True, which="major", linestyle=":", linewidth=0.55, color="#cccccc")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# =========================================================================
# Panel (b): Bursty Loss Resilience (Fire-64, 500 kbit/s + 10% GE Loss)
# =========================================================================
ax = axes[1]
f5_ge = p5["fire_64"]["regimes"]["rate_500000_ge10"]
f5b_ge = p5b["fire_64_ext"]["regimes"]["rate_500000_ge10"]

b_labels = ["Std\nJPEG", "WebP\nQ75", "Prog\nJPEG", "TileNIC\nJPEG", "Raw\nTileNIC"]
udp_vals = [
    f5_ge["Std-JPEG-Q75-UDP"]["j20_mean_ms"],
    f5b_ge["Std-WebP-Q75-UDP"]["j20_mean_ms"],
    f5_ge["Prog-JPEG-Q75-UDP"]["j20_mean_ms"],
    f5_ge["TileNIC-JPEG-Q75-UDP"]["j20_mean_ms"],
    np.nan,
]
udp_tps = [
    f5_ge["Std-JPEG-Q75-UDP"]["tp"],
    f5b_ge["Std-WebP-Q75-UDP"]["tp"],
    f5_ge["Prog-JPEG-Q75-UDP"]["tp"],
    f5_ge["TileNIC-JPEG-Q75-UDP"]["tp"],
    None,
]
arq_vals = [
    f5_ge["Std-JPEG-Q75-HoL-ARQ"]["j20_mean_ms"],
    f5b_ge["Std-WebP-Q75-HoL-ARQ"]["j20_mean_ms"],
    f5_ge["Prog-JPEG-Q75-HoL-ARQ"]["j20_mean_ms"],
    f5_ge["TileNIC-JPEG-Q75-SR-OOO"]["j20_mean_ms"],
    f5_ge["Raw-TileNIC-SR-OOO"]["j20_mean_ms"],
]
arq_tps = [
    f5_ge["Std-JPEG-Q75-HoL-ARQ"]["tp"],
    f5b_ge["Std-WebP-Q75-HoL-ARQ"]["tp"],
    f5_ge["Prog-JPEG-Q75-HoL-ARQ"]["tp"],
    f5_ge["TileNIC-JPEG-Q75-SR-OOO"]["tp"],
    f5_ge["Raw-TileNIC-SR-OOO"]["tp"],
]

x_pos = np.arange(len(b_labels)) * 1.15
w = 0.40
for i in range(len(b_labels)):
    if not np.isnan(udp_vals[i]):
        col = "#1b7837" if i == 3 else "#c95b42"
        ax.bar(x_pos[i] - w / 2, udp_vals[i], width=w, color=col, edgecolor="#111111", linewidth=0.5, zorder=3)
        x_txt = x_pos[i] - w / 2 - (0.08 if i == 3 else 0.0)
        ax.text(x_txt, udp_vals[i] + 130, f"{udp_tps[i]}/32", ha="center", va="bottom", fontsize=5.2,
                fontweight="bold" if i == 3 else "normal", color="#125c28" if i == 3 else "#7a2312")
    x_arq = x_pos[i] + w / 2 if not np.isnan(udp_vals[i]) else x_pos[i]
    col_arq = "#378977" if i >= 3 else "#4c78a8"
    ax.bar(x_arq, arq_vals[i], width=w, color=col_arq, edgecolor="#111111", linewidth=0.5, hatch="//", zorder=3)
    x_txt2 = x_arq + (0.06 if i == 3 else 0.0)
    ax.text(x_txt2, arq_vals[i] + 130, f"{arq_tps[i]}/32", ha="center", va="bottom", fontsize=5.2,
            fontweight="bold" if i == 4 else "normal", color="#111111")

ax.set_xticks(x_pos)
ax.set_xticklabels(b_labels, fontsize=5.9)
ax.set_ylim(0, 7450)
ax.set_ylabel(r"$J(20\,\mathrm{s})$ latency (ms)")
ax.set_title("(b) Fire-64: 500k + 10% Loss", fontweight="bold", pad=4)
ax.grid(True, axis="y", linestyle=":", linewidth=0.55, color="#cccccc")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
leg_handles = [
    Patch(facecolor="#c95b42", edgecolor="#111111", lw=0.5, label="UDP (coupled)"),
    Patch(facecolor="#1b7837", edgecolor="#111111", lw=0.5, label="UDP (TileNIC)"),
    Patch(facecolor="#4c78a8", edgecolor="#111111", lw=0.5, hatch="//", label="HoL-ARQ"),
    Patch(facecolor="#378977", edgecolor="#111111", lw=0.5, hatch="//", label="SR-OOO"),
]
ax.legend(handles=leg_handles, loc="upper right", frameon=True, framealpha=0.92, handlelength=1.1, borderpad=0.3, labelspacing=0.2)

# =========================================================================
# Panel (c): Obs-62 Global-Context Boundary at 500 kbit/s
# =========================================================================
ax = axes[2]
o5_500 = p5["obstacle_62"]["regimes"]["rate_500000"]
o5b_500 = p5b["obstacle_62_ext"]["regimes"]["rate_500000"]

obs_items = [
    ("WebP-Q75", o5b_500["Std-WebP-Q75"], "#24689c"),
    ("Prog-JPEG*", o5_500["Prog-JPEG-Q75"], "#7c6fb0"),
    ("TileNIC-JPEG*", o5_500["TileNIC-JPEG-Q75"], "#378977"),
    ("Saliency-JPEG*", o5b_500["Saliency-SR-JPEG-Q75"], "#e19943"),
    ("Raw-TileNIC", o5_500["Raw-TileNIC"], "#d95f02"),
    ("Std-JPEG", o5_500["Std-JPEG-Q75"], "#555555"),
    ("DDS-2R-40", o5b_500["DDS-2Round-40ms"], "#c0392b"),
    ("AccMPEG-64", o5_500["AccMPEG-ROI-K64"], "#8c564b"),
]
y_pos = np.arange(len(obs_items))[::-1]
for yp, (lbl, rec, col) in zip(y_pos, obs_items):
    val = rec["j20_mean_ms"] / 1000.0
    tp, fp = rec["tp"], rec["fp"]
    ax.barh(yp, val, height=0.66, color=col, edgecolor="#111111", linewidth=0.5, zorder=3)
    badge = f" {tp}/{fp}"
    ax.text(val + 0.22, yp, badge, va="center", ha="left", fontsize=5.7,
            fontweight="bold" if fp <= 3 and tp >= 24 else "normal",
            color="#a61c1c" if fp > 3 else "#111111")

ax.set_yticks(y_pos)
ax.set_yticklabels([it[0] for it in obs_items], fontsize=6.0)
ax.set_xlim(0, 18.0)
ax.set_xlabel(r"$J(20\,\mathrm{s})$ latency (s); label = TP/FP")
ax.set_title("(c) Obs-62 at 500 kbit/s", fontweight="bold", pad=4)
ax.grid(True, axis="x", linestyle=":", linewidth=0.55, color="#cccccc")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.text(17.7, 7.05, "*FP > 3/31\n budget", ha="right", va="top", fontsize=5.4, color="#a61c1c", style="italic",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fff8f8", ec="#e0b4b4", lw=0.5))

fig.savefig(DOC / "compression-baselines.pdf")
fig.savefig(DOC / "compression-baselines.png", dpi=300)
plt.close(fig)
print("Saved updated", DOC / "compression-baselines.pdf")
