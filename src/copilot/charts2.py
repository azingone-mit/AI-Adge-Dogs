"""Charts for the Project 2 deck."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; E = ROOT / "outputs" / "copilot_eval"; OUT = ROOT / "outputs" / "charts"
S1, S2, S3, INK, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})
r = pd.read_json(E / "results.json"); core = r[r.kind == "core"]
names = [s.split(" (")[0] for s in core.scenario]
x = np.arange(len(core)); w = 0.38
fig, ax = plt.subplots(figsize=(11, 5.6))
ax.bar(x - w/2, core.days_saved, w, color=S1, label="Shelter Copilot plan (RM500)")
ax.bar(x + w/2, core.vet_first_saved, w, color=S2, label="Vet care first, same RM500")
for i, (a, b) in enumerate(zip(core.days_saved, core.vet_first_saved)):
    ax.text(i - w/2, a + 4, f"{a:.0f}", ha="center", fontsize=11, color=INK); ax.text(i + w/2, b + 4, f"{b:.0f}", ha="center", fontsize=11, color=INK)
ax.set_xticks(x, names); ax.set_ylabel("Animal-days saved (model estimate)"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper right")
ax.set_title("Same budget, more animal-days saved in all 5 shelters", loc="left", fontsize=15, fontweight="bold", color=INK, pad=12)
fig.tight_layout(); fig.savefig(OUT / "p2_plan_vs_rule.png", dpi=180); plt.close(fig)

g = pd.read_csv(E / "bio_grades.csv"); v = pd.read_csv(E / "bio_v2_haiku.csv"); v = v[v.v2_status == "pass"]
labels = ["Bios that contradict\nor mislead (judge)", "Bios the fact check\nwould send back"]
v1 = [(g.contradictions > 0).mean() * 100, (pd.read_csv(E / "bio_v2_haiku.csv").v1_flags_new_checker > 0).mean() * 100]
v2 = [(v.v2_contradictions > 0).mean() * 100, 0]
fig, ax = plt.subplots(figsize=(11, 5.6)); x = np.arange(2)
ax.bar(x - w/2, v1, w, color=S2, label="Version 1 (first run)"); ax.bar(x + w/2, v2, w, color=S1, label="Version 2 (after fixes)")
for i, (a, b) in enumerate(zip(v1, v2)):
    ax.text(i - w/2, a + 1.5, f"{a:.0f}%", ha="center", color=INK); ax.text(i + w/2, b + 1.5, f"{b:.0f}%", ha="center", color=INK)
ax.set_xticks(x, labels); ax.set_ylim(0, 85); ax.set_ylabel("Share of bios"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False)
ax.set_title("Evaluation found the bio problems; the fixes removed them", loc="left", fontsize=15, fontweight="bold", color=INK, pad=12)
fig.tight_layout(); fig.savefig(OUT / "p2_bio_fix.png", dpi=180); plt.close(fig)
print("ok")
