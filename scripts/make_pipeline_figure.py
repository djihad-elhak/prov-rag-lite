"""Draw the pipeline diagram used in the report (report/figures/pipeline.png)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TEXT, EDGE, FILL, ACCENT = "#191919", "#9aa4b2", "#f3f6fa", "#257de0"

STEPS = [
    ("FinQA subset", "80 questions\n(20 dev, 60 eval)"),
    ("Controlled context", "gold evidence +\ndistractors, n = 6"),
    ("Generation", "Qwen2.5-1.5B\nanswer + [P#] citations"),
    ("Claim extraction", "claims and\nquantity tuples"),
]
CHECKS = [
    ("Support (C1)", "cited passage\ncontains the value"),
    ("Influence (C2)", "leave-one-out +\nsubstitution test"),
    ("Verifier (C3)", "5 constraint families\nover the graph"),
]


def box(ax, x, y, w, h, title, sub, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=FILL, ec=ACCENT if accent else EDGE, lw=1.4 if accent else 1))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.5,
            fontweight="bold", color=TEXT)
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=7.5, color="#555555")


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1, color="#666666"))


fig, ax = plt.subplots(figsize=(9, 3.6), dpi=200)
ax.set_xlim(0, 10)
ax.set_ylim(-0.12, 3.95)
ax.axis("off")
w, h = 2.1, 1.0
xs = [0.1, 2.65, 5.2, 7.75]
for (t, s), x in zip(STEPS, xs):
    box(ax, x, 2.8, w, h, t, s)
for x0, x1 in itertools.pairwise(xs):
    arrow(ax, (x0 + w, 3.3), (x1, 3.3))
cx = [1.2, 3.95, 6.7]
for (t, s), x in zip(CHECKS, cx):
    box(ax, x, 1.35, w, h, t, s, accent=True)
    arrow(ax, (7.75 + w / 2, 2.8), (x + w / 2, 2.35))
box(ax, 2.6, 0.0, 4.8, 0.95, "PROV-O provenance graph  +  evaluation",
    "per (claim, passage): cited, supports, influence, verdict; C4 = C1 or C2 or C3\n"
    "scored against injected errors E1-E6", accent=False)
for x in cx:
    arrow(ax, (x + w / 2, 1.35), (5.0, 0.95))
fig.tight_layout()
fig.savefig("report/figures/pipeline.png")
