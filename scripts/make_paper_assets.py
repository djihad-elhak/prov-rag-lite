"""Figures (vector PDF) and booktabs tables for the compact paper report/main.tex.
Reads experiments/results/cpu_pilot/metrics.json and the run files under data/ (run times,
per-pair influence). Run from the repository root:
    python scripts/make_paper_assets.py
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from provrag.context.pipeline import load_contexts
from provrag.influence.pipeline import load_influence
from provrag.support.pipeline import load_claims
from provrag.utils.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "report" / "figures", ROOT / "report" / "tables"
STEM = "finqa_lite_v1_n6__Qwen2.5-1.5B-Instruct__v1"
GEN = ROOT / "data/interim/generations" / f"{STEM}.jsonl"
INFL = ROOT / "data/interim/influence" / f"{STEM}.influence.jsonl"
INJ = ROOT / "data/interim/influence" / f"{STEM}.injections.influence.jsonl"
CTX = ROOT / "data/interim/contexts/finqa_lite_v1_n6.jsonl"
CLAIMS = ROOT / "data/processed" / f"{STEM}.claims.jsonl"
M = json.loads((ROOT / "experiments/results/cpu_pilot/metrics.json").read_text(encoding="utf-8"))

# Validated categorical slots 1-4 (light surface), fixed order per configuration.
COL = {"C1": "#257de0", "C2": "#f47230", "C3": "#00b894", "C4": "#f2a600"}
NAME = {"C1": "C1 support", "C2": "C2 influence", "C3": "C3 verifier", "C4": "C4 hybrid"}
ERR = {"E1": "value", "E2": "period", "E3": "scale/unit", "E4": "entity/metric",
       "E5": "arithmetic", "E6": "citation"}
INK, INK2, GRID = "#1a1a1a", "#555555", "#e3e3e3"
COLW = 3.25  # inches, one column of the two-column layout

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": GRID, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, length=0)
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- figure: recall per type
def fig_recall() -> None:
    det = M["detection"]
    types = list(ERR)
    fig, ax = plt.subplots(figsize=(7.0, 1.85))
    w = 0.2
    for k, c in enumerate(NAME):
        xs = [i + (k - 1.5) * w for i in range(len(types))]
        ys = [100 * det[c].get(e, {}).get("recall", 0.0) for e in types]
        ax.bar(xs, ys, w * 0.9, color=COL[c], label=NAME[c], linewidth=0)
        for x, y in zip(xs, ys):
            ax.text(x, y + 2, f"{y:.0f}", ha="center", va="bottom", fontsize=5.5, color=INK2)
    n = M["records"]["eval_corrupted_by_type"]
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([f"{e} {ERR[e]}\n(n={n[e]})" for e in types], color=INK)
    ax.set_ylabel("Recall (%)", color=INK)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    style(ax)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2),
              handlelength=1.2, columnspacing=1.4, labelcolor=INK)
    fig.savefig(FIG / "recall_by_type.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- figure: influence (two panels)
def fig_influence() -> None:
    ctx = {c.context_id: c for c in load_contexts(CTX)}
    claims = {c.claim_id: c for c in load_claims(CLAIMS)}
    resp = {g["context_id"]: g["response"] for g in read_jsonl(GEN)}
    groups: dict[str, list[float]] = {}
    sub = {"first": [], "repeated": []}
    for r in load_influence(INFL):
        if ctx[r.context_id].split != "eval":
            continue
        for i in r.influences:
            c = claims.get(i.claim_id)
            if c is None or not c.checkable:
                continue
            g = ("gold" if ctx[r.context_id].passage(i.pid).is_gold else "distractor") + \
                (", cited" if i.cited else ", uncited")
            groups.setdefault(g, []).append(i.delta_claim)
        for s in r.substitutions:
            c = claims[s.claim_id]
            rep = s.quantity_raw in resp[r.context_id][: c.char_start]
            sub["repeated" if rep else "first"].append(s.delta_value)

    fig, (a, b) = plt.subplots(1, 2, figsize=(COLW, 1.55), gridspec_kw={"width_ratios": [1.7, 1]})
    order = ["gold, cited", "distractor, cited", "gold, uncited", "distractor, uncited"][::-1]
    box = {"patch_artist": True, "widths": 0.55, "orientation": "horizontal",
           "boxprops": {"facecolor": "#d6e6f9", "edgecolor": "#257de0", "linewidth": 0.7},
           "medianprops": {"color": "#1a4f8f", "linewidth": 1.2},
           "whiskerprops": {"color": INK2, "linewidth": 0.6}, "capprops": {"color": INK2, "linewidth": 0.6},
           "flierprops": {"marker": "o", "markersize": 1.6, "markerfacecolor": "#257de0",
                          "markeredgecolor": "none", "alpha": 0.5}}
    a.boxplot([groups[g] for g in order], **box)
    a.set_yticks(range(1, len(order) + 1))
    a.set_yticklabels([f"{g} ({len(groups[g])})" for g in order], color=INK, fontsize=6.3)
    a.set_xscale("symlog", linthresh=1)
    a.set_xticks([0, 1, 10, 100])
    a.set_xticklabels(["0", "1", "10", "100"])
    a.axvline(M["calibration"]["influence_threshold"], color="#f47230", linewidth=0.7, linestyle="--")
    a.set_xlabel(r"Leave-one-out $\Delta$ (nats)", color=INK)
    a.set_title("(a) influence by passage", fontsize=7, color=INK, loc="left")
    style(a, "x")
    b.boxplot([sub["first"], sub["repeated"]][::-1], **box)
    b.set_yticks([1, 2])
    b.set_yticklabels([f"repeated ({len(sub['repeated'])})", f"first ({len(sub['first'])})"],
                      color=INK, fontsize=6.3)
    b.set_xscale("symlog", linthresh=1)
    b.set_xticks([0, 1, 10])
    b.set_xticklabels(["0", "1", "10"])
    b.axvline(M["calibration"]["influence_threshold"], color="#f47230", linewidth=0.7, linestyle="--")
    b.set_xlabel("Substitution drop (nats)", color=INK)
    b.set_title("(b) value mention", fontsize=7, color=INK, loc="left")
    style(b, "x")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "influence.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- tables
def pc(x: float) -> str:
    return f"{100 * x:.1f}"


def tab_detection() -> None:
    det, cost = M["detection"], M["cost"]
    cfgs = ("C1", "C2", "C3", "C4")
    best = {k: max(cfgs, key=lambda c, k=k: det[c]["overall"][k]) for k in ("precision", "recall", "f1")}
    rows = []
    for c in cfgs:
        o = det[c]["overall"]
        cells = []
        for k in ("precision", "recall", "f1"):
            v = pc(o[k]) if best[k] != c else rf"\textbf{{{pc(o[k])}}}"
            cells.append(rf"{v} \ci{{{pc(o[k + '_ci'][0])}}}{{{pc(o[k + '_ci'][1])}}}")
        rows.append(rf"{NAME[c]} & " + " & ".join(cells) + rf" & {cost[c]['forward_passes']:.0f} \\")
    head = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
            r"Detector & Precision & Recall & F1 & Passes \\", r"\midrule"]
    tail = [r"\bottomrule", r"\end{tabular}"]
    (TAB / "paper_detection.tex").write_text("\n".join(head + rows + tail) + "\n", encoding="utf-8")


def tab_rq1() -> dict[str, str]:
    r, s = M["rq1"], M["rq1"]["substitution"]
    n = r["pairs"]
    f = lambda k: f"{r[k]['count']} ({pc(r[k]['rate'])}\\%)"
    lines = [
        rf"Supports value & {f('both')} & {f('support_without_influence')} \\",
        rf"Does not support & {f('influence_without_support')} & {f('neither')} \\",
    ]
    head = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
            r"Cited passage & Influential ($\Delta\geq\tau$) & Not influential \\", r"\midrule"]
    tail = [r"\bottomrule", r"\end{tabular}"]
    (TAB / "paper_rq1.tex").write_text("\n".join(head + lines + tail) + "\n", encoding="utf-8")
    macros = {
        "RQpairs": str(n), "RQdis": pc(r["disagreement"]["rate"]),
        "RQdisLo": pc(r["disagreement"]["ci"][0]), "RQdisHi": pc(r["disagreement"]["ci"][1]),
        "RQswi": pc(r["support_without_influence"]["rate"]),
        "RQiws": pc(r["influence_without_support"]["rate"]),
        "SubFirstN": str(s["first_mention"]["pairs"]), "SubFirstMove": pc(s["first_mention"]["moves_rate"]),
        "SubFirstMed": f"{s['first_mention']['median_delta']:.1f}",
        "SubRepN": str(s["repeated"]["pairs"]), "SubRepMove": pc(s["repeated"]["moves_rate"]),
        "SubRepMed": f"{s['repeated']['median_delta']:.2f}",
    }
    return macros


def runtimes() -> dict[str, str]:
    gen = [x["seconds"] for x in read_jsonl(GEN)]
    gen_ok = [x for x in gen if x < 1000]  # one answer spans a machine sleep; excluded
    infl = list(read_jsonl(INFL))
    inj = list(read_jsonl(INJ))
    isec = [x["seconds"] for x in infl]
    jsec = [x["seconds"] for x in inj]
    rows = [
        ("Answer generation", f"{len(gen)}", "--", st.median(gen_ok), len(gen) * st.fmean(gen_ok)),
        ("Leave-one-out + subst.", f"{len(infl)}",
         f"{st.fmean([x['forward_passes'] for x in infl]):.1f}", st.median(isec), sum(isec)),
        ("Rescoring injected", f"{len(inj)}",
         f"{st.fmean([x['forward_passes'] for x in inj]):.1f}", st.median(jsec), sum(jsec)),
    ]
    lines = [rf"{a} & {b} & {c} & {d:.0f} & {e / 60:.0f} \\" for a, b, c, d, e in rows]
    total = sum(e for *_, e in rows) / 3600
    lines += [r"\midrule", r"Support, verifier, graph & 80 & 0 & $<$0.01 & $<$1 \\",
              rf"\textbf{{Total}} & & & & \textbf{{{total * 60:.0f}}} \\"]
    head = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
            (r"Stage & Answers & \makecell[r]{Passes/\\answer} & \makecell[r]{Median\\s/answer} & "
            r"\makecell[r]{Total\\min} \\"), r"\midrule"]
    tail = [r"\bottomrule", r"\end{tabular}"]
    (TAB / "paper_runtime.tex").write_text("\n".join(head + lines + tail) + "\n", encoding="utf-8")
    pass_s = sum(isec) / sum(x["forward_passes"] for x in infl)
    return {"TotalHours": f"{total:.1f}", "SecPerPass": f"{pass_s:.0f}",
            "GenMedian": f"{st.median(gen_ok):.0f}", "LooMedian": f"{M['cost']['C2']['seconds_per_answer']:.0f}"}


def numbers(extra: dict[str, str]) -> None:
    """LaTeX macros with every number quoted in the text, so prose and data cannot drift."""
    d, a, cal = M["detection"], M["answers"], M["calibration"]
    mac = {
        "NevalClean": str(M["records"]["eval_clean"]),
        "NevalCorr": str(M["records"]["eval"] - M["records"]["eval_clean"]),
        "AccEval": pc(a["eval"]["loose_accuracy"]), "ParseEval": pc(a["eval"]["parse_rate"]),
        "GoldEval": pc(a["eval"]["cites_gold_rate"]),
        "Tau": f"{cal['influence_threshold']:g}", "Kfac": f"{cal['arithmetic_abs_factor']:g}",
        "PrecCthree": pc(d["C3"]["overall"]["precision"]), "RecCfour": pc(d["C4"]["overall"]["recall"]),
        "PrecCfour": pc(d["C4"]["overall"]["precision"]),
        "RecCthreeEthree": pc(d["C3"]["E3"]["recall"]), "RecCthreeEfive": pc(d["C3"]["E5"]["recall"]),
        "RecConeEsix": pc(d["C1"]["E6"]["recall"]), "RecCthreeEsix": pc(d["C3"]["E6"]["recall"]),
        "RecCthreeEtwo": pc(d["C3"]["E2"]["recall"]), "RecCthreeEfour": pc(d["C3"]["E4"]["recall"]),
        "AbstClean": f"{100 * M['abstention']['clean']:.0f}",
        "MissCfour": str(d["C4"]["overall"]["fn"]),
        **extra,
    }
    body = "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in mac.items())
    (TAB / "paper_numbers.tex").write_text(body + "\n", encoding="utf-8")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    fig_recall()
    fig_influence()
    tab_detection()
    extra = tab_rq1()
    extra.update(runtimes())
    numbers(extra)
