"""Tables (Markdown and LaTeX) and figures from a run folder (M6)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from provrag.schemas import ERROR_NAMES, ERROR_TYPES
from provrag.utils.io import read_jsonl

# Categorical slots 1-4 of the validated reference palette (light mode), in fixed order.
CONFIG_COLORS = {"C1": "#257de0", "C2": "#f47230", "C3": "#00b894", "C4": "#f2a600"}
CONFIG_NAMES = {"C1": "C1 citation-only", "C2": "C2 attribution-only",
                "C3": "C3 graph-only", "C4": "C4 hybrid"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def _md(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _esc(s: str) -> str:
    return s.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")


def _ci(o: dict[str, Any], k: str) -> str:
    return f"{_pct(o[k])} [{_pct(o[k + '_ci'][0])}, {_pct(o[k + '_ci'][1])}]"


def _tex(headers: list[str], rows: list[list[str]], caption: str, label: str) -> str:
    esc = _esc
    lines = [r"\begin{table}[ht]", r"\centering\small",
             r"\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}", r"\toprule",
             " & ".join(esc(h) for h in headers) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
              r"\end{table}"]
    return "\n".join(lines)


def tables(m: dict[str, Any]) -> dict[str, tuple[list[str], list[list[str]], str]]:
    t: dict[str, tuple[list[str], list[list[str]], str]] = {}
    a = m["answers"]
    t["answers"] = (
        ["Split", "Answers", "Parse rate %", "Loose accuracy %", "Cites gold %", "Cites distractor %"],
        [[s, str(a[s].get("n", 0)), _pct(a[s].get("parse_rate")), _pct(a[s].get("loose_accuracy")),
          _pct(a[s].get("cites_gold_rate")), _pct(a[s].get("cites_distractor_rate"))]
         for s in ("dev", "eval") if a.get(s)],
        f"Generated answers ({m.get('model') or 'model'}).",
    )
    det = m["detection"]
    rows = []
    for c in ("C1", "C2", "C3", "C4"):
        o = det[c]["overall"]
        rows.append([CONFIG_NAMES[c], _ci(o, "precision"), _ci(o, "recall"), _ci(o, "f1")])
    t["detection"] = (["Configuration", "Precision %", "Recall %", "F1 %"], rows,
                      "Error detection on the evaluation split (95% cluster-bootstrap intervals).")
    present = [e for e in ERROR_TYPES if m["records"]["eval_corrupted_by_type"].get(e)]
    t["recall_by_type"] = (
        ["Error type", "n"] + list(CONFIG_NAMES),
        [[f"{e} {ERROR_NAMES[e]}", str(m["records"]["eval_corrupted_by_type"][e])]
         + [_pct(det[c].get(e, {}).get("recall")) for c in CONFIG_NAMES] for e in present],
        "Recall (%) per injected error type.",
    )
    r = m["rq1"]
    t["rq1"] = (
        ["Category", "Count", "Rate %", "95% CI"],
        [[k.replace("_", " "), str(r[k]["count"]), _pct(r[k]["rate"]),
          f"[{_pct(r[k]['ci'][0])}, {_pct(r[k]['ci'][1])}]"]
         for k in ("both", "support_without_influence", "influence_without_support", "neither",
                   "disagreement")],
        (
            f"Support vs influence on the model's own (claim, cited passage) pairs "
            f"(n={r['pairs']}, threshold {m['calibration']['influence_threshold']})."
        ),
    )
    s = m["rq1"]["substitution"]
    t["substitution"] = (
        ["Value mention", "Pairs", "Moves rate %", "Median drop (nats)"],
        [[label, str(s[k]["pairs"]), _pct(s[k]["moves_rate"]), f"{s[k]['median_delta']:.2f}"]
         for label, k in (("first mention", "first_mention"), ("repeated in answer", "repeated"))
         if s.get(k) and s[k]["pairs"]]
        + [["all", str(s["pairs"]), _pct(s["moves_rate"]), f"{s['median_delta']:.2f}"]],
        ("Substitution test on supporting (claim value, cited passage) pairs: a value 'moves' when "
        "changing it in the passage lowers its log-probability by at least the threshold."),
    )
    cost = m["cost"]
    t["cost"] = (
        ["Configuration", "Forward passes / answer", "Seconds / answer"],
        [[CONFIG_NAMES[c], f"{cost[c]['forward_passes']:.1f}" if cost[c]["forward_passes"] is not None else "-",
          f"{cost[c]['seconds_per_answer']:.2g}" if cost[c]["seconds_per_answer"] is not None else "-"]
         for c in ("C1", "C2", "C3", "C4")],
        (
            "Cost on CPU (i7-1360P, 8 threads), excluding generation "
            f"(median {cost['generation_seconds_per_answer']:.0f} s/answer)."
        ),
    )
    g = m["influence_by_group"]
    t["influence_groups"] = (
        ["Passage group", "Pairs", "Mean Delta", "Median Delta"],
        [[k, str(v["n"]), f"{v['mean']:.2f}", f"{v['median']:.2f}"] for k, v in g.items()],
        "Leave-one-out Delta (nats, claim tokens) by passage group.",
    )
    return t


def figure_recall(m: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    det = m["detection"]
    types = [e for e in ERROR_TYPES if m["records"]["eval_corrupted_by_type"].get(e)]
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=200)
    width, gap = 0.19, 0.01
    for k, c in enumerate(CONFIG_NAMES):
        xs = [i + (k - 1.5) * (width + gap) for i in range(len(types))]
        ys = [100 * det[c].get(e, {}).get("recall", 0.0) for e in types]
        ax.bar(xs, ys, width, color=CONFIG_COLORS[c], label=CONFIG_NAMES[c], linewidth=0)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.5, f"{y:.0f}", ha="center", va="bottom", fontsize=6, color=TEXT2)
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([f"{e}\n{ERROR_NAMES[e]}" for e in types], fontsize=7, color=TEXT)
    ax.set_ylabel("Recall (%)", fontsize=8, color=TEXT)
    ax.set_ylim(0, 112)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=7, length=0)
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13),
              labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_influence(run_dir: Path, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(read_jsonl(run_dir / "influence_deltas.jsonl"))
    order = ["gold/cited", "distractor/cited", "gold/uncited", "distractor/uncited"]
    data = [[r["delta_claim"] for r in rows if r["group"] == g] for g in order]
    keep = [(g, d) for g, d in zip(order, data) if d][::-1]  # first group drawn at the top
    fig, ax = plt.subplots(figsize=(7.5, 2.6), dpi=200)
    ax.boxplot([d for _, d in keep], orientation="horizontal", widths=0.5, showfliers=True,
               patch_artist=True,
               boxprops={"facecolor": "#d6e6f9", "edgecolor": "#257de0", "linewidth": 1},
               medianprops={"color": "#257de0", "linewidth": 2},
               whiskerprops={"color": TEXT2, "linewidth": 1}, capprops={"color": TEXT2},
               flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "#257de0",
                           "markeredgecolor": "white", "alpha": 0.6})
    ax.set_yticks(range(1, len(keep) + 1))
    ax.set_yticklabels([f"{g} (n={len(d)})" for g, d in keep], fontsize=7, color=TEXT)
    ax.axvline(0, color=TEXT2, linewidth=0.6, linestyle="--")
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xticks([-1, 0, 1, 10, 100])
    ax.set_xticklabels(["-1", "0", "1", "10", "100"])
    ax.set_xlabel("Leave-one-out Delta on claim tokens (nats, symmetric log scale)", fontsize=8,
                  color=TEXT)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=7, length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report_assets(run_dir: str | Path, report_dir: str | Path) -> dict[str, Path]:
    run_dir, report_dir = Path(run_dir), Path(report_dir)
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    (report_dir / "tables").mkdir(parents=True, exist_ok=True)
    (report_dir / "figures").mkdir(parents=True, exist_ok=True)
    md_parts = [f"# Results tables: {m['run']} (commit {m['git_commit'][:12]})", ""]
    written = {}
    for name, (headers, rows, caption) in tables(m).items():
        md_parts += [f"## {caption}", "", _md(headers, rows), ""]
        p = report_dir / "tables" / f"{name}.tex"
        p.write_text(_tex(headers, rows, caption, f"tab:{name}"), encoding="utf-8")
        written[name] = p
    md = run_dir / "tables.md"
    md.write_text("\n".join(md_parts), encoding="utf-8")
    written["markdown"] = md
    figure_recall(m, report_dir / "figures" / "recall_by_type.png")
    figure_influence(run_dir, report_dir / "figures" / "influence_groups.png")
    written["fig_recall"] = report_dir / "figures" / "recall_by_type.png"
    written["fig_influence"] = report_dir / "figures" / "influence_groups.png"
    return written
