"""Figure: the 8 candidate decision models on the selection set (S0, 200 links), in the paper's figure style.

    python fig_decision_models.py      -> link_validation/figures/fig_decision_models.{pdf,png}

One row per model (sorted by balanced accuracy) and the chosen 3-model panel on top; four aligned panels show the
four quality checks with 95% bootstrap intervals: coverage, recall of wrong links, false-positive rate (each with its
pre-set gate as a dashed line, the failing side shaded) and balanced accuracy (used to rank models).
Numbers are read from results/selection.md (written by `run.py select`), so the figure cannot drift from the table.
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config as C

BLUE, ORANGE, GREY, INK, LIGHT = "#2a78d6", "#eb6834", "#9aa5a1", "#0f1a1a", "#eef3f1"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5,
                     "legend.frameon": False, "pdf.fonttype": 42})
NAMES = {"baseten/bison-1": "Baseten Bison 1", "cloudflare/clef": "Cloudflare Clef",
         "google/gemini-decision-1": "Google Gemini Decision 1", "liquid/d1.3-ultra": "Liquid d1.3-ultra",
         "microsoft/microsoft-decision-1.1": "Microsoft Decision 1.1", "openai/gpt-6-luna-decisions": "OpenAI GPT-6 Luna",
         "perplexity/pplx-decider-v1.2": "Perplexity Decider 1.2", "typesafe/jev-1.14": "TypeSafe Jev 1.14"}


def _table(md, header_start):
    """Rows of the first markdown table whose header starts with header_start."""
    lines = md.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(header_start))
    cols = [c.strip() for c in lines[i].strip("|").split("|")]
    rows = []
    for ln in lines[i + 2:]:
        if not ln.startswith("|"):
            break
        rows.append(dict(zip(cols, [c.strip() for c in ln.strip("|").split("|")])))
    return rows


def _ci(s):
    m = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", s)
    return tuple(float(x) for x in m.groups())


def load():
    md = (C.RESULTS / "selection.md").read_text(encoding="utf8")
    gates = {r["model"]: r for r in _table(md, "| model | maker | open_weights")}
    panel = re.search(r"\*\*Panel:\*\* ([^;]+);", md).group(1).split(", ")
    per = {r["model"]: r for r in _table(md, "| model | group | n |") if r["group"] == "all S0"}
    triples = _table(md, "| models | makers |")
    chosen = next(t for t in triples if t["chosen"] == "True")
    if set(per) != set(gates) or len(gates) != 8 or len(panel) != 3:
        raise RuntimeError("selection.md does not have the expected 8 models / 3-model panel")
    models = []
    for m, g in gates.items():
        status = "panel" if m in panel else ("eligible" if g["eligible"] == "True" else "failed")
        models.append({"id": m, "name": NAMES[m], "status": status, "failed": g["failed_gates"],
                       "coverage": _ci(per[m]["coverage"]), "recall": _ci(per[m]["recall_wrong"]),
                       "fpr": _ci(per[m]["fpr"]), "bacc": _ci(per[m]["balanced_accuracy"])})
    return models, {k: float(chosen[k]) for k in ("recall_wrong", "fpr", "balanced_accuracy", "coverage")}


def main():
    models, pan = load()
    order = sorted(models, key=lambda m: m["bacc"][0])          # bottom to top
    rows = order + [None]                                        # None = the panel row on top
    style = {"panel": dict(c=BLUE, mfc=BLUE, marker="o"), "eligible": dict(c=GREY, mfc="white", marker="o"),
             "failed": dict(c=ORANGE, mfc="white", marker="s")}
    # (key, title, gate, gate side that FAILS, x-limits, panel value)
    cols = [("coverage", "Coverage", C.GATES["coverage"], "below", (0.80, 1.012), pan["coverage"]),
            ("recall", "Recall of wrong links", C.GATES["recall_wrong"], "below", (0.40, 1.0), pan["recall_wrong"]),
            ("fpr", "False-positive rate", C.GATES["fpr"], "above", (-0.018, 0.27), pan["fpr"]),
            ("bacc", "Balanced accuracy", None, None, (0.65, 1.0), pan["balanced_accuracy"])]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 3.0), sharey=True, gridspec_kw={"wspace": 0.24})
    for ax, (key, title, gate, fail_side, xl, pv) in zip(axes, cols):
        if gate is not None:
            if fail_side == "below":
                ax.axvspan(xl[0], gate, color="#fbe7df", lw=0, zorder=0)
            else:
                ax.axvspan(gate, xl[1], color="#fbe7df", lw=0, zorder=0)
            ax.axvline(gate, color=INK, lw=.8, ls="--", zorder=1)
            ax.text(gate, len(rows) - .35, ("≥ " if fail_side == "below" else "≤ ") + f"{gate:.2f}", ha="center",
                    va="bottom", fontsize=6.5, color=INK)
        ax.axhline(len(rows) - 1.5, color=GREY, lw=.6, zorder=1)
        for i, m in enumerate(rows):
            if m is None:
                ax.plot(pv, i, ls="none", marker="*", ms=9, mfc=INK, mec="white", mew=.6, zorder=3)
                continue
            st = style[m["status"]]
            v, lo, hi = m[key]
            ax.plot([lo, hi], [i, i], color=st["c"], lw=1.2, alpha=.7, solid_capstyle="round", zorder=2)
            ax.plot(v, i, ls="none", marker=st["marker"], ms=5, mec=st["c"], mfc=st["mfc"], mew=1.2, zorder=3)
        ax.set_xlim(*xl)
        ax.set_title(title, loc="left", fontsize=8)
        ax.grid(axis="x", color="#e3e8e6", lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=7)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([m["name"] for m in order] + ["Panel (majority of 3)"], fontsize=7.5)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    axes[0].set_ylim(-.6, len(rows) - .1)
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], ls="none", marker="*", ms=9, mfc=INK, mec="white", label="chosen panel"),
               Line2D([], [], ls="none", marker="o", ms=5, mec=BLUE, mfc=BLUE, mew=1.2, label="panel member"),
               Line2D([], [], ls="none", marker="o", ms=5, mec=GREY, mfc="white", mew=1.2, label="passed all checks"),
               Line2D([], [], ls="none", marker="s", ms=5, mec=ORANGE, mfc="white", mew=1.2, label="failed a check"),
               Line2D([], [], color=INK, lw=.8, ls="--", label="threshold set in advance (shaded side fails)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(.53, -.07), fontsize=6.8,
               handletextpad=.3, columnspacing=1.2)
    out = C.ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
        fig.savefig(out / f"fig_decision_models.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print("written", out / "fig_decision_models.pdf")
    for m in reversed(order):
        print(f"  {m['name']:26s} {m['status']:8s} cov {m['coverage'][0]:.3f} recall {m['recall'][0]:.3f} "
              f"fpr {m['fpr'][0]:.3f} bacc {m['bacc'][0]:.3f}")
    print(f"  panel: cov {pan['coverage']:.3f} recall {pan['recall_wrong']:.3f} fpr {pan['fpr']:.3f} "
          f"bacc {pan['balanced_accuracy']:.3f}")


if __name__ == "__main__":
    main()
