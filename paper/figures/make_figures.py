#!/usr/bin/env python3
"""Figures for the 6-page MambaAgent paper, drawn from the CSVs in this folder.

    python make_figures.py          # writes fig_capacity, fig_recall, fig_repair (.pdf and .png)

IEEE two-column: single-column figures are 3.5 in wide, the double-column one
7.16 in. Fonts are embedded as TrueType (pdf.fonttype 42). Every series has its
own marker and line style as well as its colour, so the figures read in
grayscale print. Colours: the first three slots of a validated categorical
palette (blue, orange, aqua); text stays black or grey.
"""

from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#111111", "#555555", "#d9d9d9"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.6,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "legend.frameon": False,
})


def rows(name: str) -> list[dict]:
    with open(os.path.join(HERE, name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def tokens(x: float, _pos=None) -> str:
    return f"{int(x / 1024)}K" if x >= 1024 else str(int(x))


def finish(ax) -> None:
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, stem: str) -> None:
    # Fixed page geometry (no tight crop): 3.5 in or 7.16 in wide exactly.
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{stem}.{ext}"))
    plt.close(fig)


# ---------------------------------------------------------------- capacity
def fig_capacity() -> None:
    cap = rows("capacity.csv")
    def series(device: str, model: str):
        pts = sorted((int(r["max_model_len_tokens"]), float(r["max_concurrent_sequences"]))
                     for r in cap if r["device"].startswith(device) and r["model"] == model)
        return [p[0] for p in pts], [p[1] for p in pts]

    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    x, y = series("RTX", "Codestral Mamba 7B")
    ax.plot(x, y, color=BLUE, lw=1.6, marker="o", ms=4, label="Codestral (RTX 6000 Ada)")
    x, y = series("RTX", "Qwen2.5-Coder-7B-Instruct")
    ax.plot(x, y, color=ORANGE, lw=1.6, ls="--", marker="s", ms=4, label="Qwen-Inst. (RTX 6000 Ada)")
    # L40S, session 5: the 131,072-token pair (same card and session for both),
    # drawn slightly right of 131,072 so it does not hide the RTX 6000 Ada point
    c131 = [float(r["max_concurrent_sequences"]) for r in cap
            if r["device"].startswith("L40S") and r["max_model_len_tokens"] == "131072"
            and r["model"] == "Codestral Mamba 7B"][0]
    y131 = [float(r["max_concurrent_sequences"]) for r in cap
            if r["device"].startswith("L40S") and "YaRN" in r["model"]][0]
    xl = 131072 * 1.3
    ax.plot([xl], [c131], ls="none", marker="o", ms=6, mfc="white", mec=BLUE, mew=1.4,
            label="Codestral (L40S)")
    ax.plot([xl], [y131], ls="none", marker="^", ms=6.5, mfc="white", mec=AQUA, mew=1.4,
            label="Qwen-Inst. + YaRN ×4 (L40S)")
    ax.text(xl * 1.22, c131 * 0.80, f"{c131:.0f}", color=INK, fontsize=7.5, va="top", ha="left")
    ax.text(xl * 1.22, y131, f"{y131:.2f}", color=INK, fontsize=7.5, va="center", ha="left")
    ax.annotate("", xy=(xl, y131 * 1.35), xytext=(xl, c131 * 0.86),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(xl * 1.12, (c131 * y131) ** 0.5, f"{c131 / y131:.0f}×", color=INK, va="center",
            ha="left", fontsize=8.5, fontweight="bold")
    ax.annotate("", xy=(32768 * 1.35, 14.87), xytext=(32768 * 1.35, 217),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(32768 * 1.5, (217 * 14.87) ** 0.5, f"{217 / 14.87:.1f}×", color=INK, va="center",
            ha="left", fontsize=8.5, fontweight="bold")
    ax.axvline(2250, color=MUTED, lw=0.6, ls=":")
    ax.text(2250 * 1.1, 2.4, "crossover\n≈2,250", color=MUTED, fontsize=7.2, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1024, 4096, 16384, 65536, 262144]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(tokens))
    ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100, 200, 500]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_xlim(800, 900000)
    ax.set_ylim(2, 800)
    ax.set_xlabel("served context (each model's tokens; K = 1,024)")
    ax.set_ylabel("max. concurrent sequences")
    finish(ax)
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.155, top=0.82)
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.54, 0.995), handlelength=1.5,
               columnspacing=0.6, handletextpad=0.3, labelspacing=0.3, fontsize=7.0)
    save(fig, "fig_capacity")


# ---------------------------------------------------------------- recall
def fig_recall() -> None:
    ns = rows("needle_summary.csv")
    def series(prefix: str, exclude: str | None = None):
        rs = [r for r in ns if r["model"].startswith(prefix) and (exclude is None or exclude not in r["model"])]
        rs.sort(key=lambda r: int(r["haystack_target_tokens"]))
        x = [int(r["haystack_target_tokens"]) for r in rs]
        y = [float(r["recall_pct"]) for r in rs]
        lo = [y_ - float(r["wilson95_lo"]) for y_, r in zip(y, rs)]
        hi = [float(r["wilson95_hi"]) - y_ for y_, r in zip(y, rs)]
        return x, y, (lo, hi)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.axvspan(3000, 16384, color="#efefef", lw=0, zorder=0)
    ax.text(3500, 3, "agent prompt\nbudget (≤16,384)", color=MUTED, fontsize=7.2, va="bottom")
    ax.axvline(32768, color=MUTED, lw=0.6, ls=":")
    ax.text(32768 * 1.06, 3, "Qwen native\nlimit 32,768", color=MUTED, fontsize=7.2, va="bottom")
    x, y, e = series("Codestral")
    ax.errorbar(x, y, yerr=e, color=BLUE, lw=1.6, marker="o", ms=4, capsize=2, elinewidth=0.8,
                label="Codestral Mamba 7B")
    x, y, e = series("Qwen2.5-Coder-7B-Instruct (native")
    ax.errorbar([v * 0.94 for v in x], y, yerr=e, color=ORANGE, lw=1.4, ls="--", marker="s", ms=3.6,
                capsize=2, elinewidth=0.8, label="Qwen2.5-Coder-7B-Instruct (native)")
    x, y, e = series("Qwen2.5-Coder-7B-Instruct + static YaRN")
    ax.errorbar([v * 1.06 for v in x], y, yerr=e, color=AQUA, lw=1.4, ls=":", marker="^", ms=4.2,
                capsize=2, elinewidth=0.8, label="Qwen-Instruct + static YaRN ×4")
    ax.annotate("26%", xy=(120000, 26), xytext=(78000, 26), color=INK, fontsize=8, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator([4000, 8000, 16000, 30000, 64000, 120000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(round(v / 1000))}K"))
    ax.set_xlim(3000, 160000)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("haystack length (tokens; K = 1,000)")
    ax.set_ylabel("needle recall (%), 50 trials")
    finish(ax)
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.165, top=0.82)
    handles, labels = ax.get_legend_handles_labels()
    labels = ["Codestral Mamba 7B", "Qwen-Instruct (native)", "Qwen-Instruct + YaRN ×4"]
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 0.995),
               handlelength=2.2, columnspacing=1.0, handletextpad=0.4, labelspacing=0.3, fontsize=7.2)
    save(fig, "fig_recall")


# ---------------------------------------------------------------- repair
def fig_repair() -> None:
    rc = {(r["model"], r["condition"]): r for r in rows("repair_conditions.csv")}
    wl = {(r["model"], r["condition"]): r for r in rows("repair_fixed_wilson.csv")}
    C, Q = "Codestral Mamba 7B", "Qwen2.5-Coder-7B-Instruct"
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw={"width_ratios": [1.05, 1]})

    # (a) the funnel under normal retrieval
    stages = [("bug's region\noffered (turn 1)", "bug_region_offered_turn1_pct"),
              ("bug's region\nedited", "bug_region_edited_pct"),
              ("bug's function\nedited", "bug_function_edited_pct"),
              ("fixed\n(tests pass)", "fixed_pct")]
    ys = list(range(len(stages)))[::-1]
    h = 0.36
    for (label, key), yv in zip(stages, ys):
        cv, qv = float(rc[(C, "retrieved")][key]), float(rc[(Q, "retrieved")][key])
        a.barh(yv + h / 2, cv, height=h, color=BLUE, edgecolor="white", linewidth=0.6)
        a.barh(yv - h / 2, qv, height=h, color=ORANGE, edgecolor="white", linewidth=0.6, hatch="////")
        a.text(cv + 1.2, yv + h / 2, f"{cv:.1f}", va="center", fontsize=7.6, color=INK)
        a.text(qv + 1.2, yv - h / 2, f"{qv:.1f}", va="center", fontsize=7.6, color=INK)
    a.set_yticks(ys)
    a.set_yticklabels([s[0] for s in stages])
    a.set_xlim(0, 80)
    a.set_xlabel("% of 64 tasks (normal retrieval)")
    a.set_title("(a) Repair funnel", loc="left", fontweight="bold")
    finish(a)
    a.grid(False, axis="y")

    # (b) oracle localization: handing over the bug's location widens the gap
    conds = ["retrieved", "gold-in", "gold-only"]
    names = ["retrieved", "gold-in", "gold-only"]
    xs = [0, 1, 2]
    for model, color, mk, dx in ((C, BLUE, "o", -0.08), (Q, ORANGE, "s", 0.08)):
        fx = [float(wl[(model, c)]["fixed_pct"]) for c in conds]
        lo = [f - float(wl[(model, c)]["wilson95_lo"]) for f, c in zip(fx, conds)]
        hi = [float(wl[(model, c)]["wilson95_hi"]) - f for f, c in zip(fx, conds)]
        b.errorbar([x + dx for x in xs], fx, yerr=(lo, hi), color=color, lw=1.6, marker=mk, ms=4.5,
                   capsize=2, elinewidth=0.8)
        rg = [float(wl[(model, c)]["region_edited_pct"]) for c in conds]
        b.plot([x + dx for x in xs], rg, color=color, lw=1.1, ls="--", marker=mk, ms=4.2,
               mfc="white", mec=color, mew=1.1)
    b.text(2.16, 35.9, "35.9", va="center", fontsize=7.6)
    b.text(2.16, 10.9, "10.9", va="center", fontsize=7.6)
    b.text(2.16, 81.2, "81.2", va="center", fontsize=7.6)
    b.annotate("", xy=(2.66, 10.9), xytext=(2.66, 35.9),
               arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7, shrinkA=0, shrinkB=0))
    b.text(2.72, 23.4, "−25.0\np=0.0001", fontsize=7.2, va="center", color=INK)
    b.annotate("", xy=(-0.24, 6.2), xytext=(-0.24, 18.8),
               arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7, shrinkA=0, shrinkB=0))
    b.text(-0.29, 12.5, "−12.5\np=0.021", fontsize=7.2, va="center", ha="right", color=INK)
    b.set_xticks(xs)
    b.set_xticklabels(names)
    b.set_xlim(-1.25, 3.45)
    b.set_ylim(0, 90)
    b.set_ylabel("% of 64 tasks")
    b.set_title("(b) Oracle localization", loc="left", fontweight="bold")
    finish(b)
    h_c = (Patch(facecolor=BLUE, edgecolor="white"),
           Line2D([], [], color=BLUE, marker="o", ls="", ms=5))
    h_q = (Patch(facecolor=ORANGE, edgecolor="white", hatch="////"),
           Line2D([], [], color=ORANGE, marker="s", ls="", ms=5))
    h_f = Line2D([], [], color=MUTED, lw=1.6)
    h_r = Line2D([], [], color=MUTED, lw=1.1, ls="--", marker="o", ms=4, mfc="white")
    fig.legend([h_c, h_q, h_f, h_r],
               ["Codestral Mamba 7B (bars; ● in b)", "Qwen2.5-Coder-7B-Instruct (hatched; ■ in b)",
                "(b) fixed, 95% Wilson CI", "(b) bug's region edited (hollow)"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)},
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995),
               handlelength=2.6, columnspacing=2.0, labelspacing=0.3, fontsize=7.4)
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.16, top=0.78, wspace=0.32)
    save(fig, "fig_repair")


if __name__ == "__main__":
    fig_capacity()
    fig_recall()
    fig_repair()
    print("wrote fig_capacity, fig_recall, fig_repair (.pdf, .png)")
