"""Draw the charts in results/ from the JSON files written by the benchmarks.

    python -m benchmarks.plots
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, GRID = "#4F5767", "#D5D9D1"
COLORS = {"Exact": "#257de0", "LSH": "#f47230", "IVF": "#00b894", "HNSW": "#f2a600",
          "SQ": "#ee7fac", "PQ": "#008a17", "IVF-PQ": "#6a4ce2"}
TEAL = "#0F7471"


def load(name):
    return json.loads(Path("results", name + ".json").read_text())


def style(ax, grid="both"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=.6, axis=grid)
    ax.set_axisbelow(True)
    ax.minorticks_off()


def line(ax, x, y, color, label, **kw):
    ax.plot(x, y, marker="o", ms=5, lw=1.9, color=color, label=label,
            markeredgecolor="white", markeredgewidth=1, **kw)


def speed(out):
    d = load("speed")
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for name, points in d["curves"].items():
        line(ax, [p["recall"] for p in points], [p["qps"] for p in points], COLORS[name], name)
    ax.set_yscale("log")
    ax.set_xlim(.58, 1.01)
    ax.set_ylim(40, 40000)
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("Questions per second")
    ax.legend(frameon=False, ncol=7, fontsize=8, loc="lower left", bbox_to_anchor=(-.02, 1), columnspacing=1.2, handlelength=1.4)
    style(ax)
    save(fig, out, "speed")


def scaling(out):
    rows = load("speed")["scaling"]
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    n = [r["n"] for r in rows]
    line(ax, n, n, COLORS["Exact"], "Exact")
    line(ax, n, [r["ivf"]["scored"] for r in rows], COLORS["IVF"], "IVF")
    line(ax, n, [r["hnsw"]["scored"] for r in rows], COLORS["HNSW"], "HNSW")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n, [f"{x:,}" for x in n])
    ax.set_yticks([100, 1000, 10000, 100000], ["100", "1,000", "10,000", "100,000"])
    ax.set_xlabel("Vectors in the collection")
    ax.set_ylabel("Vectors compared per question")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    save(fig, out, "scaling")


def memory(out):
    rows = load("memory")["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.7), sharey=True)
    names, y = [r["method"] for r in rows], range(len(rows))
    bars = a.barh(names, [r["bytes_per_vector"] for r in rows], color=TEAL, height=.6)
    a.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
    a.set_xlabel("Bytes per vector")
    a.margins(x=.14)
    b.barh([i - .19 for i in y], [100 * r["recall"] for r in rows], color="#9AA3B2", height=.36, label="as is")
    b.barh([i + .19 for i in y], [100 * r["recall_reranked"] for r in rows], color=TEAL, height=.36,
           label="after reranking 100 candidates")
    b.set_xlabel("Recall@10 (%)")
    b.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    a.invert_yaxis()
    for ax in (a, b):
        style(ax, "x")
        ax.tick_params(axis="y", length=0)
    save(fig, out, "memory")


def filtering(out):
    rows = load("filtering")["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.5))
    x = [r["share"] for r in rows]
    for key, name, color in [("pre", "Filter first", COLORS["Exact"]), ("during", "During the search", COLORS["HNSW"]),
                             ("post", "Filter afterwards", COLORS["LSH"])]:
        line(a, x, [100 * r[key]["recall"] for r in rows], color, name)
        line(b, x, [r[key]["scored"] for r in rows], color, name)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xticks([.001, .01, .1, .5], ["0.1%", "1%", "10%", "50%"])
        ax.set_xlabel("Share of vectors that match")
        style(ax)
    a.set_ylabel("Recall@10 (%)")
    a.set_ylim(0, 105)
    b.set_yscale("log")
    b.set_ylabel("Vectors compared per question")
    a.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1), ncol=3)
    save(fig, out, "filtering")


def hybrid(out):
    res = load("hybrid")["results"]
    types = [("code", "Codes"), ("meaning", "Paraphrases"), ("mixed", "Code plus paraphrase"), ("all", "All")]
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.7), sharey=True)
    for ax, (t, title) in zip(axes, types):
        bars = ax.barh(list(res), [100 * r[t]["hit1"] for r in res.values()], color=TEAL, height=.6)
        ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=8)
        ax.set_title(f"{title} ({res['BM25'][t]['count']})", fontsize=9.5)
        ax.set_xlim(0, 125)
        ax.set_xticks([0, 50, 100])
        style(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.supxlabel("Right article in first place (%)", fontsize=9, color=INK)
    save(fig, out, "hybrid")


def reranking(out):
    d = load("reranking")
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for m, color in (("20", COLORS["IVF-PQ"]), ("10", COLORS["SQ"])):
        rows = [r for r in d["rows"][m] if r["fetch"]]
        line(ax, [r["fetch"] for r in rows], [100 * r["recall"] for r in rows], color, f"{m} bytes per vector")
    ax.axhline(100 * d["ceiling"]["recall"], color="#7A8291", lw=1.2, ls="--", label="IVF without compression")
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
    ax.set_ylim(30, 102)
    ax.set_xlabel("Candidates reranked with exact distances")
    ax.set_ylabel("Recall@10 (%)")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)
    save(fig, out, "reranking")


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(Path(out) / f"{name}.png", dpi=180)
    plt.close(fig)


def main(out="results"):
    for chart in (speed, scaling, memory, filtering, hybrid, reranking):
        chart(out)


if __name__ == "__main__":
    main()
    print("charts saved in results/")
