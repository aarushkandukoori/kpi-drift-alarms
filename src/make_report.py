"""Turn the raw run logs into tables and the two figures.

Usage: python src/make_report.py [--results results]
Writes: results/summary_by_phase.csv, results/headline.json,
        results/fig1_false_alarms_over_time.(png|pdf), results/fig2_tradeoff.(png|pdf)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASES = ["A", "A_busy", "B", "B_busy", "C", "C_busy", "moving", "ALL"]
PHASE_NAME = {"A": "Zone A", "A_busy": "Zone A busy", "B": "Zone B", "B_busy": "Zone B busy",
              "C": "Zone C", "C_busy": "Zone C busy", "moving": "Moving", "ALL": "Whole stream"}
STRATS = ["frozen", "periodic", "gated", "rolling", "context"]
STRAT_NAME = {"frozen": "Frozen", "periodic": "Periodic refit", "gated": "Drift-gated refit",
              "rolling": "Rolling-quantile threshold", "context": "Per-context threshold"}
# colorblind-safe categorical slots (validated), frozen = neutral black reference
COLOR = {"frozen": "#0b0b0b", "periodic": "#2a78d6", "gated": "#eb6834",
         "rolling": "#1baf7a", "context": "#eda100"}
STYLE = {"frozen": "-", "periodic": "-", "gated": "--", "rolling": "-.", "context": ":"}
MARK = {"frozen": "o", "periodic": "s", "gated": "^", "rolling": "D", "context": "v"}
KIND_NAME = {"R": "Residual features", "L": "Level features", "RL": "Residual + level features"}
WIN_S = 12.8


def by_phase(S):
    g = S.groupby(["kind", "scorer", "strategy", "phase", "seed"])[
        ["n_normal", "false_alerts", "n_sparse", "sparse_hits", "n_burst", "burst_hits", "refits"]].sum().reset_index()
    g["fa_per_1000"] = 1000 * g.false_alerts / g.n_normal
    g["sparse_recall"] = g.sparse_hits / g.n_sparse.replace(0, np.nan)
    g["burst_recall"] = g.burst_hits / g.n_burst.replace(0, np.nan)
    agg = g.groupby(["kind", "scorer", "strategy", "phase"]).agg(
        n_normal_per_seed=("n_normal", "mean"),
        fa_per_1000_mean=("fa_per_1000", "mean"), fa_per_1000_sd=("fa_per_1000", "std"),
        sparse_recall_mean=("sparse_recall", "mean"), sparse_recall_sd=("sparse_recall", "std"),
        burst_recall_mean=("burst_recall", "mean"), burst_recall_sd=("burst_recall", "std"),
        refits_per_seed=("refits", "mean")).reset_index()
    # AUROC is computed per app stream; average the 3 apps within a seed, then across seeds
    au = S.groupby(["kind", "scorer", "strategy", "phase", "seed"]).auroc.mean().reset_index()
    au = au.groupby(["kind", "scorer", "strategy", "phase"]).auroc.agg(auroc_mean="mean", auroc_sd="std").reset_index()
    return agg.merge(au, on=["kind", "scorer", "strategy", "phase"], how="left")


def fig_time(NA, out, scorer="LR", kinds=("R", "RL"), strats=("frozen", "periodic", "rolling"),
             smooth=60):
    """Alarm rate on normal windows over stream time. Every run has the same 2,226 normal
    windows in the same order, so we average the 0/1 alarms of the 15 runs (3 apps x 5 seeds)
    window by window, then take a 60-window moving average inside each segment."""
    phase, seg = NA["phase"], NA["segment"]
    x_hours = (np.arange(len(phase)) + 0.5) * WIN_S / 3600
    bounds = [0] + [i for i in range(1, len(seg)) if seg[i] != seg[i - 1]] + [len(seg)]
    fig, axes = plt.subplots(len(kinds), 1, figsize=(7.2, 2.3 * len(kinds) + 0.45), sharex=True)
    for ax, kind in zip(np.atleast_1d(axes), kinds):
        for a, b in zip(bounds[:-1], bounds[1:]):
            if "busy" in phase[a] or phase[a] == "moving":
                ax.axvspan(x_hours[a], x_hours[b - 1], color="#e6e6e3", lw=0)
            lab = {"A": "Zone A", "B": "Zone B", "C": "Zone C", "A_busy": "busy", "B_busy": "busy",
                   "C_busy": "busy", "moving": "moving"}[phase[a]]
            ax.text((x_hours[a] + x_hours[b - 1]) / 2, 1250, lab, ha="center", va="top", fontsize=7.5,
                    color="#52514e")
        for s_ in strats:
            runs = [NA[k] for k in NA.files if k.startswith(f"{kind}|{scorer}|{s_}|")]
            rate = np.mean(runs, axis=0) * 1000
            sm = np.empty_like(rate)
            for a, b in zip(bounds[:-1], bounds[1:]):
                sm[a:b] = pd.Series(rate[a:b]).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
            ax.plot(x_hours, np.maximum(sm, 2.0), STYLE[s_], color=COLOR[s_], lw=1.5, label=STRAT_NAME[s_])
        ax.axhline(25, color="#52514e", lw=1.0, ls=(0, (1, 2)), label="Budget, 25 per 1,000 (2.5%)")
        ax.set_yscale("log"); ax.set_ylim(2, 1500)
        ax.set_yticks([3, 10, 25, 100, 300, 1000]); ax.set_yticklabels(["3", "10", "25", "100", "300", "1000"])
        ax.minorticks_off()
        ax.set_ylabel("False alarms per\n1,000 normal windows", fontsize=9)
        ax.set_title(f"{KIND_NAME[kind]} + logistic regression", fontsize=10, loc="left")
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#ececea", lw=0.6)
        ax.set_xlim(0, x_hours[-1])
    axes[-1].set_xlabel("Hours of normal traffic (mean of 3 apps x 5 seeds, 60-window moving average)", fontsize=9)
    axes[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
    plt.close(fig)


def fig_tradeoff(P, out, scorer="LR", kinds=("R", "RL")):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    marker_kind = {"R": "o", "RL": "s", "L": "^"}
    for ax, (metric, title) in zip(axes, [("sparse_recall", "Single anomalous windows (4%)"),
                                          ("burst_recall", "15-window incident bursts")]):
        for kind in kinds:
            d = P[(P.kind == kind) & (P.scorer == scorer) & (P.phase == "ALL")].set_index("strategy")
            for s in STRATS:
                x, y = d.loc[s, "fa_per_1000_mean"], d.loc[s, metric + "_mean"]
                ax.errorbar(x, y, xerr=d.loc[s, "fa_per_1000_sd"], yerr=d.loc[s, metric + "_sd"],
                            fmt=marker_kind[kind], color=COLOR[s], ms=6, mec="white", mew=0.8,
                            elinewidth=0.8, capsize=0, zorder=3)
        ax.axvline(25, color="#52514e", lw=1.0, ls=(0, (1, 2)))
        ax.set_xscale("log"); ax.set_xlim(2, 300); ax.set_ylim(0, 1)
        ax.set_xticks([3, 10, 25, 100, 300]); ax.set_xticklabels(["3", "10", "25", "100", "300"]); ax.minorticks_off()
        ax.text(26, 0.03, "budget 25", fontsize=7.5, color="#52514e")
        ax.set_title(title, fontsize=10, loc="left")
        ax.tick_params(labelsize=8)
        ax.grid(color="#ececea", lw=0.6)
    axes[0].set_ylabel("Share of anomalies caught", fontsize=9)
    # legend: colors = rules, shapes = feature sets
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=COLOR[s], label=STRAT_NAME[s]) for s in STRATS]
    h += [Line2D([], [], marker=marker_kind[k], ls="", color="#52514e", mfc="white", label=KIND_NAME[k]) for k in kinds]
    fig.legend(handles=h, fontsize=7.8, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0.06, 1, 0.86))
    fig.text(0.5, 0.015, "False alarms per 1,000 normal windows over the whole stream (log scale)",
             ha="center", va="bottom", fontsize=9)
    fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    S = pd.read_csv(os.path.join(args.results, "summary_by_run.csv"))
    NA = np.load(os.path.join(args.results, "normal_alerts.npz"))
    P = by_phase(S)
    P.to_csv(os.path.join(args.results, "summary_by_phase.csv"), index=False, float_format="%.4f")
    # per-app view (false alarms per 1,000 normal windows, mean over seeds)
    A = S.assign(fa_per_1000=1000 * S.false_alerts / S.n_normal)
    A.pivot_table(index=["kind", "scorer", "strategy", "app"], columns="phase", values="fa_per_1000",
                  aggfunc="mean")[PHASES].round(1).to_csv(os.path.join(args.results, "false_alarms_by_app.csv"))
    fig_time(NA, os.path.join(args.results, "fig1_false_alarms_over_time"))
    fig_tradeoff(P, os.path.join(args.results, "fig2_tradeoff"))
    # headline numbers, read straight from the table above
    get = lambda k, sc, st, ph, col: float(P[(P.kind == k) & (P.scorer == sc) & (P.strategy == st) & (P.phase == ph)][col].iloc[0])
    head = {}
    for k in ["R", "L", "RL"]:
        for sc in ["LR", "IF"]:
            for st in STRATS:
                for ph in PHASES:
                    head[f"{k}|{sc}|{st}|{ph}"] = {
                        "fa_per_1000": round(get(k, sc, st, ph, "fa_per_1000_mean"), 1),
                        "fa_sd": round(get(k, sc, st, ph, "fa_per_1000_sd"), 1),
                        "sparse_recall": None if np.isnan(get(k, sc, st, ph, "sparse_recall_mean")) else round(get(k, sc, st, ph, "sparse_recall_mean"), 3),
                        "burst_recall": None if np.isnan(get(k, sc, st, ph, "burst_recall_mean")) else round(get(k, sc, st, ph, "burst_recall_mean"), 3),
                    }
    with open(os.path.join(args.results, "headline.json"), "w") as f:
        json.dump(head, f, indent=1)
    # print the main table
    for k in ["R", "L", "RL"]:
        print(f"\n{KIND_NAME[k]} + LR: false alarms per 1,000 normal windows (mean over 5 seeds)")
        d = P[(P.kind == k) & (P.scorer == "LR")]
        t = d.pivot(index="strategy", columns="phase", values="fa_per_1000_mean").loc[STRATS, PHASES].round(0)
        print(t.to_string())
        r = d[d.phase == "ALL"].set_index("strategy").loc[STRATS, ["sparse_recall_mean", "burst_recall_mean", "refits_per_seed"]].round(2)
        print(r.to_string())


if __name__ == "__main__":
    main()
