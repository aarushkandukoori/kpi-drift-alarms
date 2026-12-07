"""Tables, headline numbers and the figure for the KAC replay, next to the stand-ins.

Usage: python src/kac_report.py
Reads results/kac/ (from src/kac_stream.py) and results/ (the stand-in test).
Writes in results/kac/:
  table_frozen.csv     false alarms per 1,000 normal windows by stretch, catch rates and AUROC by zone
  by_load.csv          false alarms by zone and load bucket (KAC and the stand-ins)
  table_by_app.csv     false alarms by app and zone
  headline.json        the numbers quoted in the README and the note
  fig_kac_false_alarms_over_time.(png|pdf)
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
WIN_S = 12.8
MODELS = [("KAC full (V3)", "kac", "V3"), ("KAC residual-only (V1)", "kac", "V1"),
          ("Stand-in R + LR", "old", "R"), ("Stand-in RL + LR", "old", "RL")]
LOADS = ["normal load, DL PRB use under 30%", "normal load, DL PRB use 30% and up", "busy recording"]
# colorblind-safe slots, KAC full = strongest
LINES = [("KAC full model (V3)", "kac|V3", "#2a78d6", "-", 2.0),
         ("KAC residual-only (V1)", "kac|V1", "#eb6834", "--", 1.6),
         ("Stand-in: residual features + LR (Nov 15)", "old|R", "#0b0b0b", "-.", 1.3)]


def phase_rows(P, Pold, src, k, strategy="frozen"):
    if src == "kac":
        return P[(P.variant == k) & (P.strategy == strategy)].set_index("phase")
    return Pold[(Pold.kind == k) & (Pold.scorer == "LR") & (Pold.strategy == strategy)].set_index("phase")


def rows_for(P, Pold):
    out = []
    for name, src, k in MODELS:
        d = phase_rows(P, Pold, src, k)
        r = {"model": name}
        for ph in PHASES:
            r[ph] = float(d.loc[ph, "fa_per_1000_mean"])
            r[ph + "_sd"] = float(d.loc[ph, "fa_per_1000_sd"])
        for col in ["sparse_recall_mean", "burst_recall_mean", "auroc_mean"]:
            r[col] = float(d.loc["ALL", col])
        for ph in ["A", "B", "C"]:
            r["single_caught_" + ph] = float(d.loc[ph, "sparse_recall_mean"])
            r["burst_caught_" + ph] = float(d.loc[ph, "burst_recall_mean"])
            r["auroc_" + ph] = float(d.loc[ph, "auroc_mean"])
        out.append(r)
    return pd.DataFrame(out)


def alert_runs(NA, NAold, src, k, strategy="frozen"):
    """{(seed, app): alarms on the normal windows of that stream, in time order}."""
    if src == "kac":
        pre, Z = f"{k}|{strategy}|", NA
    else:
        pre, Z = f"{k}|LR|{strategy}|", NAold
    out = {}
    for f in Z.files:
        if f.startswith(pre):
            seed, app = f[len(pre):].split("|")
            out[(int(seed), app)] = Z[f]
    return out


def load_table(NA, NAold, meta):
    """False alarms per 1,000 normal windows by zone and load bucket, frozen threshold.

    Busy = the dataset's congested recordings (about 52% DL PRB use, against about
    22% in the others). The other windows are split by their own mean DL PRB use.
    In those normal-load recordings DL PRB use is set by the app: the 30%-and-up
    bucket is the file download (all but 2 of its 1,727 windows per seed), and the
    two video apps stay under 30%.
    """
    phase = meta["phase"]
    zone = np.array(["moving" if p == "moving" else p[0] for p in phase])
    busy = np.array(["busy" in p for p in phase])
    recs = []
    for name, src, k in MODELS:
        for (seed, app), a in alert_runs(NA, NAold, src, k).items():
            ld = meta[f"load|{seed}|{app}"]
            bucket = np.where(busy, LOADS[2], np.where(ld < 30, LOADS[0], LOADS[1]))
            for zn in ["A", "B", "C", "moving"]:
                for b in LOADS:
                    m = (zone == zn) & (bucket == b)
                    if m.any():
                        recs.append({"model": name, "seed": seed, "app": app, "zone": zn, "load": b,
                                     "n_normal": int(m.sum()), "false_alerts": int(a[m].sum())})
    L = pd.DataFrame(recs).groupby(["model", "zone", "load", "seed"])[["n_normal", "false_alerts"]].sum().reset_index()
    L["fa_per_1000"] = 1000 * L.false_alerts / L.n_normal
    L = L.groupby(["model", "zone", "load"]).agg(n_normal_per_seed=("n_normal", "mean"),
                                                fa_per_1000_mean=("fa_per_1000", "mean"),
                                                fa_per_1000_sd=("fa_per_1000", "std")).reset_index()
    return L


def app_table(S, Sold):
    """False alarms per 1,000 normal windows by app and stretch, frozen threshold (pooled over seeds)."""
    out = []
    for name, src, k in MODELS:
        if src == "kac":
            d = S[(S.variant == k) & (S.strategy == "frozen")]
        else:
            d = Sold[(Sold.kind == k) & (Sold.scorer == "LR") & (Sold.strategy == "frozen")]
        g = d.groupby(["app", "phase"])[["n_normal", "false_alerts"]].sum()
        for (app, ph), r in g.iterrows():
            out.append({"model": name, "app": app, "phase": ph, "n_normal_all_seeds": int(r.n_normal),
                        "fa_per_1000": 1000 * r.false_alerts / r.n_normal})
    return pd.DataFrame(out)


def stretch_rates(NA, NAold, meta):
    """Zone A before and after the busy break, and each zone's first and second stretch."""
    seg = meta["segment"]
    names = {0: "Zone A, first stretch", 2: "Zone A, after the busy break", 3: "Zone B, first stretch",
             5: "Zone B, after the busy break", 6: "Zone C, first stretch", 8: "Zone C, after the busy break"}
    out = {}
    for name, src, k in MODELS:
        runs = alert_runs(NA, NAold, src, k)
        out[name] = {}
        for s_id, s_name in names.items():
            per_seed = {}
            for (seed, app), a in runs.items():
                per_seed.setdefault(seed, []).append(a[seg == s_id])
            rates = [1000 * np.concatenate(v).mean() for v in per_seed.values()]
            out[name][s_name] = round(float(np.mean(rates)), 1)
    return out


def paired_v3_v1(S):
    """Per seed, does the text branch (V3) give fewer false alarms than V1? (3 apps pooled)"""
    d = S[S.strategy == "frozen"].groupby(["variant", "phase", "seed"])[["n_normal", "false_alerts"]].sum()
    rate = (1000 * d.false_alerts / d.n_normal).unstack("variant")
    out = {}
    for ph in ["A", "A_busy", "B_busy", "C_busy", "moving", "ALL"]:
        r = rate.loc[ph]
        out[ph] = {"seeds_V3_lower": int((r.V3 < r.V1).sum()), "seeds_equal": int((r.V3 == r.V1).sum()),
                   "n_seeds": int(len(r)), "V3_per_seed": [round(x, 1) for x in r.V3],
                   "V1_per_seed": [round(x, 1) for x in r.V1]}
    return out


def fig_time(NA, NAold, meta, out, smooth=60):
    phase, seg = meta["phase"], meta["segment"]
    assert (NAold["phase"] == phase).all() and (NAold["segment"] == seg).all(), "stream layout differs"
    x_h = (np.arange(len(phase)) + 0.5) * WIN_S / 3600
    bounds = [0] + [i for i in range(1, len(seg)) if seg[i] != seg[i - 1]] + [len(seg)]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    for a, b in zip(bounds[:-1], bounds[1:]):
        if "busy" in phase[a] or phase[a] == "moving":
            ax.axvspan(x_h[a], x_h[b - 1], color="#e6e6e3", lw=0)
        lab = {"A": "Zone A", "B": "Zone B", "C": "Zone C", "A_busy": "busy", "B_busy": "busy",
               "C_busy": "busy", "moving": "moving"}[phase[a]]
        xc = min((x_h[a] + x_h[b - 1]) / 2, x_h[-1] - 0.24)
        ax.text(xc, 1350, lab, ha="center", va="top", fontsize=6.8, color="#52514e")
    n_runs = {}
    for name, key, color, ls, lw in LINES:
        src, k = key.split("|")
        runs = list(alert_runs(NA, NAold, src, k).values())
        rate = np.mean(runs, axis=0) * 1000
        sm = np.empty_like(rate)
        for a, b in zip(bounds[:-1], bounds[1:]):
            sm[a:b] = pd.Series(rate[a:b]).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
        ax.plot(x_h, np.maximum(sm, 2.0), ls, color=color, lw=lw, label=name)
        n_runs[key] = len(runs)
    ax.axhline(25, color="#52514e", lw=1.0, ls=(0, (1, 2)), label="Budget, 25 per 1,000 (2.5%)")
    ax.set_yscale("log"); ax.set_ylim(2, 1600)
    ax.set_yticks([3, 10, 25, 100, 300, 1000]); ax.set_yticklabels(["3", "10", "25", "100", "300", "1000"])
    ax.minorticks_off()
    ax.set_ylabel("False alarms per\n1,000 normal windows", fontsize=9)
    ax.set_xlabel("Hours of replayed normal traffic (threshold set once, before hour 0)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#ececea", lw=0.6)
    ax.set_xlim(0, x_h[-1])
    ax.legend(fontsize=7.6, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
    plt.close(fig)
    return n_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kac", default="results/kac")
    ap.add_argument("--old", default="results")
    args = ap.parse_args()
    P = pd.read_csv(os.path.join(args.kac, "summary_by_phase.csv"))
    Pold = pd.read_csv(os.path.join(args.old, "summary_by_phase.csv"))
    S = pd.read_csv(os.path.join(args.kac, "summary_by_run.csv"))
    Sold = pd.read_csv(os.path.join(args.old, "summary_by_run.csv"))
    NA = np.load(os.path.join(args.kac, "normal_alerts.npz"))
    NAold = np.load(os.path.join(args.old, "normal_alerts.npz"))
    meta = np.load(os.path.join(args.kac, "stream_meta.npz"))

    T = rows_for(P, Pold)
    T.to_csv(os.path.join(args.kac, "table_frozen.csv"), index=False, float_format="%.3f")
    L = load_table(NA, NAold, meta)
    L.to_csv(os.path.join(args.kac, "by_load.csv"), index=False, float_format="%.2f")
    A = app_table(S, Sold)
    A.to_csv(os.path.join(args.kac, "table_by_app.csv"), index=False, float_format="%.2f")
    n_runs = fig_time(NA, NAold, meta, os.path.join(args.kac, "fig_kac_false_alarms_over_time"))
    print("runs per line in the figure:", n_runs)

    head = {"frozen": {}}
    for _, r in T.iterrows():
        h = {ph: round(r[ph], 1) for ph in PHASES} | {ph + "_sd": round(r[ph + "_sd"], 1) for ph in PHASES}
        h |= {"single_caught": round(r["sparse_recall_mean"], 3), "burst_caught": round(r["burst_recall_mean"], 3),
              "auroc_whole": round(r["auroc_mean"], 3)}
        for z in "ABC":
            h |= {f"single_caught_{z}": round(r[f"single_caught_{z}"], 3),
                  f"burst_caught_{z}": round(r[f"burst_caught_{z}"], 3), f"auroc_{z}": round(r[f"auroc_{z}"], 3)}
        head["frozen"][r["model"]] = h
    for st in ["rolling", "context"]:
        for v in ["V3", "V1"]:
            d = phase_rows(P, Pold, "kac", v, st)
            head.setdefault(st, {})[v] = {ph: round(float(d.loc[ph, "fa_per_1000_mean"]), 1) for ph in PHASES} | {
                "single_caught": round(float(d.loc["ALL", "sparse_recall_mean"]), 3),
                "burst_caught": round(float(d.loc["ALL", "burst_recall_mean"]), 3)}
    head["by_load"] = {f"{r.model}|{r.zone}|{r.load}": {"fa_per_1000": round(r.fa_per_1000_mean, 1),
                                                       "sd": round(r.fa_per_1000_sd, 1),
                                                       "n_normal_per_seed": round(r.n_normal_per_seed, 1)}
                       for r in L.itertuples()}
    head["by_app"] = {f"{r.model}|{r.app}|{r.phase}": round(r.fa_per_1000, 1) for r in A.itertuples()}
    head["stretches"] = stretch_rates(NA, NAold, meta)
    head["text_vs_no_text_by_seed"] = paired_v3_v1(S)
    with open(os.path.join(args.kac, "headline.json"), "w") as f:
        json.dump(head, f, indent=1)

    pd.set_option("display.width", 220)
    print(T[["model"] + PHASES + ["sparse_recall_mean", "burst_recall_mean"]].round(2).to_string(index=False))
    print(T[["model"] + [f"{c}_{z}" for c in ["single_caught", "burst_caught", "auroc"] for z in "ABC"]].round(3).to_string(index=False))
    print(L.pivot_table(index=["zone", "load"], columns="model", values="fa_per_1000_mean").round(1).to_string())
    print(json.dumps(head["stretches"], indent=1))
    print(json.dumps(head["text_vs_no_text_by_seed"], indent=0))


if __name__ == "__main__":
    main()
