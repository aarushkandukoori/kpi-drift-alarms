"""Replay the stand-ins' stream through KAC and count false alarms by zone.

For every seed, the stream of each app is rebuilt exactly as in src/run_all.py
(same windows, same order, same anomaly windows at the same spots), with KAC's
score for each window from results/kac/scores/. The alarm threshold is set ONCE
at the 97.5th percentile of KAC's scores on Zone A windows 312-428 (2.5% false
alarms there, the paper's operating point) and then never changed ("frozen").
Two threshold-only upkeep rules from the stand-in test are also run on KAC's
scores (rolling-quantile and per-context threshold); the refit rules are not,
because they would need KAC to be retrained.

Each normal window's mean DL PRB utilization is saved with the alarms, so
src/kac_report.py can split the false alarms by load for KAC and the stand-ins.

Usage: python src/kac_stream.py [--variants V3 V1]
Writes results/kac/summary_by_run.csv, summary_by_phase.csv, normal_alerts.npz,
stream_meta.npz.
"""
import argparse
import os

import numpy as np
import pandas as pd

from kpidrift import APPS, KPIS, load_normal_windows
from run_all import FPR, N_CAL, N_FIT, build_stream, run_strategy, summarize

SEEDS = [42, 123, 456, 789, 1337]
STRATS = ["frozen", "rolling", "context"]
REGIMES = ["A", "A_busy", "B", "B_busy", "C", "C_busy", "moving"]


class ScoreModel:
    """Lets run_strategy treat a column of precomputed scores as a detector."""
    def decision_function(self, z):
        return z[:, 0]


class Shim:
    scorer, seed = "LR", 0

    def __init__(self):
        self.mu, self.sd, self.sd_train, self.model = np.zeros(1), np.ones(1), np.ones(1), ScoreModel()

    def score(self, X):
        return self.model.decision_function((X - self.mu) / self.sd)


def test_pools(F, seed):
    """Same anomaly test pools as src/run_all.py main()."""
    rng0 = np.random.default_rng(seed)
    zone, appv = F["anom|zone"], F["anom|app"]
    pool = {}
    for app in APPS:
        idx = rng0.permutation(np.where((zone == "A") & (appv == app))[0])
        pool[("A", app)] = list(idx[len(idx) // 2:])
        for z in "BC":
            pool[(z, app)] = list(np.where((zone == z) & (appv == app))[0])
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["V3", "V1"])
    ap.add_argument("--scores", default="results/kac/scores")
    ap.add_argument("--features", default="data/features.npz")
    ap.add_argument("--data", default="data/telecomts")
    ap.add_argument("--out", default="results/kac")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()
    F = dict(np.load(args.features))
    N = load_normal_windows(args.data)
    keys = np.load(os.path.join(args.scores, f"{args.variants[0]}_seed{args.seeds[0]}.npz"))["keys"]
    pos = {k: i for i, k in enumerate(keys)}
    # a "feature" array holding each window's position in `keys`, so build_stream returns window ids
    Fid = {"anom|type": F["anom|type"], "anom|zone": F["anom|zone"], "anom|app": F["anom|app"]}
    load = np.full(len(keys), np.nan)
    for (reg, app), X in N.items():
        ids = np.array([pos[f"normal|{reg}|{app}|{i}"] for i in range(len(X))])
        Fid[f"normal|{reg}|{app}|K"] = ids[:, None].astype(float)
        load[ids] = X[:, :, KPIS.index("PRB_Utilization_DL")].mean(axis=1)
    Fid["anom|K"] = np.array([pos[f"anom|{i}"] for i in range(len(F["anom|type"]))])[:, None].astype(float)
    cal_ids = np.array([pos[f"normal|A|{a}|{i}"] for a in APPS for i in range(N_FIT, N_FIT + N_CAL)])

    rows, normal_alerts, meta = [], {}, {}
    for seed in args.seeds:
        pools = test_pools(F, seed)
        streams = {app: build_stream(Fid, "K", app, np.random.default_rng([seed, APPS.index(app)]), pools)
                   for app in APPS}
        for v in args.variants:
            z = np.load(os.path.join(args.scores, f"{v}_seed{seed}.npz"))
            assert (z["keys"] == keys).all()
            s_all = z["logits"].astype(float)
            cal = s_all[cal_ids]
            thr0 = np.quantile(cal, 1 - FPR)
            for app in APPS:
                ids_s, lab = streams[app]
                ids_s = ids_s[:, 0].astype(int)
                Xs = s_all[ids_s][:, None]
                for st in STRATS:
                    sc, th, al, rf = run_strategy(Shim(), thr0, Xs, lab, st, cal)
                    buf = {"context": 50}.get(st, 0)
                    for r in summarize(lab, al, rf, sc, buf):
                        r.update(seed=seed, variant=v, app=app, strategy=st, threshold=thr0)
                        rows.append(r)
                    nm = (lab.is_anom == 0).to_numpy()
                    normal_alerts[f"{v}|{st}|{seed}|{app}"] = al[nm].astype(np.int8)
                    if (v, st) == (args.variants[0], "frozen"):
                        meta.setdefault("phase", lab.phase.to_numpy()[nm].astype(str))
                        meta.setdefault("segment", lab.segment.to_numpy()[nm].astype(np.int8))
                        meta[f"load|{seed}|{app}"] = load[ids_s[nm]]
                        meta[f"key|{seed}|{app}"] = keys[ids_s[nm]]
    S = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    S.to_csv(os.path.join(args.out, "summary_by_run.csv"), index=False)
    np.savez_compressed(os.path.join(args.out, "normal_alerts.npz"), **normal_alerts)
    np.savez_compressed(os.path.join(args.out, "stream_meta.npz"), **meta)

    g = S.groupby(["variant", "strategy", "phase", "seed"])[
        ["n_normal", "false_alerts", "n_sparse", "sparse_hits", "n_burst", "burst_hits"]].sum().reset_index()
    g["fa_per_1000"] = 1000 * g.false_alerts / g.n_normal
    g["sparse_recall"] = g.sparse_hits / g.n_sparse.replace(0, np.nan)
    g["burst_recall"] = g.burst_hits / g.n_burst.replace(0, np.nan)
    P = g.groupby(["variant", "strategy", "phase"]).agg(
        n_normal_per_seed=("n_normal", "mean"),
        fa_per_1000_mean=("fa_per_1000", "mean"), fa_per_1000_sd=("fa_per_1000", "std"),
        sparse_recall_mean=("sparse_recall", "mean"), sparse_recall_sd=("sparse_recall", "std"),
        burst_recall_mean=("burst_recall", "mean"), burst_recall_sd=("burst_recall", "std")).reset_index()
    au = S.groupby(["variant", "strategy", "phase", "seed"]).auroc.mean().reset_index()
    au = au.groupby(["variant", "strategy", "phase"]).auroc.agg(auroc_mean="mean", auroc_sd="std").reset_index()
    P = P.merge(au, on=["variant", "strategy", "phase"], how="left")
    P.to_csv(os.path.join(args.out, "summary_by_phase.csv"), index=False, float_format="%.4f")

    order = ["A", "A_busy", "B", "B_busy", "C", "C_busy", "moving", "ALL"]
    for v in args.variants:
        d = P[(P.variant == v)]
        print(f"\nKAC {v}: false alarms per 1,000 normal windows (mean over {len(args.seeds)} seeds, 3 apps pooled)")
        print(d.pivot(index="strategy", columns="phase", values="fa_per_1000_mean").loc[STRATS, order].round(1).to_string())
        print(d[d.phase == "ALL"].set_index("strategy").loc[STRATS, ["sparse_recall_mean", "burst_recall_mean", "auroc_mean"]].round(3).to_string())


if __name__ == "__main__":
    main()
