"""How much did each KPI move? (plain numbers behind the story)

For each app, compares the training windows (Zone A, windows 0-311) with
(a) the later part of the same Zone A recording (windows 500-780) and
(b) each other normal regime. Shift is in units of the training std.

Usage: python src/describe_drift.py [--data data/telecomts] [--out results/kpi_shifts.csv]
"""
import argparse

import pandas as pd

from kpidrift import APPS, KPIS, load_normal_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/telecomts")
    ap.add_argument("--out", default="results/kpi_shifts.csv")
    args = ap.parse_args()
    N = load_normal_windows(args.data)
    rows = []
    for app in APPS:
        ref = N[("A", app)][:312].reshape(-1, len(KPIS))
        targets = {"A_late (windows 500-780)": N[("A", app)][500:].reshape(-1, len(KPIS))}
        for reg in ["A_busy", "B", "B_busy", "C", "C_busy", "moving"]:
            targets[reg] = N[(reg, app)].reshape(-1, len(KPIS))
        for name, X in targets.items():
            for k, kpi in enumerate(KPIS):
                m0, s0, m1 = ref[:, k].mean(), ref[:, k].std() + 1e-9, X[:, k].mean()
                rows.append({"app": app, "compared_to": name, "kpi": kpi, "train_mean": m0,
                             "other_mean": m1, "shift_in_train_sd": (m1 - m0) / s0})
    D = pd.DataFrame(rows)
    D.to_csv(args.out, index=False, float_format="%.4f")
    for app in APPS:
        for name in D.compared_to.unique():
            d = D[(D.app == app) & (D.compared_to == name)]
            d = d.reindex(d.shift_in_train_sd.abs().sort_values(ascending=False).index).head(3)
            s = "; ".join(f"{r.kpi} {r.train_mean:.2f} -> {r.other_mean:.2f} ({r.shift_in_train_sd:+.1f} sd)" for r in d.itertuples())
            print(f"{app:8s} vs {name:24s} {s}")
    print("saved", args.out)


if __name__ == "__main__":
    main()
