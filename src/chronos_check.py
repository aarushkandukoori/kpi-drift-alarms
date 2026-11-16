"""Optional check: do Chronos-2 residuals drift the same way as the naive ones?

KAC builds its residual features from Chronos-2 forecasts. The main demo uses
a naive forecaster (quantiles of the last 20 steps) so it runs in seconds.
This script redoes the residual features with Chronos-2 on a small, evenly
spaced subset of windows (it is slow: about 2 s per window on an M4 laptop),
and compares how far each regime's windows move from Zone A.

Like the public KAC residual script, each step is forecast one step ahead from
the 20 steps before it, with all 16 KPIs passed together.

Score (same for both forecasters): z-score the 176 residual features with Zone A
reference windows, average |z| over features, and set the alert threshold at
the 97.5th percentile of separate Zone A calibration windows.

Usage: python src/chronos_check.py [--data data/telecomts] [--out results/chronos_check.csv]
Needs: pip install chronos-forecasting (pulls the amazon/chronos-2 weights, ~480 MB)
"""
import argparse
import time

import numpy as np
import pandas as pd

from kpidrift import APPS, CONTEXT, EPS, T, load_normal_windows, residual_features

N_REF, N_CAL, N_TEST = 40, 40, 20
REGIMES = ["A", "A_busy", "B", "B_busy", "C", "C_busy", "moving"]


def pick(n_total, k, lo=0, hi=None):
    hi = n_total if hi is None else hi
    return np.unique(np.linspace(lo, hi - 1, k).round().astype(int))


def chronos_residual_features(pipe, X, batch_size=256):
    """Same 176 features as kpidrift.residual_features, with Chronos-2 quantiles."""
    import torch
    out = []
    for w in X:
        ctx = np.lib.stride_tricks.sliding_window_view(w, CONTEXT, axis=0)[: T - CONTEXT]  # (108, 16, 20)
        q, _ = pipe.predict_quantiles(torch.tensor(np.ascontiguousarray(ctx), dtype=torch.float32),
                                      prediction_length=1, quantile_levels=[0.05, 0.5, 0.95],
                                      batch_size=batch_size)
        q = np.stack([qi.numpy() for qi in q])[:, :, 0, :]      # (108, 16, 3)
        q05, q50, q95 = q[..., 0], q[..., 1], q[..., 2]
        tgt = w[CONTEXT:]
        r = tgt - q50
        chans = [r, tgt - q05, q95 - tgt, q95 - q05, np.abs(r) / (np.abs(tgt) + EPS)]
        outside = ((tgt > q95) | (tgt < q05)).mean(axis=0)
        parts = [c.mean(axis=0) for c in chans] + [c.std(axis=0) for c in chans] + [outside]
        out.append(np.concatenate(parts))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/telecomts")
    ap.add_argument("--out", default="results/chronos_check.csv")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0, help="only this many windows per group (smoke test)")
    ap.add_argument("--n-ref", type=int, default=N_REF)
    ap.add_argument("--n-cal", type=int, default=N_CAL)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    args = ap.parse_args()
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=args.device)
    normal = load_normal_windows(args.data)
    rows, t0 = [], time.time()
    groups = []
    for app in APPS:
        nA = len(normal[("A", app)])
        groups.append(("ref", app, "A", pick(nA, args.n_ref, 0, 312)))
        groups.append(("cal", app, "A", pick(nA, args.n_cal, 312, 429)))
        for reg in REGIMES:
            n = len(normal[(reg, app)])
            idx = pick(n, args.n_test, 429, n) if reg == "A" else pick(n, args.n_test)
            groups.append(("test", app, reg, idx))
    for role, app, reg, idx in groups:
        if args.limit:
            idx = idx[: args.limit]
        X = normal[(reg, app)][idx]
        f_naive = residual_features(X)
        f_chr = chronos_residual_features(pipe, X)
        for j, i in enumerate(idx):
            rows.append({"role": role, "app": app, "regime": reg, "window": int(i),
                         **{f"naive_{k}": v for k, v in enumerate(f_naive[j])},
                         **{f"chronos_{k}": v for k, v in enumerate(f_chr[j])}})
        print(f"{role:4s} {app:8s} {reg:7s} {len(idx):3d} windows  ({time.time() - t0:.0f}s)", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(args.out.replace(".csv", "_features.csv.gz"), index=False)
    # score: mean |z| against Zone A reference windows; threshold from Zone A calibration windows
    res = []
    for fc in ["naive", "chronos"]:
        cols = [c for c in D.columns if c.startswith(fc + "_")]
        ref = D[D.role == "ref"][cols].to_numpy()
        mu, sd = ref.mean(0), ref.std(0) + 1e-9
        score = np.abs((D[cols].to_numpy() - mu) / sd).mean(1)
        thr = np.quantile(score[(D.role == "cal").to_numpy()], 0.975)
        for reg in REGIMES:
            m = ((D.role == "test") & (D.regime == reg)).to_numpy()
            res.append({"forecaster": fc, "regime": reg, "n_windows": int(m.sum()),
                        "false_alerts_per_1000": 1000 * float((score[m] > thr).mean())})
    R = pd.DataFrame(res)
    R.to_csv(args.out, index=False)
    print(R.pivot(index="regime", columns="forecaster", values="false_alerts_per_1000").loc[REGIMES].round(0))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
